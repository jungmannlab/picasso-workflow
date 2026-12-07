"""Estimate SLURM resources (memory / nodes / GPU) for a workflow.

Rough, conservative heuristics so a cluster run doesn't under-request and OOM
(or leave channels serialised on too few nodes). Everything here is an estimate
the user can override; :func:`estimate_resources` returns human-readable
``notes`` explaining each number.

The model is **module-aware**: it inspects which modules a workflow runs and
sizes memory on the heaviest one (modules run sequentially within a task, so the
peak is the heaviest single module, not the sum), with a separate term for the
aggregation node (which loads every channel together). Shared by the
Manual → Workflow wizard and the Run tab's "Suggest resources" button, so an
already-loaded workflow can be re-estimated after its input files change.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Per-localization working-set bytes, by the heaviest module class present. A
# stage holds its localization table plus a few transient copies; clustering
# builds neighbour structures on top (KDTree + neighbour lists), and the
# near-quadratic ones (HDBSCAN / molecular-interaction DBSCAN) the most.
_BYTES_PER_LOC_BASE = 1200
_BYTES_PER_LOC_CLUSTER = 3000
_BYTES_PER_LOC_HEAVY = 5000

# The clustering per-loc figures above apply at a reference radius; the
# neighbour count (hence memory) scales with the clustering radii as
# radius_xy**2 * radius_z. The reference is 2xNeNA / 4xNeNA (the 6624307
# calibration), expressed as ×NeNA multipliers so it is pixelsize/NeNA-free.
_CLUSTER_RADIUS_REF_VOLUME = 2**2 * 4  # = 16

# Module name -> memory class. Names match AbstractModuleCollection methods and
# their picasso-set (``picasso_*``) twins. A module not in any class is treated
# as a pass-through (its transient working set fits within the resident
# localization table, so it adds nothing to the peak): loaders, config,
# documentation, filters, links, saves, undrift (aim/from-picked), gold/pick
# finders, format converters and calibrations all fall here.
#
# Neighbour-graph / KDTree clustering: transient ~ neighbour pairs. This is
# density-dependent, so the per-loc figure is a heuristic lower bound for
# typical (sparse) data; dense data has far more neighbours. Calibration: SLURM
# job 6624307 (6M locs, radius 2xNeNA / radius_z 4xNeNA synaptic-neuron data)
# peaked at MaxRSS ~89 GB; net of the ~4 GB base and ~7 GB resident table that
# is ~13 kB/loc for the clustering transient -- ~4.5x this factor (a knob value
# of ~14000). It is deliberately NOT raised to that: sparse origami clustering
# is far lighter and would be badly over-provisioned. Dense labs set
# cluster_bytes_per_loc instead; the caveat note flags the dense tail.
_CLUSTER_MODULES = {
    "density",
    "dbscan",
    "smlm_clusterer",
    "nneighbor",
    "ripleysk2",
    "ripleysk_average2",
    "gaussian_mixture_cluster",
    "picasso_density",
    "picasso_dbscan",
    "picasso_smlm_cluster",
    "picasso_nneighbor",
    "picasso_pair_correlation",
    "picasso_g5m",
    "picasso_clusterfilter",
}
# Near-quadratic / pairwise-interaction structures -- the heaviest transient.
_HEAVY_MODULES = {
    "hdbscan",
    "dbscan_molint",
    "picasso_hdbscan",
    "protein_interactions",
    "protein_interactions_average",
    "interaction_graph",
    "binding_event_analysis",
}
# Modules that re-localize from raw movies -> GPU fitting (gpufit) pays off.
_GPU_MODULES = {"localize", "picasso_localize"}
# Full-FOV image construction at (possibly) sub-camera-pixel resolution.
_RENDER_MODULES = {"render", "picasso_render"}

# Modules that fit spots from a raw movie with one picasso worker per core.
# Each worker buffers frame batches + fit boxes, so this stage scales with the
# worker (core) count and the frame size. It dominates memory on movie-input
# workflows -- and the per-localization term above cannot size it, because at
# estimate time there are usually no localization files yet (channel_locs is 0,
# so memory would otherwise just floor at the config default and OOM in
# identify/localize). The per-worker figure is a heuristic peak at the
# reference FOV, calibrated against a real run: SLURM job 6610097 (a 3D-
# multicolor run through localize into clustering) peaked at MaxRSS ~50 GB with
# 12 cores and ~6M localizations, i.e. ~(50 - ~7 GB resident table) / 12 ~=
# 3.6 GB/worker; 4 GB keeps a small headroom. Re-tune from `sacct MaxRSS` if a
# different camera/FOV proves it off.
_LOCALIZE_MODULES = {"identify", "localize", "picasso_localize"}
_LOCALIZE_GB_PER_WORKER = 4.0
_LOCALIZE_REF_FOV_PX = 2048 * 2048

_BASE_GB = 4  # interpreter + picasso / numba + libs
_MIN_GB = 8  # never suggest a tiny request
_ROUND_GB = 4  # round up to a friendly grid
_RENDER_COPIES = 4  # float image + RGBA + matplotlib canvas + scaling copy
_NODE_CAP = 8  # don't auto-request more nodes than this


@dataclass
class ResourceEstimate:
    """A suggested SLURM request plus the reasoning behind it."""

    memory_gb: int
    nodes: int
    gpus: int
    notes: list = field(default_factory=list)


def parse_mem_gb(mem):
    """Parse a SLURM memory value to GB as a float.

    Accepts ``"50GB"`` / ``"512MB"`` / ``"50G"`` / ``50`` etc.; returns ``0.0``
    when it can't be parsed.
    """
    if mem is None:
        return 0.0
    if isinstance(mem, (int, float)):
        return float(mem)
    m = re.match(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*$", str(mem))
    if not m:
        return 0.0
    value = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("", "gb", "g", "gib"):
        return value
    if unit in ("mb", "m", "mib"):
        return value / 1024.0
    if unit in ("tb", "t", "tib"):
        return value * 1024.0
    if unit in ("kb", "k", "kib"):
        return value / 1024.0 / 1024.0
    return value


def format_mem_gb(gb):
    """Format GB as a SLURM memory string (``16`` -> ``"16GB"``).

    Rounds up so a sub-GB value never formats to ``"0GB"`` (a zero request).
    """
    return f"{int(math.ceil(gb))}GB"


def _names(modules):
    """Return module names from a list of ``(name, params)`` tuples.

    Bare-string entries are passed through.
    """
    return [name for name, _params in _iter_modules(modules)]


def _iter_modules(modules):
    """Yield ``(name, params)`` for each module; params is ``{}`` when absent."""
    for m in modules or []:
        if isinstance(m, (list, tuple)) and m:
            params = m[1] if len(m) > 1 and isinstance(m[1], dict) else {}
            yield str(m[0]), params
        else:
            yield str(m), {}


def _render_oversampling(params, pixelsize):
    """Render oversampling factor from a module's params (1.0 if N/A).

    ``render`` builds the full-FOV image at ``fullfov_pixelsize``; when that is
    finer than the camera pixel size the image is oversampled and can dominate
    memory. A per-channel ``("$$map", col, default)`` tuple is not a number, so
    it falls back to 1.0.
    """
    if not pixelsize:
        return 1.0
    try:
        ffp = float(params.get("fullfov_pixelsize"))
    except (TypeError, ValueError):
        return 1.0
    return max(1.0, float(pixelsize) / ffp) if ffp > 0 else 1.0


def _render_image_bytes(fov_px, oversampling):
    """Bytes for a full-FOV render image (plus a few working copies)."""
    if not fov_px or oversampling <= 1.0:
        return 0
    return int(fov_px * oversampling**2 * 4 * _RENDER_COPIES)


def _radius_nena_multiplier(value):
    """The ``xNeNA`` multiplier from a clustering radius param, else ``None``.

    Resolves a ``("$... *2.0", "nena, nena-nm")`` command tuple to ``2.0``.
    Absolute-nm numbers and per-channel ``("$$map", ...)`` tuples are not
    NeNA-relative, so they return ``None`` (no radius scaling).
    """
    if (
        isinstance(value, (list, tuple))
        and value
        and isinstance(value[0], str)
    ):
        src = value[0] + (str(value[1]) if len(value) > 1 else "")
        if "nena" in src.lower():
            m = re.search(r"\*\s*([0-9]*\.?[0-9]+)", value[0])
            if m:
                return float(m.group(1))
    return None


def _cluster_radius_scale(params):
    """Neighbour-count scale of a 3D clustering module's radii vs the reference.

    Clustering memory ~ neighbours ~ radius_xy**2 * radius_z. When both radii are
    ``xNeNA`` refs, returns ``(m_xy**2 * m_z) / ref``; otherwise ``1.0`` (no
    scaling -- e.g. 2D clustering, or absolute-nm / per-channel radii).

    Floored at 1.0: larger radii scale the estimate up, but smaller ones do not
    scale it *down* below the reference default -- an estimator must not
    under-provision (density, the dominant unknown, could already exceed the
    default), so the radius term only ever adds headroom.
    """
    m_xy = _radius_nena_multiplier(params.get("radius"))
    m_z = _radius_nena_multiplier(params.get("radius_z"))
    if m_xy is None or m_z is None:
        return 1.0
    return max(1.0, (m_xy**2 * m_z) / _CLUSTER_RADIUS_REF_VOLUME)


def _module_transient(
    name, params, n_locs, fov_px, pixelsize, cores, cluster_bpl, heavy_bpl
):
    """Extra working-set bytes a single module needs on top of the resident
    localization table, with a short label. ``(0, name)`` for pass-through
    modules.

    Modules run sequentially and free their transients between steps, so the
    workflow's peak is the resident table plus the single largest transient --
    hence the caller takes the max of these, not the sum. ``cluster_bpl`` /
    ``heavy_bpl`` are the (config-tunable) clustering bytes-per-loc factors.
    """
    if name in _LOCALIZE_MODULES:
        bytes_, workers = _localize_bytes([name], fov_px, cores)
        return bytes_, f"{name} ({workers} parallel fit worker(s))"
    if name in _RENDER_MODULES:
        oversampling = _render_oversampling(params, pixelsize)
        return (
            _render_image_bytes(fov_px, oversampling),
            f"{name} (~{oversampling:.0f}x full-FOV render image)",
        )
    if name in _HEAVY_MODULES:
        return (
            (heavy_bpl - _BYTES_PER_LOC_BASE) * n_locs,
            f"{name} (near-quadratic clustering)",
        )
    if name in _CLUSTER_MODULES:
        bytes_ = int(
            (cluster_bpl - _BYTES_PER_LOC_BASE)
            * n_locs
            * _cluster_radius_scale(params)
        )
        return bytes_, f"{name} (neighbour-graph clustering)"
    return 0, name


def _peak_transient(
    modules, n_locs, fov_px, pixelsize, cores, cluster_bpl, heavy_bpl
):
    """Largest module transient over ``modules``, as ``(bytes, label)``."""
    transients = [
        _module_transient(
            name,
            params,
            n_locs,
            fov_px,
            pixelsize,
            cores,
            cluster_bpl,
            heavy_bpl,
        )
        for name, params in _iter_modules(modules)
    ]
    return max(transients, key=lambda t: t[0], default=(0, None))


def _localize_bytes(single_names, fov_px, cores):
    """Peak bytes for the parallel identify/localize stage.

    picasso forks one fit/identify worker per core, each buffering frame
    batches and fit boxes, so the stage scales with the worker count and the
    frame size. Returns ``(bytes, workers)``; ``(0, 0)`` when no identify /
    localize module is present.
    """
    if not any(n in _LOCALIZE_MODULES for n in single_names):
        return 0, 0
    workers = max(1, int(cores or 1))
    if fov_px:
        fov_scale = max(0.25, float(fov_px) / _LOCALIZE_REF_FOV_PX)
    else:
        fov_scale = 1.0
    return int(workers * _LOCALIZE_GB_PER_WORKER * 1e9 * fov_scale), workers


def _round_up_gb(bytes_, floor_gb):
    gb = max(_MIN_GB, _BASE_GB + bytes_ / 1e9)
    rounded = int(math.ceil(gb / _ROUND_GB) * _ROUND_GB)
    # Never below the config default (applied after rounding so a clean default
    # like 50 GB stays 50, not 52).
    return max(rounded, int(math.ceil(floor_gb)))


def estimate_resources(
    single_modules,
    agg_modules,
    channel_locs,
    *,
    fov_px=None,
    pixelsize=None,
    is_aggregation=None,
    n_channels=None,
    cores=None,
    cluster_bytes_per_loc=None,
    default_memory_gb=4.0,
    default_nodes=1,
    default_gpus=0,
):
    """Estimate a SLURM request for a workflow.

    Parameters
    ----------
    single_modules, agg_modules : list of (str, dict)
        The single-dataset and aggregation module lists.
    channel_locs : list of int
        One entry per input (dataset*channel) -- its localization count, or 0
        when unknown. Memory is sized on the largest input (single stage) and
        the sum (aggregation node); the length is the number of single-dataset
        workflows, hence the node count.
    fov_px : int, optional
        Camera field of view in pixels (width * height), for the render term.
    pixelsize : float, optional
        Camera pixel size in nm, for the render oversampling.
    is_aggregation : bool, optional
        Whether this is an aggregation run. Defaults to ``bool(agg_modules)``,
        but callers that know the workflow type should pass it explicitly (the
        module list may be empty while the run is still an aggregation).
    n_channels : int, optional
        Channel count, for the explanatory notes only.
    cores : int, optional
        CPUs per task (parallel fit/identify workers), for the identify/
        localize memory term. None/0 -> assume a single worker.
    cluster_bytes_per_loc : int, optional
        Working-set bytes per localization for neighbour-graph clustering, at the
        reference radii (2xNeNA / 4xNeNA). None -> the default (``3000``). Raise
        for consistently dense data (a 6M-loc neuron run needed ~14000). The
        clustering estimate additionally scales *up* with the chosen radii as
        ``radius_xy**2 * radius_z`` when those are ``xNeNA`` references.
    default_memory_gb, default_nodes, default_gpus : numbers
        Current config defaults; the suggestion never drops below them.

    Returns
    -------
    ResourceEstimate
    """
    single_names = _names(single_modules)
    channel_locs = [int(n or 0) for n in (channel_locs or [])]
    n_channels = n_channels if n_channels is not None else len(channel_locs)
    if is_aggregation is None:
        is_aggregation = bool(agg_modules)
    # One single-dataset workflow per input file -> the node count.
    n_single = max(1, len(channel_locs))
    notes = []

    # --- memory ---------------------------------------------------------- #
    # Peak RSS = the always-resident localization table + the single hungriest
    # module. Modules run sequentially and free their transient working set
    # between steps, so the peak is the MAX module transient, not the sum.
    max_locs = max(channel_locs, default=0)
    total_locs = sum(channel_locs)
    try:
        cluster_bpl = (
            int(cluster_bytes_per_loc)
            if cluster_bytes_per_loc
            else _BYTES_PER_LOC_CLUSTER
        )
    except (TypeError, ValueError):
        cluster_bpl = _BYTES_PER_LOC_CLUSTER
    cluster_bpl = max(cluster_bpl, _BYTES_PER_LOC_BASE)
    # Keep near-quadratic modules heavier than neighbour-graph ones, scaling
    # with the (tunable) clustering factor.
    heavy_bpl = int(
        cluster_bpl * _BYTES_PER_LOC_HEAVY / _BYTES_PER_LOC_CLUSTER
    )
    single_t, single_driver = _peak_transient(
        single_modules,
        max_locs,
        fov_px,
        pixelsize,
        cores,
        cluster_bpl,
        heavy_bpl,
    )
    single_bytes = _BYTES_PER_LOC_BASE * max_locs + single_t

    # The aggregation rank loads every channel's saved localizations together.
    if is_aggregation:
        agg_t, agg_driver = _peak_transient(
            agg_modules,
            total_locs,
            fov_px,
            pixelsize,
            cores,
            cluster_bpl,
            heavy_bpl,
        )
        agg_bytes = _BYTES_PER_LOC_BASE * total_locs + agg_t
    else:
        agg_bytes, agg_driver, agg_t = 0, None, 0

    if agg_bytes > single_bytes:
        peak_bytes, driver, driver_t, driver_locs, agg_driven = (
            agg_bytes,
            agg_driver,
            agg_t,
            total_locs,
            True,
        )
    else:
        peak_bytes, driver, driver_t, driver_locs, agg_driven = (
            single_bytes,
            single_driver,
            single_t,
            max_locs,
            False,
        )
    memory_gb = _round_up_gb(peak_bytes, default_memory_gb)

    if driver_locs:
        notes.append(
            f"~{_BYTES_PER_LOC_BASE * driver_locs / 1e9:.1f} GB localization "
            f"table (~{driver_locs / 1e6:.1f}M locs"
            + (" across all channels" if agg_driven else "")
            + ")."
        )
    else:
        notes.append(
            "Localization counts unknown; memory kept at the config default."
        )
    if driver_t and driver:
        notes.append(f"Peak driven by {driver} (~{driver_t / 1e9:.0f} GB).")
    if driver and ("neighbour-graph" in driver or "near-quadratic" in driver):
        notes.append(
            "Clustering memory scales with localization *density* (neighbour "
            "count), which cannot be known ahead of time, and dense data can "
            "exceed this estimate several-fold -- a 6M-loc synaptic-neuron run "
            "peaked near ~90 GB (~13 kB/loc, ~4.5x the default factor). Raise "
            "`SlurmDefault.cluster_bytes_per_loc` (e.g. ~14000) for consistently "
            "dense data, or link localizations first to thin the neighbours."
        )
    if driver and "parallel fit" in driver:
        notes.append(
            "Raise memory or lower cores if the parallel localize stage OOMs."
        )

    # --- nodes ----------------------------------------------------------- #
    if is_aggregation:
        raw_nodes = min(_NODE_CAP, n_single)
        reason = f"one per input dataset*channel ({n_single} total"
        reason += f", capped at {_NODE_CAP})" if n_single > _NODE_CAP else ")"
    else:
        raw_nodes = 1
        reason = "single-dataset workflow"
    # Never below the config default.
    nodes = max(raw_nodes, int(default_nodes))
    note = f"{nodes} node(s): {reason}"
    if nodes > raw_nodes:
        note += "; kept at the config default"
    notes.append(note + ".")

    # --- gpus ------------------------------------------------------------ #
    has_localize = any(n in _GPU_MODULES for n in single_names)
    # Bump to 1 GPU when re-localizing, but never below the config default.
    gpus = max(int(default_gpus), 1 if has_localize else 0)
    if has_localize:
        notes.append("GPU requested for re-localization (GPU fitting).")

    return ResourceEstimate(
        memory_gb=memory_gb, nodes=nodes, gpus=gpus, notes=notes
    )
