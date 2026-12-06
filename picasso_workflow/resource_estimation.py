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

# Module name -> memory class. Names match AbstractModuleCollection methods.
_CLUSTER_MODULES = {
    "density",
    "dbscan",
    "smlm_clusterer",
    "nneighbor",
    "ripleysk2",
    "ripleysk_average2",
}
_HEAVY_MODULES = {"hdbscan", "dbscan_molint"}
# Modules that re-localize from raw movies -> GPU fitting (gpufit) pays off.
_GPU_MODULES = {"localize"}
_RENDER_MODULES = {"render"}

# Modules that fit spots from a raw movie with one picasso worker per core.
# Each worker buffers frame batches + fit boxes, so this stage scales with the
# worker (core) count and the frame size. It dominates memory on movie-input
# workflows -- and the per-localization term above cannot size it, because at
# estimate time there are usually no localization files yet (channel_locs is 0,
# so memory would otherwise just floor at the config default and OOM in
# identify/localize). The per-worker figure is a heuristic peak at the
# reference FOV; calibrate against `sacct MaxRSS` from a real run if it is off.
_LOCALIZE_MODULES = {"identify", "localize", "picasso_localize"}
_LOCALIZE_GB_PER_WORKER = 6.0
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
    out = []
    for m in modules or []:
        if isinstance(m, (list, tuple)) and m:
            out.append(str(m[0]))
        else:
            out.append(str(m))
    return out


def _bytes_per_loc(single_names):
    """Heaviest per-localization memory factor for the modules present."""
    if any(n in _HEAVY_MODULES for n in single_names):
        return _BYTES_PER_LOC_HEAVY, "heavy clustering (HDBSCAN / mol-int)"
    if any(n in _CLUSTER_MODULES for n in single_names):
        return _BYTES_PER_LOC_CLUSTER, "clustering"
    return _BYTES_PER_LOC_BASE, "localization-table handling"


def _render_bytes(single_modules, fov_px, pixelsize):
    """Peak bytes for a full-FOV ``render`` at sub-camera-pixel resolution.

    The full-FOV image is ``fov_px * oversampling**2`` float pixels (plus a few
    working copies). At the default ``fullfov_pixelsize == pixelsize`` the
    oversampling is 1 and this is negligible; a fine render pixel size blows it
    up. Returns ``(bytes, oversampling)``; ``(0, 1.0)`` when it doesn't apply.
    """
    if not fov_px or not pixelsize:
        return 0, 1.0
    oversampling = 1.0
    for m in single_modules or []:
        if not (
            isinstance(m, (list, tuple))
            and m
            and isinstance(m[0], str)
            and m[0] in _RENDER_MODULES
        ):
            continue
        params = m[1] if len(m) > 1 and isinstance(m[1], dict) else {}
        try:
            ffp = float(params.get("fullfov_pixelsize"))
        except (TypeError, ValueError):
            # e.g. a per-channel ("$$map", col, default) tuple -> skip.
            continue
        if ffp > 0:
            oversampling = max(oversampling, float(pixelsize) / ffp)
    if oversampling <= 1.0:
        return 0, 1.0
    render_bytes = int(fov_px * oversampling**2 * 4 * _RENDER_COPIES)
    return render_bytes, oversampling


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
    per_loc, heaviest = _bytes_per_loc(single_names)
    max_locs = max(channel_locs, default=0)
    render_bytes, oversampling = _render_bytes(
        single_modules, fov_px, pixelsize
    )
    localize_bytes, localize_workers = _localize_bytes(
        single_names, fov_px, cores
    )
    single_bytes = per_loc * max_locs + render_bytes + localize_bytes
    # The aggregation rank loads every channel's saved localizations together.
    agg_bytes = (
        _BYTES_PER_LOC_BASE * sum(channel_locs) if is_aggregation else 0
    )
    peak_bytes = max(single_bytes, agg_bytes)
    memory_gb = _round_up_gb(peak_bytes, default_memory_gb)

    if max_locs:
        notes.append(
            f"Memory sized for {heaviest} on the largest channel "
            f"(~{max_locs / 1e6:.1f}M localizations)."
        )
    else:
        notes.append(
            "Localization counts unknown; memory kept at the config default."
        )
    if render_bytes:
        notes.append(
            f"Includes a full-FOV render at ~{oversampling:.0f}x oversampling "
            f"(~{render_bytes / 1e9:.1f} GB image)."
        )
    if localize_bytes:
        notes.append(
            "Includes the parallel identify/localize stage "
            f"(~{localize_workers} worker(s) x "
            f"{_LOCALIZE_GB_PER_WORKER:.0f} GB = ~{localize_bytes / 1e9:.0f} "
            "GB); raise memory or lower cores if it still OOMs."
        )
    if is_aggregation and agg_bytes > single_bytes:
        notes.append(
            "Driven by the aggregation node loading all "
            f"{n_channels} channels together "
            f"(~{sum(channel_locs) / 1e6:.1f}M localizations)."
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
