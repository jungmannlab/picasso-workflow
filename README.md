# picasso-workflow

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

master:
![master unit tests](https://img.shields.io/github/actions/workflow/status/jungmannlab/picasso-workflow/run-unittests.yml?branch=master&label=unit%20tests)
![master cluster tests](https://img.shields.io/github/actions/workflow/status/jungmannlab/picasso-workflow/run-cluster-tests.yml?branch=master&label=cluster%20tests)

develop:
![develop unit tests](https://img.shields.io/github/actions/workflow/status/jungmannlab/picasso-workflow/run-unittests.yml?branch=develop&label=unit%20tests)
![develop cluster tests](https://img.shields.io/github/actions/workflow/status/jungmannlab/picasso-workflow/run-cluster-tests.yml?branch=develop&label=cluster%20tests)
![Coveralls develop](https://img.shields.io/coverallsCoverage/github/jungmannlab/picasso-workflow?branch=develop)


A package for automated DNA-PAINT analysis workflows

## Table of Contents

- [Features](#features)
- [Per-channel parameters](#per-channel-parameters)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [CI / GitHub Actions](#ci--github-actions)
- [Releasing](#releasing)
- [Contributing](#contributing)
- [License](#license)

## Features

- The project aims at automating DNA-PAINT workflows, especially the analysis
via picassosr.
- There are two main types of workflow:
	- Single-dataset workflow: a single dataset is e.g. loaded, localized,
	and clustered.
	- Aggregation workflow: multiple datasets undergo a single-dataset
	workflow and are then aggregated.

## The picasso-set modules

Besides the classic picasso-workflow modules, there is a second module set
that recapitulates **native picasso 1:1**: every `picasso_*` module mirrors
one picasso CLI command (or Render-GUI/library operation where no CLI
exists) with the **exact picasso parameter names and defaults**, so anyone
who knows `picasso localize ...` can build the same pipeline as a workflow
with zero learning curve. The set covers four tiers:

- **Core pipeline** — `picasso_localize` (all CLI fit methods incl.
  spline/GPU/3D and the calibration files), `picasso_undrift_rcc` /
  `picasso_undrift_aim` / `picasso_undrift_fiducials`, `picasso_link`,
  `picasso_dark`, `picasso_groupprops`, `picasso_density`,
  `picasso_pair_correlation`, `picasso_dbscan` / `picasso_hdbscan` /
  `picasso_smlm_cluster`, `picasso_nneighbor`, `picasso_clusterfilter`,
  `picasso_cluster_combine`(`_dist`), `picasso_g5m`, `picasso_render`,
  `picasso_align`, `picasso_join`.
- **Pick-based postprocessing** — `picasso_picked_locs`,
  `picasso_pick_similar`, `picasso_remove_locs_in_picks`,
  `picasso_pick_properties`, `picasso_pick_kinetics`, `picasso_fret`,
  `picasso_mask_locs`, `picasso_nena`, `picasso_frc`. Picks travel as
  pick-region `.yaml` file paths (`picks_file` parameter, the
  `io.load_picks` format), so they can come from GUI-exported files or
  from `picasso_pick_similar` via `$get_prior_result`.
- **Calibration & 3D** — `picasso_zfit`, `picasso_calibrate_z`,
  `picasso_camera_calibrate` / `picasso_camera_validate`,
  `picasso_spline_calibrate`, `picasso_lateral_calibrate`; their
  calibration files feed `picasso_localize` / `picasso_zfit` via result
  references.
- **Format converters** — `picasso_csv2hdf`, `picasso_smap2hdf` (load the
  imported file as the current dataset) and `picasso_hdf2csv`/`ts`/
  `imagej`/`nis`/`chimera`/`visp`/`smap` (export the current locs, or an
  explicit file, with the CLI-identical output suffixes).

Documented deviations from the CLI are called out per module docstring; the
notable ones: `picasso_localize` defaults `drift=0` (the CLI's default 1000
would also undrift — the workflow has dedicated undrift modules) and its
camera parameters default to "from the loaded movie metadata / camera
config" instead of the CLI literals; interactive displays become saved
figures in the module's result folder.

In the GUI, a checkbox in the *Current Module* box toggles the palette
between the classic modules and the picasso-set (shown together with the
data loaders); both sets mix freely in one workflow — module names are
globally unique. Reporting (Confluence/HTML) is automatic via a generic
spec-driven reporter; the predefined recipe
`standard_singledataset_workflows.picasso_native()` shows a minimal
native-picasso pipeline. The implementation lives in
`picasso_workflow/picasso_set/` with its GUI parameter schemas in
`picasso_set/params.py` and registry entries (`module_set="picasso"`) in
`modulespec.py`.

## Picasso plugins

Recent picasso versions (≥ 0.11) ship a **plugin system**: single `.py` files
in `~/.picasso/plugins/`, enabled opt-in, that extend picasso through three
entry points — a **GUI** action (`class Plugin`), a **CLI** subcommand
(`register_cli`), and a **Python API** (`PICASSO_API = {"name": callable}`),
all documented in picasso's `plugin_template.py`.

The generic `plugin` workflow module bridges to **the Python-API entry point
only** — it calls a name exported in some enabled plugin's `PICASSO_API`
mapping via `picasso.plugins.load_api_plugins()`. The GUI and CLI entry points
are not usable from a headless workflow (the GUI needs an interactive Qt window;
the CLI adds `picasso` subcommands), so this module cannot call them.

> **Compatibility note.** This targets plugins that expose a `PICASSO_API`
> export — e.g. plugins you (or your lab) write for scripting, following
> picasso's `plugin_template.py`. The plugins currently published in the
> official registry ([`jungmannlab/picasso_plugins`](https://github.com/jungmannlab/picasso_plugins))
> are **GUI plugins** (`class Plugin`, organized under the `render/`,
> `average/`, … app folders); they do **not** define `PICASSO_API`, so this
> module cannot run them as-is. To make a GUI plugin workflow-usable, its author
> would add a `PICASSO_API` export (a thin callable wrapping the plugin's
> non-interactive logic).

It is a single-dataset module and only sees plugins already enabled in picasso
(it never enables one itself — enable it once via the picasso GUI plugin store or
by editing `~/.picasso/plugins/.installed.json`).

A step looks like:

```python
("plugin", {
    "api_name": "my_export",      # key in some plugin's PICASSO_API
    "kwargs": {"threshold": 5},   # passed verbatim to the callable
    "inject": ["locs", "info"],   # opt-in: pass self.locs / self.info / self.movie
})
```

Calling convention:

- `api_name` (required) — the `PICASSO_API` export to call. If it is not among
  the enabled plugins' exports, the module fails with the list of available
  names.
- `kwargs` (optional) — keyword arguments forwarded verbatim.
- `inject` (optional, default none) — which current workflow state to pass as
  extra keyword arguments (`locs`, `info`, `movie`). Opt-in so a callable that
  does not accept those keywords is not forced to.

Return handling: a plain `PICASSO_API` callable just returns a value (picasso's
template example returns a number), which is recorded under `plugin_result` — so
any such plugin runs, it simply does not feed the pipeline. To additionally
update the pipeline, a callable can follow this module's **convention** and
return a `dict`: the reserved keys `locs` / `info` update the pipeline state,
`report` and `files` are documented in the report, and any remaining keys are
recorded as the plugin result. This dict convention is specific to
picasso-workflow, not part of picasso's plugin contract; rich, plugin-specific
reporting is the plugin author's responsibility via the `report` key, otherwise
the module documents the call and a best-effort summary of the return.

## Per-channel parameters

In an aggregation (or investigation) workflow, every channel is analyzed by
the *same* `single_dataset_modules`. Sometimes a single module parameter must
differ between channels — e.g. a cluster module's `min_locs` depends on the
target density of each channel.

The modules themselves stay channel-agnostic and reusable: they never name a
channel. Instead, list the per-channel values as an extra column in
`single_dataset_tileparameters` (one entry per channel, aligned to `#tags`)
and reference the column from the module spec with a `$$map` command:

```python
workflow_modules_multi = {
	"single_dataset_tileparameters": {
		"#tags":    ["CD80", "CD86", "PDL1"],
		"filepath": [fp0, fp1, fp2],
		"min_locs": [10,    20,     15],      # per-channel column
	},
	"single_dataset_modules": [
		# ... load / identify / localize ...
		("smlm_clusterer", {"min_locs": ("$$map", "min_locs", 10), "radius": 4}),
	],
	"aggregation_modules": [ ... ],
}
```

The channel-to-value binding lives entirely in the tileparameters table, so
`("$$map", "min_locs", 10)` reads the value for the channel being processed.
The optional third element (`10`) is a **default**: if a deployment does not
define the `min_locs` column at all, the module still runs with the default,
so one module spec is reusable across projects that do or don't vary that
parameter. Resolution precedence at run time is *per-cell value → per-channel
value → default*.

**In the GUI**, the quickest route is straight from the parameter you want to
vary: click that parameter's **cmd** button and choose the *map* command. The
parameter's own name is offered as a ready-made per-channel column — select it
and type one value per channel in the table that appears, optionally with a
default. Reopening the **cmd** button later reopens on that mapping with the
stored values shown. The dialog's help panel explains each option and flags a
mismatched `$` / `$$` timing.

Once a parameter is bound to a per-channel column, the parameters view shows
what each channel receives on a summary line directly under that row — e.g.
`⇄ per-channel: CD80 = 10, CD86 = 20, PDL1 = 15  (default 10)` — so a mapped
parameter is recognizable at a glance instead of reading as an opaque tuple.
With many channels the line is elided; the row's tooltip always lists every
channel. Per-cell columns report how many cells have an explicit value, with
the full dataset × channel breakdown in the tooltip.

Alternatively, click **Per-Channel Params…** in the aggregation/investigation
file panel to manage all columns at once (choose *per channel* to broadcast one
value across all datasets, or *per cell* for a distinct value per dataset ×
channel), then bind each module parameter to its column with the **cmd** button
→ *map* command. Both routes edit the same underlying columns.

The dataset table — file layout, conditions, and per-channel columns/values —
is saved into the generated `start_workflow.py` and restored when that script
is reloaded into the GUI, so a workflow round-trips exactly. Per-channel values
are keyed by channel name: renaming a channel in the GUI carries its values
across, while a channel whose name no longer matches falls back to the default.

### Running a module only on some channels

Sometimes a module should run on *some* channels and not others — e.g. cluster
only the RESI channels that have single-molecule resolution, while the
diffraction-limited channels skip clustering but still share the same
aggregation (alignment) workflow.

Declare a per-channel **boolean** column (one `True`/`False` per channel) and
add the reserved `#run_on_channels` key to the module, naming that column:

```python
workflow_modules_multi = {
	"single_dataset_tileparameters": {
		"#tags":    ["RESI_1", "RESI_2", "DL_1"],
		"filepath": [fp0, fp1, fp2],
		"is_resi":  [True,   True,    False],   # per-channel boolean column
	},
	"single_dataset_modules": [
		# ... load / localize / undrift ...
		("smlm_clusterer", {"radius": 4, "#run_on_channels": "is_resi"}),
	],
	"aggregation_modules": [ ... ],   # runs on every channel as usual
}
```

At run time the module is compiled into a `conditional_branch` whose condition
reads `is_resi` per channel (`("$$map", "is_resi", False) == True`): channels
where the column is truthy run the module (`if_true`), the rest take an empty
`if_false` — a clean no-op. `#run_on_channels` is a definition-level directive
only; it never reaches the module itself.

**In the GUI**, select a single-dataset module in an aggregation/investigation
workflow and tick **"Run only on channels where column:"**, then pick (or
auto-create) the boolean column; set which channels are `True` under
**Per-Channel Params…**.

**Use it for transform modules and mind these limits:**

- The column must hold real booleans (`True`/`False`, or `0`/`1`) — a column
  that is absent or holds strings like `"true"` resolves to the `False`
  default, silently skipping the module on every channel (the runner logs a
  warning for an undeclared column).
- Best suited to modules that transform the shared state (`self.locs`) —
  clustering, filtering — so a later `save_single_dataset` simply saves
  whatever state the channel ended in and the aggregation loads that. **Do not
  restrict a module whose per-dataset *result* is referenced by name/index
  elsewhere** (via `$get_prior_result` / `$get_previous_module_result`, or from
  an aggregation module): wrapping moves its result under the
  `conditional_branch` key, so such a reference would no longer find it.
- A restricted module does not expose a resume checkpoint of its own, so a
  resumed run may re-run from an earlier point on the channels it ran.
- Any later single-dataset module and the aggregation modules must tolerate the
  channels that skipped this one (e.g. do not assume every channel was
  clustered).

## Manual → Workflow wizard

If an analysis was performed by hand in the picasso GUI, the *Tools → Manual →
Workflow…* wizard reconstructs the equivalent automated workflow so it can be
re-run and documented. Browse straight to the **manual-analysis folder** — the
one holding the saved `.hdf5` step files (e.g. `analysis_manual`). That folder
alone determines the module list and parameters.

How it works:

- **Reads the cumulative info yamls.** Every manual picasso step appends a dict
  to the `.yaml` info sidecar and a suffix to the filename, so the deepest file
  of each channel's chain records the whole ordered history. The info list is
  the authoritative source; filename suffixes corroborate it.
- **Locates the raw movies for re-localization.** The reconstructed workflow
  re-runs from the raw `.ome.tif` movies, which live in the dataset root's
  acquisition subfolders (`01_…`, `02_…`) — possibly several levels *above* the
  manual folder. The wizard auto-detects that root by walking upward and
  resolving the movies via the MicroManager naming convention (a direct lookup,
  not a recursive tree walk); the detected **raw-data folder** is shown and
  editable, and if none is found the workflow falls back to loading the manual
  localization files (flagged in the review).
- **Maps steps to modules** with a data-driven table keyed on the exact picasso
  info `"Generated by"` strings (verified against the installed picassosr). The
  single-stage localize/undrift/zfit/pick steps map to the **`picasso_*`
  picasso-set** modules (1:1 recapitulations of native picasso, for maximal
  fidelity to the manual GUI operations); clustering/density/link/filter map to
  the native both-scope modules, which are themselves 1:1 picasso wrappers and
  so remain valid in the aggregation stage. Anything it can't confidently map
  becomes a flagged `manual` placeholder — nothing is silently dropped.
- **Splits single vs. aggregation** at the first cross-channel step
  (`align_channels` / `combine_channels` / `register_channels`): everything
  before runs per channel as single-dataset modules; that step and everything
  after run in the aggregation stage.
- **Recovers per-channel parameters.** Parameters that differ across channels
  are lifted to `("$$map", …)` tile columns (see *Per-channel parameters*
  above). `find_similar` (pick-similar) thresholds that picasso does not save
  are retro-calculated from the saved picks and localizations.
- **Checks and reviews.** The reconstruction is validated with
  `validate_workflow`, and an **editable** review table shows each step as a row:
  *stage · source · file · confidence · module · parameters · notes*. The
  **file** column names the manual `.hdf5` the step first appears in (to map
  back to what you did by hand); the **module** cell is a dropdown you can change;
  **right-click a row to remove** a step; and a **channel selector** shows that
  channel's resolved parameters. Edits re-validate live, and *Apply* enables once
  nothing is unresolved. *Apply* writes the Files tree and module lists into the
  GUI; review them in the Workflow Config tab and launch from the Run tab.

**Start mode.** Manual analyses begin from a localized file (picasso Localize is
a separate GUI), so the wizard **starts downstream from the localized files** by
default — loading each channel's manual file directly and running only the steps
applied after it. Tick *Also re-localize from the raw movies* to prepend the
load-movie + localize steps (parameters recovered from the hdf5 info); that mode
needs the raw data. Non-pipeline steps (picasso's *Convert units*, *Render :
NeNA*) are skipped, and picasso's *Combine* maps to `combine_channels`.

**Progress & abort.** Reconstruction runs off the UI thread with a progress bar,
a per-channel status line and a rough ETA; the slow part is loading each
channel's localization file for the pick retro-calculation. A **Stop** button
(and the wizard's Cancel) aborts the scan between channels.

The reconstruction engine (`picasso_workflow/manual_to_workflow.py`) is Qt-free
and importable on its own; the wizard (`wizard_manual_to_workflow.py`) is the
PyQt6 front-end.

## Installation

### Prerequisites

Make sure to have (ana)conda installed. On Mac OS, open the terminal (command + space,
type "terminal" hit enter). Then, one after another execute the follwing commands
- `curl -O https://repo.anaconda.com/archive/Anaconda3-2024.09-MacOSX-x86_64.sh`
- `bash Anaconda3-2024.09-MacOSX-x86_64.sh`
- `~/anaconda3/bin/conda init`
- `conda config --remove channels defaults`
- `conda config --add channels conda-forge`
- close the terminal and reopen it, to apply the changes.

### picasso-workflow specific installation

- create a new anaconda environment: `conda create -n picasso-workflow python=3.10`
- If you want to use a local development version of picasso, install that first:
	- `cd /path/to/picasso`
	- `pip install -r requirements.txt`
- Dependencies are specified in requirements.txt, install by:
	- `cd /path/to/picasso-workflow`
	- `pip install -e .`
- Should be platform independent. Tested on MacOS Sonoma and  Windows Server.

### GPU-accelerated fitting (optional)

The GPU fit methods (`spline-mle-gpu`, and the GPU CRLB path used even by the
CPU `spline-mle` fit) need the standalone **`numba-cuda`** backend. picasso's
CUDA code runs on `numba-cuda`, **not** numba's bundled `numba.cuda`, and
nothing in the base dependencies or `picassosr` pulls it in. Install it on GPU
nodes with:

```bash
pip install -e ".[gpu]"        # numba-cuda (+ cuda-bindings) + nvidia-cuda-runtime-cu12
```

The extra also pins `nvidia-cuda-runtime-cu12`. `numba-cuda` probes the CUDA
runtime **at import time** (`getLocalRuntimeVersion` → `dlopen` of
`libcudart.so.13`/`.12`), so on a node with no system CUDA runtime the bare
`from numba import cuda` raises `DynamicLibNotFoundError` — which means `from
picasso import g5m`, `import picasso_workflow`, and even pytest collection fail
at import, *including on CPU-only nodes that never touch a GPU*. Shipping the
runtime wheel guarantees `libcudart` is discoverable; the CUDA-13 cluster driver
runs the cu12 runtime via backward compatibility, and whether a GPU is actually
used still depends on the driver and `CUDA_VISIBLE_DEVICES`. (Note: the Run
tab's CPU-only toggle sets `CUDA_VISIBLE_DEVICES=""`, which does **not** avoid
this — the import-time probe loads `libcudart` regardless of visible devices.)
The whole CUDA stack stays in this optional extra rather than the base deps
because its wheels are Linux x86_64/aarch64 only (no macOS/Windows).

**If you skip this, a GPU run does not error cleanly — it segfaults.** The
bundled `numba.cuda` crashes at CUDA-context creation on modern (CUDA 13)
drivers, so the SLURM job dies with a bare `Segmentation fault` deep in
`numba/cuda/.../safe_cuda_api_call` on the first `to_device`/fit, while
`nvidia-smi` looks perfectly healthy. If you see that, `numba-cuda` is missing
(or shadowed — see below). The Run tab exports `PYTHONFAULTHANDLER=1` by
default so the crash prints a Python→C traceback instead of dying silently.

> **`~/.local` shadowing.** A stray `pip install --user` (or a `pip install`
> that fell back to `--user` because the target env was not writable) fills
> `~/.local/lib/pythonX.Y/site-packages`, which sits on `sys.path` **ahead of
> every conda environment** — so the wrong `numba` (or any package) can be
> imported even with the right env active. SLURM job scripts export
> `PYTHONNOUSERSITE=1` (which disables user-site) so runs are immune, but
> interactive shells and the local GUI are not. Always confirm what an env
> really resolves with `PYTHONNOUSERSITE=1 python -c "import numba; print(numba.__file__)"`.
> To make shells predictable, either clear `~/.local/lib/pythonX.Y/site-packages`
> or add `export PYTHONNOUSERSITE=1` to your shell profile.

**Cluster config for GPU runs.** Installing `numba-cuda` is necessary but not
sufficient when launching from the GUI's Run tab: the generated SLURM job also
has to land on a GPU node and `module load` the CUDA toolkit. Set both in your
`config.yaml`:

- **`SlurmPartitions.<host>`** — include a GPU partition, and set
  **`SlurmDefault.partition`** to it, so the job targets GPU nodes. Otherwise it
  schedules on a CPU node and no GPU is ever visible.
- **`ClusterEnvironment.<host>.Modules`** — list the CUDA module (e.g.
  `cuda/13.0`); the job runs `module load` for each entry so libNVVM/`CUDA_HOME`
  are present. Without it, `spline-mle-gpu` has no CUDA toolkit to compile
  against.

The `ClusterEnvironment.<host>` block is optional — a job assembles with
defaults (no `module load`, no path exports) when it is absent — but GPU fitting
needs the `Modules` entry, so define it for any host you run GPU fits on. See
the bundled `picasso_workflow/config.yaml` for a worked `hpcl8XXX` example.

### Apptainer image (GUI ↔ cluster version match)

The Run tab's **Start Workflow on Cluster** path runs the workflow **inside an
Apptainer image** on a shared mount, so the cluster runs the *same*
picasso-workflow version you are driving the GUI with — not whatever host conda
env happens to be loaded. The generated `run_workflow_slurm.sh` therefore
`module load`s Apptainer and `apptainer exec`s the image instead of calling the
host `python`. Configure the shared folder in `config.yaml`:

```yaml
ClusterApptainer:
  image_dir: "/sw/picasso-workflow"   # shared mount holding the .sif images
  module: "apptainer/1.4.1"           # apptainer env module to `module load`
  bind_paths:                         # host roots bound into the container
    - "/scratch/paint"
```

The Run tab's **Apptainer image** dropdown defaults to
`picasso-workflow-<this GUI's version>.sif` and the **List** button fills it with
the `.sif` files actually present in `image_dir` (listed over the existing SSH
connection). The field is editable, so an unlisted image or an absolute path can
be typed by hand. The images are the CI build from `deploy/apptainer/paint.def`,
named by version (`.github/workflows/build-apptainer.yml`).

For heterogeneous node groups (e.g. different mounts or Apptainer versions per
cluster), add a per-cluster sub-dict keyed as in `SlurmLoginNodes`; the keys you
set there override the globals for that host, the rest fall back.

Two things to know:

- **Bind mounts.** The container only sees the host paths listed in
  `bind_paths`, so include every root the job reads (the scratch/data root,
  template dirs). A path that is not bound in is invisible to the run. The run's
  **results folder is bound automatically** (it holds the generated script, is
  the job's CWD, and receives outputs), so it need not be listed.
- **Version auto-match caveat.** The default filename can only be formed from a
  released/tagged GUI version. A development install (where `__version__` is
  `"unknown"` or a setuptools-scm dev string) leaves the default blank — pick the
  image from the dropdown in that case. GPU runs add `apptainer exec --nv`
  automatically when GPUs are requested, exposing the host NVIDIA driver (the
  CUDA toolkit lives in the image, so the `ClusterEnvironment.<host>.Modules`
  CUDA entry is not loaded in container mode).

### Cluster admin console

A separate admin GUI inspects the cluster without hand-rolled SSH — the
shared-mount Apptainer image inventory (filename, baked version, size, mtime,
and which image matches this GUI's version), the SLURM queue + recent jobs, and
image-folder disk usage. It is **cluster-admin tooling, so the main GUI hides it
by default** — launch it standalone, or enable the menu entry (below):

```bash
picasso-workflow-admin-gui          # PyQt6 window (needs the [gui] extra)
picasso-workflow-admin-cli --host clusterXXX images   # headless equivalent
picasso-workflow-admin-cli --host clusterXXX jobs
```

To also expose it from the main GUI's **Tools → Admin console…** menu, opt in
via `config.yaml`:

```yaml
AdminConsole:
  enabled: true     # default false -> the Tools menu is hidden
```

The console reads the connection + image settings from `config.yaml`
(`SlurmLoginNodes`, `ClusterApptainer`) and authenticates with the same SSH key
discovery as the Run tab, so no extra configuration is needed. (The standalone
command works regardless of the `AdminConsole.enabled` flag.)

The console's **Test runs** tab submits the tiered cluster test chain (tiers 1-3
→ tier 4 → per-template workflows → summary) **inside an Apptainer image** —
`pytest --pyargs picasso_workflow` from the image, with no cloned repo or conda
env on the login node. Point `ClusterApptainer.test_results_dir` at a cluster
scratch directory for the per-run artefacts, set the *Test data dir*
(`PW_TEST_DATA_DIR`) for tier 4 / template runs, and read `SUMMARY.txt` back
with *Fetch SUMMARY* when the summary job finishes. This needs a **test image
that carries pytest** — `picasso-workflow-test-<version>.sif` (built with the
`[dev]` extra); the tab defaults to it.

## Usage

- see examples in the folder "examples".
- if you have access, see examples in "/Volumes/pool-miblab/users/grabmayr/picasso-workflow_testdata"

### Resuming a failed or interrupted run

When a workflow fails (typically because of a wrongly set module argument),
fix the argument and re-run with resume instead of starting from scratch:

- **GUI**: tick *Continue previous run (resume)* next to the *always save*
  option before generating/launching the script.
- **API**: pass `continue_previous_runner=True` to
  `WorkflowRunner.config_from_dicts` /
  `AggregationWorkflowRunner.config_from_dicts` (the coordinators in
  `metaworkflow.py` expose it as `continue_previous_runners`).

On resume, the runner loads the previous run's `WorkflowRunner.yaml` and
decides where to restart:

1. The **frontier** is the first module that must re-run: the first one
   that did not previously succeed, *or* the first one whose parameters you
   changed since the previous run (so fixing an argument of an
   already-succeeded module re-runs it too). Parameter changes are detected
   against a pristine snapshot of the previous run's configuration
   (recorded in `WorkflowRunner.yaml`), so `$`-command resolution and
   values modules write back into their own parameters do not read as
   edits. Runs recorded before this snapshot existed are compared
   best-effort against the persisted (mutated) parameters: edits are
   detected, known module write-backs (estimated `min_gradient`, resolved
   output paths, defaults) are ignored, but *removing* a parameter is not
   noticed.
2. Walking back from the frontier, the latest module that saved
   localizations to disk becomes the **checkpoint**: its locs are loaded
   back into memory, everything up to it is skipped, and the modules after
   it re-run. Checkpoints are created by `save_single_dataset`,
   `load_dataset_localizations`, `load_datasets_to_aggregate`,
   `save_datasets_aggregated`, and by any module run with
   `save_locs: True` (or the *always save* option / `always_save` config).
   Checkpoint paths are translated across machines via the `Drivepaths`
   config, so a run can be resumed on a different machine.
3. Without any checkpoint before the frontier, the workflow still
   continues at the frontier if none of the remaining modules needs
   in-memory state from before it (file-mediated workflows, e.g.
   continuing after a `manual` step); otherwise it re-runs from scratch —
   so consider adding `save_locs: True` to expensive modules (localize,
   undrift, clustering) to keep resumes cheap.

Some state only lives in memory and cannot be restored from saved locs:
the raw movie, spot identifications, the drift trace and a loaded picasso
config. A checkpoint that would strand such a dependency (e.g. resuming
directly at `localize`, which needs the movie and identifications) is
rejected automatically and the run falls back to an earlier checkpoint or
to scratch.

### Running locally

Besides the SLURM cluster, a workflow can run directly on the local
machine: the *Run locally* tab in the GUI's Run section starts the same
generated `start_workflow.py` with the GUI's Python environment, logging
to `local_run.log` in the results folder. The live progress monitor and
the run information display (below the run sub-tabs) serve both run
modes. *Stop after current module* requests a graceful stop at the next
module boundary — the run stays resumable — while *Kill local run*
terminates the process immediately. When a module fails, its traceback
appears in the *Error details* pane next to the run information (for
local and cluster runs; local runs also fall back to the traceback
recorded in `WorkflowRunner.yaml` and to the `local_run.log` tail).

### Exploring results in the Render tab

The *Render* tab (right of *Results*) embeds the picasso Render canvas to
explore the localizations a run produced. Pick a run, and the left panel
lists its saved localization files (every `*.hdf5` under the run's module
folders); select one — or several, to overlay them as channels — and
*Render selected* shows them on the right. The embedded canvas offers
picasso Render's exploration and adjustment features: zoom (the *Zoom in* /
*Zoom out* / *Fit in view* buttons, dragging a box in the canvas, or
Ctrl+scroll), pan (right-drag), and contrast, colormap, blur method, scale
bar and per-channel display via the *Display settings* and *Channels*
buttons. Its processing features (undrift, pick, cluster, …) are
intentionally not exposed.

### Stepwise (module-by-module) development runs

When developing a new workflow, parameters are usually dialed in one
module at a time. Instead of running the whole pipeline (and failing
somewhere in the middle), run it only **up to a chosen module**, inspect
the results, adjust parameters, and step on:

1. Build the workflow in the GUI as usual.
2. Tick **Run only up to module** and pick the target module — or simply
   right-click a module in the workflow list and choose *Run up to this
   module locally* / *on cluster*.
3. Start the workflow (locally or on the cluster). It runs up to the
   chosen module and stops cleanly; the progress monitor shows the run as
   **paused** and the remaining modules as pending.
4. Inspect the module's result folder / report, adjust parameters, pick
   the next target module and start again.

Each step is a **resumed** run (the resume checkbox is forced on while
stepping), so the usual resume rules apply: previously succeeded modules
are skipped, modules whose parameters you changed re-run automatically,
and the boundary module of every step saves its localizations as a
checkpoint — the next step continues from there instead of recomputing.
Because checkpoints are plain `locs.hdf5` files (translated across
machines via the `Drivepaths` config), steps can alternate freely between
local and cluster execution — e.g. run the GPU-heavy `localize` step on
the cluster and iterate on clustering parameters locally.

For aggregation workflows the target module can sit in either phase: a
boundary in the *single-dataset* phase runs every dataset up to it and
skips the aggregation; a boundary in the *aggregation* phase runs the
single-dataset phase fully first. Stepwise runs are not available for
Investigation workflows.

In scripts, pass `stop_after` directly:

```python
# single-dataset workflow: stop after module index 2
coordinator.run_analysis(
    workflow_modules_sgl,
    continue_previous_runners=True,
    stop_after=2,
)

# aggregation workflow: phase is "single" or "aggregation"
coordinator.run_analysis(
    workflow_modules_sgl,
    workflow_modules_agg,
    continue_previous_runners=True,
    stop_after=("single", 2),
)
```

### One-click installers

Three installer scripts handle the full setup (find conda → create
environment → `pip install` → create shortcut/app bundle) in a single
double-click.

| Script | Platform | Who runs it |
|---|---|---|
| `tools/install_windows_personal.bat` | Windows | Any user — creates shortcut on your own desktop for testing |
| `tools/install_windows_allusers.bat` | Windows | Administrator — creates shortcut on every user's desktop |
| `tools/install_mac.command` | macOS | Any user — creates `~/Applications/picasso-workflow.app` |

**Windows**: double-click the `.bat` file.  The all-users variant
automatically requests elevation (UAC prompt).

**macOS**: double-click `install_mac.command` in Finder.  On first run,
macOS may block it — go to *System Settings → Privacy & Security* and
click *Open Anyway*, then double-click again.

After installation the GUI can also be launched from the terminal:

```bash
# terminal (any platform, environment activated):
picasso-workflow-gui

# or:
python -m picasso_workflow.gui
```

### Windows Server deployment — per-user desktop shortcut

On a shared Windows Server, placing a shortcut in
`C:\Users\Public\Desktop` makes it appear on **every** user's desktop
without GPO or per-user scripting.  The helper script
`tools\deploy_gui_shortcut.ps1` does this automatically.

**Prerequisites**

1. Install the package in the shared conda environment (once, by an
   administrator):
   ```powershell
   conda activate picasso-workflow
   pip install -e C:\path\to\picasso-workflow
   ```
   `pip install` reads the `[project.gui-scripts]` entry point in
   `pyproject.toml` and creates
   `<conda-env>\Scripts\picasso-workflow-gui.exe` — a native Windows
   executable that launches the GUI without a console window.

2. Verify it works interactively:
   ```powershell
   conda activate picasso-workflow
   picasso-workflow-gui
   ```

**Step 1 — Test as a normal user (no admin needed)**

Run without `-AllUsers` to create a shortcut on your own desktop only.
This lets you verify the install before involving an administrator:

```powershell
conda activate picasso-workflow
powershell -ExecutionPolicy Bypass -File tools\deploy_gui_shortcut.ps1
```

Double-click the shortcut that appears on your desktop.  If the GUI
opens correctly, the install is working.

**Step 2 — Deploy to all users (Administrator required)**

Once verified, ask an administrator to run the same script with
`-AllUsers` from an elevated prompt:

```powershell
# Option A — environment is already activated:
conda activate picasso-workflow
powershell -ExecutionPolicy Bypass -File tools\deploy_gui_shortcut.ps1 -AllUsers

# Option B — specify the environment path explicitly:
powershell -ExecutionPolicy Bypass -File tools\deploy_gui_shortcut.ps1 `
    -CondaEnvPath "C:\ProgramData\Anaconda3\envs\picasso-workflow" -AllUsers
```

This writes `C:\Users\Public\Desktop\picasso-workflow.lnk`, which
appears on every user's desktop.  Re-run after upgrading the package or
moving the conda environment.

**What the script does**

| Step | Action |
|---|---|
| 1 | Resolves the conda environment path (`$CONDA_PREFIX` or `-CondaEnvPath`) |
| 2 | Locates `Scripts\picasso-workflow-gui.exe` inside that environment |
| 3 | Without `-AllUsers`: creates shortcut on your personal desktop |
| 3 | With `-AllUsers`: creates shortcut in `C:\Users\Public\Desktop` |

No registry edits, no GPO, no per-user configuration needed.

### Site-wide default configuration (all-users installs)

When picasso-workflow is installed for all users, individual users may not
have their own `config.yaml` yet.  An administrator can place a shared
default at:

| Platform | Site config path |
|---|---|
| Windows | `C:\ProgramData\picasso_workflow\config.yaml` |
| macOS / Linux | `/etc/picasso_workflow/config.yaml` |

Config files are **deep-merged** in this priority order (highest wins):

1. Per-user — `~/.config/picasso_workflow/config.yaml`
2. Site-wide — path above
3. Bundled placeholder template — **fallback only**: used solely when neither
   a per-user nor a site-wide config exists, so its example placeholders can't
   leak into keys a real config leaves unset.

Both the per-user and the site-wide config live **outside the install folder**,
so they **survive app updates** (uninstall/reinstall) — only a config placed
*inside* the install folder is removed when you uninstall. The GUI can
open/create either for you: **Help → "Open my settings file…"** (per-user) and
**Help → "Open site-wide config (all users)…"** (site-wide; needs admin rights
to write under `C:\ProgramData` / `/etc`).

Each file only needs to contain the keys it wants to override.  For
example, a site config that sets shared cluster and Confluence defaults
while leaving everything else to the package default:

```yaml
Confluence:
  URL: "https://confluence.example.com"
  Space: "PAINT"
SlurmLoginNodes:
  hpccluster: hpcl8001
ClusterEnvironment:
  anaconda_module: "anaconda/3/2023.03"
  conda_env: "picasso-workflow"
```

Users then only need their own config if they want to override something
specific (e.g. their personal Confluence page or a different template
path).  Keys they do not specify are inherited from the site config.

To create the directory and drop in the config on Windows (elevated prompt):

```powershell
New-Item -ItemType Directory -Force "C:\ProgramData\picasso_workflow"
# then copy or create config.yaml there
```

### Confluence credentials

Confluence credentials are split into **non-secret connection settings** and
the **secret token**, and the same scheme covers all three use cases (the
pytest suite, CI, and GUI-launched workflows):

- **Non-secret settings** (`URL`, `Space`, `DefaultPage`, `Username`) live in
  `config.yaml`, in two sections:
  - `Confluence` — operational target (real workflow runs / the GUI).
  - `ConfluenceTest` — target for the pytest suite (a dedicated test space, so
    tests never write to your operational space).

  Override them per machine in your per-user `config.yaml`, or per field with
  the matching environment variables: operational
  `CONFLUENCE_URL` / `CONFLUENCE_SPACE` / `CONFLUENCE_BASE_PAGE` /
  `CONFLUENCE_USERNAME`; tests `TEST_CONFLUENCE_URL` / `TEST_CONFLUENCE_SPACE` /
  `TEST_CONFLUENCE_PAGE` / `TEST_CONFLUENCE_USERNAME`.

- **The token is *only* ever an environment variable** — never stored in
  `config.yaml`, a generated `start_workflow.py`, results files, or logs:
  - operational: `CONFLUENCE_TOKEN` (legacy alias `CONFLUENCE_BEARER`)
  - tests: `TEST_CONFLUENCE_TOKEN`

  All of them resolve through one helper,
  `picasso_workflow.confluence.resolve_confluence_credentials(profile)`.

**Where to set the token per use case**

- **Local (laptop)** — export in your shell (or `picasso_workflow/.env`, which
  is loaded automatically at import by python-dotenv).
- **Cluster** — set it so both the login node *and* SLURM jobs see it.

  > **Pitfall:** plain `export`s in `~/.bashrc` usually do **not** reach a
  > batch job. A distro-default `~/.bashrc` starts with a non-interactive
  > guard (`case $- in *i*) ;; *) return;; esac`) that `return`s before any
  > later lines run. SLURM job scripts run non-interactively, so a
  > `source ~/.bashrc` inside them bails out before reaching your exports —
  > and `--export=ALL` only carries variables that were actually *exported*
  > into the submitting environment.

  **Recommended:** keep the credentials in a dedicated secrets file,
  `~/.picasso_secrets`, that contains only `export` lines and has no
  interactivity guard, so it runs the same way in interactive and batch
  shells:

  ```bash
  cat > ~/.picasso_secrets <<'EOF'
  export CONFLUENCE_TOKEN='…'        # operational (real workflow runs)
  export TEST_CONFLUENCE_TOKEN='…'   # pytest suite
  EOF
  chmod 600 ~/.picasso_secrets
  ```

  **From the GUI (no terminal needed):** the **Doctor** tab's *Cluster secrets
  (SLURM)* panel can both *check* whether the cluster already has
  `~/.picasso_secrets` and `~/.config/picasso_workflow/.env` (and holds the
  expected keys) and *write* both files over SSH with `chmod 600` — using the
  token already configured locally, or ones you type into its masked fields. It
  targets the cluster selected in the Run tab, and never puts a token value on a
  command line or in a log.

  Both job paths source this file unconditionally
  (`[ -f ~/.picasso_secrets ] && source ~/.picasso_secrets`): the test
  tiers under `tools/cluster_tests/` and the `run_workflow_slurm.sh` scripts
  the GUI generates for `start_workflow.py`. `submit_all.sh` additionally
  submits with `--export=ALL`, so anything exported on the login node is
  carried in too.

  Alternative: a `.env` next to the installed package, loaded at
  `import picasso_workflow` by python-dotenv, which also works identically
  in interactive shells and batch jobs.
- **CI** — the runner provides only the token env var; the non-secret test
  settings come from the bundled `ConfluenceTest` section.

The GUI's Documentation Config tab shows the non-secret fields (prefilled from
`config.yaml`) but **has no token field** — it always reads `CONFLUENCE_TOKEN`
from the environment at run time.

### macOS deployment — single-user app bundle

On macOS the standard way to make a Python GUI launchable from Finder (or
pinnable to the Dock) is a `.app` bundle.  The helper script
`tools/deploy_gui_mac.sh` builds one and places it in `~/Applications/`.

**Prerequisites** — same as Windows: install the package in the conda
environment first:

```bash
conda activate picasso-workflow
pip install -e /path/to/picasso-workflow
picasso-workflow-gui   # verify it launches from the terminal
```

**Creating the app bundle (no sudo required)**

```bash
# With the environment already activated:
conda activate picasso-workflow
bash tools/deploy_gui_mac.sh

# Or with an explicit environment path:
CONDA_ENV_PATH=~/miniconda3/envs/picasso-workflow \
    bash tools/deploy_gui_mac.sh
```

The script creates `~/Applications/picasso-workflow.app`.  To make it
easily accessible:

- **Dock**: drag `~/Applications/picasso-workflow.app` onto the Dock
- **Desktop alias**: in Finder open `~/Applications`, then drag the app
  to `~/Desktop` while holding `Cmd+Alt`

**Icon** — the script converts `picasso_workflow/picasso-workflow.ico`
to the macOS `.icns` format automatically using Pillow (installed with
the package) and `iconutil` (built into macOS).  No extra tools needed.

Re-run the script after upgrading the package or moving the conda
environment.

## Testing

### Strategy at a glance

Testing is layered so that the **fast feedback you need while coding stays
local and cheap, while the slow, hardware-hungry checks run on the cluster**
and report back in one place. The selection is driven entirely by two pytest
markers — `integration` and `real_data` — so the *same* test files serve every
layer; you just change which marker expression you select.

The suite is organised in four tiers of increasing cost and fidelity:

| Tier | What it checks | Select with | Needs | Speed |
|---|---|---|---|---|
| **1 — Unit** | every module in isolation, picasso fully mocked | `pytest` (default) | nothing | seconds |
| **2 — Template validation** | snapshotted templates only reference modules that still exist | `pytest` (runs with tier 1) | nothing | seconds |
| **3 — Integration** | the real picasso pipeline on tiny bundled / synthetic data | `pytest -m integration` | `picassosr` | minutes |
| **4 — Real data** | the production pipeline on real acquisitions | `pytest -m "integration and real_data"` | `picassosr` + `PW_TEST_DATA_DIR` mounted | up to hours |

The default `addopts` deselect the `integration` mark, so a bare **`pytest` is
unit-only (tiers 1 + 2)** — that is the loop you run constantly. Everything
heavier is opt-in by marker, or runs on the cluster.

There are three entry points, in increasing order of coverage:

- **`pytest`** — local development. Runs whatever your machine can: tiers 1 + 2
  always, tier 3 if `picassosr` is installed, tier 4 if a data directory is
  configured and mounted.
- **`tools/cluster_tests/submit_all.sh`** — the cluster. Submits all four tiers
  **plus one end-to-end run of every detected template workflow**, then a
  dependent summary job condenses the whole run into a single
  `test-results/latest/SUMMARY.txt`. This is the "submit once, read one file"
  path and the only one that exercises the real templates against real data.
- **GitHub Actions** — automation. `run-unittests.yml` runs the unit tests on
  every push/PR; `run-cluster-tests.yml` runs tiers 1–3 on the cluster for
  every push/PR (tier 4 on push to `master`), surfacing the same `SUMMARY.txt`
  on the run page. See [CI / GitHub Actions](#ci--github-actions).

**Typical developer workflow**

1. While coding, run `pytest` (or `pytest -k <name>`) for the fast unit loop.
2. Touching anything in the picasso pipeline? Run `pytest -m integration`
   locally if you have `picassosr`, to catch pipeline breakage early.
3. Renamed/removed a workflow module, or changed a standard workflow? Re-run
   `python tools/snapshot_templates.py` so the committed template snapshots
   (tiers 2 & 3) stay in sync — see
   [Keeping template snapshots up to date](#keeping-template-snapshots-up-to-date).
4. Push — CI runs the unit tests and cluster tiers 1–3 automatically.
5. Before merging to `master` (or whenever you want full coverage including the
   real templates), run `tools/cluster_tests/submit_all.sh` on the cluster and
   read `test-results/latest/SUMMARY.txt`.

The rest of this section documents each tier, the cluster runner, and CI in
detail.

### Tier 1 — Unit tests

The default `addopts` deselect the `integration` mark, so a bare `pytest` is
**unit-only** — the fast loop you want while developing locally. The heavy
integration tests (real picasso pipeline) only run when you ask for them, or
on the cluster.

```bash
pytest                        # unit tests only (integration deselected)
pytest -v                     # verbose, still unit-only
pytest -m integration         # opt in to the heavy integration tests
pytest -m ""                  # run everything (clears the default filter)
```

Each module in `analyse.py` / `workflow.py` / `confluence.py` has a
corresponding unit-test file under `picasso_workflow/tests/`. Picasso is
fully mocked so these tests run anywhere without data or network access.

### Tier 2 — Template structural validation

```bash
pytest                        # included automatically in the normal run
```

`test_template_validation.py` imports every snapshotted `start_workflow.py`
from `picasso_workflow/tests/TestData/templates/` and asserts that every
module name referenced in the template exists in `AutoPicasso`. This catches
regressions where a module is renamed or removed while a production template
still references the old name. No picasso installation or data files are
required. When the templates directory is empty the test is silently skipped.

### Tier 3 — Integration tests

```bash
pytest -m integration
```

These tests run the **real picasso pipeline** against minimal bundled OME-TIFF
datasets (`picasso_workflow/tests/TestData/integration/`). Confluence
reporting is replaced by a `MagicMock` so no credentials or network access are
needed. The tests are skipped automatically if `picassosr` is not installed.

**What is tested:**

| Test | Description |
|---|---|
| `Test_A::test_01` | `load → identify → localize` on a single 30 px / 1k-frame stack |
| `Test_A::test_02` | same pipeline × 2 channels + `align_channels` aggregation |
| `test_03_undrift_rcc` | full pipeline including `undrift_rcc` on a 2 500-frame synthetic movie |
| `test_template_smoke[<name>]` | first safe modules of each snapshotted template, real data path substituted with bundled file |
| `Test_B::test_01` | same as `test_01` but with a live Confluence reporter (requires env vars below) |

The `test_03_undrift_rcc` test uses a **session-scoped synthetic movie** (2 500 frames, 128 × 128 px, ~20 Gaussian emitters on Poisson background) generated in `conftest.py`, paired with `segmentation=250` so `undrift_rcc` still gets ~10 frame segments. It does not require any external data files.

**Confluence integration** (optional, skipped when the test token is absent):

The live Confluence test needs only the **token** as an environment variable;
the non-secret connection settings come from the `ConfluenceTest` section of
`config.yaml` (see [Confluence credentials](#confluence-credentials)).

```bash
export TEST_CONFLUENCE_TOKEN=your-test-api-token
pytest -m integration
```

If your test instance differs from the bundled `ConfluenceTest` defaults, set
it once in your per-user `config.yaml`, or override individual fields with
`TEST_CONFLUENCE_URL` / `TEST_CONFLUENCE_SPACE` / `TEST_CONFLUENCE_PAGE` /
`TEST_CONFLUENCE_USERNAME`.

### Tier 4 — Real acquired-data tests

```bash
export PW_TEST_DATA_DIR=/Volumes/pool-miblab1/users/<you>/test-datasets
pytest -m "integration and real_data"
```

Or configure the path once in `~/.config/picasso_workflow/config.yaml`:

```yaml
TestData:
  directory: /Volumes/pool-miblab1/users/<you>/test-datasets
```

`test_real_data_integration.py` discovers real OME-TIFF acquisitions under
`PW_TEST_DATA_DIR` and runs the production pipeline against them. All tests
carry both the `integration` and `real_data` markers and are **skipped
automatically** when the path is not set or the directory is not mounted.

**What is tested:**

| Test | Description |
|---|---|
| `test_load_picassoconfig` | checks the picasso config referenced in `config.yaml` is readable |
| `test_minimal_pipeline_on_real_data` | `load → identify (auto net_gradient) → localize` on up to 3 real movies |
| `test_full_pipeline_undrift_on_real_data` | full pipeline including `undrift_rcc` and `save` on the first movie found |

### Keeping template snapshots up to date

Production workflow templates live on the lab network volumes and are listed
in `picasso_workflow/config.yaml` under `Templates:`. A snapshot of each
template's `start_workflow.py` is committed to the repository so that Tier 2
and Tier 3 template tests can run offline.

Run the snapshot script **on a machine that can access the pool volumes**
whenever a template is created or updated:

```bash
python tools/snapshot_templates.py
git add picasso_workflow/tests/TestData/templates/
git commit -m "update template snapshots"
```

The script copies only `start_workflow.py` (the workflow module list). File
lists (`src_loc.yaml`) that contain absolute paths to acquired data are
intentionally excluded from the repository.

### Running all tiers on the SLURM cluster

The scripts in `tools/cluster_tests/` let you run the full test suite as
a SLURM job chain.  Later stages start only if the previous one passed
(`--dependency=afterok`), so a Tier 1 failure automatically cancels the
rest without wasting compute time.

Tiers 1-3 (unit + template validation + synthetic-data integration) run in a
**single** job (`tiers1_3.sbatch`): the unit tier gates the integration tier
*inside* the job, so the whole thing costs one queue wait and one conda-env
bootstrap instead of two. Each detected template workflow is also submitted
as its own end-to-end job, and a final **summary job** (`afterany` on
everything) condenses the whole run into a single `SUMMARY.txt` — so you
submit one command and read one file.

```
submit_all.sh
    │
    ├─► [job A] tiers1_3.sbatch       unit + template validation, then
    │                                 integration (synthetic + bundled data);
    │                                 unit tier gates integration in-job
    │         afterok:A ↓
    ├─► [job C] tier4.sbatch          real acquired data (skips if not mounted)
    │
    ├─► [job T1..Tn] <template>/run_workflow_slurm.sh
    │                                 one end-to-end run per detected template
    │                                 (afterok:A; only if PW_TEST_DATA_DIR set)
    │         afterany: A,C,T1..Tn ↓
    └─► [job S] summary.sbatch        writes SUMMARY.txt + summary.json
```

#### Prerequisites

Before the first run, make sure the following are in place on the cluster:

1. **Project is checked out** (or accessible via a network path) on the
   cluster, e.g.:
   ```bash
   git clone <repo-url> ~/picasso-workflow
   ```
2. **`picasso-workflow` conda environment is installed** on the cluster.
   Follow the same steps as [Installation](#installation):
   ```bash
   conda create -n picasso-workflow python=3.10
   conda activate picasso-workflow
   cd ~/picasso-workflow
   pip install -e .
   ```
   Verify: `python -c "import picasso; import picasso_workflow; print('OK')`
3. **Module name matches** — the `.sbatch` files load
   `anaconda/3/2023.03`.  Check what is available on your cluster with
   `module avail anaconda` and edit the `module load` line if needed.
4. **Pool volumes are mounted on compute nodes** (Tier 4 only) — ask your
   cluster administrator.  Tier 4 tests skip gracefully if the directory
   is not accessible, so this is only needed for real-data coverage.

#### Submitting the test chain

SSH to the cluster login node, navigate to the project, and run
`submit_all.sh`:

```bash
ssh clusterXXX
cd ~/picasso-workflow

# Tiers 1–3 (no real data required):
tools/cluster_tests/submit_all.sh

# All four tiers — option A: set the env var for this session
export PW_TEST_DATA_DIR=/path/to/real/datasets
tools/cluster_tests/submit_all.sh

# All four tiers — option B: path already in ~/.config/picasso_workflow/config.yaml
tools/cluster_tests/submit_all.sh   # no env var needed
```

**How `PW_TEST_DATA_DIR` is resolved** (same rule locally and on the cluster):

The `network_test_data` fixture checks these sources in order, stopping at the first non-empty result:

1. `PW_TEST_DATA_DIR` environment variable
2. `TestData → directory` in `~/.config/picasso_workflow/config.yaml`
3. _(skip — no path configured)_

On most HPC clusters the home directory is NFS-mounted and shared between login nodes and compute nodes, so `~/.config/picasso_workflow/config.yaml` is the same file everywhere.  If you have already set `TestData.directory` there for local Tier 4 runs, the cluster jobs pick it up automatically without any extra env var.  The env var is only needed if you want to override the config for a specific run.

The script prints all job IDs, a ready-made `squeue` command, and where the
final report will appear:

```
Project directory: /home/you/picasso-workflow
Results directory: /home/you/picasso-workflow/test-results/20260608_..._master_b9e6d95

Submitted Tiers 1-3 (unit+template+integration):  job 12345
Submitted Tier 4  (real data):          job 12347  (depends on 12345)
Submitted template run:                 job 12350  (.../templates/eva-full)
Submitted template run:                 job 12351  (.../templates/basic-loc)
Submitted summary (report):             job 12352  (depends on all above)

Monitor:  squeue -j 12345,12347,12350,12351,12352
Tail log: tail -f test-results/.../tiers1_3_12345.log
Report:   test-results/.../SUMMARY.txt  (written when summary job 12352 finishes)
          → also reachable at test-results/latest/SUMMARY.txt
```

#### Monitoring progress

```bash
# Live queue view (refreshes every 2 s):
watch -n 2 squeue -j 12345,12347

# Tail the log of the running tiers-1-3 job:
tail -f test-results/tiers1_3_12345.log
```

Common SLURM job states:

| State | Meaning |
|---|---|
| `PD` | Pending — waiting in the queue or for dependency |
| `R` | Running |
| `CG` | Completing — cleaning up |
| `CD` | Completed successfully (exit 0) |
| `F` | Failed (non-zero exit — pytest reported failures) |
| `CA` | Cancelled — a dependency failed, so this tier was skipped |

If the tiers-1-3 job shows `F`, Tier 4 will show `CA` — look at the
`tiers1_3_<jobid>.log` to find the failing test. (A unit-tier failure makes
the job exit before the integration tier runs, so no `tier3_*.xml` is
written in that case.)

#### Reading the results

**Start with `SUMMARY.txt`.** Each run gets its own timestamped directory
under `test-results/` (gitignored), and `test-results/latest` always points
at the newest one. The summary job writes a single consolidated report there
once everything finishes:

```bash
cat test-results/latest/SUMMARY.txt
```

```
======================================================================
 picasso-workflow cluster test summary
======================================================================
run_id:     20260608_..._master_b9e6d95
OVERALL: FAIL   (2/3 tiers passed, 1/2 template workflows ran through)

 Pytest tiers
 TIER       JOB    STATE      TESTS PASS FAIL SKIP  RESULT
 tier1_2    12345  COMPLETED    210  208    0    2  PASS
 tier3      12345  COMPLETED     18   17    1    0  FAIL
 tier4      12347  COMPLETED      3    0    0    3  PASS (all skipped)
   tier3 failures:
     - test_z_integration.py::Test_A::test_02_minimal_channel_align

 Template workflows (end-to-end runs)
 Ran through: 1 / 2
 NAME                     JOB    STATE      ERR  RESULT
 eva-full                 12350  FAILED       4  FAIL
 basic-loc                12351  COMPLETED    0  PASS
   eva-full: job state FAILED, 4 error line(s) in logs
     log: .../templates/eva-full/logs/picasso-workflow-job12350-rank0.log
```

The headline line answers the two questions at a glance: did each tier pass,
and **how many detected template workflows ran through** (verdict =
SLURM job `COMPLETED` *and* no `ERROR`/`Traceback` lines in that job's logs).
The summary job's own exit code is 0 on overall PASS, 1 otherwise.

Need a snapshot before the run finishes? Run the summarizer by hand against
any run directory (it reads whatever artefacts exist so far):

```bash
python3 tools/cluster_tests/summarize.py test-results/latest
```

Underlying artefacts, if you need to drill in, all live in the same dir:

```
test-results/<run_id>/
    SUMMARY.txt          # consolidated report (read this first)
    summary.json         # same data, machine-readable
    run_info.txt         # run metadata + job IDs
    jobs.tsv             # job manifest the summarizer reads
    tiers1_3_12345.log   # full pytest output (both tiers) + SLURM bookkeeping
    tier1_2_12345.xml    # unit + template JUnit XML (machine-readable)
    tier3_12345.xml      # integration JUnit XML (same job as tier1_2)
    tier4_12347.log / .xml
    summary_12352.log    # the report, echoed by the summary job
# Each template workflow's own logs stay next to the template:
#   <PW_TEST_DATA_DIR>/.../<template>/logs/picasso-workflow-job<jid>-rank*.log
```

#### Resubmitting a single stage

If only one stage needs to be re-run (e.g. after a bug fix):

```bash
cd ~/picasso-workflow

# Re-run tiers 1-3 (unit + template + integration) only:
sbatch --export=ALL,PW_PROJECT_DIR="$(pwd)" \
       tools/cluster_tests/tiers1_3.sbatch

# Re-run Tier 4 with real data:
export PW_TEST_DATA_DIR=/path/to/real/datasets
sbatch --export=ALL,PW_PROJECT_DIR="$(pwd)" \
       tools/cluster_tests/tier4.sbatch
```

#### Adapting to a different cluster

All cluster-specific settings are at the top of each `.sbatch` file.
Things you may need to change:

| Setting | Location | Default |
|---|---|---|
| Anaconda module name | `module load …` line | `anaconda/3/2023.03` |
| Conda env name | `conda activate …` line | `picasso-workflow` |
| Memory / CPUs / time | `#SBATCH` directives | per-file defaults |
| Partition / QOS | add `#SBATCH --partition=…` | _(none — cluster default)_ |

### Adding a new workflow module

When adding a module, make sure all tiers remain green:

1. Add unit tests to `test_analyse.py` and `test_confluence.py` (mocked).
2. Re-run `pytest` — Tier 1 and Tier 2 must pass.
3. Run `pytest -m integration` — Tier 3 must pass.
4. If any snapshotted template uses the renamed/removed module, update
   `standard_singledataset_workflows.py` or `standard_aggregation_workflows.py`
   and re-run `python tools/snapshot_templates.py`.
5. On a lab machine with `PW_TEST_DATA_DIR` set, run
   `pytest -m "integration and real_data"` — Tier 4 must pass.

## CI / GitHub Actions

Two GitHub Actions workflows run automatically on every push and pull request
to `master` and `develop`.

| Workflow file | Runner | What it runs | When |
|---|---|---|---|
| `run-unittests.yml` | Windows self-hosted | `pytest` (all mocked unit tests) + coverage | every push / PR |
| `run-cluster-tests.yml` | Linux self-hosted on cluster | SLURM Tiers 1–3 (unit + template + integration) | every push / PR |
| `run-cluster-tests.yml` | Linux self-hosted on cluster | SLURM Tier 4 (real data) | push to `master` only |

### How the cluster CI workflow works

`run-cluster-tests.yml` runs on a self-hosted runner registered on the
cluster login node.  It submits individual `sbatch` jobs (the same scripts
used manually via `submit_all.sh`) and polls `squeue` until they finish,
then checks exit codes via `sacct`.

Once the jobs finish, each CI job runs the same
`tools/cluster_tests/summarize.py` used by `submit_all.sh` to render a
consolidated `SUMMARY.txt`.  The report is written into the **GitHub Actions
run page** (the job summary, so PASS/FAIL and any failing test names are
visible without downloading anything) and uploaded as a workflow artifact
alongside `summary.json` and the JUnit XML.  Because the `tiers-1-3` and
`tier-4` jobs run separately, each publishes its own report slice.

> The CI does not submit the per-template end-to-end workflow runs (those
> need `PW_TEST_DATA_DIR` and add hours of walltime), so the report's
> "Template workflows ran through" section is empty in CI.  Run
> `submit_all.sh` on the cluster with `PW_TEST_DATA_DIR` set to exercise and
> report on those.

```
GitHub Actions runner (login node)
    │
    ├─ sbatch tiers1_3.sbatch ──► compute node  [unit + template + integration,
    │       afterok ↓                            ≤45 min; unit gates integration]
    │       (on push to master only)
    └─ sbatch tier4.sbatch    ──► compute node  [real data,       ≤12 h  ]
```

### Setting up the cluster self-hosted runner

This only needs to be done once per cluster.  Run all commands on the
**cluster login node** that has access to `sbatch`.

**1. Register the runner in GitHub**

Go to the repository → *Settings* → *Actions* → *Runners* →
*New self-hosted runner*.  Select **Linux / x64** and follow the
displayed download and configuration commands.

When the interactive `config.sh` script asks for labels, enter:

```
self-hosted,linux,cluster
```

These three labels are what `run-cluster-tests.yml` uses to select this
runner (`runs-on: [self-hosted, linux, cluster]`).

**2. Install the runner as a persistent service**

So the runner survives SSH session disconnects and cluster reboots:

```bash
cd ~/actions-runner          # or wherever you installed it
sudo ./svc.sh install        # installs a systemd service
sudo ./svc.sh start
sudo ./svc.sh status         # should show "active (running)"
```

If you do not have `sudo` on the login node, use a `screen` or `tmux`
session as a fallback:

```bash
screen -S gh-runner
cd ~/actions-runner
./run.sh
# Ctrl-A D to detach
```

**3. Verify SLURM is on the runner's PATH**

The runner process inherits the environment of the user who started it.
Check that `sbatch`, `squeue`, and `sacct` are accessible:

```bash
which sbatch squeue sacct
```

If not, add the SLURM `bin` directory to `~/.bashrc` (or `~/.profile`
for non-interactive sessions) and restart the runner service.

**4. Ensure the conda environment exists**

The `.sbatch` scripts activate the `picasso-workflow` conda environment.
Follow the [Installation](#installation) steps on the cluster if you
have not done so already, then verify:

```bash
conda activate picasso-workflow
python -c "import picasso; import picasso_workflow; print('OK')"
```

If the module name `anaconda/3/2023.03` used in the `.sbatch` files does
not exist on your cluster, edit the `module load` line in each file
(`tools/cluster_tests/tiers1_3.sbatch`, `tier4.sbatch`).

### Enabling Tier 4 real-data tests in CI

Tier 4 runs only on push to `master` and requires the path to the real
acquired-data directory.  Set it as a repository-level Actions variable
(not a secret — it is a plain path):

*Settings → Secrets and variables → Actions → Variables → New repository variable*

| Name | Example value |
|---|---|
| `PW_TEST_DATA_DIR` | `/fs/pool-miblab1/users/you/test-datasets` |

The path must be accessible on the cluster compute nodes (pool volumes
must be mounted there).  If the variable is not set or the directory is
not mounted, all `real_data` tests are skipped automatically and the CI
job still passes.

### Artifacts

After each run, JUnit XML reports are uploaded as workflow artifacts:

- **`cluster-test-results-tier1-3`** — `tier1_2_<jobid>.xml` and `tier3_<jobid>.xml`
- **`cluster-test-results-tier4`** — `tier4_<jobid>.xml` (master pushes only)

Download them from the *Actions* tab → select a run → *Artifacts* section.

## Releasing

Versions are derived automatically from git tags by
[setuptools-scm](https://github.com/pypa/setuptools_scm).
There are no version numbers to edit in any file — **the tag IS the
version**.  After `pip install -e .`, the current version is always
accessible at:

```python
import picasso_workflow
print(picasso_workflow.__version__)
```

Between tagged commits the version looks like `1.2.3.dev4+gabcdef`
(commits since tag + short hash).  On an exact tag it is just `1.2.3`.

### Release workflow

```
develop:  A──B──C──D          (feature work, tests pass)
                    \
master:              M──[tag v1.2.3]
                    /
develop (synced):  M
```

**1. Finish and test on `develop`**

Make sure all CI checks pass on `develop` before touching `master`.

**2. Merge `develop` → `master`**

```bash
git checkout master
git merge --no-ff develop      # --no-ff keeps the merge commit
git push origin master
```

Or open a pull request and merge it on GitHub.

**3. Tag the release on `master`**

```bash
git checkout master             # (already there)
git tag v1.2.3                  # annotated tags are fine too: git tag -a v1.2.3 -m "v1.2.3"
git push origin v1.2.3
```

Tag format must be `vMAJOR.MINOR.PATCH` (e.g. `v1.2.3`).

Pushing the tag triggers `release.yml` (installers → GitHub Release), and the
published release in turn triggers `build-apptainer.yml` to build and attach the
`picasso-workflow-[test-]<version>.sif` images. **For that chain to fire
automatically, the repo must have a `RELEASE_PAT` secret** (a fine-grained PAT
with this repo's *Contents: write*). GitHub suppresses workflow triggers for
events raised by the default `GITHUB_TOKEN`, so without the PAT the release still
publishes but the `.sif` build does not start — kick it off by re-publishing the
release (toggle its draft state) or running `build-apptainer.yml` via
*workflow_dispatch* with the tag as `pw_ref`.

**4. Sync `develop` back to `master`**

```bash
git checkout develop
git merge master                # fast-forwards develop to the merge commit
git push origin develop
```

This is a fast-forward (no new commit), so `develop` and `master` now
point to the same commit and are in sync for the next cycle.

### Choosing a version number

Follow [Semantic Versioning](https://semver.org):

| Change | Example bump |
|---|---|
| Bug fix, small patch | `v1.2.2` → `v1.2.3` |
| New feature, backwards-compatible | `v1.2.3` → `v1.3.0` |
| Breaking change | `v1.3.0` → `v2.0.0` |

### First release (no tags yet)

Until the first tag is pushed, the version reported is `0.0.0.dev0`.
Create the initial tag on `master` after the first merge:

```bash
git checkout master
git tag v0.1.0
git push origin v0.1.0
```

## Contributing

- Install pre commit hooks:
	- `pip install pre-commit` (if not already installed by requirements in pyproject.toml / pip install -e)
	- `cd GitHub/picasso-workflow`
	- `pre-commit install`
	- Now, before commit via git, the hooks will run through and check code and style
	- optionally, the hooks can be run manually: `pre-commit run --all-files`
- For adding new workflow modules, create a new branch (feature/newmodule),
and add new modules to:
	- util/AbstractModuleCollection
	- analyse/AutoPicasso
	- confluence/ConfluenceReporter
	- tests/test_analyse
	- tests/test_confluence
- make sure unit tests run through smoothly (see [Testing](#testing) for the full test workflow):
	- `cd GitHub/picasso-workflow`
	- `pytest -v`                  # unit + template validation
	- `pytest -m integration`      # full integration tests (requires picassosr)
- Please adhere to PEP code style and send pull request when done.

## License

This project is licensed under the [MIT License](LICENSE).
