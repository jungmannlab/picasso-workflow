# Changelog

All notable changes to picasso-workflow are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions are derived from git tags by setuptools-scm, so entries are collected
under `[Unreleased]` until a tag is cut.

This file was started after v0.5.6; earlier history is in the git log.

## [Unreleased]

### Changed
- **Require `picassosr>=1.0.0rc2`** (was `rc1`). Verified against rc2: the
  picasso contract test and the full suite (incl. the real-picasso integration
  tests) pass with no API changes. (`pyproject.toml`)
- **Windows installer: the post-install step now runs in a visible console
  with live progress.** The lengthy `pip install` (which downloads several
  hundred MB -- PyQt6, numba, scipy, ...) previously ran in constructor's
  hidden console, so the NSIS bar sat still for minutes and looked hung. It now
  runs in a titled console window (`start /wait`) with pip's progress bar forced
  on, so the user sees it working; a full `pip-install.log` is kept in the
  install folder for diagnosis. (`release/post_install.bat`)

### Fixed
- **Windows installer: uninstalling now removes the Start Menu and Desktop
  shortcuts.** They live outside the install prefix, so the uninstaller's
  `RMDir /r <prefix>` left them behind as dead icons. `create_shortcuts.vbs`
  now records each `.lnk` it creates (using the authoritative `SpecialFolders`
  paths, so a OneDrive/roaming-redirected Desktop is handled) in
  `installed-shortcuts.txt`, and `pre_uninstall.bat` deletes exactly those at
  uninstall. (`release/create_shortcuts.vbs`, `release/pre_uninstall.bat`)

## [0.10.0] - 2026-12-08

### Added
- **New `picasso_pick_fiducials` module** -- the picasso-native analogue of
  `find_gold`. Wraps `picasso.imageprocess.find_fiducials` (Render > Tools >
  Pick Fiducials): renders the localizations, detects the dense persistent
  regions fiducial markers produce, and saves the fiducial localizations to an
  hdf5 that `undrift_from_picked` / `align_channels` can consume as picked-locs
  (plus a non-fiducial file, and an optional `remove` to keep only the
  non-fiducial locs). Unlike `find_gold`'s blinking-kinetics picker this is
  image-density-based, so the two may select somewhat different markers -- it
  is offered alongside `find_gold`, not as a replacement. It warns when no
  fiducials are found rather than silently writing an empty file.
  (`picasso_workflow/picasso_set/analyse_picks.py`, `params.py`, `modulespec.py`)
- **The module palette is searchable:** the module dropdown is editable, so
  typing any substring of a module name filters it live (e.g. `gol` ->
  `find_gold`). (`picasso_workflow/gui.py`)
- **A module is auto-added on the first parameter change** while composing it,
  so a forgotten "Add module" click no longer loses the edit. The module then
  switches to edit mode, so a second parameter change updates it in place
  rather than adding a duplicate. (`picasso_workflow/gui.py`)

### Changed
- **Render tab: the data-selection tree starts collapsed** (expand to drill in).
  (`picasso_workflow/render_tab.py`)

## [0.9.0] - 2026-12-07

### Added
- **The `dbscan` module supports a 3D `radius_z` (nm).** Previously it clustered
  isotropically (one `radius` in x, y and z), which under-clusters 3D data (e.g.
  after `zfit`), where astigmatism precision is ~2-3x worse in z than xy. An
  optional `radius_z` (nm) is forwarded to picasso's `clusterer.dbscan`
  (ellipsoidal neighbourhood); absent -> unchanged isotropic behaviour. This is a
  correctness knob, not a performance one -- `dbscan` wraps sklearn DBSCAN and
  does not scale to millions of localizations; for large data use
  `smlm_clusterer` / `picasso_smlm_cluster` (KDTree, O(n)).
  (`picasso_workflow/analyse.py`)
- **Module-aware SLURM memory estimation for the "Suggest resources" button.**
  The estimator sizes each module's working set and suggests the peak -- the
  resident localization table plus the single hungriest module, since modules
  run sequentially (not the sum). Terms cover the core-scaled `identify` /
  `localize` stage, full-FOV `render`, and neighbour-graph / near-quadratic
  clustering (including the `picasso_*` twins). The clustering estimate scales
  up with the chosen radii (`radius_xy**2 * radius_z`) and is tunable per site
  via `SlurmDefault.cluster_bytes_per_loc` for consistently dense data; the
  notes name the driving module and warn that clustering memory is
  density-dependent. The per-worker and clustering figures are calibrated
  against real `sacct MaxRSS`. (`picasso_workflow/resource_estimation.py`,
  `picasso_workflow/manual_to_workflow.py`,
  `picasso_workflow/config_template.yaml`)

### Changed
- **`density` and `link_locs` radii are now in nanometres**, aligning their
  length unit with `dbscan` / `smlm_clusterer` (all nm). Previously
  `density.radius` and `link_locs.d_max` were multiplied by the pixel size
  internally (a picasso-0.11->1.0 back-compat shim treating the value as camera
  pixels). **Breaking for templates still passing pixels:** multiply the old
  value by the pixel size to keep the same physical radius.
  (`picasso_workflow/analyse.py`)
- **Parameter documentation updated for the nm / `radius_z` changes:** the
  `dbscan` GUI schema and `AbstractModuleCollection` contract document the
  optional 3D `radius_z` (nm); `link_locs` `d_max` and `density` radius are
  documented as nm. (`picasso_workflow/gui.py`, `picasso_workflow/util.py`)

### Deprecated
- **Legacy single-dataset modules with a picasso-native twin now log a
  deprecation warning** naming the `picasso_*` replacement when they run
  (`dbscan`->`picasso_dbscan`, `hdbscan`->`picasso_hdbscan`,
  `smlm_clusterer`->`picasso_smlm_cluster`, `density`->`picasso_density`,
  `link_locs`->`picasso_link`, `nneighbor`->`picasso_nneighbor`,
  `zfit`->`picasso_zfit`, `undrift_aim`->`picasso_undrift_aim`,
  `undrift_rcc`->`picasso_undrift_rcc`). The legacy modules still run; those
  without a clean 1:1 native twin (e.g. the custom `render`, `align_channels`)
  are intentionally not deprecated. (`picasso_workflow/workflow.py`)

### Fixed
- **Manual->Workflow wizard now emits `density.radius` / `link_locs.d_max` in
  nm** to match the nm unification. It had converted the manual nm values to
  camera pixels for the old convention, producing a value ~`pixelsize`x too
  small; picasso-1.0 keys now pass through, legacy px keys convert px->nm.
  (`picasso_workflow/manual_to_workflow.py`)
- **Confluence report labels corrected for the nm change:** the `link_locs`
  report labelled `Maximum Distance` as `[px]` (now `[nm]`), the `density`
  report's `Radius` had no unit (now `nm`), and the `dbscan` report now also
  shows `radius_z`. (`picasso_workflow/confluence.py`)

## [0.8.21] - 2026-12-04

### Added
- **Site-wide policy to disable local job execution.** An admin can set
  `AllowLocalExecution: false` in the all-users config
  (`C:\ProgramData\picasso_workflow\config.yaml` / `/etc/picasso_workflow/
  config.yaml`) to force cluster-only runs on a managed/shared machine. The
  flag is read **only** from the site config (via `allow_local_execution()`),
  so a per-user config cannot re-enable it. When off, the GUI's "Run locally"
  tab shows a notice and its Start button is disabled. It is also enforced in
  the **workflow engine** (`WorkflowRunner.run` / `AggregationWorkflowRunner.run`):
  a non-container run is refused, so re-running the persisted `start_workflow.py`
  or calling the runner API on a managed machine is blocked too — cluster runs
  (inside the Apptainer image) are exempt. Defaults to `true` (allowed); unset /
  no site config is a no-op everywhere. (`picasso_workflow/__init__.py`,
  `picasso_workflow/workflow.py`, `picasso_workflow/gui.py`,
  `picasso_workflow/config_template.yaml`)
- **GUI can open/create the site-wide config, and docs clarify configs survive
  updates.** The per-user (`~/.config/picasso_workflow/config.yaml`) and
  site-wide (`C:\ProgramData\picasso_workflow\config.yaml` / `/etc/...`) configs
  live *outside* the install folder, so they already survive uninstall/
  reinstall (version updates) — only a config placed *inside* the install
  folder is removed on uninstall. Previously only the per-user file had a GUI
  entry point, so the site-wide file was set up by hand (where it's easy to
  misplace inside the install folder). A new **Help → "Open site-wide config
  (all users)…"** action opens it, creating a fully-commented template at the
  correct surviving path if missing (and, where writing `C:\ProgramData` / `/etc`
  needs admin rights, shows the exact path + an elevated command instead of
  failing). README's config-location docs updated accordingly (and the merge
  order now reflects the placeholder template being a fallback only).
  (`picasso_workflow/gui.py`, `README.md`)
- **Doctor tab: a "Test SSH connection" button for the cluster.** Previously the
  only way to check whether a cluster login node was reachable over SSH *at all*
  was to open "Set up SSH connection…", and "Check cluster" tested the secret
  *files* (which already presupposes SSH works) — an unclear layout. The cluster
  box now has a dedicated connectivity row under the cluster selector: **Test
  SSH connection** (runs a trivial `hostname` over SSH to the selected node and
  reports reachable / auth-failed / unreachable, naming the host) next to **Set
  up SSH connection…** (to fix it if the test fails), visually separated from the
  secret-file Check/Upload actions below. (`picasso_workflow/doctor_tab.py`)
- **Selecting a workflow template reports its outcome in the status bar.**
  Template loading used to be silent: a template whose folder didn't exist on
  this machine (e.g. a macOS `/Volumes` path in a config migrated to Windows),
  or that held no `start_workflow.py` / `src_loc.yaml`, left the file list,
  modules, and workflow type empty with no hint why. The status bar now says
  which it is — *"folder not found — <path>"* (with a reminder to reload
  settings after editing config.yaml), *"nothing to load in <folder>"*, or
  *"Loaded template '<name>'"*. (`picasso_workflow/gui.py`)
- **The `PicassoParameters` config / z-calibration mounts are auto-bound for
  cluster runs.** The GUI already auto-binds the results folder and input-file
  dirs, but the picasso-config / z-calibration paths come from `CONFIG`
  (not module parameters) and routinely live on a mount the GUI machine can't
  see — so they were never collected and the containerized run failed with
  `FileNotFoundError`. Their directories are now added to the Apptainer
  `--bind` list through the same "bind if present on the run machine" gate as
  the other input files (a stale/typo'd path is skipped rather than aborting
  the whole job on a non-existent bind). (`picasso_workflow/gui.py`)
- **Cluster runs now name an un-bound Apptainer mount in the error log.** A file
  on a host mount not listed in `ClusterApptainer.bind_paths` (and not among the
  auto-bound results/input dirs — e.g. a `PicassoParameters.config` path) is
  invisible inside the container and fails with a bare `FileNotFoundError` deep
  in a module — cryptic unless you already know it's about bind mounts. When a
  module fails on a missing **absolute** path while running inside Apptainer,
  the log now emits a loud `APPTAINER BIND MOUNT: '<path>' is not reachable …
  add its root to ClusterApptainer.bind_paths` line pointing straight at the
  cause and fix. (`picasso_workflow/module_runtime.py`)

### Removed
- **Dropped the dead `ClusterEnvironment` conda/module keys.** `pw_module`,
  `anaconda_module`, and the top-level `conda_env` (and the `use_pw_module`
  switch) were pre-Apptainer leftovers no longer read by any code —
  containerized cluster runs take their interpreter/env from the `.sif` image,
  and the legacy host-conda path uses the per-cluster `ClusterEnvironment.<host>`
  keys (`Modules`, `CondaEnv`, …). Removed them from the bundled
  `config_template.yaml` (so they're not copied into new configs) and deleted
  the matching commented-out code. (`picasso_workflow/config_template.yaml`,
  `picasso_workflow/slurm_submit.py`, `picasso_workflow/gui.py`)

### Fixed
- **Uninstalling (Windows) no longer triggers a surprise restart.** The
  constructor-generated NSIS uninstaller removes the whole install prefix with
  `RMDir /r /REBOOTOK`; if the GUI was still running, its `python.exe` / DLLs
  under the prefix were locked, so Windows scheduled a delete-on-reboot and
  flagged a required restart (hit when uninstalling to upgrade). A
  `pre_uninstall.bat` hook now closes a running GUI
  (`taskkill /F /T /IM picasso-workflow-gui.exe`, with a window-title fallback)
  before deletion, so nothing is locked and the uninstall completes with no
  pending reboot. (Takes effect for installs of this version onward -- the hook
  ships inside each install.) (`release/pre_uninstall.bat`,
  `release/construct.yaml`)

## [0.8.20] - 2026-11-30

### Added
- **Confluence TLS now verifies against the OS trust store, with a
  `ConfluenceVerifySSL` escape hatch.** A Confluence "Test connection" to an
  internal server could fail with `SSLError: certificate verify failed`
  (e.g. `certificate has expired`) even though the server opens fine in a
  browser -- because `requests` verified against the bundled `certifi` CA list
  rather than the OS trust store the browser uses. The package now routes TLS
  verification through the OS trust store (`truststore`, injected at import;
  falls back to `certifi` if unavailable), so an internal CA trusted by the OS
  (Windows Update / group policy) is honored. For a server whose certificate is
  genuinely broken/expired, set `ConfluenceVerifySSL: false` in `config.yaml`
  (or `CONFLUENCE_VERIFY_SSL=false`) to skip verification (INSECURE, last
  resort); for an internal CA, add it to the OS trust store rather than
  disabling verification. The OS-trust-store injection is process-global; set
  `PW_DISABLE_OS_TRUSTSTORE=1` to fall back to `certifi` on a host whose OS
  store is incomplete. The Doctor tab shows which backend is active.
  (`picasso_workflow/__init__.py`,
  `picasso_workflow/confluence.py`, `picasso_workflow/doctor_tab.py`,
  `picasso_workflow/config_template.yaml`, `pyproject.toml`)

### Changed
- **The bundled placeholder `config_template.yaml` is now a fallback only.** It
  is loaded solely when there is no bundled `config.yaml` AND neither a
  site-wide nor a per-user `config.yaml` exists. Previously the template was
  always the lowest merge layer, so its placeholder values (a blank
  `Confluence.URL`, a `clusterXXX` login node, `"/local/path/to/template"`)
  leaked into any key the real config happened to leave unset -- "spiking" the
  effective configuration with example junk. The real bundled `config.yaml`
  (the gitignored dev-checkout base config, which holds real values such as
  `Templates`) is unaffected: it is still always loaded as the base layer when
  present, with site/per-user configs merged on top. When only placeholder
  defaults would apply, code-level defaults now supply anything a real config
  omits -- the cluster-config panel reads `SlurmDefault` / `SlurmLoginNodes`
  defensively (`CONFIG.get(...)`) so a config that omits them no longer crashes
  GUI construction. (`picasso_workflow/__init__.py`, `picasso_workflow/gui.py`)

### Fixed
- **The workflow-template dropdown reloads on every pick.** It was wired to
  `currentTextChanged`, which only fires when the selected text *changes*. So
  after loading a template, then selecting a results folder (the dropdown still
  shows that template), clicking the same template again to reload it was a
  silent no-op. It is now wired to `textActivated`, which fires on every user
  selection -- including re-picking the item already shown -- while still not
  firing on programmatic repopulation (a live config reload restoring the
  selection). (`picasso_workflow/gui.py`)
- **Seeding the per-user `config.yaml` no longer clobbers group-wide settings
  it should inherit.** When seeding from the template, a top-level block the
  site-wide config sets was commented out *whole*; so a group-wide
  `Confluence.URL` set site-wide could not be inherited without also forcing the
  user to re-enter per-user fields. Commenting is now sub-key aware: only the
  exact sub-keys the site config provides (e.g. `Confluence.URL`) are commented,
  leaving per-user fields (`Space`, `Username`, `DefaultPage`) active and
  editable. Blocks whose sub-keys don't line up with the template's placeholders
  (e.g. `SlurmLoginNodes` keyed by real hostnames) are still commented whole, so
  no placeholder leaks through. A `Username` field was added to the template's
  `Confluence` block. (`picasso_workflow/__init__.py`,
  `picasso_workflow/gui.py`, `picasso_workflow/config_template.yaml`)

## [0.8.19] - 2026-11-27

### Fixed
- **The GUI fits small / remote-desktop screens.** The tab contents (Workflow
  Config, Documentation Config, Run → cluster/local, Results) are now wrapped in
  scroll areas, so the window can shrink well below the content's natural height
  and the lower controls stay reachable by scrolling instead of being clipped
  off-screen. The window also opens no larger than the available screen (e.g. a
  13" laptop over Remote Desktop) and can be resized small. (`picasso_workflow/gui.py`)

## [0.8.18] - 2026-11-27

### Added
- **`ShowUpdateBanner` config toggle to hide the in-app update banner.** On an
  all-users install a non-admin user can't apply an in-place update, so the
  "update available / Update now" banner is just noise (or a dead end) for them.
  Set `ShowUpdateBanner: false` in the site-wide config
  (`C:\ProgramData\picasso_workflow\config.yaml`) to hide the passive startup
  banner from regular users; an admin can re-enable it in their per-user
  `config.yaml`. Defaults to `true` (unchanged behavior). The Help > "Check for
  updates" menu action is unaffected. (`picasso_workflow/gui.py`,
  `picasso_workflow/config_template.yaml`)

## [0.8.17] - 2026-11-27

### Fixed
- **The self-update "Update now" button can no longer hang on "Checking…".** The
  background release check resolves the wheel URL over the network; if that
  stalls (e.g. a firewall/proxy, or DNS resolution — which `urllib`'s socket
  timeout doesn't cover), the button could stay on "Checking…" indefinitely. A
  20 s watchdog now recovers the UI and shows a clear message with the releases
  link; a late result from the stalled worker is ignored. (`picasso_workflow/gui.py`)

## [0.8.16] - 2026-11-27

### Fixed
- **Resource estimator: accurate node count and an explicit aggregation flag.**
  Follow-up to the 0.8.15 estimator. The node suggestion now comes from the
  actual number of input files (one single-dataset workflow each) instead of
  `n_datasets × n_channels`, which over-counted for multi-dataset reconstructs
  (e.g. 2 datasets × 3 channels suggested 12 nodes, capped to 8, instead of 6).
  An explicit `is_aggregation` flag means an aggregation run whose module list
  isn't built yet is still sized across multiple nodes. `format_mem_gb` rounds
  up so a sub-GB value never formats to `"0GB"`. The wizard and the Run-tab
  "Suggest resources" button now share one `estimate_resources_for_paths` helper
  (single pass over the input files), so their estimate wiring can't drift.
  (`picasso_workflow/resource_estimation.py`,
  `picasso_workflow/manual_to_workflow.py`, `picasso_workflow/gui.py`,
  `picasso_workflow/wizard_manual_to_workflow.py`)

## [0.8.15] - 2026-11-27

### Added
- **Cluster resource estimation (memory + #nodes + #GPUs), module-aware.** The
  wizard already suggested a memory floor; this generalises it. A new
  `resource_estimation.estimate_resources` inspects the workflow's **modules**
  (sizing memory on the heaviest: baseline localization handling →
  clustering → HDBSCAN/molecular-interaction DBSCAN, plus a render term when the
  render pixel size is sub-camera-pixel) and the input localization counts, and
  returns a memory / node / GPU suggestion with human-readable reasons. Nodes:
  one per dataset×channel for aggregation runs (capped at 8) so channels run in
  parallel; 1 for single-dataset. GPU: requested only when the workflow
  re-localizes (`localize`). Every number is floored at your `SlurmDefault`
  config so it never suggests less than your default. A new **"Suggest
  resources"** button in the Run tab estimates from the currently loaded
  workflow + its input files (so it works after you change files, not only in
  the wizard), and the wizard now prefills nodes and GPUs too (not just memory).
  (`picasso_workflow/resource_estimation.py`, `picasso_workflow/gui.py`,
  `picasso_workflow/manual_to_workflow.py`,
  `picasso_workflow/wizard_manual_to_workflow.py`)

## [0.8.14] - 2026-11-27

### Fixed
- **Removing a step in the Manual → Workflow wizard no longer breaks the
  aggregation stage.** Deleting a single-dataset module renumbers the modules
  after it, but the wizard's review table did not update the
  `$get_prior_result` back-references (the main GUI's remove path does). So the
  aggregation's cross-reference to the single-dataset save
  (`$$get_prior_result … NN_save_single_dataset`) pointed at a stale index and
  the run failed at the aggregation stage with a `PriorResultError`
  ("`07_save_single_dataset` … not present"). The wizard now remaps all
  references on delete — including the aggregation's `$$` cross-references into
  the single stage — exactly as the main GUI does.
  (`picasso_workflow/wizard_manual_to_workflow.py`)

### Fixed
- **`undrift_from_picked` no longer runs out of memory with many picks.** The
  workflow's own drift estimator built a dense `n_picks × n_frames` float64
  matrix (×3 working copies) — e.g. ~104k DNA-PAINT single-site picks × 20k
  frames is ~50 GB of ~99%-empty arrays, which OOM-killed aggregation runs on a
  50 GB node (while the manual GUI, with more RAM, survived). It now delegates
  drift estimation to **picasso's own `postprocess.undrift_from_picked`** — the
  same routine the picasso GUI uses — which works on flat per-localization
  arrays (O(total picked locs) memory). The result matches a manual "undrift
  from picked", and the step now needs a few GB instead of tens. The per-pick
  grouping in `analyse.py` was also switched from an O(groups × locs) rescan to
  a single `groupby`, so runs with ~100k picks no longer crawl for hours.
  (`picasso_workflow/outpost/picks/picks.py`, `picasso_workflow/analyse.py`)

### Added
- **The Manual → Workflow wizard suggests a minimum RAM to request.** From the
  largest channel's localization count it estimates a SLURM `--mem` floor,
  surfaces it in the wizard's findings, and prefills the Run-tab memory field
  (you can still raise it). Helps avoid under-requesting memory on the cluster.
  (`picasso_workflow/manual_to_workflow.py`,
  `picasso_workflow/wizard_manual_to_workflow.py`)

## [0.8.12] - 2026-11-26

### Changed
- **Cluster SSH buttons no longer freeze the app.** Submitting a job, listing
  jobs, querying queue/job status, cancelling, estimating start, and the submit
  pre-flight each do a blocking `ssh` round-trip that previously ran on the GUI
  thread — freezing the window for seconds with no feedback. These now run off
  the GUI thread while the **status bar shows an animated message** (e.g.
  "Connecting to login node…", "Submitting job to login node…") with a busy
  cursor, so the app stays responsive. (`picasso_workflow/gui.py`)

### Fixed
- **In-app self-update now works on an all-users install (asks for admin).** A
  one-click install "for all users" lives under `C:\ProgramData\…`, which is
  read-only for a non-elevated account — and even an administrator runs
  unelevated under UAC — so the detached updater's `pip` upgrade could not
  overwrite the program files and the version silently stayed put (the app
  closed, a console flashed, nothing changed). "Update now" now detects a
  read-only install and runs the updater **elevated** via a Windows UAC prompt
  (`ShellExecute runas`); if elevation is declined the app stays open and says
  so. A Just-Me (`%LOCALAPPDATA%`) install still updates with no prompt.
  Independently, the updater's result (written to `update.log` after the app
  exits — now in a per-user, deletable location) is **surfaced on the next
  launch**: success is a quiet confirmation; a failure/skip shows the actual
  reason instead of leaving a silent no-op.
  (`picasso_workflow/self_update.py`, `picasso_workflow/gui.py`)
- **Testing a login node no longer adds a spurious cluster-host entry.** In the
  Run tab and the Doctor tab, "Configure / Test connection…" for an existing
  cluster (e.g. `hpcl8XXX`) pre-fills its login node (e.g. `hpcl8001`); on save
  it was persisted under a **new** `SlurmLoginNodes` key named after the
  *hostname*, so `hpcl8001` then appeared as its own entry in the Cluster Host
  dropdown. The dialog now saves back to the **originating cluster key** (the
  label is pre-filled with it), updating that cluster's login node instead of
  creating a duplicate. Onboarding a brand-new node (no originating key) still
  defaults the label to the hostname.
  (`picasso_workflow/gui.py`, `picasso_workflow/doctor_tab.py`)
- **Wizard-reconstructed `find_similar` no longer rejects every pick on RMSD.**
  The retro-calc that recovers `find_similar`'s nlocs/RMSD window from a manual
  pick multiplied the localizations' x/y by the pixel size — the pre-picasso-1.0
  convention where locs were in camera pixels. In picasso 1.0 locs are already
  in **nm**, so this inflated the computed RMSD by ~pixelsize (≈130×), making
  `min/max_rmsd` far larger than anything the runtime picker produces (its
  `pick_similar_candidates` reports RMSD in nm) — so **every** candidate fell
  below `min_rmsd` and `find_similar` returned 0 picks, failing the downstream
  `undrift_from_picked` with "no localizations in the picks". The retro-calc now
  treats locs as nm (no pixelsize scaling), so the RMSD window matches the
  runtime. This is the remaining half of the 0.8.9 pick-size (diameter) fix.
  (`picasso_workflow/manual_to_workflow.py`)

## [0.8.11] - 2026-11-26

### Fixed
- **Cluster submission: clearer SSH pre-flight that names the real login node
  and surfaces the ssh error.** When submitting to a cluster from the Run tab,
  a failed pre-flight connection (a) named the *cluster key* (e.g. `hpcl8XXX`)
  instead of the login node actually dialed, and (b) opened the SSH setup dialog
  on the config's *first* login node (the `clusterXXX → cluster001` template
  placeholder) rather than the selected cluster's node. The failure dialog now
  names the resolved login node **and** the cluster, pre-fills the SSH dialog
  with the selected cluster's node, and includes the **actual ssh error**
  (e.g. "Permission denied (publickey)", "Could not resolve hostname",
  "Connection timed out") instead of a bare "could not connect" — so a failure
  is self-diagnosing. The probe runs with `BatchMode` so a missing/unauthorised
  key fails fast rather than hanging on a password prompt. (`picasso_workflow/gui.py`)

## [0.8.10] - 2026-11-26

### Fixed
- **Windows installer creates the shortcuts on managed/enterprise machines.**
  The 0.8.9 fix removed the PowerShell parse error but shortcut creation still
  ran via `powershell -File`, which many managed Windows setups (e.g. MPG lab
  machines) block by Group Policy — and a machine-policy ExecutionPolicy
  *overrides* our `-ExecutionPolicy Bypass`, so the script silently ran nothing
  (no shortcut, no log). Shortcut creation now runs in **VBScript via `cscript`**
  (`release/create_shortcuts.vbs`), which is not subject to the PowerShell
  execution policy. `post_install.bat` also writes an unconditional
  `post_install.log` (pip exit + cscript exit) so a failed install is
  self-diagnosing. (`release/create_shortcuts.vbs`, `release/post_install.bat`,
  `release/construct.yaml`; removed `release/create_shortcuts.ps1`)

## [0.8.9] - 2026-11-26

### Fixed
- **Wizard-reconstructed `find_similar` no longer finds 0 picks** (which
  then failed `undrift_from_picked` with "no localizations in the picks").
  The wizard set `find_similar`'s `diameter` from the manual pick diameter
  in **nm**, but the module expects it in **camera pixels** (it multiplies
  by the pixel size to get picasso's nm `pick_size`) — so the pick was
  ~pixelsize× too large (~17 µm) and the nlocs window rejected everything.
  The retro-calc now reports `diameter` in pixels (nm ÷ pixelsize).
  (`picasso_workflow/manual_to_workflow.py`)
- **Windows installer creates the Start Menu / Desktop shortcuts again.** The
  taskbar-icon tweak added a large inline C#/`IPropertyStore` `Add-Type` to
  `create_shortcuts.ps1`; because PowerShell parses the whole file before
  running, a parse error there made the **entire** script refuse to run — so no
  shortcut was created and no log was written. Removed that block (shortcut
  creation is minimal and robust again; the taskbar-icon AppUserModelID is a
  separate, still-open item). (`release/create_shortcuts.ps1`)
- **The Run-tab "Configure / Test connection…" button now uses the selected
  login node.** It was wired straight to `clicked`, so Qt's `checked` bool went
  in as the host and the SSH dialog pre-filled the *first* configured node
  instead of the one selected in the Run tab. (`picasso_workflow/gui.py`)
- **In-app self-update now works on bundled installs.** The 0.8.8 updater
  ran `pip` while the GUI was open, which can never overwrite the Qt/numpy
  DLLs the app has loaded — it failed with "some components are in use".
  The update now runs in a **detached helper** that waits for the app to
  close, then installs; you close picasso-workflow and reopen it when done
  (no uninstall/reinstall). (`picasso_workflow/self_update.py`,
  `picasso_workflow/gui.py`)

## [0.8.8] - 2026-11-26

### Fixed
- **The macOS installer builds again.** GitHub retired the `macos-14` runner
  (job-failing brownouts from 2026-10-05, retirement 2026-11-02), so the macOS
  installer job was cancelled at dispatch and **no macOS installer attached to
  0.8.4–0.8.7**. Moved to `macos-15` (still Apple Silicon).
  (`.github/workflows/release.yml`)
- **SSH setup's "Test connection" no longer hangs/times out when the key
  isn't installed yet.** The probe now runs non-interactively
  (`BatchMode=yes`), so instead of silently falling back to a password
  prompt it can't answer in the GUI (which looked like a timeout), it
  fails fast with "key not accepted -> install it". The install command it
  shows is now **platform-aware**: `ssh-copy-id` on macOS/Linux, and a
  `type <pub> | ssh …` pipe on Windows (which has no `ssh-copy-id`).
  (`picasso_workflow/slurm_submit.py`, `picasso_workflow/ssh_setup.py`,
  `picasso_workflow/gui.py`)
- **Doctor tab diagnostics hide an unconfigured test Confluence.** The read-only
  "Confluence profiles" summary now lists a test profile (`ConfluenceTest`) only
  when it's actually configured — matching the Connection-tests section — so a
  typical user without a test Confluence isn't shown an irrelevant profile.
  (`picasso_workflow/doctor_tab.py`)

## [0.8.7] - 2026-11-26

### Added
- **In-app self-update for one-click-installer builds.** When a newer
  release exists, the update banner now offers an **"Update now"** button
  (bundled installs only) that pip-upgrades picasso_workflow in place from
  the release's wheel asset -- no re-download of the whole installer and no
  uninstall-first (constructor's NSIS installer can't upgrade in place).
  The update applies on the next launch, so it asks you to close and reopen.
  (`picasso_workflow/self_update.py`, `picasso_workflow/update_check.py`,
  `picasso_workflow/gui.py`, `release/post_install.{bat,sh}`,
  `.github/workflows/release.yml`)
- **Set up cluster SSH from more places.** The Doctor tab's "Cluster secrets"
  panel now has its own **login-node selector** (all `SlurmLoginNodes`, not just
  the Run-tab choice) and a **"Set up SSH connection…"** button that opens the
  SSH-setup dialog pre-targeted at the selected node (generate/select a key →
  test → guided `ssh-copy-id`); a failed cluster check now points you at that
  button. The **Getting Started** onboarding dialog also gets an optional
  **"Set up cluster SSH…"** button, so new users find it during first-run setup.
  (`picasso_workflow/doctor_tab.py`, `picasso_workflow/gui.py`)

### Changed
- **Clearer Windows upgrade guidance.** constructor's Windows installer (NSIS)
  refuses a non-empty target folder and has no in-place upgrade, so upgrading
  means uninstall-then-reinstall. The in-app "update available" banner and
  dialog now spell that out on Windows (uninstall first, then install into the
  same folder), and the GitHub Release notes carry the same install/upgrade
  instructions. (`picasso_workflow/update_check.py`, `picasso_workflow/gui.py`,
  `.github/workflows/release.yml`)

### Fixed
- **Doctor tab hides an unconfigured test Confluence.** The "Connection tests"
  section always offered a *ConfluenceTest* button; it now shows it only when
  that profile is actually configured (a resolved `base_url` or token), so a
  typical user without a test Confluence no longer sees an irrelevant test
  button. (`picasso_workflow/doctor_tab.py`)
- **The Doctor tab is now scrollable.** Its content is wrapped in a resizable
  scroll area, so on a short window the lower sections (connection tests,
  cluster secrets) are reachable by scrolling instead of being cut off.
  (`picasso_workflow/doctor_tab.py`)

## [0.8.6] - 2026-11-25

### Added
- **Guided SSH-to-SLURM onboarding in the GUI.** A new
  "Configure / Test connection…" button next to the Run-tab cluster
  host/username controls opens an `SshSetupDialog` that walks a new user
  through linking to a SLURM login node: pick or generate an SSH key, set the
  host and username, and **test the connection before anything is saved**. On
  an auth/no-key verdict it reveals the exact one-time `ssh-copy-id` command
  (with a Copy button) to install the public key. After a successful test it
  can optionally push the locally configured Confluence token to the login
  node (reusing the Doctor tab's upload worker) so cluster jobs can report,
  and persists the node (label → hostname + username) to the per-user
  `config.yaml`. Cluster submission now runs the same connection test as a
  pre-flight and offers this dialog if the login node is unreachable, instead
  of failing cryptically later. All SSH logic lives in the headless
  `picasso_workflow/ssh_setup.py`; the dialog is a thin Qt wrapper.

### Fixed
- **Onboarding no longer overrides site-wide settings.** Seeding the per-user
  `config.yaml` from the template now comments out any top-level section the
  site-wide (all-users) config already sets (with an "uncomment to override"
  banner). The per-user layer is deep-merged on top of the site layer, so an
  uncommented template placeholder would otherwise silently clobber the admin's
  value. (`picasso_workflow/__init__.py`, `picasso_workflow/gui.py`)
- **The Manual → Workflow wizard can now be sent behind the main GUI.** It was
  parented to the main window, and Qt gives a parented top-level a
  transient-parent hint that most window managers keep floating above its
  parent (even with the `Qt.Window` flag). It now opens with no Qt parent (a
  fully independent top-level window), while still applying its reconstruction
  back to the main window via an explicit `main_window` reference.
  (`picasso_workflow/wizard_manual_to_workflow.py`, `picasso_workflow/gui.py`)
- **Windows installer now reliably creates the Start Menu / Desktop shortcut.**
  The shortcut was built by a PowerShell one-liner embedded in `post_install.bat`
  whose `cmd`↔PowerShell quote-escaping silently failed on some installs, so no
  shortcut appeared even though the app installed fine. The logic moved to a
  standalone `create_shortcuts.ps1` (shipped via `extra_files`, invoked with
  `-File`), which also logs to `<prefix>\shortcut-install.log` and swallows its
  own errors so a shortcut hiccup never aborts an otherwise-working install.
  (`release/create_shortcuts.ps1`, `release/post_install.bat`,
  `release/construct.yaml`)
- **Correct app icon on the Windows taskbar.** The GUI pins an explicit
  AppUserModelID so its taskbar button is grouped apart from the
  `wscript`/launcher host, but Windows then sources that button's icon from the
  shortcut carrying the same id — which the shortcut didn't set, so the taskbar
  showed the generic Windows logo (while the title bar / shortcut looked right).
  `create_shortcuts.ps1` now stamps `System.AppUserModel.ID` on the shortcut via
  the shell `IPropertyStore` so the taskbar resolves the real icon.
  (`release/create_shortcuts.ps1`)

## [0.8.5] - 2026-11-25

### Fixed
- **Windows installs no longer pile up versioned `C:\Program Files` folders.**
  `installer_type: all` also emitted a Windows **`.msi`**, which — unlike the
  NSIS `.exe` — ignores `default_prefix*` and installs to a *versioned*
  `C:\Program Files\picasso-workflow <version>` directory (its ProductName and
  Directory table carry the version), so each release landed in its own folder
  and they accumulated instead of upgrading in place. Windows now builds only
  the NSIS `.exe` (`installer_type: exe # [win]`), which installs to the
  unversioned `%LOCALAPPDATA%\picasso-workflow` (or `%ALLUSERSPROFILE%\…` for an
  all-users install) and replaces the previous version. macOS still builds the
  `.pkg` + `.sh`. (`release/construct.yaml`)
- **The wizard again reconstructs the full per-channel pipeline when every
  intermediate file is present** (e.g. a RESI run saved at each step). The
  downstream-start selection introduced in 0.8.4 chose the *deepest* ancestor
  file, so with all intermediates present it loaded the near-final file and the
  single stage collapsed to just `[load, save]` — the per-channel processing
  (pick, filter, DBSCAN, G5M, …) that feeds `combine_channels` was dropped. It
  now starts from the *earliest* localized checkpoint and reconstructs the whole
  pipeline forward. (`manual_to_workflow.py`)

### Changed
- **The wizard re-derives undrift-from-picked's picks in-workflow.** Instead of
  pointing each reconstructed `undrift_from_picked` at the manual picked-locs
  file, the wizard now inserts a `find_similar` (pick-similar) module just
  before it — with the pick diameter and nlocs / rmsd thresholds
  retro-calculated from that manual pick export — and undrifts from
  `find_similar`'s own picks (`$get_previous_module_result`). The reconstructed
  workflow is then self-contained (re-picks with the recovered settings) rather
  than depending on the manual pick files; it falls back to the file wiring when
  the thresholds can't be recovered. (`manual_to_workflow.py`)
- **The wizard window can be sent behind the main GUI.** It opens as an
  independent top-level window (`Qt.Window`) instead of a parented child dialog
  that always floats on top, so the reconstructed steps can be tucked behind and
  kept for comparison once applied. (`gui.py`)
- **BREAKING: `picasso_*` module spatial parameters are now in nm, matching
  picasso itself.** picasso 1.0 takes these distances in nm, but the
  picasso-set wrappers exposed them in camera pixels and converted internally.
  They now expose nm directly (same units the user sees in picasso):
  `picasso_undrift_aim.intersectdist`/`roiradius` (defaults 20/60),
  `picasso_link.distance` (default 100), `picasso_density.radius`,
  `picasso_pair_correlation.binsize`/`rmax` (defaults 10/1000),
  `picasso_dbscan.radius`/`radius_z`, `picasso_smlm_cluster.radius`/`radius_z`,
  and the render `min_blur_width`. **Existing workflow YAMLs that set these in
  px must be updated to nm** (multiply the old px value by the camera pixel
  size). The localization fit box (`box_side_length`/`roi`) and the
  `picasso_mask_locs` `blur` stay in pixels (they are pixel-native in picasso).
  The manual-to-workflow wizard now carries these through in nm. (The native
  `link_locs` / `density` / `smlm_clusterer` modules are unchanged.)
  (`picasso_set/params.py`, `picasso_set/analyse_core.py`,
  `manual_to_workflow.py`)

### Added
- **Restrict a single-dataset module to channels by name.** The "Run only on
  channels where" control gains a **name-contains** mode (a text field): a module
  can run only on channels whose name/tag contains a substring (e.g. type `GFP`
  to run on the GFP channels), which is the common case and more discoverable
  than defining a per-channel boolean column. The boolean-column mode is kept as
  the advanced option. Compiles to a `conditional_branch` whose condition tests
  the channel tag with a new `contains` operator (`#run_on_channels_name`
  directive). (`gui.py`, `util.py`)

## [0.8.4] - 2026-11-25

### Fixed
- **The wizard now groups branched, NDTiff-named channels correctly.** On a
  manual analysis whose files use the NDTiff acquisition naming
  (`<root>_NDTiffStack_...`) and branch (a `_picked` pick export vs the main
  `_undriftbypicked` chain), with no bare `_locs` base file present (a minimal
  export), the scanner split each suffix tail into its own bogus "channel"
  (`picked`, `pickedOri`, `alignedRCC`, …) instead of the real channels. Channel
  grouping now keys on the acquisition root before the format marker
  (`_MMStack` / `_NDTiffStack`), which every processing output of a channel
  shares, so branched files group together and the channel is named by its root
  (e.g. `prtclstep0_round_img-0-R2`). (`manual_to_workflow.py`)
- **The wizard no longer undercounts steps / skips AIM in downstream mode.**
  The downstream start (how much of the deepest chain is "already loaded") was
  taken from whichever intermediate file happened to be present; a `_picked`
  side branch made it skip main-branch steps (AIM, an `undrift_from_picked`).
  It now prefers a present file whose history is a true prefix of the deepest
  chain (a clean localized checkpoint); when none exists (a minimal export of
  only final + pick-branch files) it falls back to the localization prefix, so
  downstream reconstructs everything after localization (AIM, undrift, align).
  (`manual_to_workflow.py`)
- **The wizard maps picasso's "Align" to the cross-channel `align_channels`.**
  It previously mapped to the single-dataset `picasso_align` (align one file to
  another), so a multi-channel merge/align left the aggregation stage empty. The
  Render-window "Align" aligns the loaded channels to each other, so it is now
  the `align_channels` aggregation step and the single/aggregation split forms
  correctly. (`manual_to_workflow.py`)
- **The wizard auto-wires `undrift_from_picked` to picked-locs `.hdf5` files.**
  Picks saved as picked-locs hdf5 exports (e.g. `_picked.hdf5`,
  `_pickedSingle.hdf5`) are now matched to their undrift step by divergence
  depth (the pick branch shares the chain up to the undrift it fed), in addition
  to the existing `_picks.yaml` region files. `undrift_from_picked` also no
  longer reports a spurious "missing required inputs: picks" — like
  `picasso_picked_locs`, its picks are an optional capability supplied by the
  `fp_picked_locs` parameter. (`manual_to_workflow.py`, `modulespec.py`)
- **The wizard's channel dropdown widened to fit its contents, and the
  folder-selection page gained a "what the wizard needs" help section** (the
  per-channel localization files, how channels are detected, and that picks may
  be a `_picks.yaml` or a picked-locs `.hdf5`). (`wizard_manual_to_workflow.py`)
- **The wizard's review table now wraps long words instead of overflowing.** A
  long spaceless token in a cell (a file path, a `$get_prior_result` parameter
  string) overran into the neighbouring column, because `QTableWidget`'s
  built-in word-wrap only breaks on whitespace. A new item delegate lays the
  text out with `WrapAtWordBoundaryOrAnywhere` so such tokens wrap inside their
  own column and the row grows to fit, preserving the confidence colour and the
  selection highlight. (`wizard_manual_to_workflow.py`)

### Changed
- **The wizard's pick-similar retro-calculation is dramatically faster.**
  Recovering `find_similar` nlocs/rmsd thresholds from saved picks scanned every
  localization once per pick (`O(picks x locs)`), which took minutes on real
  datasets. It now uses a `scipy.spatial.cKDTree` radius query (build once, cheap
  per-pick lookups) and evaluates a representative, evenly-spaced sample of at
  most `_RETRO_MAX_PICKS` (5000) picks — the min/max thresholds converge well
  before every pick is seen. Results are unchanged below the sample cap (~70x
  faster on a 1.2M-loc / 6k-pick dataset: ~80s → ~1s). The sibling
  `retro_calc_from_picked` (grouped picks) likewise replaces its per-group
  boolean-mask loop with a single sort-based group-by. (`manual_to_workflow.py`)

## [0.8.3] - 2026-11-25

### Fixed
- **The manual-to-workflow wizard now wires `undrift_from_picked` to its picks
  file.** A reconstructed "Undrift from picked" step mapped to the
  `undrift_from_picked` module but left its required `fp_picked_locs` empty,
  while the `_extract_none` path still flagged the step green. The wizard now
  points `fp_picked_locs` at the chain's saved picks file (matched by base-stem
  name, the same source `picasso_picked_locs` uses); when no picks file is
  found the step is flagged `CONF_LOW` with a message to set it manually.
  (`manual_to_workflow.py`)
- **Doctor tab no longer falsely reports "no .env file".** The per-user
  `.env` (`~/.config/picasso_workflow/.env`, where the GUI onboarding saves the
  Confluence token) is auto-loaded at import, but the Doctor tab's `.env` row
  was driven only by `find_dotenv()`, which scans upward from the installed
  package directory and never sees that file. The tab now shows the per-user
  `.env`'s expected path and whether it was found — so a saved token that *is*
  loaded is no longer reported as missing — and only lists a separately
  `find_dotenv()`-scanned file when it differs. (`__init__.py`, `doctor_tab.py`)

### Changed
- **The onboarding "Save token" step seeds a documented `.env`.** A brand-new
  per-user `.env` is now written from a template that lists the environment
  variables a typical user needs (Confluence operational connection vars and
  the picasso-registry URL and token) grouped and commented out, so users can
  discover and uncomment what they need. The token is filled in place; an existing `.env` is
  never overwritten. The onboarding dialog also now shows the exact `.env` file
  path. (`gui.py`)
- **Test-only config no longer ships in the user-facing templates.** The
  bundled `config_template.yaml`, the `.env_template`, and the onboarding-
  generated `.env` no longer advertise the pytest Confluence target
  (`ConfluenceTest` / `TEST_CONFLUENCE_*`) or the integration-test `TestData`
  directory — these are for the test suite, not the typical user, who was only
  confused by them. The intro examples now read the operational
  `CONFLUENCE_*` env vars (matching the trimmed `.env_template`) instead of the
  `TEST_CONFLUENCE_*` ones. The pytest suite is unaffected: its credentials
  still resolve from a per-user `config.yaml` / `TEST_CONFLUENCE_*` env, and
  the `ConfluenceTest` profile remains defined in `confluence.py`.
  (`config_template.yaml`, `.env_template`, `gui.py`, `examples/`)

## [0.8.2] - 2026-11-24

### Fixed
- **Windows multi-user / server install no longer fails with "Failed to run
  post-install script".** The installer's base environment was pinned to
  Python 3.10, but the wheel requires `>=3.11` (and `picassosr` is
  `>=3.11,<3.15`), so the post-install `pip install` aborted with "Package
  'picasso-workflow' requires a different Python". The base env is now
  `python=3.12`. Separately, an all-users install (prefix under
  `%ALLUSERSPROFILE%`, e.g. `C:\ProgramData`) now creates its Start Menu /
  Desktop shortcuts in the **common** (all-users) folders so every account
  sees them, instead of only the installing admin's profile.
  (`release/construct.yaml`, `release/post_install.bat`)
- **Windows: the app icon now shows on the taskbar and on the installed
  shortcuts.** Two gaps: (1) the running GUI set `setWindowIcon` but never a
  Windows *AppUserModelID*, so the taskbar button inherited the launching
  `wscript.exe`/`pythonw.exe` icon — `gui.main()` now pins an explicit id
  (`org.jungmannlab.picasso-workflow`, matching the macOS bundle id) before the
  first window is created. (2) `post_install.bat` set the shortcut
  `IconLocation` without the `,0` icon index, which `WshShortcut` applies
  unreliably (silently falling back to the target's icon); it now appends the
  index. The icon artwork (`picasso-workflow.ico`, multi-size to 256px) was
  already shipped and wired; these make it actually render.
  (`gui.py`, `release/post_install.bat`)
- **picasso import / numba no longer fails on a shared or read-only install.**
  picasso's `@numba.njit(cache=True)` functions write their compiled cache next
  to the package in `site-packages` by default; where that is not user-writable
  — an all-users Windows install under `C:\ProgramData` launched by a non-admin
  user, or the read-only Apptainer image on the cluster — the write fails and
  import / first call errors out. `picasso_workflow/__init__.py` now redirects
  `NUMBA_CACHE_DIR` to `~/.picasso_workflow/numba_cache` (per-user writable)
  *before* picasso/numba is imported, via `_env.configure_numba_cache()`. Only
  set when unset (an explicit override still wins) and only when the directory
  can be created, so it never points numba at an unusable path. On the cluster
  the generated SLURM script also exports `NUMBA_CACHE_DIR` / `MPLCONFIGDIR`
  under `$HOME` (mounted into the container) before the run, since
  `start_workflow.py` imports picasso -- and therefore numba -- before
  `picasso_workflow`, making the in-process fallback too late there.
  (`picasso_workflow/_env.py`, `picasso_workflow/__init__.py`,
  `picasso_workflow/slurm_submit.py`)
- **Render tab no longer crashes on load with `AttributeError: 'View' object
  has no attribute 'viewport'`.** picasso's embedded Render `View` (through
  `picassosr` 1.0.0rc1) sets `self.viewport` only on its first draw, but locs
  load on a background thread; a `resizeEvent` arriving after the locs populate
  but before that first draw calls `update_scene` / `update_scene_slicer`,
  which read the not-yet-set `self.viewport`. `render_tab` now installs an
  idempotent, version-tolerant guard (`_patch_render_view_viewport`) before any
  `View` is built: the wrapped methods seed the full field of view
  (`full_fov_viewport`) when the viewport is still unset. The durable fix is
  upstream in jungmannlab/picasso. (`render_tab.py`)

## [0.8.1] - 2026-11-23

### Fixed
- **Cluster runs no longer fail with `FileNotFoundError` on input data that
  lives outside the results folder.** The GUI's SLURM generator
  (`assemble_slurm_scripts`) bound the results folder into the Apptainer image
  but never the directories holding the run's *inputs*, so a containerized
  module could not see them. With Micro-Manager data this meant every single
  dataset failed at module 1 `load_dataset_movie` (the acquisition folders
  `.../Origami_4plex/<acq>_1/...` were invisible inside the container). The
  generator now also `--bind`s the host-side parent directory of every input
  the run reads — the dataset movies (always) plus any path-like
  module-parameter value that exists locally (a 3D-calibration YAML, a mask, a
  SPINNA structures file, …) — de-duplicated and skipped when already covered
  by an existing bind. Movies bind unconditionally so data mounted only on the
  run host is still covered; a path-like parameter that is not a real local
  file (a relative output name, a typo) is not bound, so Apptainer never
  rejects a non-existent `--bind`. New helpers `_input_data_bind_dirs` /
  `_dataset_movie_paths`. (`gui.py`)

## [0.8.0] - 2026-11-21

### Fixed
- **Code-review follow-ups to the clustering diagnostics.** The GMM cluster-count diagnostic was dead on every real run (`self.locs` is a pandas DataFrame, which has no `.dtype.names`), so it logged `in None dbscan cluster(s)`; it now counts groups by indexing `"group"` (works for DataFrame and recarray). The `parallel` default now keys off a *live* CUDA context (`numba.cuda.is_initialized()`) rather than mere GPU visibility, so a CPU-only workflow on a GPU node is no longer serialised. Removed a broad `AttributeError/TypeError` wrapper around the multi-hour `g5m` call that could mislabel a genuine in-fit error as a progress mismatch and silently re-run the whole fit (the proxy is contract-compatible). Deduplicated a double `np.unique` over the cluster labels in `dbscan`. (`analyse.py`)
- **`gaussian_mixture_cluster` no longer runs for hours on picasso-1.0 (nm)
  data — a px→nm unit regression.** In `loc_prec_handle='abs'` mode g5m clamps
  every GMM component's sigma to `sigma_bounds`, which picasso 1.0 interprets
  as **absolute nm** (0.11 used camera pixels). The module's factor-default
  `(MIN_SIGMA_FACTOR, MAX_SIGMA_FACTOR) = (0.8, 1.5)` — meant for `'local'`
  mode — was reused as `'abs'` nm bounds, capping components at ≤1.5 nm (well
  below the data's own ~5 nm precision) and driving g5m's per-cluster
  component search to `N_COMPONENTS_MAX` (the multi-hour hang; it ran in ~90
  min pre-nm). Now, when `'abs'` is selected without an explicit
  `sigma_bounds`, the factor-default is **scaled to nm by the pixel size**
  `(0.8·px, 1.5·px)`, restoring the pre-nm behaviour. A **guard** also raises a
  clear `AutoPicassoError` (instead of hanging) whenever the `'abs'`
  `sigma_bounds` upper bound is below the median localization precision —
  overridable with `gmm_skip_sigma_guard=True`. (`analyse.py`)

### Changed
- **Clustering is now self-diagnosing, and `gaussian_mixture_cluster` avoids a
  GPU deadlock.** Multi-hour "stuck" clustering on the cluster was invisible
  because the modules ran silent. Now: `dbscan` logs its input localization
  count and the resulting **cluster count** (the dominant cost driver for a
  downstream per-cluster GMM); `gaussian_mixture_cluster` logs its input
  size/cluster count and wires the module progress proxy into `g5m` so a long
  run reports real per-cluster progress instead of a silent `0%` (with a
  defensive fallback to `progress=None` if a given `g5m` rejects the proxy).
  Its `parallel` flag now **defaults OFF when a CUDA GPU is visible** — forking
  a multiprocessing pool after a live CUDA context (e.g. after a
  `spline-mle-gpu` fit) can deadlock the worker; an explicit `parallel` in the
  module parameters still wins, and CPU runs are unchanged. (`analyse.py`)
- **Admin console: 'Fetch logs' now reliably tails the LIVE log of a running /
  stuck job.** It already tailed logs as they were written (SLURM appends live,
  so a stuck job's output showed where it got to — it never waited for
  completion); it now also resolves each tracked job's actual `StdOut`/`StdErr`
  via `scontrol -o show job`, so a running job's current log is fetched even if
  it writes outside the two conventional locations (`<run_dir>/*.log`,
  `<folder>/logs/*<jobid>*`). Sources are de-duplicated. Backed by
  `core.parse_scontrol_logpaths` + `ClusterAdmin._scontrol_log_paths`;
  `fetch_logs` gained a `job_ids` argument (the Test-runs tab passes the run's
  jobs). (`picasso_workflow/admin/core.py`, `picasso_workflow/admin/qt.py`)

### Added
- **Admin console: a live run-status table + an over-time job-stats graph.**
  The **Test runs** tab now shows the current run's jobs in one table
  (`job`/`name`/`phase`/`state`/`elapsed`/`end`), grouped into queued /
  running / completed / failed with a one-line summary — populated right after
  submit, refreshed by "Refresh run status" and (when auto-refresh is on) each
  tick, and it pulls the SUMMARY once every job has finished. The **Jobs &
  usage** tab gains a matplotlib graph of finished jobs per day (passed/failed,
  stacked) with the daily pass fraction overlaid, drawn from the same `sacct`
  data the Recent table uses (no extra SSH). New GUI-free helpers back them:
  `core.jobs_status(job_ids)` (targeted `sacct -j`), `core.job_phase` /
  `core.summarize_phases`, and `core.aggregate_jobs_by_day` (`DayStat`).
  (`picasso_workflow/admin/core.py`, `picasso_workflow/admin/qt.py`)
- **Admin console: reconnect to a run, cap hung template runs, survive SSH
  blips.** A **"Attach to run…"** button re-attaches the console to a
  previously submitted run by reading its `jobs.tsv` off the cluster (pick a
  recent run dir), so a GUI restart or a network drop no longer loses the run —
  'Refresh run status' / 'Fetch logs' / 'Cancel run' work again
  (`core.attach_run` / `list_test_runs` / `parse_jobs_tsv`). A new **"Template
  time cap"** field (default `04:00:00`, blank = none) applies `sbatch --time`
  to each template workflow run, so a hung one is killed at the cap instead of
  running to the partition max and blocking its `afterany` summary job
  (`testrun`/`core.submit_test_chain` gained `template_time`). And an
  auto-refresh tick that hits an SSH error now keeps auto-refresh on (logs +
  retries next tick) instead of switching itself off.

### Changed
- **Apptainer cluster image is now a combined CPU+GPU image.** `paint.def` bakes
  in the GPU fitting stack (`numba-cuda` + the CUDA toolkit wheels
  `nvidia-cuda-runtime-cu12` for libcudart, `nvidia-cuda-nvcc-cu12` for
  libNVVM, and `nvidia-cuda-nvrtc-cu12` for libnvrtc — the last two let
  numba-cuda JIT the fit kernels on a GPU node), so the one
  `.sif` runs both CPU aggregation and GPU fits (`spline-mle-gpu` /
  `gaussmle-gpu`) on the cluster's GPU partitions — jobs `apptainer exec --nv`
  to expose the host driver (the CUDA toolkit lives in the image). Adds ~2–3 GB
  over a CPU-only build; CPU runs are unaffected (GPU stays gated by the driver
  / `CUDA_VISIBLE_DEVICES`). The GPU-less CI build only proves the stack
  imports — smoke-test `spline-mle-gpu` on a GPU node before relying on it.
  (`deploy/apptainer/paint.def`)

### Fixed
- **`render` no longer crashes with `UnboundLocalError: plt` when no active
  ROIs are drawn.** `render` imported `matplotlib.pyplot as plt` locally inside
  the `if selected_rois:` branch, which made `plt` function-local for the whole
  method; the unconditional `plt.close(fig_overview)` then raised
  `UnboundLocalError` whenever `selected_rois` was empty — reachable now that
  the FOV guard skips active-ROI generation on gold-less/degenerate data. The
  local import is removed; `plt` resolves to the module-level import.
  (`analyse.py`)
- **`identify` retries through picasso's `settings.yaml` write race under
  MPI.** picasso's `identify_async` rewrites the shared
  `~/.picasso/settings.yaml` with `os.replace(tmp, settings)` at startup;
  parallel MPI ranks race on that rename and one loses with
  `FileNotFoundError: …/settings.yaml.tmp -> …/settings.yaml`, failing a single
  dataset mid-aggregation. The `identify` module now retries a few times with a
  short backoff (the save precedes the heavy work, so a retry is cheap).
  (`analyse.py`)
- **`render` survives a localization set with no finite extent.** When a prior
  filter (e.g. `find_gold` on gold-less data) left the render with non-finite
  `x`/`y` bounds, the active-ROI grid asked `np.arange` for a nan/inf-length
  axis and crashed with `ValueError: arange: cannot compute length`. It now
  skips active-ROI generation (with a warning) when the FOV spans no finite
  area. (`analyse.py`)
- **Workflow modules survive empty/degenerate localization sets.** Three
  library crashes that aborted whole workflow runs on sparse real data are now
  handled gracefully: `filter_locs`' heatmap reporting hit `np.ptp([])` /
  `array.max()` on a field with no finite rows (`plot_1dhist` / `plot_2dhist`
  now annotate "no finite data" and return); `render`'s contrast scaler raised
  `min() arg is an empty sequence` when every rendered image was all-zero
  (`scale_contrast` now falls back to a unit scale, leaving the zero image
  untouched); and `undrift_from_picked` raised a cryptic `KeyError: 'group'`
  when handed picks with no `group` column (e.g. `find_gold` found 0 beads) —
  it now fails with an actionable message pointing at the missing fiducials.
  (`outpost/reporting/histograms.py`, `outpost/render/render.py`, `analyse.py`)
- **`filter_locs` / `filter_transient_binding` Confluence reporting survives a
  filter that removes everything.** The "% removed" line divided by
  `nlocs_before`, so a filter step entering with zero localizations (e.g. a
  prior filter already emptied the set) aborted the whole dataset with
  `ZeroDivisionError`. Both reporters now report `0.0%` instead of crashing.
  (`confluence.py`)

## [0.7.1] - 2026-11-18

### Added
- **Release images get stable `-latest` aliases.** On a full (non-prerelease)
  release, `build-apptainer.yml` now also attaches fixed-name
  `picasso-workflow-latest.sif` and `picasso-workflow-test-latest.sif` (copies
  of the versioned `.sif`s) to the GitHub Release — so
  `https://github.com/jungmannlab/picasso-workflow/releases/latest/download/picasso-workflow-test-latest.sif`
  is a permanent URL to the newest **stable** release image (GitHub's
  `releases/latest` already excludes pre-releases, so alpha/rc tags are skipped).
  Lets the login node always pull "latest" without tracking the version.
  (`.github/workflows/build-apptainer.yml`)
- **Admin console: 'Fetch logs' also pulls the template-run logs.** In addition
  to the run dir's tier/summary `.log` files, it now tails each template run's
  own `<folder>/logs/*<jobid>*`, so a failed end-to-end template workflow's
  error output is visible from the GUI without hand-SSH. The run's template
  `(folder, job_id)` pairs are tracked at submit and passed to
  `ClusterAdmin.fetch_logs(run_dir, templates=…)`. (`admin/core.py`, `admin/qt.py`)
- **Admin console: opt-in auto-refresh.** A *Auto-refresh every N s* checkbox
  (default off, 20 s) on the Jobs & usage tab polls the **active** tab without
  clicking — the Jobs tables there, or (on the Test-runs tab) auto-fetches
  SUMMARY until it appears. It is quiet (no Activity-log spam), preserves scroll,
  pauses while you have a table selection or a dialog open, and switches itself
  off on an SSH error. Images stay manual (they rarely change). (`admin/qt.py`)
- **Admin console UX polish.** The *Images* table is now sortable (click a
  header; Size sorts by magnitude, not lexically) with *Lean* / *Test* kind
  checkboxes to filter it. The *Test runs* output is split into **Submit /
  SUMMARY / Logs** tabs so those no longer overwrite each other (each button
  writes and switches to its own pane). The tabs area and the Activity log now
  sit in a **draggable vertical splitter** (favouring the tabs 3:1) so a window
  resize can grow the upper panel instead of mostly the log. (`admin/qt.py`)
- **Admin console Jobs & usage: filter + cancel any run's jobs.** The tab gains
  a *Recent window* selector (1/3/7/14/30 days) that re-fetches `sacct` over the
  chosen look-back, an instant client-side *Filter* box (substring match on job
  id / name / state), and a *This run only* toggle that narrows both tables to
  the last submitted test run's job ids. The Queue and Recent tables are now
  row-selectable, and a *Cancel selected* button `scancel`s the selected
  (visible) rows — so jobs of runs **other than the current one** can be
  cancelled, not just the current run's. (`admin/qt.py`)

### Fixed
- **Workflow modules survive empty/degenerate localization sets.** Three
  library crashes that aborted whole workflow runs on sparse real data are now
  handled gracefully: `filter_locs`' heatmap reporting hit `np.ptp([])` /
  `array.max()` on a field with no finite rows (`plot_1dhist` / `plot_2dhist`
  now annotate "no finite data" and return); `render`'s contrast scaler raised
  `min() arg is an empty sequence` when every rendered image was all-zero
  (`scale_contrast` now falls back to a unit scale, leaving the zero image
  untouched); and `undrift_from_picked` raised a cryptic `KeyError: 'group'`
  when handed picks with no `group` column (e.g. `find_gold` found 0 beads) —
  it now fails with an actionable message pointing at the missing fiducials.
  (`outpost/reporting/histograms.py`, `outpost/render/render.py`, `analyse.py`)
- **More cluster-image test fixes (read-only FS + Qt imports).** Follow-up to
  the read-only-`temp` and GUI-skip fixes, catching the stragglers surfaced by a
  full in-image run: `test_analyse`'s `undrift_from_picked` and
  `test_workflow`'s `Test_D_WorkflowRunnerErrorRecording.setUp` wrote to
  package-rooted paths (`<pkg>/../../temp`, `<pkg>/TestData/results`) that are
  read-only in the SIF — both now use the writable `temp_folder()`; and the
  three `test_manual_to_workflow` tests that import the PyQt6 wizard now
  `pytest.importorskip` it so they skip (not error) where Qt can't load. CI with
  the full Qt runtime still runs them. (`tests/`)
- **GUI tests skip when Qt can't actually load (cluster Apptainer image).** The
  test suite guarded `test_gui_*.py` with `find_spec("PyQt6")`, but `picassosr`
  pulls PyQt6 in as a dependency, so the package is present in the lean cluster
  image even though its native Qt libraries (`libglib2.0`, …) are not — making
  `from PyQt6 import QtWidgets` ImportError and erroring all 16 GUI modules at
  collection (the in-container test chain's `tiers1_3` failed on this). The guard
  now probes a real import and skips the GUI tests when Qt cannot load; CI (full
  Qt runtime) still runs them. (`tests/conftest.py`)
- **Release auto-triggers the Apptainer image build.** `release.yml` now
  publishes the GitHub Release with a PAT (`secrets.RELEASE_PAT`) when set, so
  the `release: published` event actually reaches `build-apptainer.yml` and the
  `picasso-workflow-[test-]<version>.sif` assets are built + attached
  automatically. Previously the release was published by the default
  `GITHUB_TOKEN`, whose events GitHub suppresses from triggering other
  workflows, so the `.sif` build never fired. Falls back to `GITHUB_TOKEN` (no
  auto-build) when the secret is absent. (`.github/workflows/release.yml`)

## [0.7.0] - 2026-11-17

### Changed
- **Hosted unit tests run a Python matrix (3.11–3.14).** `unit-tests-hosted.yml`
  now tests the full declared-supported range instead of only 3.11, mirroring
  the sibling repos (monet / picasso-registry / PycroFlow); `fail-fast: false`
  keeps a red exploratory 3.13/3.14 leg from cancelling the supported legs, and
  `fetch-depth: 0` + `cache: pip` are added. Each leg is a separate status check
  (`unit-tests (3.11)` …); update branch protection to gate on the chosen legs.

### Added
- **Admin console: fetch a test run's logs and cancel its jobs.** The Test-runs
  tab gains a *Fetch logs* button (tails the per-job `.log` files in the run dir
  — tiers + summary — so a failed tier's error output is visible without a
  hand-SSH) and a *Cancel run* button (`scancel`s exactly the last run's job
  ids, clearing the tier 4 / template jobs left pending when a gating tier
  fails — not the user's whole queue). Backed by `ClusterAdmin.fetch_logs` and
  `ClusterAdmin.cancel_jobs` in `admin/core.py`; both run off the GUI thread.

### Fixed
- **Cluster test chain: result-artefact dir is writable inside a read-only
  SIF.** The test suite wrote result folders to `<package>/../../temp`, which in
  a source checkout is the repo-root `temp/` but inside an Apptainer image is
  `site-packages/temp` — on the read-only SIF `tests/__init__` crashed pytest
  *collection* with `OSError: Read-only file system`. A new
  `picasso_workflow.tests.temp_folder()` resolves a writable dir
  (`$PW_TEST_TEMP_DIR` → repo-root `temp/` when writable → `<cwd>/temp`), all
  test modules use it, and the admin test chain exports `PW_TEST_TEMP_DIR` under
  the writable run dir (`cache_env`). (`tests/__init__.py`, `admin/testrun.py`)
- **Admin test runs: map the test-data dir to the cluster via Drivepaths.**
  `ClusterAdmin.submit_test_chain` now rewrites the test-data directory from the
  GUI machine's layout (e.g. a Mac `/Volumes/...` mount, as pre-filled from
  `config.yaml TestData.directory`) to the selected cluster host's layout
  (`/fs/mpib/...`) using the `Drivepaths` config before the remote `find` and
  the Apptainer binds use it — previously a local mount path reached the login
  node verbatim and failed with `No such file or directory`. The resolved
  cluster path is shown in the submit summary. (`admin/core.py`)
- **Robust `Drivepaths` path conversion (`metaworkflow.PathParser`).** Source-root
  matching is now path-component prefixing, not substring containment, so a
  sibling dir like `/Volumes/pool-miblab-software/…` is no longer mistaken for
  being under the `/Volumes/pool-miblab` root (which previously picked the wrong
  drive map and then crashed with `TypeError: … not NoneType`). The posix/Windows
  rewriters pick the longest matching root and leave an unmatched path unchanged
  instead of raising, and source detection skips machine keys with no configured
  roots (`None`/empty) — fixing crashes on empty/short/`None` `Drivepaths`
  entries. All callers (`analyse`, `workflow`, `slurm_submit`, `cluster_submit`,
  the GUI, the admin console) benefit. (`metaworkflow.py`)
- **Doctor tab: set up & check cluster Confluence secrets from the GUI.** A new
  *Cluster secrets (SLURM)* panel checks whether the selected Run-tab cluster
  has `~/.config/picasso_workflow/.env` and `~/.picasso_secrets` (existence,
  readability, perms, which token keys are present — never the values) and can
  write both files over SSH (chmod 600) from masked token fields, defaulting to
  the token already configured locally. Token values travel only inside the
  written file bodies (never on an ssh/scp command line), so the whole cluster
  secrets set-up can be done without opening a terminal. Both the check and the
  upload run off the GUI thread. (`doctor_tab.py`)
- **Nightly develop Apptainer image build.** `build-apptainer.yml` now also
  runs on a daily schedule, producing a fresh
  `picasso-workflow-[test-]develop-<sha>.sif` to pull to the login node and
  test on the cluster before a `develop → master` release. A `gate` job skips
  the heavy build on nights when `develop` had no new commit. Note: GitHub
  fires `schedule:` only from the default branch (`master`), so the cron
  activates once this reaches `master` (same caveat as
  `picasso-early-warning.yml`). (`.github/workflows/build-apptainer.yml`)
- **picasso-set clusterers run in the aggregation stage.** `picasso_dbscan`,
  `picasso_hdbscan` and `picasso_g5m` are now both-scope: in an aggregation
  workflow they cluster each channel in `channel_locs` independently
  (post-alignment per-channel clustering), mirroring `smlm_clusterer`, and
  write per-channel outputs plus a `per_channel` results summary. Their
  single-stage behaviour is unchanged. This lets the Manual → Workflow wizard's
  `picasso_*` clustering mapping validate when a manual analysis clustered after
  a cross-channel step.

- **`combine_channels` can combine a subset of channels.** A new optional
  `channels` parameter (a list of channel tags) combines only that subset into
  the new `tag` channel and keeps the other channels untouched, so a RESI
  dataset with several targets can combine, e.g., the GFP rounds into `GFP` and
  the ALFA rounds into `ALFA` (one `combine_channels` module each) while leaving
  non-RESI channels alone. Omitting `channels` combines all channels (the
  previous behaviour). Exposed in the GUI module editor.

- **Manual → Workflow wizard (GUI).** A new *Tools → Manual → Workflow…* wizard
  reconstructs a runnable aggregation workflow from a manually-performed picasso
  analysis. It scans the selected dataset root (raw acquisition folders + a
  manual-analysis subfolder), reads each channel's cumulative info-yaml chain to
  recover the ordered processing steps, maps them to workflow modules — the
  single-stage localize/undrift/zfit/pick and clustering (DBSCAN / HDBSCAN /
  G5M) steps to the **`picasso_*` picasso-set** modules (1:1 recapitulations of
  native picasso, for maximal fidelity to what was done by hand), and
  density/link/filter to the native both-scope modules (themselves 1:1 picasso
  wrappers, so they stay valid in the aggregation stage); the mapping is keyed
  on the exact picasso info
  step strings and parameter keys (verified against picassosr 1.0.0rc1, with
  backward-compatible fallbacks for the pre-1.0 key spellings since a manual
  analysis may predate the upgrade) with a flagged `manual` placeholder for
  anything it can't confidently map — and splits the sequence
  into single-dataset modules up to the first cross-channel step and aggregation
  modules from there on. Parameters that vary across channels are lifted to
  `("$$map", …)` tile columns; `find_similar` (pick-similar) thresholds that
  picasso does not persist are retro-calculated from the saved picks and
  localizations. The result is checked with `validate_workflow` and a per-step
  review table (with confidence flags), then applied into the Files tree and
  module lists so it can be run directly via the Run tab. The user browses
  straight to the manual-analysis folder (e.g. `analysis_manual`); the dataset
  root holding the raw movies — which can sit several levels above it — is
  auto-detected by walking upward and resolving the movies via the MicroManager
  naming convention (a direct lookup, no recursive tree walk), and is shown
  editable. Starts downstream from each channel's localized file by default
  (manual analyses begin from a localized file); tick *Also re-localize from
  the raw movies* to prepend load-movie + localize (parameters recovered from
  the hdf5 info). The review table is **editable**: columns stage · source ·
  file · confidence · module · parameters · notes, where the *file* column names
  the manual `.hdf5` a step first appears in, the *module* cell is a dropdown,
  right-click removes a step, and a channel selector shows per-channel resolved
  parameters; edits re-validate live and gate Apply. picasso's *Combine* maps to
  `combine_channels`; non-pipeline steps (*Convert units*, *Render : NeNA*) are
  skipped; a *Custom Batch Filtering Script* maps to `filter_locs` flagged
  (criteria not recoverable). Handles mixed picasso versions in the recorded
  info: numeric/physical parameters (nm, counts) are version-independent and
  converted to the units the modules expect, the `fit_method` enum (which
  changed across versions) is normalized to a current alias for the re-localize
  path, and the source picasso version(s) are surfaced in the findings (the
  workflow always runs on the installed picasso ≥1.0). Channel tags come from
  the acquisition root (before `_MMStack`) under raw-acquisition naming so each
  channel is distinct (fixing per-channel parameters); the parameters column
  resolves `filepath`/`#tags` to the selected channel's value; plain picasso
  *Render* (display-only) steps are skipped; and only unresolved placeholder
  modules block *Apply* (with an explicit reason) while *Apply to GUI* keeps the
  wizard open so the notes stay for reference. For a manual *Render : Pick*
  (mapped to `picasso_picked_locs`), the pick-similar thresholds (diameter,
  nlocs-per-frame, rmsd) are derived from the grouped picked localizations and
  put in the step's notes, so the user can switch the module to `find_similar`
  and reproduce the picks. Raw movies resolve even when the recorded `File` is a
  Windows path (so re-localization correctly uses `load_dataset_movie` with the
  raw file). Steps with no automatic mapping (display *Render*, unit
  conversions, a channel-alignment render) are kept as a `dummy_module`
  placeholder (removable, or reclassifiable via the dropdown) rather than
  dropped. A *Move selected step → aggregation* button makes the selected
  single-stage step the cross-channel boundary — it and every later step move to
  the aggregation stage with the save/load/documentation bridge modules
  rebuilt (useful when channel alignment was not recorded as a distinct step).
  The wizard opens non-modally so the main GUI stays editable while it (and the
  notes) remain visible. Reconstruction runs off the UI thread and reports a
  progress bar with a per-channel status line and a rough ETA (the slow part is
  loading each channel's localization file for the pick retro-calculation), and
  can be aborted mid-scan via a Stop button or the wizard's Cancel. New modules
  `manual_to_workflow.py` (Qt-free
  engine, with an optional `progress(message, fraction)` callback) and
  `wizard_manual_to_workflow.py` (PyQt6 wizard); a one-line `Tools` menu hook in
  `gui.py`.

### Fixed
- **`find_gold` default parameters shown in the GUI.** The `std_range` /
  `mean_rmsd` fields had no default (so they showed `0`, which the module treats
  as "unset" and silently falls back to `picasso.pick_gold`'s defaults). They
  now show the real defaults — `std_range` 1.4 and `mean_rmsd` 50.0 nm — so the
  values used are visible and correct.

- **Cluster-image listing filled the dropdown off the GUI thread.** The
  off-thread listing's completion handler was wired to the worker's
  `finished` signal through a lambda — a context-less functor connection
  that Qt runs in the *worker* thread, so the dropdown (a widget) was being
  mutated off the GUI thread (undefined behaviour / crash). The worker now
  echoes its context back through the signal and the handler is connected as
  a bound method, so Qt delivers it queued to the GUI thread. Also: the lazy
  auto-populate's one-shot flag is now consumed only once a listing actually
  launches, so a first view that can't attempt yet (no `image_dir`, or the
  connection can't be built) retries on the next view instead of giving up
  for the session. (`gui.py`)

### Changed
- **Run tab cluster config laid out as a grid.** The ~11 cluster controls
  (host, #nodes/#cores/#GPUs, partition/memory/timeout, modules, Apptainer
  image + List, faulthandler / CPU-only) were all in one `QHBoxLayout`, so each
  was squeezed too narrow to use. They now sit in a `QGridLayout` with
  stretching field columns, grouped by row (resources / scheduling / modules /
  image / debug), and the Memory/Timeout fields no longer carry a 100 px cap.
  The Files tab's aggregation buttons are regrouped one coherent row per group
  — utilities (Find in folder / Per-Channel Params / Clear), then all dataset
  actions (Add/Rename/Remove Dataset), then all channel actions
  (Add/Rename/Remove Channel) — instead of interleaved by verb. (`gui.py`)
- **Admin console hidden from the main GUI by default.** The *Tools → Admin
  console…* menu item now appears only when `AdminConsole.enabled: true` is set
  in `config.yaml` (default `false`) — it is cluster-admin tooling, not for
  every user. The standalone `picasso-workflow-admin-gui` command is unaffected.
  (`gui.py`, `config_template.yaml`)

### Added
- **Run tab Apptainer image dropdown auto-populates.** The first time the "Run
  on SLURM Cluster" sub-tab is shown, the shared folder's `.sif` images are
  listed over SSH and the dropdown is filled (defaulting to the image matching
  this GUI's version) — no need to hit "List". The listing runs off the UI
  thread so the window never freezes, and is deferred to that first view
  (not startup, which would connect on every launch); it is silent on
  failure (an offline/misconfigured cluster can't nag), while the "List"
  button still reports failures as before and is now also non-blocking.
  (`gui.py`)
- **Help → "Check for updates…".** A menu item that checks GitHub for a newer
  release on demand (off the UI thread) and reports the outcome in a dialog —
  newer available (with a download link + the passive banner), already up to
  date, or couldn't-check (with a link to the releases page). Parity with
  monet / PycroFlow. New `update_check.fetch_latest_release` (3-way result);
  `check_for_update` is now a thin wrapper over it (passive-banner behaviour
  unchanged). (`gui.py`, `update_check.py`)

### Changed
- **Admin console UX polish.** The Images tab now shows a label for *every*
  image — a `develop-<sha>` image displays its tag (e.g. `develop-ef8b42`)
  instead of a blank Version, and the Test column reads `test`/`lean` (Match
  still highlights only a clean release matching this GUI). The Test-runs tab
  gained a **List** button that fills the image dropdown from the shared mount
  (test images first), a selectable **Tiers 1-3** checkbox (so you can run any
  subset — tiers 1-3, tier 4, and/or template runs; tier 4 + templates gate on
  tiers 1-3 only when they're included), clearer *Test data dir* help, and
  wider image/data-dir/identity fields. (`picasso_workflow/admin/`)

### Fixed
- **Apptainer submit-path hardening (follow-up to the GUI/cluster Apptainer
  work).** `assemble_slurm_commands` now treats an empty `image_path` like
  `None` (host-conda `srun python`) instead of emitting `apptainer exec '' …`,
  and always `module load`s an Apptainer module in container mode (falling back
  to `DEFAULT_APPTAINER_MODULE` when the caller passes none, so `apptainer`
  resolves on a module-based HPC). `apptainer_config` drops null/blank
  `bind_paths` entries and `apptainer_exec_prefix` skips empty binds (no more
  `--bind ''` / `--bind None`). The results-folder auto-bind normalises a
  trailing slash and skips an empty path, and `create_slurm_script` quotes the
  `cd <working_directory>` so a results folder containing a space can't break
  the relative `start_workflow.py` launch. (`slurm_submit.py`, `gui.py`)

### Added
- **CI builds a `-test-` Apptainer image carrying pytest.** `build-apptainer.yml`
  now builds two variants from the one recipe via a matrix: the lean
  analysis/aggregation image (`picasso-workflow-<version>.sif`, unchanged) and a
  test image (`picasso-workflow-test-<version>.sif`, built with the `[dev]`
  extra) that the admin console's in-container test chain runs
  `pytest --pyargs picasso_workflow` inside. The `[dev]` extra is `sed`-injected
  into `deploy/apptainer/paint.def` (mirroring the existing `PW_REF` injection),
  so the recipe itself is unchanged. (`.github/workflows/build-apptainer.yml`,
  `deploy/apptainer/paint.def`)
- **Admin console can run the cluster test chain in-container.** The admin
  GUI's new *Test runs* tab submits the full tiered chain (tiers 1-3 -> tier 4
  + per-template workflows -> summary, with `afterok`/`afterany` dependency
  chaining) **inside an Apptainer image** -- `pytest --pyargs picasso_workflow`
  from the image, no cloned repo or conda env on the login node. Ports
  `tools/cluster_tests/submit_all.sh` to Python (`admin/testrun.py`) driving the
  existing `SlurmCommunicator`; stages per-tier sbatch scripts + the summarizer
  into a cluster scratch run dir (new `ClusterApptainer.test_results_dir`).
  Writable `NUMBA_CACHE_DIR`/`MPLCONFIGDIR` are passed into the read-only image
  so picasso imports; `PW_TEST_DATA_DIR` is bound + exported for tier 4. The
  summarizer moved to `picasso_workflow/cluster_tests/summarize.py` (importable
  in-image; a shim keeps `tools/cluster_tests/summarize.py` working) and runs on
  the node (not the container) since it needs `sacct`. Needs a test image
  carrying pytest -- `picasso-workflow-test-<version>.sif` (the *Test runs* tab
  defaults to it). `apptainer_exec_prefix` gained an `env=` parameter and
  `SlurmCommunicator` a general `put_file` staging primitive.
  (`picasso_workflow/admin/testrun.py`, `admin/core.py`, `admin/qt.py`,
  `slurm_submit.py`, `cluster_tests/`, `config_template.yaml`)
- **Cluster admin console (`picasso-workflow-admin-gui` / `-admin-cli`).** A
  separate PyQt6 window (also openable from the main GUI's *Tools → Admin
  console…*) that SSHes to the cluster login node to show the shared-mount
  Apptainer image inventory (filename · version · test/lean · size · mtime,
  highlighting the image matching this GUI's version), the SLURM queue
  (`squeue`) + recent jobs (`sacct`), and image-folder disk usage (`df`). Built
  on the existing `SlurmCommunicator` (subprocess ssh) + `CONFIG`, mirroring the
  monet / picasso-registry admin pattern (GUI-free `admin/core.py` with pure
  output parsers, `admin/qt.py`, `admin/cli.py`). First slice of the admin GUI;
  in-container test-run submission + a test image follow.
  (`picasso_workflow/admin/`, `slurm_submit.py`, `gui.py`, `pyproject.toml`)
- **GUI cluster runs execute inside a shared-mount Apptainer image.** The Run
  tab's *Start Workflow on Cluster* path now always wraps the workflow in
  `apptainer exec` (the generated `run_workflow_slurm.sh` `module load`s
  Apptainer and runs the image instead of the host `python`), so the cluster
  runs the same picasso-workflow version the GUI is driven with. A new
  `ClusterApptainer` config section (`image_dir`, `module`, `bind_paths`) points
  at the shared folder, and a Run-tab *Apptainer image* dropdown defaults to
  `picasso-workflow-<GUI version>.sif` with a *List* button that fills it from
  the shared folder over SSH. GPU requests add `apptainer exec --nv`
  automatically, and the run's results folder is always bound in. Shares the
  `apptainer_exec_prefix` command builder and `DEFAULT_APPTAINER_MODULE` pin
  with the cluster-submit worker so the two paths cannot drift.
  (`slurm_submit.py`, `gui.py`, `cluster_submit.py`, `config_template.yaml`)

### Changed
- **GUI workflow-config usability.** The aggregation/investigation file buttons
  (Add/Rename/Remove Dataset & Channel, …) now wrap onto several rows instead of
  being squeezed into one unreadably narrow row; the Files table/tree sizes its
  File Path column to content so a horizontal scrollbar reaches the full path on
  a narrow window instead of truncating it; and the Current Module editor / module
  list divider gets a sensible default split giving the module list more room.
  (`gui.py`)
- **SPINNA label-uncertainty screening and labeling-efficiency bootstrap
  delegate to picasso 1.0.0rc1 public APIs.** The home-grown per-target
  label-uncertainty scan in `outpost/spinna/wrappers.screen_label_uncertainty`
  (a per-candidate `spinna.compare_models_given_label_unc` loop) is replaced by
  a single `spinna.fit_label_uncertainty` call; the returned per-candidate
  scores still drive one screening figure per screened target, and the
  `(best_label_unc, scan, fp_figs)` return is unchanged. In
  `analyse.labeling_efficiency_analysis`, the manual bootstrap stoichiometry
  refit plus error-propagation closure for the LE standard deviation is
  replaced by `spinna.fit_le(..., bootstrap=True)`'s directly-returned
  `le_std`. **Behaviour change:** the reported `labeling_efficiency_std` is now
  picasso's direct-bootstrap std (which preserves the summed-to-one proportion
  correlation) rather than the old derivative error-propagation estimate, so
  numeric LE-std values differ. The consumed key shape
  (`labeling_efficiency_std`, a dict of target -> std on the 0-1 scale) is
  preserved; the previously unused `spinna_props_std` result now carries the
  `le_std` dict.
- **`fit_csr` now fits CSR on the localizations via picasso 1.0's public
  `postprocess.knn_density`, replacing the precomputed-nn-distances input and
  the forked `csr_knn` fitter.** The module reads `self.locs` /
  `self.channel_locs` (+ `self.channel_info`) directly instead of the
  `nneighbors` array/file; density now comes from `knn_density`'s pooled,
  edge-corrected MLE (`result["density"]`, in nm^(-d)) and the per-order KS
  p-values from its CSR simulations (`result["p_values"]`). The plot overlay
  uses `postprocess.knn_csr_pdf` on the returned histograms/edges.
  - The **`fit_bkg` / `bkg_fraction` background feature is dropped** (not part
    of `knn_density`); the `nneighbors` input and the `plot_max_dist` /
    `gof_window_coverage_warn` / `rho_bound` tuning knobs are removed. New
    knobs map straight onto `knn_density`: `kmin`→`k_min`, `kmax`→`k_max`,
    `min_dist`→`r_min`, `max_dist`→`r_max`, `dimensionality=3`→`use_z`,
    plus `n_simulations`.
  - **Wasserstein goodness-of-fit is preserved** (option a): per-order
    Wasserstein distance is recomputed between the measured histogram and the
    analytic `knn_csr_pdf` on the shared bin centres, so
    `wasserstein_distances_per_k` / `mean_wasserstein_distance` and the
    Confluence reporter are unaffected.
  - The `modulespec` `fit_csr` now `requires=["locs_undrifted"]` (was
    `["nn_distances"]`). The `outpost/spatial_stats/csr_knn` fitter
    (`estimate_density_from_neighbordists`, `nndistribution_from_csr`,
    `minimization_loglike`) is no longer called by the workflow (kept in-tree,
    its own tests retained). **Behaviour-changing redesign: real-data
    validation required** — CI only checks the wiring (picasso partly mocked).
- **`resolution_decorr_spatial` now uses picasso 1.0's public
  `postprocess.decorrelation` (true Descloux), not the home-grown fork.**
  The module previously called the known-buggy, non-Descloux fork
  `outpost/resolution/resolution_decorrelation.compute_decorr_spatial`,
  which rendered each region itself and ran a custom FFT-decorrelation.
  It now tiles the loc x/y extent into `region_size` µm regions and calls
  `postprocess.decorrelation` per region with a `((y_min, x_min),
  (y_max, x_max))`-nm `viewport`; picasso renders internally and
  auto-sweeps pixel sizes, returning the best Descloux resolution per
  region. Parameters: `n_r` → `n_radii`, `n_gauss` → `n_filters` (passed
  through); `pixelsize_render`, `smoothing_sigma`, `n_processes`,
  `r_min`/`r_max` and `apod_edge_width` are dropped (picasso owns
  rendering/apodization/filter geometry). Results keys `decorr_curve_mean`,
  `decorr_curve_std` and `r_values` and the averaged-curve figure are
  dropped (picasso's per-pixel-size results expose no single averaged
  curve); `fig_decorr` is now a per-region resolution histogram. No
  reporter consumed the dropped keys, so reporting is unaffected. The
  `outpost/resolution/resolution_decorrelation.py` fork is now unused by
  this module (still imported by its own unit test for
  `extract_resolution_decorr`); it is left in place, not deleted.

- **`binding_event_analysis` computes SBR via
  `picasso.postprocess.signal_to_background`** (retiring the hand-rolled erf
  integral), and additionally reports `loc_rate_drop`
  (`picasso.postprocess.localization_rate_drop`) and `destroyed_fraction`
  (`picasso.postprocess.docking_site_damage`), per the picasso-1.0 migration.
- **RSSO channel alignment now runs on `picasso.postprocess.align(method=
  "points")` + `lib.minimize_shifts` (nm-native, jackknife uncertainties).**
  The `align_channels` `"RSSO"` method retires the forked
  `outpost/alignment/shift_kernel.py` cross-correlation (and its global
  `_solve_optimal_shifts` solve) in favour of picasso 1.0's points-align, which
  cross-correlates the localizations of each channel pair, fits each shift and
  solves the per-channel shifts by weighted least squares. The per-pair shift
  histograms and the per-channel confidence figure are no longer produced; the
  reported shift uncertainties are now picasso's jackknife standard errors (nm).
  `max_shift` is now unambiguously **nm** (the old forked value was treated as
  ambiguous "px" and defaulted to 10); when unset it uses picasso's default of
  500 nm. The now-dead per-frame RSSO workers
  (`_compute_frame_to_dataset_shift` /
  `_compute_frame_to_dataset_shift_memory_efficient`) were removed, and the
  Confluence shift/uncertainty labels are corrected to nm.
- **CellMask morphology now runs on `picasso.masking`.** The four CellMask
  morphology primitives (`erode` / `dilate` / `filter_mask` /
  `component_masks`) now route through `picasso.masking`
  (`erode` / `dilate` / `fill_holes` / `label_components`, via the
  `_picasso_api` boundary), dropping the `scipy.ndimage` morphology ops
  (`binary_erosion` / `binary_dilation` / `binary_fill_holes` / `label`; the
  density-mask `zoom` / `gaussian_filter` stay). **Two behaviour changes:**
  (1) `erode` / `dilate` are now true-Euclidean and nm-accurate (picasso takes
  the distance in nm plus `pixel_size`, so the old nm→px rounding is gone), and
  they treat the image border as *not* a mask edge — a mask filling the whole
  array no longer erodes inward from the array boundary the way
  `scipy.binary_erosion` did. (2) Connected-component labelling is now
  **8-connected** (diagonal-touching regions merge into one component), vs
  scipy's 4-connected default. `SIGNATURE_CONTRACT` pins the four new
  `masking.*` signatures.

- **Adopt picasso 1.0 public APIs for the formerly-private reach-ins; pin
  `picassosr>=1.0.0rc1`.** picasso 1.0.0rc1 removed the four private symbols
  the workflow reached into, so `_picasso_api` now routes through the public
  replacements: `_FIT_METHOD_MAP` → `localize.resolve_fit_method` /
  `FIT_METHOD_ALIASES`; `__main__._spinna_batch_analysis` →
  `spinna.batch_analysis` (which returns the `__fitting_results` folder, so
  the SPINNA wrapper no longer reconstructs it); `localize._to_photons` →
  `localize.to_photons`; `spinna._targets_from_structures` →
  `spinna.targets_from_structures`. With the pick-similar migration below,
  `INTERNAL_SYMBOLS` is now empty (no remaining private picasso reach-ins);
  the new public calls are pinned in `SIGNATURE_CONTRACT`.

- **Pick-similar scanning delegates to picasso 1.0's public pick APIs.**
  `outpost/picks/picks.py` dropped its last two private reach-ins
  (`postprocess._pick_similar`, `postprocess._n_block_locs_at`): `pick_gold`
  now calls `postprocess.pick_similar(..., pick_size=<nm diameter>,
  n_locs_range=, rmsd_range=)` and `get_pick_similar_vals` calls
  `postprocess.pick_similar_candidates(..., pick_size=, min_n_locs=)`, mapping
  its `x`/`y`/`n_locs`/`rmsd` columns onto the `(x, y, rmsds, nlocs)` tuples
  the callers expect. The workflow's forked numba grid scan
  (`pick_similar_analysis`, `prep_pick_similar_kwargs`, `_get_block_locs_at`,
  `_locs_at`, `_rmsd_at_com`) and the `numba` import are removed; the gold
  selection and `(RMSD, n_locs)` candidate values are unchanged (verified
  against picasso 1.0.0rc1). `postprocess.pick_similar` /
  `pick_similar_candidates` are pinned in `SIGNATURE_CONTRACT`.

- **Net-gradient estimation delegates to `localize.estimate_min_net_gradient`.**
  picasso 1.0 upstreamed `AutoPicasso._auto_min_netgrad`'s background-peak
  method as a public API; the workflow now delegates to it (mapping
  `min_net_gradient` → `estd_net_grad`) and keeps the QC plot. (The separate
  Otsu-based `qc_advisor.filter_advisor.estimate_min_net_gradient` is a
  different advisor heuristic and is unchanged.)

- **Correspondence-free registration delegates to
  `registration.register_to_template`.** The forked ICP in
  `outpost/registration/icp.py` (rotation sweep + Kabsch + Hungarian match +
  ICP refine) is now a thin adapter over picasso 1.0's public
  `registration.register_to_template`, preserving the origami dict contract.

- **The Qt GUI is now a `[gui]` extra, not a base dependency.** `PyQt6` +
  `PyQt6-WebEngine` (≈530 MB of Qt6/WebEngine binaries) moved out of the base
  `dependencies` into a `gui` optional-dependency. They are lazy-imported — the
  top-level package, `AutoPicasso`, the workflow runners and the cluster-submit
  entrypoint import zero PyQt6 — so headless/analysis/cluster installs no longer
  pull them. `pip install picasso_workflow[gui]` for the desktop app;
  CI installs `.[dev,gui]` so the GUI tests still run, and the test suite skips
  `test_gui_*.py` when PyQt6 is absent (a lean install, e.g. the cluster
  Apptainer image, which is ~530 MB smaller as a result).

- **Migrate to picasso 1.0** (`picassosr>=1.0.0a1,<2`). picasso 1.0 is the first
  release with a stability promise and changes the API wholesale: every length
  is in **nm** (not camera pixels), identification settings are one
  `localize.IdentificationParameters`, progress is a single `progress`
  tracker (`lib.Progress`), and many functions now return their metadata
  alongside their result. The workflow is migrated across `analyse.py`
  (AutoPicasso) and the `picasso_set/*` CLI-mirror mixins:
  - **Identification/fitting:** `localize.identify` / `localize` take an
    `IdentificationParameters` (net-gradient threshold → `NetGradient`, box,
    temporal-median / Gaussian filters); `threaded`/`multiprocess` → `parallel`;
    `return_info` dropped; the workflow's `PicassoProgressProxy` (already a
    `lib.Progress`) is passed as `progress`.
  - **Units (nm):** `aim` `intersect_d`/`roi_r`, `postprocess.link` `r_max`,
    `clusterer` radii, `pair_correlation` `bin_size`/`r_max`,
    `compute_local_density` radius, `frc`/`render` viewports and
    `min_blur_width`, pick sizes — all converted to nm (multiplying by the pixel
    size where the value was previously passed to picasso as camera pixels, and
    dropping the former `/pixelsize` where it was already nm). `nena`'s
    precision and distance axis are now nm.
  - **Return shapes:** `undrift` → `(locs, info, drift)`; `link`,
    `compute_dark_times`, `compute_local_density`, `clusterer.*`,
    `find_cluster_centers` → `(…, info)`; `g5m` → `(centers, info, clustered)`;
    `align` → `(locs, infos)`.
  - **Dropped `pixelsize` args** on `clusterer.*`, `find_cluster_centers`,
    `plot_drift`; `minimum_ng` → `identification_method` on the spline / channel-
    registration / lateral calibrations; `undrift_from_fiducials` records
    `Pick diameter (nm)` (was `Pick radius (nm)`); `imageprocess.rcc`
    `callback` → `progress`; circular `picked_locs`/pick files use nm diameters.
  - Picasso's upstreamed `localize_frames` wrapper means the WP-2 picasso fork is
    no longer needed. The `_picasso_api` contract test stays green on 1.0.
  - **Final correctness is validated on the Gate-5 cluster/instrument round-trip**
    (the unit suite mocks picasso, so it checks wiring/return-shapes, not the
    nm-unit numerics end to end).

### Added
- **Run a single-dataset module only on some channels.** A single-dataset
  module may carry a reserved `#run_on_channels` key naming a per-channel
  boolean tile-parameter column; at run time it is compiled into a
  `conditional_branch` that runs the module only on channels where that column
  is truthy (others take an empty, no-op `if_false`), while the aggregation
  workflow still runs on every channel — e.g. cluster only RESI channels. In
  the GUI, a "Run only on channels where column:" control on the Current Module
  editor sets it (reusing the per-channel tile-parameter machinery). New pure
  helper `util.compile_channel_restrictions`.
- **GUI flags parameters whose behaviour/units changed in the picasso-1.0
  migration.** Affected parameter rows now carry an amber "⚠ changed" marker
  with a hover tooltip explaining what changed and when, so users revisit stale
  values (e.g. `align_channels.max_shift` now in nm, `fit_csr` `min_dist` /
  `max_dist` now in nm, the mask erosion/dilation distances
  `create_mask2.dilate_nm` / `refine_mask_by_density.smoothe_nm`). The marker
  auto-expires a few releases after it was introduced (0.7.0). The `fit_csr`
  GUI form was also corrected to match `analyse.fit_csr` (dropped the unused
  `nneighbors` / `fit_bkg` / `bkg_fraction` entries, added `kmax`,
  `n_simulations` and `gof_wasserstein_warn`, and marked `min_dist` / `max_dist`
  as nm), and a `resolution_decorr_spatial` form was added (it previously
  rendered no parameters).
- **Non-mocked picasso integration tests** (`tests/test_picasso_integration.py`)
  — a "golden pipeline" tier that runs the unit-sensitive analysis modules
  through the **real** picasso on tiny synthetic ground-truth data, asserting
  physical correctness / oracle equality: `identify` + `picasso_localize`
  (synthetic movie → nm coordinates), `dbscan` (nm) · `picasso_dbscan` (px→nm)
  · `smlm_clusterer` · `picasso_g5m` (the `(centers, info, clustered)` reorder)
  · `link_locs` (px→nm) · `summarize_dataset` NeNA (oracle) · `density` (px→nm)
  · `picasso_pair_correlation` (px→nm oracle) · `picasso_frc` (nm viewport) ·
  `picasso_mask_locs` (4-tuple + nm blur).
  These catch nm↔px unit regressions that the mocked suite cannot (a mock
  accepts any argument). CPU-only and small, so they stay CI-fast; they sit
  between the mocked unit tests and the Gate-5 on-cluster round-trip. Prompted
  by this migration — a real render-stage test was the only thing that caught a
  viewport double-conversion the 900 mocked tests passed straight through.

### Fixed

- **`conditional_branch` now owns resolution of its sub-workflow payload**, like
  `branch` already did: the workflow runner no longer pre-resolves `$`-commands
  in a `conditional_branch`'s `if_true` / `if_false` sub-modules at the wrapper's
  index (which resolved sibling/previous-result references at the wrong point and
  polluted the saved parameters with `*_originalnocmd` keys). The module resolves
  its own pieces via the injected executor.
- **Investigation workflow coordinator renamed to
  `InvestigationWorkflowCoordinator`** (from `InvestigationCoordinator`) to
  match the `SingleWorkflowCoordinator` / `AggregationWorkflowCoordinator`
  convention and the name the GUI emits; the old name stays importable as an
  alias. The GUI's Investigation script generation was additionally stale (it
  built a driver whose constructor args and run method no longer match the
  coordinator), so the GUI now refuses to emit a broken Investigation script
  with a clear message instead; fixing the generator is tracked separately.
- **`filter_locs` `quantile`/`zscore` threshold conversion fixed.** In
  `quantile` mode the maximum threshold was computed from the *minimum*
  quantiles (the comprehension iterated `all_xmin` for both bounds), collapsing
  the keep-band and discarding almost everything. Additionally, both the
  `quantile` and `zscore` branches applied the *last* field's statistics to
  every field when filtering on multiple fields. Both branches now convert each
  field's thresholds from its own distribution. (`analyse.py`)
- **GUI: "Clear list" (single-workflow file table) now asks for confirmation**
  before removing all files, matching the aggregation tree's existing "Clear"
  prompt. (`gui.py`)
- **GUI: "Previous Module Result" now lists the correct module when composing a
  not-yet-added module.** The command dialog showed the second-to-last module's
  results because it did not account for the new module's prospective insertion
  slot; it now mirrors `add_module`'s insert position. (`gui.py`)
- **GUI: added a "Duplicate module" workflow-list context-menu action**, so the
  same module can appear twice in a row without adding it elsewhere and moving
  it. (`gui.py`)
- **GUI module-parameter forms corrected to match what `analyse.py` actually
  reads.** The hand-coded `ModuleDescriptor` forms in `gui.py` had drifted from
  the real `AutoPicasso.<module>` parameter contract. This fixes two `KeyError`
  hazards (`find_cluster_motifs` was missing the required `cellfraction_threshold`;
  `dbscan_molint` exposed dead `radius`/`min_samples`/`interaction_threshold`
  instead of its real `[]`-accessed keys), renames pre-migration/misnamed keys
  (`ripleysk2` `fraction_exclude` -> `fraction_exclude_self` plus the added
  `normalize_to_bulkfraction`/`aggfun`; `link_locs` `max_distance`/`max_frame_gap`
  -> `d_max`/`tolerance`), fills in forms whose real params were empty `{}` stubs
  (`resolution_analysis`, `resolution_frc_spatial`, `create_mask`,
  `ripleysk_average2`, `manual`, `protein_interactions`, `interaction_graph`,
  `pairwise_module_executor`), and removes dead fields across `find_gold`,
  `find_similar`, `find_structures`, `nneighbor`, `create_mask2` and adds missing
  `pick_origami` (`contour_threshold`/`n_plot_columns`) and
  `labeling_efficiency_analysis` (`bootstrap`) keys. A new
  `tests/test_gui_form_contracts.py` pins each form to its analyse param set.
  Pre-existing drift found during the picasso-1.0 migration wrap-up; unrelated
  to that migration.
- **Ripley's K edge correction again excludes the field-of-view border.**
  After the CellMask morphology migration to `picasso.masking.erode` (which,
  unlike the former scipy erosion, does not treat the image border as a mask
  edge), `ripleysk2`'s `edge_correction` no longer trimmed the mask at the FOV
  border, so localizations within `max_r` of the image edge were kept and
  biased K/L for border-touching cells. `CellMask.erode` gains a
  `border_is_edge` option (pads the mask with a False border before eroding,
  a no-op for masks not touching the border) and the edge correction now
  passes `border_is_edge=True`, restoring the pre-migration behaviour while
  keeping the nm-accurate Euclidean erosion.

- **picasso 1.0 migration code review (finder -> verify -> fix).** A review of
  the migration found that it had updated the picasso *call sites* but missed
  the workflow's own *coordinate arithmetic*: since picasso 1.0 returns
  `x/y/lpx/lpy/drift` in nm, every remaining `coord * pixelsize` (correct in
  0.11, where locs were camera pixels) was a silent ~130x double-conversion.
  Fixed across the modules the migration diff never touched:
  - **nm double-conversions removed:** `resolution_autocorr` coords, the
    `median-loc-precision` metric, the drift-trajectory plots, the SPINNA
    `exp_data` prep (x/y were scaled while z was not), the center-of-mass /
    active-ROI `render` viewports (ROI/zoom size and the µm labels), and
    Ripley's K `convert_picasso_to_coords` (both spatial-stats modules).
  - **Pick-file round-trip:** `_picasso_set_save_picks` now writes via
    `io.picks_dict` (1.0 format marker + nm size keys) so Circle/Rectangle
    picks reload (only Square had been migrated).
  - **`picasso_g5m`** guards the `(None, info, None)` empty return instead of
    `len(None)`.
  - **Removed `picasso_cluster_combine` / `picasso_cluster_combine_dist`**
    entirely (spec + implementation + params/summaries + tests): picasso 1.0
    dropped `postprocess.cluster_combine` / `cluster_combine_dist`, so leaving
    selectable specs would let the recommender route to a dead module
    (`nn_distances` is still provided by `picasso_nneighbor`).
  - **Missing pixel size** now raises a clear error at the nm-conversion sites
    (`_require_pixelsize_nm`) instead of `value * None`.
  - **`_picasso_api` contract extended** to pin the new 1.0 surface
    (`NetGradient` / `IdentificationParameters`, and the keyword params of
    identify/fit/localize, link, clusterer, aim, g5m, picked_locs, mask_locs,
    generate_image, the calibrations) so a future picasso rename fails in CI.
  - The non-mocked integration tier (`test_picasso_integration.py`) was extended
    to lock these in (median-loc-precision nm, pick-file round-trip, g5m-empty,
    Ripley coords).
- **`@profile_resource_usage` now runs the module body exactly once.** It handed
  the callable to `memory_profiler.memory_usage((func, args), ...)`, which
  re-executes a fast function several times (7x in memory_profiler 0.61) to
  collect memory samples — corrupting any *stateful* module. In particular
  `gaussian_mixture_cluster` (the only module still carrying the decorator) has
  g5m replace the `group` column with `group_input`, so the re-run failed
  "Localizations must be grouped". The decorator now samples this process's RSS
  in a background thread around a single `method(...)` call (mocks hid this —
  they return the same value on every re-run). `memory-profiler` is dropped as a
  dependency.

- **WP-11 code review (finder -> verify -> fix), 4 fixes:**
  - **Held-out guard now VALIDATES instead of re-selecting.** It previously took
    the argmin/argmax over the held-out scores of *every* candidate -- held-out
    selection bias that just moves overfitting to the held-out split. Now the
    SEARCH set selects the winner and the held-out split only validates it: the
    winner is shipped only if it beats the data-driven DEFAULT on held-out, else
    it reverts to the default (so a config that only won the noisy search set is
    not shipped). Two tests replace the degenerate one (revert-on-overfit +
    keep-when-generalizes).
  - **Int bounds guard rejects a non-integer value** for an `int` param.
  - **A non-positive grid `step` is rejected** (`_validate_space`) instead of
    yielding an empty axis and a silent no-op "optimization".
  - **Grid truncation at `max_evals` now warns** (it drops the tail of the
    lexicographic enumeration, which could exclude the optimum).
  +2 regression tests; 25 self-optimize tests; 864 pass. Determinism + the
  minimize/maximize direction were confirmed sound (mutation-tested).

- **Outpost / QC bug sweep (finder -> verify -> fix).** A review of the
  `outpost/`, `qc_advisor/` and `backfill/` modules the picasso-1.0 migration
  diff never touched found a second wave of the same nm↔px double-conversion
  plus several independent correctness bugs:
  - **nm double-scaling removed** (picasso 1.0 stores `x`/`y`/`lpx`/`lpy` in
    nm, so a leftover `* pixelsize` was a ~130x error): the FRC renderer
    (`resolution_frc.render_image_histogram` + all render paths), image
    **decorrelation** coordinate bounds, **PPAC** KDTree coords, the CellMask
    coordinate conversion (`masking.mask.picassolocs_to_coords`), the
    `qc_advisor.filter_advisor` precision filter/suggestion (`lpx/lpy`), and
    the `backfill.metrics` `lp_x_nm`/`lp_y_nm` registry metrics.
  - **Binding-event SBR used a 1 nm integration bound:** `sx`/`sy` are in nm
    in picasso 1.0, so `CalcMaxPhotonsPixel`'s `bounds = 0.5` integrated the
    PSF over ±0.5 nm instead of ±0.5 camera pixel, collapsing the peak-pixel
    photon count (and thus SBR) to ~0. `Measurement` now takes `pixelsize`
    and uses `bounds = 0.5 * pixelsize`.
  - **Negative backgrounds reached the SBR:** `binding_events` `Begin`
    discarded the `cleaning_bg()` return (it filters `bg <= 0` rows but does
    not mutate in place); now `self.table = self.cleaning_bg()`.
  - **Pick block-scan off-by-one:** `picks._get_block_locs_at` used the
    count-variant's strict `0 < k < K` / `0 < lx < L`, skipping block row and
    column 0; the retrieval variant needs inclusive `0 <= …` (matching
    picasso's `_get_block_locs_at`).
  - **`compute_frc_spatial` tuple/UnboundLocalError:** `extract_resolution`
    returns `(resolution, cutoff)` — the smoothed/mean values were stored as
    the tuple (so `results["resolution"]` was a tuple, not a float); and
    `resolution_mean_fromcurve` was undefined in the `smoothing_window <= 0`
    branch, raising `UnboundLocalError`. Both fixed.
  - **Shift-kernel px/nm (deferred):** `outpost/alignment/shift_kernel.py`
    and the RSSO path use camera-pixel constants (0.1-px bins, 0.5/0.01-px
    Gaussian seeds) and an ambiguously px-vs-nm `max_shift` radius on nm
    coordinates. A correct fix is a px/nm audit of the whole alignment fork,
    which picasso 1.0's `postprocess.align(method="points")` replaces; folded
    into the deferred picasso-1.0 API migration rather than patched here.
  - **Image decorrelation resolution halved:** `extract_resolution_decorr`
    returned `2 / kc_max`, i.e. twice the Descloux resolution; it now returns
    `1 / kc_max` (`= 2 * pixelsize / r_cutoff`). (A faithful switch from the
    threshold-crossing to the paper's peak-tracking needs a rewrite of the
    decorrelation function itself — phase-whitening — validated against
    reference data, and is deferred.)
  - **Ripley's K `deltar` sign:** `radial_distribution_function` /
    `overpopulation` built the trailing radius bin with a *negative* width
    (`r[1]-r[2]`), corrupting the last RDF bin and the overpopulation
    baseline; now a positive bin width.
  - **CSR k-NN (`spatial_stats.csr_knn`):** `fit_bkg=True` raised in L-BFGS-B
    (`x0` length 2 vs `bounds` length 1) — the background fraction now gets its
    `(0, 1)` bound; and the CSR+background model is now a normalized mixture
    `(1-f)·CSR + f·uniform` (the CSR term was previously left at weight 1).
  - **SPINNA batch results:** the wrapper looked for `<name>_fitting_results`
    but picasso writes `<name>__fitting_results` (double underscore) — results
    were silently not found.
  - **Protein-interaction map (`analyse.protein_interactions`):** called
    `single_spinna_run(dict)` positionally with the wrong keys
    (`fit_NND_bin`/`fit_NND_maxdist`) — a guaranteed `TypeError`; now
    `single_spinna_run(**params)` with `NND_bin`/`NND_maxdist`. The homodimer
    structure geometry ignored `structure_distance` and mis-indexed the
    lattice (wrong row index); it now scales to the physical spacing and
    matches the heterodimer convention. A real (now collected)
    `test_protein_interactions` replaces the no-op stub that hid the crash.
  - **`pick_gold` RMSD window:** `std_rmsd` was tied to the localization count
    (`0.25 * n_locs`), making the RMSD criterion a no-op; it now scales with
    the RMSD, and the `mean_rmsd` default moved from the pre-1.0 pixel value
    (0.4) to an explicit nm value (50 nm).
  - **FRC parallel splits:** `compute_frc_averaged(parallel_splits=True)`
    passed an unpicklable nested closure to `ProcessPoolExecutor`; the split
    worker is now a module-level, picklable function.
  - **Shift-kernel fallback arity:** the `total_mass == 0` branch of
    `_find_peak_center_of_mass` returned 6 values where callers unpack 8 (a
    `ValueError`); it now returns the full 8-tuple like the other paths.
  - **CellMask density:** `from_mol_coords` zoomed the density with
    `scipy.ndimage.zoom` (which interpolates, not conserving the integral),
    over-estimating `mean_density`/`densities` by `factor**2` (4x by default);
    the zoom is now divided back by `factor**2`. And `random_points` built its
    coordinate grid with `meshgrid(..., indexing="xy")`, transposing x/y for
    non-square masks — now `indexing="ij"`.

### Added

- **WP-11 offline parameter self-optimization (`self_optimize.py`):** an
  advisory auto-tune stage that searches a caller-supplied, flagged-param
  `ParamSpace` for the params that best hit an objective metric (maximize, or
  minimize for the A1/C19 lower-is-better set — direction reused from the
  recommender's `_LOWER_IS_BETTER`, caller-overridable). `optimize(...)` fans
  every candidate out through an injected `evaluate_fn` seam (a cluster
  analysis run in production — see `cluster_evaluator` over the WP-9
  cluster-submit path; a synthetic objective in tests), returns an
  `OptimizeResult` (best params + rationale + full search provenance), and
  writes the chosen params + search trace back to the registry **best-effort /
  non-blocking** (lazy `picasso_registry` import; a registry outage never fails
  the optimize). Strategies: `"grid"` (cartesian over per-param grids) and a
  dependency-light few-round `"coordinate"` descent with seeded random restart.
  Every candidate is clamped/asserted **in-bounds** (bounds property); a
  `holdout_eval` split re-scores the winner and prefers the config that also
  wins held-out (guards against overfitting the search set); all search is
  driven by a recorded `seed` (reproducible). Additive/opt-in; the package still
  imports headlessly without picasso-registry.

### Fixed

- **WP-10 recommender code review (finder -> verify -> fix), 5 fixes:**
  - **Never-raises contract held:** an invalid `conditions['scope']` no longer
    raises `ValueError` out of `recommend_workflow` -- it falls back to goal
    inference.
  - **Choice-point ranking no longer mixes metrics:** `_variant_scores` scores
    every candidate on ONE shared optimize-tier metric (the highest-priority one
    any candidate has), instead of averaging incommensurable per-row metrics
    (NeNA nm vs drift-residual nm).
  - **No noisy swaps:** a role's template default is only replaced when the
    winning variant clears `MIN_COHORT_SAMPLES` (3) AND beats the default -- a
    single lucky cohort run can't flip the pipeline (`source:
    template-default-kept` records the held default).
  - **`_alternatives` excludes higher-`requires` variants** (e.g.
    `undrift_from_picked` needs `picks`), so a cohort-driven swap can't produce
    an unorderable graph that silently reverts the whole recommendation.
  - **`node_defaults` honors all three documented shapes** (`{module:{param}}`,
    dotted `module.param`, and bare `param` applied to modules that declare it).
  - Known latent limitation (not currently triggered -- shipped recipes start
    the aggregation phase with an aggregation-only loader): `_split_aggregation`
    keys the phase boundary on the first aggregation-only module, so a dual-scope
    module placed before it would be assigned to the single phase. +5 regression
    tests; 23 recommender tests; 839 pass.

### Added

- **WP-10 — sample-aware workflow recommender (`picasso_workflow/recommender.py`).**
  `recommend_workflow(conditions, goal, registry, db_client, dataset_uri=None)`
  turns a goal + coarse descriptor conditions into a runnable, ordered
  `(module, params)` workflow the existing `WorkflowRunner` /
  `AggregationWorkflowRunner` execute **unchanged** — **advisory only**, the
  recommender never gates. Built as four pure-ish, independently-tested layers:
  - **Layer 0 — `select_modules`** picks a `templates.Template` keyed by `goal`
    (question-type) + the ratified-coarse descriptor axes (sample_type /
    modality / dimensionality — **no A2 leaf vocab**) and resolves it to a
    concrete default; falls back to a sane default template when nothing matches.
  - **Layer 1 — `resolve_choice_points`** swaps each mutually-exclusive `role`
    (undrift, clusterer, …) for the variant with the better A1/C19 optimize-tier
    metric over the **taxon-distance-ranked cohort** (`db_client.cohort`, joined
    to `analysis_run` → `metrics`); keeps the template default when there is no
    history (explainable). Variant alternatives are scope- and module_set-safe.
  - **Layer 2 — `recommend_parameters`** seeds params from the taxon node
    (`db_client.node_defaults`) and records the WP-7 learned per-cohort ranges
    (latest `cohort_metric_range` per metric) as hints — conservative: only
    overrides a template default when the cohort evidence is real.
  - **Layer 3 — `topological_order`** orders the modules over the ModuleSpec
    `requires`/`provides` DAG and asserts the result passes `validate_workflow`
    (aggregation workflows are validated per-phase in their own scope).
  - Persistence + feedback: `persist_recommendation` writes `recommended_spec` +
    `recommender_version` onto an `analysis_run` row; `capture_operator_feedback`
    diffs the operator's final workflow against the recommendation (reusing
    `templates.compute_config_diff`) into a `feedback` row.
  - picasso-registry is **not** a dependency — `registry` / `db_client` are
    injected and all registry I/O is best-effort (a registry outage degrades the
    recommendation, never raises); the package imports headlessly without it and
    the registry-backed tests skip on hosted wheel-only CI.
  - **Note (soft precondition A7, open/low-priority):** the Layer-0/1 choice
    space is only as rich as the current ModuleSpec annotations; the A7
    module-annotation curation cadence is not yet decided, so the recommender
    proceeds on the present annotations and improves automatically as they do.

### Fixed

- **WP-9 Phase C code review (2 parallel finders → verify → fix):**
  - **sbatch `#SBATCH` directives are no longer `shlex.quote`d.** SLURM parses
    `#SBATCH` lines itself (no shell), so a quoted value would put the quote
    chars literally in the filename — directive values (`--output`/`--error`/
    `--job-name`/`--partition`/…) are now emitted raw; the `apptainer exec`
    SHELL command keeps its `shlex.quote` (where spaced data paths actually
    appear).
  - **No more orphaned `status='running'` analysis_run on submit failure.** The
    analysis_run (append-only, status set once) + the `claimed→running`
    transition now happen AFTER the sbatch submit succeeds, with a client-minted
    id embedded in the script; a pre-launch failure leaves the hand-off
    `claimed` for a clean `_fail`→re-ready and records nothing.
  - **A malformed claim no longer strands a dataset.** `acquisition_run_id` is
    read defensively (guarded no-op) instead of a `KeyError` escaping `run_once`
    with the hand-off stuck in `claimed`.
  - **`_fail` tries `claimed` before `running`** so it can't clobber a hand-off
    another actor legitimately advanced to `running` (marking a live job
    failed). The gui.py→slurm_submit.py extraction was independently verified
    behavior-preserving. 852 tests; black 26.5.1 + flake8 clean.

### Added

- **WP-9 Phase C — the cluster-submit worker (sbatch-over-SSH, undrift-first).**
  New non-GUI module `picasso_workflow.cluster_submit` with a
  `ClusterSubmitWorker` that hands one QC-passed dataset to the SLURM cluster:
  it atomically `claim_handoff`s a `ready` dataset (exactly-once; a second
  worker gets `None`), stages only the **localizations** to cluster scratch
  (never the raw movie; C33/C15), creates the cluster aggregation's
  `analysis_run` in the registry, submits an sbatch job that `module load`s the
  pinned Apptainer version (`apptainer/1.4.1` — the lowest on the target node
  group, C10) and runs the recommended **undrift-first** aggregation inside the
  dev-container image, and transitions the hand-off `claimed → running`. The
  cluster job closes the loop via `cluster_writeback(... running → done/failed)`
  + final metrics (emulated in tests; the real cluster run is a user-side
  smoke test) through a `run` CLI entry (`python -m
  picasso_workflow.cluster_submit run`) that executes
  `AggregationWorkflowRunner` with a minimal (Confluence-less) reporter/analysis
  config. A submit failure after a successful claim marks the hand-off `failed`
  — merging the failure reason into the existing locs `detail` so the dataset is
  never lost and stays re-queueable; because `reready` resets the mutable
  hand-off `detail`, the locs pointer also resolves from the acquisition_run's
  durable `extra.locs`, so a failed+requeued dataset can't strand in a
  can't-find-locs loop. Every remote path the worker emits into a shell command
  or `#SBATCH` directive is `shlex`-quoted (lab folders contain spaces, e.g.
  "channel 0.hdf5" — unquoted it would word-split `--spec <half-a-path>`); the
  shared `SlurmCommunicator.submit_job` likewise quotes the script path. A new
  undrift-first `standard_aggregation_workflows.cluster_aggregation` recipe (+ a
  `cluster_aggregation` template) is the submitted default.
- **WP-TEMPLATE Phase 3 — registry-backed conformance sink.** The cluster
  submit worker attaches the submitted workflow's template-conformance record
  (via `templates.template_conformance_record`) into the `analysis_run` **at
  creation**, under `extra["template_conformance"]` (append-only / set-at-
  creation — no migration). This wires the Phase-3 hook the MVP left open.
- **Qt-free SLURM/SSH transport (`picasso_workflow.slurm_submit`).**
  `SlurmCommunicator` (SSH + sbatch-over-SSH) was factored out of `gui.py` into
  a new PyQt-free module so the cluster-submit worker can reuse the exact same
  transport without importing Qt. `gui.py` re-exports it, so GUI call sites and
  tests (`gui.SlurmCommunicator(...)`) are unchanged.
- **WP-7 range write-back to the registry (opt-in, best-effort).** The backfill
  can now persist its learned per-taxon expected-metric ranges to the registry
  as append-only `cohort_metric_range` rows (one per taxon+metric, carrying
  `p05`/`p50`/`p95`/`n`/`source`), not just to the JSON sidecar.
  `picasso_workflow.backfill.ranges` gains `write_ranges_to_registry(client,
  ranges, *, source=...)` and an optional `registry_client=` param on
  `compute_taxon_ranges`; the `ranges` CLI gains a `--to-registry` flag. The
  write is best-effort — a registry hiccup is logged and swallowed, never
  raised, and never loses the `--out` sidecar (which stays the fallback). The
  registry client is imported lazily (picasso-registry is not a base/dev dep),
  so the new tests carry the `@requires_registry` skip and the package still
  imports headlessly on the wheel-only CI.

### Fixed

- **Gate-3 CI prep: the registry-integration tests skip on the hosted wheel-only
  runner.** The WP-6 / WP-7 tests that use picasso-registry's server-backed
  `mock_registry` (FastAPI TestClient) now carry a `@requires_registry`
  `skipUnless` guard — picasso-registry is deliberately NOT a picasso-workflow
  dependency (base stays wheel-only / hermetic), so on the hosted `develop` CI
  (`pip install -e ".[dev]"`, no picasso-registry) these 10 tests skip instead
  of erroring, while they still run in the full dev container. The package
  imports headlessly without picasso-registry (all its imports are lazy); the
  pure parse/metric/CSV unit tests always run. Pre-empts the C16
  green-in-container / red-on-hosted trap before promoting to `develop`.

- **WP-7 code review (2× parallel finders → verify → fix):**
  - **Content-aware dataset identity — no more silent data loss.** The backfill
    `run_id` was derived from `basename|frames` only, so two DISTINCT datasets
    sharing a filename + frame count (common when a pipeline emits uniform
    `locs.hdf5` names and the distinguishing metadata is in the folder) collided
    to one id and the second was silently dropped. A cheap `locs_signature`
    (n_locs + nan-summed x/y) now rides into the identity, so distinct data gets
    distinct ids (both ingest) while an exact copy still dedupes.
  - **`--dry-run` no longer mutates the registry.** `ingest --dry-run --labels`
    created taxon nodes via `ensure_taxon` before the dry-run guard; dry-run now
    performs no registry write (the store is append-only).
  - **UTF-8-BOM label CSVs no longer silently voided.** `read_label_rows` opens
    with `utf-8-sig`, so an Excel "CSV UTF-8" export (BOM) doesn't turn the first
    header into `﻿run_id` and drop every row as run-id-less.
  - **Non-finite NeNA stays NULL.** `compute_nena_nm` guards a fit that
    converges to NaN/inf without raising, and `compute_metrics` drops any
    non-finite float at its boundary, so an invalid-JSON `NaN` never reaches the
    POST.
  - **Zero-loc datasets emit no density** (an empty acquisition is not a 0.0
    density sample that would drag a cohort band). +6 regression tests.

### Added

- **WP-7 flat-archive backfill (`picasso_workflow/backfill/`).** Bootstraps
  real cohort history from the pre-automation *flat* archive (raw movies +
  picasso ``*_locs.hdf5`` + ``.yaml`` info, NOT picasso-workflow-structured)
  into picasso-registry via the ``/bulk`` endpoint. Mirrors
  ``picasso_registry.backfill_liveloc`` (per-file parse → map → ``bulk_ingest``,
  content-derived stable ``run_id`` for idempotency, ``--dry-run``, per-file
  error reporting). Four pieces + three CLIs:
  - ``metrics`` — the metric vector straight from the hdf5: ``n_locs``,
    localization precision (``lp_x_nm``/``lp_y_nm`` from ``lpx``/``lpy``),
    ``photons_median``, ``background``, PSF σ, ``net_gradient_median``,
    ``density_locs_um2`` (from the ``.yaml`` FOV extent); **NeNA
    (``nena_nm``) via picasso ``postprocess.nena`` through the
    ``_picasso_api`` boundary** (not reimplemented). Kinetics/drift/clustering
    need a processing pass and are **out of scope** for this MVP (left absent →
    NULL); raw re-localization is out of scope too. Missing features stay
    absent/NULL rather than guessed.
  - ``parser`` — ``.yaml`` + folder-name convention features and the stable
    content-derived ``run_id`` + the ``metadata_complete`` gate.
  - ``csv_import`` — curated taxon + good/bad label CSV (keyed by ``run_id``) →
    taxon on the experiment (at ingest, via ``--labels``) + ``qc`` / ``feedback``
    rows. Because the registry is **append-only** (insert-only, no PATCH),
    taxon↔experiment linkage is set at experiment creation; the standalone
    ``import_labels`` CLI appends qc/feedback to already-ingested runs and warns
    it cannot retrofit a taxon.
  - ``ranges`` — per-taxon expected-metric ranges (p05/p50/p95/n) learned from
    **metadata-complete, non-simulated, taxon-labeled** records only; returned
    (and optionally written to a JSON sidecar — the append-only taxonomy row is
    not updated).
  - CLIs: ``picasso-workflow-backfill-locs`` / ``-labels`` / ``-ranges``.

### Fixed

- **WP-TEMPLATE-CONFORMANCE code review: an aggregation template's default now
  covers the whole pipeline.** ``Template.resolve`` previously returned only the
  recipe's ``aggregation_modules``, so a change to the per-dataset
  ``single_dataset_modules`` half (e.g. ``box_size``, fit params, an added
  single-dataset step) was invisible to both ``template_version`` and
  ``config_diff`` — and an aggregation run has no separate single-dataset
  template run to catch it. ``resolve`` now returns ``single_dataset_modules``
  followed by ``aggregation_modules`` (the two phases' module names are disjoint
  in the shipped recipes), so the version/diff see the full content.
- **WP-6 code review: per-module registry ``scope`` is no longer hardcoded to
  ``"single"``.** The aggregation runner now sets ``registry_scope =
  "aggregation"`` on the sub-runner that executes the aggregation modules, and
  ``_log_module_to_registry`` reads ``self.registry_scope`` (default
  ``"single"``) — so aggregation-scope metrics are not mislabeled as single in
  the registry's ``Metrics.scope`` column. Documented as a deferred limitation
  (WP-9 hand-off): aggregation runs fan one ``run_id`` out to N per-dataset
  sub-runners whose ``module_index`` restarts at 0, so ``(run_id, index)`` is
  not yet unique across sub-runs; single-dataset preprocess (one runner, unique
  indices) is unaffected. Inject the registry via ``base_url`` for aggregation
  runs — a live client *object* in ``analysis_config`` is not deepcopy-safe.

### Added

- **WP-TEMPLATE-CONFORMANCE — versioned analysis templates + deviation logging
  (`picasso_workflow.templates`).** Standardize analysis without mandating one
  workflow (A19/C30). Additive/opt-in; nothing is gated. Phases 1–2 (the MVP);
  Phases 3 (registry sink) and 4 (recommender) are left as documented hooks.
  - **Phase 1 — versioned templates.** `TEMPLATE_REGISTRY` registers the
    existing recipes (`minimal`, `picasso_native`, `minimal_channel_align`) as
    `Template` objects, each carrying a `template_id`, a content-hash
    `template_version`, a coarse `question_type` tag, and optional coarse
    descriptor-match tags (ratified A2 axes only — no leaf vocabularies).
    `Template.resolve()` materializes the concrete default (ordered module list
    + params). `template_version` is a SHA-256 over the canonical JSON of the
    resolved default (per-run filepaths/directives normalized out), so it is
    stable across runs and changes iff the template's modules/params change.
  - **Phase 2 — deviation logging (MVP sink = the existing qc.json sidecar).**
    `compute_config_diff` mechanically diffs a run's resolved workflow vs the
    template default into `{param_overrides, modules_added, modules_removed}`;
    `derive_conformance` → `exact` / `param-override` / `structural-deviation`
    / `ad-hoc`. `write_conformance_to_qc` / `log_run_conformance` append
    `template_id`, `template_version`, `config_diff`, `conformance` under a
    `template_conformance` key in `qc.json`, additively (existing fields
    preserved). Runs with no registry and no recommender.
- **WP-6 — `preprocess` single-dataset recipe + thin registry client.** The
  authoritative-localization reduction run when a FOV/round completes, and the
  per-module provenance logging that feeds the picasso-registry corpus.
  - **`standard_singledataset_workflows.preprocess`** — a location-agnostic
    single-dataset recipe `load_dataset_movie → identify → localize → render →
    save_single_dataset`. **No undrift** here: drift correction (and
    aggregation) run on the SLURM cluster, and only localizations cross to it
    (C33/C15). `validate_preprocess` validates it against `MODULE_REGISTRY`,
    seeding the cluster-deferred `locs_undrifted` capability so render/save
    (which predate the acquire→cluster split) don't read as missing a step.
  - **Reuse of the lossless live locs (`live_locs.py`).** When the live pass
    was lossless and still valid for the movie — decided by **checksumming the
    frame range** (`frame_range_checksum` + `reuse_live_locs`) against a
    `LiveLocsDescriptor` — the live localizations are authoritative, so the
    recipe loads them (`load_dataset_localizations`) and **skips
    re-localization** entirely; any mismatch (lossy pass, partial coverage,
    changed data) falls back to re-localizing. The upstream live-locs
    provenance type is not in this repo yet (WP-4), so the descriptor is a
    documented, tested seam the caller supplies.
  - **`registry_client.RegistryLogger`** — a thin, **best-effort, non-blocking**
    wrapper that POSTs **one metrics record per module** plus artifact pointers
    to picasso-registry, all keyed by `run_id`. A registry outage is swallowed
    and logged, never raised into the recipe. The client is **injectable**
    (real `RegistryClient`, or a test double), so unit tests stay hermetic;
    wired into `WorkflowRunner.call_module` and configured via
    `analysis_config["registry"]` (absent → disabled no-op, the default).
- **WP-ADVISOR — shared, deterministic, LLM-free QC advisor + Materials &
  Methods (`picasso_workflow.qc_advisor`).** Ported from LiveLocalization V0.8
  (`qc_advisor.py` / `materials_methods.py` and the filter/min-net-gradient
  helpers) into a clean, unit-testable subpackage that the live GUI (WP-GUI),
  the dashboard, the notifier, and later the agent (WP-14) all import as ONE
  rule engine (C31/C39: no `paint-util` leaf — import `qc_advisor` directly).
  - **`Finding` structured contract** (`findings.py`): a dataclass with
    `metric / severity / message / cause / action / value / source / detail`
    plus `.as_dict()` — the explicit, documented type WP-GUI consumes.
  - **`diagnose` / `focus` / `summary`** — prioritised, explainable findings over
    the A1/C19 metric keys (byte-identical to the V0.8 reference on shared
    fixtures).
  - **`frc_trend`** — the net-new "keep acquiring vs you can stop" signal: fits
    `FRC ≈ a·N^(-b)` on the recent series and returns
    improving / plateau / plateau_check (pre-undrift) / plateau_early /
    degrading, with the V0.8 guards (never stops on a number alone, before
    undrift, or while early).
  - **`center_edge_trend`** — centre-vs-edge density trend → docking-strand
    photodamage vs a static illumination profile.
  - **`cohort_stats` + `db_anomalies`** — live cohort-outlier early warning in
    robust p20↔p80 spread units; `cohort_stats` bridges the picasso-registry
    client's `cohort(taxon_id)` run list to the stats `db_anomalies` consumes,
    keeping the rule engine hermetic (registry is injected, not imported).
  - **Filter-settings advisor** (`filter_advisor.py`): `filter_suggestions`
    (data-driven Picasso photons/sx/sy/ellipticity/precision thresholds),
    `filter_keep_mask`, `filter_preview_counts` (kept/removed payload for
    WP-GUI), a bimodal-histogram **`estimate_min_net_gradient`** (picasso
    imported lazily; a picasso-free numeric core), the **clustering guide**
    (`suggest_clustering`, eps ≈ 2.5·NeNA), and `qc.json` sidecar writers
    (`write_filter_suggestions_to_qc` / `write_clustering_to_qc` /
    `write_min_net_gradient_to_qc`).
  - **Deterministic Materials & Methods** (`materials_methods.py`):
    `materials_and_methods(qc, setup_name=, config_path=)` renders a paragraph
    from qc.json + an optional hardware-profile YAML; missing fields degrade to
    "not specified".
  - **C35 deterministic notifier** (`notifier.py`): a `run_id`-keyed
    `NotifierEngine` driven by `RegistryEvent`s that spans the live AND
    cluster-analysis phases, with the deterministic half only (no LLM
    narration, no actuation buttons). Anti-noise built in: per-user/per-run
    subscription, per-event severity thresholds, ONE thread per `run_id`, and
    dedup; the delivery transport is an injected `sink` (Slack never runs on the
    cluster). Read-only `status` / `quality` query surface answered from
    registry-derived state.
  - Tier-2 known-answer + property tests in `tests/test_qc_advisor.py`
    (hermetic; registry mocked for db-anomalies; no Qt), incl. a golden
    full-list assertion locking the exact ordering + count of the composed
    findings against the V0.8 reference.
  - **Robustness fixes from adversarial code review** (deviations from the V0.8
    port, deliberate): (a) `frc_trend` no longer emits the confident "you can
    stop" plateau when the guard context is absent — the actionable stop needs
    both `undrift_done=True` and a `progress_frac`; otherwise it returns
    `plateau_unconfirmed` (a false stop is a costly re-acquisition).
    (b) `db_anomalies` guards a degenerate / collapsed-spread cohort (all-equal
    or zero-median runs) — insufficient spread is skipped instead of over-
    flagging a tiny deviation as `bad` with a nonsensical `p20–p80 0–0` band.
    (c) The notifier broadcasts an always-deliver critical
    (`analysis_failed` / `early_abort`) to a `fallback_sink` when a run has zero
    subscribers, so a cluster-side failure before/after anyone subscribed is
    never silently dropped. (d) A seq-less `qc_update` now dedups on its
    escalated severity + a rounded metric fingerprint instead of the kind alone,
    so a worsening live update (e.g. NeNA 3→9 nm) is delivered, not swallowed.

### Fixed

- **Integration fix (surfaced by the `develop` refresh): route the WP-ADVISOR
  `estimate_min_net_gradient` picasso import through the `_picasso_api`
  boundary.** `qc_advisor/filter_advisor.py` did a direct in-function
  `from picasso import localize`; `develop` has since added the single-surface
  picasso boundary (`picasso_workflow._picasso_api`) + the AST enforcement test
  `test_no_direct_picasso_imports`, which the refresh merged alongside the
  WP-ADVISOR code → the direct import became the lone offender. Changed it to the
  lazy `from picasso_workflow._picasso_api import localize` (same deferred import
  timing via the boundary's PEP-562 `__getattr__`, so the advisor package still
  imports without picasso). No behaviour change; `test_no_direct_picasso_imports`
  + the full `qc_advisor` suite green.

### Changed

- **Stack-wide dependency harmonization (decision C41, picasso is the anchor).**
  The shared numeric/IO libs were previously **unpinned**; pinned them to picasso
  0.11.3's shared-lib ranges so picasso-workflow resolves to the same numpy-2
  stack as picasso / PycroFlow / monet when co-installed: `numpy` →
  `numpy>=2.2.6,<3`, `pandas` → `pandas>=2.3.3,<3`, `tables` → `tables>=3.10.1,<4`,
  `numba` → `numba>=0.62.1,<1`, `h5py` → `h5py>=3.15.1,<4`, `matplotlib` →
  `matplotlib>=3.10.7,<4`. `PyQt6` / `PyQt6-WebEngine` were already synced to the
  anchor and the `picassosr` line is untouched. Full test suite green under
  numpy 2.
- **`[binding-events]` optional extra** (`lmfit`, `pandarallel`) for the
  `binding_event_analysis` workflow module. Its code is imported lazily, so the
  deps are only needed when that module runs: `pip install -e ".[binding-events]"`.
- **Phase 2 outpost scaffold** (`picasso_workflow/outpost/`): a `MANIFEST.md`
  that tracks the migration of picasso-adjacent code (`picasso_outpost.py` +
  `outpost_modules/`) into feature-focused submodules, with a per-feature status
  (`keep` / `dedup` / `promote` / `extend-up` / `delete`), upstream target, and
  readiness — the burndown for upstreaming the genuinely-novel parts into
  picasso and deleting the parts picasso ≥ 0.12 now provides.

### Removed

- **`undrift_rsso` drift module retired.** The RSSO (Redundant Spot Shift
  Overrepresentation) point-space drift method was never performant, so it is
  removed entirely: the 6.5k-line `outpost_modules/undrift_rsso.py`, the
  `undrift_rsso` method and its ~17 drift helpers in `analyse.py`, and the
  corresponding `ConfluenceReporter`, `AbstractModuleCollection` (`util`),
  `modulespec` registry, and `gui` builder entries, plus its unit tests and the
  `test_z_integration` skip-set entry. The three other drift methods
  (`undrift_rcc`, `undrift_aim`, `undrift_from_picked`) are unaffected, as is the
  unrelated RSSO-based *channel alignment* (`picasso_outpost.align_by_rsso`),
  which is a different feature. Workflows that referenced the `undrift_rsso`
  module will no longer validate — use `undrift_aim` or `undrift_rcc` instead.
- **Legacy `ripleysk` / `ripleysk_average` Ripley modules + `ripleys_analysis`
  subpackage retired.** The original Ripley's-K pair (backed by the separate
  `ripleys_analysis/` subpackage: `run_ripleysAnalysis`, `ripleysModule`,
  `dataModule`, `maskModule`) was superseded by `ripleysk2` / `ripleysk_average2`
  (which run on `outpost/spatial_stats/ripleys`). Removed the subpackage, the two
  `AutoPicasso` methods (plus the long-commented `ripleysk_rafal`), and the
  matching `ConfluenceReporter`, `AbstractModuleCollection` (`util`),
  `modulespec`, and `gui` entries, plus their tests. The surviving `ripleysk2` /
  `ripleysk_average2` and the shared `_plot_ripleys_integrals` /
  `_find_ripleys_significant` helpers are unchanged. Workflows using `ripleysk`
  or `ripleysk_average` should switch to the `…2` variants.
- **Dead SPINNA / NN modules** (`spinna.py`, `spinna_io.py`, `spinna_main.py`,
  `spinna_mle.py`, `spinna_mle_2.py`, `nn_redistribution.py`): gitignored
  local experiments that were never committed and are imported nowhere (the
  workflow's SPINNA runs through `picasso.spinna`). Removed from disk and the
  now-stale `.gitignore`, flake8 `extend-exclude`, and picasso-import-lint
  allowlist references cleaned up.
- **`outpost_modules/g5m.py`**: a fully commented-out dead copy; the live `g5m`
  comes from `picasso.g5m` through the boundary.

- **picasso early-warning CI** (`.github/workflows/picasso-early-warning.yml`):
  a scheduled (weekly) + manual, non-gating job that runs the picasso contract
  test and the unit tier against the **latest upstream `picassosr`** (pre-
  releases included, past our pin ceiling). An upstream API change surfaces here
  as a red run before the pin is bumped, rather than silently on the cluster.
- **Signature-level picasso contract**: the contract test now also asserts the
  *parameter names* picasso-workflow passes to key picasso functions
  (`io.save_locs` / `load_locs` / `load_movie`, `postprocess.undrift`) via a new
  `SIGNATURE_CONTRACT` in `_picasso_api.py` — catching a parameter rename, not
  just a symbol removal.
- **`coverage` added to the `[dev]` extra** so `run-unittests.yml`'s
  `python -m coverage` steps have the module after `pip install -e ".[dev]"`.
- **Declared picasso API boundary** (`picasso_workflow/_picasso_api.py`): a
  single module recording the picasso surface picasso-workflow depends on, with
  guarded accessors for the private `picasso.__main__` symbols
  (`_FIT_METHOD_MAP`, `_spinna_batch_analysis`) that the localisation core and
  the SPINNA aggregation path reach into. A new unit-tier contract test
  (`tests/test_picasso_contract.py`) asserts that surface against the installed
  `picassosr`, so an upstream rename or removal fails loudly in CI instead of
  silently at runtime on the cluster.
- **Generic `plugin` module** bridging to the **Python-API entry point**
  (`PICASSO_API`) of the picasso (≥ 0.11) plugin system. A single-dataset
  workflow step can call any installed, *enabled* `PICASSO_API` export via
  `("plugin", {"api_name": ..., "kwargs": {...}, "inject": ["locs", "info",
  "movie"]})`. Workflow state is injected as opt-in keyword arguments; a `dict`
  return may update `locs`/`info` and contribute `report`/`files` to the
  Confluence/HTML report. Only plugins the user has already enabled are visible
  (picasso's opt-in trust model is honoured). Note: plugins in the official
  registry are currently GUI plugins (`class Plugin`) and do not expose
  `PICASSO_API`, so this module targets API-style plugins (see README "Picasso
  plugins"). **Merged as experimental and hidden from the GUI module palette**
  (`ModuleSpec.experimental=True`) until API plugins exist to test it against;
  still dispatchable from a workflow and covered by unit tests so it stays
  green in CI. Un-set the flag to surface it.

### Changed

- **Dedup — private `otsu()` → `picasso.masking.threshold_otsu`.** Three
  byte-identical private copies of Otsu's-threshold (`outpost/masking/mask.py`,
  `outpost/spatial_stats/ripleys.py`,
  `outpost/spatial_stats/ripley_dcatlas_analysis.py`) were the seed for the
  public `threshold_otsu` picasso now ships; all three were deleted and their
  callers rewired to `picasso.masking.threshold_otsu` through the `_picasso_api`
  boundary. A new equivalence test (`test_otsu_threshold_matches_upstream`) pins
  that the upstream threshold matches the removed fork (max abs diff 0 over
  random bimodal images). Behaviour unchanged. The correct upstream is the
  scalar `threshold_otsu`, not `mask_image(method="otsu")` — the callers scale
  the threshold (`otsu(x) * k`), they don't want a mask.
- **S4b — `dbscan_molint/` backend folded under `outpost/clustering/`.** The
  top-level `picasso_workflow/dbscan_molint/` subpackage (`dbscan`, `mask`,
  `output_metrics`, `io`) — the DBSCAN molecular-interaction backend behind the
  `molint` analysis extracted in S4 — moved to
  `picasso_workflow/outpost/clustering/dbscan_molint/`, so the whole feature now
  lives under its `outpost/<feature>/` home. Pure `git mv`: the one internal
  import and the deferred importers in `analyse.py` and `outpost/clustering/
  molint.py` were repointed; import timing and behaviour are unchanged.
- **Monolith split S9 (final) — report histogram helpers →
  `outpost/reporting/`; `picasso_outpost.py` deleted.** The last two functions
  in the monolith, `plot_1dhist` / `plot_2dhist`, moved to
  `outpost/reporting/histograms.py` (needs only `numpy` + `matplotlib` +
  `lib`); `analyse.py`'s two call sites repointed via a `reporting_hist` alias.
  With nothing left, **`picasso_outpost.py` (7579 lines at its peak) is
  removed** — the Phase 2 monolith split (S1–S9) is complete, with every feature
  now in its own `outpost/<feature>/` module. Stale `picasso_outpost` docstring
  references in `util.py`, `gui.py`, `modulespec.py`, and `_picasso_api.py`
  repointed to the functions' new homes. Behaviour unchanged.
- **Monolith split S8 — DNA-origami picking → `outpost/origami/`.** The largest
  slice (−1686 lines): the entire origami cluster (`OrigamiTemplate` + the
  grid/design-file/site template builders, the kinetics simulation
  `simulate_origami_nlocs_rmsd` / `origami_phase_space_preview`, the structure-
  and lattice-defect descriptors and their clustering, and the `pick_origami`
  orchestrator) moved out of `picasso_outpost.py` into
  `outpost/origami/origami.py`. It imports the `pick_similar` family from
  `outpost/picks` and the correspondence-free registration from
  `outpost/registration` directly, so **both temporary forward-imports the
  monolith carried (from S6 and S7) are gone**. `analyse.py`, `gui.py`
  (`origami_phase_space_preview`), and the `test_analyse` / `test_picasso_outpost`
  references repointed; the now-orphaned sklearn / scipy / yaml / dataclass /
  Counter imports removed from the monolith. This drains `picasso_outpost.py` to
  just the two report-plot helpers (removed next). Behaviour unchanged.
- **Monolith split S7 — correspondence-free ICP registration → `outpost/registration/`.**
  The rigid point-set registration cluster (`register_to_template` + `_rigid_fit`
  Kabsch / `_match_within_gate` Hungarian / `_icp_refine` / `_rotation_matrix`,
  the DBSCAN docking-site sub-clustering `subcluster_docking_sites`, the
  candidate helpers, and the shape descriptors `_elongation` /
  `_radius_of_gyration`) moved out of `picasso_outpost.py` (−408 lines) into
  `outpost/registration/icp.py` — isolating the `picasso.registration` promote
  candidate from the origami orchestration. The shared `_median_nn_spacing`
  geometry helper moved with it (register_to_template needs it); the module
  imports `get_pick_similar_vals` from `outpost/picks` (one-way). The origami
  cluster (still in the monolith until S8) forward-imports the names it uses; the
  now-orphaned `linear_sum_assignment`/`DBSCAN` imports were removed from the
  monolith. `test_picasso_outpost` repointed. No analyse coupling; behaviour
  unchanged.
- **Monolith split S6 — pick / fiducial processing → `outpost/picks/`.** The
  pick-finding + fiducial-drift cluster (`pick_gold`, `picked_locs`,
  `pick_similar` + the numba-jitted `pick_similar_analysis` path, `index_locs`,
  `shift_from_picked`, `sort_picked_locs`, `_undrift_from_picked`,
  `find_structures`, and helpers) moved out of `picasso_outpost.py` (−816 lines)
  into `outpost/picks/picks.py`. The numba `_n_block_locs_at = get_internal(...)`
  module-global dispatcher moved with it (nopython mode can't call `get_internal`
  directly). `analyse.py`, `alignment/channels.py` (resolving S5's forward
  import), and the `test_analyse` / `test_picasso_outpost` /
  `test_outpost_dedup_equivalence` references repointed; the now-orphaned
  `pandas`/`numba`/`postprocess`/`get_internal`/`OPTICS` imports removed from the
  monolith. (The origami cluster, still in the monolith until S8, now imports the
  `pick_similar` family from the new module.) Behaviour unchanged.
- **Monolith split S5 — channel alignment + shift kernel → `outpost/alignment/`.**
  The biggest slice (−1841 lines): the channel-alignment orchestration
  (`align_channels`, `align_by_rcc`/`align_by_picked`/`align_by_rsso`,
  `shift_from_rcc`, `plot_shift`, `_solve_optimal_shifts`) and the point-set
  pairwise-shift estimation machinery (`_calculate_pairwise_shift` + peak-fit /
  adaptive-bin / quality-metric helpers + shift-histogram plot savers) moved out
  of `picasso_outpost.py` into a two-module `outpost/alignment/` package —
  `channels.py` (orchestration, `keep`) and `shift_kernel.py` (the estimation
  machinery; its numeric core is `picasso.imageprocess` promote candidate #2).
  `analyse.py` and the `test_picasso_outpost` RSSO/align tests repointed; the
  now-orphaned `plt`/`os`/`render`/`imageprocess` imports removed from the
  monolith. Behaviour unchanged.
- **Monolith split S4 — DBSCAN molecular-interaction analysis → `outpost/clustering/`.**
  The DBSCAN-molint cluster (`DBSCAN_analysis`, `DBSCAN_analysis_pd`,
  `_do_dbscan_molint`, `degree_of_clustering`, and the barcode /
  interaction-graph / degree-of-clustering plots) moved out of
  `picasso_outpost.py` (−996 lines) into `outpost/clustering/molint.py`.
  `analyse.py` (`dbscan_molint`, `find_cluster_motifs`, `interaction_graph`,
  7 call sites) repointed via a module alias import; the now-orphaned
  `mlines`/`io`/`util`/`stats` imports removed from the monolith (sklearn
  `DBSCAN` stays — the origami cluster still uses it). The `dbscan_molint/`
  subpackage is unchanged (still used via deferred imports; folding it in is a
  later step). Behaviour unchanged (`keep` — coupled to the molint report).
- **Monolith split S3b/S3c — spot extraction → `outpost/spots/`, Zeiss import →
  `outpost/formats/`.** Two small, unrelated `keep` clusters moved out of
  `picasso_outpost.py` (−126 lines) into their own feature folders: spot cutting
  (`get_spots`, `_cut_spots`, `_cut_spots_byrandomframe`, `normalize_spot`) →
  `outpost/spots/extraction.py`, and Zeiss `.czi`→`.raw` conversion
  (`convert_zeiss_file`) → `outpost/formats/zeiss.py`. `analyse`
  (`convert_zeiss_movie`, `_draw_sample_spots`) + the `convert_zeiss_file`
  `@patch` repointed. Behaviour unchanged.
- **Monolith split S3 — SPINNA wrappers → `outpost/spinna/`.** The workflow-side
  wrappers over `picasso.spinna` (`spinna_batch`, `single_spinna_run`,
  `single_spinna_fit_le_run`, `screen_label_uncertainty`, `plot_spinna_nnd`,
  `load_structures_from_dict`, `_plot_label_unc_scan`) moved out of
  `picasso_outpost.py` (−706 lines) into `outpost/spinna/wrappers.py`. `analyse`
  (9 call sites, via a module alias import) and the `test_analyse` mocks
  (`@patch` targets + direct calls) repointed; the now-orphaned
  `spinna`/`get_spinna_batch_analysis`/`glob`/`datetime` imports removed from the
  monolith. Behaviour unchanged (`keep` — thin orchestration over
  `picasso.spinna`, not an upstream candidate).
- **Monolith split S2 — analytic CSR k-NN stats → `outpost/spatial_stats/`.**
  The CSR nearest-neighbour-distance model + density MLE
  (`nndistribution_from_csr`, `nndist_loglikelihood_csr`,
  `estimate_density_from_neighbordists`, `csr_cdf_for_ks_test`,
  `minimization_loglike`, `_check_distance_window`) moved out of
  `picasso_outpost.py` (−383 lines) into
  `outpost/spatial_stats/csr_knn.py` (self-contained numpy/scipy). `analyse.py`
  (`fit_csr`) and `test_picasso_outpost.py` import sites updated; three
  now-orphaned scipy imports removed from the monolith. Behaviour unchanged — a
  genuine `picasso.postprocess` promote candidate, now isolated.
- **Monolith split S1 — PPAC resolution → `outpost/resolution/`.** The
  point-pattern-autocorrelation resolution estimator (`resolution_ppac` and
  helpers, `analyse_resolution_ppac`) moved out of `picasso_outpost.py` (−512
  lines) into `outpost/resolution/resolution_ppac.py` (self-contained; only
  `numpy`/`scipy`). `analyse.py` and `test_picasso_outpost.py` import sites
  updated; behaviour unchanged. The module is **flagged not promote-ready** — it
  never performed well (rebuilds a `KDTree` per grid cell, O(G²·N log N)); the
  module docstring records the fix (a one-pass displacement-vector histogram) to
  apply before upstreaming. First step of the `picasso_outpost.py` split.
- **Outpost restructure (binding-events slice).** `binding_event_analysis` and
  `binding_event_plotting` moved from the flat `outpost_modules/` into a cohesive
  `outpost/binding_events/` feature package (as `analysis`/`plotting`). The next
  incremental `picasso_outpost` → `outpost/<feature>/` step (see
  `outpost/MANIFEST.md`).
- **Packaging: subpackages now ship in non-editable wheels.** Switched
  `[tool.setuptools]` from the non-recursive `packages = ["picasso_workflow"]`
  to `[tool.setuptools.packages.find]` (`include = ["picasso_workflow*"]`), so
  every subpackage — `outpost/`, `outpost/resolution/`, `outpost_modules/`,
  `picasso_set/`, `dbscan_molint/`, `ripleys_analysis/` — is declared and
  included in a wheel/sdist. The old explicit list omitted them (a wheel install
  could miss them; masked until now by editable installs), and future
  `outpost/<feature>/` folders are now auto-included.
- **Private picasso reach-ins routed through the boundary.** The four
  attribute-level reach-ins into private picasso symbols
  (`postprocess._pick_similar`, `postprocess._n_block_locs_at`,
  `localize._to_photons`, `spinna._targets_from_structures`) now go through a
  guarded `_picasso_api.get_internal(name)` accessor and are registered in
  `INTERNAL_SYMBOLS`, consistent with the existing `_FIT_METHOD_MAP` /
  `_spinna_batch_analysis` accessors. The contract test now verifies every
  registered private symbol still resolves, so an upstream rename/removal of a
  private symbol fails loudly in CI instead of silently on the cluster.
- **Outpost restructure (first slice):** the resolution estimators moved from
  the flat `outpost_modules/` into a cohesive `outpost/resolution/` feature
  package (`resolution_frc`, `resolution_decorrelation`); import sites updated,
  behaviour unchanged. First step of the incremental `picasso_outpost` →
  `outpost/<feature>/` reorganisation tracked in `outpost/MANIFEST.md`.
- **Outpost restructure (spatial-stats slice):** the Ripley's-K code (`ripleys`
  and the DC-Atlas pipeline `ripley_dcatlas_analysis`) moved from the flat
  `outpost_modules/` into `outpost/spatial_stats/`; `analyse.ripleysk2` and the
  DC-Atlas module's internal import updated, `ripleys` dropped from
  `outpost_modules/__init__.py`, behaviour unchanged. The separately-wired
  legacy `ripleys_analysis/` subpackage is left for a later sub-slice. Guarded
  by `tests/test_outpost_spatial_stats.py`.
- **Outpost restructure (masking slice):** the `CellMask` cell-masking module
  (`mask.py`: `CellMask` morphology/stats/CSR sampling + `otsu` +
  `picassolocs_to_coords`) moved from the flat `outpost_modules/` into
  `outpost/masking/`. `analyse.py` now imports `CellMask` directly at module
  scope (the three call sites used only `CellMask`, and two assign to a local
  `mask`, so importing the class avoids shadowing); `mask` dropped from
  `outpost_modules/__init__.py`; the `tests/outpost_modules/test_mask.py` import
  updated. Behaviour unchanged. Guarded by `tests/test_outpost_masking.py`.
- **Outpost restructure (render slice):** the `render` matplotlib glue over
  `picasso.render` (`plot_scene` + the scene renderers) moved from the flat
  `outpost_modules/` into `outpost/render/`. Only the import line in `analyse.py`
  changed (`from picasso_workflow.outpost.render import render`); the ~17
  `render.*` call sites are unchanged. With this and the earlier slices,
  `outpost_modules/` is down to a single remaining module (`undrift_rsso`).
  Guarded by `tests/test_outpost_render.py`.
- **Dedup to picasso 0.12 (batch 1):** call `spinna.generate_N_structures`
  directly instead of through the redundant `picasso_outpost.generate_N_structures`
  wrapper, which is removed. No behavioural change — no call site passed the
  wrapper's `save` argument (which it silently dropped anyway). First step of the
  outpost de-duplication tracked in `picasso_workflow/outpost/MANIFEST.md`.
- **Dedup to picasso 0.12 (batch 2):** `picasso_outpost.picked_locs` now
  delegates pick-finding to `picasso.postprocess.picked_locs` (circular picks,
  radius = `pick_diameter / 2`), keeping the workflow's concatenated-DataFrame
  + `group` + optional non-picked wrapper; the forked `get_block_locs_at` /
  `locs_at` copies are removed. Verified membership- and group-identical to the
  former in-house loop (only intra-frame row order differs, which is
  semantically irrelevant for localizations) by a new
  `tests/test_outpost_dedup_equivalence.py`.
- **All production picasso imports now route through the boundary.** Every
  `from picasso import ...` in picasso-workflow production code is now
  `from picasso_workflow._picasso_api import ...` (the boundary lazily
  re-exports the picasso surface via PEP 562 `__getattr__`, preserving the
  original — often deferred — import timing; a new `set_config` helper owns the
  one `picasso.CONFIG` mutation). A new enforcement test
  (`tests/test_no_direct_picasso_imports.py`) fails if a direct picasso import
  reappears in production, keeping the coupling a single reviewable surface. The
  only documented exceptions are the Qt-GUI surface (`picasso.gui.*` in
  `render_tab.py`) and the isolated experimental modules.
- **Render tab locs tree is now three-level for aggregation runs.** The
  file list nests each saved `*.hdf5` under its path components —
  `target → module → file` for an aggregation run (per-channel
  `*_sgl_NN_<tag>` folders), still `module → file` for a single-dataset
  run — instead of the previous flat module-folder grouping.
- **Clarified the module-palette toggle label** in the workflow builder:
  "Native-picasso (picasso_\*) module set" → "Only show native-picasso
  (picasso_\*) modules".
- Python baseline raised 3.10 → 3.11 (`requires-python`, black
  `target-version`, CI matrices); `picassosr` floor moved to `>=0.12.0a3`
  (picasso 0.12 line, requires 3.11) — supersedes the temporary B7 git-pin
  bridge.
- **Dependency hygiene:** development/test tooling (`pytest`, `pre-commit`,
  `bandit`, `isort`) moved out of runtime `dependencies` into a new `[dev]`
  optional extra, and a duplicate `memory_profiler` entry removed, so a plain
  install no longer pulls test tooling. CI now installs with
  `pip install -e ".[dev]"`.
- **`picassosr` pin gained an upper bound** (`>=0.12.0a3,<0.13`) so a future
  picasso minor cannot be pulled in untested; bump it deliberately with a green
  picasso contract test.

### Fixed

- **`binding_event_analysis` module made runnable again.** The method was
  broken by a chain of latent errors, none caught because the module is
  experimental and mocked in the unit tier. Fixed all of them: (1) it called
  `outpost_modules.binding_event_analysis.Measurement(...)`, but that submodule
  was never imported into the `outpost_modules` package (its `__init__` imports
  only `mask`/`ripleys`), so the call raised `AttributeError`; the code now
  lives in `picasso_workflow/outpost/binding_events/` and is imported explicitly;
  (2) `Measurement(...)` was passed `saving_path=`, but the constructor takes
  `saving_name=` (`TypeError`); (3) three method calls used the wrong case —
  `Plotter.plot_td()` / `plot_r()` / `saveAllResults()` vs the actual `Plot_td`
  / `Plot_r` / `SaveAllResults` (`AttributeError`). A new static API-contract
  test (`test_outpost_binding_events.py`) asserts the call-site kwargs and
  method names match the classes, so these cannot silently reappear.
- **Flaky test teardown on overlay filesystems.** Tests clean up their result
  folders with `shutil.rmtree`; on the container's (and CI's) overlay
  filesystem, shutil's fd-based `_rmtree_safe_fd` intermittently raised
  `OSError("Cannot call rmtree on a symbolic link")` for a *plain* directory — a
  TOCTOU race in its `scandir` → `is_symlink` recheck (no symlink actually
  exists, verified via `os.path.islink`). It surfaced under cold-`numba`-cache
  timing as a nondeterministic teardown failure — a *different* test each run,
  passing in isolation — while the tests' own assertions always passed. An
  autouse fixture (`tests/conftest.py`) retries the transient; **12/12
  cold-cache full-suite runs now pass** (previously ~1 in 4 failed).
- **Sanitize tag-derived locs filenames.** A dataset's `#tags` value now
  feeds the saved filename by default, so `save_single_dataset` and the
  aggregated saver replace path separators (`/`, `\`) in a tag before using
  it as a filename — a tag like `"cell/A"` can no longer write into a
  missing subdirectory, and a leading `/` can no longer escape the results
  folder into an absolute path.
- **Hardened config loading and onboarding (code-review follow-ups).** A typo in a hand-edited `config.yaml` (which the onboarding dialog invites users to edit) now degrades to a skipped layer with a warning instead of crashing `import picasso_workflow`; the startup template dropdown tolerates a null/missing `Templates`; the per-user `.env` fills an *empty* `CONFLUENCE_TOKEN` (not just an unset one); the macOS `post_install` no longer aborts under `set -e` if `stat`/`id` fail; the update check still nudges when the running version is `"unknown"`; the update-check thread shutdown is reentrancy-safe; and the per-user config dir + Confluence token env-var names now come from single sources (`_user_config_dir()`, `confluence._CONFLUENCE_PROFILES`).
- **Wheel installs crashed on startup with `KeyError: 'Templates'`.** The
  bundled `config.yaml` is gitignored (site-specific / secrets) and so is
  never shipped in the wheel; `load_config`'s fallback to
  `config_template.yaml` was commented out, leaving `CONFIG = {}` and the GUI
  dying at `CONFIG["Templates"]`. The tracked `config_template.yaml` /
  `.env_template` are now packaged (`[tool.setuptools.package-data]`) and
  `load_config` falls back to the template when no `config.yaml` is present,
  so a fresh one-click / `pip install` from a wheel starts with working
  defaults. Only surfaced in non-editable installs (the one-click installer).

### Added

- **Per-channel locs filenames by default.** The two standard single-dataset
  recipes (`minimal`, `picasso_native`) now default `save_single_dataset`'s
  `filename` to `("$$map", "#tags", None)`, matching the GUI default. In an
  aggregation run each channel's locs are saved as `<tag>.hdf5`; a standalone
  (tag-less) run falls back to `locs.hdf5` as before.
- **Set the Confluence token from the onboarding dialog.** The Getting Started dialog has an optional field to paste a Confluence personal access token (with how-to-get-it guidance and a show/hide toggle). It is persisted to the per-user `~/.config/picasso_workflow/.env` (chmod 600) as `CONFLUENCE_TOKEN` and set in the current process, so Confluence reporting / the Doctor tab's connection test work immediately and on every later launch (a new per-user `.env` is now loaded at startup). The token value is never written to `config.yaml` or the logs.
- **Live config reload (no restart).** `reload_config()` re-reads the config.yaml layers and updates `CONFIG` in place; the GUI reloads and refreshes the template dropdown when the Getting Started dialog closes (and via Help → Reload settings file), so a config you just created/edited takes effect without restarting.
- **First-run "Getting started" onboarding dialog.** A fresh install runs on built-in default settings, which left new users with no obvious next step. The GUI now shows a one-time guide explaining where the per-user config file lives (`~/.config/picasso_workflow/config.yaml`), that it overrides the bundled defaults, and the first steps to take; a button seeds that file from the template and opens it. Re-openable from a new **Help** menu (“Getting Started…” / “Open settings file…”). Dismissal is remembered via a marker in the config dir.
- **macOS installer pinned to Apple Silicon.** Built on `macos-14` (arm64). Intel Macs are not targeted (GitHub's Intel runners are retired and cross-building osx-64 proved unreliable); Intel users install the classic `pip` way.
- **macOS installer registers a Spotlight-launchable app.** `post_install`
  now builds a `picasso-workflow.app` in `~/Applications` (per-user, no
  admin), so the GUI launches from Spotlight (⌘-Space) and the Applications
  folder; CI builds the `.icns` from the same GUI `.ico`.
- **One-click installers for Windows + macOS (scaffold).** A new `release/`
  directory builds friendly, no-Python-required installers with `constructor`
  against the **conda-forge** channel only (the Miniforge approach) -- so the
  installer carries no Anaconda commercial Terms of Service and is free to
  redistribute. The base env is a minimal conda-forge Python; `post_install`
  pip-installs the bundled `picasso_workflow` wheel (pulling `picassosr`,
  PyQt6, PyQt6-WebEngine, numba, ... from PyPI wheels). The Windows installer
  is **per-user** (`%LOCALAPPDATA%`, no admin, HKCU only), so multiple users on
  one machine can install and run simultaneously without colliding.
  `.github/workflows/release.yml` builds both installers on every `vX.Y.Z` tag
  and attaches them to the GitHub Release. Installers are unsigned for now
  (one-time SmartScreen/Gatekeeper prompt). See `release/README.md`. *Not yet
  proven on a real Windows/macOS build -- the first tagged CI run is the
  proving ground.*

- **GUI: "update available" banner.** On startup the GUI checks the GitHub
  Releases API (off the UI thread) and, if a newer release exists, shows a
  dismissible banner above the tabs linking to the download. Fully fail-soft
  (offline / rate-limited / up-to-date shows nothing) and skipped in headless
  runs (`QT_QPA_PLATFORM=offscreen`) or when
  `PICASSO_WORKFLOW_NO_UPDATE_CHECK` is set. Logic in
  `picasso_workflow/update_check.py` (unit-tested with mocked HTTP).

- **"Doctor" tab: read-only diagnostics for the running GUI.** A new tab
  (right of *Render*) surfaces, at a glance, state that otherwise only lives
  in the logfile: which `config.yaml` layers loaded and from where (bundled →
  site-wide → per-user), which `.env` was picked up (and the keys it defines,
  never the values), where the log is written, the picasso-workflow / picasso
  / Python / platform versions, whether we are on a SLURM node, and -- per
  Confluence profile (`Confluence`, `ConfluenceTest`) -- the resolved
  non-secret connection settings plus whether a token is set. **Secrets are
  shown as presence only ("set" / "not set"), never their value.** Everything
  passive is gathered without side effects; each profile also has an opt-in
  *Test connection* button that makes a single authenticated Confluence
  request on a background thread (so the GUI never blocks) and reports
  OK / warning / failure -- no network call is made just by opening the tab.
  Backed by a new `picasso_workflow.DIAGNOSTICS` dict populated during import
  (config/.env/log sources) and `picasso_workflow/doctor_tab.py`.

- **"Render" tab: explore a run's localizations with picasso Render.** A new
  tab (right of *Results*) lists the localization files a run saved (one
  entry per `*.hdf5` under its module folders, discovered by scanning the
  run folder so it is machine-independent) in a multi-select tree on the
  left, and embeds the picasso Render canvas on the right. Selecting one or
  several files renders them (multiple overlay as channels). The embedded
  window exposes picasso Render's *exploration / adjustment* features
  (zoom, pan, contrast, colormap, blur, scale bar, per-channel display via
  the Display settings / Channels buttons) but not its processing features:
  the render window's menus (File / Tools / Postprocess) are not surfaced.
  The canvas is picasso's `View` widget embedded directly (as in standalone
  picasso Render), so its mouse/zoom coordinate math and the zoom rubber-band
  work; the render window is created lazily on first render, so GUI startup
  is unaffected. Explicit *Zoom in* / *Zoom out* / *Fit in view* buttons
  drive the canvas (dragging a box, right-drag pan and Ctrl+scroll zoom also
  work).

- **Render tab: picasso 0.12 icon toolbar (navigation, picking, display).**
  When the embedded picasso is 0.12+, the Render tab surfaces picasso
  Render's own actions as an icon toolbar reusing picasso's icon theme:
  the navigation tools (drag-box **Zoom**, **Pan/Move**, **Measure**),
  **picking** (the Pick tool, pick-shape/size *Tools settings*, *Clear
  picks*) and display (*Fit in view*, *Display settings* for
  contrast/colormap/blur/scale bar, *Channels*, *Info*, *3D view*). These
  are picasso's real `QAction`s, so they behave and enable-on-load exactly
  as in standalone Render. File I/O (Open/Save/Export) and the heavier
  processing (undrift/cluster/link/pick-similar) are intentionally left
  out. On picasso 0.11 (no icon theme) the previous plain buttons are kept
  as a fallback.

- **Confluence report link in the Run tab.** When a run documents to
  Confluence, the runner records the report page's URL in `progress.json`
  (`report_url`), and the Run-tab monitor shows it as a clickable link
  (updated on each poll; the aggregation overview page is preferred for
  aggregation runs). The URL is built from the base URL + page id
  (`pages/viewpage.action?pageId=…`, resolving on both Confluence Cloud and
  Server), so the GUI needs no live Confluence connection to offer the link.

### Fixed

- **Render tab: forward-compatible with picasso 0.12's threaded renderer.**
  picasso 0.12 (0.12.0a3) moves localization loading *and* scene rendering
  onto background `QThread`s (the new `picasso.gui.render_worker`); destroying
  a running `QThread` aborts the process. The embedded Render tab now stops
  those threads (`View.stop_load()` / `View.stop_render_worker()`, guarded so
  it is a no-op on picasso 0.11) before it disposes the embedded view -- on
  every *Render selected* replace, *Clear*, and (via an `aboutToQuit` hook)
  on application shutdown -- so replacing/closing the view mid-load no longer
  risks a crash. The dependency pin is unchanged (`picassosr>=0.11.1`); note
  that picasso 0.12 itself requires Python >=3.11.

- **Code-review fixes for the stepwise / local-run / FRC work.** A multi-agent
  review of this branch surfaced several real bugs, now fixed:
  - *Stepwise boundary checkpoint:* the boundary module's checkpoint is now
    written at the runner level (`AutoPicasso.save_locs_checkpoint`, shared
    with the module decorator) instead of injecting a `save_locs=True` module
    parameter -- which crashed modules that read `save_locs` as a dict (e.g.
    `localize`) and clobbered a user-set value.
  - *Multi-rank stepwise markers:* per-dataset completion markers are now
    stamped with the launch token, so a paused step's markers are not
    mistaken for a later step's completion (which made rank 0 aggregate
    stale, incomplete results).
  - *Local-run monitor:* a stale cluster Job-ID no longer flips a live local
    run's monitor to cluster mode; the monitor now stops polling after "Kill
    local run" (killed process, non-terminal state); re-pointing the monitor
    at another folder resets the launch-scoped state (no false "failed"
    badge / empty tree).
  - *Stepwise target:* editing the module list no longer silently re-aims the
    boundary at a different module -- the selection is cleared if its module
    no longer exists.
  - *Progress:* a fully `paused` run now reads as complete (not 0%) in
    `overall_fraction`.
  - *FRC guard:* the memory guard now uses a cheap in-memory precision proxy
    (median `lpx`/`lpy`) instead of a second full NeNA fit (which `frc` runs
    internally), and guards against a non-finite estimate so degenerate
    (all-NaN) precision no longer slips past it.

- **In-memory localizations now match every saved locs file.**
  `io.save_locs` writes the *sanitized* table (`lib.ensure_sanity` drops
  rows with NaN/inf — e.g. failed GPU fits with NaN localization
  precision), but the in-memory dataset kept those rows. Downstream
  modules therefore saw data the saved file did not have: observed live,
  32 of 14.2M locs with NaN `lpx` made `picasso_render`'s median
  (convolve) blur NaN and crash, while the checkpoint file was clean — so
  a resumed run would not even reproduce the failure. `_save_locs` now
  adopts the sanitized table (logging how many rows were dropped), keeping
  memory, disk, and resume behavior identical — the same guarantee picasso
  itself provides at its save/load boundaries.

- **`picasso_frc` no longer OOM-kills the job on large datasets.** FRC bins
  its two half-images at half the NeNA precision, so a full-FOV render on a
  modern sensor at good precision reaches 100k+ px per side — tens of GB per
  image — and the job is OOM-killed (observed: 14.2M locs, 50 GB job,
  killed in ~90 s; a SIGKILL leaves no Python traceback anywhere). The
  module keeps picasso's exact behavior (full-FOV FRC) but adds a
  `max_image_px` memory guard (default 16384): when the rendered images
  would exceed it, the module fails fast with an informative `MemoryError`
  (estimated size/memory, and how to proceed) instead of being killed.
  Additionally, a job that SLURM ended (OOM kill, timeout, cancel) now shows
  the SLURM reason — status, running module, exit code/MaxRSS, and an OOM
  hint — in the *Error details* pane, since no traceback can exist; a local
  run killed by a signal notes the signal (and the OOM-killer suspicion)
  there too.

- **Error-details pane could stay empty for a failed module.** Collecting
  details could crash silently: a yaml error recorded as a plain string
  (modules that set `success: False` themselves, or older runs) broke the
  fallback reader and blanked the whole pane. Collection is now isolated per
  module (a bad entry shows a note instead of hiding everything), string and
  message-only error entries are rendered, modules that fail *without*
  raising get their recorded error attached to their progress entry too, a
  stale cluster job id left in the Job-ID field no longer filters away a
  local run's progress states, and monitor errors are logged as warnings
  instead of silently at debug level.

- **Resume no longer resurrects disabled reporters.** Resuming a run adopted
  the previous run's persisted `reporter_config` wholesale, so switching
  *Document to Confluence* off between runs had no effect: `load()` rebuilt
  the old ConfluenceReporter, whose construction contacts the server and
  could kill the resume (e.g. 403) before any module ran. On resume the
  reporter backends now follow the caller's current configuration (the
  loaded run's `report_name` identity is kept) — in `WorkflowRunner` and
  `AggregationWorkflowRunner` alike, including the per-dataset and
  aggregation-stage runners.

- **Local-run monitor no longer shows a stale "running" state.** A local run
  that died before writing progress (e.g. a Confluence 403 at coordinator
  startup) used to leave the badge on "running" forever, fed by the previous
  run's `progress.json` in the same folder. The monitor now scopes progress
  states to the current session's launch time, fuses the subprocess exit
  status into the badge like the SLURM chip ("failed (exit N)" red /
  "finished" green, with per-state colors), stops polling once the process
  died without current-run states, and shows the `local_run.log` tail in the
  *Error details* pane for such startup crashes. *Kill local run* now also
  refreshes the badge after termination.

### Added

- **Error details in the Run tab.** Failed modules' tracebacks now surface
  directly in the GUI: a new *Error details* pane (right of *Run
  information*) is filled by the live monitor. The runner records each
  module failure's `type: message` + traceback with its `progress.json`
  entry (capped, traceback tail kept), so this works for local and cluster
  runs alike; for local runs the pane additionally falls back to the full
  traceback in the run's `WorkflowRunner.yaml` (covers runs recorded before
  this change) and, when a run dies without any recorded module failure
  (e.g. an import error), to the tail of `local_run.log`.

- **"Run locally" tab enabled and implemented.** The previously disabled
  ("in development") tab in the Run section is now functional: it starts the
  generated `start_workflow.py` on the local machine (in the GUI's Python
  environment, logging to `local_run.log` in the results folder) and adds
  *Stop after current module* (graceful abort via the abort flag, resumable),
  *Kill local run*, and *Show log tail* controls. The live progress monitor
  and the run-information display are now shared between the cluster and
  local run modes — they moved from inside the cluster tab to below the run
  sub-tabs. Starting a second local run while one is active is refused.

- **Stepwise (module-by-module) workflow development.** A workflow can now be
  run only up to a chosen module — locally or on the cluster — to set its
  parameters, inspect the results, and then step on. New GUI controls
  ("Run only up to module" checkbox + target selector, plus a right-click
  "Run up to this module locally / on cluster" on the workflow lists) bake a
  `stop_after` argument into the generated script; the coordinators and
  runners (`WorkflowRunner.config_from_dicts(stop_after=...)`,
  `AggregationWorkflowRunner.config_from_dicts(stop_after=("single"|
  "aggregation", i))`) stop cleanly after the boundary module, which always
  saves its localizations as a resume checkpoint. Each step is a resumed
  run, so parameter edits re-run only the affected modules, and steps can
  alternate between local and cluster execution. The progress monitor shows
  such runs as a new `paused` state instead of done/failed. Stepwise runs
  are not available for Investigation workflows. See README "Stepwise
  (module-by-module) development runs".

- **picasso-set tier 4: format converters (9 modules) + docs.**
  `picasso_csv2hdf` and `picasso_smap2hdf` import ThunderSTORM/SMAP files
  (written next to the input like the CLI) and load them as the current
  dataset; `picasso_hdf2csv`/`ts`/`imagej`/`nis`/`chimera`/`visp`/`smap`
  export the current localizations (or an explicit file) with the
  CLI-identical output suffixes. Plus the predefined recipe
  `standard_singledataset_workflows.picasso_native()` (load →
  picasso_localize → picasso_undrift_rcc → picasso_render → save) and a
  README section documenting the picasso-set.

- **picasso-set tier 3: calibration & 3D (6 modules).** `picasso_zfit`
  (astigmatic z fit on the current locs, GPU with CPU fallback),
  `picasso_calibrate_z` (bead z-stack → z-calibration yaml),
  `picasso_camera_calibrate` / `picasso_camera_validate` (sCMOS
  offset/variance/gain maps and their validation, CLI parameter names),
  `picasso_spline_calibrate` (full CLI surface incl. multichannel and
  split-FOV dispatch) and `picasso_lateral_calibrate`
  (astigmatism/chromatic x-y correction + diagnostic figure). These are
  file-in/file-out; the produced calibration files feed `picasso_localize`
  / `picasso_zfit` via result references.

- **picasso-set tier 2: pick-based postprocessing (9 modules).** The picasso
  Render GUI's pick/mask operations as headless picasso-set modules with the
  library functions' parameter names and defaults: `picasso_picked_locs`,
  `picasso_pick_similar` (writes a pick-region yaml for downstream modules),
  `picasso_remove_locs_in_picks`, `picasso_pick_properties`,
  `picasso_pick_kinetics`, `picasso_fret` (donor/acceptor file parameters),
  `picasso_mask_locs` (generate image → threshold → split, continues with
  the in-mask localizations), `picasso_nena` and `picasso_frc` (full-FOV,
  curve figure + data saved). Picks are exchanged as pick-region `.yaml`
  file paths (`picks_file` parameter, `io.load_picks` format), so they can
  come from the GUI, from disk, or from a prior module via
  `$get_prior_result`.

- **picasso-set tier 1: core pipeline (20 modules).** The full native-picasso
  core pipeline as picasso-set modules with CLI-exact parameter names and
  defaults: `picasso_localize` (identify + fit in one step, all CLI fit
  methods incl. spline/GPU, calibration files, temporal-median/Gaussian
  pre-filters; deviations: `drift` defaults to 0 and camera parameters
  default to the loaded metadata/config instead of the CLI literals),
  `picasso_undrift_rcc` / `picasso_undrift_aim` /
  `picasso_undrift_fiducials`, `picasso_link`, `picasso_dark`,
  `picasso_groupprops`, `picasso_pair_correlation`, `picasso_dbscan` /
  `picasso_hdbscan` / `picasso_smlm_cluster` (each also saving cluster
  centers like the CLI), `picasso_nneighbor`, `picasso_clusterfilter`,
  `picasso_cluster_combine`, `picasso_cluster_combine_dist`,
  `picasso_g5m`, `picasso_render`, `picasso_align` and `picasso_join`.
  The CLI's `--regions-separately`, `--concat` and `--database` localize
  conveniences are out of scope.

- **picasso-set module layer (infrastructure + pilot).** A second module set
  that recapitulates native picasso 1:1 (same operation granularity, exact
  picasso CLI/library parameter names and defaults), with `picasso_`-prefixed
  module names so both sets mix freely in one workflow. Modules live in the
  new `picasso_workflow/picasso_set/` package (mixins on `AutoPicasso`), are
  registered via a new `ModuleSpec.module_set` field (their GUI parameter
  schemas ride in `ModuleSpec.params`), and are documented by a single
  generic Confluence/HTML reporter fallback instead of per-module reporter
  methods. The GUI gains a *Show native-picasso (picasso_\*) modules*
  checkbox (default off) that filters the module palette; existing workflow
  rows using a hidden picasso-set module stay editable. Ships with the pilot
  module `picasso_density` (wraps
  `picasso.postprocess.compute_local_density`); the remaining tiers (core
  pipeline, picks, calibration, I/O converters) follow in separate PRs.
  `module_decorator` moved to the new `picasso_workflow/module_runtime.py`
  (still importable as `analyse.module_decorator`).

- **Checkpoint-aware resume.** Resuming a run (`continue_previous_runner=True`)
  now works even when the in-memory localizations are gone: modules that save
  or load locs (`save_single_dataset`, `load_dataset_localizations`,
  `load_datasets_to_aggregate`, `save_datasets_aggregated`, and any module run
  with `save_locs: True` / `always_save`) record a `checkpoint` descriptor in
  their results, and on resume the runner restores the latest checkpoint
  before the re-run frontier and re-runs everything after it. Checkpoints
  that would strand memory-only state (raw movie, identifications, drift,
  picasso config — per the new `modulespec.restart_conflicts` check) are
  rejected in favour of an earlier restart point; without any checkpoint the
  run falls back to scratch (the previous behaviour). Note resume may now
  re-run previously-succeeded modules between the checkpoint and the failure
  point, since their in-memory effects cannot be restored otherwise.

- The GUI exposes resume as a *Continue previous run (resume)* option, baked
  into the generated `start_workflow.py` as `continue_previous_runners=True`.

### Fixed

- **Code-review fixes across the picasso-set stack** (all confirmed by an
  adversarial review): `("$$map", ...)` defaults no longer crash plain
  single-dataset runs — the single-dataset command executor resolves a
  per-channel `$$map`/`$$index` with a spec default (third tuple element,
  now used by `save_single_dataset`'s `("$$map", "#tags", None)`) and
  otherwise fails with an actionable message; optional-unset parameters no
  longer break modules that require them (`find_similar` overrides fall
  through to `picasso_outpost` defaults, `save_single_dataset` defaults to
  `locs.hdf5`, and de-facto-required specs like
  `load_datasets_to_aggregate.tags` and the dbscan_molint/create_mask/
  ripleysk file parameters are now marked required); `picasso_localize`
  resolves camera parameters through the `camera_info` property
  (analysis-config or picasso-CONFIG camera derivation) instead of CLI
  literals; the picasso-set modules use the `pixelsize` property
  (metadata → channel metadata → camera config) for drift plots, pick-size
  conversion and NeNA; `picasso_pick_similar` writes Square pick sizes
  under `Side Length (nm)` (the bare legacy key reads back as camera
  pixels — a 130× inflation); the generic picasso-set reporter no longer
  pre-filters figure paths with `isfile`, so regenerating an HTML report
  from a moved result folder keeps its figures; picasso-set module saves
  register themselves as the resume checkpoint so `always_save` no longer
  writes a second byte-identical locs copy per module; picasso-set file
  parameters use the drag-and-drop path widget; `picasso_mask_locs`
  accepts an explicit numeric threshold from the GUI; the module-set
  toggle keeps the savers (`save_single_dataset`,
  `save_datasets_aggregated`, new `role="saver"`) visible in the
  native-picasso palette; `picasso_join` no longer reads its first input
  file twice.

### Changed

- **GUI parameter forms show units.** Parameter specs gained a structured
  `unit` key, rendered in the parameter label (e.g. `intersectdist [px]`,
  `radius [nm]`) and in the module help text. All picasso-set parameters
  with unambiguous units are annotated (36: camera px / nm / frames, per
  the CLI docs — e.g. `picasso_undrift_aim`'s `intersectdist`/`roiradius`
  are camera pixels, the CLI default 20/130 being 20 nm at a 130 nm
  pixel), plus 49 classic-module parameters whose descriptions explicitly
  state the unit (notably the classic `undrift_aim` takes `intersect_d`
  in nm and converts to px internally — the labels now surface that the
  two sets differ here).

- **GUI parameter forms: optional parameters without a default start as
  "unset".** An optional parameter with no spec default (e.g.
  `picasso_localize`'s camera parameters = "from loaded metadata/config",
  `roi` = full FOV, `frame_bounds` = all frames) now starts in the greyed
  use-default state and is omitted from the generated workflow, instead of
  showing a spurious 0 in a number box that cannot express None. Clicking
  the parameter label still switches to an explicit override. Optional
  dict parameters keep their enable-checkbox behaviour.

- **The picasso-set checkbox is now a set toggle.** Unchecked shows the
  classic picasso-workflow modules, checked shows the native-picasso set
  (`picasso_*`) plus the data loaders. Both sets can still be mixed in one
  workflow by toggling while building it, and existing rows from the
  hidden set remain visible and editable.

- `load_dataset_movie`'s `filename` defaults to `("$$map", "filepath")`
  and `save_single_dataset`'s `filename` to `("$$map", "#tags")` in the
  GUI: command-tuple defaults pre-fill the input editable and are written
  to the workflow (they are recommended arguments, not code defaults).

- `summarize_branches` works as a zero-argument branch join module. When
  `values` is omitted, the `branch` module hands it the per-branch results
  list and it auto-summarizes every numeric per-branch metric (one
  small-multiple subplot per metric, to avoid mixing scales), with `labels`
  defaulting to the branch labels. The GUI seeds a `summarize_branches` join
  when you add a branch (visible as an indented join row, editable/deletable),
  so a branch produces an overview figure with no configuration. `values` is
  now optional.

- The `branch` module is simplified to two `branch_type`s: **`explicit`**
  (unchanged: a fixed `n_branches` with per-branch `("$branch", [...])`
  overrides) and **`runtime`**, which replaces both the old mask-component
  `runtime` and the `screen` grid. A runtime branch takes a `branch_over`
  value/command that resolves to a list `L` at run time; the branch count is
  `len(L)` and each branch's sub-modules read their element `L[branch_id]` via
  the new `("$branch_item",)` token (`("$branch_item", key)` indexes into the
  element). The `screen`/`$$map`-grid and `split`/`mask_components` paths are
  removed — express the same thing with `branch_over` + `$branch_item`. In the
  GUI, `branch_type` is a dropdown, `branch_over`/`label_template` show only for
  runtime and `n_branches`/`branch_labels` only for explicit, and the parameter
  cmd dialog gains a **Branch item** command type.

- A `branch` sub-module can now raise `analyse.SkipBranch` to drop its branch
  (e.g. the requested cell does not exist): the branch is excluded from
  `results["branches"]`/`labels` (so the join's `("$all")` pooling never sees
  it) and recorded under `results["skipped"]`, and the overall pipeline is not
  failed. `create_mask2` gains an opt-in `skip_if_missing_cell` that raises it
  when `nth_largest_cell` exceeds the number of cells (via a new
  `filter_mask(raise_if_missing=...)`), so an explicit/runtime branch can
  over-request cells and drop the empty ones.

- The GUI `branch` module editor no longer exposes `branch_modules` /
  `join_modules` (and the runner-injected `parameter_command_executor`) as
  raw argument text. Sub-workflows are now built entirely through the indented
  workflow-list rows: an empty branch or join section renders a subdued
  `+ add ... module` placeholder row that, when selected, lets you add the
  first sub-module exactly like a top-level module. The parameter form shows a
  hint pointing at the inline rows. This makes a freshly added branch usable
  without hand-typing nested module tuples (previously the indented editing
  only worked once a branch already had sub-modules). `branch_type` renders as
  a dropdown, and the type-specific parameters are only shown for the matching
  type: `n_branches` / `branch_labels` for `explicit`, `branch_over` /
  `label_template` for `runtime` (see the branch simplification entry above).

- `pick_origami` now re-centres every accepted pick on its localizations'
  centre of mass right after identification and re-picks once around the new
  centre. `pick_similar` returns grid positions offset from the structure by
  up to half a grid step; re-centring makes the exported picks
  (`pick_origami.yaml`), the saved locs (`picked_origami_locs.hdf5`), the
  geometry table, the pattern clustering and the example renders all
  consistent with the actual structures (previously only the render viewport
  was COM-centred and the exported picks stayed on the grid).

- The `pick_origami` docstrings now document the staged structure-
  identification strategy (coarse `pick_similar` window &rarr; registration-
  free pair-score pre-screen &rarr; per-candidate registration &rarr;
  on-lattice gate &rarr; defect grouping), not just the individual
  parameters - so the pipeline is discoverable without reading the code.

- The `pick_origami` phase-space diagnostic figure drops its now-empty
  "Expected origami, simulated" panel (the simulation moved entirely into the
  GUI preview), leaving two panels: all candidates and accepted picks.

- The `pick_origami` Confluence report figures are regrouped: **Phase space**
  (the pick window) &rarr; **Lattice filter** (the on-lattice gate panels,
  renamed from "On-lattice gate transparency") &rarr; **Lattice
  identification** (pair-score, fit quality, accepted-by-geometry-pattern, and
  localizations-per-docking-site). The generic accepted-structures example
  grid is omitted when per-pattern example renders are present (they supersede
  it).

- The `pick_origami` Confluence report is compacted and its figures reordered.
  All graphs are kept, but instead of one tall vertical stack they are grouped
  by purpose with headings and laid out two-up: *Phase space* (pick window +
  clusters), *Lattice identification* (pair-score + fit quality), *On-lattice
  gate transparency* (the gate panels), *Per-site resolution & descriptor*,
  then *Example structures*. The verbose text blocks (accepted-structures
  overview, rejection funnel, parameters, results) are collapsed into expand
  macros at the bottom, so the report leads with a short summary and the
  figures rather than screens of bullets.

- The workflow-builder GUI now distinguishes **"use default"** from an explicit
  **override** for every parameter that has a spec default. Such a parameter
  starts with a clickable, greyed label showing its `default: <value>` and a
  disabled input; clicking the label switches it to an editable override.
  Parameters left in the default state are **omitted from the generated
  `start_workflow.py`**, so the code default always applies (and can evolve
  without stale copies in every saved workflow). On reload, a stored value that
  equals the default is shown as default (greyed); only a differing value is an
  override. This removes a class of footguns where a value typed to "match the
  default" (e.g. `pattern_min_sites_frac: 0.0`) silently diverged from it - the
  generated workflow now lists only the parameters you actually changed.
  Command (`$$map`) and per-branch values always count as overrides.

### Fixed

- Resuming no longer silently discards the caller's edited workflow modules:
  `config_from_dicts(continue_previous_runner=True)` (and the aggregation
  resume paths) now adopt the passed parameters when the module-name sequence
  matches the previous run's, so "fix a parameter and re-run" actually applies
  the fix. A changed argument on a previously-succeeded module moves the
  re-run frontier up to that module, instead of keeping its stale result.
  Change detection compares against a pristine parameter snapshot recorded in
  `WorkflowRunner.yaml`, so `$`-command resolution and module write-backs do
  not read as user edits. Runs recorded before the snapshot existed fall back
  to a conservative comparison against the persisted (mutated) parameters,
  so an edited argument still forces a re-run there too; keys the modules
  overwrite at run time (estimated `min_gradient`, resolved output paths --
  see `modulespec.RUNTIME_PARAMETER_WRITE_BACKS`) are ignored so they do not
  masquerade as edits.

- Resume now actually finds the previous run: the coordinators stamp report
  names per launch, which made `_check_previous_runner` search for a folder
  containing the *current* timestamp (never matching an earlier launch) and
  the aggregation runner prefer the fresh stamp over discovery. Previous
  runs are now discovered by the stable, stamp-free base name, and folders
  carrying a per-run token before the runstamp are matched too. A previous
  run killed before its first save (folder without `WorkflowRunner.yaml`)
  falls back to a fresh run instead of crashing.

- Resume no longer accepts a restart point that would strand needed state:
  every module from the restart point onward is checked (branch
  sub-workflows included) against what the checkpoint actually restores —
  a partially-restorable checkpoint or one stranding movie/identifications
  is rejected in favour of an earlier restart point or scratch. Conversely,
  file-mediated workflows (e.g. continuation after a `manual` step) resume
  directly at the frontier again instead of degrading to a scratch re-run,
  and checkpoint paths are translated across machines via `Drivepaths`.

- `pick_origami` accepted-structure renders now pass only that structure's
  localizations (`sel`) to the renderer instead of the full multi-group set,
  so a neighbouring pick overlapping the footprint viewport is no longer drawn
  into the "origami N" image (matching the per-pattern render path).

- The `pick_origami` geometry-table centre-overwrite only updates the accepted
  rows, guarding against a `geometry_table` that could also carry rejected
  rows (defensive: the reachable path is accepted-only, but the loop no longer
  silently depends on that).

- `pick_origami` example-structure renders (both the accepted grid and the
  per-pattern examples) are centred on the localizations' centre of mass
  instead of the `pick_similar` grid centre, so the origami no longer appears
  off-centre in the render (the picks themselves are now COM-centred too - see
  the re-centring entry under Changed).

- `pick_origami` no longer silently ignores a `pattern_min_sites_frac` of
  `0.0`. The parameter was threaded with a truthiness check, so `0.0` (a
  meaningful value - fall back to the absolute site-count floor) was dropped
  and the calibrated default (0.66 -> >=8 matched sites) used instead. It is
  now tested for unset explicitly, so `0.0` reaches the clustering.

- The **lattice pair-score phase space** figure no longer hides the accepted
  structures. Its pooled cloud is strongly bimodal (a large off-lattice mode
  near zero plus the accepted structures at pair-score ~1-3), and the default
  Tukey axis fence, dominated by the background mode, collapsed both axes onto
  the junk and clipped every accepted cluster out of view (contour clusters
  vanished entirely; scatter clusters left only legend ghosts). Both axes are
  now framed on the on-lattice cloud, and the pre-screen `min_pair_score` gate
  is drawn as a reference line. `_labelled_2d_axes` gained optional
  `xlim`/`ylim` overrides for bimodal data.

### Removed

- Dropped the lattice per-class **occupancy defect-map** figure
  (`fp_pattern_defectmaps`) from the report - it was not adding useful signal.
  The per-node occupancy is still carried in `pattern_summary` /
  `pattern_table.csv` for anyone who wants it.

- Moved the phase-space **simulation** parameters out of the `pick_origami`
  module into the "Preview phase space" GUI dialog, where they belong (they
  only shape the *suggested* pick window; the module takes the resulting
  `min/max_rmsd` + `min/max_n_locs_per_frame` explicitly). Gone from the
  module: `mean_locs_per_site`, `kinetics`, `n_sim`, `sim_quantile`,
  `random_seed`, `site_uncertainty_nm`, `missing_sites_allowed`. Also dropped
  `grid_spacing_nm` - the design spacing comes from the `geometry` spec
  (`spacing_nm` / the site list), so it was a redundant offset. The preview
  dialog now has its own input fields for all of these.

- Dropped `pick_origami`'s `footprint_diameter` - it only overrode the
  `pick_diameter_factor` x origami-size computation, which is what everyone
  uses; the pick diameter is now always `pick_diameter_factor` x extent.

- Trimmed the `pick_origami` parameter surface (now 16 total) by dropping
  options the lattice workflow no longer needs. Gone: the superseded
  per-candidate geometry filter (`filter_by_geometry`, `spacing_tol`,
  `max_rmse_nm`); the pairwise-clustering knobs (`pattern_method`,
  `n_pattern_clusters`, `pattern_min_cluster_size`) - the pairwise descriptor
  now runs automatically only as the fallback for non-lattice (< 3 node)
  designs; the redundant `pattern_min_sites` (kept `pattern_min_sites_frac`);
  and `candidate_method` / `n_plot_columns` (hardcoded to their defaults). The
  four expert lattice on-lattice gate thresholds (`pattern_rmse_gate_frac`,
  `pattern_frac_on_lattice`, `pattern_max_nlocs_cv`, `pattern_max_spread_cv`)
  are demoted to calibrated code-defaults - still tunable via
  `picasso_outpost.cluster_lattice_defects`, no longer generated into the
  workflow. The underlying library functions keep all of these as parameters.

### Changed

- The `pick_origami` docking-site subclustering default `pattern_min_samples`
  is raised **3 -> 7**. On real bright cy3b data a DBSCAN floor of 3 lets a
  single site fragment into spurious extra sites (median ~13-14 "sites" on a
  12-node design), whose loc-count imbalance then trips the on-lattice
  uniformity gate. Raising the floor to 7 suppresses the over-counting and
  recovers ~2x more genuine on-lattice origami (a 4000-pick sweep: 62 -> 138
  on-lattice, 37 -> 87 full-12-site) with the site count settling at the true
  12. Drop it again only for dim samples with few locs per site.

- The lattice-defect clustering is recalibrated against real data so it no
  longer fills the report with junk classes. On a real cy3b run (3930 picks,
  median 2 resolved sites each - i.e. mostly 1-2 spot blobs) the old settings
  admitted ~500 picks fragmented into ~220 exact-defect classes, almost all
  junk. Two changes fix it: (1) the on-lattice gate is stricter - a pick must
  now match a **fraction of the design nodes** (`pattern_min_sites_frac`,
  default 0.66 -> >=8 of 12) with tighter residual/uniformity thresholds
  (`rmse_gate_frac` 0.3->0.2, `frac_on_lattice` 0.6->0.8, `max_nlocs_cv`
  0.8->0.5, `max_spread_cv` 0.4->0.3); (2) on-lattice picks are grouped by
  **completeness** (number of occupied sites), not exact pattern, giving a
  handful of robust classes instead of one-per-noisy-pattern
  (`pattern_defect_grouping`, `"completeness"` default or `"exact"`). Same
  real run now yields 94 genuine origami in 5 tiers (37 full 12-site at rmse
  ~2 nm, then 11/10/9/8-site) with the 3836 junk picks in the off-lattice
  bucket. The per-class occupancy is now a per-node **probability** and the
  defect-map figure shades nodes by it (revealing which nodes tend to be
  missing).

- Confluence attachment uploads are faster and no longer a reporting
  bottleneck. `ConfluenceInterface.upload_attachment` no longer does a second
  API round-trip (a full attachment listing) after every upload just to return
  an id no report code used; the id lookup is now opt-in via `return_id=True`
  (use `get_attachment_id` when needed). A new
  `ConfluenceInterface.upload_attachments(page_id, filepaths)` uploads a page's
  figures concurrently (small thread pool, per-file failure tolerant); the
  `pick_origami` reporter now batch-uploads all its figures in one pass instead
  of one blocking round-trip per image.

- `pick_origami` now picks by a **simulation-derived phase-space window**
  instead of a per-candidate geometry gate, which over-discarded structures and
  was hard to tune. From the design geometry it simulates `n_sim` origami
  realisations (random missing sites 0..`missing_sites_allowed`, Gaussian site
  jitter `site_uncertainty_nm`, Poisson kinetics via `mean_locs_per_site` /
  `kinetics`), takes the per-axis `sim_quantile` window of the resulting
  (nlocs, rmsd) cloud, and picks with `pick_similar` in that window (pick
  diameter = origami size × `pick_diameter_factor`). `min/max_n_locs_per_frame`
  and `min/max_rmsd` override the simulated bounds. Matching each pick's
  resolved sites against the design is now an **optional** post-filter
  (`filter_by_geometry`, default off) that also emits the docking-site picks.
  The phase-space report figure now shows all candidates as a background
  density contour, the simulated "expected origami" cloud as a contour line,
  and accepted picks as points. New result keys `sim_nlocs` / `sim_rmsds` /
  `pick_window`; new `picasso_outpost.simulate_origami_nlocs_rmsd` and
  `phase_space_window_from_sim`.

### Added

- A **gate-transparency** report figure (`fp_pattern_gate_panels`): one
  histogram per on-lattice gate (pair-score pre-screen, matched-site count,
  fit RMSE, on-lattice fraction, fitted spacing, per-site nlocs CV, per-site
  spread CV), each with its threshold line and the accepted structures
  overlaid in green, plus a per-panel count of how many structures fail that
  gate. Makes the accept/reject decision fully transparent - you can see at a
  glance which gate is limiting (e.g. per-site nlocs CV) instead of inferring
  it from the two-axis fit-space plot. `cluster_lattice_defects` now returns
  the exact `gates` thresholds it used.

- A cheap, registration-free **lattice pair-score** first-layer discriminator
  (`picasso_outpost.lattice_pair_score`): a windowed pair-correlation - the
  fraction of intra-footprint localization pairs at the design spacing over a
  short-range reference band. On a real cy3b run it separates genuine origami
  from junk almost as well as full registration (rank-AUC 0.99 vs 1.00) at a
  fraction of the cost, and far more specifically than brightness/rmsd because
  it keys on lattice *periodicity*, not intensity. `cluster_lattice_defects`
  now runs it on **every** pick as a pre-screen (`min_pair_score`, default
  0.5): picks below the threshold are marked off-lattice without the expensive
  template registration, so the fit only runs on genuine candidates. On real
  data this reproduces the identical on-lattice set (zero recall loss) while
  skipping ~85 % of the registrations. Each pick's score is kept in
  `aux[i]["pair_score"]`; set `min_pair_score=None` to disable.

- A registration-free **pair-score phase space** report figure
  (`fp_pattern_pairscore_space`): accepted structures in (nlocs-per-frame,
  lattice pair-score), coloured by defect cluster - the origami island sits at
  high pair-score, cleanly separated from the junk cloud that brightness alone
  cannot resolve.

- A targeted **lattice fit-quality phase space** figure
  (`fp_pattern_fit_space`) for the lattice method: accepted structures plotted
  in (matched-site count, template fit RMSE), coloured by defect cluster.
  These are the registration observables the on-lattice gate actually decides
  on, so the clean-origami island separates from the off-lattice cloud far more
  sharply than the pick-window phase space (nlocs-per-frame, rmsd), which is
  still shown as the first-pass view.

- Design-aware **lattice-defect** clustering primitives in `picasso_outpost`
  (`cluster_lattice_defects`, `lattice_defect_features`,
  `template_symmetry_permutations`). For a known lattice design, each pick is
  registered onto the lattice and described in the lattice's own frame:
  (a) lattice-fit quality - best-fit-similarity residual (local disorder),
  recovered spacing, on-lattice fraction - and (b) its defect pattern - a
  symmetry-canonical per-node occupancy vector. A two-stage clustering then
  separates on-lattice picks from off-lattice/sparse ones and groups the
  on-lattice picks by defect pattern. This sees lattice quality and defect
  geometry that the template-agnostic pairwise-distance descriptor cannot.
  This is now the **default** pattern-clustering method for multi-site designs
  in `pick_origami` (`pattern_method`, else `pairwise`); gates are tunable via
  `pattern_min_sites` / `pattern_rmse_gate_frac` / `pattern_frac_on_lattice`.
  The report shows a per-cluster **defect-map** diagram (design nodes marked
  occupied/missing) with the representative example renders, and lists each
  defect class with its occupancy, fit residual and recovered spacing. Because
  registration already assigns every resolved site to a design node, the
  lattice method also **exports the on-lattice single docking sites directly**
  as a picasso pick set (`fp_pattern_site_picks`) plus a node-tagged table
  (`fp_pattern_sites_table`, each site labelled with its design-node index).
  The on-lattice gate now also requires the localizations to be **uniformly
  distributed across the sites** - similar counts per site
  (`pattern_max_nlocs_cv`) and a similar spread at every site
  (`pattern_max_spread_cv`) - which a genuine origami has but an aggregate,
  bead or misregistered blob does not, so those are excluded from the defect
  classes rather than polluting them.

- `pick_origami` gains an optional **geometry-pattern clustering** pass
  (`cluster_patterns`, default off): it groups the accepted structures by their
  resolved arrangement — single spot / partial / full grid / aggregate — using
  a rotation- and translation-invariant, scale-aware **site-graph descriptor**
  (resolved docking-site count, localization & site-centre radii of gyration,
  median nearest-neighbour spacing, elongation, and a normalized pairwise
  site-distance histogram). The cluster count is auto-discovered with HDBSCAN,
  or fixed via `n_pattern_clusters` (Gaussian mixture); `pattern_min_cluster_size`
  tunes the auto mode. Emits, per pattern, a picasso pick `.yaml` and a grouped
  `.hdf5`, plus a `pattern_table.csv` summary, a grid of example structure
  renders per pattern (`n_pattern_examples`, brightest first) shown as labelled
  rows in the report (the examples shown are the members most representative
  of each cluster - nearest its descriptor centroid - not the brightest, which
  are atypical/aggregates and misrepresent the cluster), and three figures
  coloured by pattern: the
  nlocs-per-frame/rmsd **phase space** (now smoothed per-cluster density
  contours rather than an unreadable scatter), a **PCA descriptor-space** view
  (how the clustering separates), and a per-cluster **pairwise site-distance
  signature** (the lattice fingerprint). The report lists the clusters in a
  collapsible (expand) block with each cluster's median site count,
  nlocs-per-frame, rmsd (px) and spacing. New result keys
  `n_pattern_clusters` / `pattern_summary` / `fp_pattern_table` /
  `fp_pattern_picks` / `fp_pattern_phasespace` / `fp_pattern_renderings`; new
  `picasso_outpost.structure_pattern_features` and
  `cluster_structure_patterns`. Wired across `util`, `analyse`, `confluence`,
  and `gui`.

- `pick_origami` gains a `pick_diameter_factor` parameter (default **1.5**):
  when `footprint_diameter` is not set explicitly, the pick diameter is now
  `pick_diameter_factor * origami_size` (150 % of the origami extent) instead of
  the tighter `extent + spacing`. A larger pick gives margin around the
  structure and also speeds up detection (coarser `pick_similar` grid, fewer
  overlapping candidates). The value actually used is returned/echoed so the
  saved pick yaml/hdf5 match the detection footprint.

- `undrift_from_picked` now accepts a picasso **pick-region `.yaml`**
  (`Centers` + `Diameter`) in addition to an hdf5 of grouped picked locs: given
  a yaml it applies the pick regions to the current `self.locs` to build the
  grouped picks, then undrifts. This lets `pick_origami`'s pick outputs
  (`fp_picks_origami` / `fp_picks_dockingsites`) feed straight into
  `undrift_from_picked` (its grouped-hdf5 outputs `fp_picked_locs` /
  `fp_docking_site_locs` continue to work as before). A clear error is raised
  if the yaml has no pick centers.

- New single-dataset workflow module `pick_origami`: design-aware picking of
  DNA-origami structures. Given the designed geometry — a picasso design
  `.yaml`, a regular grid (`{n_rows, n_cols, spacing_nm, angle}`), or an
  explicit site list — it detects candidate footprints (reusing the
  `pick_similar` family; `candidate_method` = `"footprint"` (default) or
  `"cluster_of_clusters"`), sub-clusters each into docking sites, registers the
  resolved constellation against the design template (rotation + translation,
  optional mirror), and accepts structures that resolve enough sites within the
  spacing/RMSE tolerances (`missing_sites_allowed`, default 2). Optional imager
  kinetics (`k_on`, `tau_b`, concentration, exposure) auto-seed the nlocs
  window, else the `pick_similar` quantile defaults are used. Emits
  picasso-compatible picks (origami groups **and** all resolved single docking
  sites) plus a per-structure geometry table (resolved/missing sites, spacing,
  RMSE-vs-design, orientation). Wired across `util`, `analyse`, `confluence`
  (reused by the HTML reporter), `gui`, and the `modulespec` registry. Registry
  logging is intentionally deferred to WP-DYE-QC (single logging path).

### Added

- The lattice-defect report is easier to read and to tune. The "accepted
  structures by geometry pattern" plot now uses a **distinct marker per
  cluster** (the busy off-lattice cloud stays a density contour), so the
  completeness tiers are legible where their colours overlap. A new
  per-cluster **localizations-per-site histogram**
  (`fp_pattern_site_nlocs_hist`) shows the site loc-count distribution of each
  class - a spike of low-count sites near the `min_samples` floor flags
  over-counting (raise `pattern_min_samples`), a clean well-populated peak
  means the sites are real. `median_site_nlocs` is added to the per-class
  summary / `pattern_table.csv`.

### Fixed

- The lattice method no longer collapses to **zero on-lattice structures**
  when the GUI generates `pattern_min_samples: 1`. `min_samples=1` is
  degenerate for DBSCAN - every isolated localization becomes its own "site",
  so `n_sites` explodes (median 13 on a real run) and every pick fails the
  frac-on-lattice / count-uniformity gates. `subcluster_docking_sites` now
  clamps `min_samples` to >= 2, and every `pick_origami` pattern parameter now
  carries a proper `default` in the GUI spec so the generated workflow no
  longer renders integer/float params at their `min` (the same footgun that
  produced `n_pattern_clusters: 1` earlier). Regenerating the workflow now
  yields the calibrated defaults (`min_samples 3`, `eps_frac 0.2`, the gate
  thresholds) instead of pathological values.

- `subcluster_docking_sites` no longer systematically **under**-counts docking
  sites. The DBSCAN neighbourhood was `0.35 x spacing` (7 nm at 20 nm design),
  large enough to *chain* adjacent sites together through their localization
  tails - and the more localizations a site had, the more likely the bridge -
  so bright, well-resolved structures had their site count roughly halved (a
  clearly-12-site origami reported as ~5). The neighbourhood is now a single
  shared default `_SITE_EPS_FRAC = 0.2` (a fifth of the spacing) used
  consistently by `subcluster_docking_sites`, `structure_pattern_features` and
  `cluster_structure_patterns` (the last two previously re-defaulted to 0.35,
  overriding the subcluster default), and is tunable per run via
  `pick_origami`'s `pattern_eps_frac` / `pattern_min_samples`. This corrects
  the per-structure site counts feeding the geometry-pattern clustering (and
  the `filter_by_geometry` registration path).

- `pick_origami` no longer wedges the report for tens of minutes when many
  structures are accepted. A large `n_plot_structures` on a big accepted set
  (e.g. a permissive window accepting ~16 000 structures) rendered thousands of
  example images and then uploaded them to Confluence one-by-one in the
  reporter. The number of per-structure example images rendered/uploaded is now
  hard-capped at 200 (covering both the representative renders and, in total,
  the per-pattern example renders), with a warning logged when the cap bites.
  `cluster_structure_patterns` also logs a progress heartbeat so a long
  per-structure descriptor pass is visibly advancing rather than looking hung.

- `undrift_from_picked` now fails with a clear message instead of a cryptic
  ``"array of sample points is empty"`` (from `np.interp`) when the picks are
  empty or too sparse to estimate drift from. It guards the empty-pick case up
  front, and `_undrift_from_picked_coordinate` now excludes degenerate
  single-frame picks (whose `1/msd` weight was infinite and poisoned the
  weighted average to NaN everywhere) and raises a descriptive error when no
  pick spans more than one frame / covers any frame. Typical trigger: an
  upstream picker that accepted no structures (e.g. `pick_origami` with an
  impossible nlocs window), leaving an empty picked-locs file.

- `pick_origami` now rejects an unusable `geometry` with a clear message and
  tolerates the GUI's placeholder sentinels. `load_origami_template` raises a
  descriptive `TypeError`/`ValueError` (naming the accepted forms) instead of a
  cryptic `float() ... not 'set'` when handed a Python set literal like
  `{0, 3, 4, 20}`, and the `pick_origami` module treats the GUI-generated
  "unset" placeholders (`""` for strings, `0.0`/`0` for `max_rmsd`,
  `max_rmse_nm`, `footprint_diameter`, `grid_spacing_nm`) as not-provided so
  they fall back to real defaults instead of, e.g., `max_rmsd=0` picking
  nothing. `picasso_outpost.pick_origami` additionally derives its own
  template-based footprint whenever `footprint_diameter` is falsy/≤0 (not just
  `None`) so a `0.0` reaching the function no longer divides by zero inside
  picasso's `get_index_blocks`; a genuinely degenerate (single-site) template
  now raises a clear error naming `footprint_diameter`.

### Changed

- `picasso_outpost.pick_origami` is much faster on datasets that yield many
  candidate footprints (e.g. sub-pixel origamis at wide nlocs/rmsd windows):
  it now picks all candidate footprints in a single `picked_locs` pass (the
  spatial index is built once instead of rebuilt per candidate — `O(N_locs)`
  vs `O(N_candidates * N_locs)`), and skips the expensive rotation-sweep
  registration for any candidate that sub-clusters to fewer than
  `n_sites_expected - missing_sites_allowed` docking sites (it can never be
  accepted). Candidate/registration counts are logged, and the result now
  reports `n_registered` alongside `n_candidates` / `n_accepted`.
  `register_to_template` is now two-stage: every rotation seed is scored with a
  single cheap gated assignment and only the best `n_refine` (default 4) seeds
  get the full ICP, rather than ICP-ing all ~360 seeds — several times faster
  per candidate with the same recovered geometry.

- `pick_origami` accepted picks are now centred on each structure's
  **centre of mass** (the centroid of its resolved docking sites) instead of the
  off-centre coarse `pick_similar` seed, so origamis sit centred in their picks
  (the reported `center_x_px` / `center_y_px` and the saved pick centres).

- The `pick_origami` nlocs/rmsd phase-space figure now plots localizations
  **per frame** (total nlocs / `n_frames`) so its x-axis matches the
  `min/max_n_locs_per_frame` parameters (previously it showed total nlocs).

- The `pick_origami` report now lays the representative accepted structures out
  in a **grid** (rows of up to `n_plot_columns`, default 8) instead of a single
  long row, so many structures stay legible.

- The `pick_origami` phase-space figure is now **three side-by-side panels**
  (all candidates / simulated expected origami / accepted picks) sharing axes,
  each drawn as points or, above `contour_threshold` points (default 2000), a
  density contour - the single overlaid plot was too crowded to read. The axis
  limits now focus on the useful region: the upper bound is driven by the
  simulated + accepted clouds (or a Tukey fence over the candidates when there
  is no simulation), instead of the candidate cloud's far high-nlocs tail
  (dense/aggregated regions) that previously stretched the x-axis ~8x too wide.
  Each panel now also outlines the **pick_similar active range** (the
  nlocs/rmsd rectangle actually applied, with quantile bounds resolved against
  the candidate nlocs and open edges extending to the axis), so it is clear
  which candidates the window admits. `pick_window` in the result now reports
  those resolved bounds rather than the raw simulated window. The phase-space
  axes now always include both the candidate cloud (Tukey-fenced) and the pick
  window, so a run that picks nothing still shows *why* - e.g. the window not
  overlapping the candidates. `pick_origami` also logs the resolved window
  against the candidate nlocs/rmsd percentiles for the same reason.

- New `picasso_outpost.origami_phase_space_preview`: a cheap (~0.1 s) one-call
  helper that simulates the expected origami phase space for a geometry +
  kinetics and returns the suggested `min/max_n_locs_per_frame` window, so a
  GUI can preview the cloud and let the user set the nlocs range interactively.

- GUI: a **"Preview phase space …"** button appears under the `pick_origami`
  module parameters. It opens a dialog (`PhaseSpacePreviewDialog`) that
  simulates the expected origami nlocs/rmsd cloud from the current geometry +
  kinetics (asking for the movie's frame count and pixel size), plots it with
  the suggested pick window, and can write the suggested
  `min/max_n_locs_per_frame` (and RMSD) straight back into the parameter fields.

- `pick_origami` now reports a rejection **funnel** so it is clear which filter
  removed how many candidates: counts for no-localizations, too-few-sites
  (pre-registration prefilter), and post-registration rejections split by
  missing-sites / RMSE / spacing, down to accepted (the buckets sum to the
  candidate count). Exposed as `results["funnel"]`, logged, and rendered in the
  Confluence/HTML report. The nlocs/rmsd phase-space diagnostic figure now
  overlays the accepted structures (red) on the candidate cloud, and the
  geometry table gains per-structure `nlocs` and `rejection_reason` columns. A
  new `classify_candidate` helper returns the first failing criterion;
  `accept_candidate` is now a thin boolean wrapper over it.

- The `pick_origami` Confluence/HTML report no longer dumps a per-structure row
  for every candidate (which swamped the report once filters were relaxed). It
  now shows an aggregate overview over the accepted structures only
  (mean&plusmn;std / min / max of resolved sites, spacing, RMSE, orientation,
  and the mirrored count); the full per-structure table remains available as
  `geometry_table.csv` in the module results folder.

- `pick_origami` result keys tidied: the full per-structure `geometry_table` is
  no longer carried in the module results (it lives only in
  `geometry_table.csv`); results now expose a compact `accepted_overview`
  instead. The pick-region yaml result keys were renamed for clarity and to be
  referenced by downstream modules: `fp_picks_yaml` &rarr; `fp_picks_origami`
  (accepted origami footprints) and `fp_docking_yaml` &rarr;
  `fp_picks_dockingsites` (all resolved single docking sites). The grouped
  picked-locs hdf5 keys were renamed to match:
  `fp_picked_locs` &rarr; `fp_picked_locs_origami` and
  `fp_docking_site_locs` &rarr; `fp_picked_locs_dockingsites` (so the scheme is
  `fp_picks_*` for pick-region yamls and `fp_picked_locs_*` for the hdf5s).

- The GUI `pick_origami` results spec now lists every result the module
  produces (`n_registered`, `grid_spacing_nm`, `n_picked_locs`, and all
  `fp_picks_*` / `fp_picked_locs_*` / `fp_geometry_table` / `fp_phasespace` /
  `fp_renderings` file paths), so they are selectable as
  `$get_previous_module_result` targets in the workflow-builder command box.
  (The `modulespec.py` `ModuleSpec` is unchanged - it declares capability
  tokens, not result keys.)

### Changed

- Every Confluence module reporter now routes its final output through a single
  `ConfluenceReporter._emit(text, postpone_report)` helper instead of repeating
  the `if postpone_report: return text` / `update_page_content(...)` guard in
  each method (59 call sites collapsed). This centralises the post-vs-return
  decision so it can no longer diverge per reporter — the class of bug where a
  reporter ignored `postpone_report` and leaked a section. (Two reporters that
  append figures *after* posting, `localize` and `undrift_rcc`, keep their
  bespoke tail.)

### Fixed

- Branch child-page titles now include the branch module's index
  (`"<run> - NN <label>"`). Confluence page titles must be unique within a
  space, so two `branch` modules in one workflow that reused a label (e.g. both
  produced `cell0`) previously collided on a single child page and merged their
  content; the index disambiguates them.

- The single-file HTML reporter is no longer mistaken for a live branch
  reporter. `HTMLReporter` subclasses `ConfluenceReporter` and so *inherits*
  the `open_branch_page`/`report_branch_submodule` hooks; the branch loop's
  `hasattr` check therefore streamed each branch sub-report into `report.html`
  *and* re-rendered it in the batch inline-collapsible pass (duplicated
  sections), while `create_page` overwrote the report title with the last
  branch's label. Reporters now advertise a `supports_live_branch_pages` class
  flag (True on `ConfluenceReporter`, False on `HTMLReporter`) and the branch
  loop filters on it.
- `branch` sub-reports no longer leak duplicated sections onto the report page.
  Sixteen module reporters accepted a `postpone_report` argument but ignored it
  and always posted, so when a branch embedded one (e.g. `create_mask2`,
  `refine_mask_by_density`) it produced a stray top-level section *and* an empty
  nested copy — the cell-branch report showed the mask modules repeating once
  per branch ahead of the Branch section. Each reporter now honours
  `postpone_report` (returns its text instead of posting).
- `summarize_branches` now shows its summary figure in the branch join report.
  As a join module it is rendered deferred (`postpone_report=True`), and the old
  reporter returned before ever uploading/embedding the figure — so the graph
  was dropped. The figure is now embedded inline and uploaded on both paths.

- Multi-rank aggregation no longer stalls (up to the one-week barrier timeout)
  when a worker dies after claiming a single dataset but before writing its
  completion marker. Rank 0's wait now treats a dataset with no marker whose
  `progress.json` has not advanced for a grace period as orphaned and re-runs
  it itself (`AggregationWorkflowRunner._wait_for_single_markers` gained a
  `reclaim` path; the single-dataset run body was extracted to
  `_run_single_dataset` so both the scheduling loop and recovery share it). A
  redundant re-run of a merely-slow dataset is safe — the last marker/results
  win.
- The live-monitor's remote progress poll and graceful-abort
  (`gui.SlurmCommunicator.fetch_all_progress` / `write_abort_flag`) now pass
  each match to `cat` / `touch` via `find -exec` instead of
  `for f in $(find ...)`. The old form word-split paths on whitespace, so a
  results folder containing a space (common on shared storage) blanked the
  monitor for a running job and silently dropped the abort flag.
- The live monitor no longer shows a continued/resumed cluster run as
  perpetually PENDING/0%. Progress states now record the `job_id` of the
  submission that wrote them (`progress.ProgressManager`), and
  `gui.Window._scope_states_to_current_run` scopes on that recorded id — a
  continued run re-adopts an earlier `report_name` whose `_<id>` token was
  dropped, so the previous name-token match found nothing. Older progress
  files without the field fall back to the name-token match.
- `gui.SlurmCommunicator.assemble_slurm_commands` raised
  `AttributeError: 'NoneType' object has no attribute 'get'` when the target
  host had no `ClusterEnvironment.<host>` entry (e.g. an unconfigured cluster,
  or any environment where the bundled `config.yaml` is not loaded and only a
  minimal config is present). The per-host lookup now defaults to an empty
  mapping, so the job is assembled with the built-in defaults (no path/module
  exports) instead of crashing. The `ClusterEnvironment.<host>` block is
  therefore optional — but GPU fitting on a cluster still needs its `Modules`
  entry (the CUDA module) plus a GPU `SlurmPartitions`/`SlurmDefault.partition`,
  now documented in README "GPU-accelerated fitting" and the bundled
  `config.yaml` comments.
- `picasso_outpost.sort_picked_locs` (channel alignment "by picked") dropped
  every fiducial whenever several channels held fewer picks than the reference
  channel. It truncated the reference-channel distance array to the *current*
  channel's pick count (`dists[: len(chan_groups)]`) instead of the reference
  channel's, so a channel could never match reference picks beyond its own pick
  count; with several such channels every correspondence column ended up
  incomplete and all fiducials were discarded (seen as
  `# fiducials after match and sort: [0, 0, 0, 0, 0]` on a 5-channel 3D
  multicolour aggregation, which then failed with "no localizations with finite
  coordinates to render"). It now truncates to the reference channel's pick
  count, keeping all corresponding fiducials.
- `render.plot_scene` now logs at WARNING ("Skipping locs plot: ...") instead
  of ERROR when a scene has no finite localizations to render. This is a
  handled, non-fatal case (empty fiducial set, mask excluding all locs), and
  the ERROR level caused the cluster-test summary — which flags any template
  with loguru ERROR/CRITICAL lines — to mark an otherwise-successful run as
  FAIL.
- Cluster-test SLURM scripts (`tools/cluster_tests/tiers1_3.sbatch`,
  `tier4.sbatch`, `summary.sbatch`) now `export PYTHONNOUSERSITE=1` after
  activating conda, so a `~/.local` user-site install cannot shadow the conda
  env on `sys.path`. Previously the test tier could silently validate a
  different `numba` / `numba-cuda` / CUDA runtime than the conda env it was
  meant to exercise; removing such a user-site install then surfaced as an
  import-time `libcudart.so` failure in `numba-cuda` that aborted collection.
  The GUI-generated workflow scripts already exported this via
  `assemble_slurm_commands`; the hand-written test jobs now match.
- Live monitor undercounted multi-rank aggregation runs (e.g. showed 40% for a
  fully finished 2-rank run). Both progress collectors —
  `progress.read_all_progress` (local) and `SlurmCommunicator.fetch_all_progress`
  (cluster, over SSH) — matched only `progress.json` and so dropped every worker
  rank's `progress.rankN.json`, leaving the multi-rank merge with just rank 0's
  share of the datasets. They now also collect `progress.rank*.json`, so the
  merged view (and overall %) reflects all ranks.

### Security

- Bumped two vulnerable pinned dependencies flagged by advisory data
  (Dependabot / pip-audit): `python-dotenv` 1.0.1 → 1.2.3 (PYSEC-2026-2270)
  and `pytest` 8.1.1 → 9.0.3 (PYSEC-2026-1845). Both verified against the full
  unit suite (green on the new pins). GitHub Actions were likewise moved to
  Node 24 majors (`actions/checkout@v5`, `actions/setup-python@v6`).

### Added

- `branch` Confluence reporting now posts each branch's full sub-module report
  to its own **child page** nested under the run page, and links to them from
  the branch section on the main page — keeping the run page compact instead of
  inlining every branch as a collapsible. The local HTML reporter keeps the
  single-file inline-collapsible layout (`ConfluenceReporter._render_branch_details`,
  overridden in `HTMLReporter`). The join/fan-in summary stays on the main page.
- Branch child pages now populate **live**: each sub-module's report is posted
  to its branch's child page the moment it finishes, so a running branch fills
  in during execution instead of only after the whole step completes. The
  `branch` module hands each finished sub-module to any reporter exposing
  `open_branch_page`/`report_branch_submodule` (the ConfluenceReporter; the
  workflow injects `autopicasso._branch_live_reporters`); the final `branch`
  report then just links the already-populated pages. Reporters without the
  hook (HTML) are unaffected and still report in one batch.
- `summarize_branches`: new `plot_type` option (`box` default, or `violin`) for
  the `replicates` mode; both overlay the individual per-branch points. Violin
  falls back to a box plot when a category has too few points / no spread for a
  KDE, so a single-replicate FOV never crashes the summary.

- `[gpu]` optional-dependencies extra (`pip install -e ".[gpu]"`) that installs
  `numba-cuda` (+ a matching `cuda-bindings`), the backend picasso's CUDA fits
  actually run on. Without it, numba's bundled `numba.cuda` is used, which
  segfaults at CUDA-context creation on CUDA-13 drivers — so a GPU run died with
  a native SIGSEGV instead of a clean error. README documents the symptom, the
  fix, and the `~/.local` user-site shadowing trap (batch jobs are immune via
  `PYTHONNOUSERSITE=1`; interactive shells and the local GUI are not). The extra
  now also pins `nvidia-cuda-runtime-cu12` so it is self-consistent: `numba-cuda`
  probes the CUDA runtime *at import* (`getLocalRuntimeVersion` → `dlopen`
  `libcudart.so.13/.12`), so on a node with no system CUDA runtime `from numba
  import cuda` — and hence `import picasso_workflow` / pytest collection — used
  to abort with `DynamicLibNotFoundError`, even for a CPU-only run. Shipping the
  runtime wheel guarantees `libcudart` is on the loader path; the CUDA-13 driver
  runs it via backward compatibility. Kept in the extra (not base deps) because
  the CUDA wheels are Linux x86_64/aarch64 only.

- `gaussian_mixture_cluster`: new `mode` option (`auto` / `astigmatism` /
  `spline`, GUI-selectable) forwarded to `g5m`. `auto` (default) infers the z
  model from the recorded fit method, so spline runs use `lpz` straight from
  the localizations and need no astigmatism calibration, while Gaussian runs
  are unchanged. Clarified that the `calibration` input is the astigmatism
  z-calibration, only used to derive `lpz` when it is absent (never for spline
  fits, which provide `lpz` directly). Pixel size is already read from the
  metadata by `g5m`, so no calibration is needed for spline 3D clustering.

### Added

- Run tab: two debug toggles for native-crash diagnosis on the cluster.
  **faulthandler** (on by default) exports `PYTHONFAULTHANDLER=1` so a
  segfault in a native fit/CRLB call prints a Python->C traceback instead of
  dying silently. **debug: CPU-only** (off) exports `CUDA_VISIBLE_DEVICES=""`
  to hide all GPUs, forcing picasso's CPU kernels — picasso runs the spline
  CRLB on the GPU whenever one is visible (even for the CPU `spline-mle` fit),
  so this isolates a GPU-side crash from the CPU path. `assemble_slurm_commands`
  gained `faulthandler=` / `cpu_only=` flags.

### Changed

- Aggregation runner distributes single-dataset workflows across SLURM ranks
  by **dynamic self-scheduling** instead of a static `i % size` split. Each
  rank races to claim the next dataset via an atomic `mkdir` on the shared
  result folder (claim dir scoped by SLURM job id, so stale claims from a
  crashed attempt never block a rerun) and advances only after finishing its
  current one — so a rank that draws light datasets immediately picks up the
  next unclaimed one, keeping every node busy even when the spot-heavy
  datasets cluster. Coordination stays entirely on the shared filesystem
  (no MPI); the completion-marker barrier and rank-0 gather were already
  assignment-agnostic and are unchanged. Single-task (off-cluster) runs skip
  claiming and run every dataset as before.

### Fixed

- Progress reporting: a module that fails while resolving its `$`-command
  parameters (e.g. `$get_prior_result` referencing a module absent from the
  workflow) now finalizes the run's progress as failed instead of leaving it
  stuck at `running`. The `parameter_command_executor.run` call was outside
  the per-module try/except, so such a failure escaped without
  `module_end`/`finish`, and the live monitor showed the dataset as still
  running long after the rank had moved on.
- Live-progress monitor merges the per-rank aggregation states in a multi-rank
  (SLURM) run. Each rank writes its own aggregation progress file and only
  advances the datasets it owns (round-robin), so the monitor previously
  showed only one rank's datasets; it now combines them, taking the
  most-advanced state per dataset.
- `find_similar`: empty pick set now saved with the localizations' numeric
  dtypes rather than a hardcoded Gaussian column list (`sx`/`sy`/`ellipticity`,
  object dtype) — same object-dtype-HDF5 crash as `find_gold`, for spline data.
- `identify` no longer records the live progress/abort callbacks in
  `self.info`. They were merged in via `new_info.update(identify_kwargs)`, but
  those objects hold a `threading.Lock` (through the ProgressManager), so a
  later `io.save_locs` → `save_info` → `yaml.dump` failed with
  `TypeError: cannot pickle '_thread.lock' object` (first hit at the
  `find_gold` save). Only the real identify parameters (filters, ROI, frame
  bounds) are recorded now. Affected any progress-tracked run that saves locs,
  not just spline.
- `find_gold`: when no gold is found, the empty gold file now saves instead of
  crashing. The empty set was built as `pd.DataFrame(columns=…)` (object-dtype
  columns), which `io.save_locs` → `to_records` → HDF5 rejects
  (`Object dtype has no native HDF5 equivalent`); it now preserves the
  localizations' numeric dtypes.
- `localize` locs-vs-frame plot no longer requires the Gaussian `sx`/`sy`
  width columns, which spline fits don't produce (they crashed with
  `KeyError: sx`). The second panel now shows `sx`/`sy` when present, else the
  spline axial position `z`, else is omitted — so the plot works for any
  fitting method.
- Live-progress tree no longer collapses on every refresh: the user's
  expand/collapse of the aggregation root and stage groups is captured
  (keyed by dataset slot) before the per-poll rebuild and reapplied after, so
  investigating a stage's details is not undone on the next 15 s refresh.
- SLURM logs are now reliably captured: the generated submission creates the
  `logs/` directory before submitting (SLURM opens `--output`/`--error` at
  launch and does not create their parent, so a missing dir silently dropped
  the job's stdout/stderr — where a traceback / OOM message lands), and the
  log filenames use `%j` (job id) instead of `%A` (array-master id).
- Live-progress monitor no longer shows a previous run's progress while a
  resubmitted job is still pending. The results folder accumulates one
  subfolder per run, so polling the tree returned every past run's
  `progress.json`; the monitor now scopes the states to the current SLURM job
  id (the run token woven into every `report_name`), so a pending resubmission
  shows PENDING with an empty tree rather than the last run's completed stages.
- Generated SLURM scripts now exit with the workflow's real status: the `srun`
  step's exit code is captured (`PW_RC=$?`) and the batch script ends with
  `exit ${PW_RC:-0}`. Previously the trailing `echo` made the batch script
  exit 0 even when the `srun` step was cancelled/killed (e.g. SIGTERM, MPI
  teardown), so SLURM misreported a dead run as `COMPLETED`.
- Live-progress monitor: a job SLURM reports `COMPLETED` while the tracked
  progress never reached 100% is now flagged amber as "COMPLETED but workflow
  unfinished (stopped at <module>)" instead of a misleading green COMPLETED.
- Live-progress box layout: only the module tree grows when the box is
  resized vertically; the job-state chip and the overall progress bar keep
  their natural height (fixed vertical size policy; the tree gets the stretch).

### Added

- `load_dataset_movie`: new optional `stage_to_local` flag (GUI checkbox, off
  by default) that copies the movie to node-local scratch (`$SLURM_TMPDIR` /
  `$TMPDIR`, auto-cleaned by SLURM) before loading, so the per-frame reads of
  identify/localize are local instead of over a slow/edgy shared filesystem —
  the fix for identify/localize crawling or hanging on large movies read over
  NFS. Split OME-TIFF/MMStack series and `.raw` sidecars are staged as a set;
  best-effort, falling back to the network path on any error.
- `localize` now logs an anchor line at the start of the fit (method, spot
  count, box, multiprocess) and at the end (localization count, elapsed time,
  spots/s), and wires picasso's spot-extraction progress
  (`cut_progress_callback`) in addition to the fit `progress_callback`. The
  extraction phase — which silently dominates a large movie on a slow
  filesystem — now reports forward motion too, so a slow localize is legible
  in the SLURM log instead of looking hung.
- `zfit` gained the same fail-fast GPU guard as `localize`: when `gpu=True`
  but `numba.cuda.is_available()` is False, it raises an actionable
  `AutoPicassoError` up front (pointing at the CUDA-toolkit / `module load
  cuda` fix or `gpu=False`) instead of aborting deep inside picasso.

### Fixed

- `identify` / `localize` now fall back to picasso's own defaults for unset
  optional arguments instead of forwarding the GUI's empty/minimum sentinels.
  Previously an unset field was passed through verbatim, so `''` roi /
  frame_bounds reached picasso as empty strings and, worse,
  `temporal_median_window: 1` (a no-op median) switched the temporal-median
  background filter *on* — forcing the slow filtered read path and making
  `identify` crawl on large movies. Now roi/frame_bounds are forwarded only
  when non-empty, the temporal-median filter only when its window is >= 2
  (stride only alongside it), the Gaussian pre-filter only for sigma > 0, an
  empty `fitting_method` resolves to the default, and non-positive `eps` /
  `max_it` become None (= picasso's per-method default). The corresponding GUI
  fields use 0 as the "off / use default" sentinel (`temporal_median_window`,
  `temporal_median_stride`, `max_it` minimum lowered from 1 to 0).

### Added

- **Progress tracking** for workflow runs, overall and per module. A new
  `picasso_workflow/progress.py` provides a `ProgressManager` emitter that the
  runners drive at module boundaries; it fans updates out to sinks — an atomic
  `progress.json` written into the run's result folder (the universal, cross-
  process source of truth) and a `[progress]` log line. `WorkflowRunner`
  records per-module status (`pending`/`running`/`done`/`failed`/`skipped`)
  and timing; `AggregationWorkflowRunner` tracks per-dataset state (rank 0
  owns `progress.json`, worker ranks write `progress.rank<N>.json`).
- **Intra-module progress**: the long picasso calls (`identify`, `localize`
  fit, `smlm_clusterer`, `undrift_rcc`, `undrift_aim`) now forward their
  frame/spot/segment counts through picasso's progress callbacks, converted to
  a 0..1 fraction via `PicassoProgressProxy`. Wiring is inert unless the runner
  attaches a callback, so behaviour (and unit tests) are unchanged when
  progress tracking is off.
- **Cooperative abort**: a run stops gracefully at the next module boundary
  (and inside long picasso calls, via `abort_callback`) when an `abort.flag`
  file appears in its result folder, complementing a hard `scancel`.
- **GUI live progress monitor** (Run tab): a SLURM-state chip, an overall
  progress bar and a per-module/per-dataset tree, refreshed every **15 s**
  (chosen because each SSH round-trip is slow). It fuses two sources —
  `squeue`/`sacct` for the job's liveness and terminal cause (exit code, peak
  memory on OOM) and the run's `progress.json` for which module and how far —
  so a killed job reads as e.g. "OUT_OF_MEMORY during module 3/8 localize"
  rather than a frozen bar. `SlurmCommunicator` gains `fetch_progress()` and
  `write_abort_flag()`; **Cancel Job** now requests a graceful abort before
  `scancel`.
- For **aggregation** runs the monitor now shows *all stages* as a labelled,
  collapsible tree — an `[Aggregation]` root (datasets N/M) with one
  `[single NN] <tag>` child per dataset (each expandable to its modules) and
  a final `[aggregation stage]` node — instead of one unlabelled single
  workflow. All stages are fetched in a single SSH round-trip
  (`SlurmCommunicator.fetch_all_progress` / `progress.read_all_progress`), and
  the overall bar blends per-dataset progress with the aggregation stage.
- The monitor can now **attach to a run started in a previous GUI session**:
  the poll derives its target from the Run-tab fields rather than only from a
  same-session submission. Enter the results folder (plus the job ID and
  cluster host for a cluster run, or leave the job ID blank to watch a local
  results folder) and click *Refresh now*. The SSH connection is built lazily
  and cached per host (shared with submission).
- **Local execution** (Run tab): *Start Workflow locally* now actually runs
  the generated `start_workflow.py` as a subprocess and drives the same
  monitor from the local `progress.json` (previously a stub).

- Run tab (SLURM): new **Partition** dropdown, populated per cluster from the
  new `SlurmPartitions` config section (editable, so an unlisted partition can
  be typed). The chosen partition is emitted as `#SBATCH --partition=…` in the
  generated SLURM script. GPU nodes usually live in a dedicated partition, so
  this is required for a `--gres=gpu` request (e.g. `spline-mle-gpu`) to
  schedule. `SlurmDefault` gains `partition` (preselected default) and `gpus`
  keys.
- `localize` module: fail-fast guard for GPU fitting. When a resolved
  `fitting_method` ends in `-gpu` but `numba.cuda.is_available()` is False
  (e.g. libNVVM / CUDA toolkit missing), the module now raises an actionable
  `AutoPicassoError` up front instead of aborting deep inside picasso after a
  long spot-extraction, and points at the CUDA-toolkit / `module load cuda`
  fix or dropping the `-gpu` suffix to fit on the CPU.
- SLURM job scripts now `module load` environment modules and export
  `PYTHONNOUSERSITE=1`. This makes GPU fitting (`spline-mle-gpu`) work on
  module-based HPC systems: a CUDA module provides libNVVM and sets
  `CUDA_HOME` so numba's `cuda.is_available()` is True, and disabling
  `~/.local` site-packages stops a stray user-site install from shadowing the
  conda env. The modules are editable on the Run tab in a new **Modules**
  field (space-separated), prefilled per cluster from
  `ClusterEnvironment.<host>.Modules` (e.g. `cuda/13.0`); a blank field loads
  nothing.

- `localize` module: new optional `fitting_method` parameter exposing the
  picasso 0.11 fitting models (`gausslq` (default), `gaussmle`, the
  `-rotated` / `-spherical` Gaussian variants, `spline` experimental-PSF
  fitting, and their `-gpu` counterparts). Spline fitting additionally
  accepts a `spline_calibration` (a dict or a path to a picasso spline
  calibration file) and yields z (3D) directly, and the fitter's `eps`
  (convergence) and `max_it` (iteration cap) are now exposable. The
  resolved fit method is recorded in the results and the Confluence report.
  These parameters (`fitting_method`, `spline_calibration`,
  `camera_calibration`, `eps`, `max_it`) are also selectable in the GUI's
  `localize` module form — `spline_calibration` is where the spline-PSF
  calibration file is entered.
- `identify` module: now uses the picasso 0.11 threaded `localize.identify`
  entry point and exposes its new background-suppression and scoping
  options — `temporal_median_window` / `temporal_median_stride` (temporal
  median filter), `gaussian_filter_sigma` (spatial Gaussian pre-filter),
  and one-or-more `roi` / `frame_bounds`. `identify_parallel` toggles
  multi-core detection. Unset options fall back to the picasso defaults
  (no filtering, whole movie), so existing workflows are unaffected. These
  options are also selectable in the GUI's `identify` module form.
- `zfit` module: new optional `fitting_method` (default `auto` — inferred
  from the `"Fit method"` the `localize` module recorded, so it need not be
  set to match by hand; override with `gausslq`/`gaussmle`), used by picasso
  0.11 to compute the axial localization precision. Also new `gpu` (fit z on
  a CUDA device) and `filter` (z-fit RMSD filter) parameters, all exposed in
  the GUI. Guards against `zfit.zfit` returning no localizations instead of
  crashing on the z histogram.
- GUI: parameter forms support conditional visibility via a `visible_if`
  spec key — a field is shown only while a controlling parameter holds one of
  the listed values. Used so the `localize` `spline_calibration` field
  appears only for the `spline` fitting methods. `_load_calibration` also
  tolerates an empty-string path (treats it as unset) so leaving an optional
  calibration field blank in the GUI no longer errors.
- `localize` module: new optional `camera_calibration` parameter (a dict or
  a path to a picasso camera calibration file) enabling the picasso 0.11
  per-pixel sCMOS noise model during fitting.
- New `register_channels` aggregation module: fits a higher-degree-of-freedom
  channel transform (affine / projective / polynomial) from fiducial-bead
  movies via `picasso.registration` and warps each channel's localizations
  into the reference frame. Complements the existing translation-only
  `align_channels`. (3D localization is available via the `spline` fitting
  method above and, for astigmatism, the existing `zfit` module.) Note: the
  transform math is unit-tested with identity transforms and mocks; real
  bead-data validation belongs to the integration tier.

- CI: a hosted unit-test workflow (`.github/workflows/unit-tests-hosted.yml`,
  `ubuntu-latest`) that installs the wheel-only base, pulls the Qt runtime libs
  and runs the unit tier headless (`QT_QPA_PLATFORM=offscreen`). Intended as the
  required merge gate alongside Lint, so PRs no longer depend on the self-hosted
  Windows/SLURM runners being online.
- Confluence error reports now identify the failing module by index and
  name in a heading, list the parameters it was called with, name the
  innermost picasso-workflow stack frame, and link the module result
  folder and the preceding module's results. Previously only the
  exception message and traceback were posted, so diagnosing a failure
  meant guessing which parameter value had caused it.
- Failed modules are recorded in `WorkflowRunner.yaml` with their
  index, parameters, exception type, message and traceback.
- Per-channel parameters: module parameters can differ between channels
  of an aggregation workflow via a `("$$map", "<column>", <default>)`
  command backed by a column in `single_dataset_tileparameters`. The
  GUI shows the resolved per-channel values beneath the parameter row
  and round-trips the dataset table through the generated script.

### Changed

- Bumped the picasso pin to `picassosr>=0.11.0` (final release; resolves
  from PyPI).
- Migrated the `localize` module's gauss fitting off the deprecated
  `picasso.gausslq` API (removed/deprecated in picasso 0.11: the
  `fit_spots_gpufit` / `locs_from_fits_gpufit` GPU helpers were deleted, and
  the whole module now warns and is slated for removal in picasso 1.0). It now
  calls the high-level `picasso.localize.fit`, selecting `gausslq-gpu` vs
  `gausslq` and single- vs multi-process from `gpufit_installed` and the
  `fit_parallel` parameter. The recorded "Fit method" now reflects the actual
  method used.
- The Zeiss `.czi` reader (`aicsimageio` + `aicspylibczi` + `fsspec`)
  moved from the base dependencies to an optional `formats` extra
  (`pip install "picasso_workflow[formats]"`). aicspylibczi has no
  aarch64 wheels and source-builds via a C++/cmake toolchain, and
  aicsimageio dragged an old imagecodecs that failed to build on the
  py3.10 arm64 container, so a bare `pip install -e .` now resolves
  entirely from wheels. The `convert_zeiss_movie` module raises a clear
  ImportError pointing at the extra when the reader is absent; no other
  workflow is affected.
- `estimate_density_from_neighbordists` now validates the
  `[min_dist, max_dist]` window per neighbour order and fails with a
  message naming the parameter and the surviving counts, e.g.
  `min_dist=50, max_dist=300 leaves 0 of 530 k=4 nearest-neighbour
  distances (observed range 338.3-2.264e+04)`.

  BEHAVIOUR CHANGE: runs in which some neighbour order had no distances
  inside the window previously fitted on the remaining orders and now
  raise instead. Workflows believed to be healthy may start failing;
  widen the window or reduce the number of neighbours fitted.
- Tracebacks are posted inside a Confluence code macro, so their line
  structure is preserved. They were previously HTML-escaped without a
  wrapper and reflowed into a single unreadable paragraph.
- CI now runs a `black --check` + `flake8` lint job on a GitHub-hosted
  runner (`.github/workflows/lint.yml`), so style regressions are caught
  in CI and not only by the local pre-commit hook. Linter versions are
  pinned to match `.pre-commit-config.yaml`.

### Fixed

- The new `register_channels` module was missing its GUI descriptor, so
  opening the GUI raised `TypeError: Can't instantiate abstract class
  ModuleDescriptor with abstract method register_channels`. Added the
  `ModuleDescriptor.register_channels` descriptor and a regression test
  asserting `ModuleDescriptor` implements every abstract module — the GUI
  test `window` fixture had been silently *skipping* this class of failure
  (it treats any `Window()` construction error as a skip).
- `picasso_outpost.convert_zeiss_file` was left half-refactored by the
  earlier "aicsimageio removal" change: it still constructed an unused
  `AICSImage` and referenced an undefined `data`, so it raised
  `NameError`/`F821` and failed both `flake8` (lint gate) and its unit test.
  It now reads the `.czi` natively via picasso's `io.load_czi`
  (`data = movie[:].squeeze()`) and the dead `aicsimageio` import was removed.
  (The now-unused `[formats]` optional dependency can be dropped as a
  follow-up.)
- Pinned `atlassian-python-api>=3.41,<5`. The previously unpinned dependency
  resolved to 5.0.x, whose Confluence-client restructure (Cloud/Server
  subclasses, `get_page_by_title` `space` → `space_key`, relocated
  `create_page` / `update_page` / `attach_file` / … methods) broke
  `ConfluenceInterface` with a `TypeError`. The pin restores the API the
  reporter targets; migrating to 5.x is a separate follow-up. The live
  Confluence tests (`Test_A_ConfluenceInterface`, `Test_C_ConfluenceReporter`)
  are now `@pytest.mark.integration` so a bare `pytest` (unit tier) no longer
  runs them even when a `TEST_CONFLUENCE_TOKEN` is configured — they run under
  `pytest -m integration`, and still skip when no token is set.
- `PathParser` (the cross-machine file-path converter used by `spinna_batch`
  via `util.convert_filepath_for_machine`) raised `KeyError: 'Drivepaths'` on
  any machine whose config has no `Drivepaths` section — i.e. a fresh install /
  CI / any non-lab machine (only `config_template.yaml` ships, not a populated
  `config.yaml`). It now defaults to an empty drive map, which `convert_path`
  already treats as "no known drive root -> return the path unchanged". This
  makes the unit tier hermetic (fixes `test_analyse.py::test_modules` and
  `test_spinna_batch_single_dataset` off the lab machines) and stops the module
  from hard-crashing when no drive mapping is configured.
- An exception other than `AutoPicassoError` escaped
  `WorkflowRunner.run()` before `save()`, so the failing module left
  no trace in `WorkflowRunner.yaml`.
- A module raising `AutoPicassoError` on the first iteration of
  `run()` raised `UnboundLocalError` on `success`, masking the
  real error.
- `call_module` re-raised a `copy.copy()` of the exception, which
  drops `__traceback__`; the propagated error stopped at the re-raise
  rather than pointing at the code that failed.
- `fit_csr` used truthiness to detect optional parameters, so
  `min_dist=0`, `max_dist=0` and `bkg_fraction=0` were silently
  replaced by defaults.
- `nndistribution_from_csr` raised "zero-size array to reduction
  operation maximum" on an empty distance array instead of returning an
  empty result.
- The GUI's "Remove Dataset" button did nothing, silently, when a
  channel was selected, and its buttons were ordered inconsistently.
- Commands could not be assigned to nested (dict) sub-parameters: the
  `cmd` dialog raised `KeyError` on accept, and a nested command
  value was discarded when the workflow was reloaded.
