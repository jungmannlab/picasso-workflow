#!/usr/bin/env python
"""Runtime plumbing shared by all module collections.

Holds :func:`module_decorator`, which wraps every analysis module of
:class:`~picasso_workflow.analyse.AutoPicasso` and of the picasso-set
mixins (:mod:`picasso_workflow.picasso_set`). It lives in its own module
so the mixin files can import it at class-definition time without
importing :mod:`picasso_workflow.analyse` (which imports the mixins).

Author: Heinrich Grabmayr
Initial date: October 5, 2026
"""

from __future__ import annotations

import os
from datetime import datetime

import matplotlib.pyplot as plt
from loguru import logger


def _running_in_apptainer() -> bool:
    """True when this process is inside an Apptainer/Singularity container.

    Apptainer exports ``APPTAINER_CONTAINER`` (``SINGULARITY_CONTAINER`` on
    older runtimes) and lays down ``/.singularity.d`` inside the image.
    """
    return bool(
        os.environ.get("APPTAINER_CONTAINER")
        or os.environ.get("SINGULARITY_CONTAINER")
        or os.path.exists("/.singularity.d")
    )


def warn_if_apptainer_bind_missing(exc: BaseException) -> None:
    """Log a loud, actionable hint when a container run can't reach a path.

    A cluster run executes inside an Apptainer image that only sees host paths
    explicitly ``--bind``-ed (``ClusterApptainer.bind_paths`` in config.yaml,
    plus the results folder and input-file dirs the GUI auto-binds). A file on
    an un-bound mount surfaces as a bare ``FileNotFoundError`` deep inside a
    module -- cryptic unless you already know it's about bind mounts. When we
    detect we're inside a container and the failure is a missing absolute path,
    say so explicitly so the (SLURM) error log points straight at the cause.

    Best-effort: only fires for an ``OSError`` carrying an absolute ``filename``
    while containerized; never raises and never masks the real error (the
    caller re-raises it unchanged).
    """
    filename = getattr(exc, "filename", None)
    if (
        not isinstance(exc, OSError)
        or not filename
        or not os.path.isabs(str(filename))
        or not _running_in_apptainer()
    ):
        return
    logger.error(
        "APPTAINER BIND MOUNT: '{}' is not reachable inside the container -- "
        "its mount is almost certainly not bind-mounted. Add its root to "
        "ClusterApptainer.bind_paths in config.yaml and resubmit. (The results "
        "folder and input-file directories are auto-bound; a path from e.g. "
        "PicassoParameters.config is not.)",
        filename,
    )


def module_decorator(method):
    """Wrap a module to manage its result folder and timing.

    Creates the module's result directory, seeds the ``results`` dict with
    ``folder`` and ``start time``, runs the module, then fills in ``success``
    (saving locs if requested), ``end time`` and ``duration``, and closes open
    figures.

    Parameters
    ----------
    method : callable
        The module method to wrap.

    Returns
    -------
    callable
        The wrapped method.
    """

    def module_wrapper(
        self, i, parameters, calling_module_dir=None, suffix=""
    ):
        # create the results direcotry
        # method_name = get_caller_name(2)
        method_name = method.__name__

        if calling_module_dir is None:
            module_result_dir = os.path.join(
                self.results_folder, f"{i:02d}_" + method_name + suffix
            )
        else:
            module_result_dir = os.path.join(
                calling_module_dir, f"{i:02d}_" + method_name + suffix
            )
        os.makedirs(module_result_dir, exist_ok=True)

        results = {
            "folder": os.path.normpath(module_result_dir),
            "start time": datetime.now().strftime("%y-%m-%d %H:%M:%S"),
        }

        # call the module. On failure, hand the partial results (folder and
        # start time) to the error reporter: they are built here and would
        # otherwise die with the stack frame, and the folder cannot be
        # reconstructed by the caller, which does not see suffix /
        # calling_module_dir.
        try:
            parameters, results = method(self, i, parameters, results)
        except BaseException as exc:
            exc._pwf_partial_results = results
            # A FileNotFoundError on the cluster is most often an un-bound
            # Apptainer mount -- make that obvious in the log before re-raising.
            warn_if_apptainer_bind_missing(exc)
            # Persist whatever locs the module held when it failed, so the
            # last data state can be inspected while debugging without
            # re-running the workflow. Best-effort: never mask the real error.
            self._save_state_on_error(results["folder"])
            raise

        # post-actions
        # modules only need to specifically set an error.
        if results.get("success") is None:
            results["success"] = True
            # save locs if desired, recording a restore point ("checkpoint")
            # for resumed runs. A module that already saved its locs and
            # recorded them as a checkpoint (e.g. the picasso-set modules,
            # save_single_dataset) is not saved again.
            if parameters.get("save_locs") is True or self.analysis_config.get(
                "always_save"
            ):
                self.save_locs_checkpoint(results)
        results["end time"] = datetime.now().strftime("%y-%m-%d %H:%M:%S")
        td = datetime.strptime(
            results["end time"], "%y-%m-%d %H:%M:%S"
        ) - datetime.strptime(results["start time"], "%y-%m-%d %H:%M:%S")
        results["duration"] = td.total_seconds()
        # logger.debug(f"RESULTS: {results}")

        # close all figures potentially still open
        plt.close("all")
        return parameters, results

    return module_wrapper
