"""The Apptainer bind-mount hint: a cluster FileNotFoundError on an un-bound
mount should produce a loud, actionable log line instead of a cryptic error."""

import io

from loguru import logger

import picasso_workflow.module_runtime as mr


def _capture(fn, *args):
    buf = io.StringIO()
    sink = logger.add(buf, level="ERROR", format="{message}")
    try:
        fn(*args)
    finally:
        logger.remove(sink)
    return buf.getvalue()


def test_hint_fires_in_container_for_absolute_path(monkeypatch):
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: True)
    exc = FileNotFoundError(
        2, "No such file or directory", "/fs/mpib/pool-miblab5/x.yaml"
    )
    out = _capture(mr.warn_if_apptainer_bind_missing, exc)
    assert "APPTAINER BIND MOUNT" in out
    assert "/fs/mpib/pool-miblab5/x.yaml" in out  # names the exact path
    assert "bind_paths" in out  # and the fix


def test_hint_silent_outside_container(monkeypatch):
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: False)
    exc = FileNotFoundError(2, "No such file", "/fs/x.yaml")
    assert _capture(mr.warn_if_apptainer_bind_missing, exc) == ""


def test_hint_silent_for_relative_path(monkeypatch):
    # a relative-path FileNotFoundError is a real missing output, not a bind
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: True)
    exc = FileNotFoundError(2, "No such file", "locs.hdf5")
    assert _capture(mr.warn_if_apptainer_bind_missing, exc) == ""


def test_hint_silent_for_non_oserror(monkeypatch):
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: True)
    assert _capture(mr.warn_if_apptainer_bind_missing, ValueError("x")) == ""


def test_running_in_apptainer_reads_env(monkeypatch):
    monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
    monkeypatch.setattr(mr.os.path, "exists", lambda p: False)
    assert mr._running_in_apptainer() is False
    monkeypatch.setenv("APPTAINER_CONTAINER", "/sw/picasso-workflow/img.sif")
    assert mr._running_in_apptainer() is True
