"""Engine-level enforcement of the AllowLocalExecution site policy.

The policy must hold beyond the GUI: re-running the persisted start_workflow.py
(or calling the runner API) on a managed machine is refused, while cluster runs
(inside the Apptainer container) are exempt.
"""

import pytest

import picasso_workflow
import picasso_workflow.module_runtime as mr
from picasso_workflow.workflow import (
    WorkflowError,
    _enforce_local_execution_policy,
)


def test_policy_blocks_local_run_when_disabled(monkeypatch):
    monkeypatch.setattr(
        picasso_workflow, "allow_local_execution", lambda: False
    )
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: False)
    with pytest.raises(WorkflowError, match="disabled by the site-wide"):
        _enforce_local_execution_policy()


def test_policy_exempts_container_runs(monkeypatch):
    # a cluster run is inside Apptainer -> allowed even if the policy is off
    monkeypatch.setattr(
        picasso_workflow, "allow_local_execution", lambda: False
    )
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: True)
    _enforce_local_execution_policy()  # must not raise


def test_policy_allows_when_enabled(monkeypatch):
    monkeypatch.setattr(
        picasso_workflow, "allow_local_execution", lambda: True
    )
    monkeypatch.setattr(mr, "_running_in_apptainer", lambda: False)
    _enforce_local_execution_policy()  # must not raise
