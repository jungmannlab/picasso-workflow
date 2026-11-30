"""The workflow-template dropdown reloads on every user pick.

Regression: it must reload the selected template even when the user re-picks
the item already shown (e.g. after loading a results folder replaced the
workflow). That requires wiring to ``textActivated`` -- ``currentTextChanged``
is a silent no-op when the combo text does not change.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

from PyQt6 import QtWidgets  # noqa: E402

from picasso_workflow import CONFIG, gui  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_template_reloads_on_every_user_pick(qapp, monkeypatch):
    try:
        win = gui.Window()
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Could not construct GUI window: {e}")
    try:
        calls = []
        monkeypatch.setitem(CONFIG, "Templates", {"T": "/tmp/pw-template"})
        monkeypatch.setattr(
            win, "_load_yaml_file_list", lambda f: calls.append(("files", f))
        )
        monkeypatch.setattr(
            win, "_load_workflow_definition", lambda f: calls.append(("wf", f))
        )
        monkeypatch.setattr(
            win, "_log_workflow_config_event", lambda *a, **k: None
        )
        win._refresh_template_combo()  # pick up the new Templates entry

        # Simulate the user activating the SAME template twice -- the second
        # pick is exactly what currentTextChanged would have dropped.
        combo = win.workflow_template_combo
        combo.textActivated.emit("T")
        combo.textActivated.emit("T")

        wf_calls = [c for c in calls if c[0] == "wf"]
        assert wf_calls == [("wf", "/tmp/pw-template")] * 2
    finally:
        win.close()
