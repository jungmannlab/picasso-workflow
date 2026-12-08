#!/usr/bin/env python
"""GUI tests for the module palette UX:

1. the module combobox is searchable (type any substring to filter), and
2. a module is auto-added on the first parameter change while composing it, so
   a forgotten "Add module" click does not lose the edit (and not a second time
   on a later change).

Skips where a Qt GUI cannot be constructed.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

from PyQt6 import QtWidgets  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402

from picasso_workflow import gui  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    try:
        win = gui.Window()
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Could not construct GUI window: {e}")
    yield win
    win.close()


# --- searchable combobox ------------------------------------------------- #


def test_module_combobox_is_searchable_substring(window):
    combo = window.module_combobox
    assert combo.isEditable()
    assert combo.insertPolicy() == QtWidgets.QComboBox.InsertPolicy.NoInsert
    comp = combo.completer()
    assert comp is not None
    assert comp.filterMode() == Qt.MatchFlag.MatchContains
    assert comp.caseSensitivity() == Qt.CaseSensitivity.CaseInsensitive


def test_on_module_changed_ignores_partial_search_text(window):
    win = window
    # Pretend we are editing an existing item.
    win.editing_workflow_index = 5
    win.editing_workflow_tab = 0
    # Partial text typed while searching is not a real item -> guarded out,
    # so it must NOT reset the editing state (which a real pick would).
    win.on_module_changed("gol")
    assert win.editing_workflow_index == 5


# --- auto-add on first parameter change ---------------------------------- #


def _compose(win, module_name):
    """Select ``module_name`` in the palette (add mode) via the real signal.

    The module-building group is disabled until a run is configured; enable it
    so the Add button's effective state reflects parameter validation.
    """
    win.workflow_tabs.setCurrentIndex(0)  # single-dataset tab
    win.add_module_button.parentWidget().setEnabled(True)
    win.module_combobox.setCurrentText(module_name)  # fires on_module_changed
    win._validate_parameters()


def test_autoadd_on_first_param_change(window):
    win = window
    # analysis_documentation has no required params -> the form is valid and
    # the Add button is enabled as soon as it is selected.
    _compose(win, "analysis_documentation")
    assert not win._editing_existing_module()
    assert win.add_module_button.isEnabled()
    n0 = len(win.single_workflow_modules)

    # First parameter change -> the module is auto-added.
    win._on_parameter_changed()
    assert len(win.single_workflow_modules) == n0 + 1
    assert win.single_workflow_modules[-1][0] == "analysis_documentation"
    # ... and we are now editing the just-added module.
    assert win._editing_existing_module()

    # A second change must NOT add it again.
    win._on_parameter_changed()
    assert len(win.single_workflow_modules) == n0 + 1


def test_no_autoadd_during_population(window):
    win = window
    _compose(win, "analysis_documentation")
    n0 = len(win.single_workflow_modules)
    # Simulate the programmatic population window: a change fired now is from
    # value-setting, not the user, and must not auto-add.
    win._loading_parameters = True
    win._on_parameter_changed()
    win._loading_parameters = False
    assert len(win.single_workflow_modules) == n0


def test_no_autoadd_without_module_selected(window):
    win = window
    win.workflow_tabs.setCurrentIndex(0)
    win.add_module_button.parentWidget().setEnabled(True)
    win.module_combobox.setCurrentText("Select module")
    n0 = len(win.single_workflow_modules)
    win._on_parameter_changed()
    assert len(win.single_workflow_modules) == n0
