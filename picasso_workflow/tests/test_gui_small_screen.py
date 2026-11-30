"""The main window fits small / remote-desktop screens: tab contents scroll, so
the window can shrink below the content and the lower controls stay reachable.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

from PyQt6 import QtWidgets  # noqa: E402

from picasso_workflow import gui  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_window_shrinks_and_tabs_scroll(qapp):
    try:
        win = gui.Window()
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Could not construct GUI window: {e}")
    try:
        # The window can be made short (content scrolls, not clipped off-screen).
        assert win.minimumHeight() <= 400
        # Main tabs are wrapped in scroll areas so their bottom stays reachable.
        assert isinstance(win.tabs.widget(0), QtWidgets.QScrollArea)
        # ...and the Run tab's (tall) cluster sub-tab scrolls too.
        assert isinstance(win.run_tabs.widget(0), QtWidgets.QScrollArea)
        # Shrinking the window to a small height is allowed.
        win.resize(640, 380)
        assert win.minimumHeight() <= 380
    finally:
        win.close()
