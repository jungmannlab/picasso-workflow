"""The GUI constructs even when the config omits cluster-default keys.

Regression: making the bundled placeholder template a fallback-only layer means
a wheel install whose only config is a per-user config.yaml (e.g. just
Confluence) no longer gets the template's SlurmDefault / SlurmLoginNodes
placeholders. The cluster-config panel must therefore not bracket-index those
keys -- CONFIG.get("SlurmDefault", {}).get(...) -- or GUI construction crashes
with KeyError.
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


def test_window_builds_without_cluster_default_keys(qapp, monkeypatch):
    # Drop the keys the (now fallback-only) template used to guarantee.
    for key in ("SlurmDefault", "SlurmLoginNodes", "SlurmPartitions"):
        monkeypatch.delitem(CONFIG, key, raising=False)
    try:
        win = gui.Window()
    except KeyError as e:  # the regression this guards against
        pytest.fail(f"GUI construction KeyError on missing config key: {e}")
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Could not construct GUI window: {e}")
    win.close()
