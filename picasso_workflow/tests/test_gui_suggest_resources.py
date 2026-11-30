"""The Run-tab "Suggest resources" button estimates memory / nodes / GPUs from
the loaded workflow + its input localization files and prefills the fields."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

from PyQt6 import QtWidgets  # noqa: E402

from picasso_workflow import gui  # noqa: E402
from picasso_workflow import manual_to_workflow as mtw  # noqa: E402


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


def test_suggest_resources_prefills_aggregation(window, monkeypatch):
    # metadata reads stubbed: 5.2M locs/channel, FOV irrelevant here
    monkeypatch.setattr(mtw, "_count_locs", lambda p: 5_200_000)
    monkeypatch.setattr(mtw, "_fov_px", lambda p: 0)
    # low config default so the estimate (not the floor) shows through
    monkeypatch.setitem(gui.CONFIG["SlurmDefault"], "memory", "4GB")
    monkeypatch.setitem(gui.CONFIG["SlurmDefault"], "nodes", 2)
    monkeypatch.setitem(gui.CONFIG["SlurmDefault"], "gpus", 0)

    window.workflow_type.setCurrentIndex(1)  # Aggregation
    window.tree_data = {
        "datasets": ["ds"],
        "channels": ["c0", "c1", "c2"],
        "file_paths": {"ds": {"c0": "a.hdf5", "c1": "b.hdf5", "c2": "c.hdf5"}},
    }
    window.single_workflow_modules[:] = [
        ("load_dataset_localizations", {}),
        ("find_similar", {}),
        ("undrift_from_picked", {}),
    ]
    window.aggregation_workflow_modules[:] = [
        ("load_datasets_to_aggregate", {}),
        ("align_channels", {}),
    ]
    captured = {}
    monkeypatch.setattr(
        window,
        "_update_message_box",
        lambda title, html, warning=False: captured.update(title=title),
    )

    window._suggest_cluster_resources()

    # aggregation node loads 3 x 5.2M = 15.6M -> 24 GB; 3 nodes; no GPU
    assert window.cluster_memory_edit.text() == "24GB"
    assert window.cluster_nodes_spin.value() == 3
    assert window.cluster_gpus_spin.value() == 0
    assert captured["title"] == "Suggested resources"


def test_suggest_resources_requests_gpu_when_localizing(window, monkeypatch):
    monkeypatch.setattr(mtw, "_count_locs", lambda p: 0)  # movies -> no count
    monkeypatch.setattr(mtw, "_fov_px", lambda p: 0)
    monkeypatch.setitem(gui.CONFIG["SlurmDefault"], "gpus", 0)
    monkeypatch.setitem(gui.CONFIG["SlurmDefault"], "nodes", 1)
    monkeypatch.setattr(
        window, "_dataset_movie_paths", lambda: ["mov.ome.tif"]
    )

    window.workflow_type.setCurrentIndex(0)  # Single Workflow
    window.single_workflow_modules[:] = [
        ("load_dataset_movie", {}),
        ("localize", {}),
    ]
    monkeypatch.setattr(window, "_update_message_box", lambda *a, **k: None)
    window._suggest_cluster_resources()
    assert window.cluster_gpus_spin.value() == 1  # re-localization -> GPU
    assert window.cluster_nodes_spin.value() == 1  # single-dataset
