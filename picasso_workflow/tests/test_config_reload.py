#!/usr/bin/env python
"""Tests for picasso_workflow.reload_config (live config reload)."""

import copy
import tempfile
from pathlib import Path

import pytest

import picasso_workflow
from picasso_workflow import CONFIG, _load_layer, reload_config


@pytest.fixture()
def restore_config():
    """Snapshot and restore the process-global CONFIG around a test."""
    snapshot = copy.deepcopy(CONFIG)
    yield
    CONFIG.clear()
    CONFIG.update(snapshot)


def test_reload_config_mutates_in_place(monkeypatch, restore_config):
    before = CONFIG  # hold the reference the GUI imported
    monkeypatch.setattr(
        picasso_workflow,
        "load_config",
        lambda: {"Templates": {"X": "/x"}, "New": 1},
    )
    out = reload_config()
    # same object -> modules that imported CONFIG by reference see the change
    assert out is CONFIG
    assert CONFIG is before
    assert CONFIG["New"] == 1
    assert list(CONFIG["Templates"]) == ["X"]


def test_reload_config_drops_removed_keys(monkeypatch, restore_config):
    CONFIG["StaleKey"] = "gone-after-reload"
    monkeypatch.setattr(
        picasso_workflow, "load_config", lambda: {"Templates": {}}
    )
    reload_config()
    assert "StaleKey" not in CONFIG


def test_load_config_skips_template_when_user_config_present(
    monkeypatch, tmp_path
):
    # The placeholder template is a fallback only: with NO bundled config.yaml
    # but a real per-user config present, its placeholder keys must NOT leak
    # into the merged config.
    import yaml

    user_dir = tmp_path / "user"
    user_dir.mkdir()
    (user_dir / "config.yaml").write_text(
        yaml.safe_dump({"Confluence": {"URL": "mine"}})
    )
    monkeypatch.setattr(picasso_workflow, "_user_config_dir", lambda: user_dir)
    monkeypatch.setattr(
        picasso_workflow,
        "_site_config_path",
        lambda: tmp_path / "no-site.yaml",
    )
    # No bundled config.yaml -> the template-skip branch applies.
    monkeypatch.setattr(
        picasso_workflow,
        "_bundled_config_path",
        lambda: tmp_path / "none.yaml",
    )
    cfg = picasso_workflow.load_config()
    assert cfg == {"Confluence": {"URL": "mine"}}  # no template keys leaked
    tmpl = [
        s
        for s in picasso_workflow.DIAGNOSTICS["config_sources"]
        if s[0] == "bundled-template"
    ]
    assert tmpl and tmpl[0][2] is False  # template not loaded


def test_load_config_bundled_config_yaml_always_loads(monkeypatch, tmp_path):
    # The real bundled config.yaml (dev-checkout base config) is ALWAYS loaded,
    # even when a per-user config exists -- so e.g. its Templates survive.
    import yaml

    bundled = tmp_path / "bundled.yaml"
    bundled.write_text(
        yaml.safe_dump({"Templates": {"T": "/p"}, "Confluence": {"URL": "a"}})
    )
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    (user_dir / "config.yaml").write_text(
        yaml.safe_dump({"Confluence": {"URL": "mine"}})
    )
    monkeypatch.setattr(
        picasso_workflow, "_bundled_config_path", lambda: bundled
    )
    monkeypatch.setattr(picasso_workflow, "_user_config_dir", lambda: user_dir)
    monkeypatch.setattr(
        picasso_workflow,
        "_site_config_path",
        lambda: tmp_path / "no-site.yaml",
    )
    cfg = picasso_workflow.load_config()
    assert cfg["Templates"] == {"T": "/p"}  # survived the per-user layer
    assert cfg["Confluence"]["URL"] == "mine"  # per-user override wins


def test_load_config_uses_template_when_no_config_anywhere(
    monkeypatch, tmp_path
):
    # With no bundled config.yaml and no site/per-user config, the placeholder
    # template is loaded so get-started defaults exist.
    monkeypatch.setattr(
        picasso_workflow,
        "_bundled_config_path",
        lambda: tmp_path / "none.yaml",
    )
    monkeypatch.setattr(
        picasso_workflow, "_user_config_dir", lambda: tmp_path / "nouser"
    )
    monkeypatch.setattr(
        picasso_workflow, "_site_config_path", lambda: tmp_path / "nosite.yaml"
    )
    cfg = picasso_workflow.load_config()
    assert "Confluence" in cfg and "SlurmDefault" in cfg


def test_load_layer_degrades_instead_of_crashing():
    # A hand-edited config.yaml with a typo must not crash import/load_config;
    # _load_layer returns None (the layer is skipped) for bad/odd files.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        malformed = base / "bad.yaml"
        malformed.write_text("a: [unclosed\n")
        assert _load_layer(malformed) is None  # YAMLError -> skipped

        not_a_mapping = base / "list.yaml"
        not_a_mapping.write_text("- a\n- b\n")
        assert _load_layer(not_a_mapping) is None  # non-dict -> skipped

        assert _load_layer(base / "missing.yaml") is None  # absent -> skipped

        good = base / "ok.yaml"
        good.write_text("Templates:\n  X: /p\n")
        assert _load_layer(good) == {"Templates": {"X": "/p"}}
