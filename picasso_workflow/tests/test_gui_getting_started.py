#!/usr/bin/env python
"""Tests for the first-run "Getting started" onboarding dialog."""

import os
import pathlib
import tempfile
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

import yaml  # noqa: E402
from PyQt6 import QtWidgets  # noqa: E402

from picasso_workflow.gui import GettingStartedDialog  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture()
def fake_home():
    with tempfile.TemporaryDirectory() as d:
        home = pathlib.Path(d)
        with mock.patch.object(
            pathlib.Path, "home", classmethod(lambda cls: home)
        ):
            yield home


def test_paths_live_under_the_user_config_dir(qapp, fake_home):
    cfg = GettingStartedDialog.user_config_path()
    marker = GettingStartedDialog.marker_path()
    assert cfg == fake_home / ".config" / "picasso_workflow" / "config.yaml"
    assert marker.parent == cfg.parent


def test_open_user_config_seeds_from_template(qapp, fake_home):
    cfg = GettingStartedDialog.user_config_path()
    assert not cfg.exists()
    GettingStartedDialog.open_user_config(None)
    assert cfg.exists()
    # the seeded file is the bundled template, which carries Templates
    data = yaml.safe_load(cfg.read_text())
    assert "Templates" in data


def test_open_user_config_does_not_clobber_existing(qapp, fake_home):
    cfg = GettingStartedDialog.user_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("Templates:\n  Mine: /my/path\n")
    GettingStartedDialog.open_user_config(None)
    # unchanged -- existing user config must not be overwritten
    assert yaml.safe_load(cfg.read_text()) == {
        "Templates": {"Mine": "/my/path"}
    }


def test_open_site_config_seeds_fully_commented_template(
    qapp, fake_home, monkeypatch
):
    import picasso_workflow
    from PyQt6 import QtGui

    site = fake_home / "ProgramData" / "picasso_workflow" / "config.yaml"
    monkeypatch.setattr(picasso_workflow, "_site_config_path", lambda: site)
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", lambda url: True)
    assert not site.exists()
    GettingStartedDialog.open_site_config(None)
    assert site.exists()  # created outside any install folder -> survives
    text = site.read_text()
    # fully commented: a fresh site file contributes NOTHING (no placeholder
    # spiking) until the admin uncomments real shared values.
    assert yaml.safe_load(text) is None
    assert "# Confluence:" in text  # template keys present, as a reference
    assert "SURVIVES app updates" in text


def test_open_site_config_does_not_clobber_existing(
    qapp, fake_home, monkeypatch
):
    import picasso_workflow
    from PyQt6 import QtGui

    site = fake_home / "ProgramData" / "picasso_workflow" / "config.yaml"
    site.parent.mkdir(parents=True, exist_ok=True)
    site.write_text("Confluence:\n  URL: https://shared/wiki\n")
    monkeypatch.setattr(picasso_workflow, "_site_config_path", lambda: site)
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", lambda url: True)
    GettingStartedDialog.open_site_config(None)
    assert yaml.safe_load(site.read_text()) == {
        "Confluence": {"URL": "https://shared/wiki"}
    }


def test_open_site_config_permission_denied_shows_instructions(
    qapp, fake_home, monkeypatch
):
    import picasso_workflow
    from PyQt6 import QtWidgets as _W

    site = fake_home / "ProgramData" / "picasso_workflow" / "config.yaml"
    monkeypatch.setattr(picasso_workflow, "_site_config_path", lambda: site)

    def _deny(self, *a, **k):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(pathlib.Path, "mkdir", _deny)
    shown = {}
    monkeypatch.setattr(
        _W.QMessageBox,
        "information",
        lambda *a, **k: shown.setdefault("args", a),
    )
    GettingStartedDialog.open_site_config(None)  # must not raise
    assert "args" in shown  # the admin-rights instructions were shown
    assert str(site) in shown["args"][2]  # the exact path is in the message


def test_open_site_config_openurl_false_shows_path(
    qapp, fake_home, monkeypatch
):
    import picasso_workflow
    from PyQt6 import QtGui
    from PyQt6 import QtWidgets as _W

    site = fake_home / "ProgramData" / "picasso_workflow" / "config.yaml"
    monkeypatch.setattr(picasso_workflow, "_site_config_path", lambda: site)
    # No associated editor for .yaml -> openUrl returns False.
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", lambda url: False)
    shown = {}
    monkeypatch.setattr(
        _W.QMessageBox,
        "information",
        lambda *a, **k: shown.setdefault("args", a),
    )
    GettingStartedDialog.open_site_config(None)
    assert site.exists()  # still seeded
    assert "args" in shown  # path shown instead of a silent no-op
    assert str(site) in shown["args"][2]


def test_open_site_config_cleans_partial_file_on_write_failure(
    qapp, fake_home, monkeypatch
):
    import picasso_workflow
    from PyQt6 import QtGui
    from PyQt6 import QtWidgets as _W

    site = fake_home / "ProgramData" / "picasso_workflow" / "config.yaml"
    monkeypatch.setattr(picasso_workflow, "_site_config_path", lambda: site)
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", lambda url: True)

    def _partial_then_fail(self, data, *a, **k):
        # leave a partial file, then fail with a NON-OSError
        pathlib.Path.write_bytes(self, b"Confluence:\n  URL: x\n")
        raise ValueError("boom")

    monkeypatch.setattr(pathlib.Path, "write_text", _partial_then_fail)
    warned = {}
    monkeypatch.setattr(
        _W.QMessageBox,
        "warning",
        lambda *a, **k: warned.setdefault("args", a),
    )
    GettingStartedDialog.open_site_config(None)  # must not raise
    assert "args" in warned  # a plain error, not a crash
    assert not site.exists()  # partial file removed -> no bogus site layer


def test_accept_writes_marker_when_checkbox_checked(qapp, fake_home):
    d = GettingStartedDialog()
    assert d.dont_show.isChecked()  # default: show once
    assert not GettingStartedDialog.marker_path().exists()
    d.accept()
    assert GettingStartedDialog.marker_path().exists()


def test_accept_keeps_showing_when_unchecked(qapp, fake_home):
    d = GettingStartedDialog()
    d.dont_show.setChecked(False)
    d.accept()
    assert not GettingStartedDialog.marker_path().exists()


def test_save_confluence_token_persists_and_sets_env(
    qapp, fake_home, monkeypatch
):
    monkeypatch.delenv("CONFLUENCE_TOKEN", raising=False)
    monkeypatch.delenv("CONFLUENCE_BEARER", raising=False)
    ok, _ = GettingStartedDialog.save_confluence_token("secret-xyz")
    assert ok
    env = GettingStartedDialog.env_path()
    assert env == fake_home / ".config" / "picasso_workflow" / ".env"
    # persisted for next launch, and set in the current process
    assert "CONFLUENCE_TOKEN" in env.read_text()
    assert os.environ["CONFLUENCE_TOKEN"] == "secret-xyz"
    # tightened permissions on POSIX
    if os.name == "posix":
        assert (env.stat().st_mode & 0o777) == 0o600


def test_save_token_seeds_commented_template_for_new_env(
    qapp, fake_home, monkeypatch
):
    monkeypatch.delenv("CONFLUENCE_TOKEN", raising=False)
    monkeypatch.delenv("CONFLUENCE_BEARER", raising=False)
    env = GettingStartedDialog.env_path()
    assert not env.exists()
    ok, _ = GettingStartedDialog.save_confluence_token("secret-xyz")
    assert ok
    text = env.read_text()
    # the live token is filled in place...
    assert os.environ["CONFLUENCE_TOKEN"] == "secret-xyz"
    assert "secret-xyz" in text
    # ...and the other recognised variables are present but commented out, so
    # the user can discover and uncomment them.
    for commented in (
        "# CONFLUENCE_URL=",
        "# PAINT_REGISTRY_TOKEN=",
    ):
        assert commented in text
    # the pytest-only Confluence target (TEST_*) is not advertised to the
    # typical user -- those vars are for the test suite, set via the shell.
    assert "TEST_CONFLUENCE" not in text
    # only variables the package actually reads are advertised: DRIVEPATHS is
    # sourced from config.yaml (CONFIG["Drivepaths"]), never the environment.
    assert "DRIVEPATHS" not in text


def test_save_token_does_not_clobber_existing_env(
    qapp, fake_home, monkeypatch
):
    monkeypatch.delenv("CONFLUENCE_TOKEN", raising=False)
    env = GettingStartedDialog.env_path()
    env.parent.mkdir(parents=True, exist_ok=True)
    env.write_text("# my notes\nCONFLUENCE_URL=https://mine/wiki\n")
    ok, _ = GettingStartedDialog.save_confluence_token("tok2")
    assert ok
    text = env.read_text()
    # existing content preserved; template is NOT re-seeded over it
    assert "# my notes" in text
    assert "https://mine/wiki" in text
    assert "# PAINT_REGISTRY_TOKEN=" not in text
    assert os.environ["CONFLUENCE_TOKEN"] == "tok2"


def test_token_status_reflects_environment(qapp, fake_home, monkeypatch):
    monkeypatch.setenv("CONFLUENCE_TOKEN", "present")
    d = GettingStartedDialog()
    assert "is currently set" in d._token_status.text()
    monkeypatch.delenv("CONFLUENCE_TOKEN", raising=False)
    d2 = GettingStartedDialog()
    assert "No Confluence token" in d2._token_status.text()


def test_getting_started_ssh_button_opens_main_window_dialog(qapp):
    """The optional 'Set up cluster SSH…' button delegates to the main
    window's SSH-setup entry point."""
    called = {}

    class FakeWindow(QtWidgets.QWidget):
        def on_configure_ssh(self, default_host=None):
            called["host"] = default_host

    window = FakeWindow()
    dlg = GettingStartedDialog(window)
    dlg._setup_cluster_ssh()
    assert "host" in called  # delegated to the main window
    dlg.deleteLater()
    window.deleteLater()
