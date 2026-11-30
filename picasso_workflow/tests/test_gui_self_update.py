"""The bundled self-update: an all-users (read-only) install updates ELEVATED
(UAC) rather than failing silently, and the detached updater's outcome is
surfaced on the next launch."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6", reason="PyQt6 required for the GUI tests")

from PyQt6 import QtWidgets  # noqa: E402

from picasso_workflow import gui, self_update  # noqa: E402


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


def _confirm_yes(monkeypatch):
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes),
    )


def test_self_update_elevates_on_readonly_install(window, monkeypatch):
    # read-only (all-users) install -> update must request elevation (UAC)
    monkeypatch.setattr(self_update, "install_dir_writable", lambda: False)
    _confirm_yes(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        self_update,
        "spawn_detached_updater",
        lambda url, parent_pid, elevate=False: captured.update(
            url=url, elevate=elevate
        ),
    )
    monkeypatch.setattr(window, "close", lambda: None)
    window._self_update_pending = True
    window._on_self_update_result(True, "https://x/pw.whl")
    assert captured["elevate"] is True
    assert captured["url"] == "https://x/pw.whl"


def test_self_update_no_elevation_when_writable(window, monkeypatch):
    # Just-Me install (user owns the files) -> no UAC, plain detached updater
    monkeypatch.setattr(self_update, "install_dir_writable", lambda: True)
    _confirm_yes(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        self_update,
        "spawn_detached_updater",
        lambda url, parent_pid, elevate=False: captured.update(
            elevate=elevate
        ),
    )
    monkeypatch.setattr(window, "close", lambda: None)
    window._self_update_pending = True
    window._on_self_update_result(True, "https://x/pw.whl")
    assert captured["elevate"] is False


def test_self_update_declined_elevation_keeps_app_open(window, monkeypatch):
    # UAC cancelled -> spawn raises -> app stays open, user is told
    monkeypatch.setattr(self_update, "install_dir_writable", lambda: False)
    _confirm_yes(monkeypatch)

    def _raise(*a, **k):
        raise OSError("declined")

    monkeypatch.setattr(self_update, "spawn_detached_updater", _raise)
    closed = {"v": False}
    monkeypatch.setattr(window, "close", lambda: closed.update(v=True))
    box = {}
    monkeypatch.setattr(
        window,
        "_update_message_box",
        lambda title, html, warning=False: box.update(
            title=title, warning=warning
        ),
    )
    window._self_update_pending = True
    window._on_self_update_result(True, "https://x/pw.whl")
    assert closed["v"] is False  # not closed into a no-op
    assert box["warning"] is True


def test_prior_update_outcome_surfaced_and_consumed(window, monkeypatch):
    monkeypatch.setattr(
        self_update,
        "read_update_outcome",
        lambda: ("FAILED", "ERROR: Access is denied: ...site-packages"),
    )
    captured = {}
    monkeypatch.setattr(
        window,
        "_update_message_box",
        lambda title, html, warning=False: captured.update(
            title=title, html=html, warning=warning
        ),
    )
    window._report_prior_update_outcome()
    assert captured["title"] == "Update failed"
    assert captured["warning"] is True
    assert "Access is denied" in captured["html"]


def test_prior_update_outcome_ignores_empty_log(window, monkeypatch):
    # an empty/truncated log (status == "") must not show a spurious failure
    monkeypatch.setattr(self_update, "read_update_outcome", lambda: ("", ""))
    called = {}
    monkeypatch.setattr(
        window,
        "_update_message_box",
        lambda *a, **k: called.update(shown=True),
    )
    window._report_prior_update_outcome()
    assert "shown" not in called


def test_self_update_watchdog_recovers_checking_state(window, monkeypatch):
    # A stalled network fetch must not leave the button stuck on "Checking…":
    # the watchdog resets it and surfaces a message.
    window._self_update_pending = True
    window._update_now_button.setEnabled(False)
    window._update_now_button.setText("Checking…")
    box = {}
    monkeypatch.setattr(
        window,
        "_update_message_box",
        lambda title, html, warning=False: box.update(title=title),
    )
    window._self_update_check_timed_out()
    assert window._self_update_pending is False
    assert window._update_now_button.text() == "Update now"
    assert window._update_now_button.isEnabled()
    assert box["title"] == "Update check timed out"


def test_self_update_result_ignored_after_timeout(window, monkeypatch):
    # If the worker finally reports AFTER the watchdog fired, it's a no-op
    # (no spawn, no dialog) -- the attempt was already handled.
    window._self_update_pending = False
    spawned = {"v": False}
    monkeypatch.setattr(
        self_update,
        "spawn_detached_updater",
        lambda *a, **k: spawned.update(v=True),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes),
    )
    window._on_self_update_result(True, "https://x/pw.whl")
    assert spawned["v"] is False  # ignored -- no updater armed


def test_update_banner_disabled_by_config_skips_check(window, monkeypatch):
    # ShowUpdateBanner: false -> the passive startup check never starts (so no
    # banner / "Update now" for the non-admin users of an all-users install).
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")  # pass the offscreen guard
    monkeypatch.delenv("PICASSO_WORKFLOW_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setitem(gui.CONFIG, "ShowUpdateBanner", False)
    window._update_thread = None
    window._start_update_check()
    assert window._update_thread is None  # no check thread started
