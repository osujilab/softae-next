"""Review fixes on the ``[purge] rest_head`` lane (F1-F3, F5, F7).

An invalid ``rest_head`` is still refused everywhere — never defaulted. What these
tests pin is how the refusal *reaches the operator*: a readable message rather
than a GUI that dies in its constructor, a dialog that cannot save defaults over
the operator's overrides, and a CLI that exits non-zero with one line instead of
a traceback. F5 is the window's log branch for a raised rest; F7 is that one
compile resolves the pose once.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from softae.config import loader
from softae.core import purge as purge_mod
from softae.core.purge_runner import IdleRestState
from softae.tools import campaign as cli
from tests.test_campaign_cli import DEMO, _write
from tests.test_rest_head_flag import _PLANS, _compile, _Manager

BAD = "sideways"


@pytest.fixture
def config_with(monkeypatch):
    """Overlay ``[purge] rest_head`` on the real loaded config (never the file)."""
    base = copy.deepcopy(loader.load())

    def _set(rest_head, **extra):
        cfg = copy.deepcopy(base)
        cfg.setdefault("purge", {})["rest_head"] = rest_head
        cfg.update(extra)
        monkeypatch.setattr(loader, "load", lambda *a, **k: cfg)
        return cfg

    return _set


# ── F1: the main window survives an invalid rest_head and says so ────────────

@pytest.fixture
def opened_boxes(monkeypatch):
    """Record every QMessageBox the window opens, and never show one."""
    from PySide6.QtWidgets import QMessageBox

    import softae.gui.main_window as mw_mod

    opened: list[str] = []

    class _Box(QMessageBox):
        def open(self):                      # non-modal in production; inert here
            opened.append(self.text())

        def exec(self):                      # pragma: no cover - must never run
            raise AssertionError("a modal dialog was opened in the constructor")

    monkeypatch.setattr(mw_mod, "QMessageBox", _Box)
    return opened


def _window(qtbot, *, head_up: bool):
    from softae.drivers.mock_factory import create_mock_manager
    from softae.gui.main_window import MainWindow

    manager = create_mock_manager(config={})
    syringe, stage = manager.get("syringe"), manager.get("stage")
    syringe.set_head_state(head_up)
    motion: list = []
    syringe.head_flip = lambda: motion.append("flip")
    stage.move_to = lambda *a, **k: motion.append(("move_to", *a))
    mw = MainWindow(manager)
    qtbot.addWidget(mw)
    return mw, motion


def test_main_window_invalid_rest_head_constructs_scheduler_none_message_surfaced(
        qapp, qtbot, config_with, opened_boxes):
    config_with(BAD, webcam={"enabled": False})

    with capture_logs() as logs:
        mw, motion = _window(qtbot, head_up=True)

    assert mw._purge_scheduler is None
    assert mw._purge_runner is None and mw._purge_timer is None
    assert len(opened_boxes) == 1
    assert "rest_head" in opened_boxes[0] and repr(BAD) in opened_boxes[0]
    assert "rest_head" in mw.statusBar().currentMessage()
    assert "purge_settings_invalid" in [e["event"] for e in logs]
    # The sidebar's purge refresh reads the absent scheduler without raising.
    mw._on_campaign_tick()
    mw._on_purge_tick()
    assert motion == []


def test_main_window_invalid_rest_head_idle_rest_and_rig_run_no_motion(
        qapp, qtbot, config_with, opened_boxes):
    """Refused, never defaulted: a fall-back to "down" would travel and descend."""
    config_with(BAD, webcam={"enabled": False})
    mw, motion = _window(qtbot, head_up=True)

    assert mw.enter_idle_rest() is False
    with mw.rig_run("test:run"):
        pass

    assert motion == []
    assert mw._idle_rest.at_rest is False


def test_main_window_valid_rest_head_no_message_scheduler_attached(
        qapp, qtbot, config_with, opened_boxes):
    """Control: the message above is the invalid value's, not every window's."""
    config_with("down", webcam={"enabled": False})
    mw, _motion = _window(qtbot, head_up=True)

    assert mw._purge_scheduler is not None
    assert opened_boxes == []


# ── F5: a raised rest is logged as such, not as a failure ────────────────────

def _host(rig):
    return SimpleNamespace(_manager=rig, _park_reason=lambda: None,
                           _idle_rest=IdleRestState())


def _events_of_enter_idle_rest(rig):
    from softae.gui.main_window import MainWindow

    with capture_logs() as logs:
        entered = MainWindow.enter_idle_rest(_host(rig))
    return entered, [e["event"] for e in logs]


def test_window_enter_idle_rest_up_logs_raised_not_not_entered(config_with):
    config_with("up")
    entered, events = _events_of_enter_idle_rest(_Manager(head_up=False))

    assert entered is False
    assert "idle_rest_raised" in events
    assert "idle_rest_not_entered" not in events


def test_window_enter_idle_rest_refused_logs_not_entered(config_with):
    config_with(BAD)
    entered, events = _events_of_enter_idle_rest(_Manager(head_up=True))

    assert entered is False
    assert "idle_rest_not_entered" in events
    assert "idle_rest_raised" not in events


# ── F2: the bench dialog cannot save defaults over a refused configuration ───

class _Waste:
    capacity_uL = None
    warn_fraction = 0.8

    def level_uL(self):
        return 0.0


class _Boards:
    warn_at = 1

    def remaining(self):
        return None


class _Store:
    def __init__(self):
        self.written: list = []

    def _kv_get(self, _key):
        return None

    def _kv_set(self, key, value):
        self.written.append((key, value))


def _bench(qtbot):
    from PySide6.QtWidgets import QLabel

    from softae.gui.widgets.bench_dialog import BenchDialog

    store = _Store()
    dlg = BenchDialog(_Waste(), _Boards(), data_store=store)
    qtbot.addWidget(dlg)
    labels = [lbl.text() for lbl in dlg.findChildren(QLabel)]
    return dlg, store, labels


def test_bench_dialog_invalid_rest_head_controls_absent_save_writes_nothing(
        qapp, qtbot, config_with):
    config_with(BAD)
    dlg, store, labels = _bench(qtbot)

    assert dlg._purge is None
    assert not hasattr(dlg, "_spin_interval")
    assert any("Purge settings unavailable" in t and "rest_head" in t for t in labels)
    dlg._on_save_purge()
    assert store.written == []


def test_bench_dialog_valid_rest_head_controls_present_save_writes(
        qapp, qtbot, config_with):
    """Control: the absence above is the refusal, not a dialog that never builds them."""
    config_with("down")
    dlg, store, labels = _bench(qtbot)

    assert dlg._purge is not None and hasattr(dlg, "_spin_interval")
    assert not any("Purge settings unavailable" in t for t in labels)
    dlg._on_save_purge()
    assert store.written


# ── F3: the CLIs exit non-zero with one line, no traceback ───────────────────

def _assert_one_line_failure(capsys, rc, expected_rc, prefix):
    out, err = capsys.readouterr()
    assert rc == expected_rc
    assert "Traceback" not in out and "Traceback" not in err
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(prefix) and "rest_head" in lines[0] and repr(BAD) in lines[0]


def test_campaign_cli_check_invalid_rest_head_exit_failed_one_line(
        tmp_path, capsys, config_with):
    config_with(BAD)
    rc = cli.main(["check", str(_write(tmp_path, DEMO))])
    _assert_one_line_failure(capsys, rc, cli.EXIT_FAILED, "Campaign failed:")


def test_campaign_cli_run_invalid_rest_head_exit_failed_one_line(
        tmp_path, capsys, config_with):
    config_with(BAD)
    rc = cli.main(["run", str(_write(tmp_path, DEMO)), "--mock", "--yes", "--head-up",
                   "--re-untied", "--project", str(tmp_path / "proj")])
    _assert_one_line_failure(capsys, rc, cli.EXIT_FAILED, "Campaign failed:")


# ── F7: one compile, one pose ────────────────────────────────────────────────

def _scripted_purge_settings(monkeypatch, poses):
    """``purge_settings`` answering *poses* in turn (last one repeats); counts calls."""
    calls: list[str] = []

    def _fake(config=None):
        pose = poses[min(len(calls), len(poses) - 1)]
        calls.append(pose)
        return purge_mod.PurgeSettings(rest_head=pose)

    monkeypatch.setattr(purge_mod, "purge_settings", _fake)
    return calls


def test_build_recipe_pointwise_two_anneals_rest_head_read_once(monkeypatch):
    calls = _scripted_purge_settings(monkeypatch, ["down"])
    wf = _compile(_PLANS["pointwise"]())

    assert sum(s.method == "anneal" for s in wf.setup) == 2
    assert calls == ["down"]


def test_build_recipe_config_flips_mid_compile_one_pose_for_whole_plan(monkeypatch):
    """A config edit between two channels' anneals must not yield a mixed plan."""
    _scripted_purge_settings(monkeypatch, ["down", "up"])
    wf = _compile(_PLANS["pointwise"]())

    descends = [s for s in wf.setup if s.method == "head_descend"
                and s.tags.get("phase") == "anneal"]
    assert len(descends) == 2              # both channels bracketed, as the first read said
