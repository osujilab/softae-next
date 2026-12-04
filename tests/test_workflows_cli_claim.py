"""``softae-run`` claims the rig before it opens a port, writes a log or runs a step.

Before this, ``main`` took no claim of its own: the only lock was the one inside
``WorkflowExecutor.run()``, taken after ``connect_all`` and after the experiment log
file existed, so a second process found the rig busy only once it had already
opened every port, and reported it as exit 1, indistinguishable from a broken run.

Every test runs against a scratch lock scope and the shipped mock drivers. "Real"
is forced by patching ``session_is_simulated`` (the predicate the claim and the
peek both consult) or, for the mixed case, by one driver that is not a known mock.
Nothing here opens a real port.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import softae.workflows.__main__ as cli
from softae.core import run_lock as rl
from softae.drivers.mock_factory import create_mock_manager
from softae.workflows.__main__ import EXIT_BUSY, main

FOREIGN_PID = 4321
WORKFLOW_NAME = "claim_test_workflow"


@pytest.fixture()
def scope(monkeypatch, tmp_path) -> Path:
    """A per-test lock scope, so no test sees another's claim or the real one."""
    path = tmp_path / "scope"
    monkeypatch.setattr(rl, "DEFAULT_SCOPE", path)
    return path


@pytest.fixture()
def workflow_file(tmp_path) -> Path:
    wf = {
        "name": WORKFLOW_NAME,
        "description": "one mock step",
        "setup": [{"name": "read_temp", "instrument": "temp_controller",
                   "method": "get_pv", "params": {}}],
    }
    path = tmp_path / "wf.yaml"
    path.write_text(yaml.dump(wf), encoding="utf-8")
    return path


def _write_foreign(scope: Path) -> None:
    """A claim held by a live process that is not this one (another host reads as alive)."""
    rl.lock_path(scope).parent.mkdir(parents=True, exist_ok=True)
    rl.lock_path(scope).write_text(json.dumps(
        {"pid": FOREIGN_PID, "what": "gui:desktop",
         "started_at": "2026-12-03T09:00:00+00:00",
         "host": "some-other-machine", "log_path": ""}), encoding="utf-8")


def _recording_manager(monkeypatch, log: list):
    """The shipped mock manager, handed out by ``create_manager``, that logs the lock state.

    At connect and at disconnect it records what ``rig.lock`` said at that moment,
    so the claim's extent is read off the file rather than off a stub.
    """
    manager = create_mock_manager()
    real_connect, real_disconnect = manager.connect_all, manager.disconnect_all

    async def _connect():
        log.append(("connect", rl.read_run_lock()))
        return await real_connect()

    async def _disconnect():
        log.append(("disconnect", rl.read_run_lock()))
        return await real_disconnect()

    manager.connect_all = _connect
    manager.disconnect_all = _disconnect
    monkeypatch.setattr(cli, "create_manager", lambda **_kw: manager)
    return manager


def _force_real(monkeypatch) -> None:
    monkeypatch.setattr("softae.core.rig_session.session_is_simulated",
                        lambda _m: False)


def _tripwire(what):
    def _boom(*_a, **_kw):
        raise AssertionError(f"{what} must not be reached here")
    return _boom


def _argv(workflow_file: Path, tmp_path: Path, *flags: str) -> list[str]:
    return [*flags, "--log-dir", str(tmp_path / "logs"), str(workflow_file)]


def test_main_real_mode_busy_rig_exits_four_before_connect(
        monkeypatch, scope, workflow_file, tmp_path, capsys):
    log: list = []
    _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path, "--real")) == EXIT_BUSY == 4
    assert log == [], "ports were opened on a rig another process holds"
    out = capsys.readouterr().out
    assert f"NOT STARTING '{WORKFLOW_NAME}'" in out
    assert str(FOREIGN_PID) in out          # named, never a bare "busy"


def test_main_real_mode_busy_rig_creates_no_log_file(
        monkeypatch, scope, workflow_file, tmp_path):
    _recording_manager(monkeypatch, [])
    _force_real(monkeypatch)
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path, "--real")) == EXIT_BUSY
    assert not (tmp_path / "logs").exists()


def test_main_real_mode_holds_claim_across_connect_run_disconnect(
        monkeypatch, scope, workflow_file, tmp_path):
    log: list = []
    _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)

    assert main(_argv(workflow_file, tmp_path, "--real")) == 0
    assert [event for event, _ in log] == ["connect", "disconnect"]
    for event, held in log:
        assert held is not None, f"rig unclaimed at {event}"
        assert held.is_mine()
        assert held.what == f"workflow:{WORKFLOW_NAME}"
    assert rl.read_run_lock() is None, "the claim outlived the run"


def test_main_real_mode_executor_lock_reenters_the_claim_without_releasing_it(
        monkeypatch, scope, workflow_file, tmp_path):
    """The executor's inline lock, taken for real, must not free ``main``'s claim.

    Forced down the executor's real-rig branch (its own ``rig_is_simulated``
    and the arming interlock patched) so it genuinely re-acquires. The lock
    still being there at disconnect, after ``executor.run`` returned, is the
    proof its ``mine_already`` discipline left the claim with its owner.
    """
    log: list = []
    _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)
    monkeypatch.setattr("softae.core.run_lock.rig_is_simulated", lambda _m: False)
    monkeypatch.setattr("softae.core.hardware_safety.assert_hardware_armed",
                        lambda *_a, **_kw: None)

    assert main(_argv(workflow_file, tmp_path, "--real")) == 0
    disconnect_lock = dict(log)["disconnect"]
    assert disconnect_lock is not None and disconnect_lock.is_mine()
    assert disconnect_lock.what == f"workflow:{WORKFLOW_NAME}"
    assert rl.read_run_lock() is None


def test_main_real_mode_claim_lost_to_race_exits_four_like_the_peek(
        monkeypatch, scope, workflow_file, tmp_path, capsys):
    """Free at the peek, held by the time of the claim: the exclusive create refuses."""
    log: list = []
    _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)
    monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                        lambda *_a, **_kw: None)
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path, "--real")) == EXIT_BUSY
    assert log == []
    assert not (tmp_path / "logs").exists()
    out = capsys.readouterr().out
    assert f"NOT STARTING '{WORKFLOW_NAME}'" in out
    assert str(FOREIGN_PID) in out
    # The foreign claim is untouched: refusing must not release someone else's lock.
    assert rl.read_run_lock().pid == FOREIGN_PID


def test_main_mock_mode_takes_no_claim_and_ignores_a_held_rig(
        monkeypatch, scope, workflow_file, tmp_path):
    _recording_manager(monkeypatch, [])
    monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                        _tripwire("foreign_run_lock"))
    monkeypatch.setattr("softae.core.rig_session.held_rig_session",
                        _tripwire("held_rig_session"))
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path, "--mock")) == 0
    assert rl.read_run_lock().pid == FOREIGN_PID


def test_main_auto_mode_all_mock_manager_takes_no_claim(
        monkeypatch, scope, workflow_file, tmp_path):
    """Auto mode that fell back to mocks everywhere is simulated: not refused, no claim."""
    log: list = []
    _recording_manager(monkeypatch, log)
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path)) == 0
    assert [event for event, _ in log] == ["connect", "disconnect"]
    assert all(held.pid == FOREIGN_PID for _, held in log)


def test_main_auto_mode_mixed_manager_claims_and_refuses_when_held(
        monkeypatch, scope, workflow_file, tmp_path):
    """One driver that is not a known mock makes the session real, with no predicate patched.

    The differential half of the all-mock test above: the same auto-mode run,
    the same foreign holder, and the only change is one non-mock driver.
    """
    log: list = []
    manager = _recording_manager(monkeypatch, log)
    real_get = manager.get
    real_heater = object()          # stands in for a driver that imported for real
    manager.get = lambda name: real_heater if name == "ht_sensor" else real_get(name)

    assert main(_argv(workflow_file, tmp_path)) == 0
    assert all(held is not None and held.is_mine() for _, held in log)

    log.clear()
    _write_foreign(scope)
    assert main(_argv(workflow_file, tmp_path)) == EXIT_BUSY
    assert log == []


def test_main_connect_failure_releases_the_claim(
        monkeypatch, scope, workflow_file, tmp_path, capsys):
    seen: list = []
    manager = _recording_manager(monkeypatch, [])
    _force_real(monkeypatch)

    async def _fail():
        seen.append(rl.read_run_lock())
        raise OSError("COM7 refused")

    manager.connect_all = _fail

    assert main(_argv(workflow_file, tmp_path, "--real")) == 1
    assert "COM7 refused" in capsys.readouterr().err
    assert seen[0] is not None and seen[0].is_mine()
    assert rl.read_run_lock() is None, "a failed connect left the rig claimed"


@pytest.mark.parametrize("disconnect_fails", [False, True],
                         ids=["disconnect_ok", "disconnect_raises"])
def test_main_connect_failure_disconnects_before_releasing_claim(
        monkeypatch, scope, workflow_file, tmp_path, capsys, disconnect_fails):
    """Instruments a partial ``connect_all`` did open are closed while the rig is
    still claimed; a disconnect that itself fails masks neither the error nor exit 1."""
    log: list = []
    manager = _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)
    recording_disconnect = manager.disconnect_all

    async def _fail():
        log.append(("connect", rl.read_run_lock()))
        raise OSError("COM7 refused")

    async def _disconnect():
        await recording_disconnect()
        if disconnect_fails:
            raise RuntimeError("stage port already gone")

    manager.connect_all, manager.disconnect_all = _fail, _disconnect

    assert main(_argv(workflow_file, tmp_path, "--real")) == 1
    err = capsys.readouterr().err
    assert "COM7 refused" in err and "stage port already gone" not in err
    assert [event for event, _ in log] == ["connect", "disconnect"]
    held_at_disconnect = dict(log)["disconnect"]
    assert held_at_disconnect is not None and held_at_disconnect.is_mine()
    assert rl.read_run_lock() is None, "a failed connect left the rig claimed"


def test_main_create_manager_failure_exits_one_without_a_traceback(
        monkeypatch, scope, workflow_file, tmp_path, capsys):
    def _missing(**_kw):
        raise RuntimeError("Real driver for 'stage' could not be loaded and mock=False")

    monkeypatch.setattr(cli, "create_manager", _missing)
    assert main(_argv(workflow_file, tmp_path, "--real")) == 1
    assert "Could not open the instruments" in capsys.readouterr().err
    assert rl.read_run_lock() is None


def _closing_loops(monkeypatch, log: list) -> None:
    """Each new event loop records the lock state at its ``close``, into *log*."""
    import asyncio

    real_new = asyncio.new_event_loop

    def _new():
        loop = real_new()
        real_close = loop.close

        def _close():
            log.append(("close", rl.read_run_lock()))
            real_close()

        loop.close = _close
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", _new)


def _connect_raises(exc: BaseException):
    def arrange(monkeypatch, manager, log, tmp_path):
        async def _connect():
            log.append(("connect", rl.read_run_lock()))
            raise exc
        manager.connect_all = _connect
    return arrange


def _log_dir_is_a_file(monkeypatch, manager, log, tmp_path):
    (tmp_path / "logs").write_text("not a directory", encoding="utf-8")


def _run_raises(exc: BaseException):
    def arrange(monkeypatch, manager, log, tmp_path):
        async def _run(self, _workflow):
            raise exc
        monkeypatch.setattr(cli.WorkflowExecutor, "run", _run)
    return arrange


def _nothing(monkeypatch, manager, log, tmp_path):
    return None


#: (arrangement, exit code, the events seen before the claim is released)
EXITS = {
    "normal": (_nothing, 0, ["connect", "disconnect", "close"]),
    "connect_raises": (_connect_raises(OSError("COM7 refused")), 1,
                       ["connect", "disconnect", "close"]),
    "ctrl_c_at_connect": (_connect_raises(KeyboardInterrupt()), 130,
                          ["connect", "disconnect", "close"]),
    "log_dir_is_a_file": (_log_dir_is_a_file, 1, ["connect", "disconnect", "close"]),
    "run_raises": (_run_raises(RuntimeError("step blew up")), 1,
                   ["connect", "disconnect", "close"]),
    "ctrl_c_in_run": (_run_raises(KeyboardInterrupt()), 130,
                      ["connect", "disconnect", "close"]),
}


@pytest.mark.parametrize("case", sorted(EXITS))
def test_run_workflow_every_exit_disconnects_and_closes_loop_before_release(
        monkeypatch, scope, workflow_file, tmp_path, capsys, case):
    """F5/F7: once ``connect_all`` is attempted, EVERY exit disconnects (best effort) and
    closes the loop while the rig is still claimed — a log directory that cannot be
    made and a Ctrl-C included — and none of them escapes as a traceback."""
    arrange, code, events = EXITS[case]
    log: list = []
    manager = _recording_manager(monkeypatch, log)
    _force_real(monkeypatch)
    _closing_loops(monkeypatch, log)
    arrange(monkeypatch, manager, log, tmp_path)

    assert main(_argv(workflow_file, tmp_path, "--real")) == code
    assert [event for event, _ in log] == events
    for event, held in log:
        assert held is not None and held.is_mine(), f"rig unclaimed at {event}"
    assert rl.read_run_lock() is None, "the claim outlived the run"
    assert "Traceback" not in capsys.readouterr().err


def test_main_log_dir_is_a_file_reports_one_line_exit_one(
        monkeypatch, scope, workflow_file, tmp_path, capsys):
    _recording_manager(monkeypatch, [])
    _force_real(monkeypatch)
    _log_dir_is_a_file(monkeypatch, None, None, tmp_path)

    assert main(_argv(workflow_file, tmp_path, "--real")) == 1
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(lines) == 1 and str(tmp_path / "logs") in lines[0], lines


@pytest.mark.parametrize("flag", ["--dry-run", "--validate"])
def test_main_dry_run_and_validate_never_peek_or_claim(
        monkeypatch, scope, workflow_file, tmp_path, flag):
    monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                        _tripwire("foreign_run_lock"))
    monkeypatch.setattr("softae.core.rig_session.held_rig_session",
                        _tripwire("held_rig_session"))
    monkeypatch.setattr("softae.core.rig_session.session_is_simulated",
                        _tripwire("session_is_simulated"))
    _write_foreign(scope)

    assert main(_argv(workflow_file, tmp_path, flag)) == 0
