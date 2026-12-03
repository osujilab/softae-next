"""``softae-commission run`` claims the rig before its first side effect.

Operator ruling 2026-12-03 (``commission_rig_claim_first_spec.md``). On a rig another
live process holds, ``run`` exits ``EXIT_BUSY`` naming the holder, having written no
``.mscr``, opened no store, started no run row and connected nothing; the calibration
launcher's ``_exit_meaning`` rests on that. On a free rig the claim is held across the
script write and the sweep, and given back on every exit.

The lock is a real file in a per-test scope. Non-``--mock`` runs go through
``create_manager(mock=False)`` handed mock drivers, so the real claiming path runs and
nothing physical is reachable; ``session_is_simulated`` is forced ``False`` where a test
needs the claim actually taken (mock drivers would otherwise exempt it).
"""

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from softae.tools.commission import (
    EXIT_BUSY,
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    build_parser,
)

BUSY_TEXT = "would drive the same rig"
NOTHING_TEXT = "nothing was written or measured"


@dataclass
class _Rig:
    """What the run touched, and whose the rig lock was at each touch."""

    scripts: Path
    project: Path
    connects: list = field(default_factory=list)        # lock at each connect_all
    script_writes: list = field(default_factory=list)   # lock at each script write
    managers: int = 0
    interlock_calls: int = 0
    refuse_interlock_call: int | None = None
    step_failure: BaseException | None = None


@pytest.fixture
def rig(monkeypatch, tmp_path) -> _Rig:
    import tempfile

    import softae.core.hardware_safety as safety
    import softae.drivers.factory as factory
    import softae.workflows.workflow_executor as wfx
    from softae.config import loader
    from softae.core import run_lock
    from softae.core.eis_scripts import mscr_path_for_channel
    from softae.core.hardware_safety import HardwareNotArmedError
    from softae.tools import commission_run

    spy = _Rig(scripts=tmp_path / "mscr", project=tmp_path / "p")
    spy.scripts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spy.scripts))
    assert Path(mscr_path_for_channel(1)).parent == spy.scripts
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))
    scope = tmp_path / "rig_scope"
    scope.mkdir()
    monkeypatch.setattr(run_lock, "DEFAULT_SCOPE", scope)

    real_create = factory.create_manager

    def _create(*, mock=None, config=None):
        spy.managers += 1
        manager = real_create(mock=True, config=config)     # mock drivers, either way
        real_connect = manager.connect_all

        async def _connect_all():
            spy.connects.append(run_lock.read_run_lock())
            await real_connect()
        manager.connect_all = _connect_all
        return manager

    def _interlock(manager, *, action="move hardware"):
        spy.interlock_calls += 1
        if spy.interlock_calls == spy.refuse_interlock_call:
            raise HardwareNotArmedError(f"SAFETY INTERLOCK: refusing to {action}.")
        return []

    real_write = commission_run._write_sweep_scripts

    def _write(channels, params):
        spy.script_writes.append(run_lock.read_run_lock())
        return real_write(channels, params)

    real_dispatch = wfx.WorkflowExecutor._dispatch

    async def _dispatch(self, step):
        if spy.step_failure is not None:
            raise spy.step_failure
        return await real_dispatch(self, step)

    monkeypatch.setattr(factory, "create_manager", _create)
    monkeypatch.setattr(safety, "assert_hardware_armed", _interlock)
    monkeypatch.setattr(commission_run, "_write_sweep_scripts", _write)
    monkeypatch.setattr(wfx.WorkflowExecutor, "_dispatch", _dispatch)
    return spy


def _hold_rig_elsewhere() -> dict:
    """A real lock owned by a LIVE process that is not this one; its file content."""
    from softae.core import run_lock

    holder = run_lock.RunLock(pid=os.getppid(), what="gui:desktop",
                              started_at="2026-12-03T00:00:00+00:00",
                              host=socket.gethostname())
    run_lock.lock_path().write_text(json.dumps(holder.to_dict()), encoding="utf-8")
    assert run_lock.foreign_run_lock() is not None
    return holder.to_dict()


def _claim_taken(monkeypatch) -> None:
    """Make the mock-driver session count as real, so ``held_rig_session`` claims."""
    from softae.core import rig_session

    monkeypatch.setattr(rig_session, "session_is_simulated", lambda _m: False)


def _no_questions(monkeypatch) -> None:
    def _asked(prompt=""):
        raise AssertionError(f"the operator was asked {prompt!r}")
    monkeypatch.setattr("builtins.input", _asked)


def _run(rig: _Rig, *extra: str) -> int | BaseException:
    """``_cmd_run``'s exit code, or what it raised (``main`` exits 1 on that)."""
    from softae.tools.commission import _cmd_run

    args = build_parser().parse_args(
        ["run", "blank_short", "--channels", "1-2", "--project", str(rig.project), *extra])
    try:
        return _cmd_run(args)
    except BaseException as exc:      # noqa: BLE001 -- the outcome under test
        return exc


def _measurement_rows(project: Path) -> int:
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        return ds._conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]


def _assert_nothing_done(rig: _Rig, tmp_path: Path, holder: dict) -> None:
    from softae.core import run_lock

    assert rig.connects == []                                   # no port opened
    assert list(rig.scripts.iterdir()) == []                    # no .mscr written
    assert not (rig.project / "db").exists()                    # no store, no run row
    assert not (tmp_path / "default").exists()
    assert json.loads(run_lock.lock_path().read_text(encoding="utf-8")) == holder


def _lock_now():
    from softae.core import run_lock

    return run_lock.read_run_lock()


# ── a rig held by another process: exit 4, nothing done ──────────────────────

def test_cmd_run_rig_held_elsewhere_busy_before_any_question(rig, monkeypatch, tmp_path,
                                                            capsys):
    holder = _hold_rig_elsewhere()
    _no_questions(monkeypatch)

    assert _run(rig) == EXIT_BUSY == 4
    out = capsys.readouterr().out
    assert BUSY_TEXT in out and NOTHING_TEXT in out and f"PID {holder['pid']}" in out
    assert rig.managers == 0                                    # refused before the factory
    _assert_nothing_done(rig, tmp_path, holder)


def test_cmd_run_holder_arrives_during_prompt_busy_before_side_effects(rig, monkeypatch,
                                                                      tmp_path, capsys):
    """The pre-question peek saw a free rig; the second peek, after the interlock,
    refuses. Mock drivers exempt the session from the claim, so only that peek can."""
    held: list[dict] = []

    def _answer(_prompt=""):
        held.append(_hold_rig_elsewhere())
        return "y"
    monkeypatch.setattr("builtins.input", _answer)

    assert _run(rig, "--electrode-mode", "two") == EXIT_BUSY
    assert len(held) == 1                                       # the question was asked
    assert BUSY_TEXT in capsys.readouterr().out
    _assert_nothing_done(rig, tmp_path, held[0])


def test_cmd_run_holder_arrives_between_peek_and_claim_busy_before_side_effects(
        rig, monkeypatch, tmp_path, capsys):
    """Both peeks miss the holder; the claim's exclusive create refuses."""
    from softae.core import run_lock

    holder = _hold_rig_elsewhere()
    monkeypatch.setattr(run_lock, "foreign_run_lock", lambda *_a, **_k: None)
    _claim_taken(monkeypatch)

    assert _run(rig, "--yes", "--electrode-mode", "two") == EXIT_BUSY
    out = capsys.readouterr().out
    assert BUSY_TEXT in out and NOTHING_TEXT in out
    assert rig.managers == 1 and rig.interlock_calls == 1      # it got as far as the claim
    _assert_nothing_done(rig, tmp_path, holder)


def test_cmd_run_mock_rig_held_elsewhere_runs_and_leaves_holder(rig, monkeypatch,
                                                               tmp_path):
    holder = _hold_rig_elsewhere()

    assert _run(rig, "--mock", "--yes", "--electrode-mode", "two") == EXIT_OK
    assert _measurement_rows(rig.project) == 2
    assert rig.script_writes == [_lock_now()]                   # the holder's, untouched
    assert _lock_now().to_dict() == holder


# ── a free rig: claimed across the side effects, released on every exit ─────

def test_cmd_run_free_rig_claim_held_across_scripts_and_sweep(rig, monkeypatch):
    _claim_taken(monkeypatch)

    assert _run(rig, "--yes", "--electrode-mode", "two") == EXIT_OK
    assert _measurement_rows(rig.project) == 2
    for lock in (*rig.script_writes, *rig.connects):
        assert lock is not None and lock.is_mine()
        assert lock.what == "commission:blank_short"
    assert len(rig.script_writes) == 1 and len(rig.connects) == 1
    assert _lock_now() is None


@pytest.mark.parametrize(("arrange", "expected"), [
    pytest.param({}, EXIT_OK, id="normal"),
    pytest.param({"refuse_interlock_call": 2}, EXIT_DECLINED, id="executor_declined"),
    pytest.param({"step_failure": KeyboardInterrupt()}, EXIT_FAILED, id="interrupted"),
    pytest.param({"step_failure": RuntimeError("mux stopped replying")}, RuntimeError,
                 id="step_error"),
])
def test_cmd_run_free_rig_any_exit_claim_released(rig, monkeypatch, arrange, expected):
    _claim_taken(monkeypatch)
    for name, value in arrange.items():
        setattr(rig, name, value)

    outcome = _run(rig, "--yes", "--electrode-mode", "two")

    if isinstance(expected, type):
        assert isinstance(outcome, Exception), outcome
    else:
        assert outcome == expected
    assert rig.connects and rig.connects[0].is_mine()           # the claim was taken
    assert _lock_now() is None                                  # ...and given back


def test_cmd_run_prompt_declined_takes_no_claim(rig, monkeypatch):
    _claim_taken(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")

    assert _run(rig, "--electrode-mode", "two") == EXIT_DECLINED
    assert rig.managers == 0 and rig.script_writes == []
    assert _lock_now() is None


def test_cmd_run_unarmed_declined_before_claim(rig, monkeypatch, tmp_path):
    _claim_taken(monkeypatch)
    rig.refuse_interlock_call = 1

    assert _run(rig, "--yes", "--electrode-mode", "two") == EXIT_DECLINED
    assert rig.script_writes == [] and rig.connects == []
    assert not (rig.project / "db").exists()
    assert _lock_now() is None
