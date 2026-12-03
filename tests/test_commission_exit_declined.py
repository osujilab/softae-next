"""``softae-commission run`` exits ``EXIT_DECLINED`` only before any channel is measured.

The GUI calibration launcher (``calibration_launcher._exit_meaning``) tells the operator
that a child exiting with this code "returned only before any channel is measured". That
is the claim pinned here. Every path that yields exit code 2 from ``run``, as of
2026-12-03 (the rig claim moved ahead of every side effect; the order of these paths
relative to each other is unchanged):

1. argparse rejects the command line (``SystemExit(2)`` from ``main``), before ``_cmd_run``.
2. "Is the hardware in place?" answered no (``_confirm_at_bench``), before the instruments,
   and after the first busy peek (a busy rig exits 4 before any question).
3. The jumper question answered no (``_confirm_at_bench``), before the instruments.
4. The interlock refuses in ``_cmd_run``, after ``create_manager`` and before the rig
   claim, the sweep scripts and the store.
5. ``HardwareNotArmedError`` escapes ``asyncio.run(execute(...))`` in ``_run_claimed``:
   raised by ``WorkflowExecutor.run``'s own interlock, inside the claim, after
   ``start_run`` and before any step.

Exit code 4 (``EXIT_BUSY``) is pinned in ``test_commission_rig_claim.py``.

Path 5's ``except`` is **not scoped** to "before any step": it catches the error wherever
it comes from. The claim holds only because (a) every interlock call precedes the first
measurement dispatch, and (b) ``WorkflowExecutor._run_step`` wraps a step's exception in
``WorkflowError``, so a refusal raised *inside* a step never reaches that ``except`` as
itself. Both are pinned below, behaviourally: a per-step re-check of the interlock, or a
hard fault re-raised unwrapped, turns these red.

Everything runs on the mock rig (``--mock``) with the real executor and a real store in
``tmp_path``. ``create_manager`` is wrapped to refuse anything but ``mock=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from softae.tools.commission import EXIT_DECLINED, EXIT_FAILED, EXIT_OK, build_parser

CHANNELS = "1-2"


@dataclass
class _RigSpy:
    """What the run did: each dispatched step, and when each interlock call came."""

    dispatches: list[str] = field(default_factory=list)
    #: The number of steps already dispatched at each interlock call, in call order.
    interlock_at: list[int] = field(default_factory=list)
    #: 1-based interlock calls that refuse.
    refuse_calls: set[int] = field(default_factory=set)
    #: Every dispatch from this 0-based index on raises ``failure`` instead of
    #: measuring -- every one, so a step's own retries cannot measure past it.
    fail_from: int | None = None
    failure: BaseException | None = None


@pytest.fixture
def rig(monkeypatch) -> _RigSpy:
    import softae.core.hardware_safety as safety
    import softae.drivers.factory as factory
    import softae.workflows.workflow_executor as wfx
    from softae.core.hardware_safety import HardwareNotArmedError

    spy = _RigSpy()

    real_create = factory.create_manager

    def _mock_only(*, mock=None, config=None):
        assert mock is True, f"this suite must never build a real manager (mock={mock!r})"
        return real_create(mock=True, config=config)

    def _interlock(manager, *, action="move hardware"):
        spy.interlock_at.append(len(spy.dispatches))
        if len(spy.interlock_at) in spy.refuse_calls:
            raise HardwareNotArmedError(f"SAFETY INTERLOCK: refusing to {action}.")
        return []

    real_dispatch = wfx.WorkflowExecutor._dispatch

    async def _dispatch(self, step):
        index = len(spy.dispatches)
        spy.dispatches.append(step.name)
        if spy.fail_from is not None and index >= spy.fail_from:
            raise spy.failure
        return await real_dispatch(self, step)

    monkeypatch.setattr(factory, "create_manager", _mock_only)
    monkeypatch.setattr(safety, "assert_hardware_armed", _interlock)
    monkeypatch.setattr(wfx.WorkflowExecutor, "_dispatch", _dispatch)
    return spy


def _args(project: Path, *extra: str):
    return build_parser().parse_args(
        ["run", "blank_short", "--channels", CHANNELS, "--mock",
         "--project", str(project), *extra])


def _measurement_rows(project: Path) -> int:
    from softae.core.data_store import DataStore

    if not (project / "db").exists():
        return 0
    with DataStore(project) as ds:
        return ds._conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]


def _outcome(args) -> int | BaseException:
    """The exit code ``_cmd_run`` returned, or what it raised (``main`` exits 1 on it)."""
    from softae.tools.commission import _cmd_run

    try:
        return _cmd_run(args)
    except BaseException as exc:      # noqa: BLE001 -- the outcome under test
        return exc


def _answers(monkeypatch, *replies: str) -> None:
    queue = list(replies)
    monkeypatch.setattr("builtins.input", lambda _prompt="": queue.pop(0))


# -- every decline path: exit code 2, nothing measured ------------------------

def test_main_rejected_command_line_exits_declined_code_nothing_measured(rig, tmp_path):
    from softae.tools.commission import main

    with pytest.raises(SystemExit) as caught:
        main(["run", "no_such_role", "--mock", "--project", str(tmp_path / "p")])
    assert caught.value.code == EXIT_DECLINED == 2
    assert rig.dispatches == [] and rig.interlock_at == []
    assert _measurement_rows(tmp_path / "p") == 0


def test_cmd_run_hardware_prompt_declined_returns_declined_nothing_measured(
        rig, tmp_path, monkeypatch):
    project = tmp_path / "p"
    _answers(monkeypatch, "n")

    assert _outcome(_args(project, "--electrode-mode", "two")) == EXIT_DECLINED
    assert rig.dispatches == [] and rig.interlock_at == []
    assert _measurement_rows(project) == 0


def test_cmd_run_jumper_prompt_declined_returns_declined_nothing_measured(
        rig, tmp_path, monkeypatch):
    project = tmp_path / "p"
    _answers(monkeypatch, "y", "n")             # hardware in place; RE not tied to CE

    assert _outcome(_args(project)) == EXIT_DECLINED
    assert rig.dispatches == [] and rig.interlock_at == []
    assert _measurement_rows(project) == 0


def test_cmd_run_interlock_refuses_before_store_returns_declined_nothing_measured(
        rig, tmp_path):
    project = tmp_path / "p"
    rig.refuse_calls = {1}

    assert _outcome(_args(project, "--yes", "--electrode-mode", "two")) == EXIT_DECLINED
    assert rig.interlock_at == [0]               # reached, and refused, before any step
    assert rig.dispatches == []
    assert _measurement_rows(project) == 0


def test_cmd_run_executor_interlock_refuses_returns_declined_nothing_measured(
        rig, tmp_path):
    """Path 5: the run row exists, the executor refuses at its top, no step runs."""
    project = tmp_path / "p"
    rig.refuse_calls = {2}

    assert _outcome(_args(project, "--yes", "--electrode-mode", "two")) == EXIT_DECLINED
    assert rig.interlock_at == [0, 0]            # the executor's own call was reached
    assert rig.dispatches == []
    assert _measurement_rows(project) == 0


# -- what keeps path 5 honest -------------------------------------------------

def test_cmd_run_completed_sweep_every_interlock_call_precedes_first_dispatch(
        rig, tmp_path):
    """No interlock call may come after a step: its refusal would exit 2 post-measurement.

    A refusal from any of these calls escapes as a bare ``HardwareNotArmedError``,
    which ``_cmd_run`` answers with ``EXIT_DECLINED`` whenever it happens.
    """
    project = tmp_path / "p"

    assert _outcome(_args(project, "--yes", "--electrode-mode", "two")) == EXIT_OK
    assert len(rig.dispatches) == 2 and _measurement_rows(project) == 2
    # >= 2: the spy must be what both interlock sites called, or "all zero" means nothing.
    assert len(rig.interlock_at) >= 2
    assert set(rig.interlock_at) == {0}


@pytest.mark.parametrize("raised", [
    pytest.param(KeyboardInterrupt(), id="interrupt"),
    pytest.param("unarmed", id="unarmed_in_step"),
    pytest.param(RuntimeError("the mux stopped replying"), id="step_error"),
])
def test_cmd_run_failure_after_first_channel_measured_not_declined(
        rig, tmp_path, raised):
    """Channel 1 measured and recorded; channel 2's dispatch raises instead.

    ``unarmed_in_step`` is a shape production has: ``dropcast`` asserts the interlock
    inside its own motion, so a refusal can come from within a step. It must arrive at
    ``_cmd_run`` wrapped, never as the bare error path 5 answers with exit 2.
    """
    from softae.core.hardware_safety import HardwareNotArmedError

    if raised == "unarmed":
        raised = HardwareNotArmedError("SAFETY INTERLOCK: refusing mid-run")
    project = tmp_path / "p"
    rig.fail_from, rig.failure = 1, raised

    outcome = _outcome(_args(project, "--yes", "--electrode-mode", "two"))

    assert len(rig.dispatches) >= 2              # channel 2 reached (retries add more)
    assert _measurement_rows(project) == 1       # channel 1, and only it, was measured
    assert outcome != EXIT_DECLINED
    if isinstance(raised, KeyboardInterrupt):
        assert outcome == EXIT_FAILED
    else:
        assert isinstance(outcome, Exception) and not isinstance(
            outcome, HardwareNotArmedError)
