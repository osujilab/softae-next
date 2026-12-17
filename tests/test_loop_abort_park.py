"""An abort followed by a *different* park must still be able to cool the rig.

``docs/SubAgent docs/fix_wave_2026_12_spec.md`` item 11. ``AutonomousLoop.abort``
sets every instrument's ``_stop_wait`` so a watched hold ends within one poll, and
the real temperature controller's ``_with_retry`` then refuses **every** command —
including ``safe_park``'s one thermal action, ``write_sp(10 °C)``. The loop's own
abort exit clears the flag before it parks. The routes that park *for another
reason* after an abort had landed did not:

* the step in flight fails with something other than ``AbortedError`` (the
  refusal the flag itself causes is the obvious one) and that failure reaches
  ``park_after_failed_trials``;
* the step in flight fails with a hard fault;
* ``run()`` raises out (a cancelled task), and the campaign wiring's
  ``park_on_shutdown`` is the park.

Each test here runs the real ``safe_park`` against a mock temperature controller
whose ``write_sp`` refuses exactly as the real ``_with_retry`` does while the flag
is set — the mock alone does not refuse, so without that a park under a set flag
would look like a working one.

No rig: the mock manager, and a step that blocks on a ``threading.Event`` so the
abort lands while the step is demonstrably in flight.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from softae.core.autonomous_loop import CONTROL_APPLIED, AutonomousLoop, LoopState
from softae.core.data_store import DataStore
from softae.core.safe_park import DEFAULT_SAFE_TEMP_C, safe_park
from softae.errors import CommunicationError, SafetyError
from softae.optimizers import GridSearchOptimizer
from softae.workflows.workflow_model import Workflow, WorkflowStep

SPACE = {"x": {"type": "float", "low": 0.0, "high": 10.0}}
ANNEAL_SP_C = 95.0


@pytest.fixture()
def store(tmp_path: Path):
    with DataStore(tmp_path / "project") as ds:
        yield ds


@pytest.fixture()
async def manager():
    from softae.drivers.factory import create_manager

    mgr = create_manager(mock=True)
    await mgr.connect_all()
    mgr.get("syringe").set_head_state(True)
    yield mgr
    await mgr.disconnect_all()


async def _until(predicate, *, timeout: float = 10.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.002)
    return predicate()


def _refuse_while_stop_wait(tc: Any) -> None:
    """Make the mock's ``write_sp`` refuse as the real ``_with_retry`` does."""
    original = tc.write_sp

    def write_sp(T_SP: float, print_flag: int = 1) -> None:
        if tc._stop_wait.is_set():
            raise CommunicationError(
                "Temp controller communication aborted by sweep abort",
                instrument=tc.name)
        original(T_SP, print_flag=print_flag)

    tc.write_sp = write_sp


class _InFlight:
    """One step that blocks until released, then fails with *exc* (or returns)."""

    def __init__(self, tc: Any, exc: BaseException | None) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._exc = exc
        tc.in_flight_probe = self._call

    def _call(self) -> dict[str, Any]:
        self.entered.set()
        self.release.wait(timeout=30.0)
        if self._exc is not None:
            raise self._exc
        return {}

    @staticmethod
    def step() -> WorkflowStep:
        return WorkflowStep("anneal_hold", "temp_controller", "in_flight_probe")


class _ParkRecorder:
    """``on_park`` as the wiring has it: the real ``safe_park``, recorded."""

    def __init__(self, manager: Any) -> None:
        self._manager = manager
        self.reasons: list[str] = []
        self.results: list[Any] = []
        self.flag_at_park: list[bool] = []

    def __call__(self, reason: str) -> None:
        tc = self._manager.get("temp_controller")
        self.reasons.append(reason)
        self.flag_at_park.append(tc._stop_wait.is_set())
        self.results.append(safe_park(self._manager, reason=reason))


def _loop(store: DataStore, manager, **kw) -> AutonomousLoop:
    return AutonomousLoop(
        optimizer=GridSearchOptimizer(SPACE, n_points=5),
        workflow_template=None,
        workflow_builder=lambda params: Workflow(name="trial", setup=[_InFlight.step()]),
        manager=manager, data_store=store,
        run_id=store.start_run("abort_park_test", "{}"),
        objective_extractor=lambda results: 1.0, auto_approve=True,
        max_iterations=3, **kw,
    )


async def _abort_mid_step(loop: AutonomousLoop, probe: _InFlight) -> asyncio.Task:
    """Start the run, abort while the step is in flight, then let the step end."""
    task = asyncio.ensure_future(loop.run())
    assert await _until(probe.entered.is_set)
    assert loop.abort("operator abort") == CONTROL_APPLIED
    probe.release.set()
    return task


def _assert_park_cooled(manager, park: _ParkRecorder) -> None:
    tc = manager.get("temp_controller")
    (result,) = park.results
    assert not [e for e in result.errors if e.startswith("temperature")], result.errors
    assert tc.get_sp() == pytest.approx(DEFAULT_SAFE_TEMP_C)
    assert park.flag_at_park == [False]
    assert tc._stop_wait.is_set() is False


@pytest.mark.asyncio
async def test_loop_abort_then_failure_streak_park_releases_stop_wait_before_park(
        store, manager):
    """The flag's own refusal, reaching the streak limit, is the park."""
    tc = manager.get("temp_controller")
    tc.write_sp(ANNEAL_SP_C)
    _refuse_while_stop_wait(tc)
    probe = _InFlight(tc, CommunicationError(
        "Temp controller communication aborted by sweep abort", instrument=tc.name))
    loop = _loop(store, manager, park_after_failed_trials=1)
    park = _ParkRecorder(manager)
    loop.on_park = park

    task = await _abort_mid_step(loop, probe)
    try:
        await asyncio.wait_for(task, timeout=20.0)
    finally:
        probe.release.set()
        task.cancel()

    assert len(park.reasons) == 1 and "consecutive trial failures" in park.reasons[0]
    assert loop.state is LoopState.STOPPED
    _assert_park_cooled(manager, park)


@pytest.mark.asyncio
async def test_loop_abort_then_hard_fault_park_releases_stop_wait(store, manager):
    tc = manager.get("temp_controller")
    tc.write_sp(ANNEAL_SP_C)
    _refuse_while_stop_wait(tc)
    probe = _InFlight(tc, SafetyError("setpoint above limit", instrument=tc.name,
                                      requested=400.0, limit=250.0))
    loop = _loop(store, manager)
    park = _ParkRecorder(manager)
    loop.on_park = park

    task = await _abort_mid_step(loop, probe)
    try:
        await asyncio.wait_for(task, timeout=20.0)
    finally:
        probe.release.set()
        task.cancel()

    assert len(park.reasons) == 1 and park.reasons[0].startswith("hard fault: SafetyError")
    _assert_park_cooled(manager, park)


@pytest.mark.asyncio
async def test_loop_run_raising_after_abort_leaves_stop_wait_clear(store, manager):
    """A cancelled run raises out of ``run()``; the wiring's shutdown park follows.

    The loop never parks on this route, so the park that matters is the one the
    campaign wiring takes in its ``except BaseException`` (``park_on_shutdown``,
    which is ``safe_park``) — and it runs after ``run()`` has returned control.
    """
    tc = manager.get("temp_controller")
    tc.write_sp(ANNEAL_SP_C)
    _refuse_while_stop_wait(tc)
    probe = _InFlight(tc, None)
    loop = _loop(store, manager)

    task = asyncio.ensure_future(loop.run())
    try:
        assert await _until(probe.entered.is_set)
        assert loop.abort("operator abort") == CONTROL_APPLIED
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=20.0)
    finally:
        probe.release.set()
        task.cancel()

    assert tc._stop_wait.is_set() is False
    result = safe_park(manager, reason="campaign aborted: CancelledError")
    assert not [e for e in result.errors if e.startswith("temperature")], result.errors
    assert tc.get_sp() == pytest.approx(DEFAULT_SAFE_TEMP_C)
