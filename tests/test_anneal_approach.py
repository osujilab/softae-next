"""An anneal whose approach never reaches the band refuses before the hold (ruling Q1: park).

Before, ``wait`` gave up after 900 s and returned nothing, and the hold started
wherever PV was: up to 5 °C off target counted as cure, recorded only as
``in_band=False`` (trust_wave_spec.md §1). Now ``wait`` returns whether it arrived,
and ``anneal`` raises ``SafetyError`` on a timed-out approach **before** the hold, so
no off-target time is ever counted, with the setpoint restored all the same. The
ceiling depends on the direction, read once from PV: the rig is heater-only, so a
descent gets the long one.

Driver tests run the **real** ``AsyncTempController`` with only its Modbus surface
stubbed (``test_autonomous_wiring.py``'s pattern), because the thing under test is the
real ``wait``/``anneal``. The end-to-end test runs the mock rig through the real
executor and loop, with :attr:`MockTempController.never_arrives` as the injected
"never arrives".
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from softae.drivers import contracts
from softae.drivers.async_temp_controller import (
    ANNEAL_APPROACH_TIMEOUT_S,
    ANNEAL_DESCENT_TIMEOUT_S,
    ASCENDING,
    DESCENDING,
    IN_BAND,
    AsyncTempController,
    anneal_direction,
)
from softae.drivers.mock_temp_controller import MockTempController
from softae.errors import SafetyError


class _Stub(AsyncTempController):
    """The real driver, with get/write of SP and PV in memory."""

    def get_sp(self) -> float:
        return self.sp

    def get_pv(self, n_avg: int = 1) -> float:
        return self.pv

    def write_sp(self, T_SP: float, print_flag: int = 1) -> None:
        self.sp = float(T_SP)


def _controller(sp: float = 25.0, pv: float = 25.0):
    tc = _Stub(name="temp_controller", config={})
    tc.sp, tc.pv = sp, pv
    seen: list[tuple[str, dict]] = []
    tc.on_event = lambda kind, payload: seen.append((kind, payload))
    return tc, seen


@pytest.fixture
def holds(monkeypatch):
    """Record every hold that starts, and end it at once."""
    started: list[float] = []

    def _hold(_tc, hold_s, *_a, **_k):
        started.append(hold_s)
        return SimpleNamespace(held_s=hold_s, n_samples=1, excursion_C=0.0,
                               n_warn=0, aborted=False, rh=None)

    monkeypatch.setattr(contracts, "run_anneal_hold", _hold)
    return started


def _record_wait_timeout(tc, monkeypatch, *, arrives: bool, pv_after=None):
    """Replace ``wait`` with one that records the ceiling it was given."""
    asked: list[float] = []

    def _wait(self, within, equilibration_time=0, timeout=900):
        asked.append(timeout)
        if pv_after is not None:
            self.pv = pv_after
        return arrives

    monkeypatch.setattr(type(tc), "wait", _wait)
    return asked


# ── wait: the outcome is returned, never raised ─────────────────────────────

def test_temp_wait_timeout_returns_false():
    tc, seen = _controller(sp=110.0, pv=60.0)
    assert tc.wait(within=1.0, timeout=0) is False
    assert [k for k, _ in seen] == ["temp_wait_timeout"]


def test_temp_wait_reached_returns_true():
    tc, seen = _controller(sp=110.0, pv=110.4)
    assert tc.wait(within=1.0, timeout=0) is True
    assert [k for k, _ in seen] == ["temp_wait_reached"]


def test_temp_wait_aborted_returns_false():
    tc, seen = _controller(sp=110.0, pv=60.0)
    tc._stop_wait.set()
    assert tc.wait(within=1.0, timeout=900) is False
    assert [k for k, _ in seen] == ["temp_wait_aborted"]


# ── direction, read once ────────────────────────────────────────────────────

@pytest.mark.parametrize("target, pv, expected", [
    (110.0, 25.0, ASCENDING),
    (25.0, 110.0, DESCENDING),
    (110.0, 109.5, IN_BAND),
    (110.0, 111.0, IN_BAND),
    (110.0, float("nan"), ASCENDING),
], ids=["heating", "cooling", "in_band_below", "in_band_edge", "unreadable"])
def test_anneal_direction_from_starting_pv_expected(target, pv, expected):
    assert anneal_direction(target, pv, 1.0) == expected


# ── anneal: a timed-out approach refuses before the hold ───────────────────

def test_anneal_ascending_approach_timeout_raises_before_hold(holds):
    """The real wait, a zero ceiling, PV stuck 50 °C short: nothing is cured."""
    tc, seen = _controller(sp=25.0, pv=60.0)

    with pytest.raises(SafetyError) as info:
        tc.anneal(110.0, 7200.0, approach_timeout_s=0.0)

    kinds = [k for k, _ in seen]
    assert kinds == ["anneal_started", "temp_wait_timeout", "anneal_approach_failed",
                     "anneal_restored"]
    assert "anneal_hold_started" not in kinds
    assert holds == []                                # the hold never started
    assert tc.sp == 25.0                              # restored all the same
    message = str(info.value)
    assert "anneal approach timed out" in message and "(ascending)" in message
    assert "PV 60.0 °C vs target 110.0 °C" in message
    assert dict(seen)["anneal_approach_failed"]["direction"] == ASCENDING


def test_anneal_ascending_approach_uses_approach_timeout(holds, monkeypatch):
    tc, _ = _controller(sp=25.0, pv=25.0)
    asked = _record_wait_timeout(tc, monkeypatch, arrives=True, pv_after=110.0)
    tc.anneal(110.0, 60.0, approach_timeout_s=321.0, descent_timeout_s=9999.0)
    assert asked == [321.0]
    assert holds == [60.0]


def test_anneal_descending_approach_uses_descent_timeout(holds, monkeypatch):
    tc, _ = _controller(sp=150.0, pv=150.0)
    asked = _record_wait_timeout(tc, monkeypatch, arrives=True, pv_after=110.0)
    tc.anneal(110.0, 60.0, approach_timeout_s=321.0, descent_timeout_s=9999.0)
    assert asked == [9999.0]
    assert holds == [60.0]


def test_anneal_default_ceilings_are_asymmetric(holds, monkeypatch):
    """Heater-only rig: a descent is passive, so its default is far longer."""
    up, _ = _controller(sp=25.0, pv=25.0)
    asked_up = _record_wait_timeout(up, monkeypatch, arrives=True)
    up.anneal(110.0, 1.0)
    down, _ = _controller(sp=150.0, pv=150.0)
    down.anneal(110.0, 1.0)
    assert asked_up == [ANNEAL_APPROACH_TIMEOUT_S, ANNEAL_DESCENT_TIMEOUT_S]
    assert ANNEAL_DESCENT_TIMEOUT_S > ANNEAL_APPROACH_TIMEOUT_S


def test_anneal_descending_approach_timeout_raises_naming_descending(holds, monkeypatch):
    tc, seen = _controller(sp=150.0, pv=150.0)
    _record_wait_timeout(tc, monkeypatch, arrives=False, pv_after=130.0)
    with pytest.raises(SafetyError, match=r"\(descending\)"):
        tc.anneal(110.0, 60.0)
    assert holds == []
    assert tc.sp == 150.0
    assert "anneal_hold_started" not in [k for k, _ in seen]


def test_anneal_reached_hold_payload_carries_direction_and_approach_s(holds):
    tc, seen = _controller(sp=25.0, pv=110.2)
    tc.anneal(110.0, 60.0)
    payload = dict(seen)["anneal_hold_started"]
    assert payload["direction"] == IN_BAND
    assert isinstance(payload["approach_s"], float) and payload["approach_s"] >= 0.0
    assert payload["in_band"] is True


def test_anneal_aborted_approach_not_reported_as_timeout(holds, monkeypatch):
    """An abort keeps its existing path: no approach refusal; the hold's own abort ends it."""
    tc, seen = _controller(sp=25.0, pv=60.0)

    def _aborting_wait(self, within, equilibration_time=0, timeout=900):
        self._stop_wait.set()
        return False

    monkeypatch.setattr(type(tc), "wait", _aborting_wait)
    tc.anneal(110.0, 60.0)                            # no SafetyError

    kinds = [k for k, _ in seen]
    assert "anneal_approach_failed" not in kinds
    assert holds == [60.0]                            # reached, exactly as before


def test_anneal_wait_override_returning_none_keeps_pre_ruling_behaviour(holds, monkeypatch):
    """Only an explicit False is a timeout; a stubbed wait that returns None is not one."""
    tc, _ = _controller(sp=25.0, pv=60.0)
    monkeypatch.setattr(type(tc), "wait", lambda self, **kw: None)
    tc.anneal(110.0, 60.0)
    assert holds == [60.0]


# ── the mock mirrors it ─────────────────────────────────────────────────────

def test_mock_wait_reached_returns_true():
    assert MockTempController().wait(within=1.0) is True


def test_mock_anneal_never_arrives_raises_before_hold_and_restores():
    mock = MockTempController()
    mock.never_arrives = True
    with capture_logs() as logs, pytest.raises(SafetyError, match="approach timed out"):
        mock.anneal(110.0, 60.0)
    events = [e["event"] for e in logs]
    assert "anneal_hold_start" not in events
    assert "anneal_approach_timed_out" in events
    assert mock.get_sp() == 25.0


def test_mock_anneal_aborted_approach_not_reported_as_timeout():
    mock = MockTempController()
    mock._stop_wait.set()
    mock.anneal(110.0, 60.0)                          # returns, as it always has
    assert mock.get_sp() == 25.0


# ── end to end: mock rig, real executor, real loop ──────────────────────────

@pytest.fixture()
def store_with_run(tmp_path: Path):
    from softae.core.data_store import DataStore

    with DataStore(tmp_path / "proj") as ds:
        yield ds, ds.start_run("anneal_approach", "{}")


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", [{}, {"channel": "3"}], ids=["campaign_level", "channel_tagged"])
async def test_loop_anneal_approach_timeout_through_real_executor_parks_first_trial(
        store_with_run, tags):
    """Approach never arrives: no hold, heater restored, parked on trial one, no re-cast.

    The cast stand-in is a real mock-syringe dispense before the anneal, so "nothing
    is re-cast" is counted on the instrument rather than inferred from the loop.
    The anneal step carries ``retry = 1`` so the executor's no-retry guard is on the
    path as well as the loop's ``__cause__`` read.
    """
    from softae.core.autonomous_loop import AutonomousLoop, LoopState
    from softae.drivers.factory import create_manager
    from softae.optimizers import GridSearchOptimizer
    from softae.workflows.workflow_model import Workflow, WorkflowStep

    store, run_id = store_with_run
    manager = create_manager(mock=True)
    await manager.connect_all()
    try:
        temp = manager.get("temp_controller")
        assert isinstance(temp, MockTempController)
        temp.never_arrives = True
        rest_sp = temp.get_sp()

        syringe = manager.get("syringe")
        casts = {"n": 0}
        real_pump = syringe.single_pump

        def counting_pump(**kw):
            casts["n"] += 1
            return real_pump(**kw)

        syringe.single_pump = counting_pump
        workflow = Workflow(name="trial", loop_steps=[
            WorkflowStep(name="cast", instrument="syringe", method="single_pump",
                         params={"res_vol": 1000.0, "ID": 0, "rate": 100.0,
                                 "dispense_vol": 1.0}, tags=dict(tags)),
            WorkflowStep(name="anneal_all", instrument="temp_controller",
                         method="anneal", retry=1,
                         params={"target_temp_C": 110.0, "hold_time_s": 60.0},
                         tags=dict(tags)),
        ])

        def extractor(_results):
            raise AssertionError("a refused trial must not reach analyze")

        loop = AutonomousLoop(
            optimizer=GridSearchOptimizer(
                {"x": {"type": "float", "low": 0.0, "high": 1.0}}, n_points=5),
            workflow_template=workflow, manager=manager, data_store=store,
            run_id=run_id, objective_extractor=extractor, auto_approve=True,
            park_after_failed_trials=3,
        )
        with capture_logs() as logs:
            await loop.run()

        events = [e["event"] for e in logs]
        assert events.count("anneal_start") == 1          # annealed once, never retried
        assert "anneal_hold_start" not in events           # no off-target cure
        assert temp.get_sp() == rest_sp                    # heater restored
        assert casts["n"] == 1                             # nothing re-cast
        assert loop.state is LoopState.STOPPED
        assert loop.iteration == 0 and loop.consecutive_failures == 0
        reason = loop.park_reason or ""
        assert reason.startswith("hard fault: SafetyError: ")
        assert "anneal approach timed out" in reason and "(ascending)" in reason
    finally:
        await manager.disconnect_all()
