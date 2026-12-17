"""Pause and Abort reach the campaign's settle phase, production read and sweeps.

``docs/SubAgent docs/campaign_settle_control_spec.md``. Before this, on the
campaign path the settle rounds, the production read and the confirmation sweeps
ran on executors the loop never saw, so an Abort was honoured only after all
three — and the aborted trial was **told to the optimizer** before the rig parked.

Three layers, one section each:

* **Lane A** (T1-T7) — the loop's four hooks: ``abort_requested``, ``attached``,
  ``wait_resumed``, ``wait_aborted``; ``_post_measure`` lets ``AbortedError`` through.
* **Lane B** (T8-T12) — :class:`LoopSettleControl`: gate, sleep, unpaused clock.
* **Lane C** (T13-T16) — end to end through ``run_autonomous_campaign`` and the
  real ``control.json`` watcher.

Plus the two out-of-task defects the operator ruled into this build: **O1** (an
abort before an executor starts was a no-op) and **O2** (an abort during the
post-exchange equilibration was swallowed, and the next round cast).

No rig. Mock managers, a step that blocks on a ``threading.Event`` wherever a
control must land "while a step is in flight" — a timing-based version would be a
coin flip about the ordering under test — and a fake clock wherever time is the
subject.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from softae.analysis.equilibration import RoundFit
from softae.core import autonomous_wiring as wiring
from softae.core import campaign_events
from softae.core.autonomous_loop import (
    CONTROL_APPLIED,
    AutonomousLoop,
    BoardDecision,
    LoopState,
)
from softae.core.autonomous_wiring import CampaignSpec
from softae.core.campaign_events import write_control_request
from softae.core.campaign_settle_control import LoopSettleControl
from softae.core.data_store import DataStore
from softae.core.electrode_allocator import ElectrodeAllocator
from softae.errors import AbortedError
from softae.optimizers import GridSearchOptimizer
from softae.workflows.workflow_executor import WorkflowExecutor
from softae.workflows.workflow_model import Workflow, WorkflowStep

SPACE = {"x": {"type": "float", "low": 0.0, "high": 10.0}}


# ── Fixtures and helpers ─────────────────────────────────────────────────────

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
    """Wait for *predicate*, bounded: a control that never lands looks like a hang."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.002)
    return predicate()


class _Probe:
    """A harmless instrument method that records each call and can block on one.

    Installed as an instance attribute, so ``BaseInstrument.execute``'s
    ``getattr`` dispatches to it on the shared I/O pool: the blocked step holds a
    worker thread while the event loop — and the control watcher on it — stays free.
    """

    def __init__(self, instrument: Any, *, block_at: int | None = None) -> None:
        self.calls: list[str] = []
        self.gate = threading.Event()
        self.block_at = block_at
        instrument.settle_probe = self._call

    def _call(self, label: str = "", **_kw: Any) -> dict[str, Any]:
        self.calls.append(label)
        if self.block_at is not None and len(self.calls) == self.block_at + 1:
            self.gate.wait(timeout=30.0)
        return {"probe": label}

    @staticmethod
    def steps(prefix: str, n: int, instrument: str = "temp_controller") -> list[WorkflowStep]:
        return [WorkflowStep(f"{prefix}_{k}", instrument, "settle_probe",
                             params={"label": f"{prefix}_{k}"}) for k in range(n)]


class _FakeExecutor:
    """Records what the loop asks of it; drives nothing."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.on_pause_hold = None

    def pause(self) -> None:
        self.calls.append("pause")

    def resume(self) -> None:
        self.calls.append("resume")

    def abort(self) -> None:
        self.calls.append("abort")


def _loop(store: DataStore, manager, steps=(), **kw) -> AutonomousLoop:
    run_id = store.start_run("settle_control_test", "{}")
    return AutonomousLoop(
        optimizer=GridSearchOptimizer(SPACE, n_points=kw.pop("n_points", 5)),
        workflow_template=None,
        workflow_builder=kw.pop(
            "workflow_builder", lambda params: Workflow(name="trial", setup=list(steps))),
        manager=manager, data_store=store, run_id=run_id,
        objective_extractor=lambda results: 1.0,
        auto_approve=True, **kw,
    )


def _running_loop(store, manager) -> AutonomousLoop:
    """A loop whose ``abort()`` acts (it is refused outside ``run()``)."""
    loop = _loop(store, manager)
    loop._running = True
    return loop


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t


# ═══════════════════════════════════════════════════════════════════════════
# Lane A — the loop's hooks
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_loop_post_measure_aborted_error_propagates():
    """T1. Swallowed here, an abort would tell the trial its stale pre-settle sweep."""
    loop = AutonomousLoop.__new__(AutonomousLoop)
    loop._iteration = 0
    alerts: list[str] = []
    loop.on_trial_measured_hook_failed = alerts.append

    async def aborted(results):
        raise AbortedError("operator abort during settle_round")

    loop.on_trial_measured = aborted
    with pytest.raises(AbortedError):
        await loop._post_measure({"a": 1})
    assert alerts == []          # an abort is not the hook failing


@pytest.mark.asyncio
async def test_loop_attached_executor_receives_abort(store, manager):
    """T2."""
    loop = _running_loop(store, manager)
    executor = _FakeExecutor()
    with loop.attached(executor, reads_only=True):
        assert loop.abort("stop") == CONTROL_APPLIED
    assert executor.calls == ["abort"]


@pytest.mark.asyncio
async def test_loop_attached_after_abort_raises_before_run(store, manager):
    """T3. A real executor: ``abort()`` on an IDLE one is a no-op (O1), so only
    refusing to register — and so never starting it — keeps the steps from running."""
    probe = _Probe(manager.get("temp_controller"))
    loop = _running_loop(store, manager)
    loop.abort("stop")
    executor = WorkflowExecutor(manager)
    with pytest.raises(AbortedError):
        with loop.attached(executor, reads_only=True):
            await executor.run(Workflow(name="read", setup=_Probe.steps("w", 3)))
    assert probe.calls == []
    assert loop._executor is None


@pytest.mark.asyncio
async def test_loop_attached_reads_only_pause_reaches_executor(store, manager):
    """T4. A reads-only executor is paused at once (no pose gate) and resumed."""
    loop = _running_loop(store, manager)
    executor = _FakeExecutor()
    with loop.attached(executor, reads_only=True):
        assert loop.pause("look") == CONTROL_APPLIED
        assert loop.resume() == CONTROL_APPLIED
    assert executor.calls == ["pause", "resume"]


@pytest.mark.asyncio
async def test_loop_attached_exit_restores_previous_executor(store, manager):
    """T5. Restored on a normal exit and on a raise, with its reads-only flag."""
    loop = _running_loop(store, manager)
    outer, inner = _FakeExecutor(), _FakeExecutor()
    loop._executor = outer
    with loop.attached(inner, reads_only=True):
        assert loop._executor is inner
    assert loop._executor is outer and loop._executor_reads_only is False
    with pytest.raises(RuntimeError):
        with loop.attached(inner, reads_only=True):
            raise RuntimeError("sweep failed")
    assert loop._executor is outer and loop._executor_reads_only is False


@pytest.mark.asyncio
async def test_loop_wait_aborted_returns_on_abort_not_on_resume(store, manager):
    """T6. ``_resume_event`` is set by resume() as well as abort(): it cannot serve."""
    loop = _running_loop(store, manager)
    waiter = asyncio.ensure_future(loop.wait_aborted())
    try:
        loop.pause("look")
        loop.resume()
        await asyncio.sleep(0.05)
        assert not waiter.done()
        loop.abort("stop")
        await asyncio.wait_for(waiter, timeout=2.0)
    finally:
        waiter.cancel()


@pytest.mark.asyncio
async def test_loop_trial_executor_pause_stays_pose_gated(store, manager):
    """T7. A trial executor moves the rig: the pause is NOT forwarded at once.

    It lands at a step boundary through ``_hold_executor_if_quiescent``'s pose
    gate, or at the cycle top — never by this shortcut.
    """
    loop = _running_loop(store, manager)
    executor = _FakeExecutor()
    with loop.attached(executor):
        assert loop.pause("look") == CONTROL_APPLIED
    assert executor.calls == []


# ═══════════════════════════════════════════════════════════════════════════
# Lane B — LoopSettleControl
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_settle_control_sleep_abort_cuts_hour_sleep_raises_aborted(store, manager):
    """T8."""
    loop = _running_loop(store, manager)
    control = LoopSettleControl(loop)
    nap = asyncio.ensure_future(control.sleep(asyncio.sleep, 3600.0))
    await asyncio.sleep(0.05)
    loop.abort("stop")
    with pytest.raises(AbortedError):
        await asyncio.wait_for(nap, timeout=5.0)
    assert control.stage == "settle_sleep"


@pytest.mark.asyncio
async def test_settle_control_gate_paused_holds_until_resume(store, manager):
    """T9. The hold is announced where it lands, with its stage and round."""
    loop = _running_loop(store, manager)
    events: list[tuple[str, dict]] = []
    control = LoopSettleControl(loop, lambda kind, **kw: events.append((kind, kw)))
    loop.pause("look")
    gate = asyncio.ensure_future(control.gate("settle_round", 3))
    try:
        await asyncio.sleep(0.05)
        assert not gate.done()
        loop.resume()
        await asyncio.wait_for(gate, timeout=2.0)
    finally:
        gate.cancel()
    holds = [kw for kind, kw in events if kind == "campaign_pause"]
    assert [(h["phase"], h["stage"], h["round"]) for h in holds] == [
        ("holding", "settle_round", 3)]


@pytest.mark.asyncio
async def test_settle_control_gate_abort_while_paused_raises_aborted(store, manager):
    """T10. An abort is never trapped behind a pause."""
    loop = _running_loop(store, manager)
    control = LoopSettleControl(loop)
    loop.pause("look")
    gate = asyncio.ensure_future(control.gate("production_read"))
    await asyncio.sleep(0.05)
    loop.abort("stop")
    with pytest.raises(AbortedError):
        await asyncio.wait_for(gate, timeout=2.0)


@pytest.mark.asyncio
async def test_settle_control_unpaused_clock_excludes_gate_hold(store, manager):
    """T11. Paused seconds come off the settle clock (Q2)."""
    clock = _Clock()
    loop = _running_loop(store, manager)
    control = LoopSettleControl(loop, clock=clock.now)
    settle_clock = control.unpaused(clock.now)
    clock.t = 10.0
    loop.pause("look")
    gate = asyncio.ensure_future(control.gate("settle_round", 1))
    await asyncio.sleep(0.02)
    clock.t += 100.0
    loop.resume()
    await asyncio.wait_for(gate, timeout=2.0)
    clock.t += 5.0
    assert control.paused_s() == pytest.approx(100.0)
    assert settle_clock() == pytest.approx(15.0)


@pytest.mark.asyncio
async def test_settle_control_unpaused_clock_excludes_executor_hold(store, manager):
    """T12. A real executor holding at a step boundary is timed through ``on_pause_hold``."""
    clock = _Clock()
    probe = _Probe(manager.get("temp_controller"), block_at=0)
    loop = _running_loop(store, manager)
    events: list[tuple[str, dict]] = []
    control = LoopSettleControl(loop, lambda kind, **kw: events.append((kind, kw)),
                                clock=clock.now)
    wf = Workflow(name="round", setup=_Probe.steps("w", 3))
    run = asyncio.ensure_future(control.run(
        "settle_round", WorkflowExecutor(manager), lambda ex: ex.run(wf)))
    try:
        assert await _until(lambda: probe.calls == ["w_0"])
        loop.pause("look")
        probe.gate.set()
        assert await _until(lambda: any(kw.get("detail") == "at a step boundary"
                                        for _, kw in events))
        assert probe.calls == ["w_0"]          # held before the next well
        clock.t += 50.0
        loop.resume()
        await asyncio.wait_for(run, timeout=5.0)
    finally:
        probe.gate.set()
        run.cancel()
    assert probe.calls == ["w_0", "w_1", "w_2"]
    assert control.paused_s() == pytest.approx(50.0)


@pytest.mark.asyncio
async def test_settle_control_run_with_pause_outstanding_holds_before_first_step(
        store, manager):
    """Fix wave (a). A pause requested before the executor was attached reached no
    executor (``loop.pause`` pauses only one registered at that moment), and pausing
    an IDLE one is a no-op that ``run()`` overwrites. So the hold is taken before
    the workflow starts, and resume then runs every step."""
    probe = _Probe(manager.get("temp_controller"))
    loop = _running_loop(store, manager)
    events: list[tuple[str, dict]] = []
    control = LoopSettleControl(loop, lambda kind, **kw: events.append((kind, kw)))
    control.stage, control.round = "settle_round", 2
    wf = Workflow(name="round", setup=_Probe.steps("w", 3))
    loop.pause("look")
    run = asyncio.ensure_future(control.run(
        "settle_round", WorkflowExecutor(manager), lambda ex: ex.run(wf)))
    try:
        assert await _until(lambda: any(kind == "campaign_pause" for kind, _ in events))
        await asyncio.sleep(0.1)
        assert probe.calls == []
        loop.resume()
        await asyncio.wait_for(run, timeout=5.0)
    finally:
        run.cancel()
    assert probe.calls == ["w_0", "w_1", "w_2"]
    holds = [kw for kind, kw in events if kind == "campaign_pause"]
    assert [(h["phase"], h["stage"], h["round"]) for h in holds] == [
        ("holding", "settle_round", 2)]


@pytest.mark.asyncio
async def test_settle_control_run_with_pause_outstanding_abort_runs_no_step(
        store, manager):
    """Fix wave (a). An abort during that hold raises, and no step ever runs."""
    probe = _Probe(manager.get("temp_controller"))
    loop = _running_loop(store, manager)
    control = LoopSettleControl(loop)
    wf = Workflow(name="read", setup=_Probe.steps("w", 3))
    loop.pause("look")
    run = asyncio.ensure_future(control.run(
        "production_read", WorkflowExecutor(manager), lambda ex: ex.run(wf)))
    try:
        await asyncio.sleep(0.1)
        loop.abort("stop")
        with pytest.raises(AbortedError):
            await asyncio.wait_for(run, timeout=5.0)
    finally:
        run.cancel()
    assert probe.calls == []


# ═══════════════════════════════════════════════════════════════════════════
# Lane C — end to end through run_autonomous_campaign and control.json
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
async def connected():
    from softae.drivers.mock_factory import create_mock_manager

    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


@pytest.fixture
def fast_watcher(monkeypatch):
    """The watcher's poll, read at ``open_control_watcher`` call time."""
    monkeypatch.setattr(campaign_events, "DEFAULT_CONTROL_POLL_S", 0.02)


def _settle_spec(**over) -> CampaignSpec:
    base = dict(
        name="settle_control", channels=(21, 22, 23, 24),
        pcb_name="SoftAE_EIS_4Stripe",
        parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0},
                         "vol_p1": {"type": "float", "low": 5.0, "high": 30.0}},
        vol_params=("vol_p0", "vol_p1"), pump_ids=(0, 1), deadvols=(10.0, 30.0),
        time_scale=0.0, budget=2, seed=7,
        equilibration_method="settle", round_period_s=0.01, min_hold_s=0.0,
        max_hold_s=60.0, settle_min_channels=3, rh_stability_pct=None,
    )
    base.update(over)
    return CampaignSpec(**base)


def _never_settling_fits(monkeypatch) -> None:
    """σ climbing by a constant ratio: the phase runs until its ceiling or an abort."""
    n = {"rounds": 0}

    def scripted(raws, channels, **_kw):
        n["rounds"] += 1
        return [RoundFit(channel=int(ch), sigma=1e-4 * (1.5 ** n["rounds"]),
                         r1_ohms=4000.0) for ch in channels]

    monkeypatch.setattr(wiring, "settle_round_fits", scripted)


def _probe_rounds(monkeypatch, probe: _Probe, wells: int = 4) -> None:
    """Every settle round is *wells* probe steps, labelled ``r<round>_<well>``."""
    monkeypatch.setattr(
        wiring, "build_settle_round_workflow",
        lambda spec, channels, i: Workflow(name=f"settle_r{i}",
                                           setup=_Probe.steps(f"r{i}", wells)))


class _Campaign:
    """One campaign run as a task, with its event stream and a control channel."""

    def __init__(self, spec, connected, store: DataStore, *, on_event=None) -> None:
        self.events: list[dict] = []
        self.store = store
        self.run_id: str | None = None
        self.cleared: list[str] = []
        real_clear = store.clear_campaign_checkpoint

        def _clear(name):
            self.cleared.append(name)
            return real_clear(name)

        store.clear_campaign_checkpoint = _clear

        def _on_event(event: dict) -> None:
            self.events.append(event)
            if self.run_id is None and event.get("run_id"):
                self.run_id = event["run_id"]
            if on_event is not None:
                on_event(self, event)

        self.task = asyncio.ensure_future(wiring.run_autonomous_campaign(
            spec, manager=connected, data_store=store, on_event=_on_event))

    def request(self, action: str) -> None:
        write_control_request(self.store.run_dir(self.run_id), action,
                              reason=f"test {action}")

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]

    def acked(self, action: str) -> bool:
        return any(e.get("action") == action and e.get("outcome") == CONTROL_APPLIED
                   for e in self.of("control_ack"))

    async def finish(self, timeout: float = 30.0):
        return await asyncio.wait_for(self.task, timeout=timeout)


def _assert_aborted_untold(campaign: _Campaign, result, *, stage: str) -> dict:
    """The record an aborted settle phase leaves (spec §2.3); returns its event."""
    (aborted,) = campaign.of("settle_aborted")
    assert aborted["stage"] == stage
    assert "settle_outcome" not in aborted
    assert campaign.of("settle_verdict") == []
    assert campaign.of("production_read_failed") == []
    assert campaign.of("production_read_incomplete") == []
    assert campaign.of("result") == [] and campaign.of("result_untold") == []
    assert campaign.of("trial_unmeasured") == []
    assert len(campaign.of("park")) == 1
    assert result.final_state == LoopState.STOPPED.name
    assert result.park_reason
    assert result.history == [] and result.n_trials == 0
    assert campaign.cleared == []          # the resume point is kept
    return aborted


@pytest.mark.asyncio
async def test_campaign_settle_abort_mid_sleep_parks_without_production_read(
        connected, tmp_path, monkeypatch, fast_watcher):
    """T13. An hour-long inter-round sleep is cut within a poll of the request."""
    _never_settling_fits(monkeypatch)
    monkeypatch.setattr(wiring, "build_settle_round_workflow", lambda *a, **k: None)
    reads: list[Any] = []

    async def _read(*a, **kw):
        reads.append(a)
        return {}

    monkeypatch.setattr(wiring, "take_production_read", _read)

    def _abort_after_round_0(campaign, event):
        if event["type"] == "settle_round" and event["round"] == 0:
            campaign.request("abort")

    with DataStore(tmp_path / "proj") as store:
        started = time.monotonic()
        campaign = _Campaign(_settle_spec(round_period_s=3600.0, max_hold_s=7200.0),
                             connected, store, on_event=_abort_after_round_0)
        result = await campaign.finish(timeout=30.0)
        wall = time.monotonic() - started

    aborted = _assert_aborted_untold(campaign, result, stage="settle_sleep")
    assert aborted["rounds_completed"] == 1
    assert reads == []
    assert wall < 30.0


@pytest.mark.asyncio
async def test_campaign_settle_abort_mid_round_measures_no_further_wells(
        connected, tmp_path, monkeypatch, fast_watcher):
    """T14. The in-flight well finishes; the round executor refuses the next one."""
    _never_settling_fits(monkeypatch)
    probe = _Probe(connected.get("temp_controller"), block_at=1)
    _probe_rounds(monkeypatch, probe)

    with DataStore(tmp_path / "proj") as store:
        campaign = _Campaign(_settle_spec(), connected, store)
        try:
            assert await _until(lambda: probe.calls == ["r0_0", "r0_1"], timeout=30.0)
            campaign.request("abort")
            assert await _until(lambda: campaign.acked("abort"))
            probe.gate.set()
            result = await campaign.finish()
        finally:
            probe.gate.set()
            campaign.task.cancel()

    aborted = _assert_aborted_untold(campaign, result, stage="settle_round")
    assert probe.calls == ["r0_0", "r0_1"]
    assert aborted["round"] == 0 and aborted["rounds_completed"] == 0


@pytest.mark.asyncio
async def test_campaign_settle_pause_resumes_same_round_paused_s_excluded(
        connected, tmp_path, monkeypatch, fast_watcher):
    """T15. Paused at the gate before round 1; round 1 runs only after resume, and
    the paused seconds are in ``paused_s`` and not in ``held_s`` (Q2)."""
    _never_settling_fits(monkeypatch)
    probe = _Probe(connected.get("temp_controller"))
    _probe_rounds(monkeypatch, probe)
    pause_s = 1.5

    def _pause_after_round_0(campaign, event):
        if event["type"] == "settle_round" and event["round"] == 0:
            campaign.request("pause")

    def _holding():
        return [e for e in campaign.of("campaign_pause") if e.get("phase") == "holding"]

    with DataStore(tmp_path / "proj") as store:
        campaign = _Campaign(_settle_spec(round_period_s=0.3, max_hold_s=0.9, budget=1),
                             connected, store, on_event=_pause_after_round_0)
        try:
            assert await _until(lambda: bool(_holding()), timeout=30.0)
            await asyncio.sleep(pause_s)
            assert [c for c in probe.calls if c.startswith("r1_")] == []
            campaign.request("resume")
            result = await campaign.finish()
        finally:
            campaign.task.cancel()

    (hold,) = _holding()
    assert (hold["stage"], hold["round"]) == ("settle_round", 1)
    rounds = [int(c[1:].split("_")[0]) for c in probe.calls]
    assert rounds[:8] == [0] * 4 + [1] * 4       # same round resumed, not restarted
    assert rounds == sorted(rounds)
    (verdict,) = campaign.of("settle_verdict")
    assert verdict["paused_s"] >= pause_s - 0.1
    assert verdict["held_s"] < 0.9 + 0.7          # the pause is not in held_s
    assert result.n_trials == 1 and not campaign.of("park")


def _probe_production_read(monkeypatch, probe: _Probe, wells: int = 4) -> list:
    """A production read that runs *wells* probe steps on the executor it is given."""
    calls: list = []

    async def _read(spec, channels, *, executor, **kw):
        calls.append(list(channels))
        await executor.run(Workflow(name="production", setup=_Probe.steps("pr", wells)))
        return {int(ch): {"fake": "production"} for ch in channels}

    monkeypatch.setattr(wiring, "take_production_read", _read)
    return calls


@pytest.mark.asyncio
async def test_campaign_abort_during_production_read_not_told_not_fallback(
        connected, tmp_path, monkeypatch, fast_watcher):
    """T16. Not a failed read, no fallback to the last settle round, nothing told."""
    _never_settling_fits(monkeypatch)
    probe = _Probe(connected.get("temp_controller"), block_at=1)
    _probe_production_read(monkeypatch, probe)

    with DataStore(tmp_path / "proj") as store:
        # Real mock settle rounds, so a fallback to the last one is available.
        campaign = _Campaign(_settle_spec(max_hold_s=0.05), connected, store)
        try:
            assert await _until(lambda: probe.calls == ["pr_0", "pr_1"], timeout=30.0)
            campaign.request("abort")
            assert await _until(lambda: campaign.acked("abort"))
            probe.gate.set()
            result = await campaign.finish()
        finally:
            probe.gate.set()
            campaign.task.cancel()

    assert campaign.of("settle_round"), "premise: the settle rounds ran"
    _assert_aborted_untold(campaign, result, stage="production_read")
    assert probe.calls == ["pr_0", "pr_1"]


@pytest.mark.asyncio
async def test_campaign_abort_in_last_production_well_drops_trial(
        connected, tmp_path, monkeypatch, fast_watcher):
    """Q5. The read *returns* (the abort hit its last well): the trial is still dropped."""
    _never_settling_fits(monkeypatch)
    probe = _Probe(connected.get("temp_controller"), block_at=3)
    _probe_production_read(monkeypatch, probe)

    with DataStore(tmp_path / "proj") as store:
        campaign = _Campaign(_settle_spec(max_hold_s=0.05), connected, store)
        try:
            assert await _until(lambda: len(probe.calls) == 4, timeout=30.0)
            campaign.request("abort")
            assert await _until(lambda: campaign.acked("abort"))
            probe.gate.set()
            result = await campaign.finish()
        finally:
            probe.gate.set()
            campaign.task.cancel()

    _assert_aborted_untold(campaign, result, stage="production_read")
    assert probe.calls == ["pr_0", "pr_1", "pr_2", "pr_3"]


@pytest.mark.asyncio
async def test_campaign_abort_during_confirmation_sweep_not_told(
        connected, tmp_path, monkeypatch, fast_watcher):
    """Q4, on a campaign with no settle phase. The abort lands in the one (and
    last) confirmation sweep, which then completes: attached and checked, the
    trial is dropped rather than told."""
    probe = _Probe(connected.get("temp_controller"), block_at=0)
    monkeypatch.setattr(wiring, "reject_signature", lambda report: "suspect")
    monkeypatch.setattr(wiring, "MAX_CONFIRMATION_SWEEPS", 1)
    monkeypatch.setattr(
        wiring, "build_confirmation_workflow",
        lambda spec, channel, attempt: Workflow(
            name=f"confirm_ch{channel}", setup=_Probe.steps(f"confirm{attempt}", 1)))
    spec = CampaignSpec(
        # One channel, so this sweep is the last confirmation the trial runs: a
        # second channel's gate would catch the abort and mask the attach.
        name="confirm_abort", channels=(21,), pcb_name="SoftAE_EIS_4Stripe",
        parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0},
                         "vol_p1": {"type": "float", "low": 5.0, "high": 30.0}},
        vol_params=("vol_p0", "vol_p1"), pump_ids=(0, 1), deadvols=(10.0, 30.0),
        time_scale=0.0, budget=2, seed=7)

    with DataStore(tmp_path / "proj") as store:
        campaign = _Campaign(spec, connected, store)
        try:
            assert await _until(lambda: probe.calls == ["confirm1_0"], timeout=30.0)
            campaign.request("abort")
            assert await _until(lambda: campaign.acked("abort"))
            probe.gate.set()
            result = await campaign.finish()
        finally:
            probe.gate.set()
            campaign.task.cancel()

    assert probe.calls == ["confirm1_0"]
    assert campaign.of("result") == [] and campaign.of("result_untold") == []
    assert campaign.of("settle_aborted") == []         # no settle phase here
    assert len(campaign.of("park")) == 1
    assert result.history == [] and result.n_trials == 0


# ═══════════════════════════════════════════════════════════════════════════
# O1 / O2 — no dispense after an operator abort
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_loop_run_workflow_abort_before_start_raises_no_step_runs(store, manager):
    """O1. ``executor.abort()`` on an IDLE executor was a no-op; the guard was dead."""
    probe = _Probe(manager.get("temp_controller"))
    loop = _running_loop(store, manager)
    loop.abort("stop")
    with pytest.raises(AbortedError):
        await loop._run_workflow(Workflow(name="cast", setup=_Probe.steps("cast", 3)))
    assert probe.calls == []
    assert loop._executor is None


def _exchange_campaign(store, manager, probe: _Probe, *, equilibration):
    """Board capacity 1: round 1 casts on board 0, round 2 must exchange first."""
    cast_builds: list[list[int]] = []
    suggestions: list[int] = []
    parks: list[str] = []

    def _cast(batch, channels):
        cast_builds.append(list(channels))
        return Workflow(name="cast", setup=_Probe.steps(f"cast{len(cast_builds)}", 2))

    loop = AutonomousLoop(
        optimizer=GridSearchOptimizer(SPACE, n_points=5),
        workflow_template=Workflow(name="unused"),
        manager=manager, data_store=store,
        run_id=store.start_run("exchange_abort", "{}"),
        objective_extractor=lambda results: 1.0, auto_approve=True,
        max_iterations=3,
        electrode_allocator=ElectrodeAllocator(capacity=1),
        placement_workflow_builder=_cast,
        placement_objective_extractor=lambda cache, ch, params: 1.0,
        on_board_exchange=lambda board: BoardDecision.PROCEED,
        equilibration_builder=equilibration, track_occupancy=True,
    )
    loop.on_suggestion = lambda i, params: suggestions.append(i)
    loop.on_park = parks.append
    return loop, cast_builds, suggestions, parks


@pytest.mark.asyncio
async def test_loop_abort_during_exchange_equilibration_no_cast_parks_untold(
        store, manager):
    """O2, end to end. An abort during the post-exchange equilibration ends the run
    through the existing park: no further suggestion, no further cast step, and
    nothing told beyond the round that completed before it."""
    probe = _Probe(manager.get("temp_controller"))
    loop, cast_builds, suggestions, parks = _exchange_campaign(
        store, manager, probe,
        equilibration=lambda: Workflow(name="equilibrate",
                                       setup=_Probe.steps("equil", 3)))
    probe.block_at = 2              # cast1_0, cast1_1, then equil_0 blocks

    task = asyncio.ensure_future(loop.run())
    try:
        assert await _until(lambda: probe.calls[-1:] == ["equil_0"])
        assert loop.abort("operator abort mid-exchange") == CONTROL_APPLIED
        probe.gate.set()
        await asyncio.wait_for(task, timeout=20.0)
    finally:
        probe.gate.set()
        task.cancel()

    assert probe.calls == ["cast1_0", "cast1_1", "equil_0"]
    assert cast_builds == [[1]]                     # no second cast was even built
    assert suggestions == [0]                       # no second suggestion
    assert len(loop._optimizer.history) == 1        # only round 1 was told
    assert loop.iteration == 1
    assert parks == ["operator abort mid-exchange"]
    assert loop.state is LoopState.STOPPED


@pytest.mark.asyncio
async def test_loop_exchange_board_abort_with_non_abort_failure_returns_false(
        store, manager):
    """O2. Under the hold flags an aborted step may fail with something else; the
    swallowed failure must not read as a completed exchange."""
    probe = _Probe(manager.get("temp_controller"))
    loop, *_ = _exchange_campaign(
        store, manager, probe, equilibration=lambda: Workflow(name="equilibrate"))
    loop._running = True

    async def _failing(wf, **_kw):
        loop.abort("operator abort")
        raise RuntimeError("temp controller refused: stop_wait set")

    loop._run_workflow = _failing
    loop._allocator.allocate(1)              # board 0 is now full
    assert await loop._exchange_board() is False
    assert loop.state is LoopState.STOPPED


@pytest.mark.asyncio
async def test_exchange_board_executor_self_abort_does_not_cast(store, manager):
    """Fix wave (b). The equilibration's executor aborts ITSELF (as
    ``_hold_for_operator`` does after ``_park_unattended``) with no operator abort:
    the exchange is not a completed one. Every trial path treats that
    ``AbortedError`` as STOPPED; so does this one — no suggestion, no cast, and no
    second park from the loop on top of the executor's own."""
    probe = _Probe(manager.get("temp_controller"))
    loop, cast_builds, suggestions, parks = _exchange_campaign(
        store, manager, probe,
        equilibration=lambda: Workflow(name="equilibrate",
                                       setup=_Probe.steps("equil", 3)))
    probe.block_at = 2              # cast1_0, cast1_1, then equil_0 blocks

    task = asyncio.ensure_future(loop.run())
    try:
        assert await _until(lambda: probe.calls[-1:] == ["equil_0"])
        loop._executor.abort()      # the executor's own abort, not loop.abort()
        probe.gate.set()
        await asyncio.wait_for(task, timeout=20.0)
    finally:
        probe.gate.set()
        task.cancel()

    assert loop.abort_requested is False
    assert probe.calls == ["cast1_0", "cast1_1", "equil_0"]
    assert cast_builds == [[1]]                     # no second cast was built
    assert suggestions == [0]                       # no second suggestion
    assert len(loop._optimizer.history) == 1
    assert parks == []
    assert loop.state is LoopState.STOPPED
