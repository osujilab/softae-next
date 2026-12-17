"""§2.5(b): pause, resume and abort reach an adoption read through ``control.json``.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.5(b), §7 (Q13 reversed).
Every request is written to the run's ``control.json`` by
:func:`~softae.core.campaign_events.write_control_request`, as ``softae-campaign
control`` and the GUI bar write it, and its answer is read back from the run's
``events.jsonl`` with :func:`~softae.core.campaign_events.ack_answers_request`, as
they read it. Mock rig, ``tmp_path`` stores, fake settle clock; the watcher's poll is
shortened to 10 ms. The adoption under test is a hand-cast run A's (the shortest
route to a plan), read by ``run_adoption`` directly, by ``run_read``, or by the
``softae-campaign-handcast measure`` CLI.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_adopt_control as actl
from softae.core import campaign_handcast as core
from softae.core.campaign_discovery import latency_notes
from softae.core.campaign_events import (
    CONTROL_PRE_EXISTING,
    ack_answers_request,
    read_events,
    write_control_request,
)
from softae.core.campaign_handcast_plan import plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from softae.workflows.workflow_executor import WorkflowExecutor
from tests.support.handcast_fixtures import (
    PLAIN_WELLS,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

#: Fake seconds a pause is held for: past the sheet's 3000 s ceiling on its own.
PAUSE_S = 10_000.0
#: Real seconds a request may take to be answered before the test fails.
ACK_BUDGET_S = 10.0
FIRST_READ = "production_measure_eis_ch1"


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(actl, "CONTROL_POLL_S", 0.01)


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def store(tmp_path):
    with DataStore(tmp_path / "proj") as s:
        make_board(s)
        yield s


class Rig:
    """One read on the mock rig, with control requests scripted at named points.

    ``hooks`` maps a point to a callable taking this rig: ``("event", type, phase)``
    (sync, inside ``on_event``), ``("sleep", n)`` after the n-th settle sleep (which
    follows round n-1: rounds start with the phase, no pre-round wait) and
    ``("step", name)`` after a workflow step (both async). Each fires once.
    Steps, setpoint writes, parks and the run's events share one ordered :attr:`log`.
    """

    def __init__(self, clock: Any) -> None:
        self.clock = clock
        self.log: list[dict[str, Any]] = []
        self.hooks: dict[tuple, Callable] = {}
        self.run_dir: Path | None = None        # set when the watcher opens
        self.store: Any = None
        self.n_sleeps = 0

    @property
    def events(self) -> list[dict[str, Any]]:
        return [e for e in self.log if not e["type"].startswith("_")]

    def of(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.log if e["type"] == event_type]

    def on_event(self, event: dict[str, Any]) -> None:
        self.log.append(event)
        hook = self.hooks.pop(("event", event["type"], event.get("phase")), None)
        if hook is not None:
            hook(self)

    def request(self, action: str, run_dir: Path | None = None):
        return write_control_request(run_dir or self.run_dir, action, requested_by="test")

    async def answered(self, request) -> dict[str, Any]:
        """The ``control_ack`` on disk that answers *request*, as the GUI matches it."""
        return await self.on_disk(lambda e: e.get("type") == "control_ack"
                                  and ack_answers_request(e, request))

    async def on_disk(self, match: Callable[[dict], bool]) -> dict[str, Any]:
        deadline = time.monotonic() + ACK_BUDGET_S
        while True:
            for record in read_events(self.run_dir)[0]:
                if match(record):
                    return record
            assert time.monotonic() < deadline, "nothing matching on the run's stream"
            await asyncio.sleep(0.01)

    async def sleep(self, seconds: float) -> None:
        await self.clock.sleep(seconds)
        self.n_sleeps += 1
        hook = self.hooks.pop(("sleep", self.n_sleeps), None)
        if hook is not None:
            await hook(self)

    async def after_step(self, name: str) -> None:
        self.log.append({"type": "_step", "name": name})
        hook = self.hooks.pop(("step", name), None)
        if hook is not None:
            await hook(self)


@pytest.fixture
def rig(fake_clock, monkeypatch):
    """The scripted rig: every step, setpoint write and park logged in order."""
    from softae.core import shutdown
    from softae.drivers.mock_rh_controller import MockRHController
    from softae.drivers.mock_temp_controller import MockTempController

    the_rig = Rig(fake_clock)
    real_step, real_park = WorkflowExecutor._run_step, shutdown.park_on_shutdown
    real_open = actl.AdoptionControl.open

    async def _step(self, step, *a, **k):
        result = await real_step(self, step, *a, **k)
        await the_rig.after_step(step.name)
        return result

    def _park(manager, reason):
        temp = manager.get("temp_controller")
        the_rig.log.append({"type": "_park", "reason": reason,
                            "stop_wait_set": temp._stop_wait.is_set()})
        return real_park(manager, reason)

    def _open(self, run_dir, **kw):
        the_rig.run_dir = Path(run_dir)
        return real_open(self, run_dir, **kw)

    for cls, name in ((MockTempController, "write_sp"), (MockRHController, "set_setpoint")):
        def _write(self, *a, _real=getattr(cls, name), _name=name, **k):
            the_rig.log.append({"type": "_write", "what": _name})
            return _real(self, *a, **k)

        monkeypatch.setattr(cls, name, _write)
    monkeypatch.setattr(WorkflowExecutor, "_run_step", _step)
    monkeypatch.setattr(shutdown, "park_on_shutdown", _park)
    monkeypatch.setattr(actl.AdoptionControl, "open", _open)
    yield the_rig
    # A scripted request that never fired would let its test pass on a run nobody
    # controlled.
    assert not the_rig.hooks, f"scripted points never reached: {sorted(the_rig.hooks)}"


def _read(tmp_path, store, chemistry, rig: Rig, *, via_run_read: bool = False,
          sheet_kw: dict[str, Any] | None = None):
    """Register run A on the mock rig, then read it (run B). Returns ``(run_a, result)``.

    ``sheet_kw`` goes to :func:`sheet_text` (e.g. ``min_hold_s``, ``rh_band_pct``).
    """
    from softae.drivers.factory import create_manager

    chem, sols = chemistry
    sheet = load_sheet(write_sheet(tmp_path / "s.toml",
                                   sheet_text(PLAIN_WELLS, **(sheet_kw or {}))))
    rig.store = store

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        manager.get("syringe").set_head_state(True)
        try:
            run_a = await core.run_handcast_register(
                plan_handcast(sheet, store, chem=chem, sols=sols),
                manager=manager, data_store=store)
            adoption = core.plan_read(sheet, store, run_a)
            assert adoption.ok, adoption.refusals
            kw = dict(manager=manager, data_store=store, on_event=rig.on_event,
                      sleep=rig.sleep, now=rig.clock.now)
            if via_run_read:
                return run_a, await core.run_read(sheet, adoption, **kw)
            return run_a, await adopt.run_adoption(sheet.spec, adoption, **kw)
        finally:
            await manager.disconnect_all()

    return asyncio.run(_go())


def _run_a(store) -> str:
    return next(r["run_id"] for r in store.query_runs()
                if r["workflow_mode"] != adopt.ADOPT_MODE)


def _run_b(store) -> str:
    return next(r["run_id"] for r in store.query_runs()
                if r["workflow_mode"] == adopt.ADOPT_MODE)


def _settle_sidecar(rig: Rig) -> dict[str, Any]:
    return json.loads((rig.run_dir / "settle.json").read_text(encoding="utf-8"))[0]


def _phase(name: str) -> Callable[[dict], bool]:
    return lambda e: e["type"] == actl.PAUSE_EVENT and e.get("phase") == name


def _between(log: list[dict], first: Callable, last: Callable) -> list[dict]:
    i = next(k for k, e in enumerate(log) if first(e))
    j = next(k for k, e in enumerate(log) if k > i and last(e))
    return log[i + 1:j]


async def _pause(rig: Rig) -> None:
    answer = await rig.answered(rig.request("pause"))
    assert answer["outcome"] == "applied", answer


async def _abort(rig: Rig) -> None:
    await rig.answered(rig.request("abort"))


def _resume_on_hold(held_for_s: float = 0.0) -> Callable[[Rig], None]:
    def _hook(rig: Rig) -> None:
        rig.clock.t += held_for_s           # time that passes while held
        rig.request("resume")
    return _hook


# ── a run nobody controls, and a request already on disk ─────────────────────

def test_adopt_no_control_request_run_unchanged(tmp_path, store, chemistry, rig):
    _run_a_id, result = _read(tmp_path, store, chemistry, rig)
    assert result.status == "done" and result.n_measured == 4
    assert store.run_outcome(result.run_id)["status"] == "done"
    assert rig.run_dir is not None                     # the watcher did open
    assert not rig.of("control_ack") and not rig.of(actl.PAUSE_EVENT)
    assert not rig.of("_park") and not rig.of("park")
    assert "paused_s" not in _settle_sidecar(rig)
    rounds = [e["round"] for e in rig.of("settle_round")]
    assert rounds and rounds == list(range(len(rounds)))
    assert rig.of("settle_verdict")[0]["held_s"] == pytest.approx(rig.clock.t)


def test_adopt_pre_existing_control_request_ignored(tmp_path, store, chemistry, rig):
    rig.hooks[("event", "run_started", None)] = lambda r: r.request(
        "abort", r.store.run_dir(r.of("run_started")[-1]["run_id"]))
    _run_a_id, result = _read(tmp_path, store, chemistry, rig)
    acks = rig.of("control_ack")
    assert [(a["action"], a["outcome"]) for a in acks] == [("abort", CONTROL_PRE_EXISTING)]
    assert result.status == "done" and not rig.of("_park")


# ── pause ────────────────────────────────────────────────────────────────────

def test_adopt_mock_pause_during_settle_no_setpoint_write_resume_continues_round_index(
        tmp_path, store, chemistry, rig):
    rig.hooks[("sleep", 1)] = _pause
    rig.hooks[("event", actl.PAUSE_EVENT, "holding")] = _resume_on_hold()
    _run_a_id, result = _read(tmp_path, store, chemistry, rig)

    assert result.status == "done"
    pauses = rig.of(actl.PAUSE_EVENT)
    assert [e["phase"] for e in pauses] == ["requested", "holding", "resumed"]
    assert (pauses[1]["stage"], pauses[1]["round"]) == ("settle_round", 1)
    assert [a["outcome"] for a in rig.of("control_ack")] == ["applied", "applied"]
    held = _between(rig.log, _phase("requested"), _phase("resumed"))
    assert not [e for e in held if e["type"] in ("_write", "_park", "_step", "park")], held
    rounds = [e["round"] for e in rig.of("settle_round")]
    assert rounds == list(range(len(rounds)))          # none skipped, none repeated
    resumed_at = rig.log.index(pauses[2])
    assert next(e for e in rig.log[resumed_at:] if e["type"] == "settle_round")["round"] == 1


def test_adopt_mock_pause_excluded_from_settle_clock_paused_s_recorded(
        tmp_path, store, chemistry, rig):
    rig.hooks[("sleep", 1)] = _pause
    rig.hooks[("event", actl.PAUSE_EVENT, "holding")] = _resume_on_hold(PAUSE_S)
    _run_a_id, result = _read(tmp_path, store, chemistry, rig)

    assert result.status == "done"
    verdict = rig.of("settle_verdict")[0]
    assert _settle_sidecar(rig)["paused_s"] == pytest.approx(PAUSE_S)
    assert verdict["paused_s"] == pytest.approx(PAUSE_S)
    # Only unpaused seconds count: the 10 000 s pause alone would have carried the
    # phase past its 3000 s ceiling at the first round after it.
    assert verdict["held_s"] == pytest.approx(rig.clock.t - PAUSE_S)
    assert verdict["n_rounds"] >= 3


def test_adopt_settle_paused_seconds_do_not_count_toward_min_hold(
        tmp_path, store, chemistry, rig):
    """Rounds from the start (2026-12-16): the 1500 s stop floor is on the UNPAUSED clock.

    Rounds take no fake time here, so round k ends at 240·k unpaused seconds. A
    1000 s pause after round 0 would put the raw clock past the floor at round 3
    (1720 s); the unpaused clock reaches it only at round 7 (1680 s).

    The floor is pinned here rather than inherited from the fixture, and the RH
    band is widened to 100 %RH so the room cannot be what holds a round: the mock
    RH relaxes on wall-clock time under this fake clock, so its noise random-walks
    against the shipped 1.5 %RH band and, for some draws, blocks rounds 2-4 on RH
    (mock seed 11) or holds the phase past round 7 (seed 6). The mock σ is the
    same every round, so with the room ruled out the floor is the ONLY thing that
    can keep a settled round going -- which is what this test is about.
    """
    held_for_s, min_hold_s, gap_s = 1000.0, 1500.0, 240.0
    rig.hooks[("sleep", 1)] = _pause
    rig.hooks[("event", actl.PAUSE_EVENT, "holding")] = _resume_on_hold(held_for_s)
    _run_a_id, result = _read(tmp_path, store, chemistry, rig,
                              sheet_kw={"min_hold_s": min_hold_s, "rh_band_pct": 100.0})

    assert result.status == "done"
    verdict = rig.of("settle_verdict")[0]
    assert verdict["rh_stability_pct"] == pytest.approx(100.0)  # the band did land
    assert not verdict["rh_limited"]
    assert verdict["paused_s"] == pytest.approx(held_for_s)
    assert verdict["min_hold_s"] == pytest.approx(min_hold_s)
    assert verdict["settle_outcome"] == "settled"
    assert verdict["held_s"] == pytest.approx(rig.clock.t - held_for_s)
    assert verdict["held_s"] >= min_hold_s > verdict["held_s"] - gap_s
    assert verdict["n_rounds"] == 8
    # Round 3 settled with the RAW clock already past the floor, and was held;
    # so was every settled round after it, up to the last one before round 7.
    assert 3 * gap_s + held_for_s >= min_hold_s
    held = verdict["floor_held_rounds"]
    assert 3 in held and held == list(range(held[0], 7)), held


def test_adopt_mock_pause_during_production_read_lands_between_channels(
        tmp_path, store, chemistry, rig):
    rig.hooks[("step", FIRST_READ)] = _pause
    rig.hooks[("event", actl.PAUSE_EVENT, "holding")] = _resume_on_hold(PAUSE_S)
    _run_a_id, result = _read(tmp_path, store, chemistry, rig)

    assert result.status == "done" and result.n_measured == 4
    holding = next(e for e in rig.of(actl.PAUSE_EVENT) if e["phase"] == "holding")
    assert holding["stage"] == "production_read"
    reads = [(k, e["name"]) for k, e in enumerate(rig.log)
             if e["type"] == "_step" and e["name"].startswith("production_")]
    held_at = rig.log.index(holding)
    assert [name for k, name in reads if k < held_at] == [FIRST_READ]
    assert len(reads) == 4
    assert "paused_s" not in _settle_sidecar(rig)      # after the settle: not settle time


# ── abort ────────────────────────────────────────────────────────────────────

def _read_aborted(tmp_path, store, chemistry, rig: Rig, stage: str, **kw):
    with pytest.raises(adopt.AdoptionAborted) as info:
        _read(tmp_path, store, chemistry, rig, **kw)
    error, run_b = info.value, _run_b(store)
    assert (error.run_id, error.adopted_from, error.stage) == (run_b, _run_a(store), stage)
    assert store.run_outcome(run_b)["status"] == actl.ABORTED_STATUS
    parks = rig.of("_park")
    assert len(parks) == 1, parks
    assert parks[0]["stop_wait_set"] is False          # cleared BEFORE the park
    types = [e["type"] for e in rig.events]
    assert types.index("park") < types.index("safe_park") < types.index("run_finished")
    assert rig.of("run_finished")[-1]["status"] == actl.ABORTED_STATUS
    assert [a["outcome"] for a in rig.of("control_ack")
            if a.get("action") == "abort"] == ["applied"]
    assert store.query_doe_parameters(run_id=run_b) == []
    return error


def test_adopt_mock_abort_during_settle_parks_status_aborted(
        tmp_path, store, chemistry, rig):
    """Also the spec's ``..._abort_in_first_sleep_reports_settle_round_stage``.

    The first settle sleep follows round 0 (no pre-round wait since 2026-12-16), so
    an abort in it reports ``settle_round`` with one round measured. Under the
    pre-round sleep the same hook reported ``conditions`` with none (run 110019Z).
    """
    rig.hooks[("sleep", 1)] = _abort
    _read_aborted(tmp_path, store, chemistry, rig, "settle_round")
    assert [e["round"] for e in rig.of("settle_round")] == [0]
    assert not [m for m in store.query_measurements(run_id=_run_b(store))
                if m.get("certification") is not None]


def test_adopt_mock_abort_during_production_read_stops_after_current_well(
        tmp_path, store, chemistry, rig):
    rig.hooks[("step", FIRST_READ)] = _abort
    _read_aborted(tmp_path, store, chemistry, rig, "production_read")
    reads = [e["name"] for e in rig.of("_step") if e["name"].startswith("production_")]
    assert reads == [FIRST_READ]
    assert not rig.of("production_read_failed")


def test_adopt_mock_abort_during_conditions_wait_cuts_wait(
        tmp_path, store, chemistry, rig, monkeypatch):
    from softae.drivers.mock_temp_controller import MockTempController

    waited: list[float] = []

    def _long_wait(self, *a, **k):              # a wait that only an abort ends early
        rig.request("abort")                    # pressed while the wait is blocking
        t0 = time.monotonic()
        cut = self._stop_wait.wait(60.0)
        waited.append(time.monotonic() - t0)
        return not cut

    monkeypatch.setattr(MockTempController, "wait", _long_wait)
    _read_aborted(tmp_path, store, chemistry, rig, "conditions")
    assert waited and waited[0] < ACK_BUDGET_S
    assert not rig.of("conditions_approach_failed") and not rig.of("settle_round")


def test_adopt_abort_note_has_no_checkpoint_promise():
    note = latency_notes("campaign_adopt")["abort"]
    assert "checkpoint is kept" not in note and "aborted" in note
    assert latency_notes("campaign_handcast") == latency_notes("campaign_adopt")


# ── the hand-cast read honours the same requests ─────────────────────────────

def test_handcast_read_mock_pause_resume_abort_via_control_json(
        tmp_path, store, chemistry, rig):
    rig.hooks[("sleep", 1)] = _pause
    rig.hooks[("event", actl.PAUSE_EVENT, "holding")] = _resume_on_hold(PAUSE_S)
    rig.hooks[("sleep", 2)] = _abort
    _read_aborted(tmp_path, store, chemistry, rig, "settle_round", via_run_read=True)
    acks = [(a["action"], a["outcome"]) for a in rig.of("control_ack")]
    assert acks == [("pause", "applied"), ("resume", "applied"), ("abort", "applied")]


def test_handcast_measure_cli_mock_pause_resume_abort_via_control_json_exits_failed(
        tmp_path, chemistry, rig, monkeypatch):
    """The CLI end to end: run A, then run B paused, resumed and aborted from outside.

    No ``on_event`` reaches a CLI run, so the resume waits on the run's own stream.
    """
    from softae.tools import campaign_handcast as cli

    project = tmp_path / "proj"
    with DataStore(project) as store:
        make_board(store)
    monkeypatch.setattr(adopt, "settle_clock", lambda: (rig.sleep, rig.clock.now))
    monkeypatch.setattr("sys.stdin", None)

    async def _pause_then_resume_when_held(r: Rig) -> None:
        await _pause(r)

        async def _resume():
            await r.on_disk(lambda e: e.get("type") == actl.PAUSE_EVENT
                            and e.get("phase") == "holding")
            r.clock.t += PAUSE_S
            await r.answered(r.request("resume"))

        r.resumer = asyncio.ensure_future(_resume())   # the gate holds this task's caller

    rig.hooks[("sleep", 1)] = _pause_then_resume_when_held
    rig.hooks[("sleep", 2)] = _abort
    sheet = write_sheet(tmp_path / "s.toml", sheet_text(PLAIN_WELLS))
    rc = cli.main(["measure", str(sheet), "--project", str(project), "--mock", "--yes",
                   "--head-up", "--re-untied"])

    assert rc == cli.EXIT_FAILED
    events = read_events(rig.run_dir)[0]
    acks = [(e["action"], e["outcome"]) for e in events if e["type"] == "control_ack"]
    assert acks == [("pause", "applied"), ("resume", "applied"), ("abort", "applied")]
    with DataStore(project) as store:
        assert store.run_outcome(_run_b(store))["status"] == actl.ABORTED_STATUS
    assert any(e["type"] == "park" for e in events)
