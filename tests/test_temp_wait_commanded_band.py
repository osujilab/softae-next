"""Temperature wait: commanded band (F1) and cool-down hold (F9).

Spec: ``docs/SubAgent docs/temp_wait_commanded_band_spec.md`` (RULED 2026-12-14,
hold limit 5 °C). W1/W2: given a ``target`` the band is judged on it, and a
controller setpoint that disagrees is reported once and left alone. W3/W4: an
opted-in cool-down that times out within 5 °C above target is held at the reading
reached; a heat-up, a cool-down below the band, or one beyond the limit is today's
timeout. W5: adopt proceeds on a hold and parks on any other timeout. W6: later
conditions rows carry the nominal setpoint in ``notes``. W7: anneal passes nothing.

Driver tests run the **real** ``AsyncTempController.wait`` and ``write_sp``: only the
Modbus surface (``get_sp``/``get_pv``, ``_with_retry``) and the module's clock are
replaced, so no instrument session is opened and nothing really sleeps.
"""

# Fixtures are imported from test_campaign_adopt and requested by parameter
# name, which ruff reads as redefining the import.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from softae.core.conditions_capture import COOLDOWN_HOLD_NOTE, ENV_KEYS, read_environment
from softae.core.data_store import DataStore
from softae.core.phase_setpoints import PhaseSetpoints
from softae.drivers import async_temp_controller as atc
from softae.drivers.async_temp_controller import (
    COOLDOWN_HELD,
    COOLDOWN_HOLD_LIMIT_C,
    AsyncTempController,
    cooldown_hold_setpoint,
)
from softae.drivers.mock_temp_controller import MockTempController
from softae.tools import campaign_adopt as cli
from tests.test_campaign_adopt import (  # noqa: F401 - fixtures and helpers
    _adopt_run,
    _events,
    _run_cli,
    fake_settle,
    make_interrupted_run,
    project,
    sigma_kind,
    spec,
    spec_path,
)


class _Rig:
    """A real controller on a scripted register and a fake clock.

    ``sp``/``pv`` may be numbers or callables of the seconds since the wait began;
    ``on_sleep`` runs at each poll's sleep, which is where a mid-wait hand edit or
    park is injected. ``trace`` records every register read, write and sleep.
    """

    def __init__(self, monkeypatch, *, sp, pv, config=None, on_sleep=None):
        self.clock = 1000.0
        self.sp_value = sp
        self.pv_fn = pv if callable(pv) else (lambda _t: pv)
        self.on_sleep = on_sleep
        self.trace: list[str] = []
        self.writes: list[int] = []
        self.events: list[tuple[str, dict]] = []
        tc = AsyncTempController(name="temp_controller", config=config or {})
        tc.get_sp = self._get_sp
        tc.get_pv = self._get_pv
        tc._instrument = SimpleNamespace(write_register=self._write_register)
        tc._with_retry = lambda fn, *a, **_k: fn(*a)
        tc.on_event = lambda kind, payload: self.events.append((kind, payload))
        self.tc = tc
        monkeypatch.setattr(atc, "time", SimpleNamespace(
            time=lambda: self.clock, sleep=self._sleep, monotonic=lambda: self.clock))

    def _elapsed(self) -> float:
        return self.clock - 1000.0

    def _get_sp(self) -> float:
        self.trace.append("sp")
        return self.sp_value

    def _get_pv(self, n_avg: int = 1) -> float:
        self.trace.append("pv")
        return self.pv_fn(self._elapsed())

    def _write_register(self, _reg: int, value: int) -> None:
        self.trace.append(f"write{value}")
        self.writes.append(value)
        self.sp_value = value / 10

    def _sleep(self, seconds: float) -> None:
        self.trace.append(f"sleep{seconds}")
        self.clock += seconds
        if self.on_sleep is not None:
            self.on_sleep(self)

    def kinds(self) -> list[str]:
        return [k for k, _ in self.events]


# ── W1, no target: byte-identical to HEAD ────────────────────────────────────

#: Traces and events from HEAD's ``wait`` (``git show HEAD:src/softae/drivers/
#: async_temp_controller.py``, run 2026-12-14 on these three scripts BEFORE the
#: change was read back). Provenance is the value: a literal regenerated from the
#: new code would agree with itself whatever the change did.
_HEAD_NO_TARGET = {
    "reached": (True,
                ["sp", "pv", "sleep5", "sp", "pv", "sleep5", "sp", "pv", "sleep3", "sp", "pv"],
                [("temp_wait_reached", {"sp_C": 25.0, "pv_C": 26.0, "within_C": 2.0,
                                        "timeout_s": 60, "waited_s": 13.0})]),
    "timeout": (False,
                ["sp", "pv", "sleep5", "sp", "pv", "sleep5", "sp", "pv", "sleep5",
                 "sp", "pv", "sp", "pv"],
                [("temp_wait_timeout", {"sp_C": 25.0, "pv_C": 28.0, "within_C": 2.0,
                                        "timeout_s": 12, "waited_s": 15.0})]),
    "aborted": (False, ["sp", "pv", "sp"],
                [("temp_wait_aborted", {"sp_C": 25.0, "pv_C": None, "within_C": 2.0,
                                        "timeout_s": 60, "waited_s": 0.0})]),
}


@pytest.mark.parametrize("case", sorted(_HEAD_NO_TARGET))
def test_wait_no_target_reads_and_events_identical_to_head(monkeypatch, case):
    pv = (lambda t: 30.0 if t < 10 else 26.0) if case == "reached" else 28.0
    rig = _Rig(monkeypatch, sp=25.0, pv=pv)
    if case == "aborted":
        rig.tc._stop_wait.set()
    timeout = 12 if case == "timeout" else 60
    ret = rig.tc.wait(2.0, 3 if case == "reached" else 0, timeout)
    assert (ret, rig.trace, rig.events) == _HEAD_NO_TARGET[case]


# ── W1/W2: the band is judged on the commanded target ────────────────────────

def _hand_edit_to(sp: float):
    def _edit(rig: _Rig) -> None:
        if rig._elapsed() >= 10:
            rig.sp_value = sp
    return _edit


def test_wait_target_setpoint_moved_mid_wait_reaches_on_target_one_changed_event(monkeypatch):
    """The 2026-12-10 case: SP lowered to 20 by hand; the wait still judges 35."""
    rig = _Rig(monkeypatch, sp=35.0, pv=lambda t: 40.0 if t < 30 else 36.5,
               on_sleep=_hand_edit_to(20.0))

    assert rig.tc.wait(within=2.0, timeout=600, target=35.0) is True

    assert rig.kinds() == ["temp_wait_setpoint_changed", "temp_wait_reached"]
    assert rig.events[0][1] == {"target_C": 35.0, "sp_C": 20.0, "pv_C": 40.0}
    assert rig.events[1][1]["target_C"] == 35.0
    assert rig.writes == [] and rig.sp_value == 20.0          # never rewritten


def test_wait_no_target_setpoint_moved_mid_wait_times_out(monkeypatch):
    """Control for the test above: the read-back band chases the hand edit."""
    rig = _Rig(monkeypatch, sp=35.0, pv=lambda t: 40.0 if t < 30 else 36.5,
               on_sleep=_hand_edit_to(20.0))
    assert rig.tc.wait(within=2.0, timeout=600) is False
    assert rig.kinds() == ["temp_wait_timeout"]


def test_wait_target_setpoint_readback_truncated_no_changed_event(monkeypatch):
    """The register holds tenths: 35.07 reads back 35.0, which is not a change."""
    rig = _Rig(monkeypatch, sp=35.0, pv=35.5)
    assert rig.tc.wait(within=2.0, timeout=60, target=35.07) is True
    assert rig.kinds() == ["temp_wait_reached"]


# ── W3: a timed-out cool-down within 5 °C is held ────────────────────────────

def _cooling_to(stall_C: float):
    return lambda t: 45.0 if t < 10 else stall_C


def test_wait_cooldown_timeout_holds_setpoint_at_reading_emits_held(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.44))

    ret = rig.tc.wait(within=2.0, timeout=60, target=35.0, hold_on_cooldown_timeout=True)

    assert ret == COOLDOWN_HELD and ret is not True and ret is not False
    assert rig.writes == [384] and rig.sp_value == 38.4       # through write_sp
    assert rig.kinds() == ["temp_wait_cooldown_held"]
    payload = rig.events[0][1]
    assert payload["nominal_sp_C"] == 35.0 and payload["held_sp_C"] == 38.4
    assert payload["pv_C"] == 38.44 and payload["waited_s"] == 60.0
    assert rig.tc.cooldown_hold == {"nominal_sp_C": 35.0, "held_sp_C": 38.4}


def test_wait_cooldown_timeout_without_opt_in_writes_nothing(monkeypatch):
    """The anneal's shape: a target but no opt-in is today's timeout."""
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.44))
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0) is False
    assert rig.writes == [] and rig.kinds() == ["temp_wait_timeout"]
    assert rig.tc.cooldown_hold is None


def test_wait_cooldown_beyond_limit_writes_nothing(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(35.0 + COOLDOWN_HOLD_LIMIT_C + 0.5))
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [] and rig.kinds() == ["temp_wait_timeout"]


# ── W4: heat-up and below-band timeouts are unchanged ────────────────────────

def test_wait_heatup_timeout_writes_nothing(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=30.0)
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [] and rig.kinds() == ["temp_wait_timeout"]


def test_wait_cooldown_ending_below_band_writes_nothing(monkeypatch):
    """Started above, overshot past the band between polls: not a hold."""
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(30.0))
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [] and rig.kinds() == ["temp_wait_timeout"]


@pytest.mark.parametrize("start, pv, expected", [
    (45.0, 40.0, 40.0),                    # exactly target + limit: held
    (45.0, 40.01, None),                   # beyond the limit
    (45.0, 37.0, None),                    # exactly target + band: in band, not above
    (45.0, 37.06, 37.1),                   # just above the band, rounded to 0.1
    (30.0, 38.0, None),                    # started below: a heat-up
    (36.0, 38.0, None),                    # started inside the band
    (45.0, float("nan"), None),            # unreadable reading
    (None, 38.0, None),                    # no starting reading
], ids=["at_limit", "past_limit", "band_edge", "above_band", "heatup", "in_band_start",
        "nan", "no_start"])
def test_cooldown_hold_setpoint_boundaries_expected(start, pv, expected):
    assert cooldown_hold_setpoint(35.0, start, pv, 2.0) == expected


# ── W3/W7: a hold never overwrites a setpoint someone else wrote ─────────────

def test_wait_hold_setpoint_changed_by_hand_declined_no_write(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4), on_sleep=_hand_edit_to(20.0))
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [] and rig.sp_value == 20.0
    assert rig.kinds() == ["temp_wait_setpoint_changed", "temp_wait_timeout"]


def test_wait_hold_park_wrote_same_setpoint_meanwhile_declined(monkeypatch):
    """A park (or anything) writing the setpoint mid-wait, even to the same value."""
    def _park(rig: _Rig) -> None:
        if not rig.writes:
            rig.tc.write_sp(35.0, print_flag=0)

    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4), on_sleep=_park)
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [350] and rig.kinds() == ["temp_wait_timeout"]


def test_wait_hold_refused_by_setpoint_limit_falls_back_to_timeout(monkeypatch):
    """The held write goes through write_sp's validation like any other."""
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4), config={"max_temp": 38.0})
    assert rig.tc.wait(within=2.0, timeout=60, target=35.0,
                       hold_on_cooldown_timeout=True) is False
    assert rig.writes == [] and rig.kinds() == ["temp_wait_timeout"]


def test_wait_hold_without_target_raises_value_error(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=38.0)
    with pytest.raises(ValueError, match="needs a target"):
        rig.tc.wait(within=2.0, timeout=60, hold_on_cooldown_timeout=True)


def test_anneal_wait_called_without_target_or_hold(monkeypatch):
    """W7: the anneal's own approach keeps today's wait."""
    from softae.drivers import contracts

    rig = _Rig(monkeypatch, sp=25.0, pv=60.0)
    asked: list[dict] = []
    original = AsyncTempController.wait

    def _spy(self, *a, **k):
        asked.append(k)
        return original(self, *a, **k)

    monkeypatch.setattr(AsyncTempController, "wait", _spy)
    monkeypatch.setattr(contracts, "run_anneal_hold", lambda *_a, **_k: SimpleNamespace(
        held_s=0.0, n_samples=1, excursion_C=0.0, n_warn=0, aborted=False, rh=None))
    rig.tc.anneal(60.0, 0.0)
    assert asked and all(set(k) <= {"within", "timeout"} for k in asked), asked


# ── W6: later conditions carry the nominal beside the held setpoint ──────────

def _manager(tc):
    return SimpleNamespace(names=["temp_controller"], get=lambda _name: tc)


def test_read_environment_hold_in_force_notes_carry_nominal(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4))
    rig.tc.wait(within=2.0, timeout=60, target=35.0, hold_on_cooldown_timeout=True)

    env = read_environment(_manager(rig.tc))

    assert env["stage_temp_sp_C"] == 38.4
    assert json.loads(env["notes"]) == {
        COOLDOWN_HOLD_NOTE: {"nominal_sp_C": 35.0, "held_sp_C": 38.4}}


def test_read_environment_setpoint_moved_after_hold_no_notes(monkeypatch):
    """A park (or the next phase) writing a new setpoint ends the tag by itself."""
    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4))
    rig.tc.wait(within=2.0, timeout=60, target=35.0, hold_on_cooldown_timeout=True)
    rig.tc.write_sp(25.0, print_flag=0)
    assert tuple(read_environment(_manager(rig.tc))) == ENV_KEYS


def test_read_environment_no_hold_exactly_five_keys(monkeypatch):
    rig = _Rig(monkeypatch, sp=35.0, pv=35.0)
    assert tuple(read_environment(_manager(rig.tc))) == ENV_KEYS


def test_conditions_publisher_hold_in_force_publishes_five_keys_db_row_keeps_note(
        monkeypatch, tmp_path):
    """``notes`` is DB-only: ``conditions.json``'s ``env`` keeps its published shape."""
    from softae.analysis.eis_data import EISResult
    from softae.core.campaign_events import ConditionsPublisher, conditions_path

    rig = _Rig(monkeypatch, sp=35.0, pv=_cooling_to(38.4))
    rig.tc.wait(within=2.0, timeout=60, target=35.0, hold_on_cooldown_timeout=True)
    reads: list[dict] = []

    def _read():
        reads.append(read_environment(_manager(rig.tc)))
        return reads[-1]

    publisher = ConditionsPublisher(tmp_path / "run", read=_read, poll_s=0)

    async def _one_beat() -> None:
        publisher._beat()
        await publisher._pending

    asyncio.run(_one_beat())
    env = json.loads(conditions_path(tmp_path / "run").read_text(encoding="utf-8"))["env"]

    assert tuple(env) == ENV_KEYS and env["stage_temp_sp_C"] == 38.4
    assert "notes" in reads[0]                     # the read itself still carries it
    with DataStore(tmp_path / "proj") as store:
        run_id = store.start_run("w")
        two = np.ones(2)
        mid = store.record_measurement(run_id, EISResult(
            channel=1, frequency=np.array([1e5, 1e3]), z_magnitude=1e3 * two,
            phase=-10.0 * two, z_real=980.0 * two, z_imag_neg=170.0 * two))
        store.record_conditions(mid, "measurement", **reads[0])
        row = store.query_conditions(measurement_id=mid)[0]
    assert json.loads(row["notes"]) == {
        COOLDOWN_HOLD_NOTE: {"nominal_sp_C": 35.0, "held_sp_C": 38.4}}


# ── the mock mirrors it; the executor delivers the params as kwargs ──────────

def _frozen_mock(monkeypatch, *, pv: float, never_arrives: bool) -> MockTempController:
    monkeypatch.setattr(MockTempController, "_update_sim", lambda self: None)
    mock = MockTempController()
    mock._pv, mock.never_arrives = pv, never_arrives
    return mock


def test_mock_wait_target_snaps_to_target_reports_moved_setpoint(monkeypatch):
    mock = _frozen_mock(monkeypatch, pv=40.0, never_arrives=False)
    seen: list[str] = []
    mock.on_event = lambda kind, _p: seen.append(kind)
    mock.write_sp(20.0, print_flag=0)
    assert mock.wait(within=0.5, target=35.0, hold_on_cooldown_timeout=True) is True
    assert abs(mock.get_pv() - 35.0) < 2.5 and mock.get_sp() == 20.0
    assert seen == ["temp_wait_setpoint_changed"]


@pytest.mark.parametrize("pv, expected, sp_after", [
    (38.44, COOLDOWN_HELD, 38.4), (30.0, False, 35.0), (41.0, False, 35.0)],
    ids=["cooldown_held", "heatup", "beyond_limit"])
def test_mock_wait_never_arrives_holds_only_cooldown_in_limit(monkeypatch, pv, expected,
                                                              sp_after):
    mock = _frozen_mock(monkeypatch, pv=pv, never_arrives=True)
    mock.write_sp(35.0, print_flag=0)
    assert mock.wait(within=2.0, target=35.0, hold_on_cooldown_timeout=True) == expected
    assert mock.get_sp() == sp_after


def test_executor_phase_wait_step_params_reach_mock_driver_as_kwargs(monkeypatch):
    """The step as PhaseSetpoints emits it, through WorkflowExecutor and execute()."""
    from softae.drivers.mock_factory import create_mock_manager
    from softae.workflows.workflow_executor import WorkflowExecutor
    from softae.workflows.workflow_model import Workflow

    monkeypatch.setattr(MockTempController, "_update_sim", lambda self: None)
    steps = PhaseSetpoints("equil", temp_setpoint_C=35.0).establish_steps("t")
    wait = next(s for s in steps if s.method == "wait")
    assert set(wait.params) == {"within", "timeout", "target", "hold_on_cooldown_timeout"}

    async def _run() -> dict:
        manager = create_mock_manager(config={})
        await manager.connect_all()
        tc = manager.get("temp_controller")
        tc._pv, tc.never_arrives = 38.44, True
        captured: dict = {}
        executor = WorkflowExecutor(manager)
        executor.on_step_complete = (
            lambda step, _i, _n, result, *_: captured.update({step.name: result}))
        await executor.run(Workflow(name="w", description="", setup=steps, iterations=1))
        return {"result": captured[wait.name], "sp": tc.get_sp(), "hold": tc.cooldown_hold}

    out = asyncio.run(_run())
    assert out == {"result": COOLDOWN_HELD, "sp": 38.4,
                   "hold": {"nominal_sp_C": 35.0, "held_sp_C": 38.4}}


# ── W5: adopt proceeds on a held cool-down, parks on any other timeout ───────

def _stage_at(monkeypatch, pv: float) -> None:
    """The mock rig with a stage frozen at *pv* that never reaches its band."""
    original = MockTempController.connect

    async def _stuck(self):
        await original(self)
        self._pv, self.never_arrives = pv, True

    monkeypatch.setattr(MockTempController, "_update_sim", lambda self: None)
    monkeypatch.setattr(MockTempController, "connect", _stuck)


def test_adopt_cooldown_held_proceeds_off_nominal_rows_carry_nominal(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    _stage_at(monkeypatch, 28.5)                       # target 25, band 2: held at 28.5
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        new = _adopt_run(store)
        events = _events(store, new)
        notes = [r["notes"] for r in store.query_conditions(run_id=new)]
        assert store.run_outcome(new)["status"] == "done"
    held = next(e for e in events if e["type"] == "temp_wait_cooldown_held")
    assert (held["nominal_sp_C"], held["held_sp_C"]) == (25.0, 28.5)
    established = next(e for e in events if e["type"] == "conditions_established")
    assert established["off_nominal"] is True
    assert (established["nominal_temp_sp_C"], established["held_temp_sp_C"]) == (25.0, 28.5)
    assert notes and all(json.loads(n)[COOLDOWN_HOLD_NOTE] ==
                         {"nominal_sp_C": 25.0, "held_sp_C": 28.5} for n in notes), notes


@pytest.mark.parametrize("pv", [22.0, 31.0], ids=["heatup", "beyond_limit"])
def test_adopt_temperature_timeout_not_held_parks(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch, pv):
    _stage_at(monkeypatch, pv)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_FAILED
    with DataStore(project) as store:
        new = _adopt_run(store)
        types = [e["type"] for e in _events(store, new)]
        assert store.query_measurements(run_id=new) == []
    assert "conditions_approach_failed" in types and "park" in types
    assert "temp_wait_cooldown_held" not in types and "conditions_established" not in types
