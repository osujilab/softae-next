"""A pump rate the pump will refuse is found before any pump moves.

Spec: ``docs/SubAgent docs/pump_rate_precheck_spec.md`` (rulings R1-R5 adopted
2026-12-09). One predicate, :func:`softae.drivers.contracts.sendable_rate`, is
asked by the driver's validator, by the syringe's non-actuating
``check_pump_rates`` (which the liquid handler calls before its first motion), by
the plan-time report in :mod:`softae.core.preflight`, and by
``preflight_dropcast``.

No hardware: drivers are mocks, or the real syringe driver on a mocked ``pyvisa``
module as in ``tests/test_halt_pump.py``.
"""

from __future__ import annotations

import asyncio
import types
from unittest.mock import MagicMock, patch

import pytest

from softae.config import loader
from softae.core.deposition_recipe import (
    build_recipe_deposition_workflow,
    get_deposition_recipe,
)
from softae.core.dropcast import DropcastFormulation, preflight_dropcast
from softae.core.preflight import project_campaign, pump_rate_report
from softae.core.task_catalog import Task, TaskCatalog
from softae.drivers.async_liquid_handler import AsyncLiquidHandler
from softae.drivers.contracts import sendable_rate
from softae.drivers.mock_factory import create_mock_manager
from softae.drivers.mock_stage import MockStage
from softae.drivers.mock_syringe import MockSyringe
from softae.errors import SafetyError
from softae.server.manager import InstrumentManager

MIN_RATE = 0.05
MAX_RATE = 1000.0
#: Shipped channel layout: pumps 0 and 2 carry two syringes, pump 1 one.
COUNTS_2_1_2 = {"parallel_syringes": 1,
                "parallel_syringes_pump0": 2, "parallel_syringes_pump2": 2}
SYRINGE_CONFIG = {"diameter": 14.4, "min_rate": MIN_RATE, "max_rate": MAX_RATE,
                  **COUNTS_2_1_2}
FAST = 0.0
PCB = {"grid": [8, 4], "spacing_mm": [10, 10]}


def _assert_counts_2_1_2(syr) -> None:
    assert [syr._parallel_count(p) for p in (0, 1, 2)] == [2, 1, 2]


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture()
def mock_syringe():
    syr = MockSyringe(config=dict(SYRINGE_CONFIG))
    asyncio.run(syr.connect())
    return syr


@pytest.fixture()
def real_syringe():
    """An :class:`AsyncSyringe` (counts 2 / 1 / 2) on a mocked VISA resource."""
    pv = types.ModuleType("pyvisa")
    mock_inst = MagicMock()
    mock_rm = MagicMock()
    mock_rm.open_resource.return_value = mock_inst
    pv.ResourceManager = MagicMock(return_value=mock_rm)
    with patch.dict("sys.modules", {"pyvisa": pv}):
        from softae.drivers.async_syringe import AsyncSyringe

        syr = AsyncSyringe(config=dict(SYRINGE_CONFIG))
        asyncio.run(syr.connect())
    return syr, mock_inst


@pytest.fixture
async def rig():
    """Mock stage + mock syringe (counts 2 / 1 / 2) + the real liquid handler."""
    mgr = create_mock_manager(config={"syringe": dict(SYRINGE_CONFIG)})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


def _writes(mock_inst) -> list[str]:
    return [call.args[0] for call in mock_inst.write.call_args_list]


class _Motion:
    """Records every stage move, head command and pump command on a rig."""

    def __init__(self, stage, syringe) -> None:
        self.moves: list[tuple[float, float]] = []
        self.head: list[str] = []
        self.pumps: list[int] = []
        self.checks: list[list[int]] = []
        orig_move, orig_pump = stage.move_to, syringe.single_pump
        orig_check = syringe.check_pump_rates

        def move_to(x, y, **kw):
            self.moves.append((float(x), float(y)))
            return orig_move(x=x, y=y, **kw)

        def single_pump(res_vol, ID, rate, dispense_vol):
            self.pumps.append(int(ID))
            return orig_pump(res_vol=res_vol, ID=ID, rate=rate, dispense_vol=dispense_vol)

        def check_pump_rates(ids, rates, vols):
            self.checks.append([int(i) for i in ids])
            return orig_check(ids=ids, rates=rates, vols=vols)

        for name in ("head_descend", "head_retract", "head_flip"):
            orig = getattr(syringe, name)

            def _spy(_orig=orig, _name=name):
                self.head.append(_name)
                return _orig()

            setattr(syringe, name, _spy)
        stage.move_to = move_to
        syringe.single_pump = single_pump
        syringe.check_pump_rates = check_pump_rates


def _watch(mgr) -> _Motion:
    return _Motion(mgr.get("stage"), mgr.get("syringe"))


# ── Row 1: one predicate, boundaries at n × min and n × max ─────────────────

#: (count, channel rate, sendable). The boundary itself is inside the window.
BOUNDARY_TABLE = [
    (1, MIN_RATE, True), (1, 0.0499, False),
    (1, MAX_RATE, True), (1, 1000.01, False),
    (2, 2 * MIN_RATE, True), (2, 0.0999, False),
    (2, 2 * MAX_RATE, True), (2, 2000.02, False),
    # Distinguishing rows: pass at one count, refuse at the other.
    (1, 0.08, True), (2, 0.08, False),
    (1, 1500.0, False), (2, 1500.0, True),
]


@pytest.mark.parametrize("count, rate, sendable", BOUNDARY_TABLE)
def test_sendable_rate_boundary_table_matches_count_window(count, rate, sendable):
    verdict = sendable_rate(rate, count, min_rate=MIN_RATE, max_rate=MAX_RATE)
    assert verdict.ok is sendable
    assert verdict.sent == pytest.approx(rate / count)
    assert (verdict.reason == "") is sendable


@pytest.mark.parametrize("count, rate, sendable", BOUNDARY_TABLE)
def test_driver_validator_and_predicate_boundary_table_agree(
    mock_syringe, count, rate, sendable
):
    """``single_pump`` and ``check_pump_rates`` give the predicate's verdict."""
    syr = mock_syringe
    syr.set_parallel_syringes(count, pump_id=1)
    assert syr._parallel_count(1) == count

    try:
        with patch("time.sleep"):
            syr.single_pump(1000, 1, rate, 10.0)
        pumped = True
    except SafetyError:
        pumped = False
    try:
        syr.check_pump_rates([1], [rate], [10.0])
        prechecked = True
    except SafetyError:
        prechecked = False

    assert pumped is sendable
    assert prechecked is sendable


def test_validate_single_pump_refusal_text_unchanged(real_syringe):
    """The predicate moved under the validator; its message did not."""
    syr, _ = real_syringe
    _assert_counts_2_1_2(syr)
    with pytest.raises(SafetyError) as below:
        syr.single_pump(1000, 0, 0.08, 10.0)
    with pytest.raises(SafetyError) as above:
        syr.single_pump(1000, 1, 1500.0, 10.0)

    assert str(below.value) == (
        "[syringe] Pump rate 0.08 µL/min commanded (0.04 µL/min sent to each of "
        "2 parallel syringes) below min 0.05")
    assert (below.value.requested, below.value.limit) == (0.04, MIN_RATE)
    assert str(above.value) == "[syringe] Pump rate 1500.0 µL/min exceeds max 1000.0"
    assert (above.value.requested, above.value.limit) == (1500.0, MAX_RATE)


def test_validate_single_pump_no_sent_rate_checks_commanded_at_count_one(mock_syringe):
    """Direct callers passing no ``sent_rate`` keep the count-1 meaning."""
    assert mock_syringe._parallel_count(0) == 2
    with pytest.raises(SafetyError, match="below min"):
        mock_syringe._validate_single_pump(1000, 0.08 / 2, 10.0, 0)
    mock_syringe._validate_single_pump(1000, 0.08, 10.0, 0)


# ── Row 2: the pre-check does not actuate ────────────────────────────────────

def test_check_pump_rates_real_driver_writes_nothing_debits_nothing(real_syringe):
    syr, inst = real_syringe
    syr.reservoir_ledger = MagicMock()
    syr.purge_scheduler = MagicMock()

    assert syr.check_pump_rates([0, 1, 2], [300.0, 300.0, 300.0], [10.0] * 3) == [0, 1, 2]
    with pytest.raises(SafetyError):
        syr.check_pump_rates([0, 1], [0.06, 300.0], [10.0, 10.0])  # pump 0 sends 0.03

    assert _writes(inst) == []
    syr.reservoir_ledger.check_and_debit.assert_not_called()
    syr.purge_scheduler.note_dispense.assert_not_called()
    # Premise: the spies see a real dispense, so their silence above means something.
    syr.single_pump(1000, 1, 300.0, 10.0)
    assert _writes(inst)
    syr.reservoir_ledger.check_and_debit.assert_called_once()


def test_check_pump_rates_mock_dispensed_and_fault_budget_untouched(mock_syringe):
    syr = mock_syringe
    syr._fail_next_n = 1
    before = dict(syr._dispensed)

    syr.check_pump_rates([0, 1, 2], [300.0, 300.0, 300.0], [10.0] * 3)
    with pytest.raises(SafetyError):
        syr.check_pump_rates([2], [0.06], [10.0])

    assert syr._dispensed == before
    assert syr._fail_next_n == 1


def test_check_pump_rates_every_refusal_named_with_count_and_sent(mock_syringe):
    _assert_counts_2_1_2(mock_syringe)
    with pytest.raises(SafetyError) as exc_info:
        mock_syringe.check_pump_rates(
            [0, 1, 2], [0.08, 300.0, 3000.0], [10.0, 10.0, 10.0])

    message = str(exc_info.value)
    assert "pump 0: 0.08 µL/min channel rate on 2 parallel syringe(s) sends 0.04 " \
           "µL/min, below min 0.05" in message
    assert "pump 2: 3000.0 µL/min channel rate on 2 parallel syringe(s) sends " \
           "1500.0 µL/min, exceeds max 1000.0" in message
    assert "pump 1" not in message
    assert exc_info.value.requested == pytest.approx(0.04)


def test_check_pump_rates_below_floor_volume_skipped(mock_syringe):
    """A zero component with a zero split rate is not checked — nor sent."""
    assert sendable_rate(0.0, 1, min_rate=MIN_RATE, max_rate=MAX_RATE).ok is False
    assert mock_syringe.check_pump_rates([0, 1, 2], [25.0, 0.0, 75.0],
                                         [10.0, 0.0, 30.0]) == [0, 2]


# ── Row 3: the handler refuses before motion ─────────────────────────────────

#: Pump 2 last in ids order: without the pre-check pumps 0 and 1 would already
#: be running, with the head down, when single_pump refused pump 2.
SUB_FLOOR_VOLS = [10.0, 10.0, 0.02]


async def test_single_drop_simul_sub_floor_split_refuses_before_motion(rig):
    syringe = rig.get("syringe")
    _assert_counts_2_1_2(syringe)
    from softae.core.dropcast_plan import split_rate

    rates = split_rate(75.0, SUB_FLOOR_VOLS)
    assert not sendable_rate(rates[2], 2, min_rate=MIN_RATE, max_rate=MAX_RATE).ok
    assert all(sendable_rate(r, n, min_rate=MIN_RATE, max_rate=MAX_RATE).ok
               for r, n in zip(rates[:2], (2, 1)))
    assert syringe.is_head_up()
    before = dict(syringe._dispensed)
    motion = _watch(rig)

    with pytest.raises(SafetyError) as exc_info:
        await rig.get("liquid_handler").execute(
            "single_drop_simul", x=10.0, y=5.0, wick_x=-50.0, wick_y=-25.0,
            ids=[0, 1, 2], disp_rate=75, vols=SUB_FLOOR_VOLS, deadvols=[0, 0, 0],
            disp_rate_total=75.0, time_scale=FAST)

    assert motion.checks == [[0, 1, 2]]
    assert motion.moves == []
    assert motion.head == []
    assert motion.pumps == []
    assert syringe.is_head_up()
    assert syringe._dispensed == before
    assert exc_info.value.dispense_committed is False
    message = str(exc_info.value)
    assert f"pump 2: {rates[2]} µL/min channel rate on 2 parallel syringe(s)" in message
    assert f"sends {rates[2] / 2} µL/min, below min {MIN_RATE}" in message


async def test_single_drop_simul_real_syringe_refusal_reaches_no_wire(real_syringe):
    """Through the real driver: the refused cast writes not one VISA byte."""
    syr, inst = real_syringe
    mgr = InstrumentManager()
    mgr.register(MockStage("stage", {}))
    mgr.register(syr)
    lh = AsyncLiquidHandler("liquid_handler", {})
    lh.manager = mgr
    mgr.register(lh)
    await mgr.get("stage").connect()
    await lh.connect()

    with pytest.raises(SafetyError):
        await lh.execute(
            "single_drop_simul", x=10.0, y=5.0, wick_x=-50.0, wick_y=-25.0,
            ids=[0, 1, 2], disp_rate=75, vols=SUB_FLOOR_VOLS, deadvols=[0, 0, 0],
            disp_rate_total=75.0, time_scale=FAST)
    assert _writes(inst) == []

    # Control: the same cast at a sendable composition does reach the wire.
    await lh.execute(
        "single_drop_simul", x=10.0, y=5.0, wick_x=-50.0, wick_y=-25.0,
        ids=[0, 1, 2], disp_rate=75, vols=[10.0, 10.0, 10.0], deadvols=[0, 0, 0],
        disp_rate_total=75.0, time_scale=FAST)
    assert any(w.startswith("2irate") for w in _writes(inst))


async def test_single_drop_simul_zero_component_does_not_refuse(rig):
    """A zero component's zero split rate is skipped, never checked."""
    syringe = rig.get("syringe")
    motion = _watch(rig)
    await rig.get("liquid_handler").execute(
        "single_drop_simul", x=0.0, y=0.0, wick_x=0.0, wick_y=0.0,
        ids=[0, 1, 2], disp_rate=75, vols=[10.0, 0.0, 30.0], deadvols=[0, 0, 0],
        disp_rate_total=100.0, elution_wait_s=0, time_scale=FAST)

    assert motion.checks == [[0, 2]]
    assert motion.pumps == [0, 2]
    assert syringe._dispensed[1] == 0.0


async def test_single_drop_simul_checks_the_rates_it_dispenses(rig):
    """The pre-check and the dispense read one command list."""
    syringe = rig.get("syringe")
    seen: dict[str, list] = {}
    orig_check, orig_pump = syringe.check_pump_rates, syringe.single_pump

    def check(ids, rates, vols):
        seen["checked"] = list(zip(ids, rates, vols))
        return orig_check(ids=ids, rates=rates, vols=vols)

    def pump(res_vol, ID, rate, dispense_vol):
        seen.setdefault("pumped", []).append((ID, rate, dispense_vol))
        return orig_pump(res_vol=res_vol, ID=ID, rate=rate, dispense_vol=dispense_vol)

    syringe.check_pump_rates, syringe.single_pump = check, pump
    await rig.get("liquid_handler").execute(
        "single_drop_simul", x=0.0, y=0.0, wick_x=0.0, wick_y=0.0,
        ids=[0, 1, 2], disp_rate=75, vols=[10.0, 30.0, 20.0], deadvols=[1, 2, 3],
        disp_rate_total=120.0, elution_wait_s=0, time_scale=FAST)

    assert seen["checked"] == seen["pumped"]
    assert seen["pumped"][0] == (0, 20.0, 11.0)


async def test_precondition_flush_refused_plug_stops_before_any_move(rig):
    syringe = rig.get("syringe")
    assert syringe._parallel_count(1) == 1
    motion = _watch(rig)

    with pytest.raises(SafetyError, match="pump 1: 1500.0 µL/min") as exc_info:
        await rig.get("liquid_handler").execute(
            "precondition_flush", flush_x=-50.0, flush_y=50.0,
            wick_x=-50.0, wick_y=-25.0, ids=[0, 1], rate_list=[75, 75],
            vol_list=[10.0, 20.0], plug_ids=[1], plug_rate=1500.0, plug_vol=30,
            time_scale=FAST)

    assert (motion.moves, motion.head, motion.pumps) == ([], [], [])
    assert exc_info.value.dispense_committed is False


async def test_precondition_flush_refused_preload_stops_before_any_move(rig):
    motion = _watch(rig)

    with pytest.raises(SafetyError, match="pump 0: 0.08 µL/min"):
        await rig.get("liquid_handler").execute(
            "precondition_flush", flush_x=-50.0, flush_y=50.0,
            wick_x=-50.0, wick_y=-25.0, ids=[0, 1], rate_list=[0.08, 75],
            vol_list=[10.0, 20.0], plug_ids=[0, 2], plug_rate=150, plug_vol=30,
            time_scale=FAST)

    # Plug and preload went to the syringe as one check.
    assert motion.checks == [[0, 2, 0, 1]]
    assert (motion.moves, motion.head, motion.pumps) == ([], [], [])


async def test_startup_flush_refused_rate_stops_before_head_or_stage(rig):
    motion = _watch(rig)

    with pytest.raises(SafetyError, match="pump 1: 1500.0 µL/min"):
        await rig.get("liquid_handler").execute(
            "startup_flush", flush_x=-50.0, flush_y=50.0, wick_x=-50.0,
            wick_y=-25.0, disp_rate=1500.0, disp_vol=80, ids=[0, 1, 2],
            time_scale=FAST)

    assert (motion.moves, motion.head, motion.pumps) == ([], [], [])


async def test_handler_precheck_uses_live_count_not_config(rig):
    """A count changed at run time (Init tab) governs the handler check."""
    syringe = rig.get("syringe")
    assert syringe._parallel_count(1) == 1           # as configured
    vols = [10.0, 0.02, 10.0]                        # pump 1 split ~0.075 µL/min
    from softae.core.dropcast_plan import split_rate

    rate_1 = split_rate(75.0, vols)[1]
    assert sendable_rate(rate_1, 1, min_rate=MIN_RATE, max_rate=MAX_RATE).ok
    assert not sendable_rate(rate_1, 2, min_rate=MIN_RATE, max_rate=MAX_RATE).ok
    syringe.set_parallel_syringes(2, pump_id=1)       # live, not saved
    motion = _watch(rig)

    with pytest.raises(SafetyError, match="pump 1: .* on 2 parallel syringe"):
        await rig.get("liquid_handler").execute(
            "single_drop_simul", x=0.0, y=0.0, wick_x=0.0, wick_y=0.0,
            ids=[0, 1, 2], disp_rate=75, vols=vols, deadvols=[0, 0, 0],
            disp_rate_total=75.0, time_scale=FAST)
    assert motion.moves == []


# ── Row 4: the plan-time report ──────────────────────────────────────────────

def _catalog() -> TaskCatalog:
    cat = TaskCatalog()
    cat.add(Task(name="startup_flush_full", instrument="liquid_handler",
                 method="startup_flush",
                 params={"flush_x": -50, "flush_y": 50, "wick_x": -50, "wick_y": -25,
                         "disp_rate": 1500, "disp_vol": 150, "ids": [0, 1, 2]}))
    cat.add(Task(name="precondition_flush", instrument="liquid_handler",
                 method="precondition_flush",
                 params={"flush_x": -50, "flush_y": 50, "wick_x": -50, "wick_y": -25,
                         "ids": [0, 1, 2], "rate_list": [75, 75, 75],
                         "vol_list": [21, 21, 21], "flush_factor": 3.0}))
    cat.add(Task(name="single_drop_simul", instrument="liquid_handler",
                 method="single_drop_simul",
                 params={"x": 0, "y": 0, "wick_x": -50, "wick_y": -25,
                         "ids": [0, 1, 2], "disp_rate": 75, "vols": [21, 21, 21],
                         "deadvols": [0, 0, 0]}))
    cat.add(Task(name="final_flush", instrument="syringe", method="single_pump",
                 params={"res_vol": 1000, "ID": 0, "rate": 200, "dispense_vol": 80}))
    return cat


#: Channel 21's pump-2 split is 100 × 0.03 / 40.03 ≈ 0.0749 µL/min: sendable on
#: one syringe (≥ 0.05), refused on two (sends ≈ 0.0375).
REFUSED_21 = {21: [10.0, 30.0, 0.03], 22: [10.0, 30.0, 20.0]}
CLEAN = {21: [10.0, 30.0, 15.0], 22: [10.0, 30.0, 20.0]}
LIMITS = dict(min_rate=MIN_RATE, max_rate=2120.0)


def _two_phase(formulation) -> object:
    return build_recipe_deposition_workflow(
        get_deposition_recipe("two_phase"), sorted(formulation), formulation,
        catalog=_catalog(), pump_ids=[0, 1, 2], dispense_rate=100.0,
        flush_rate=500.0, flush_factor=3.0, settle_factor=2.0,
        start_flush_uL=[80, 80, 80], pcb=PCB, origin_xy=(43.5, 50.0))


def test_pump_rate_report_sub_floor_split_names_well_pump_rates_count():
    wf = _two_phase(REFUSED_21)
    methods = {s.method for s in wf.resolve_steps()}
    assert {"startup_flush", "precondition_flush", "single_drop_simul"} <= methods

    report = pump_rate_report(wf, counts={0: 2, 1: 1, 2: 2}, **LIMITS)

    assert report.unchecked == []
    assert report.n_checked > 0
    (refusal,) = report.refusals
    rate = 100.0 * 0.03 / 40.03
    assert "step 'deposit_ch21' (well 21)" in refusal
    assert f"pump 2: {rate:g} µL/min channel rate on 2 parallel syringe(s)" in refusal
    assert f"sends {rate / 2:g} µL/min, below min {MIN_RATE}" in refusal


def test_pump_rate_report_one_syringe_on_same_plan_reports_nothing():
    """The count decides it: the same plan on a one-syringe pump 2 is clean."""
    report = pump_rate_report(_two_phase(REFUSED_21),
                              counts={0: 2, 1: 1, 2: 1}, **LIMITS)
    assert report.refusals == [] and report.unchecked == []


def test_pump_rate_report_clean_plan_reports_nothing():
    report = pump_rate_report(_two_phase(CLEAN), counts={0: 2, 1: 1, 2: 2}, **LIMITS)
    assert report.lines() == []
    assert report.n_checked > 0


def test_pump_rate_report_plug_uses_handler_default_rate():
    """The catalog names no plug: the routine's own 1500 µL/min default is checked."""
    report = pump_rate_report(_two_phase(CLEAN), counts={0: 1, 1: 1, 2: 1},
                              min_rate=MIN_RATE, max_rate=1000.0)
    plug = [r for r in report.refusals if "precondition_ch21" in r]
    assert [("pump 0" in r, "pump 2" in r) for r in plug] == [(True, False),
                                                              (False, True)]
    assert all("1500 µL/min channel rate" in r for r in plug)


def test_pump_rate_report_underivable_step_is_unchecked_not_clean():
    from softae.workflows.workflow_model import Workflow, WorkflowStep

    wf = Workflow(name="broken", setup=[WorkflowStep(
        name="deposit_ch3", instrument="liquid_handler", method="single_drop_simul",
        params={"ids": [0, 1], "vols": [1.0], "disp_rate": 75}, tags={"channel": "3"})])
    report = pump_rate_report(wf, counts={0: 1, 1: 1}, **LIMITS)
    assert report.refusals == []
    (line,) = report.unchecked
    assert "not checked for step 'deposit_ch3' (well 3)" in line


def test_pump_rate_report_default_reads_config_counts_and_says_so(monkeypatch):
    monkeypatch.setattr(loader, "instruments", lambda: {
        "syringe": {"min_rate": MIN_RATE, "max_rate": 2120.0}})
    monkeypatch.setattr(loader, "syringe_parallel_count",
                        lambda pump_id=None: {0: 2, 1: 1, 2: 2}.get(pump_id, 1))

    (refusal,) = pump_rate_report(_two_phase(REFUSED_21)).refusals
    assert "2 parallel syringe(s)" in refusal
    assert "[instruments.syringe] config, not the connected pump" in refusal


def test_project_campaign_rate_refusal_in_warnings_and_rate_refusals(monkeypatch):
    import softae.core.autonomous_wiring as wiring

    wf = _two_phase(REFUSED_21)
    monkeypatch.setattr(wiring, "build_trial_workflow",
                        lambda spec, midpoint, catalog: wf)
    monkeypatch.setattr(loader, "instruments", lambda: {
        "syringe": {"min_rate": MIN_RATE, "max_rate": 2120.0}})
    monkeypatch.setattr(loader, "syringe_parallel_count",
                        lambda pump_id=None: {0: 2, 1: 1, 2: 2}.get(pump_id, 1))
    spec = types.SimpleNamespace(name="p", parameter_space={}, eis_preset=None,
                                 eis_overrides=None, budget=2, channels=(21, 22),
                                 batch=False, replicates=1)

    projection = project_campaign(spec, catalog=_catalog())

    (refusal,) = projection.rate_refusals
    assert "deposit_ch21" in refusal
    assert projection.warnings[0] == refusal
    assert f"Note: {refusal}" in projection.describe()


# ── Row 5: preflight_dropcast checks every pump with the predicate ──────────

@pytest.fixture
def dropcast_config(monkeypatch):
    """[safety] wider than the syringe on both sides; counts 2 / 1 / 2."""
    monkeypatch.setattr(loader, "safety", lambda: {
        "pump_rate_min": 0.01, "pump_rate_max": 5000.0})
    monkeypatch.setattr(loader, "instruments", lambda: {
        "syringe": {"min_rate": MIN_RATE, "max_rate": 2120.0}})
    monkeypatch.setattr(loader, "syringe_parallel_count",
                        lambda pump_id=None: {0: 2, 1: 1, 2: 2}.get(pump_id, 1))


async def _preflight(ids, rate):
    mgr = create_mock_manager(config={})
    formulation = DropcastFormulation(ids=ids, vols=tuple(5.0 for _ in ids),
                                      disp_rate=rate, time_scale=0.0)
    return preflight_dropcast((21,), formulation, manager=mgr,
                              pcb_name="SoftAE_EIS_4Stripe")


@pytest.mark.parametrize("pump_id, rate, ok", [
    (0, 3000.0, True), (1, 3000.0, False),
    (0, 0.07, False), (1, 0.07, True),
])
async def test_preflight_dropcast_rate_per_pump_count_decides(
    dropcast_config, pump_id, rate, ok
):
    report = await _preflight((pump_id,), rate)
    rate_errors = [e for e in report.errors if "disp_rate" in e]
    assert (rate_errors == []) is ok
    if not ok:
        assert f"pump {pump_id}: disp_rate {rate} µL/min" in rate_errors[0]


async def test_preflight_dropcast_safety_limit_tightens_syringe_window(monkeypatch):
    """[safety] narrower than the syringe still binds: never looser than before."""
    monkeypatch.setattr(loader, "safety", lambda: {
        "pump_rate_min": 0.05, "pump_rate_max": 1000.0})
    monkeypatch.setattr(loader, "instruments", lambda: {
        "syringe": {"min_rate": 0.001, "max_rate": 2120.0}})
    monkeypatch.setattr(loader, "syringe_parallel_count", lambda pump_id=None: 1)

    report = await _preflight((1,), 1500.0)
    assert any("exceeds max 1000.0" in e for e in report.errors)
    report = await _preflight((1,), 0.03)
    assert any("below min 0.05" in e for e in report.errors)
