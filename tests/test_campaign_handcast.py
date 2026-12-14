"""Hand-cast plan and run A (registration), and the contract with the adopt plan.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §3-§6, build steps 1 and 2 (the
``run`` route's anneal, H9). Every store is a ``tmp_path`` project; the rig is the mock
manager; nothing touches ``data/``. The anneal mirror's parity with the campaign
engine is pinned separately, in ``test_handcast_anneal_mirror.py``.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core import campaign_handcast_anneal as anneal
from softae.core.campaign_adopt_plan import HANDCAST_ANNEAL_EVENT
from softae.core.campaign_handcast_plan import (
    HANDCAST_MODE,
    ROUTE_MEASURE,
    ROUTE_RUN,
    plan_handcast,
)
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from tests.support.handcast_fixtures import (
    BOARD,
    PLAIN_WELLS,
    anneal_task_catalog,
    make_board,
    pin_rest_head,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def store(tmp_path):
    with DataStore(tmp_path / "proj") as s:
        make_board(s)
        yield s


def _sheet(tmp_path, text=None, **kw):
    return load_sheet(write_sheet(tmp_path / "s.toml", text or sheet_text(**kw)))


def _plan(sheet, store, chemistry, route=ROUTE_MEASURE, tasks=None):
    chem, sols = chemistry
    return plan_handcast(sheet, store, route=route, chem=chem, sols=sols,
                         tasks=anneal_task_catalog() if tasks is None else tasks)


def _register(plan, store, *, head_up=True, prepare=None) -> str:
    from softae.drivers.factory import create_manager

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        manager.get("syringe").set_head_state(head_up)
        if prepare is not None:
            prepare(manager)
        try:
            return await core.run_handcast_register(plan, manager=manager, data_store=store)
        finally:
            await manager.disconnect_all()

    return asyncio.run(_go())


def _events(store, run_id):
    path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# ── plan ─────────────────────────────────────────────────────────────────────

def test_plan_handcast_complete_sheet_no_refusals(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    assert plan.ok, plan.refusals
    assert plan.objective == "sigma"
    assert plan.production_measurement.preset == "Long"
    assert plan.conditions.temp_setpoint_C == 27.0
    assert plan.settle_exclude == {4}
    assert "EXCLUDED from the settle criterion" in plan.describe()


def test_plan_occupied_electrode_refused(tmp_path, chemistry, store):
    store.record_electrode_cast(BOARD, 2, run_id="other")
    plan = _plan(_sheet(tmp_path), store, chemistry)
    assert any("electrode(s) [2]" in r for r in plan.refusals), plan.refusals


def test_plan_board_pointer_mismatch_refused(tmp_path, chemistry, store):
    store.advance_board()
    plan = _plan(_sheet(tmp_path), store, chemistry)
    assert any("board pointer is board 4" in r for r in plan.refusals), plan.refusals


def test_plan_board_label_mismatch_refused(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path, board_label="OtherBoard"), store, chemistry)
    assert any("labelled 'NewBoard1'" in r for r in plan.refusals), plan.refusals


def test_plan_no_read_preset_refused(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path, production_preset=None), store, chemistry)
    assert any("no production read preset" in r for r in plan.refusals), plan.refusals


def test_plan_volume_mode_spec_objective_refused(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path, composition=False), store, chemistry)
    assert plan.objective == "mean_abs_z"
    assert any("not 'sigma'" in r for r in plan.refusals), plan.refusals


def test_plan_measure_without_anneal_block_warns_not_refused(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path, anneal=False), store, chemistry)
    assert plan.ok, plan.refusals
    assert any("anneal is not stated" in w for w in plan.warnings)


def test_plan_run_refuses_file_with_manual_anneal(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry, route=ROUTE_RUN)
    assert any("declares a manual anneal" in r for r in plan.refusals), plan.refusals
    no_anneal = _plan(_sheet(tmp_path, anneal=False), store, chemistry, route=ROUTE_RUN)
    assert not any("declares a manual anneal" in r for r in no_anneal.refusals)


# ── run A: registration ──────────────────────────────────────────────────────

def test_register_rows_no_pump_volumes_no_ledger_debit(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    run_a = _register(plan, store)
    rows = store.query_formulations(run_id=run_a)
    occ = store.electrode_occupancy_rows(BOARD)
    assert sorted(r["channel"] for r in rows) == [1, 2, 3, 4]
    assert all(r["pump0_uL"] == r["pump1_uL"] == r["pump2_uL"] == 0.0 for r in rows)
    assert all(r["deposit_area_mm2"] and r["predicted_thickness_um"] for r in rows)
    assert {r["sample_uuid"] for r in rows} == {o["sample_uuid"] for o in occ}
    assert store.query_runs()[0]["workflow_mode"] == HANDCAST_MODE
    assert store.run_outcome(run_a)["status"] == "done"
    assert all(store.reservoir_level_uL(p) is None for p in (0, 1, 2))
    run_dir = store.run_dir(run_a)
    assert (run_dir / core.HANDCAST_SOURCE).read_bytes() == plan.sheet.path.read_bytes()
    assert store.thickness_plan(f"handcast-{run_a}").assignment == {1: 80.0, 2: 160.0,
                                                                     3: 240.0}


def test_registered_run_plan_adoption_no_refusals(tmp_path, chemistry, store):
    """THE contract: run A is exactly what the adopt plan accepts as a dead run."""
    plan = _plan(_sheet(tmp_path), store, chemistry)
    run_a = _register(plan, store)
    adoption = core.plan_read(plan.sheet, store, run_a)
    assert adoption.ok, adoption.refusals
    assert adoption.channels == [1, 2, 3, 4]
    assert adoption.anneal.source == adopt.ANNEAL_SOURCE_OPERATOR
    assert adoption.anneal.reported_via == "sheet"
    assert adoption.anneal.actual_hold_s == pytest.approx(7200.0)
    assert adoption.anneal.target_C == 95.0


def test_registered_run_without_suggestions_adoption_refused(tmp_path, chemistry, store):
    """Fault control for the contract: drop run A's `suggestion` events → refused."""
    plan = _plan(_sheet(tmp_path), store, chemistry)
    run_a = _register(plan, store)
    path = store.run_dir(run_a) / "events.jsonl"
    kept = [x for x in path.read_text(encoding="utf-8").splitlines()
            if json.loads(x)["type"] != "suggestion"]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    assert any("no `suggestion` event" in r
               for r in core.plan_read(plan.sheet, store, run_a).refusals)


def test_register_wells_events_emitted_in_spec_order(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    types = [e["type"] for e in _events(store, _register(plan, store))]
    assert types[:4] == ["run_started", core.SHEET_EVENT, "handcast_route",
                         "stage_at_registration"]
    assert types.count("suggestion") == types.count("well_cast") == 4
    assert types[-2:] == [HANDCAST_ANNEAL_EVENT, "run_finished"]


def test_anneal_events_stage_still_at_setpoint_warns_not_blocks(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    seen: list[tuple[str, dict]] = []
    core._anneal_events(plan, {"stage_temp_sp_C": 95.2},
                        lambda t, **p: seen.append((t, p)))
    assert [t for t, _ in seen] == [HANDCAST_ANNEAL_EVENT, core.INCONSISTENT_EVENT]
    seen.clear()
    core._anneal_events(plan, {"stage_temp_sp_C": 27.0}, lambda t, **p: seen.append((t, p)))
    assert [t for t, _ in seen] == [HANDCAST_ANNEAL_EVENT]


def test_plan_read_reference_set_changed_refused(tmp_path, chemistry, store):
    run_a = _register(_plan(_sheet(tmp_path), store, chemistry), store)
    edited = _sheet(tmp_path, wells=PLAIN_WELLS)      # well 4 no longer a reference
    assert any("differ from those run" in r
               for r in core.plan_read(edited, store, run_a).refusals)


def test_plan_read_not_handcast_run_refused(tmp_path, chemistry, store):
    sheet = _sheet(tmp_path)
    other = store.start_run("x", mode="autonomous", campaign=sheet.spec.name)
    assert any("not a hand-cast registration" in r
               for r in core.plan_read(sheet, store, other).refusals)


def test_plan_read_conditions_read_after_sheet_end_not_refused(tmp_path, chemistry, store):
    """The operator ended the hold before run A; a later conditions read is expected."""
    plan = _plan(_sheet(tmp_path), store, chemistry)
    run_a = _register(plan, store)
    (store.run_dir(run_a) / "conditions.json").write_text(json.dumps({
        "completed_at": "2026-12-14T17:00:00+00:00",          # after the 22:10Z end
        "env": {"stage_temp_pv_C": 30.0}}), encoding="utf-8")
    adoption = core.plan_read(plan.sheet, store, run_a)
    assert adoption.ok, adoption.refusals
    assert adoption.anneal.actual_hold_s == pytest.approx(7200.0)


# ── route `run`: plan (H3) ───────────────────────────────────────────────────

_ANNEAL_PHASE = """[[spec.run_plan.phases]]
kind = "anneal"
scope = "per_batch"
anneal_task = "anneal_95C_2h"
hold_s = 7200.0
"""
_ANNEAL_CONDITIONS = """  [spec.run_plan.phases.conditions]
  name = "anneal"
  temp_setpoint_C = 27.0
  rh_setpoint_pct = 22.0
"""


def _run_plan(tmp_path, store, chemistry, rest_head, monkeypatch, **kw):
    pin_rest_head(monkeypatch, rest_head)
    return _plan(_sheet(tmp_path, anneal=False, **kw), store, chemistry, route=ROUTE_RUN)


def test_plan_run_without_manual_anneal_compiles_anneal_steps(tmp_path, chemistry, store,
                                                              monkeypatch):
    plan = _run_plan(tmp_path, store, chemistry, "down", monkeypatch)
    assert plan.ok, plan.refusals
    assert plan.rest_head == "down"
    assert [s.name for s in plan.anneal_steps] == [
        "anneal_to_flush_all", "anneal_rest_all", "anneal_all", "anneal_leave_rest_all"]
    page = plan.describe()
    assert "ANNEAL ON THE RIG" in page and "anneal (27 °C, 22 %RH)" in page
    assert "NOT performed" not in page


def test_plan_run_without_anneal_phase_refused(tmp_path, chemistry, store, monkeypatch):
    pin_rest_head(monkeypatch, "up")
    text = sheet_text(anneal=False).replace(_ANNEAL_PHASE + _ANNEAL_CONDITIONS, "")
    plan = _plan(_sheet(tmp_path, text), store, chemistry, route=ROUTE_RUN)
    assert any("exactly one ANNEAL phase" in r for r in plan.refusals), plan.refusals
    assert plan.anneal_steps == ()


def test_plan_run_anneal_without_rest_conditions_refused(tmp_path, chemistry, store,
                                                         monkeypatch):
    pin_rest_head(monkeypatch, "up")
    text = sheet_text(anneal=False).replace(_ANNEAL_PHASE + _ANNEAL_CONDITIONS,
                                            _ANNEAL_PHASE)
    plan = _plan(_sheet(tmp_path, text), store, chemistry, route=ROUTE_RUN)
    assert any("names no rest conditions" in r for r in plan.refusals), plan.refusals


def test_plan_run_uncatalogued_anneal_task_refused(tmp_path, chemistry, store, monkeypatch):
    from softae.core.task_catalog import TaskCatalog

    pin_rest_head(monkeypatch, "up")
    plan = _plan(_sheet(tmp_path, anneal=False), store, chemistry, route=ROUTE_RUN,
                 tasks=TaskCatalog())
    assert any("names task 'anneal_95C_2h'" in r for r in plan.refusals), plan.refusals


def test_plan_handcast_measure_route_no_anneal_compiled(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    assert plan.anneal_steps == () and plan.anneal_phase is None


# ── route `run`: run A anneals (H9, H10) ─────────────────────────────────────

@pytest.fixture
def executed(monkeypatch):
    from softae.workflows.workflow_executor import WorkflowExecutor

    seen: list[tuple[str, str, str]] = []
    original = WorkflowExecutor.run

    async def _spy(self, wf):
        seen.extend((s.name, s.instrument, s.method) for s in wf.resolve_steps())
        return await original(self, wf)

    monkeypatch.setattr(WorkflowExecutor, "run", _spy)
    return seen


def test_anneal_or_park_head_lowered_rest_down_steps_in_spec_order(tmp_path, chemistry,
                                                                    store, monkeypatch,
                                                                    executed):
    plan = _run_plan(tmp_path, store, chemistry, "down", monkeypatch)
    run_a = _register(plan, store, head_up=False)
    assert [(name, method) for name, _, method in executed] == [
        ("conditions_anneal_temp_sp_all", "write_sp"),
        ("conditions_anneal_temp_wait_all", "wait"),
        ("conditions_anneal_rh_sp_all", "set_setpoint"),
        ("conditions_anneal_rh_start_all", "start"),
        ("conditions_anneal_rh_wait_all", "wait"),
        ("handcast_head_retract", "head_retract"),
        ("anneal_to_flush_all", "move_to"),
        ("anneal_rest_all", "head_descend"),
        ("anneal_all", "anneal"),
        ("anneal_leave_rest_all", "head_retract")]
    types = [e["type"] for e in _events(store, run_a)]
    tail = [t for t in types if t.startswith("handcast_") and t != core.SHEET_EVENT]
    assert tail == ["handcast_route", anneal.REST_CONDITIONS_EVENT, anneal.HEAD_RETRACT_EVENT,
                    anneal.ANNEAL_STARTED_EVENT, anneal.ANNEAL_COMPLETED_EVENT]
    retract = next(e for e in _events(store, run_a) if e["type"] == anneal.HEAD_RETRACT_EVENT)
    assert retract["believed_up"] is False and retract["commanded"] is True
    assert store.run_outcome(run_a)["status"] == "done"


def test_anneal_or_park_head_believed_up_rest_up_no_head_command(tmp_path, chemistry,
                                                                  store, monkeypatch,
                                                                  executed):
    plan = _run_plan(tmp_path, store, chemistry, "up", monkeypatch)
    run_a = _register(plan, store, head_up=True)
    assert not [x for x in executed if x[1] in ("syringe", "stage")]
    assert ("anneal_all", "temp_controller", "anneal") in executed
    started = next(e for e in _events(store, run_a) if e["type"] == anneal.ANNEAL_STARTED_EVENT)
    assert started["rest_head"] == "up" and started["params"]["hold_time_s"] == 7200.0
    assert started["timeout_s"] > 7200.0


def test_anneal_or_park_driver_event_recorded_in_run_a(tmp_path, chemistry, store,
                                                        monkeypatch):
    """The D8 hook is wired for the anneal: a driver ``anneal_*`` note lands in run A."""
    plan = _run_plan(tmp_path, store, chemistry, "up", monkeypatch)

    def _prepare(manager):
        temp = manager.get("temp_controller")
        real = temp.anneal

        def _noting(**kw):
            temp._note("anneal_hold_started", target_C=kw["target_temp_C"],
                       hold_s=kw["hold_time_s"])
            return real(**kw)
        temp.anneal = _noting

    run_a = _register(plan, store, prepare=_prepare)
    assert any(e["type"] == "anneal_hold_started" for e in _events(store, run_a))


@pytest.fixture
def parked(monkeypatch):
    from types import SimpleNamespace

    from softae.core import shutdown

    calls: list[str] = []

    def _park(_manager, reason):
        calls.append(reason)
        return SimpleNamespace(ok=True, actions=["heater_off"], errors=[], skipped=[])

    monkeypatch.setattr(shutdown, "park_on_shutdown", _park)
    return calls


def _run_both(plan, store, prepare=None):
    """``run_handcast`` (A then B) on a connected mock manager."""
    from softae.drivers.factory import create_manager

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        if prepare is not None:
            prepare(manager)
        try:
            return await core.run_handcast(plan, manager=manager, data_store=store)
        finally:
            await manager.disconnect_all()

    return asyncio.run(_go())


def _assert_parked_once_no_run_b(store, run_a, parked):
    assert len(parked) == 1, parked
    assert store.run_outcome(run_a)["status"] == "error"
    assert [r["run_id"] for r in store.query_runs()] == [run_a]          # no run B
    types = [e["type"] for e in _events(store, run_a)]
    assert types.count("safe_park") == 1 and anneal.ANNEAL_FAILED_EVENT in types
    assert anneal.ANNEAL_COMPLETED_EVENT not in types and "run_finished" not in types


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, asyncio.CancelledError])
def test_anneal_or_park_interrupt_parks_once_marked_no_run_b(tmp_path, chemistry, store,
                                                             monkeypatch, parked, interrupt):
    """An interrupt AT the anneal's await: parked once, re-raised as itself, marked."""
    plan = _run_plan(tmp_path, store, chemistry, "down", monkeypatch)
    real = adopt._run_workflow

    async def _interrupted(manager, data_store, run_id, wf):
        if wf.name.endswith("_handcast_anneal"):
            raise interrupt()
        return await real(manager, data_store, run_id, wf)

    monkeypatch.setattr(adopt, "_run_workflow", _interrupted)
    with pytest.raises(interrupt) as info:
        _run_both(plan, store)
    marker = anneal.parked_by_run_a(info.value)
    assert marker is not None and marker["rest_head"] == "down"
    _assert_parked_once_no_run_b(store, marker["run_a"], parked)


def test_run_anneal_failure_parks_run_a_error_no_run_b(tmp_path, chemistry, store,
                                                       monkeypatch, parked):
    plan = _run_plan(tmp_path, store, chemistry, "up", monkeypatch)

    def _prepare(manager):
        def _boom(**_kw):
            raise RuntimeError("heater fault")
        manager.get("temp_controller").anneal = _boom

    with pytest.raises(core.AnnealFailed) as info:
        _run_both(plan, store, _prepare)
    assert "heater fault" in parked[0]
    assert anneal.parked_by_run_a(info.value) == {"run_a": info.value.run_a,
                                                  "rest_head": "up"}
    _assert_parked_once_no_run_b(store, info.value.run_a, parked)


def test_run_handcast_full_measure_plan_refused(tmp_path, chemistry, store):
    plan = _plan(_sheet(tmp_path), store, chemistry)
    with pytest.raises(adopt.AdoptionRefused, match="needs a 'run' plan"):
        asyncio.run(core.run_handcast_full(plan, manager=None, data_store=store))
    assert store.query_runs() == []
