"""Hand-cast plan and run A (registration), and the contract with the adopt plan.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §3-§6, build step 1. Every store
is a ``tmp_path`` project; the rig is the mock manager; nothing touches ``data/``.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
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
    make_board,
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


def _sheet(tmp_path, **kw):
    return load_sheet(write_sheet(tmp_path / "s.toml", sheet_text(**kw)))


def _plan(sheet, store, chemistry, route=ROUTE_MEASURE):
    chem, sols = chemistry
    return plan_handcast(sheet, store, route=route, chem=chem, sols=sols)


def _register(plan, store) -> str:
    from softae.drivers.factory import create_manager

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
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
