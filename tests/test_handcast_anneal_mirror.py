"""Parity: the hand-cast anneal MIRROR against the campaign engine's own compile.

``deposition_recipe._anneal_steps`` is a closure inside
``build_recipe_deposition_workflow``, so ``campaign_handcast_plan.anneal_phase_steps``
copies it (spec ``handcast_adopt_spec.md`` §8 step 2, §9; D2 removes the copy). These
tests compile the SAME ANNEAL phase both ways under both ``[purge] rest_head`` values
and require identical steps — rest conditions included, since run A establishes them
with the suffix the engine uses at a per-batch boundary. A change to the campaign
anneal (ceiling derivation, override order, bracket, tags) turns this file red
instead of letting the two silently diverge.
"""

from __future__ import annotations

import dataclasses

import pytest

from softae.core.campaign_handcast_plan import anneal_phase_steps, resolve_rest_head
from softae.core.deposition_recipe import (
    PlanCompileError,
    build_recipe_deposition_workflow,
    get_deposition_recipe,
)
from softae.core.handcast_sheet import load_sheet
from softae.core.phase_setpoints import PhaseSetpoints
from softae.core.run_plan import PhaseKind, PhaseScope, RunPhase, RunPlan
from tests.support.handcast_fixtures import (
    anneal_task_catalog,
    pin_rest_head,
    sheet_text,
    write_sheet,
)

REST = PhaseSetpoints("anneal", 27.0, 22.0)
PHASES = {
    "task_only": dict(anneal_task="anneal_95C_2h", conditions=REST),
    "hold_override": dict(anneal_task="anneal_95C_2h", hold_s=3600.0, conditions=REST),
    "cure_and_ramp": dict(anneal_task="anneal_95C_2h", cure_temp_C=90.0,
                          ramp_C_per_min=2.0, conditions=REST),
    "anneal_params": dict(anneal_task="anneal_95C_2h", conditions=REST,
                          anneal_params={"tolerance": 0.5, "approach_timeout_s": 9000.0}),
    "long_hold_outgrows_ceiling": dict(anneal_task="anneal_150C_5min", hold_s=14400.0,
                                       conditions=REST),
    "no_conditions": dict(anneal_task="anneal_95C_2h"),
}


def _engine_steps(rp: RunPhase, catalog) -> list:
    """The campaign engine's compile of FORMULATE -> *rp*, over no channels.

    No channels and no startup/teardown flush, so ``setup`` holds exactly what the
    engine emits at the ANNEAL boundary: its conditions, then ``_anneal_steps``.
    """
    recipe = dataclasses.replace(get_deposition_recipe("single_drop"),
                                 startup_method="", final_method="")
    wf = build_recipe_deposition_workflow(
        recipe, [], {}, catalog=catalog, pump_ids=[0, 1, 2], dispense_rate=100.0,
        flush_rate=500.0, flush_factor=3.0, settle_factor=2.0,
        pcb={"grid": [8, 4], "spacing_mm": [10, 10]}, origin_xy=(43.5, 50.0),
        run_plan=RunPlan((RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE), rp)))
    return list(wf.setup)


def _mirror_steps(rp: RunPhase, catalog) -> list:
    """What run A executes at the same boundary (rest conditions, then the anneal)."""
    rest = rp.conditions.establish_steps("all") if rp.conditions is not None else []
    return rest + anneal_phase_steps(rp, catalog, resolve_rest_head())


@pytest.mark.parametrize("rest_head", ["down", "up"])
@pytest.mark.parametrize("case", sorted(PHASES))
def test_anneal_steps_match_engine_compile_equal(monkeypatch, rest_head, case):
    pin_rest_head(monkeypatch, rest_head)
    catalog = anneal_task_catalog()
    rp = RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH, **PHASES[case])
    engine = _engine_steps(rp, catalog)
    assert any(s.method == "anneal" for s in engine)          # the compile emitted a cure
    assert _mirror_steps(rp, catalog) == engine


@pytest.mark.parametrize("rest_head", ["down", "up"])
def test_anneal_steps_sheet_spec_phase_match_engine_equal(tmp_path, monkeypatch, rest_head):
    """The phase as a real hand-cast sheet's [spec] carries it, not a hand-built one."""
    pin_rest_head(monkeypatch, rest_head)
    spec = load_sheet(write_sheet(tmp_path / "s.toml", sheet_text(anneal=False))).spec
    rp = next(p for p in spec.run_plan.phases if p.kind is PhaseKind.ANNEAL)
    catalog = anneal_task_catalog()
    assert _mirror_steps(rp, catalog) == _engine_steps(rp, catalog)


def test_anneal_steps_rest_head_mismatch_differs(monkeypatch):
    """Control: the comparison CAN fail — the two poses compile to different steps."""
    catalog = anneal_task_catalog()
    rp = RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH, **PHASES["task_only"])
    pin_rest_head(monkeypatch, "down")
    engine_down = _engine_steps(rp, catalog)
    assert [s.name for s in engine_down][-4:] == [
        "anneal_to_flush_all", "anneal_rest_all", "anneal_all", "anneal_leave_rest_all"]
    pin_rest_head(monkeypatch, "up")
    assert _mirror_steps(rp, catalog) != engine_down


def test_anneal_steps_long_hold_ceiling_outlasts_hold_derived(monkeypatch):
    """The mirror's ceiling is derived from the overridden hold, not the task's 600 s."""
    pin_rest_head(monkeypatch, "up")
    rp = RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                  **PHASES["long_hold_outgrows_ceiling"])
    (step,) = anneal_phase_steps(rp, anneal_task_catalog(), resolve_rest_head())
    assert step.params["hold_time_s"] == 14400.0
    assert step.timeout_s > 14400.0


def test_anneal_steps_uncatalogued_task_refused(monkeypatch):
    pin_rest_head(monkeypatch, "up")
    rp = RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH, anneal_task="anneal_95C_2hh")
    with pytest.raises(PlanCompileError, match="anneal_95C_2h"):
        anneal_phase_steps(rp, anneal_task_catalog(), resolve_rest_head())


def test_resolve_rest_head_invalid_value_refused(monkeypatch):
    pin_rest_head(monkeypatch, "sideways")
    with pytest.raises(PlanCompileError, match="rest_head"):
        resolve_rest_head()
