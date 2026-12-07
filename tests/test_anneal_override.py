"""The effective cure: one calculation, agreeing with what the emitter compiles.

``docs/SubAgent docs/anneal_override_spec.md`` Lane B. The catalogs here are
built in memory (the shipped placeholder task catalog plus one anneal task), so
nothing depends on this machine's ``data/``.
"""

from __future__ import annotations

import pytest

from softae.core.anneal_override import (
    RUN,
    TASK,
    UNKNOWN,
    SetpointLimits,
    anneal_record,
    cure_limit_problems,
    effective_cure,
)
from softae.core.deposition_recipe import (
    build_recipe_deposition_workflow,
    get_deposition_recipe,
)
from softae.core.run_plan import PhaseKind, PhaseScope, RunPhase, RunPlan
from softae.core.task_catalog import Task, TaskCatalog
from tests.support.fixture_catalog import default_task_catalog

PCB = {"grid": [8, 4], "spacing_mm": [10, 10]}
TASK_NAME = "anneal_110C_2h"
LIMITS = SetpointLimits(5.0, 200.0, "test limits")


def anneal_task() -> Task:
    """The spec's worked example: 110 °C, 2 h, 4 °C/min, timeout 10 200 s."""
    return Task(name=TASK_NAME, instrument="temp_controller", method="anneal",
                timeout_s=10200.0,
                params={"target_temp_C": 110, "hold_time_s": 7200,
                        "ramp_rate_C_per_min": 4, "tolerance": 1.0})


def catalog() -> TaskCatalog:
    cat = default_task_catalog()
    cat.add(anneal_task())
    return cat


def anneal_phase(**kw) -> RunPhase:
    return RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH, anneal_task=TASK_NAME, **kw)


def plan(**kw) -> RunPlan:
    return RunPlan((RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
                    anneal_phase(**kw)))


def compiled_anneal_step(run_plan: RunPlan, cat: TaskCatalog):
    """The anneal step the real deposition engine emits for *run_plan*."""
    wf = build_recipe_deposition_workflow(
        get_deposition_recipe("single_drop"), [21], {21: [1.0, 1.0, 1.0]},
        catalog=cat, pump_ids=[0, 1, 2], dispense_rate=100.0, flush_rate=500.0,
        flush_factor=3.0, settle_factor=2.0, settle_base_s=0.0,
        start_flush_uL=[80, 80, 80], pcb=PCB, origin_xy=(43.5, 50.0),
        run_plan=run_plan)
    (step,) = [s for s in (*wf.setup, *wf.loop_steps, *wf.teardown)
               if s.method == "anneal"]
    return step


# ── effective_cure ───────────────────────────────────────────────────────────

def test_effective_cure_marks_overridden_and_inherited_fields():
    cure = effective_cure(anneal_phase(cure_temp_C=95.0, ramp_C_per_min=2.0),
                          catalog(), index=2)

    assert (cure.temperature.value, cure.temperature.source,
            cure.temperature.task_value) == (95.0, RUN, 110)
    assert (cure.hold.value, cure.hold.source) == (7200.0, TASK)
    assert (cure.ramp.value, cure.ramp.source, cure.ramp.task_value) == (2.0, RUN, 4)
    assert cure.overridden == ("cure_temp_C", "ramp_C_per_min")
    assert cure.timeout_s == 20700.0
    assert cure.describe() == ("cure 95 °C (run; task 110 °C) · hold 2h (task) · "
                               "ramp 2 °C/min (run; task 4) · ceiling 5.75h")


def test_effective_cure_no_override_everything_from_task():
    cure = effective_cure(anneal_phase(), catalog())
    assert cure.overridden == ()
    assert {v.source for v in cure.values} == {TASK}
    assert cure.describe() == ("cure 110 °C (task) · hold 2h (task) · "
                               "ramp 4 °C/min (task) · ceiling 5.75h")


@pytest.mark.parametrize("overrides", [
    {},
    {"cure_temp_C": 95.0, "ramp_C_per_min": 2.0},
    {"hold_s": 28800.0},
    {"cure_temp_C": 60.0, "hold_s": 600.0, "ramp_C_per_min": 1.5},
    {"anneal_params": {"tolerance": 0.5, "target_temp_C": 70}},
])
def test_effective_cure_matches_emitted_step_params_and_timeout(overrides):
    """One authority: the record is compared with a REAL compile, not re-derived.

    The parametrisation is its own control — the cases move every compared value
    away from the task's, so an ``effective_cure`` that ignored the run (or a
    compile that did) could not satisfy them all.
    """
    cat = catalog()
    run_plan = plan(**overrides)
    step = compiled_anneal_step(run_plan, cat)
    cure = effective_cure(run_plan.phases[1], cat, index=2)

    for value in cure.values:
        assert value.value == step.params[value.param], value.param
    assert cure.timeout_s == step.timeout_s


def test_effective_cure_hold_override_raises_the_ceiling_with_the_step():
    """The control for the comparison above: an overridden hold moves the ceiling."""
    cat = catalog()
    long_hold = effective_cure(anneal_phase(hold_s=28800.0), cat)
    plain = effective_cure(anneal_phase(), cat)
    assert long_hold.timeout_s == 28800 * 1.25 + 900 + 10800
    assert long_hold.timeout_s != plain.timeout_s


@pytest.mark.parametrize("cat, why", [
    (None, "no task catalog supplied"),
    (TaskCatalog(), f"task '{TASK_NAME}' is not in the task catalog"),
])
def test_effective_cure_unknown_task_invents_no_values(cat, why):
    cure = effective_cure(anneal_phase(cure_temp_C=95.0), cat, index=2)

    assert cure.task_resolved is False and cure.why_unresolved == why
    assert (cure.temperature.value, cure.temperature.source) == (95.0, RUN)
    assert cure.temperature.task_value is None
    for value in (cure.hold, cure.ramp):
        assert (value.value, value.source) == (None, UNKNOWN)
    assert cure.timeout_s is None
    assert cure.describe() == ("cure 95 °C (run; task unknown) · hold unknown · "
                               f"ramp unknown · ceiling unknown — {why}")


def test_effective_cure_task_silent_on_ramp_says_not_stated():
    """A task that states no ramp is read and silent — not unknown, not zero."""
    cat = TaskCatalog()
    silent = anneal_task()
    del silent.params["ramp_rate_C_per_min"]
    cat.add(silent)
    cure = effective_cure(anneal_phase(), cat)
    assert (cure.ramp.value, cure.ramp.source) == (None, TASK)
    assert "ramp not stated (task)" in cure.describe()


def test_effective_cure_non_anneal_phase_refused():
    with pytest.raises(ValueError, match="not an ANNEAL phase"):
        effective_cure(RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH), catalog())


# ── anneal_record ────────────────────────────────────────────────────────────

def test_anneal_record_one_entry_per_anneal_phase():
    record = anneal_record(plan(ramp_C_per_min=2.0), catalog())
    assert record == [{
        "phase": 2, "task": TASK_NAME, "task_resolved": True,
        "effective": {"target_temp_C": 110.0, "hold_time_s": 7200.0,
                      "ramp_rate_C_per_min": 2.0},
        "overridden": ["ramp_C_per_min"], "timeout_s": 20700.0,
    }]


def test_anneal_record_no_anneal_phase_none():
    no_anneal = RunPlan((RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),))
    assert anneal_record(no_anneal, catalog()) is None
    assert anneal_record(None, catalog()) is None


# ── cure_limit_problems ──────────────────────────────────────────────────────

@pytest.mark.parametrize("temp", [250.0, 3.0])
def test_cure_limit_problems_outside_limits_named(temp):
    problems = cure_limit_problems(plan(cure_temp_C=temp), LIMITS)
    assert len(problems) == 1
    assert problems[0].startswith(f"phase #2: cure_temp_C = {temp:g} °C")
    assert "[5, 200] °C (test limits)" in problems[0]


@pytest.mark.parametrize("temp", [5.0, 95.0, 200.0])
def test_cure_limit_problems_inside_limits_none(temp):
    assert cure_limit_problems(plan(cure_temp_C=temp), LIMITS) == []


def test_cure_limit_problems_no_override_never_reads_limits(monkeypatch):
    """No ``cure_temp_C``, no config read: an existing spec cannot be affected."""
    from softae.core import anneal_override

    def _never():
        raise AssertionError("limits read for a plan with no cure override")

    monkeypatch.setattr(anneal_override, "cure_setpoint_limits", _never)
    assert cure_limit_problems(plan(hold_s=600.0, ramp_C_per_min=2.0)) == []
    assert cure_limit_problems(None) == []
    with pytest.raises(AssertionError):           # the control: it is reachable
        cure_limit_problems(plan(cure_temp_C=95.0))


# ── resume: the digest, and the spec round trip ──────────────────────────────
#
# Resume does not rebuild a spec from the checkpoint: the caller re-supplies it
# (GUI save or CLI TOML), and `load_resume_plan` compares the checkpoint's
# `fingerprint` and `fields.run_plan_digest` (written by
# `serialize_campaign_spec`) against it. The run plan is outside the
# fingerprint, so the digest is the only thing that sees a re-tuned cure.

#: `_run_plan_digest(plan())` / `(plan(hold_s=3600.0))` as computed by the
#: source at HEAD 3ff994c, before `cure_temp_C`/`ramp_C_per_min` existed — from
#: a `git archive` copy, imported with that copy verified first on the path.
PRE_FEATURE_DIGEST = {"bare": "af89fc66725aaaeb", "hold": "42610b69e9eb3019"}


def _assert_override_moves_digest(field: str, values: tuple[float, float]) -> None:
    """An override moves the digest, each value to its own; no override leaves
    it where a plan built before the feature existed put it."""
    from softae.core.autonomous_wiring import _run_plan_digest

    bare = _run_plan_digest(plan())
    first, second = (_run_plan_digest(plan(**{field: v})) for v in values)

    assert len({bare, first, second}) == 3
    assert bare == PRE_FEATURE_DIGEST["bare"]
    assert _run_plan_digest(plan(hold_s=3600.0)) == PRE_FEATURE_DIGEST["hold"]


def test_run_plan_digest_cure_temp_override_changes_digest():
    _assert_override_moves_digest("cure_temp_C", (95.0, 110.0))


def test_run_plan_digest_ramp_override_changes_digest():
    _assert_override_moves_digest("ramp_C_per_min", (2.0, 4.0))


def test_spec_round_trip_cure_override_survives_dict_and_reaches_emitted_step(
        monkeypatch):
    import json

    from softae.core import anneal_override
    from softae.core.autonomous_wiring import (
        CampaignSpec,
        _run_plan_digest,
        serialize_campaign_spec,
    )
    from softae.core.campaign_spec_io import spec_from_dict, spec_to_dict

    monkeypatch.setattr(anneal_override, "cure_setpoint_limits", lambda: LIMITS)
    space = {"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}}
    original = CampaignSpec(name="c", parameter_space=space,
                            run_plan=plan(cure_temp_C=95.0, ramp_C_per_min=2.0))

    reloaded = spec_from_dict(spec_to_dict(original))

    anneal = reloaded.run_plan.phases[1]
    assert (anneal.cure_temp_C, anneal.ramp_C_per_min) == (95.0, 2.0)
    step = compiled_anneal_step(reloaded.run_plan, catalog())
    assert step.params["target_temp_C"] == 95.0
    assert step.params["ramp_rate_C_per_min"] == 2.0
    # What resume compares: the checkpoint's digest against the re-supplied
    # spec's. Equal after the round trip, so a resume from a saved spec does
    # not warn — and not equal to the task-only plan's, so it could.
    stored = json.loads(serialize_campaign_spec(original))["fields"]["run_plan_digest"]
    assert stored == _run_plan_digest(reloaded.run_plan)
    assert stored != _run_plan_digest(plan())
