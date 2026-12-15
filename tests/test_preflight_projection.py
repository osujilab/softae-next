"""Campaign preflight: stock feasibility and projected duration (P5.2).

Duration is reported as a **rate with bounds**, never a single ETA — a Bayesian
campaign stops on a convergence criterion, not a known iteration count, so a
confident finish time would be a fabrication.
"""

from __future__ import annotations

import pytest

from softae.analysis.rh_floor import TemperatureBin
from softae.config import loader
from softae.core.autonomous_wiring import CampaignSpec, build_trial_workflow
from softae.core.deposition_recipe import PlanCompileError
from softae.core.eis_scripts import EISParams
from softae.core.measurement_spec import MeasurementSpec
from softae.core.phase_setpoints import CONDITIONS_PHASE_TAG, PhaseSetpoints
from softae.core.preflight import (
    CONDITIONS_PHASE,
    CampaignProjection,
    approach_ceiling_s,
    commanded_conditions,
    estimate_eis_duration,
    estimate_step_duration,
    estimate_workflow_duration,
    per_iteration_draw,
    project_campaign,
    rh_floor_advisories,
    unconditioned_start_warnings,
)
from softae.core.reservoir import ReservoirLedger
from softae.core.run_plan import (
    PhaseKind,
    PhaseScope,
    RunPhase,
    RunPlan,
    SettlePlan,
)
from softae.core.task_catalog import TaskCatalog
from softae.workflows.workflow_model import WorkflowStep


@pytest.fixture(scope="module")
def catalog() -> TaskCatalog:
    return TaskCatalog.load_toml(loader.tasks_toml_path())


def _spec(**over) -> CampaignSpec:
    base = dict(
        name="proj", channels=(21, 22), pcb_name="SoftAE_EIS_4Stripe",
        parameter_space={
            "vol_p0": {"type": "float", "low": 5.0, "high": 30.0},
            "vol_p1": {"type": "float", "low": 5.0, "high": 30.0},
        },
        vol_params=("vol_p0", "vol_p1"), pump_ids=(0, 1),
        two_phase=True, budget=20,
    )
    base.update(over)
    return CampaignSpec(**base)


def _step(method, **params) -> WorkflowStep:
    return WorkflowStep(name=method, instrument="x", method=method, params=params)


# ── Step-level estimates ─────────────────────────────────────────────────────

class TestStepDuration:
    def test_a_pump_step_is_volume_over_rate(self):
        # 100 µL at 200 µL/min = 30 s
        assert estimate_step_duration(
            _step("single_pump", rate=200, dispense_vol=100)) == pytest.approx(30.0)

    def test_proportional_extrusion_uses_the_slowest_pump(self):
        """Rates are split so all components extrude together; max, not sum."""
        s = _step("single_drop_simul", vols=[20.0, 10.0], disp_rates=[50.0, 25.0])
        # both are 24 s; the pair finishes together, not in 48 s
        assert estimate_step_duration(s) == pytest.approx(24.0)

    def test_dwells_are_included(self):
        s = _step("single_drop_simul", vols=[20.0], disp_rates=[50.0],
                  elution_wait_s=48.0, wick_dwell_s=5.0)
        assert estimate_step_duration(s) == pytest.approx(24.0 + 53.0)

    def test_time_scale_scales_dwells(self):
        """Mock/demo runs set time_scale=0, and the projection must follow."""
        s = _step("single_drop_simul", vols=[20.0], disp_rates=[50.0],
                  elution_wait_s=48.0, time_scale=0.0)
        assert estimate_step_duration(s) == pytest.approx(24.0)

    def test_precondition_estimate_default_timing_two_wicks_plus_wait(self):
        """Was pinned at 18 s: the preload's pump time alone, no wait, no wick.

        Changed for C6 (``cast_timing_overfill_spec.md``): the estimate is what
        the routine sleeps. 30 µL (flush_factor 3) at 100 µL/min is 18 s of
        pumping, which runs INSIDE the post-preload wait of 60 + 2 x 18 = 96 s,
        so it is not billed a second time; each wick takes the driver's 5 s.
        """
        s = _step("precondition_flush", vol_list=[10.0], rate_list=[100.0],
                  flush_factor=3.0, plug_ids=[])
        assert estimate_step_duration(s) == pytest.approx(96.0 + 2 * 5.0)

    def test_precondition_estimate_stated_timing_scales_wait_and_both_wicks(self):
        s = _step("precondition_flush", vol_list=[10.0], rate_list=[100.0],
                  flush_factor=3.0, plug_ids=[], preload_wait_scale=2.0,
                  wick_dwell_s=10.0)
        assert estimate_step_duration(s) == pytest.approx(2 * 96.0 + 2 * 10.0)

    def test_an_anneal_hold_dominates(self):
        assert estimate_step_duration(
            _step("anneal", hold_time_s=14400.0)) == pytest.approx(14400.0)

    def test_an_unmodelled_step_is_unknown_not_free(self):
        """Counting it as zero would understate the projection as if precise."""
        assert estimate_step_duration(_step("some_novel_method")) is None

    def test_a_zero_rate_does_not_divide_by_zero(self):
        assert estimate_step_duration(
            _step("single_pump", rate=0, dispense_vol=100)) == 0.0


def test_precondition_estimate_compiled_step_moves_with_campaign_timing(catalog):
    """The Final Check prices the timing the compiled step carries.

    Scale 1 -> 2 adds one scale-1 wait; wick 5 -> 10 adds 5 s at each of two
    visits. The oracle is the wait's own arithmetic on the step's volumes and
    rates, so a constant term in the estimate cancels out of the difference.
    """
    params = {"vol_p0": 20.0, "vol_p1": 10.0}

    def precondition(scale: float, wick: float) -> WorkflowStep:
        wf = build_trial_workflow(
            _spec(preload_wait_scale=scale, precondition_wick_dwell_s=wick),
            params, catalog=catalog)
        return next(s for s in wf.resolve_steps() if s.name == "precondition_ch21")

    low, high = precondition(1.0, 5.0), precondition(2.0, 10.0)
    preload_uL = sum(low.params["vol_list"]) * low.params["flush_factor"]
    wait_s = 60.0 + preload_uL / sum(low.params["rate_list"]) * 2 * 60.0
    assert estimate_step_duration(high) - estimate_step_duration(low) == (
        pytest.approx(wait_s + 2 * 5.0))


# ── EIS sweep model ──────────────────────────────────────────────────────────

class TestEISDuration:
    def test_lower_frequencies_cost_more(self):
        fast = estimate_eis_duration(EISParams(f_hi=200_000, f_lo_mHz=4_000, npts=35))
        slow = estimate_eis_duration(EISParams(f_hi=200_000, f_lo_mHz=100, npts=35))
        assert slow > fast * 5

    def test_more_points_cost_more(self):
        few = estimate_eis_duration(EISParams(npts=10))
        many = estimate_eis_duration(EISParams(npts=40))
        assert many > few

    def test_degenerate_parameters_do_not_raise(self):
        assert estimate_eis_duration(EISParams(npts=0)) == 0.0


#: What one channel of each preset **actually** cost on this rig, from timestamp
#: deltas in production runs and reproducible to ±0.1 s over four months. These
#: are the three points the sweep model's two constants were fitted to;
#: ``Longest`` has never been timed and deliberately has no entry.
#:
#: The ``Quick`` row is the **20 Hz** sweep, spelled out as explicit ``EISParams``
#: rather than resolved from the preset for exactly this reason: the preset moved
#: to 7 Hz on 2026-08-14 and its entry in ``EIS_MEASURED_S_PER_CHANNEL`` was
#: retired with it. The fit was still made against these three, so this stays a
#: valid statement about the model even though only two presets are now "timed".
#: The 2026-08-17 bench session (channel 1, all four presets interleaved). These
#: are the *current* grids; the previous table here held the pre-retune ones.
MEASURED_S_PER_CHANNEL = {
    "Quick":    (EISParams(f_hi=200_000, f_lo_mHz=6_475, npts=27), 17.50),
    "Standard": (EISParams(f_hi=200_000, f_lo_mHz=3_912, npts=34), 37.19),
    "Extended": (EISParams(f_hi=200_000, f_lo_mHz=1_351, npts=53), 120.42),
    "Longest":  (EISParams(f_hi=200_000, f_lo_mHz=228, npts=39), 516.44),
}

#: Two constants cannot fit four points. ~9 % is what the best pair achieves, and
#: a third parameter buys only ~1 %, so this tolerance is the functional form's
#: limit and not slack left for a future edit to hide in.
DURATION_TOL_REL = 0.10


class TestEISDurationAgainstTheBench:
    """The point of this class: turn "the model is roughly right" into "the model
    is unchanged". It ran ~10x low for four months and nothing caught it, because
    nothing compared it to a stopwatch."""

    @pytest.mark.parametrize("preset", sorted(MEASURED_S_PER_CHANNEL))
    def test_model_eis_duration_matches_the_bench(self, preset):
        from softae.core.preflight import model_eis_duration

        params, measured = MEASURED_S_PER_CHANNEL[preset]
        assert model_eis_duration(params) == pytest.approx(
            measured, rel=DURATION_TOL_REL)

    @pytest.mark.parametrize("preset", sorted(MEASURED_S_PER_CHANNEL))
    def test_model_eis_duration_old_constants_fail_the_bench(self, preset, monkeypatch):
        # Proves the pin above has teeth. The pre-correction constants were 3.0
        # cycles and a 0.05 s floor; if this test can pass with those, it is not
        # measuring anything.
        import softae.core.preflight as preflight

        monkeypatch.setattr(preflight, "EIS_CYCLES_PER_POINT", 3.0)
        monkeypatch.setattr(preflight, "EIS_MIN_POINT_S", 0.05)
        params, measured = MEASURED_S_PER_CHANNEL[preset]
        assert preflight.model_eis_duration(params) != pytest.approx(
            measured, rel=DURATION_TOL_REL)

    @pytest.mark.parametrize("preset", sorted(MEASURED_S_PER_CHANNEL))
    def test_estimate_returns_the_stopwatch_exactly_not_the_model(self, preset):
        """The 2026-08-17 change: a timed grid must return its measurement, not a
        model of it. Modelling ``Quick`` cost every projection 22.8 % while the
        real number sat unused in the same module."""
        params, measured = MEASURED_S_PER_CHANNEL[preset]
        assert estimate_eis_duration(params) == pytest.approx(measured, abs=0.01)

    def test_eis_duration_basis_is_measured_for_every_shipped_preset(self):
        from softae.core.preflight import eis_duration_basis

        for preset in MEASURED_S_PER_CHANNEL:
            assert eis_duration_basis(preset) == "measured"
        assert eis_duration_basis(None) == "extrapolated"
        assert eis_duration_basis("NoSuchPreset") == "extrapolated"

    def test_a_sweep_off_every_timed_grid_is_extrapolated_and_modelled(self):
        """The fallback still exists and is still labelled. A custom ``f_lo``
        matches no anchor, so it must model rather than borrow a neighbour's
        stopwatch."""
        from softae.core.preflight import measured_duration_s, model_eis_duration

        custom = EISParams(f_hi=200_000, f_lo_mHz=500, npts=31)
        assert measured_duration_s(custom) is None
        assert estimate_eis_duration(custom) == pytest.approx(
            model_eis_duration(custom))


# ── Whole-workflow roll-up ───────────────────────────────────────────────────

class TestWorkflowEstimate:
    def test_a_real_trial_is_fully_timed(self, catalog):
        from softae.core.autonomous_wiring import build_trial_workflow

        wf = build_trial_workflow(
            _spec(), {"vol_p0": 20.0, "vol_p1": 10.0}, catalog=catalog)
        est = estimate_workflow_duration(wf)

        assert est.n_steps > 0
        assert est.total_s > 0
        assert est.is_complete, f"{est.n_unknown} step(s) untimed"

    def test_unknown_steps_are_counted_not_hidden(self):
        class _WF:
            def resolve_steps(self):
                return [_step("single_pump", rate=100, dispense_vol=100),
                        _step("mystery")]

        est = estimate_workflow_duration(_WF())
        assert est.n_unknown == 1
        assert not est.is_complete


class TestDraw:
    def test_per_pump_draw_comes_from_the_built_workflow(self, catalog):
        """Reflects what the hardware is commanded, correction included."""
        from softae.core.autonomous_wiring import build_trial_workflow

        wf = build_trial_workflow(
            _spec(), {"vol_p0": 20.0, "vol_p1": 10.0}, catalog=catalog)
        draw = per_iteration_draw(wf)

        assert set(draw) >= {0, 1}
        assert all(v > 0 for v in draw.values())

    def test_a_zeroed_component_draws_nothing(self):
        class _WF:
            def resolve_steps(self):
                return [_step("single_drop_simul", ids=[0, 1], vols=[20.0, 0.0])]

        assert per_iteration_draw(_WF()) == {0: 20.0}


# ── Projection and its verdict ───────────────────────────────────────────────

class TestProjection:
    def test_projects_time_and_draw(self, catalog):
        p = project_campaign(_spec(), catalog=catalog)
        assert p.per_iteration_s > 0
        assert sum(p.per_iteration_draw_uL.values()) > 0

    def test_time_to_budget_is_an_upper_bound(self, catalog):
        p = project_campaign(_spec(budget=20), catalog=catalog)
        assert p.time_to_budget_s == pytest.approx(p.per_iteration_s * 20)
        assert "sooner" in p.describe()      # framed as a bound, not an ETA

    def test_undeclared_stock_is_unknown_not_insufficient(self, catalog):
        p = project_campaign(_spec(), catalog=catalog)
        assert p.iterations_supported() is None
        assert p.stock_sufficient is None
        assert "unknown" in p.describe()

    def test_sufficient_stock_passes(self, catalog):
        led = ReservoirLedger()
        led.refill(0, 500_000.0)
        led.refill(1, 500_000.0)

        p = project_campaign(_spec(budget=5), catalog=catalog, ledger=led)

        assert p.stock_sufficient is True
        assert not any("hard-stop" in w for w in p.warnings)

    def test_a_shortfall_is_reported_before_the_run(self, catalog):
        """The whole point: not discovered as a park at iteration 40."""
        led = ReservoirLedger()
        led.refill(0, 1000.0)
        led.refill(1, 1000.0)

        p = project_campaign(_spec(budget=50), catalog=catalog, ledger=led)

        assert p.stock_sufficient is False
        assert any("hard-stop" in w for w in p.warnings)
        assert "NOT enough" in p.describe()

    def test_the_scarcest_pump_sets_the_runway(self, catalog):
        """An average would flatter it; the first stock to run out stops the run."""
        led = ReservoirLedger()
        led.refill(0, 1_000_000.0)
        led.refill(1, 1000.0)

        p = project_campaign(_spec(budget=100), catalog=catalog, ledger=led)

        assert p.stock_sufficient is False

    def test_purge_consumption_shortens_the_runway(self, catalog):
        """Purging accrues with elapsed time, not with iterations (P8)."""
        led = ReservoirLedger()
        led.refill(0, 20_000.0)
        led.refill(1, 20_000.0)

        without = project_campaign(_spec(budget=100), catalog=catalog, ledger=led)
        with_purge = project_campaign(
            _spec(budget=100), catalog=catalog, ledger=led,
            purge_uL_per_day={0: 1_000_000.0, 1: 1_000_000.0})

        assert with_purge.iterations_supported() < without.iterations_supported()

    def test_a_broken_spec_reports_rather_than_raising(self, catalog):
        """Preflight must never be the reason a campaign cannot start."""
        p = project_campaign(_spec(pcb_name="no-such-pcb"), catalog=catalog)
        assert p.warnings
        assert not p.duration_complete


class TestTheProjectedBudgetCountsRounds:
    """``per_iteration_s`` and ``per_iteration_draw`` price ONE full-channel
    workflow, so the count they are multiplied by is rounds, not wells."""

    def test_project_campaign_batched_budget_counts_rounds_not_wells(self, catalog):
        """Four compositions onto four channels is one round, not four."""
        p = project_campaign(
            _spec(budget=4, channels=(1, 2, 3, 4), batch=True), catalog=catalog)

        assert p.budget == 1

    def test_project_campaign_replicates_multiply_wells_before_rounding(self, catalog):
        """Wells = budget x replicates; rounds divide that by the channel count."""
        wide = _spec(budget=4, channels=(1, 2, 3, 4, 5, 6, 7, 8), batch=True)
        wide.replicates = 2
        narrow = _spec(budget=4, channels=(1, 2, 3, 4), batch=True)
        narrow.replicates = 2

        assert project_campaign(wide, catalog=catalog).budget == 1
        assert project_campaign(narrow, catalog=catalog).budget == 2

    def test_project_campaign_unbatched_budget_is_unchanged(self, catalog):
        """An un-batched iteration already casts every channel, so it is a round."""
        p = project_campaign(_spec(budget=7, channels=(1, 2, 3, 4)), catalog=catalog)

        assert p.budget == 7


class TestSummary:
    def test_describe_uses_human_units(self):
        p = CampaignProjection(
            per_iteration_s=3600.0, per_iteration_draw_uL={0: 100.0}, budget=48)
        text = p.describe()
        assert "1.0 h" in text          # per iteration
        assert "2.0 days" in text       # to budget

    def test_describe_never_promises_a_finish_time(self):
        p = CampaignProjection(
            per_iteration_s=60.0, per_iteration_draw_uL={0: 10.0}, budget=10)
        text = p.describe().lower()
        assert "at most" in text and "sooner" in text


# ── Run-plan costs the built workflow cannot price (B4) ──────────────────────
#
# `project_campaign` used to time a cast. A plan carrying an 8 h cure spends its
# time in three places the old projection either missed entirely or billed at
# zero, and the three are bounded from different directions — which is why the
# summary now says which is which.

ANNEAL_HOLD_S = 28800.0        # data/tasks.toml: anneal_85C_8h
SETTLE_CEILING_S = 14400.0
SETTLE_FLOOR_S = 1500.0
RH_APPROACH_S = 6000.0         # the ~5000 s descent, plus margin, per phase


def _conditions(name, temp, rh, **over) -> PhaseSetpoints:
    return PhaseSetpoints(name=name, temp_setpoint_C=temp,
                          rh_setpoint_pct=rh, **over)


def _bench_plan() -> RunPlan:
    """The four-phase bench instance: cast, cure, equilibrate, measure."""
    return RunPlan((
        RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE,
                 conditions=_conditions("casting", 25.0, 40.0)),
        RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                 anneal_task="anneal_85C_8h",
                 conditions=_conditions("anneal", 85.0, 20.0,
                                        rh_approach_timeout_s=RH_APPROACH_S)),
        RunPhase(PhaseKind.EQUILIBRATE, PhaseScope.PER_BATCH,
                 settle=SettlePlan(round_period_s=240.0,
                                   min_hold_s=SETTLE_FLOOR_S,
                                   max_hold_s=SETTLE_CEILING_S),
                 conditions=_conditions("equilibrate", 25.0, 50.0)),
        RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH,
                 conditions=_conditions("equilibrate", 25.0, 50.0)),
    ))


class TestAWaitIsEitherADwellOrACeiling:
    """Two different things share the method name ``wait``, and they bound the
    duration from opposite sides.

    The ceiling case used to return **0.0** — not ``None``, so it was not even
    counted unknown. ``workflows/equilibration.py`` routes its own projection
    around this function specifically because of that, and says so in a comment.
    """

    def test_a_commanded_dwell_bills_its_duration(self):
        assert estimate_step_duration(
            _step("wait", duration_s=90.0)) == pytest.approx(90.0)

    def test_an_approach_bills_its_timeout_as_a_ceiling(self):
        assert estimate_step_duration(
            _step("wait", within=2.0, timeout=1800.0)) == pytest.approx(1800.0)

    def test_an_approach_is_not_billed_as_free(self):
        """The defect, stated directly: an 8 h cure's approach entered the
        projection as zero seconds and was not flagged unknown either."""
        assert estimate_step_duration(_step("wait", within=2.0, timeout=1800.0)) != 0.0

    def test_a_dwell_wins_over_a_timeout_when_both_are_present(self):
        """A dwell is what the step *will* take; a timeout is only its ceiling."""
        assert estimate_step_duration(
            _step("wait", duration_s=60.0, timeout=1800.0)) == pytest.approx(60.0)

    def test_a_wait_with_neither_is_still_free_rather_than_unknown(self):
        assert estimate_step_duration(_step("wait")) == 0.0

    def test_the_phase_tag_matches_the_one_the_emitter_stamps(self):
        """``preflight`` restates the tag rather than importing the emitter; the
        two must not fork, so they are pinned equal here."""
        assert CONDITIONS_PHASE == CONDITIONS_PHASE_TAG


class TestARunPlanIsProjectedHonestly:
    def _spec_with_plan(self, **over):
        return _spec(run_plan=_bench_plan(), batch=True, **over)

    def test_the_anneal_hold_is_billed(self, catalog):
        p = project_campaign(self._spec_with_plan(), catalog=catalog)
        assert p.workflow_s > ANNEAL_HOLD_S

    def test_the_condition_approaches_are_billed_at_their_ceilings(self, catalog):
        """Three distinct conditions, two axes each; the anneal's RH approach
        carries the phase's own 6000 s rather than the driver's 120 s default."""
        p = project_campaign(self._spec_with_plan(), catalog=catalog)
        assert p.approach_ceiling_s == pytest.approx(
            1800.0 * 5 + RH_APPROACH_S)          # 5 default waits + the anneal's

    def test_the_settle_window_is_added_from_the_spec_not_the_workflow(self, catalog):
        """The equilibrate phase emits no steps -- it terminates on evidence --
        so its ceiling cannot be read off the built workflow."""
        p = project_campaign(self._spec_with_plan(), catalog=catalog)
        assert p.settle_ceiling_s == pytest.approx(SETTLE_CEILING_S)
        assert p.settle_floor_s == pytest.approx(SETTLE_FLOOR_S)
        assert p.per_iteration_s == pytest.approx(p.workflow_s + SETTLE_CEILING_S)

    def test_the_projection_exceeds_the_cure_plus_the_settle_ceiling(self, catalog):
        """The headline: ``check`` must stop reporting a cast when a plan carries
        an 8 h cure and a 4 h equilibrate ceiling."""
        p = project_campaign(self._spec_with_plan(), catalog=catalog)
        assert p.per_iteration_s > ANNEAL_HOLD_S + SETTLE_CEILING_S

    def test_the_summary_names_both_ceilings_as_ceilings(self, catalog):
        text = project_campaign(self._spec_with_plan(), catalog=catalog).describe()
        assert "approaching commanded conditions" in text
        assert "a ceiling, not a dwell" in text
        assert "equilibrate window of at most" in text
        assert "may end sooner" in text

    def test_approach_ceiling_reads_the_tag_not_the_step_name(self):
        """Condition step names carry an operator-chosen label; the tag is the
        contract. A wait tagged for another phase must not be counted."""
        class _WF:
            def resolve_steps(self):
                return [
                    _step("wait", timeout=300.0).with_tags(phase=CONDITIONS_PHASE),
                    _step("wait", timeout=900.0).with_tags(phase="anneal"),
                ]

        assert approach_ceiling_s(_WF()) == pytest.approx(300.0)


class TestACampaignWithNoRunPlanIsUnchanged:
    """The byte-identity pin, and **its exact boundary**.

    Everything B4 added is additive and zero-valued for a campaign that neither
    commands conditions nor settles, so nothing such an operator already reads
    may move. Verified module-against-module against ``HEAD``'s own
    ``preflight``: 11 spec shapes — budgets, recipes, presets, overrides, a
    broken PCB, stock, a shortfall, purge billing — identical on every field,
    ``describe()`` included.

    The twelfth shape is **not** identical and must not be, which is why the
    boundary is stated as *settling* rather than as *carrying a run plan*: see
    :class:`TestASettleSpelledInTheFlatFieldsIsBilledToo`.
    """

    def test_the_three_new_totals_are_zero(self, catalog):
        p = project_campaign(_spec(), catalog=catalog)
        assert (p.approach_ceiling_s, p.settle_ceiling_s, p.settle_floor_s) == (
            0.0, 0.0, 0.0)

    def test_the_iteration_time_is_still_exactly_the_workflow_time(self, catalog):
        p = project_campaign(_spec(), catalog=catalog)
        assert p.per_iteration_s == p.workflow_s

    def test_the_summary_grows_no_new_lines(self, catalog):
        text = project_campaign(_spec(), catalog=catalog).describe()
        for phrase in ("approaching commanded conditions",
                       "equilibrate window", "RH-floor", "commands"):
            assert phrase not in text

    def test_a_default_projection_carries_no_rh_advisory(self, catalog):
        """No run plan means no commanded humidity, so there is nothing to
        advise about -- and, critically, no "not consulted" note either."""
        p = project_campaign(_spec(), catalog=catalog)
        assert not any("humidity" in w for w in p.warnings)


class TestTheResolvedRecipeIsNamed:
    """Rung 3b nearly cast unpreconditioned and ``check`` said nothing.

    A spec that sets neither ``recipe_name`` nor ``two_phase`` resolves to
    ``single_drop`` — deposit only, no line preload — and the only place that
    was visible was the bench. R2's ruling: keep the default, but make ``check``
    print what it resolved to.
    """

    def test_project_campaign_names_the_resolved_recipe(self, catalog):
        two = project_campaign(_spec(two_phase=True), catalog=catalog)
        one = project_campaign(_spec(two_phase=False), catalog=catalog)

        assert "two_phase" in two.describe()
        assert "single_drop" in one.describe()

    def test_the_single_drop_line_says_there_is_no_preconditioning(self, catalog):
        """The finding is the *absence*, so the absence is what must be spelled."""
        text = project_campaign(_spec(two_phase=False), catalog=catalog).describe()
        assert "no preconditioning" in text
        assert 'recipe_name = "two_phase"' in text     # and how to change it

    def test_the_two_phase_line_names_its_phases_and_flush_settings(self, catalog):
        text = project_campaign(
            _spec(two_phase=True, flush_factor=2.0, line_flush_rate=1500.0),
            catalog=catalog,
        ).describe()
        assert "precondition" in text and "deposit" in text
        assert "2.0" in text and "1500" in text

    def test_recipe_name_beats_the_legacy_two_phase_flag(self, catalog):
        """``resolved_recipe_name`` is the authority; the line must not re-derive."""
        text = project_campaign(
            _spec(two_phase=False, recipe_name="two_phase"), catalog=catalog
        ).describe()
        assert "two_phase" in text
        assert "no preconditioning" not in text

    def test_the_recipe_line_is_not_a_warning(self, catalog):
        """``final_check`` turns every warning into a WARN finding; an advisory
        that a campaign is correctly configured must not arrive as one."""
        p = project_campaign(_spec(two_phase=False), catalog=catalog)
        assert not any("recipe" in w.lower() for w in p.warnings)


class TestASettleSpelledInTheFlatFieldsIsBilledToo:
    """**Operator-visible, and deliberate.** A campaign can ask to settle in two
    ways — an EQUILIBRATE phase in a ``run_plan``, or the flat
    ``equilibration_method = "settle"`` fields — and ``settle_plan()`` is the one
    authority over both. The window is the same rig time either way, so the
    projection bills it either way.

    Every ``equilibration_method = "settle"`` campaign that exists today
    therefore projects **longer** than it did before, by exactly the
    ``max_hold_s`` per trial it was already spending and never reporting. That
    is the under-report being fixed, not a new cost.
    """

    def _spec(self, **over):
        return _spec(equilibration_method="settle", round_period_s=240.0,
                     min_hold_s=600.0, max_hold_s=3600.0, **over)

    def test_the_flat_spelling_gets_the_same_ceiling(self, catalog):
        p = project_campaign(self._spec(), catalog=catalog)
        assert p.settle_ceiling_s == pytest.approx(3600.0)
        assert p.settle_floor_s == pytest.approx(600.0)
        assert p.per_iteration_s == pytest.approx(p.workflow_s + 3600.0)

    def test_a_campaign_that_does_not_settle_keeps_its_old_number(self, catalog):
        """The boundary, stated as the pair: settling is what adds the window,
        not the presence of a run plan."""
        assert project_campaign(_spec(), catalog=catalog).settle_ceiling_s == 0.0

    def test_no_conditions_are_commanded_so_no_approach_is_billed(self, catalog):
        """The flat spelling carries setpoints for nothing, so the *other* new
        window stays zero — the two are independent."""
        p = project_campaign(self._spec(), catalog=catalog)
        assert p.approach_ceiling_s == 0.0
        assert not any("RH-floor" in w for w in p.warnings)


class TestTheRHFloorAdvisory:
    """Advisory, never a refusal -- ``analysis/rh_floor.py``'s own warning
    forbids fitting a threshold to these numbers, so the wording is quoted from
    it."""

    @staticmethod
    def _bin(temp, floor, asked, n=12) -> TemperatureBin:
        return TemperatureBin(temperature_C=temp, rh_floor_pct=floor,
                              rh_setpoint_min_pct=asked, n_rows=n)

    def _plan(self, *, temp=85.0, rh=20.0) -> RunPlan:
        return RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     conditions=_conditions("anneal", temp, rh)),
        ))

    def test_a_setpoint_below_a_probed_floor_is_advised(self):
        # asked 15, delivered 22.0 -> saturated: the floor bounds observation.
        lines = rh_floor_advisories(self._plan(rh=20.0),
                                    [self._bin(85.0, 22.0, 15.0)])
        assert len(lines) == 1
        assert "do not command below this" in lines[0]
        assert "Advisory only" in lines[0]

    def test_the_advisory_quotes_the_modules_own_numbers_not_a_literal(self):
        """No constant may be baked in here: what the chamber reaches is read
        from its own history, per bin, at projection time. The 19.5-23.2 %RH
        figure that circulated as "the floor at 85 C" is an *approach window* --
        the same block later held at 14.9 -- so a literal would have been wrong
        as well as unmaintainable."""
        lines = rh_floor_advisories(self._plan(rh=10.0),
                                    [self._bin(85.0, 14.9, 12.0)])
        assert "14.9 %RH" in lines[0]
        assert "19.5" not in lines[0] and "23.2" not in lines[0]

    def test_an_unprobed_bin_says_so_in_the_modules_words(self):
        """Delivered 22 when asked for 22: the setpoint was met, so the real
        minimum is unknown and the line must not read as a limit."""
        lines = rh_floor_advisories(self._plan(rh=20.0),
                                    [self._bin(85.0, 22.0, 22.0)])
        assert len(lines) == 1
        assert "floor not probed" in lines[0]

    def test_a_setpoint_at_or_above_the_observed_floor_is_silent(self):
        assert rh_floor_advisories(self._plan(rh=30.0),
                                   [self._bin(85.0, 22.0, 15.0)]) == []

    def test_a_temperature_in_no_observed_bin_says_the_chamber_was_never_watched(self):
        """A floor seen at 25 C says nothing about 85 C — so it is not quoted at
        85 C, *and* the fact that nothing was observed there is stated. Silence
        would be the same sentence as "checked, and fine"."""
        lines = rh_floor_advisories(self._plan(temp=85.0),
                                    [self._bin(25.0, 22.0, 15.0)])
        assert len(lines) == 1
        assert "never been observed" in lines[0]
        assert "22.0" not in lines[0], "the 25 C bin must not be quoted at 85 C"

    def test_the_three_outcomes_are_three_distinguishable_strings(self):
        """Below a probed floor / below an unprobed minimum / never watched —
        the whole point is that a reader can tell which one they have."""
        below_probed = rh_floor_advisories(
            self._plan(rh=20.0), [self._bin(85.0, 22.0, 15.0)])[0]
        below_unprobed = rh_floor_advisories(
            self._plan(rh=20.0), [self._bin(85.0, 22.0, 22.0)])[0]
        unwatched = rh_floor_advisories(self._plan(rh=20.0), [])[0]
        assert len({below_probed, below_unprobed, unwatched}) == 3

    def test_a_phase_driving_humidity_but_not_temperature_gets_nothing(self):
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     conditions=PhaseSetpoints("anneal", rh_setpoint_pct=20.0)),
        ))
        assert rh_floor_advisories(plan, [self._bin(85.0, 22.0, 15.0)]) == []

    def test_no_observed_bins_at_all_is_still_reported_per_condition(self):
        """An empty history is "never watched" for every commanded condition,
        not a clean bill for any of them."""
        lines = rh_floor_advisories(self._plan(), [])
        assert len(lines) == 1
        assert "never been observed on this project" in lines[0]


    def test_a_repeated_condition_is_advised_once(self):
        """The engine establishes a repeated setpoint once, so advising twice
        would misrepresent what the run does."""
        conditions = _conditions("anneal", 85.0, 20.0)
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH, conditions=conditions),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=conditions),
        ))
        assert len(commanded_conditions(plan)) == 1
        assert len(rh_floor_advisories(plan, [self._bin(85.0, 22.0, 15.0)])) == 1


class TestNotConsultedIsNotACleanBill:
    """The failure shape this guards: a plan that commands humidity and a
    projection that read no history produce the same silence as a plan checked
    and found clean. "Unknown" must not be spelled the way "clean" is."""

    def test_a_humidity_commanding_plan_with_no_project_dir_says_so(self, catalog):
        p = project_campaign(_spec(run_plan=_bench_plan(), batch=True),
                             catalog=catalog)
        assert any("no RH-floor history was consulted" in w for w in p.warnings)

    def test_an_advisory_reaches_the_operator_through_warnings_and_describe(
            self, catalog, monkeypatch):
        """The whole delivery seam, end to end, without a DataStore.

        ``describe()`` renders every warning as a ``Note:`` line, and both
        surfaces that project a campaign already print ``describe()`` — so the
        advisory needs no new display path anywhere. That is the property being
        pinned: computing the advisory and then dropping it on the floor would
        otherwise look exactly like finding nothing to say.
        """
        import softae.core.preflight as preflight

        monkeypatch.setattr(
            preflight, "_rh_floor_bins",
            lambda _dir: [TemperatureBin(temperature_C=85.0, rh_floor_pct=22.0,
                                         rh_setpoint_min_pct=15.0, n_rows=9)])

        p = project_campaign(_spec(run_plan=_bench_plan(), batch=True),
                             catalog=catalog, project_dir="anywhere")

        assert any("do not command below this" in w for w in p.warnings)
        assert "Note: condition 'anneal' commands 20 %RH at 85 °C" in p.describe()

    def test_a_history_that_was_read_and_holds_nothing_says_that_instead(
            self, catalog, monkeypatch):
        """``None`` and ``[]`` are different answers and must not share a line:
        nobody looked, versus looked and the chamber has never been watched."""
        import softae.core.preflight as preflight

        monkeypatch.setattr(preflight, "_rh_floor_bins", lambda _dir: [])
        p = project_campaign(_spec(run_plan=_bench_plan(), batch=True),
                             catalog=catalog, project_dir="anywhere")

        assert any("never been observed on this project" in w for w in p.warnings)
        assert not any("was consulted" in w for w in p.warnings)

    def test_the_advisory_changes_no_verdict_and_no_duration(
            self, catalog, monkeypatch):
        """It is a note, never a gate. The same list carries the stock
        shortfall, which *is* a gate (``_project`` prompts on
        ``stock_sufficient is False``), so the two must be shown not to be
        coupled: the worst possible advisory and none at all must produce the
        same numbers and the same verdict."""
        import softae.core.preflight as preflight

        led = ReservoirLedger()
        led.refill(0, 1000.0)
        led.refill(1, 1000.0)
        spec = _spec(run_plan=_bench_plan(), batch=True, budget=50)

        quiet = project_campaign(spec, catalog=catalog, ledger=led)
        monkeypatch.setattr(
            preflight, "_rh_floor_bins",
            lambda _dir: [TemperatureBin(temperature_C=85.0, rh_floor_pct=99.0,
                                         rh_setpoint_min_pct=1.0, n_rows=9)])
        loud = project_campaign(spec, catalog=catalog, ledger=led,
                                project_dir="anywhere")

        assert any("do not command below this" in w for w in loud.warnings)
        assert (loud.per_iteration_s, loud.settle_ceiling_s,
                loud.approach_ceiling_s) == (
            quiet.per_iteration_s, quiet.settle_ceiling_s,
            quiet.approach_ceiling_s)
        assert loud.stock_sufficient == quiet.stock_sufficient is False
        assert loud.iterations_supported() == quiet.iterations_supported()

    def test_a_plan_that_drives_no_humidity_is_silent(self, catalog):
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE,
                     conditions=PhaseSetpoints("cast", temp_setpoint_C=25.0)),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH),
        ))
        p = project_campaign(_spec(run_plan=plan, batch=True), catalog=catalog)
        assert not any("RH-floor" in w for w in p.warnings)


class TestAdvisoriesNeverRefuse:
    def test_a_settle_spelled_twice_warns_rather_than_raising(self, catalog):
        """``settle_plan()`` refuses a spec that names settle twice. That refusal
        belongs to the launch path; a projection that cannot run is not a
        preflight, it is an outage."""
        spec = _spec(run_plan=_bench_plan(), batch=True,
                     equilibration_method="settle")
        p = project_campaign(spec, catalog=catalog)
        assert any("Equilibrate window not projected" in w for w in p.warnings)
        assert p.settle_ceiling_s == 0.0
        assert p.per_iteration_s > 0

    def test_an_unreadable_project_dir_is_a_missing_advisory_not_a_failure(
            self, catalog, tmp_path):
        p = project_campaign(_spec(run_plan=_bench_plan(), batch=True),
                             catalog=catalog, project_dir=tmp_path / "nothing-here")
        assert p.per_iteration_s > 0
        assert any("no RH-floor history was consulted" in w for w in p.warnings)


def _catalog_without(task_name: str) -> TaskCatalog:
    """A freshly loaded catalog minus one task.

    Loaded here rather than taken from the module-scoped ``catalog`` fixture,
    which every other test in this file shares and must not see mutated.
    """
    cat = TaskCatalog.load_toml(loader.tasks_toml_path())
    cat.remove(task_name)
    return cat


class TestOneRefusalIsNotAnAdvisory:
    """A named task the catalog lacks is a property of the plan, not of the
    representative midpoint, so it is the one build failure that propagates.
    Everything else still degrades to the advisory projection above."""

    def test_project_campaign_catalog_missing_a_named_task_raises(self):
        """Swallowed, this printed the refusal and reported success anyway."""
        with pytest.raises(PlanCompileError, match="final_flush"):
            project_campaign(_spec(), catalog=_catalog_without("final_flush"))

    def test_project_campaign_full_catalog_still_projects(self, catalog):
        """The companion: the refusal is conditional, not unconditional."""
        assert project_campaign(_spec(), catalog=catalog).per_iteration_s > 0


class TestMeasurementBlockOnTheMeasurePhase:
    def test_a_denser_production_preset_does_not_change_the_projection_shape(
            self, catalog):
        """A per-phase preset changes the *sweep*, not which windows exist.
        Pinned because the projection reads ``spec.eis_preset``, and a reader
        could reasonably expect the phase override to be picked up here too --
        it is not, and that is a known gap rather than an accident."""
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH,
                     measurement=MeasurementSpec(preset="Extended")),
        ))
        p = project_campaign(_spec(run_plan=plan, batch=True), catalog=catalog)
        assert p.settle_ceiling_s == 0.0
        assert p.per_iteration_s == p.workflow_s


# ─────────────────────── the campaign-level [conditions] baseline (T11.28) ───────────────────────

BASELINE = PhaseSetpoints(name="baseline", temp_setpoint_C=25.0,
                          rh_setpoint_pct=40.0)


def _with_baseline(spec, baseline=BASELINE):
    """Attach a campaign-level baseline to *spec*.

    Set as an attribute rather than passed to the constructor: ``CampaignSpec``
    lives in another session's file and does not declare the field yet, and
    ``preflight`` reads it through ``getattr(spec, "conditions", None)``
    throughout. This works identically once the dataclass declares it.
    """
    spec.conditions = baseline
    return spec


def _silent_first_phase_plan() -> RunPlan:
    """The rung-3a shape: a FORMULATE phase that deliberately drives nothing.

    Nothing is cast in that run, so a casting humidity would only push four
    settled films off 22 %RH -- which is exactly how a campaign comes to run its
    startup flush with no axis driven at all.
    """
    return RunPlan((
        RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
        RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                 anneal_task="anneal_85C_8h",
                 conditions=_conditions("anneal", 85.0, 20.0)),
        RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH),
    ))


class TestTheUnconditionedStartAdvisory:
    """A5: an advisory, never a refusal -- an advisory commands no humidifier."""

    def test_preflight_advisory_when_first_phase_drives_no_axis(self, catalog):
        p = project_campaign(_spec(run_plan=_silent_first_phase_plan(),
                                   batch=True), catalog=catalog)
        assert any("unconditioned until the first phase" in w
                   for w in p.warnings)
        assert any("startup flush" in w for w in p.warnings)

    def test_preflight_no_advisory_when_baseline_declared(self, catalog):
        """The check can pass as well as fail -- the declaration silences it."""
        spec = _with_baseline(_spec(run_plan=_silent_first_phase_plan(),
                                    batch=True))
        p = project_campaign(spec, catalog=catalog)
        assert not any("unconditioned until the first phase" in w
                       for w in p.warnings)

    def test_preflight_no_advisory_when_the_first_phase_drives_an_axis(self):
        """One axis is enough: the advisory is about silence, not completeness."""
        assert unconditioned_start_warnings(
            _spec(run_plan=_bench_plan())) == []
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE,
                     conditions=PhaseSetpoints("cast", temp_setpoint_C=25.0)),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH),
        ))
        assert unconditioned_start_warnings(_spec(run_plan=plan)) == []

    def test_preflight_no_advisory_for_a_campaign_with_no_run_plan(self, catalog):
        """A legacy pointwise campaign never commanded the chamber at all.

        That is an older and different situation from a written plan whose first
        phase stays silent, and saying this sentence about it would put a note on
        every campaign that projects today.
        """
        assert unconditioned_start_warnings(_spec()) == []
        text = project_campaign(_spec(), catalog=catalog).describe()
        assert "unconditioned until the first phase" not in text


class TestTheBaselineIsCommandedAndCostsNoGatedTime:

    def test_preflight_approach_ceiling_unchanged_by_baseline(self):
        """``approach_ceiling_s`` sums condition steps whose method is ``wait``.

        The baseline emits none, so its number must not move -- which is correct
        rather than a gap: a commanded setpoint nothing waits for costs no gated
        time. Built through the engine rather than asserted about it, so a
        baseline that acquired a wait would be caught here.
        """
        from softae.core.deposition_recipe import (
            build_recipe_deposition_workflow,
            get_deposition_recipe,
        )

        cat = TaskCatalog.load_toml(loader.tasks_toml_path())
        kw = dict(catalog=cat, pump_ids=[0, 1], dispense_rate=100.0,
                  flush_rate=500.0, flush_factor=3.0, settle_factor=2.0,
                  pcb={"grid": [8, 4], "spacing_mm": [10, 10]},
                  origin_xy=(43.5, 50.0), run_plan=_bench_plan())
        recipe = get_deposition_recipe("single_drop")
        bare = build_recipe_deposition_workflow(recipe, [21], {21: [1.0, 1.0]}, **kw)
        with_baseline = build_recipe_deposition_workflow(
            recipe, [21], {21: [1.0, 1.0]}, baseline=BASELINE, **kw)

        assert approach_ceiling_s(with_baseline) == approach_ceiling_s(bare)
        assert any(s.tags.get("baseline") == "true"
                   for s in with_baseline.setup), "the baseline was not emitted"

    def test_preflight_commanded_conditions_puts_the_baseline_at_the_head(self):
        """Where the engine commands it: ahead of every phase."""
        plan = _bench_plan()
        assert commanded_conditions(plan, BASELINE)[0] is BASELINE
        assert commanded_conditions(plan, BASELINE)[1:] == commanded_conditions(plan)
        assert commanded_conditions(plan) == commanded_conditions(plan, None)

    def test_preflight_commanded_conditions_dedups_a_first_phase_equal_to_it(self):
        """The engine emits nothing for a matching first phase; nor does this.

        Advising twice about one approach would misrepresent what the run does.
        """
        first = _conditions("casting", 25.0, 40.0)
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=first),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH),
        ))
        assert commanded_conditions(plan, first) == [first]

    def test_preflight_rh_floor_advisory_sees_the_baselines_humidity(self):
        """Without this it is the one commanded humidity the advisory cannot see."""
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH),
        ))
        bins = [TemperatureBin(temperature_C=25.0, rh_floor_pct=30.0,
                               rh_setpoint_min_pct=25.0, n_rows=12)]
        dry = PhaseSetpoints("baseline", temp_setpoint_C=25.0, rh_setpoint_pct=10.0)

        assert rh_floor_advisories(plan, bins) == []
        lines = rh_floor_advisories(plan, bins, baseline=dry)
        assert len(lines) == 1
        assert "condition 'baseline' commands 10 %RH" in lines[0]

    def test_rh_floor_warnings_baseline_without_a_run_plan_is_advised(
        self, catalog, tmp_path
    ):
        """A baseline is a commanded humidity even with no plan at all.

        ``_rh_floor_warnings`` used to short-circuit on ``run_plan is None``; the
        baseline is commanded before any phase exists, so the guard is now the
        commanded set itself. Untested, that behaviour would be indistinguishable
        from the advisory never having been reached.
        """
        spec = _with_baseline(_spec(),
                              PhaseSetpoints("baseline", temp_setpoint_C=25.0,
                                             rh_setpoint_pct=10.0))
        p = project_campaign(spec, catalog=catalog,
                             project_dir=tmp_path / "nothing-here")
        assert spec.run_plan is None
        assert any("no RH-floor history was consulted" in w for w in p.warnings)

    def test_rh_floor_warnings_no_baseline_and_no_run_plan_stays_silent(
        self, catalog, tmp_path
    ):
        """The companion: nothing commanded, nothing said -- and no "not
        consulted" note either, which is the half that would hide a check that
        had simply stopped running."""
        p = project_campaign(_spec(), catalog=catalog,
                             project_dir=tmp_path / "nothing-here")
        assert not any("RH-floor" in w for w in p.warnings)


# ───────────────── the dedup mirrors the engine's tracker (T11.35) ─────────────────

COOL = _conditions("cool", 25.0, 40.0)
HOT = _conditions("hot", 85.0, 20.0)


def _revisiting_plan() -> RunPlan:
    """A → B → A: the shape the old ``seen``-set dedup collapsed to two."""
    return RunPlan((
        RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=COOL),
        RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                 anneal_task="anneal_85C_8h", conditions=HOT),
        RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=COOL),
    ))


class TestTheDedupIsTheEnginesAndNotASeenSet:
    """The projection's job is to say what the engine will do, so its dedup rule
    has to *be* the engine's: compare against the **last established**
    condition, never against every condition seen so far.

    The divergence was one-directional, which is what made it worth a task. A
    ``seen`` set can only ever emit **fewer** conditions than the engine
    establishes, so every suppressed entry is a bench approach — a temperature
    ramp and an RH descent — that the projection did not cost and the RH-floor
    advisory did not inspect. A missing advisory reads exactly like a run that
    needed none.
    """

    def test_commanded_conditions_returning_to_an_earlier_condition_emits_it_again(self):
        """A → B → A is three establishes, not two: B displaced A."""
        assert commanded_conditions(_revisiting_plan()) == [COOL, HOT, COOL]

    def test_commanded_conditions_consecutive_repeat_emits_once(self):
        """A → A → B stays two — the case the old wording actually described.

        The companion to the test above, and the reason the fix is "last
        established" rather than "no dedup at all": the chamber goes on holding
        what it was told, so a repeat setpoint really does establish nothing.
        """
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=COOL),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     anneal_task="anneal_85C_8h", conditions=COOL),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=HOT),
        ))
        assert commanded_conditions(plan) == [COOL, HOT]

    def test_commanded_conditions_a_phase_driving_nothing_does_not_clear_the_setpoint(self):
        """``conditions=None`` means *do not drive*, not *stop holding*.

        The engine's tracker is untouched by such a phase, so A → (none) → A is
        one establish. Were *established* reset to ``None`` here, the second A
        would look like a change and the projection would invent an approach the
        bench never makes — the optimistic error's mirror image.
        """
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=COOL),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     anneal_task="anneal_85C_8h"),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=COOL),
        ))
        assert commanded_conditions(plan) == [COOL]

    def test_commanded_conditions_returning_to_the_baseline_emits_it_again(self):
        """The baseline is the first *established* value, not a permanent member.

        ``test_preflight_commanded_conditions_dedups_a_first_phase_equal_to_it``
        pins the head of this: a first phase equal to the baseline establishes
        nothing. This pins the tail — once a phase has displaced the baseline,
        coming back to it is a fresh approach, and it is the campaign-level
        ``[conditions]`` humidity that the advisory would otherwise stay silent
        about on the way back down.
        """
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=BASELINE),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     anneal_task="anneal_85C_8h", conditions=HOT),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=BASELINE),
        ))
        assert commanded_conditions(plan, BASELINE) == [BASELINE, HOT, BASELINE]

    def test_commanded_conditions_matches_the_sequence_the_engine_establishes(self):
        """The pin: built through the engine, not asserted about it.

        Compared surface — ``build_recipe_deposition_workflow``'s emitted
        ``setup``, filtered to steps tagged ``phase=conditions``, one group per
        ``write_sp`` (``establish_steps`` emits temperature's setpoint first and
        exactly once per establish, so those steps *are* the establish groups
        for temperature-driving conditions). The ordered ``condition`` tags off
        those steps are checked against the ordered ``name``s this function
        returns — the sequence, not merely the count, so a right-length list in
        the wrong order still fails.

        **One channel and per-batch tail phases deliberately.** The engine runs
        its tracker inside the per-channel loop, so a PER_SAMPLE segment
        carrying conditions re-establishes them once per channel; that
        multiplicity is a separate divergence (see ``commanded_conditions``'s
        docstring) and this pin is not the place to smuggle a claim about it.
        """
        from softae.core.deposition_recipe import (
            build_recipe_deposition_workflow,
            get_deposition_recipe,
        )

        plan = _revisiting_plan()
        assert all(c.temp_setpoint_C is not None for c in commanded_conditions(plan))

        cat = TaskCatalog.load_toml(loader.tasks_toml_path())
        wf = build_recipe_deposition_workflow(
            get_deposition_recipe("single_drop"), [21], {21: [1.0, 1.0]},
            catalog=cat, pump_ids=[0, 1], dispense_rate=100.0, flush_rate=500.0,
            flush_factor=3.0, settle_factor=2.0,
            pcb={"grid": [8, 4], "spacing_mm": [10, 10]},
            origin_xy=(43.5, 50.0), run_plan=plan)

        established = [s.tags.get("condition") for s in wf.setup
                       if (s.tags or {}).get("phase") == CONDITIONS_PHASE_TAG
                       and str(s.method) == "write_sp"]

        assert established == ["cool", "hot", "cool"], (
            "the engine no longer re-establishes a revisited condition; if that "
            "is deliberate, this function's rule has to move with it")
        assert [c.name for c in commanded_conditions(plan)] == established

    def test_rh_floor_advisories_warn_once_per_engine_establish(self):
        """What the divergence actually cost, in the caller that consumes it.

        The second approach to a below-floor humidity produced no line at all
        under the ``seen`` dedup. It is the same sentence twice, which is
        correct: the chamber makes the descent twice.
        """
        dry = _conditions("dry", 25.0, 10.0)
        plan = RunPlan((
            RunPhase(PhaseKind.FORMULATE, PhaseScope.PER_SAMPLE, conditions=dry),
            RunPhase(PhaseKind.ANNEAL, PhaseScope.PER_BATCH,
                     anneal_task="anneal_85C_8h", conditions=HOT),
            RunPhase(PhaseKind.MEASURE, PhaseScope.PER_BATCH, conditions=dry),
        ))
        bins = [TemperatureBin(temperature_C=25.0, rh_floor_pct=30.0,
                               rh_setpoint_min_pct=25.0, n_rows=12),
                TemperatureBin(temperature_C=85.0, rh_floor_pct=15.0,
                               rh_setpoint_min_pct=15.0, n_rows=12)]
        lines = rh_floor_advisories(plan, bins)
        assert len(lines) == 2
        assert all("condition 'dry' commands 10 %RH" in line for line in lines)
