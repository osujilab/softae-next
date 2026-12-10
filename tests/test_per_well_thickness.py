"""Film thickness per well in one campaign (``per_well_thickness_spec.md`` §4).

W3 finished (one thickness per spec) plus the per-trial scale: a reserved
``thickness_um`` parameter read as each trial's dried thickness, the binding
refusals beside ``check_pinning``, the drying assumption pinned once per run,
and a projection that prices the levels actually cast.

The chemistry is a two-stock PEO / LiCl system built here, so no result depends
on the instance's ``data/`` catalogs; the board is the shipped 4-stripe PCB,
whose deposit area every assertion reads rather than restates.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from softae.config import loader
from softae.core import deposition
from softae.core.autonomous_wiring import (
    THICKNESS_PARAM,
    CampaignSpec,
    GeneralFormulation,
    TrialThicknessMissing,
    _record_trial_formulations,
    _trial_total_uL,
    _trial_volumes,
    build_optimizer,
    make_thickness_lookup,
    resume_evaporation_pct,
    run_autonomous_campaign,
    serialize_campaign_spec,
    simulate_trial,
    twin_feasibility_fn,
)
from softae.core.campaign_spec_io import (
    SpecLoadError,
    ThicknessBindingError,
    check_thickness_binding,
    spec_from_dict,
)
from softae.core.composition_axes import CompositionAxis
from softae.core.data_store import DataStore
from softae.core.deposit_target import DepositTargetSpec, resolve_area_mm2
from softae.core.formulation import (
    Chemical,
    ChemicalCatalog,
    FormulationContext,
    FormulationInfeasibleError,
    Solution,
    SolutionComponent,
    TotalDepositTarget,
    solve_formulation,
)
from softae.core.task_catalog import TaskCatalog

PCB = "SoftAE_EIS_4Stripe"
BUDGET_UL = 118.0
EO_LI = 18.0
#: The reference cast's seed (per_well_thickness_spec.md §3), found by search.
REFERENCE_SEED = 20261227
#: Wells 1-8 in cast order: row 1 then row 2.
REFERENCE_LAYOUT = [150.0, 150.0, 225.0, 225.0, 225.0, 225.0, 150.0, 150.0]


def _catalog() -> ChemicalCatalog:
    cat = ChemicalCatalog()
    cat.add(Chemical("PEO", density_g_per_mL=1.21, molar_mass_g_per_mol=44.0))
    cat.add(Chemical("water", density_g_per_mL=1.0))
    cat.add(Chemical("LiCl", density_g_per_mL=2.07, molar_mass_g_per_mol=42.39))
    return cat


def _stocks() -> dict[str, Solution]:
    peo = Solution("PEO stock", [
        SolutionComponent("PEO", "dep", 5.0, "g"),
        SolutionComponent("water", "carrier", 95.0, "mL"),
    ])
    licl = Solution("LiCl stock", [
        SolutionComponent("LiCl", "solute", 21.2, "g", counts_as_deposit=False),
        SolutionComponent("water", "carrier", 39.858, "mL"),
    ])
    return {"PEO stock": peo, "LiCl stock": licl}


def _axes() -> tuple[CompositionAxis, ...]:
    # Pinned (low == high): the control formulation, as the reference cast's.
    return (CompositionAxis("molar_ratio", "PEO", "LiCl", low=EO_LI, high=EO_LI),)


def _gf(**scale) -> GeneralFormulation:
    scale.setdefault("target_deposition_uL", None)
    return GeneralFormulation(
        stocks=_stocks(), catalog=_catalog(),
        pump_assignment={"PEO stock": 0, "LiCl stock": 1},
        budget_uL=BUDGET_UL, axes=_axes(), **scale)


def _searched_space(choices=(150.0, 225.0)) -> dict:
    return {THICKNESS_PARAM: {"type": "categorical", "choices": list(choices)},
            "replicate": {"type": "int", "low": 1, "high": 4}}


def _spec(gf=None, **over) -> CampaignSpec:
    base = dict(
        name="per_well_thickness", channels=tuple(range(1, 9)), pcb_name=PCB,
        parameter_space=_searched_space(),
        general_formulation=gf if gf is not None else _gf(searched_thickness_basis="dry"),
        pump_ids=(0, 1), optimizer="grid", grid_shuffle=True, seed=REFERENCE_SEED,
        budget=8, batch=True, time_scale=0.0,
    )
    base.update(over)
    return CampaignSpec(**base)


def _area() -> float:
    area = resolve_area_mm2(PCB)
    assert area == pytest.approx(18.7038, rel=1e-4)      # premise: 4.88 mm well
    return float(area)


def _dried_uL(thickness_um: float) -> float:
    return thickness_um * _area() / 1000.0


@pytest.fixture
def evaporation_100(monkeypatch):
    """The shipped 100 % carrier loss, fixed here rather than read off a config."""
    monkeypatch.setattr(deposition, "evaporation_pct", lambda config=None: 100.0)


# ── 2a: one thickness per spec ───────────────────────────────────────────────


class TestOneThicknessPerSpec:
    def test_trial_volumes_volume_spec_byte_identical_to_the_pre_change_row(self):
        """Row 2: a volume spec gets exactly the row it always got."""
        gf = _gf(target_deposition_uL=3.0)
        spec = _spec(gf, parameter_space={"replicate": {"type": "int", "low": 1, "high": 4}})
        params = {"replicate": 2}
        before = solve_formulation(
            gf.stocks, gf.catalog,
            [*gf.build_targets(params), TotalDepositTarget(3.0)],
            pump_assignment=gf.pump_assignment, budget_uL=gf.budget_uL,
            dried_frac=gf.dried_frac).per_pump_uL

        assert _trial_volumes(spec, params) == list(before)    # exact, not approx

    def test_trial_volumes_decoded_volume_target_byte_identical_to_bare_volume(self):
        """The decoder's ``DepositTargetSpec("volume", v)`` beside ``v`` changes nothing."""
        bare = _spec(_gf(target_deposition_uL=3.0))
        declared = _spec(_gf(target_deposition_uL=3.0,
                             deposit_target=DepositTargetSpec("volume", 3.0)))
        params = {"replicate": 1}

        assert _trial_volumes(bare, params) == _trial_volumes(declared, params)

    def test_trial_volumes_fixed_thickness_equals_dried_volume_twin_reads_back(
            self, evaporation_100):
        thick = _spec(_gf(deposit_target=DepositTargetSpec("thickness", 150.0)))
        volume = _spec(_gf(target_deposition_uL=_dried_uL(150.0)))
        params = {"replicate": 1}
        assert _dried_uL(150.0) == pytest.approx(2.8056, abs=1e-4)   # spec's figure

        assert _trial_volumes(thick, params) == pytest.approx(
            _trial_volumes(volume, params), rel=1e-12)
        assert simulate_trial(thick, params).final_thickness_um == pytest.approx(150.0)

    @pytest.mark.parametrize("scale", [
        {},
        {"target_deposition_uL": 3.0, "deposit_target": DepositTargetSpec("thickness", 60.0)},
        {"target_deposition_uL": 3.0, "deposit_target": DepositTargetSpec("volume", 4.0)},
        {"target_deposition_uL": 3.0, "searched_thickness_basis": "dry"},
        {"searched_thickness_basis": "damp"},
    ])
    def test_general_formulation_scale_twice_or_never_refused(self, scale):
        with pytest.raises(ValueError):
            _gf(**scale)

    def test_general_formulation_each_single_scale_accepted(self):
        """Positive control for the refusals above."""
        _gf(target_deposition_uL=3.0)
        _gf(deposit_target=DepositTargetSpec("thickness", 60.0))
        _gf(target_deposition_uL=3.0, deposit_target=DepositTargetSpec("volume", 3.0))
        assert _gf(searched_thickness_basis="wet").scale_searched


# ── 2b: thickness per trial ──────────────────────────────────────────────────


class TestPerTrialThickness:
    def test_trial_volumes_150_and_225_every_pump_in_ratio_one_and_a_half(
            self, evaporation_100):
        spec = _spec()
        thin = _trial_volumes(spec, {THICKNESS_PARAM: 150.0, "replicate": 1})
        thick = _trial_volumes(spec, {THICKNESS_PARAM: 225.0, "replicate": 1})

        assert all(v > 0 for v in thin)             # premise: both pumps dispense
        assert [b / a for a, b in zip(thin, thick)] == pytest.approx([1.5, 1.5])
        # Composition unchanged: the per-stock split is the same.
        assert thin[0] / thin[1] == pytest.approx(thick[0] / thick[1], rel=1e-12)

    def test_record_trial_formulations_each_channel_own_predicted_thickness(
            self, tmp_path, evaporation_100):
        store = DataStore(tmp_path / "proj")
        try:
            run_id = store.start_run("pwt", "{}", mode="autonomous")
            spec = _spec()
            batch = [{THICKNESS_PARAM: 150.0, "replicate": 1},
                     {THICKNESS_PARAM: 225.0, "replicate": 1}]
            _record_trial_formulations(spec, batch, [3, 4], data_store=store,
                                       run_id=run_id)
            lookup = make_thickness_lookup(store, run_id)

            assert store.predicted_thickness_um(run_id, 3) == pytest.approx(150.0)
            assert store.predicted_thickness_um(run_id, 4) == pytest.approx(225.0)
            # The σ path's own reader returns each well's value, not one per run.
            assert lookup(3).um == pytest.approx(150.0)
            assert lookup(4).um == pytest.approx(225.0)
            assert lookup(3).method == lookup(4).method == "predicted"
        finally:
            store.close()

    def test_trial_volumes_missing_thickness_key_raises_no_default(self):
        with pytest.raises(TrialThicknessMissing, match=THICKNESS_PARAM):
            _trial_volumes(_spec(), {"replicate": 1})

    def test_trial_volumes_level_over_budget_refused_that_trial_only(
            self, evaporation_100):
        spec = _spec(parameter_space=_searched_space((150.0, 300.0)))
        ok = {THICKNESS_PARAM: 150.0, "replicate": 1}
        over = {THICKNESS_PARAM: 300.0, "replicate": 1}
        assert _trial_total_uL(spec, ok) < BUDGET_UL < _trial_total_uL(spec, over)

        assert len(_trial_volumes(spec, ok)) == 2
        with pytest.raises(FormulationInfeasibleError):
            _trial_volumes(spec, over)
        feasible = twin_feasibility_fn(spec)
        assert feasible(ok) is True and feasible(over) is False


# ── Row 7 / 9: binding refusals ──────────────────────────────────────────────


class TestThicknessBinding:
    def test_check_thickness_binding_searched_scale_with_parameter_accepted(self):
        """Positive control: the reference-cast shape passes, on grid and random."""
        check_thickness_binding(_spec())
        check_thickness_binding(_spec(optimizer="random", grid_shuffle=False))

    def test_check_thickness_binding_searched_scale_without_parameter_refused(self):
        spec = _spec(parameter_space={"replicate": {"type": "int", "low": 1, "high": 4}})
        assert spec.general_formulation.scale_searched           # premise
        with pytest.raises(ThicknessBindingError, match="no 'thickness_um'"):
            check_thickness_binding(spec)

    def test_check_thickness_binding_parameter_beside_fixed_scale_refused(self):
        spec = _spec(_gf(deposit_target=DepositTargetSpec("thickness", 150.0)))
        assert THICKNESS_PARAM in spec.parameter_space            # premise
        with pytest.raises(ThicknessBindingError, match="fixed scale"):
            check_thickness_binding(spec)

    def test_check_thickness_binding_parameter_without_composition_solve_refused(self):
        spec = _spec(general_formulation=None)                     # legacy volume mode
        assert spec.general_formulation is None and spec.formulation is None
        with pytest.raises(ThicknessBindingError, match="no composition solve"):
            check_thickness_binding(spec)

    def test_check_thickness_binding_parameter_on_ternary_preset_refused(self):
        ctx = FormulationContext(
            peo_stock=Solution("a"), licl_stock=Solution("b"), silica_stock=Solution("c"),
            catalog=ChemicalCatalog(), pump_assignment={}, target_deposition_uL=3.0)
        spec = _spec(formulation=ctx, general_formulation=None)
        with pytest.raises(ThicknessBindingError, match="ternary"):
            check_thickness_binding(spec)

    @pytest.mark.parametrize("param", [
        {"type": "int", "low": 100, "high": 200},
        {"type": "float", "low": 0.0, "high": 200.0},
        {"type": "categorical", "choices": [150.0, -1.0]},
        {"type": "categorical", "choices": ["thick"]},
    ])
    def test_check_thickness_binding_non_positive_or_wrong_type_refused(self, param):
        with pytest.raises(ThicknessBindingError, match=THICKNESS_PARAM):
            check_thickness_binding(_spec(parameter_space={THICKNESS_PARAM: param}))

    def test_check_thickness_binding_float_range_accepted(self):
        check_thickness_binding(_spec(
            parameter_space={THICKNESS_PARAM: {"type": "float", "low": 100.0,
                                               "high": 200.0}}))

    def test_check_thickness_binding_bayesian_with_thickness_refused(self):
        spec = _spec(optimizer="bayesian", grid_shuffle=False)
        with pytest.raises(ThicknessBindingError, match="bayesian"):
            check_thickness_binding(spec)

    @pytest.mark.asyncio
    async def test_run_autonomous_campaign_bayesian_thickness_refused_before_run_row(
            self, tmp_path):
        store = DataStore(tmp_path / "proj")
        try:
            with pytest.raises(ThicknessBindingError):
                await run_autonomous_campaign(
                    _spec(optimizer="bayesian", grid_shuffle=False), data_store=store)
            assert store.query_runs() == []
        finally:
            store.close()

    def test_spec_from_dict_unbound_thickness_parameter_refused(self, monkeypatch):
        """The file route reaches the same refusal, as a ``SpecLoadError``."""
        from softae.core import campaign_spec_fields
        from softae.core.formulation import SolutionCatalog

        catalog = SolutionCatalog()
        for stock in _stocks().values():
            catalog.add(stock)
        monkeypatch.setattr(campaign_spec_fields, "catalogs",
                            lambda: (_catalog(), catalog))
        table = {
            "name": "pwt", "pcb_name": PCB, "optimizer": "grid",
            "parameter_space": _searched_space(),
            "general_formulation": {
                "stocks": ["PEO stock", "LiCl stock"],
                "pump_assignment": {"PEO stock": 0, "LiCl stock": 1},
                "target_deposition_uL": 3.0,
                "axes": [{"kind": "molar_ratio", "a": "PEO", "b": "LiCl",
                          "low": EO_LI, "high": EO_LI, "basis": "volume"}]},
        }
        with pytest.raises(SpecLoadError, match="fixed scale"):
            spec_from_dict(table)

        gf_table = dict(table["general_formulation"])
        del gf_table["target_deposition_uL"]
        gf_table["thickness_basis"] = "dry"
        loaded = spec_from_dict({**table, "general_formulation": gf_table})
        assert loaded.general_formulation.searched_thickness_basis == "dry"


# ── Row 3: the drying assumption, once per run ───────────────────────────────


class TestDryingCapturedOnce:
    def test_trial_volumes_pinned_evaporation_ignores_config_change(self, monkeypatch):
        spec = _spec()
        params = {THICKNESS_PARAM: 150.0, "replicate": 1}
        monkeypatch.setattr(deposition, "evaporation_pct", lambda config=None: 100.0)
        spec.general_formulation.evaporation_pct = 100.0
        pinned = _trial_volumes(spec, params)

        monkeypatch.setattr(deposition, "evaporation_pct", lambda config=None: 50.0)

        assert _trial_volumes(spec, params) == pinned
        assert simulate_trial(spec, params).final_thickness_um == pytest.approx(150.0)

    def test_trial_volumes_unpinned_evaporation_follows_config(self, monkeypatch):
        """Positive control: without the pin the same change DOES move volumes."""
        spec = _spec()
        params = {THICKNESS_PARAM: 150.0, "replicate": 1}
        assert spec.general_formulation.evaporation_pct is None
        monkeypatch.setattr(deposition, "evaporation_pct", lambda config=None: 100.0)
        at_100 = _trial_volumes(spec, params)
        monkeypatch.setattr(deposition, "evaporation_pct", lambda config=None: 50.0)

        assert _trial_volumes(spec, params)[0] < 0.5 * at_100[0]

    def test_resume_evaporation_pct_changed_config_keeps_launch_value_and_warns(self):
        spec_json = serialize_campaign_spec(_spec(), evaporation_pct=100.0)
        value, note = resume_evaporation_pct(spec_json, 80.0)

        assert value == 100.0
        assert note is not None and "80" in note and "100" in note

    def test_resume_evaporation_pct_unchanged_config_silent(self):
        spec_json = serialize_campaign_spec(_spec(), evaporation_pct=100.0)
        assert resume_evaporation_pct(spec_json, 100.0) == (100.0, None)

    def test_resume_evaporation_pct_unrecorded_uses_config_and_says_so(self):
        spec_json = serialize_campaign_spec(_spec())
        assert "evaporation_pct" not in json.loads(spec_json)     # premise
        value, note = resume_evaporation_pct(spec_json, 90.0)

        assert value == 90.0
        assert note is not None and "predates" in note


# ── Row 10: the projection prices the mix ────────────────────────────────────


@pytest.fixture
def task_catalog() -> TaskCatalog:
    return TaskCatalog.load_toml(loader.tasks_toml_path())


class TestProjectionPricesTheMix:
    def _two_phase(self, **over):
        return _spec(recipe_name="two_phase", **over)

    def test_project_campaign_grid_draw_equals_the_wells_as_cast(
            self, task_catalog, evaporation_100):
        from softae.core.autonomous_wiring import build_placement_workflow
        from softae.core.preflight import per_iteration_draw, project_campaign

        spec = self._two_phase()
        wells = ([{THICKNESS_PARAM: 150.0, "replicate": r} for r in range(1, 5)]
                 + [{THICKNESS_PARAM: 225.0, "replicate": r} for r in range(1, 5)])
        as_cast = per_iteration_draw(build_placement_workflow(
            spec, wells, list(spec.channels), catalog=task_catalog))
        first_level = per_iteration_draw(build_placement_workflow(
            spec, [wells[0]] * 8, list(spec.channels), catalog=task_catalog))

        projection = project_campaign(spec, catalog=task_catalog)

        assert projection.budget == 1                              # one round
        assert projection.per_iteration_draw_uL == pytest.approx(as_cast)
        assert projection.per_iteration_draw_uL[0] > first_level[0] * 1.1
        assert "150.0 ×4" in projection.stock_basis
        assert "225.0 ×4" in projection.stock_basis

    def test_project_campaign_random_draw_is_the_most_expensive_level(
            self, task_catalog, evaporation_100):
        from softae.core.autonomous_wiring import build_trial_workflow
        from softae.core.preflight import per_iteration_draw, project_campaign

        spec = self._two_phase(optimizer="random", grid_shuffle=False)
        thick = per_iteration_draw(build_trial_workflow(
            spec, {THICKNESS_PARAM: 225.0, "replicate": 2.5}, catalog=task_catalog))

        projection = project_campaign(spec, catalog=task_catalog)

        assert projection.per_iteration_draw_uL == pytest.approx(thick)
        assert "upper bound" in projection.stock_basis

    def test_project_campaign_no_categorical_draw_unchanged(self, task_catalog):
        from softae.core.autonomous_wiring import build_trial_workflow
        from softae.core.preflight import per_iteration_draw, project_campaign

        spec = self._two_phase(
            general_formulation=_gf(target_deposition_uL=3.0),
            parameter_space={"replicate": {"type": "int", "low": 1, "high": 4}})
        representative = per_iteration_draw(build_trial_workflow(
            spec, {"replicate": 2.5}, catalog=task_catalog))

        projection = project_campaign(spec, catalog=task_catalog)

        assert projection.per_iteration_draw_uL == representative
        assert projection.stock_basis == ""


# ── §3: layout, and the reference cast end to end ────────────────────────────


def test_build_optimizer_reference_seed_yields_the_section_3_layout():
    optimizer = build_optimizer(_spec())

    layout = [float(optimizer.suggest()[THICKNESS_PARAM]) for _ in range(8)]

    assert layout == REFERENCE_LAYOUT
    assert optimizer.suggest() is None                    # the grid is walked out


@pytest.fixture
async def connected():
    from softae.drivers.mock_factory import create_mock_manager
    from softae.tools.eis_validate_mock import MockRig, install_mock_picos

    mgr = create_mock_manager(config={})
    install_mock_picos(mgr, MockRig(default_apex_hz=15_000.0))
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


@pytest.mark.asyncio
async def test_run_autonomous_campaign_reference_cast_each_well_volume_and_thickness(
        connected, tmp_path: Path, monkeypatch, task_catalog):
    """Crossed grid {150, 225} × replicate 1-4, budget 8, one round, simulated rig.

    The config's drying setting is moved to 50 % the moment the run announces its
    pin: every well must still cast the 100 %-basis volumes, so the pin is what
    the solves read (at 50 % the dry row would cast roughly half the PEO).
    """
    from softae.core import autonomous_wiring as aw

    config = {"evaporation_pct": 100.0}
    monkeypatch.setattr(deposition, "evaporation_pct",
                        lambda c=None: config["evaporation_pct"])
    expected = {t: _trial_volumes(_spec(), {THICKNESS_PARAM: t, "replicate": 1})
                for t in (150.0, 225.0)}
    assert expected[225.0][0] == pytest.approx(1.5 * expected[150.0][0])   # premise

    built: list = []
    original = aw.build_placement_workflow

    def spy(*args, **kwargs):
        wf = original(*args, **kwargs)
        built.append(wf)
        return wf

    monkeypatch.setattr(aw, "build_placement_workflow", spy)

    def on_event(event):
        if event["type"] == "evaporation_pinned":
            config["evaporation_pct"] = 50.0

    store = DataStore(tmp_path / "proj")
    try:
        spec = _spec(electrode_capacity=32, electrode_start=1)
        result = await run_autonomous_campaign(
            spec, manager=connected, data_store=store, on_event=on_event)

        assert config["evaporation_pct"] == 50.0            # premise: the move happened
        assert spec.general_formulation.evaporation_pct == 100.0
        assert len(built) == 1                               # one round, one workflow
        steps = {s.name: s for s in built[0].resolve_steps()}
        deposits = {ch: steps[aw.deposit_step_name(ch)].params["vols"]
                    for ch in range(1, 9)}
        doe = {int(r["channel"]): json.loads(r["parameters_json"])
               for r in store.query_doe_parameters(run_id=result.run_id)}
        lookup = make_thickness_lookup(store, result.run_id)
        for well, thickness in enumerate(REFERENCE_LAYOUT, start=1):
            assert doe[well][THICKNESS_PARAM] == thickness
            assert deposits[well] == pytest.approx(expected[thickness], rel=1e-9)
            assert sum(deposits[well]) < BUDGET_UL
            assert lookup(well).um == pytest.approx(thickness)
    finally:
        store.close()


# ── Row 3 through the campaign: the pin reaches the checkpoint and the resume ──

#: Not the shipped 100 %, so a checkpoint that merely echoed a default could not pass.
LAUNCH_EVAP = 80.0
#: The config after the interruption — the shipped value, which an unpinned
#: resume would silently cast under.
RESUME_EVAP = 100.0


def _deposits_by_well(workflow, store: DataStore, run_id: str) -> dict[int, tuple]:
    """``{channel: (thickness_um, commanded vols)}`` for every well *run_id* cast."""
    from softae.core import autonomous_wiring as aw

    steps = {s.name: s for s in workflow.resolve_steps()}
    out = {}
    for row in store.query_doe_parameters(run_id=run_id):
        ch = int(row["channel"])
        if aw.deposit_step_name(ch) in steps:
            out[ch] = (json.loads(row["parameters_json"])[THICKNESS_PARAM],
                       steps[aw.deposit_step_name(ch)].params["vols"])
    return out


class TestDryingPinnedThroughTheCampaign:
    """The wiring around ``resume_evaporation_pct``, driven through the real entry point.

    The first run casts half the grid (budget 4 of 8) with the clean-finish
    cleanup suppressed — the state a crash leaves — and the resume casts the rest.
    """

    @pytest.fixture
    def config(self, monkeypatch) -> dict:
        config = {"evaporation_pct": LAUNCH_EVAP}
        monkeypatch.setattr(deposition, "evaporation_pct",
                            lambda c=None: config["evaporation_pct"])
        return config

    @pytest.fixture
    def built(self, monkeypatch) -> list:
        from softae.core import autonomous_wiring as aw

        built: list = []
        original = aw.build_placement_workflow

        def spy(*args, **kwargs):
            built.append(original(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(aw, "build_placement_workflow", spy)
        return built

    @staticmethod
    def _campaign_spec(budget: int) -> CampaignSpec:
        return _spec(electrode_capacity=32, electrode_start=1, budget=budget)

    async def _interrupted_half(self, connected, store, monkeypatch):
        with monkeypatch.context() as m:
            m.setattr(store, "clear_campaign_checkpoint", lambda *_a, **_k: None)
            first = await run_autonomous_campaign(
                self._campaign_spec(4), manager=connected, data_store=store)
        assert first.n_trials == 4                                  # premise: half cast
        return first

    @pytest.mark.asyncio
    async def test_run_autonomous_campaign_checkpoint_records_launch_evaporation(
            self, connected, tmp_path: Path, monkeypatch, config):
        assert deposition.evaporation_pct() == LAUNCH_EVAP != 100.0   # premise
        store = DataStore(tmp_path / "proj")
        try:
            await self._interrupted_half(connected, store, monkeypatch)
            cp = store.campaign_checkpoint("per_well_thickness")

            assert cp is not None
            assert json.loads(cp["spec_json"])["evaporation_pct"] == LAUNCH_EVAP
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_run_autonomous_campaign_resume_after_config_change_casts_launch_value(
            self, connected, tmp_path: Path, monkeypatch, config, built):
        at = {}
        for pct in (LAUNCH_EVAP, RESUME_EVAP):
            config["evaporation_pct"] = pct
            at[pct] = {t: _trial_volumes(_spec(), {THICKNESS_PARAM: t, "replicate": 1})
                       for t in (150.0, 225.0)}
        # Premise: the two values cast different volumes, so matching one is evidence.
        for t in (150.0, 225.0):
            assert at[LAUNCH_EVAP][t] != pytest.approx(at[RESUME_EVAP][t], rel=1e-3)
        config["evaporation_pct"] = LAUNCH_EVAP

        store = DataStore(tmp_path / "proj")
        try:
            await self._interrupted_half(connected, store, monkeypatch)
            config["evaporation_pct"] = RESUME_EVAP
            assert deposition.evaporation_pct() == RESUME_EVAP     # premise: it moved
            built.clear()
            events: list[dict] = []
            spec = self._campaign_spec(8)
            resumed = await run_autonomous_campaign(
                spec, manager=connected, data_store=store,
                on_event=events.append, resume=True)

            assert any(e["type"] == "resumed" for e in events)       # premise
            changed = [e for e in events if e["type"] == "resume_evaporation_changed"]
            assert len(changed) == 1
            assert "80" in changed[0]["detail"] and "100" in changed[0]["detail"]
            pinned = [e["evaporation_pct"] for e in events
                      if e["type"] == "evaporation_pinned"]
            assert pinned == [LAUNCH_EVAP]
            assert spec.general_formulation.evaporation_pct == LAUNCH_EVAP

            assert len(built) == 1                       # one round for the rest
            cast = _deposits_by_well(built[0], store, resumed.run_id)
            assert len(cast) == 4                        # premise: the other half
            assert {t for t, _ in cast.values()} == {150.0, 225.0}
            for thickness, vols in cast.values():
                assert vols == pytest.approx(at[LAUNCH_EVAP][thickness], rel=1e-9)
        finally:
            store.close()
