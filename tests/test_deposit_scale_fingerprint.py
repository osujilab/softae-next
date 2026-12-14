"""The deposit scale in the campaign resume fingerprint (launch_identity_followups Part B).

Ruled 2026-12-10 as option (b): every deposit scale — a fixed thickness and its
basis, a searched thickness's basis, and a fixed volume — contributes to the
fingerprint, so a resume under an edited scale is refused. A checkpoint written
before this change carries no ``deposit_scale`` marker; it is verified against
the fingerprint as the old code computed it and resumed with one warning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from softae.core.autonomous_wiring import (
    DEPOSIT_SCALE_MARKER,
    THICKNESS_PARAM,
    CampaignSpec,
    GeneralFormulation,
    campaign_spec_fingerprint,
    deposit_scale_identity,
    serialize_campaign_spec,
)
from softae.core.campaign_resume import ResumeMismatchError, load_resume_plan
from softae.core.composition_axes import CompositionAxis
from softae.core.data_store import DataStore
from softae.core.deposit_target import DepositTargetSpec
from softae.core.formulation import (
    Chemical,
    ChemicalCatalog,
    Solution,
    SolutionComponent,
)
from softae.optimizers.bayesian import BayesianOptimizer

SPACE = {"a": {"type": "float", "low": 0.0, "high": 10.0}}
SEARCHED_SPACE = {**SPACE, THICKNESS_PARAM: {"type": "categorical",
                                             "choices": [150.0, 225.0]}}
#: ``_spec()``'s fingerprint as computed by the code at 24b81a6, before the deposit
#: scale joined it — identical with or without a ``general_formulation``, since
#: that code hashed none of it. Pins the legacy path to what is actually on disk.
PRE_CHANGE_FP = "5ed2bf81de13f1fd"
_SCALE_TEXT = "deposit scale"


def _catalog() -> ChemicalCatalog:
    cat = ChemicalCatalog()
    cat.add(Chemical("PEO", density_g_per_mL=1.21, molar_mass_g_per_mol=44.0))
    cat.add(Chemical("water", density_g_per_mL=1.0))
    cat.add(Chemical("LiCl", density_g_per_mL=2.07, molar_mass_g_per_mol=42.39))
    return cat


def _stocks() -> dict[str, Solution]:
    return {
        "PEO stock": Solution("PEO stock", [
            SolutionComponent("PEO", "dep", 5.0, "g"),
            SolutionComponent("water", "carrier", 95.0, "mL")]),
        "LiCl stock": Solution("LiCl stock", [
            SolutionComponent("LiCl", "solute", 21.2, "g", counts_as_deposit=False),
            SolutionComponent("water", "carrier", 39.858, "mL")]),
    }


def _gf(budget_uL: float = 118.0, **scale) -> GeneralFormulation:
    scale.setdefault("target_deposition_uL", None)
    return GeneralFormulation(
        stocks=_stocks(), catalog=_catalog(),
        pump_assignment={"PEO stock": 0, "LiCl stock": 1}, budget_uL=budget_uL,
        axes=(CompositionAxis("molar_ratio", "PEO", "LiCl", low=18.0, high=18.0),),
        **scale)


def _spec(gf: GeneralFormulation | None = None, **kw) -> CampaignSpec:
    base = dict(name="c", channels=(1, 2), parameter_space=dict(SPACE), budget=10,
                general_formulation=gf)
    if gf is not None and gf.searched_thickness_basis is not None:
        base["parameter_space"] = dict(SEARCHED_SPACE)
    base.update(kw)
    return CampaignSpec(**base)


def _thick(value: float = 150.0, basis: str = "dry") -> CampaignSpec:
    return _spec(_gf(deposit_target=DepositTargetSpec("thickness", value, basis)))


@pytest.fixture
def store(tmp_path: Path):
    ds = DataStore(tmp_path / "proj")
    yield ds
    ds.close()


def _save(store: DataStore, spec: CampaignSpec, payload: dict | None = None) -> None:
    """Checkpoint *spec* as the current code writes it, or *payload* verbatim."""
    opt = BayesianOptimizer(dict(spec.parameter_space), objective="maximize", seed=42)
    store.save_campaign_checkpoint(
        spec.name, iteration=2, run_id="r1", loop_state="EXECUTING", board_id=1,
        spec_json=(serialize_campaign_spec(spec) if payload is None
                   else json.dumps(payload, sort_keys=True)),
        optimizer_json=json.dumps(opt.to_dict()))


def _pre_change_payload(spec: CampaignSpec) -> dict:
    """*spec*'s checkpoint as the code before this change wrote it: no marker,
    and the fingerprint without the deposit scale."""
    payload = json.loads(serialize_campaign_spec(spec))
    del payload[DEPOSIT_SCALE_MARKER]
    payload["fingerprint"] = campaign_spec_fingerprint(spec, include_deposit_scale=False)
    return payload


# ── The identity ─────────────────────────────────────────────────────────────

def test_deposit_scale_identity_no_general_formulation_hashes_as_before():
    spec = _spec()

    assert deposit_scale_identity(spec) is None
    assert campaign_spec_fingerprint(spec) == campaign_spec_fingerprint(
        spec, include_deposit_scale=False) == PRE_CHANGE_FP


def test_campaign_spec_fingerprint_legacy_path_reproduces_pre_change_hash():
    """The legacy path is what unmarked checkpoints are verified against, so it
    must equal what the old code wrote — while the default path has moved."""
    spec = _spec(_gf(target_deposition_uL=3.0))

    assert campaign_spec_fingerprint(spec, include_deposit_scale=False) == PRE_CHANGE_FP
    assert campaign_spec_fingerprint(spec) != PRE_CHANGE_FP


@pytest.mark.parametrize("before, after", [
    pytest.param(lambda: _thick(150.0), lambda: _thick(225.0), id="thickness_value"),
    pytest.param(lambda: _thick(basis="dry"), lambda: _thick(basis="wet"),
                 id="thickness_basis"),
    pytest.param(lambda: _spec(_gf(searched_thickness_basis="dry")),
                 lambda: _spec(_gf(searched_thickness_basis="wet")), id="searched_basis"),
    pytest.param(lambda: _spec(_gf(target_deposition_uL=3.0)),
                 lambda: _spec(_gf(target_deposition_uL=4.0)), id="fixed_volume"),
])
def test_campaign_spec_fingerprint_edited_deposit_scale_moves(before, after):
    assert campaign_spec_fingerprint(before()) != campaign_spec_fingerprint(after())


@pytest.mark.parametrize("field, value", [("evaporation_pct", 42.0), ("budget_uL", 50.0)])
def test_campaign_spec_fingerprint_launch_pinned_and_rig_fields_unmoved(field, value):
    spec = _spec(_gf(target_deposition_uL=3.0))
    before = campaign_spec_fingerprint(spec)

    setattr(spec.general_formulation, field, value)

    assert campaign_spec_fingerprint(spec) == before


def test_deposit_scale_identity_declared_volume_equals_bare_volume():
    """``DepositTargetSpec("volume", v)`` casts what a bare ``v`` does."""
    bare = _spec(_gf(target_deposition_uL=3.0))
    declared = _spec(_gf(target_deposition_uL=3.0,
                         deposit_target=DepositTargetSpec("volume", 3.0)))

    assert campaign_spec_fingerprint(bare) == campaign_spec_fingerprint(declared)


def test_serialize_campaign_spec_marker_present_exactly_when_scale_hashed():
    """No ``general_formulation``: no marker, so its snapshot is byte-identical to
    before (``test_regime_b_unrouted`` pins those bytes). With one: the scale."""
    assert DEPOSIT_SCALE_MARKER not in json.loads(serialize_campaign_spec(_spec()))

    payload = json.loads(serialize_campaign_spec(_thick(150.0, "wet")))

    assert payload[DEPOSIT_SCALE_MARKER] == {"thickness_um": 150.0,
                                             "thickness_basis": "wet"}


# ── Resume ───────────────────────────────────────────────────────────────────

def test_load_resume_plan_edited_scale_refused_naming_deposit_scale(store):
    _save(store, _thick(150.0))

    with pytest.raises(ResumeMismatchError, match=_SCALE_TEXT) as exc:
        load_resume_plan(store, _thick(225.0))

    text = str(exc.value)
    assert "optimizer settings, or deposit scale" in text      # among the causes
    assert "150.0" in text and "225.0" in text                 # and what changed


def test_load_resume_plan_marked_unchanged_scale_resumes_without_warning(store):
    """Positive control for the refusal above."""
    _save(store, _thick(150.0))

    plan = load_resume_plan(store, _thick(150.0))

    assert plan is not None and plan.warnings == []


def test_load_resume_plan_losing_the_scale_on_marked_checkpoint_refused(store):
    _save(store, _spec(_gf(target_deposition_uL=3.0)))

    with pytest.raises(ResumeMismatchError, match=_SCALE_TEXT) as exc:
        load_resume_plan(store, _spec())

    assert "is none now" in str(exc.value)


def test_load_resume_plan_gaining_a_scale_on_unmarked_checkpoint_warns(store):
    """The known limit of writing no marker for a no-scale spec: its checkpoint
    cannot tell "no scale" from "written before the scale was hashed", so a scale
    gained since is resumed under the unverified warning, not refused."""
    _save(store, _spec())

    plan = load_resume_plan(store, _spec(_gf(target_deposition_uL=3.0)))

    assert len(plan.warnings) == 1 and "unverified" in plan.warnings[0]


def test_load_resume_plan_unmarked_matching_old_fingerprint_resumes_with_one_warning(store):
    spec = _thick(150.0)
    _save(store, spec, _pre_change_payload(spec))

    plan = load_resume_plan(store, spec)

    assert plan is not None and plan.iteration == 2
    assert len(plan.warnings) == 1
    assert _SCALE_TEXT in plan.warnings[0] and "unverified" in plan.warnings[0]


def test_load_resume_plan_unmarked_scale_lost_since_resumes_with_one_warning(store):
    """The old fingerprint never saw the scale, so losing it cannot be refused;
    the checkpoint's ``requires`` still knows one existed, and says so."""
    _save(store, _thick(150.0), _pre_change_payload(_thick(150.0)))

    plan = load_resume_plan(store, _spec())

    assert len(plan.warnings) == 1
    assert "unverified" in plan.warnings[0] and "(none)" in plan.warnings[0]


def test_load_resume_plan_unmarked_non_matching_old_fingerprint_refused(store):
    spec = _thick(150.0)
    _save(store, spec, _pre_change_payload(spec))
    changed = _spec(spec.general_formulation,
                    parameter_space={"a": {"type": "float", "low": 0.0, "high": 99.0}})

    with pytest.raises(ResumeMismatchError, match="different search"):
        load_resume_plan(store, changed)
