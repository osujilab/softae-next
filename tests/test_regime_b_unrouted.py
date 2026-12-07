"""Arming a regime route without losing today's statement: the seams past the engine.

Spec: ``docs/SubAgent docs/regime_b_keep_legacy_spec.md`` (§2.2–§2.4, §3, §6 T9, T11–T19),
with the operator's §8 answers: Q1 — route A keeps ``unrouted`` too; Q3 — one conditional
``"unrouted"`` key in ``observation_json``; Q4 (a) — averaged replicates lose their
records, with a log line. The engine half is in ``test_eis_regime_b_route.py`` and the
mapping in ``test_eis_observation.py``; this file pins what crosses into the store, the
wiring, the checkpoint and the loop.

The golden strings below were captured from HEAD ``fd643cf`` **before** any source edit
and are committed as literals: they are the regime_b-off byte-identity pin, never to be
regenerated from the code under test. Since ``floor_provenance_persist_spec.md`` §3.4 the
record carries one more key, ``"bound_provenance"``, always written and always last, and
since ``mock_store_and_well_calibration_spec.md`` §5.1 one more, ``"calibration"``, always
written immediately before it; the pins below assert *HEAD's bytes plus those two keys*,
so any other drift still fails.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import structlog

from softae.analysis.eis import regime_route as rr
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.observation import (
    UNROUTED_OBSERVATION_FIELDS,
    UNROUTED_REPORT_FIELDS,
    SigmaObservation,
    sigma_observation,
    unmeasured,
)
from softae.analysis.eis.report import REGIME_A_FIT_RB, REGIME_B_FILM_ARC
from softae.core import autonomous_wiring as aw
from softae.core.data_store import DataStore
from tests import eis_regime_golden as golden
from tests import eis_regime_synthetic as syn
from tests import eis_two_feature_synthetic as tf

FLAG_OFF = rr.RegimeSettings(enabled=False, regime_b=False)
B_OFF = rr.RegimeSettings(enabled=True, regime_b=False)
ON = rr.RegimeSettings(enabled=True, regime_b=True)
RECORD_KEYS = UNROUTED_OBSERVATION_FIELDS + UNROUTED_REPORT_FIELDS


def _same(x, y) -> bool:
    return x == y or (isinstance(x, float) and isinstance(y, float) and x != x and y != y)


@pytest.fixture
def store(tmp_path: Path):
    with DataStore(tmp_path / "project") as ds:
        yield ds


@pytest.fixture
def doe(store):
    run_id = store.start_run("wf", "{}")
    return store, run_id


def _new_doe(store: DataStore, run_id: str) -> int:
    return store.record_doe_parameter(run_id, 1, 0, {"x": 1.0})


def _stored(store: DataStore, doe_id: int) -> str | None:
    return store._conn.execute(
        "SELECT observation_json FROM doe_parameters WHERE doe_id = ?", (doe_id,)
    ).fetchone()[0]


# ── Real engine reports, once per module ─────────────────────────────────────────────


def _analyse(eis, flags, *, c_cell=tf.C_CELL):
    return analyze_spectrum(eis, **golden.golden_inputs(15), regime=flags,
                            cell_capacitance=c_cell)


@pytest.fixture(scope="module")
def reports() -> dict[str, Any]:
    """B film-arc value (synthetic two-feature) and an in-band A, through the gated engine."""
    with pytest.MonkeyPatch.context() as mp:
        from softae.config import loader

        mp.setattr(loader, "load", lambda *a, **k: {})
        eis_b = syn.as_eis(*tf.spectrum(tf.TwoFeature(), seed=1))
        corpus = {n: Z for n, _, Z in golden.synthetic_corpus()}
        eis_a = syn.as_eis(syn.RIG_F, corpus["synth_A_inband_0"])
        out = {"b_on": _analyse(eis_b, ON), "b_off": _analyse(eis_b, B_OFF),
               "a_aware": _analyse(eis_a, B_OFF), "a_off": _analyse(eis_a, FLAG_OFF)}
    assert out["b_on"].sigma.R_basis == REGIME_B_FILM_ARC        # the B route was taken
    assert out["a_aware"].sigma.R_basis == REGIME_A_FIT_RB       # the A route was taken
    return out


# ── T9 / T14: observation_json ──────────────────────────────────────────────────────

#: HEAD ``fd643cf`` ``record_doe_observation`` output for four flag-off shapes.
GOLDEN_OBS = {
    "a_value_told": (
        SigmaObservation(kind="value", reported=6.3e-4, lower=None, regime="A",
                         basis="regime_a_fit_rb", R_film_ohm=1234.5, admitted=True,
                         classified=True, R_film_basis="regime_a_fit_rb",
                         regime_reason="arc_and_spike", regime_aware=True),
        '{"kind": "value", "reported": 0.00063, "lower": null, "regime": "A", '
        '"regime_reason": "arc_and_spike", "basis": "regime_a_fit_rb", "admitted": true, '
        '"classified": true, "regime_aware": true, "R_film_ohm": 1234.5, '
        '"R_film_basis": "regime_a_fit_rb"}'),
    "b_value_withheld": (
        SigmaObservation(kind="value", reported=5.7e-4, lower=None, regime="B",
                         basis="split_bulk", R_film_ohm=9.1e4, admitted=False,
                         classified=True, R_film_basis="split_bulk",
                         regime_reason="two_feature", regime_aware=True),
        '{"kind": "value", "reported": 0.00057, "lower": null, "regime": "B", '
        '"regime_reason": "two_feature", "basis": "split_bulk", "admitted": false, '
        '"classified": true, "regime_aware": true, "R_film_ohm": 91000.0, '
        '"R_film_basis": "split_bulk"}'),
    "c_bound_nan_lower": (
        SigmaObservation(kind="upper_bound", reported=4.65e-7, lower=float("nan"),
                         regime="C", basis="loss_at_numerator", R_film_ohm=None,
                         admitted=False, classified=True, R_film_basis="split_bulk",
                         regime_reason="no_plateau", regime_aware=True),
        '{"kind": "upper_bound", "reported": 4.65e-07, "lower": null, "regime": "C", '
        '"regime_reason": "no_plateau", "basis": "loss_at_numerator", "admitted": false, '
        '"classified": true, "regime_aware": true, "R_film_ohm": null, '
        '"R_film_basis": "split_bulk"}'),
    "u_unmeasured": (
        unmeasured("U", "incoherent", regime_aware=True),
        '{"kind": null, "reported": null, "lower": null, "regime": "U", '
        '"regime_reason": "incoherent", "basis": "", "admitted": false, '
        '"classified": false, "regime_aware": true, "R_film_ohm": null, '
        '"R_film_basis": ""}'),
}


def _head_plus_records(head: str) -> str:
    """*head* with exactly two keys appended, ``"calibration"`` then
    ``"bound_provenance"``, both ``null`` as ``_safe_json`` spells them (a hand-built
    observation carries neither). HEAD's bytes stay a byte-for-byte prefix: only the
    closing brace moves."""
    assert head.endswith("}") and '"bound_provenance"' not in head
    return f'{head[:-1]}, "calibration": null, "bound_provenance": null}}'


#: The keys every record carries, in written order, before any conditional key.
FIXED_KEYS = list(DataStore.DOE_OBSERVATION_FIELDS)


@pytest.mark.parametrize("name", sorted(GOLDEN_OBS))
def test_record_doe_observation_flag_off_json_byte_identical_to_head(doe, name):
    """HEAD's record byte for byte, plus ``"calibration": null, "bound_provenance":
    null`` (a hand-built observation carries neither). Still a full-string equality: any
    other drift fails."""
    store, run_id = doe
    obs, head = GOLDEN_OBS[name]
    assert obs.provenance is None and obs.calibration is None
    doe_id = _new_doe(store, run_id)
    store.record_doe_observation(doe_id, obs)
    assert _stored(store, doe_id) == _head_plus_records(head)


@pytest.mark.parametrize("key", ["b_off", "a_off"])
def test_record_doe_observation_engine_unrouted_report_has_no_unrouted_key(doe, reports,
                                                                          key):
    """A report no route replaced writes HEAD's fixed shape plus ``calibration`` and
    ``bound_provenance``: no ``"unrouted"`` key, and both records are the observation's,
    verbatim."""
    store, run_id = doe
    obs = sigma_observation(reports[key])
    assert obs.unrouted is None and obs.provenance is not None
    assert obs.calibration is not None
    doe_id = _new_doe(store, run_id)
    store.record_doe_observation(doe_id, obs)
    stored = json.loads(_stored(store, doe_id))
    assert list(stored) == FIXED_KEYS + ["calibration", "bound_provenance"]
    assert stored["calibration"] == dict(obs.calibration)
    assert stored["bound_provenance"] == json.loads(json.dumps(dict(obs.provenance)))


def test_record_doe_observation_with_unrouted_nests_record_under_unrouted_key(doe,
                                                                            reports):
    store, run_id = doe
    routed, off = reports["b_on"], reports["b_off"]
    doe_id = _new_doe(store, run_id)
    obs = sigma_observation(routed)
    store.record_doe_observation(doe_id, obs)
    stored = json.loads(_stored(store, doe_id))
    assert list(stored) == FIXED_KEYS + ["unrouted", "calibration", "bound_provenance"]
    assert stored["bound_provenance"] == json.loads(json.dumps(dict(obs.provenance)))
    assert stored["basis"] == REGIME_B_FILM_ARC and stored["admitted"] is True
    record = stored["unrouted"]
    assert list(record) == list(RECORD_KEYS)
    # The record is the regime_b-off statement: today's withheld B value.
    off_obs = sigma_observation(off)
    assert (record["kind"], record["basis"], record["admitted"]) == (
        off_obs.kind, off_obs.basis, False)
    assert record["reported"] == pytest.approx(off_obs.reported)
    for f in UNROUTED_REPORT_FIELDS:
        want = getattr(off.sigma, f)
        if isinstance(want, float) and want != want:
            assert record[f] is None, f                         # NaN → null, never "NaN"
        elif isinstance(want, float):
            assert record[f] == pytest.approx(want), f
        else:
            assert record[f] == want, f


# ── T11 / Q1: the extractor returns the observation when it carries a record ─────────


def _extract(monkeypatch, report) -> Any:
    monkeypatch.setattr(aw, "_spectrum_report_from_raw", lambda *a, **k: report)
    return aw._sigma_from_eis_raw(object(), channel=15, thickness_um=150.0)


def test_sigma_from_eis_raw_b_value_told_returns_observation_with_unrouted(monkeypatch,
                                                                         reports):
    out = _extract(monkeypatch, reports["b_on"])
    assert isinstance(out, SigmaObservation)
    assert (out.kind, out.admitted, out.basis) == ("value", True, REGIME_B_FILM_ARC)
    assert out.reported == reports["b_on"].sigma.value
    assert dict(out.unrouted)["basis"] == reports["b_off"].sigma.R_basis


def test_sigma_from_eis_raw_route_a_value_told_returns_observation_with_unrouted(
        monkeypatch, reports):
    """Q1: route A replaces today's report under ``regime_aware`` alone (regime_b off)."""
    out = _extract(monkeypatch, reports["a_aware"])
    assert isinstance(out, SigmaObservation) and out.admitted and out.kind == "value"
    record = dict(out.unrouted)
    off = reports["a_off"].sigma
    assert record["mode"] == off.mode and record["R_basis"] == off.R_basis


def test_sigma_from_eis_raw_admitted_value_without_route_returns_observation(
        monkeypatch, reports):
    """The same told value with no route is an observation too since the calibration
    wave (spec §5.2 (i)): no ``unrouted``, its calibration, and the number HEAD's bare
    float was — a Python float, so the loop tells exactly what it told."""
    r = reports["b_on"]
    bare = dataclasses.replace(r, sigma=dataclasses.replace(r.sigma, unrouted=None))
    out = _extract(monkeypatch, bare)
    assert isinstance(out, SigmaObservation) and out.unrouted is None
    assert (out.kind, out.admitted) == ("value", True) and out.calibration is not None
    assert type(out.reported) is float and out.reported == r.sigma.value


# ── T12 / Q4: the replicate aggregate ────────────────────────────────────────────────


def _told_obs(reported: float) -> SigmaObservation:
    return SigmaObservation(kind="value", reported=reported, lower=None, regime="B",
                            basis=REGIME_B_FILM_ARC, R_film_ohm=1e5, admitted=True,
                            classified=True, unrouted=(("kind", "value"),))


def _aggregate(monkeypatch, outcomes: dict[int, Any]) -> Any:
    monkeypatch.setattr(aw, "_scalar_from_eis_raw",
                        lambda raw, *, channel, **_k: outcomes[channel])
    steps = {f"m{ch}": object() for ch in outcomes}
    tags = {f"m{ch}": {"channel": str(ch)} for ch in outcomes}
    return aw.eis_impedance_objective(steps, {}, kind="sigma", step_tags=tags)


def test_eis_impedance_objective_admitted_observation_counts_as_scalar_not_untold(
        monkeypatch):
    lone = _told_obs(2e-5)
    assert _aggregate(monkeypatch, {1: lone}) is lone            # recorded, then told
    bound = SigmaObservation(kind="upper_bound", reported=1e-7, lower=None, regime="B",
                             basis="regime_b_no_arc", R_film_ohm=None, admitted=False,
                             classified=True)
    # Beside a bound it is still the trial's one value — never demoted to untold.
    assert _aggregate(monkeypatch, {1: lone, 2: bound}) is lone


def test_eis_impedance_objective_averaged_records_logged_lost_mean_told(monkeypatch):
    """Q4 (a): two values average to one told mean, now a merged value observation
    (spec §5.2 (ii)); the unrouted record's loss is still a log line."""
    from softae.analysis.eis.observation import REPLICATE_MEAN

    with structlog.testing.capture_logs() as logs:
        out = _aggregate(monkeypatch, {1: _told_obs(2e-5), 2: 4e-5})
    assert (out.kind, out.basis, out.admitted) == ("value", REPLICATE_MEAN, True)
    assert type(out.reported) is float and out.reported == pytest.approx(3e-5)
    lost = [e for e in logs if e["event"] == "objective_unrouted_not_recorded"]
    assert len(lost) == 1 and lost[0]["n_records"] == 1 and lost[0]["n_values"] == 2


def test_eis_impedance_objective_floats_only_mean_unchanged_no_loss_logged(monkeypatch):
    with structlog.testing.capture_logs() as logs:
        out = _aggregate(monkeypatch, {1: 2e-5, 2: 4e-5})
    assert out == pytest.approx(3e-5)
    assert not [e for e in logs if e["event"] == "objective_unrouted_not_recorded"]


# ── T13: the router (no C_cell) stays identical with regime_b on ─────────────────────


def _router_fit_row(store: DataStore, run_id: str, flags, monkeypatch) -> dict:
    """``router.py``'s own sequence: ``analyze_spectrum`` with no ``regime=`` and no
    C_cell (config decides the flags), then ``record_fit(observation=, provenance=)``."""
    from softae.analysis.eis import engine
    from softae.analysis.eis_data import EISResult

    monkeypatch.setattr(engine, "regime_settings", lambda: flags)
    f, Z = tf.spectrum(tf.TwoFeature(), seed=1)
    eis = EISResult.from_arrays(15, f, Z.real, -Z.imag)
    report = analyze_spectrum(eis, **golden.golden_inputs(15))
    assert report.sigma.regime_b_mode == "unavailable"           # no C_cell: never routed
    assert report.sigma.unrouted is None
    mid = store.record_measurement(run_id, eis)
    fit_id = store.record_fit(mid, report.fit, observation=sigma_observation(report),
                              provenance=report)
    row = dict(store._conn.execute("SELECT * FROM fit_results WHERE fit_id = ?",
                                   (fit_id,)).fetchone())
    return {k: v for k, v in row.items()
            if k not in ("fit_id", "measurement_id", "fitted_at")}


def test_router_record_fit_without_c_cell_regime_b_on_columns_identical(doe,
                                                                       monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    store, run_id = doe
    off = _router_fit_row(store, run_id, B_OFF, monkeypatch)
    on = _router_fit_row(store, run_id, ON, monkeypatch)
    assert off == on


# ── T15–T18: the checkpoint's C_cell row ids (Q9) ───────────────────────────────────

SPACE = {"vol_p0": {"type": "float", "low": 5.0, "high": 30.0},
         "vol_p1": {"type": "float", "low": 5.0, "high": 30.0}}


def _spec(**over) -> aw.CampaignSpec:
    base = dict(name="unrouted_golden", channels=(21, 22), pcb_name="SoftAE_EIS_4Stripe",
                parameter_space=SPACE, vol_params=("vol_p0", "vol_p1"), pump_ids=(0, 1),
                time_scale=0.0, budget=2, seed=7)
    base.update(over)
    return aw.CampaignSpec(**base)


_SPEC_BODY = (
    '"fields": {"acquisition": "ucb", "batch": false, "batch_strategy": "constant_liar", '
    '"budget": 2, "channels": [21, 22], "eis_preset": "Quick", "electrode_capacity": null, '
    '"electrode_start": 1, "kappa": 2.0, "measurement": {"enabled": true, "modality": '
    '"eis", "overrides": {}, "preset": "Quick"}, "name": "unrouted_golden", "objective": '
    '"auto", "optimizer": "bayesian", "parameter_space": {"vol_p0": {"high": 30.0, "low": '
    '5.0, "type": "float"}, "vol_p1": {"high": 30.0, "low": 5.0, "type": "float"}}, '
    '"pcb_name": "SoftAE_EIS_4Stripe", "pump_ids": [0, 1], "recipe_name": null, '
    '"run_plan_digest": null, "seed": 7, "two_phase": false, "vol_params": ["vol_p0", '
    '"vol_p1"]}, "fingerprint": "667110b1cc6d0688", ')
_REQUIRES = ('"requires": {"formulation": false, "general_formulation": false, "piezo": '
             'false, "prior_mean": false, "run_plan": false, "seed_observations": 0}}')
#: HEAD ``fd643cf`` ``serialize_campaign_spec`` output, regime_b off.
GOLDEN_SPEC = {
    "none": "{" + _SPEC_BODY + _REQUIRES,
    "aware_b_off": "{" + _SPEC_BODY + '"regime": {"enabled": true, "regime_b": false}, '
                   + _REQUIRES,
    "all_off": "{" + _SPEC_BODY + '"regime": {"enabled": false, "regime_b": false}, '
               + _REQUIRES,
}
_REGIMES = {"none": None, "aware_b_off": B_OFF, "all_off": FLAG_OFF}


@pytest.mark.parametrize("name", sorted(GOLDEN_SPEC))
def test_serialize_campaign_spec_regime_b_off_byte_identical_to_head(name):
    assert aw.serialize_campaign_spec(_spec(), regime=_REGIMES[name]) == GOLDEN_SPEC[name]


class _CCellStore:
    """``cell_capacitance(board, channel)`` from a table; the board pointer is fixed."""

    def __init__(self, rows: dict[tuple[int, int], dict | None], board: int = 2) -> None:
        self.rows, self.board = rows, board

    def current_board_id(self) -> int:
        return self.board

    def cell_capacitance(self, board: int, channel: int):
        return self.rows.get((board, channel))


def _row(row_id: int) -> dict:
    return {"id": row_id, "c_cell_F": 2.66e-10, "channel": None, "group_lo": 1,
            "group_hi": 8}


def test_serialize_campaign_spec_regime_b_on_records_c_cell_rows_outside_fingerprint():
    lookup = aw.CellCapacitanceLookup(_CCellStore({(2, 1): _row(11), (2, 2): None}),
                                      [1, 2])
    assert lookup.row_ids() == {}                               # nothing resolved: no I/O
    lookup.resolve()
    rows = lookup.row_ids()
    assert rows == {"2": {"1": 11, "2": None}}
    without = json.loads(aw.serialize_campaign_spec(_spec(), regime=ON))
    payload = json.loads(aw.serialize_campaign_spec(_spec(), regime=ON, c_cell_rows=rows))
    assert payload["c_cell_rows"] == rows
    assert payload["fingerprint"] == without["fingerprint"]
    assert {k: v for k, v in payload.items() if k != "c_cell_rows"} == without


def _checkpoint_with(rows) -> str:
    return aw.serialize_campaign_spec(_spec(), regime=ON, c_cell_rows=rows)


def test_check_resume_c_cell_superseded_row_warns_never_raises():
    spec_json = _checkpoint_with({"2": {"1": 11, "2": None}})
    now = _CCellStore({(2, 1): _row(14), (2, 2): None})
    note = aw.check_resume_c_cell(spec_json, now.cell_capacitance)
    assert note is not None and "board 2 ch1" in note and "#11" in note and "#14" in note
    assert "ch2" not in note                                    # unchanged channel

    def broken(board, channel):
        raise RuntimeError("store gone")

    failed = aw.check_resume_c_cell(spec_json, broken)          # never raises
    assert failed is not None and "lookup failed" in failed     # not spelled "unchanged"


def test_check_resume_c_cell_rows_unchanged_returns_none():
    spec_json = _checkpoint_with({"2": {"1": 11}})
    assert aw.check_resume_c_cell(spec_json,
                                  _CCellStore({(2, 1): _row(11)}).cell_capacitance) is None


@pytest.mark.parametrize("spec_json", [
    None, "", GOLDEN_SPEC["aware_b_off"], GOLDEN_SPEC["none"]])
def test_check_resume_c_cell_absent_key_returns_none(spec_json):
    """Pre-feature, or regime_b off at launch: nothing recorded, nothing to compare."""
    assert aw.check_resume_c_cell(spec_json, _CCellStore({}).cell_capacitance) is None


# ── T19 / Q1: the loop records the record, then tells the float ─────────────────────


@pytest.fixture
async def manager():
    from softae.drivers.factory import create_manager

    mgr = create_manager(mock=True)
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


async def _close_through_loop(store, manager, monkeypatch, objective) -> tuple[list, Any]:
    """One placed well through ``AutonomousLoop`` whose extractor returns *objective*."""
    from softae.core.autonomous_loop import AutonomousLoop
    from softae.core.electrode_allocator import ElectrodeAllocator
    from softae.optimizers import GridSearchOptimizer
    from softae.workflows.workflow_model import Workflow

    run_id = store.start_run("auto_test", "{}")
    calls: list[tuple[str, Any]] = []
    for name in ("record_doe_observation", "update_doe_objective"):
        real = getattr(store, name)

        def spy(doe_id, value, *a, _real=real, _name=name, **k):
            calls.append((_name, value))
            return _real(doe_id, value, *a, **k)

        monkeypatch.setattr(store, name, spy)
    optimizer = GridSearchOptimizer({"x": {"type": "float", "low": 0.0, "high": 1.0}},
                                    n_points=2)
    loop = AutonomousLoop(
        optimizer=optimizer, workflow_template=Workflow(name="empty_trial"),
        manager=manager, data_store=store, run_id=run_id,
        objective_extractor=lambda r: 1.0, auto_approve=True, batch_size=1,
        electrode_allocator=ElectrodeAllocator(capacity=2),
        placement_workflow_builder=lambda batch, chs: Workflow(name="empty_trial"),
        placement_objective_extractor=lambda *_a: objective,
        max_iterations=1, convergence_fn=lambda h: False)
    await loop.run()
    row, = store.query_doe_parameters(run_id=run_id)
    return calls, row


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["b_on", "a_aware"], ids=["regime_b", "route_a"])
async def test_close_well_b_observation_records_unrouted_then_tells_float(
        store, manager, monkeypatch, reports, key):
    """End to end through ``_close_well`` (§3.1(d), the right surface): the record lands
    in ``observation_json`` FIRST, then the float is told and becomes the objective.
    ``route_a`` is the operator's Q1 case (regime_aware alone)."""
    obs = sigma_observation(reports[key])
    assert obs.unrouted is not None and obs.admitted
    calls, row = await _close_through_loop(store, manager, monkeypatch, obs)
    assert [name for name, _ in calls] == ["record_doe_observation", "update_doe_objective"]
    assert calls[1][1] == obs.reported and type(calls[1][1]) is float
    assert row["objective_value"] == pytest.approx(obs.reported)
    stored = json.loads(row["observation_json"])
    assert dict(stored["unrouted"]).keys() == set(RECORD_KEYS)
    assert stored["unrouted"]["mode"] == dict(obs.unrouted)["mode"]


@pytest.mark.asyncio
@pytest.mark.parametrize("regime_b", [True, False], ids=["regime_b_on", "regime_b_off"])
async def test_run_autonomous_campaign_checkpoint_c_cell_rows_only_when_live_resume_warns(
        tmp_path: Path, monkeypatch, regime_b):
    """The two campaign call sites (keep-legacy spec §3), through the real entry point.

    ``_on_checkpoint`` passes ``c_cell_rows`` only while regime_b is live, so a
    regime_b-off checkpoint carries no key; and a resume after the recorded row was
    superseded emits ``resume_c_cell_changed`` naming both ids, and still resumes (Q9).
    """
    from softae.core.autonomous_wiring import composition_target_objective
    from softae.drivers.mock_factory import create_mock_manager

    monkeypatch.setattr(rr, "regime_settings", lambda config=None: rr.RegimeSettings(
        enabled=True, regime_b=regime_b))
    objective = composition_target_objective({"vol_p0": 22.0, "vol_p1": 12.0})

    def record_c_cell(board: int) -> int:
        return ds.record_cell_capacitance(
            board_id=board, group=(17, 24), c_cell_F=3.08e-10, spread=0.01,
            method="apparent_c_100_1000Hz_v1", source_measurement_ids=[101, 102],
            accepted_by="CO")

    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    ds = DataStore(tmp_path / "proj")
    try:
        launched_row = record_c_cell(ds.current_board_id())
        with monkeypatch.context() as m:              # park: keep the checkpoint
            m.setattr(ds, "clear_campaign_checkpoint", lambda *_a, **_k: None)
            await aw.run_autonomous_campaign(_spec(), manager=mgr, data_store=ds,
                                             objective_extractor=objective)
        payload = json.loads(ds.campaign_checkpoint("unrouted_golden")["spec_json"])
        board = str(ds.current_board_id())
        if regime_b:
            assert payload["c_cell_rows"] == {board: {"21": launched_row, "22": launched_row}}
        else:
            assert "c_cell_rows" not in payload

        superseding_row = record_c_cell(int(board))
        events: list[dict] = []
        result = await aw.run_autonomous_campaign(
            _spec(budget=3), manager=mgr, data_store=ds, objective_extractor=objective,
            on_event=events.append, resume=True)
    finally:
        ds.close()
        await mgr.disconnect_all()

    changed = [e for e in events if e["type"] == "resume_c_cell_changed"]
    assert any(e["type"] == "resumed" for e in events) and result.n_trials == 3
    if not regime_b:
        assert changed == []
        return
    assert len(changed) == 1
    detail = changed[0]["detail"]
    assert f"#{launched_row} at launch" in detail and f"#{superseding_row} now" in detail
    assert f"board {board} ch21" in detail and f"board {board} ch22" in detail


#: Every ``doe_parameters`` column the told path writes or the record could disturb.
OBJECTIVE_COLUMNS = ("objective_value", "objective_reported", "objective_kind",
                     "objective_lower", "outcome", "failure_reason")


@pytest.mark.asyncio
async def test_close_well_unrouted_admitted_value_records_calibration_then_tells_same_float(
        store, manager, monkeypatch, reports):
    """Spec §5.2 (i) end to end through ``_close_well``: the extractor's observation (no
    route) lands in ``observation_json`` with its calibration FIRST, then the loop tells
    exactly the float HEAD's extractor returned — every objective column identical to
    that float's own closing (the control run below)."""
    r = reports["b_on"]
    bare = dataclasses.replace(r, sigma=dataclasses.replace(r.sigma, unrouted=None))
    obs = _extract(monkeypatch, bare)
    assert obs.unrouted is None and obs.calibration is not None
    calls, row = await _close_through_loop(store, manager, monkeypatch, obs)
    assert [name for name, _ in calls] == ["record_doe_observation", "update_doe_objective"]
    assert calls[1][1] == r.sigma.value and type(calls[1][1]) is float
    stored = json.loads(row["observation_json"])
    assert list(stored)[-2:] == ["calibration", "bound_provenance"]
    assert stored["calibration"] == dict(obs.calibration)
    _, head = await _close_through_loop(store, manager, monkeypatch, r.sigma.value)
    assert head["observation_json"] is None                     # the control is HEAD's path
    assert {c: row[c] for c in OBJECTIVE_COLUMNS} == {c: head[c] for c in OBJECTIVE_COLUMNS}


@pytest.mark.asyncio
async def test_close_well_bare_float_no_observation_json(store, manager, monkeypatch):
    """Positive control: HEAD's float path writes no ``observation_json``."""
    calls, row = await _close_through_loop(store, manager, monkeypatch, 2.5e-5)
    assert [name for name, _ in calls] == ["update_doe_objective"]
    assert row["observation_json"] is None and row["objective_value"] == 2.5e-5


# ── The unmeasured-well record (`unmeasured_well_record_spec.md`) ────────────────────


async def _fail_through_loop(store, manager, monkeypatch, objective):
    """One placed well whose extractor returns *objective*, parking on its first failure.

    Returns the store calls, the DOE row, the loop and its ``on_trial_unmeasured``
    payloads, so the observation arm can be held against the ``None`` arm field by field.
    """
    from softae.core.autonomous_loop import AutonomousLoop
    from softae.core.electrode_allocator import ElectrodeAllocator
    from softae.optimizers import GridSearchOptimizer
    from softae.workflows.workflow_model import Workflow

    run_id = store.start_run("auto_test", "{}")
    calls: list[tuple[str, Any]] = []
    for name in ("record_doe_observation", "update_doe_objective"):
        real = getattr(store, name)

        def spy(doe_id, value, *a, _real=real, _name=name, **k):
            calls.append((_name, value))
            return _real(doe_id, value, *a, **k)

        monkeypatch.setattr(store, name, spy)
    optimizer = GridSearchOptimizer({"x": {"type": "float", "low": 0.0, "high": 1.0}},
                                    n_points=2)
    loop = AutonomousLoop(
        optimizer=optimizer, workflow_template=Workflow(name="empty_trial"),
        manager=manager, data_store=store, run_id=run_id,
        objective_extractor=lambda r: 1.0, auto_approve=True, batch_size=1,
        electrode_allocator=ElectrodeAllocator(capacity=2),
        placement_workflow_builder=lambda batch, chs: Workflow(name="empty_trial"),
        placement_objective_extractor=lambda *_a: objective,
        max_iterations=1, convergence_fn=lambda h: False, park_after_failed_trials=1)
    payloads: list[dict] = []
    loop.on_trial_unmeasured = payloads.append
    await loop.run()
    row, = store.query_doe_parameters(run_id=run_id)
    return calls, row, loop, payloads


def _bad_data_report(reports):
    """The B film's report relabelled bad-data U: neither admitted nor classified."""
    r = reports["b_off"]
    return dataclasses.replace(r, sigma=dataclasses.replace(
        r.sigma, regime="U", regime_reason="incoherent"))


def _thickness_missing(monkeypatch, reports):
    """A classified, measured spectrum (B, withheld value) analysed with no thickness."""
    monkeypatch.setattr(aw, "_spectrum_report_from_raw", lambda *a, **k: reports["b_off"])
    return aw._sigma_from_eis_raw(object(), channel=15, thickness_um=None)


def test_sigma_from_eis_raw_bad_data_returns_unmeasured_observation_with_calibration(
        monkeypatch, reports):
    """Design 1: a report exists and its observation does not count as measured — it
    comes back whole (was ``None``), calibration and provenance included."""
    report = _bad_data_report(reports)
    out = _extract(monkeypatch, report)
    assert isinstance(out, SigmaObservation)
    assert out == sigma_observation(report)
    assert out.counts_as_measured is False and out.admitted is False
    assert out.calibration is not None and out.calibration == sigma_observation(
        report).calibration


def test_sigma_from_eis_raw_no_thickness_returns_unmeasured_never_classified(
        monkeypatch, reports):
    """Design 2: the measured spectrum it would have been comes back unclassified,
    unadmitted and kind-less, its basis naming the missing thickness."""
    assert sigma_observation(reports["b_off"]).counts_as_measured     # premise
    out = _thickness_missing(monkeypatch, reports)
    assert out.basis == aw.THICKNESS_MISSING
    assert (out.kind, out.reported, out.admitted, out.classified) == (
        None, None, False, False)
    assert out.counts_as_measured is False and aw._told_sigma(out) is None
    assert out.calibration == sigma_observation(reports["b_off"]).calibration


def _pin_palmsens_sdk(monkeypatch, *, loaded: bool) -> None:
    """Pin whether ``import palmsens.mscript`` resolves — restored on teardown.

    It decides which branch ``EISResult.from_raw`` takes for a list that is not the mock's
    arrays: the SDK's ``get_values_by_column``, or the ``ImportError`` fallback. A live rig
    process always has it loaded — ``AsyncESPico.connect`` and ``sendscript_getdata`` both
    import it before any spectrum exists. Left unpinned, the answer was whatever an earlier
    test left behind: ``test_quality_gate.py``'s ``palmsens_on_path`` once restored
    ``sys.path`` but left ``palmsens.mscript`` in ``sys.modules``. Pinning keeps both
    states exercised whatever ran first.
    """
    import sys

    if loaded:
        from softae.drivers import palmsens as sdk
        from softae.drivers.palmsens import mscript

        monkeypatch.setitem(sys.modules, "palmsens", sdk)
        monkeypatch.setitem(sys.modules, "palmsens.mscript", mscript)
    else:                                    # a None entry makes the import raise
        monkeypatch.setitem(sys.modules, "palmsens", None)
        monkeypatch.setitem(sys.modules, "palmsens.mscript", None)


@pytest.mark.parametrize("sdk_loaded", [True, False], ids=["sdk", "no_sdk"])
@pytest.mark.parametrize("raw", [None, "unreadable"], ids=["none", "garbage"])
def test_sigma_from_eis_raw_no_report_returns_none(monkeypatch, raw, sdk_loaded):
    """Design 5: with no report there is no calibration to record — still ``None``,
    whether or not the SDK is loaded."""
    _pin_palmsens_sdk(monkeypatch, loaded=sdk_loaded)
    assert aw._spectrum_report_from_raw(raw, channel=15, thickness_um=150.0) is None
    assert aw._sigma_from_eis_raw(raw, channel=15, thickness_um=150.0) is None


def test_sigma_from_eis_raw_empty_driver_result_returns_unmeasured_observation(monkeypatch):
    """``[]`` is not a no-report path: it is what the real driver returns when the
    instrument sent zero data packages (``parse_result_lines`` with nothing to parse), and
    in that process the SDK is loaded. The engine reports ``no_surviving_points``, so the
    well comes back as a not-measured observation carrying its calibration (Design 1's
    shape), never told."""
    _pin_palmsens_sdk(monkeypatch, loaded=True)
    report = aw._spectrum_report_from_raw([], channel=15, thickness_um=150.0)
    assert report is not None and report.sigma.mode == "unavailable"     # premise
    out = aw._sigma_from_eis_raw([], channel=15, thickness_um=150.0)
    assert isinstance(out, SigmaObservation)
    assert out == sigma_observation(report)
    assert (out.kind, out.reported, out.admitted) == (None, None, False)
    assert out.counts_as_measured is False and aw._told_sigma(out) is None
    assert out.calibration is not None


def test_sigma_from_eis_raw_empty_driver_result_same_without_sdk(monkeypatch):
    """``EISResult.from_raw`` reads ``[]`` as an empty spectrum in both SDK states, so the
    observation does not depend on whether ``palmsens.mscript`` happens to be imported."""
    _pin_palmsens_sdk(monkeypatch, loaded=True)
    with_sdk = aw._sigma_from_eis_raw([], channel=15, thickness_um=150.0)
    assert isinstance(with_sdk, SigmaObservation)                       # premise
    _pin_palmsens_sdk(monkeypatch, loaded=False)
    assert aw._sigma_from_eis_raw([], channel=15, thickness_um=150.0) == with_sdk


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["bad_data", "thickness_missing"])
async def test_close_well_unmeasured_observation_records_calibration_counts_like_none(
        store, manager, monkeypatch, reports, shape):
    """End to end through ``_close_well``: the observation is recorded with its
    calibration and nothing else — no tell, no objective column — and the failure streak,
    the park and the payload's count fields are the ``None`` arm's exactly."""
    obs = (_extract(monkeypatch, _bad_data_report(reports)) if shape == "bad_data"
           else _thickness_missing(monkeypatch, reports))
    assert obs is not None and obs.counts_as_measured is False
    calls, row, loop, payloads = await _fail_through_loop(store, manager, monkeypatch, obs)
    head_calls, head_row, head_loop, head_payloads = await _fail_through_loop(
        store, manager, monkeypatch, None)

    assert [name for name, _ in calls] == ["record_doe_observation"]    # recorded only
    assert head_calls == []                                             # HEAD: nothing
    stored = json.loads(row["observation_json"])
    assert stored["calibration"] == dict(obs.calibration)
    assert head_row["observation_json"] is None
    assert {c: row[c] for c in OBJECTIVE_COLUMNS} == {
        c: head_row[c] for c in OBJECTIVE_COLUMNS}
    assert loop._consecutive_failures == head_loop._consecutive_failures == 1
    assert loop.park_reason == head_loop.park_reason is not None
    assert loop.state == head_loop.state
    assert loop._optimizer.history == head_loop._optimizer.history == []   # nothing told
    accepted = ("regime", "reason", "kind", "why")
    assert [{k: v for k, v in p.items() if k not in accepted} for p in payloads] == [
        {k: v for k, v in p.items() if k not in accepted} for p in head_payloads]
    assert payloads[0]["why"] == "observation does not count as measured"
    assert payloads[0]["regime"] == obs.regime
