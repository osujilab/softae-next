"""Floor and ceiling provenance, engine → ``record_fit`` → row, on real reports.

``docs/SubAgent docs/floor_provenance_persist_spec.md``. T11.43's floor columns were
tested only through a stand-in carrying a ``headroom`` no production report had, so every
production row stored NULL (``SUBAGENT_RULES`` §3.2, first face). Every test here builds
its report with ``analyze_spectrum`` on the committed ``mux16`` envelope (the past-ladder
one on that envelope with its resistor ladder cut short, since 2026-12-08) and reads the
row back, so the engine half and the store half cannot drift apart again.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.calibration import load_calibration
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.fixture import FixtureCorrection
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.observation import sigma_observation
from softae.analysis.eis.regime_route import RegimeSettings
from softae.analysis.eis.settings import EISSettings, GateSettings
from softae.core.data_store import DataStore
from tests.eis_synthetic import as_eis_result
from tests.test_eis_bound_floor_at_impedance import PAST_LADDER_FILM_OHM, _ladder_short_of

REPO_ROOT = Path(__file__).resolve().parents[1]
CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
GEOMETRY = {"L_cm": 0.2, "t_cm": 0.015, "w_cm": 0.2}
#: The P.18 gate columns: ``provenance=`` must leave them as the report-less call does.
GATE_COLUMNS = ("engine", "gate_verdict", "gate_log_json", "n_points_used",
                "n_points_dropped", "report_mode", "sigma_is_bound", "sigma_rel_unc",
                "sigma_S_per_cm")


@pytest.fixture(scope="module")
def env():
    cal = load_calibration("mux16", root=REPO_ROOT / "calibration" / "eis")
    assert cal is not None, "the committed mux16 calibration must travel with the code"
    return cal.envelope()


@pytest.fixture()
def store(tmp_path: Path):
    with DataStore(tmp_path / "floor_prov") as ds:
        yield ds, ds.start_run("floor_prov")


def _rc(R_ohm: float, corner_hz: float, f_lo: float = -1.0, f_hi: float = 4.0):
    """R ∥ C, its corner at *corner_hz*, swept 10^f_lo … 10^f_hi Hz."""
    freq = np.logspace(f_lo, f_hi, 41 if f_hi - f_lo == 5.0 else 31)
    C = 1.0 / (2.0 * np.pi * corner_hz * R_ohm)
    return freq, 1.0 / (1.0 / R_ohm + 1j * 2.0 * np.pi * freq * C)


def _analyse(freq, Z, env, *, regime: bool = False):
    return analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=regime))


def _row(store, analysed, **kwargs) -> dict:
    """``record_fit`` of *analysed*'s fit, with *kwargs* (``report=`` / ``provenance=`` /
    ``observation=``) exactly as a caller passes them; the row read back."""
    ds, run_id = store
    mid = ds.record_measurement(run_id, as_eis_result(np.logspace(0, 5, 11),
                                                      np.full(11, 1e3 + 0j)))
    ds.record_fit(mid, analysed.fit, **GEOMETRY, **kwargs)
    return ds.query_fits(measurement_id=mid)[0]


# ── The four route shapes ────────────────────────────────────────────────────────


def test_record_fit_real_report_fills_floor_columns_end_to_end(store, env):
    """A bound with a stated loss ceiling: the floor columns are filled from the deciding
    decision, the ceiling's basis/frequency/ε beside them, and its reason ``''``."""
    report = _analyse(*_rc(1.0e6, 1.0e3), env)
    s, h = report.sigma, report.headroom
    assert s.is_bound and s.upper_bound_basis == "loss_at_numerator", "premise"

    row = _row(store, report, provenance=report)

    assert row["floor_source"] == "sweep"
    assert row["tand_floor"] == h.floor_tand
    assert row["floor_row_ids"] == "[" + ", ".join(map(str, h.floor_row_ids)) + "]"
    assert (row["phase_noise_at_ohm"], row["floor_z_lookup_ohm"]) == (
        h.floor_z_anchor_ohm, h.z_lookup_ohm)
    assert row["floor_class_provisional"] == int(h.floor_class_provisional)
    assert (row["ceiling_basis"], row["ceiling_reason"]) == ("loss_at_numerator", "")
    assert row["ceiling_f_hz"] == s.upper_bound_f_hz
    # Recorded as the ceiling used it, not derived; the cross-check is that they agree.
    assert row["ceiling_eps_deg"] == pytest.approx(
        math.degrees(math.atan(row["tand_floor"])), rel=1e-12)
    # One ratio, two halves from one decision.
    assert row["phase_headroom"] == h.headroom


def test_record_fit_provenance_past_ladder_bound_stores_reason_and_lookup(store, env):
    """Ruling O3's ceiling-less bound: the reason and the impedance reach the row, and
    the floor columns say no floor applied — with ``floor_source`` set, so the NULL
    ``tand_floor`` reads "none applied here", not "not recorded".

    On the committed envelope with its ladder cut short of the film: since 2026-12-08
    the committed ladder reaches ``z_max``, so no survivor lies past it
    (``_ladder_short_of`` says why)."""
    report = _analyse(*_rc(PAST_LADDER_FILM_OHM, 30.0, -1.0, 2.0), _ladder_short_of(env))
    s = report.sigma
    assert s.mode == "bound_unqualified" and s.upper_bound_basis == "unavailable", "premise"

    row = _row(store, report, provenance=report)

    assert row["ceiling_reason"] == s.upper_bound_reason and "past the resistor ladder" \
        in row["ceiling_reason"]
    assert row["ceiling_basis"] == "unavailable"
    assert row["floor_z_lookup_ohm"] == pytest.approx(report.headroom.z_lookup_ohm)
    assert (row["tand_floor"], row["floor_row_ids"]) == (None, None)
    assert row["floor_source"] == "sweep"
    assert (row["ceiling_f_hz"], row["ceiling_eps_deg"]) == (None, None)


def test_record_fit_value_row_null_ceiling_numbers_recorded_floor_source(store, env):
    """A value states no ceiling: ``''`` basis and reason (checked, not a bound), NULL
    frequency and ε — and the floor it cleared is still recorded."""
    report = _analyse(*_rc(1.0e5, 1.0e3), env)
    assert report.sigma.mode == "value", "premise"

    row = _row(store, report, provenance=report)

    assert (row["ceiling_basis"], row["ceiling_reason"]) == ("", "")
    assert (row["ceiling_f_hz"], row["ceiling_eps_deg"]) == (None, None)
    assert row["floor_source"] == "sweep"
    assert row["tand_floor"] == report.headroom.floor_tand and row["floor_row_ids"]


def test_record_fit_regime_a_route_stores_plateau_decision_floor(store, env):
    """On a taken regime-A route the stored floor is the plateau decision's — the one the
    label and ``phase_headroom`` came from — not the sweep's."""
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn

    # The golden A whose plateau and sweep decisions differ in floor AND headroom on
    # this envelope (measured 2026-12-03), so either half stored wrong is visible.
    name, f, Z = golden.synthetic_corpus()[2]
    eis = syn.as_eis(f, Z)
    kwargs = dict(golden.golden_inputs(15), envelope=env)
    on = analyze_spectrum(eis, **kwargs, regime=RegimeSettings(enabled=True))
    off = analyze_spectrum(eis, **kwargs, regime=RegimeSettings(enabled=False))
    assert on.sigma.regime_active and name == "synth_A_compressed_2", "premise: A taken"

    row = _row(store, on, provenance=on)
    plateau, sweep = on.headroom, off.headroom

    assert row["floor_source"] == "regime_a_plateau"
    assert row["floor_z_lookup_ohm"] == plateau.z_lookup_ohm
    assert row["tand_floor"] == plateau.floor_tand
    assert row["phase_headroom"] == plateau.headroom == on.sigma.phase_headroom
    # The control: the sweep decision looked its floor up at another |Z|, found another
    # floor and divided another headroom, so storing it would have been visible here.
    assert sweep.z_lookup_ohm != plateau.z_lookup_ohm
    assert sweep.floor_tand != plateau.floor_tand and sweep.headroom != plateau.headroom


def test_record_fit_regime_b_route_stores_regime_b_source_no_floor(store, monkeypatch):
    """F3: a taken regime-B route's label is the two-feature fit's, which read no phase
    floor, so the row names the route and stores no floor — never the sweep's floor
    beside a label the sweep did not decide. ``[eis] regime_b`` is armed here only."""
    from softae.config import loader
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn
    from tests import eis_two_feature_synthetic as tf

    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    eis = syn.as_eis(*tf.spectrum(tf.TwoFeature(), seed=1))
    report = analyze_spectrum(eis, **golden.golden_inputs(15), cell_capacitance=tf.C_CELL,
                              regime=RegimeSettings(enabled=True, regime_b=True))
    assert report.sigma.regime_active and report.sigma.R_basis == "regime_b_film_arc", \
        "premise: the B route is taken"

    row = _row(store, report, provenance=report)

    assert row["floor_source"] == "regime_b"
    assert (row["tand_floor"], row["floor_z_lookup_ohm"], row["phase_noise_at_ohm"],
            row["floor_row_ids"], row["floor_class_provisional"]) == (None,) * 5


def test_record_fit_regime_b_route_phase_headroom_stored_null_report_keeps_it(
    store, monkeypatch
):
    """Operator ruling 2026-12-04: the whole-sweep headroom the B report still carries is
    stored NULL beside the empty floor, by either argument — and only the column moves:
    the in-memory report keeps its number."""
    from softae.config import loader
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn
    from tests import eis_two_feature_synthetic as tf

    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    eis = syn.as_eis(*tf.spectrum(tf.TwoFeature(), seed=1))
    report = analyze_spectrum(eis, **golden.golden_inputs(15), cell_capacitance=tf.C_CELL,
                              regime=RegimeSettings(enabled=True, regime_b=True))
    headroom = report.sigma.phase_headroom
    assert report.headroom_source == "regime_b" and math.isfinite(headroom), \
        "premise: a taken B route still carries the sweep's headroom"

    for kwargs in ({"provenance": report}, {"report": report}):
        assert _row(store, report, **kwargs)["phase_headroom"] is None, kwargs
    assert report.sigma.phase_headroom == headroom


def test_record_fit_gated_no_cell_floor_source_none_every_route(store, env):
    """No ``cell`` (the Manual tab): the decision is ``mode='unavailable'`` with no floor
    number, so the row and ``observation_json`` say ``'none'`` — never ``'sweep'`` beside
    NULL floor columns, which is how a floor checked and absent is spelled."""
    import json

    freq, Z = _rc(1.0e5, 1.0e3)
    report = analyze_spectrum(
        as_eis_result(freq, Z), cell=None, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    h = report.headroom
    assert (h.mode, report.headroom_source) == ("unavailable", "sweep"), "premise"
    assert not any(math.isfinite(x) for x in (h.floor_tand, h.z_lookup_ohm,
                                              h.floor_z_anchor_ohm)), "premise"

    floor_cols = ("tand_floor", "floor_z_lookup_ohm", "phase_noise_at_ohm",
                  "floor_row_ids", "floor_class_provisional")
    for kwargs in ({"report": report}, {"provenance": report}):
        row = _row(store, report, **kwargs)
        assert row["floor_source"] == "none", kwargs
        assert tuple(row[c] for c in floor_cols) == (None,) * 5, kwargs

    ds, run_id = store
    doe_id = ds.record_doe_parameter(run_id, 1, 0, {"x": 1.0})
    ds.record_doe_observation(doe_id, sigma_observation(report))
    (doe,) = [r for r in ds.query_doe_parameters(run_id=run_id) if r["doe_id"] == doe_id]
    assert json.loads(doe["observation_json"])["bound_provenance"]["floor_source"] == "none"


def test_record_fit_legacy_report_floor_source_none(store):
    freq, Z = _rc(1.0e5, 1.0e3)
    report = analyze_spectrum(as_eis_result(freq, Z), cell=CELL, engine="legacy")

    row = _row(store, report, report=report)

    assert row["floor_source"] == "none"
    assert (row["tand_floor"], row["floor_z_lookup_ohm"], row["floor_row_ids"]) == (
        None, None, None)


# ── The router's shape: provenance= never moves a gate column (P.18) ──────────────


def test_record_fit_provenance_real_bound_report_gate_columns_unchanged(store, env):
    report = _analyse(*_rc(1.3e8, 30.0, -1.0, 2.0), env)
    observation = sigma_observation(report)

    plain = _row(store, report, observation=observation)
    annotated = _row(store, report, observation=observation, provenance=report)
    with_report = _row(store, report, report=report)

    assert {c: annotated[c] for c in GATE_COLUMNS} == {c: plain[c] for c in GATE_COLUMNS}
    assert plain["floor_source"] is None and annotated["floor_source"] == "sweep"
    # POSITIVE CONTROL: report= does move them on this bound, so the equality above
    # is a real guard rather than two default rows agreeing.
    assert with_report["sigma_is_bound"] == 1 and plain["sigma_is_bound"] == 0
    # The same reading whichever route it arrived by.
    assert {c: with_report[c] for c in ("floor_source", "ceiling_reason")} == {
        c: annotated[c] for c in ("floor_source", "ceiling_reason")}
