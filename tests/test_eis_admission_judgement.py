"""Admission wave item 2: a bad-data U spectrum is NOT JUDGED — no value, no bound.

``docs/SubAgent docs/eis_value_admission_wave_spec.md`` §3 (rulings 3 and 4). Not judged
⇔ ``label == U`` and ``reason ∉ observation.U_SHAPE_REASONS``, unknown tokens included.
Decided before any label is attempted; the fit still runs and is kept as evidence. The
store and observation halves are Lane C's (``test_admission_wave_persist.py``,
``test_eis_observation.py``); these are the engine's.

The engine runs under an envelope whose floor states a value for the fixtures, so the
not-judged assertions are not satisfied vacuously by a spectrum that was a bound anyway.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from softae.analysis.eis import admission
from softae.analysis.eis import engine as engine_mod
from softae.analysis.eis.admission import JUDGED, UNSCREENED
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.fixture import FixtureCorrection
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.observation import U_SHAPE_REASONS, sigma_observation
from softae.analysis.eis.policy import Verdict
from softae.analysis.eis.regime import U, classify_regime
from softae.analysis.eis.regime_route import RegimeSettings
from softae.analysis.eis.report import NOT_JUDGED, SigmaReport
from softae.analysis.eis.settings import EISSettings, GateSettings
from tests.eis_synthetic import as_eis_result
from tests.support.admission_wave_spectra import CASES, NOT_JUDGED_IDS

VALUE_ENV = InstrumentEnvelope(phase_noise_deg=1e-3, phase_noise_valid_decades=20.0)
CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
#: A judged value the examination and the classifier agree on (film arc, regime B).
JUDGED_ID = 4353


def _run(mid: int, *, gates: bool = False, regime: bool = False):
    c = CASES[mid]
    return analyze_spectrum(
        c.eis_result(), cell=c.cell(), envelope=VALUE_ENV, model_name=c.model,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=gates)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=regime))


def _relabel(monkeypatch, *, label: str, reason: str) -> None:
    """The real verdict for the spectrum, with its label and reason replaced."""
    real = engine_mod._classify_quietly

    def relabelled(eis_result, freq, Z_work):
        v = real(eis_result, freq, Z_work)
        return dataclasses.replace(v, label=label, reason=reason)

    monkeypatch.setattr(engine_mod, "_classify_quietly", relabelled)


@pytest.mark.parametrize("mid", NOT_JUDGED_IDS)
def test_engine_bad_data_u_fixture_mode_not_judged(mid):
    s = _run(mid).sigma

    assert (s.regime, s.regime_reason) == (U, CASES[mid].regime_reason), "premise: bad-data U"
    assert s.mode == NOT_JUDGED
    assert (s.judgement, s.judgement_reason) == (NOT_JUDGED, CASES[mid].regime_reason)


@pytest.mark.parametrize("regime", [False, True], ids=["regime_off", "regime_on"])
def test_engine_not_judged_states_no_value_and_no_bound(regime):
    r = _run(455, regime=regime)
    s = r.sigma

    assert s.mode == NOT_JUDGED and s.regime_aware is regime
    assert not s.is_value and not s.is_bound
    assert math.isnan(s.value) and math.isnan(s.upper_bound)
    assert r.headroom is None and r.headroom_source == ""
    assert s.conductance_check == admission.NOT_APPLICABLE
    assert s.as_text() == "σ not judged — incoherent (regime U)"
    assert f"not_judged: {s.judgement_reason}" in r.quality.issues
    assert "resolution-limited — σ reported as an upper bound" not in r.quality.issues
    obs = sigma_observation(r)
    assert obs.kind is None and not obs.admitted and not obs.classified


def test_engine_not_judged_fit_still_recorded():
    """The fit runs and its resistance is evidence (§3.3): the settle path reads fits."""
    r = _run(707)
    s, fit = r.sigma, r.fit

    assert s.mode == NOT_JUDGED
    assert fit is not None and fit.success
    assert s.R_reported_ohm > 0 and s.R_basis
    assert s.fit_implied_sigma == pytest.approx(CASES[707].cell().sigma(s.R_reported_ohm))
    assert s.K_per_cm == pytest.approx(CASES[707].cell().K_per_cm)
    assert s.cross_check_pct == pytest.approx(
        abs(s.model_free_R_ohm - s.R_reported_ohm) / s.R_reported_ohm * 100.0)
    assert math.isnan(s.rel_uncertainty), "the uncertainty of a value, and none is stated"


#: Golden-corpus rows that are bad-data U (``tests/data/`` is gitignored: skip if absent).
GOLDEN_NOT_JUDGED = ("aug_20260825T154521Z_ch7_T40_RH0", "empty_well_20260930T165408Z_ch17",
                     "jagged_20260820T142833Z_ch25")


def _undetermined_bad_data_u():
    """A capacitor under heavy multiplicative noise (synthetic, seed fixed): bad-data U,
    and its fit's SE ≥ |R| — so refusal (b) fires and the path below is exercised."""
    f = np.logspace(0, 5, 31)
    rng = np.random.default_rng(0)
    Z = (1.0 / (1j * 2 * np.pi * f * 1e-10) * np.exp(rng.standard_normal(f.size))
         * np.exp(0.3j * rng.standard_normal(f.size)))
    return as_eis_result(f, Z)


def _fit_as_settle_reads_it(report) -> tuple:
    """What the campaign's settle path reads off a report's FIT (``autonomous_wiring``:
    ``_report_sigma`` → ``fit.success``, ``fit.R1``; ``_report_r1`` → ``fit.R1``;
    ``_report_arc_state`` → ``fit.arc_closure.state``; ``_report_n_points_dropped`` →
    ``fit.n_points_dropped``), plus the rest of the fit refusal (b) writes."""
    from softae.core.autonomous_wiring import (
        _report_arc_state,
        _report_n_points_dropped,
        _report_r1,
        _report_sigma,
    )

    fit = report.fit
    return (repr(_report_sigma(report)), repr(_report_r1(report)), _report_arc_state(report),
            _report_n_points_dropped(report), fit.success, repr(fit.R1), repr(fit.R0),
            fit.error_msg)


def _case_run(case):
    if isinstance(case, int):
        return _run(case)
    if case == "synthetic":
        return analyze_spectrum(
            _undetermined_bad_data_u(), cell=CELL, envelope=VALUE_ENV,
            settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
            correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    from tests import eis_regime_golden as golden

    if not golden.DATA.exists():
        pytest.skip(f"golden corpus absent: {golden.DATA} (tests/data/ is gitignored)")
    (eis, ch), = [(e, c) for name, e, c in golden.corpus() if name == case]
    return golden.run_one(eis, ch, regime=RegimeSettings(enabled=False))


@pytest.mark.parametrize("case", [*NOT_JUDGED_IDS, *GOLDEN_NOT_JUDGED, "synthetic"])
def test_engine_not_judged_fit_identical_to_judged_path(monkeypatch, case):
    """Item 2 changes the CLAIM only: the fit leaving the engine — what the settle path
    reads — is the one the judged path produces, refusal (b)'s demotion included."""
    from softae.config import loader

    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    not_judged = _case_run(case)
    monkeypatch.setattr(admission, "is_not_judged", lambda _v: False)
    judged = _case_run(case)

    assert not_judged.sigma.mode == NOT_JUDGED, "premise: the not-judged branch ran"
    assert judged.sigma.mode != NOT_JUDGED, "premise: the judged branch ran"
    assert _fit_as_settle_reads_it(not_judged) == _fit_as_settle_reads_it(judged)
    if case == "synthetic":
        assert "its own standard error" in (not_judged.fit.error_msg or ""), (
            "premise: refusal (b) fired on SE ≥ |R|")
        assert math.isnan(not_judged.fit.R1) and not not_judged.fit.success
        s = not_judged.sigma
        assert math.isnan(s.R_reported_ohm) and math.isnan(s.fit_implied_sigma), (
            "(b) removed the number, so the evidence fields carry none")


def test_engine_unknown_u_reason_not_judged_fail_safe(monkeypatch):
    _relabel(monkeypatch, label=U, reason="a_reason_nobody_has_named_yet")
    s = _run(JUDGED_ID).sigma

    assert s.mode == NOT_JUDGED
    assert s.judgement_reason == "a_reason_nobody_has_named_yet"


@pytest.mark.parametrize("reason", U_SHAPE_REASONS)
def test_engine_shape_u_reason_judged(monkeypatch, reason):
    """A shape U is a measurement whose shape is unrecognised, and is judged as before."""
    _relabel(monkeypatch, label=U, reason=reason)
    s = _run(JUDGED_ID).sigma

    assert s.mode == "value", "the label the floor decides, unchanged"
    assert (s.judgement, s.judgement_reason) == (JUDGED, "")


def test_engine_classifier_failure_judgement_unscreened(monkeypatch):
    baseline = _run(JUDGED_ID).sigma
    monkeypatch.setattr(engine_mod, "_classify_quietly", lambda *_a: None)
    s = _run(JUDGED_ID).sigma

    assert baseline.judgement == JUDGED, "premise: classified, it is judged"
    assert (s.judgement, s.judgement_reason) == (UNSCREENED, "")
    assert s.mode == baseline.mode == "value"
    assert s.value == baseline.value


def test_engine_reject_path_records_judgement():
    """The refusal before the fit is a gated path too: judgement is recorded on it."""
    f = np.logspace(1, 4, 6)
    Z = 1e5 + 1.0 / (1j * 2 * np.pi * f * 1e-9)
    r = analyze_spectrum(
        as_eis_result(f, Z), cell=None, envelope=VALUE_ENV,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=True)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))

    expected = classify_regime(f, Z)

    assert r.fit is None and r.quality.verdict is Verdict.REJECT, "premise: refused unfitted"
    assert expected.label == U and expected.reason not in U_SHAPE_REASONS, "premise: bad data"
    assert r.sigma.mode == "unavailable", "the refusal's statement is unchanged"
    assert (r.sigma.judgement, r.sigma.judgement_reason) == (NOT_JUDGED, expected.reason)
    assert r.sigma.conductance_check == admission.NOT_APPLICABLE


def test_sigma_report_as_text_not_judged_names_reason():
    s = SigmaReport(mode=NOT_JUDGED, regime=U, regime_reason="too_many_nonphysical",
                    judgement=NOT_JUDGED, judgement_reason="too_many_nonphysical")

    assert s.as_text() == "σ not judged — too_many_nonphysical (regime U)"
