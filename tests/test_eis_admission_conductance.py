"""Admission wave item 1, RECORD-ONLY: the lowest-frequency conductance check.

``docs/SubAgent docs/eis_value_admission_wave_spec.md`` §2 as amended by §10–§12. A stated
value whose fitted chain conductance exceeds 2× the median ``Re Y`` of the three
lowest-frequency points is recorded ``would_refuse`` and still stated: nothing the
engine claims may move. The engine tests feed the corrected fixture arrays with the
correction off, under an envelope whose floor is small enough that the label states a
value — all thirteen fixtures are bounds under the committed ``raw`` floor (§11), so
without it every assertion below would read ``not_applicable`` and pass vacuously.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from softae.analysis.eis import admission
from softae.analysis.eis import engine as engine_mod
from softae.analysis.eis.admission import (
    CONDUCTANCE_MARGIN,
    PASSED,
    UNCHECKED,
    WOULD_REFUSE,
    conductance_verdict,
    lowest_f_conductance,
)
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.fixture import FixtureCorrection
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.observation import sigma_observation
from softae.analysis.eis.regime_route import RegimeSettings
from softae.analysis.eis.settings import EISSettings, GateSettings
from tests.eis_synthetic import as_eis_result
from tests.support.admission_wave_spectra import CASES, KEEP_IDS, REFUSE_IDS

CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
#: A floor small enough that every fixture's label states a value (spec §11).
VALUE_ENV = InstrumentEnvelope(phase_noise_deg=1e-3, phase_noise_valid_decades=20.0)
#: A floor large enough that the label states a bound.
BOUND_ENV = InstrumentEnvelope(phase_noise_deg=20.0, phase_noise_valid_decades=20.0)
CONDUCTANCE_FIELDS = ("conductance_check", "conductance_reason", "conductance_ratio",
                      "conductance_g_lo_S", "conductance_f_hz")


def _run(eis, cell, *, env=VALUE_ENV, regime=False, model="simpleSalt"):
    return analyze_spectrum(
        eis, cell=cell, envelope=env, model_name=model,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=regime))


def _case(mid: int, **kw):
    c = CASES[mid]
    return _run(c.eis_result(), c.cell(), model=c.model, **kw)


def _rc(R0: float, R1: float, fc: float, f=None) -> tuple:
    f = np.logspace(-1, 5, 49) if f is None else f
    C = 1.0 / (2.0 * np.pi * fc * R1)
    return f, R0 + 1.0 / (1.0 / R1 + 1j * 2.0 * np.pi * f * C)


def _blocking_a():
    """``R_s + (R_b‖C) + CPE spike``: a regime-A ``arc_then_cpe`` spectrum (synthetic)."""
    from tests import eis_regime_golden as golden

    name, f, Z = golden.synthetic_corpus()[0]
    assert name == "synth_A_inband_0"
    return f, Z


# ── The statistic ───────────────────────────────────────────────────────────


def test_lowest_f_conductance_three_lowest_points_returns_median_real_admittance():
    f = np.array([1.0, 2.0, 4.0, 100.0, 1000.0])
    Y = np.array([3e-6, 1e-6, 2e-6, 9e-3, 9e-2]) + 1e-7j
    lo = lowest_f_conductance(f, 1.0 / Y)

    assert lo.reason == ""
    assert lo.g_lo_S == pytest.approx(2e-6) and lo.f_hz == 4.0


def test_lowest_f_conductance_unsorted_frequencies_sorts_ascending_first():
    f = np.array([1000.0, 4.0, 100.0, 1.0, 2.0])
    Y = np.array([9e-2, 2e-6, 9e-3, 3e-6, 1e-6]) + 1e-7j
    lo = lowest_f_conductance(f, 1.0 / Y)

    assert (lo.g_lo_S, lo.f_hz) == (pytest.approx(2e-6), 4.0)


def test_lowest_f_conductance_fewer_than_three_finite_returns_unchecked():
    f = np.array([1.0, 2.0, 4.0])
    Z = np.array([1e5 - 1e4j, complex(math.nan, math.nan), 1e5 - 1e4j])
    assert lowest_f_conductance(f, Z).reason == admission.TOO_FEW_FINITE


def test_lowest_f_conductance_nonpositive_median_returns_unchecked():
    """Negative Re Y is KEPT in the window, so the median here is negative."""
    f = np.array([1.0, 2.0, 4.0, 100.0])
    Y = np.array([-2e-6, -1e-6, 3e-6, 1e-3]) + 1e-7j
    lo = lowest_f_conductance(f, 1.0 / Y)

    assert lo.reason == admission.NONPOSITIVE and lo.g_lo_S == pytest.approx(-1e-6)


def test_lowest_f_conductance_capacitive_window_returns_unchecked():
    f = np.array([1.0, 2.0, 4.0])
    Y = 1e-8 + 1j * 2.0 * np.pi * f * 1e-6          # |phase| > 89.9°
    lo = lowest_f_conductance(f, 1.0 / Y)

    assert lo.reason == admission.CAPACITIVE
    assert lo.g_lo_S == pytest.approx(1e-8), "the number is still recorded"


def test_conductance_verdict_ratio_at_margin_passes():
    assert conductance_verdict(CONDUCTANCE_MARGIN) == PASSED


def test_conductance_verdict_ratio_above_margin_would_refuse():
    assert conductance_verdict(math.nextafter(CONDUCTANCE_MARGIN, 3.0)) == WOULD_REFUSE


# ── The engine records, and states exactly what it stated before ────────────


@pytest.mark.parametrize("mid", REFUSE_IDS)
def test_engine_hf_feature_fixture_records_would_refuse_and_stays_value(mid):
    """Record-only (§12): the REFUSE ids record ``would_refuse`` and still state a value."""
    s = _case(mid).sigma

    assert s.mode == "value", "premise: the label states a value"
    assert s.conductance_check == WOULD_REFUSE
    assert s.conductance_ratio == pytest.approx(CASES[mid].expected_ratio, rel=1e-6)
    assert math.isfinite(s.value)


@pytest.mark.parametrize("mid", KEEP_IDS)
def test_engine_film_arc_fixture_stays_value(mid):
    s = _case(mid).sigma

    assert s.mode == "value" and s.conductance_check == PASSED
    assert s.conductance_ratio == pytest.approx(CASES[mid].expected_ratio, rel=1e-6)


def test_engine_capacitive_window_fixture_2010_unchecked():
    """Erratum §11: 2010's window median |phase| is 87.7°, past the 80° guard."""
    s = _case(2010).sigma

    assert s.mode == "value"
    assert (s.conductance_check, s.conductance_reason) == (UNCHECKED, admission.CAPACITIVE)


def test_engine_split_basis_judged_on_chain_not_reported_r():
    """``split_bulk`` reports R1 alone; Re Y sees R0+R1. Synthetic: no real split fixture.

    R0 = 3·R1, so judged on the reported R1 the ratio would be ≈ 4 (would_refuse); on
    the chain it is ≈ 1.
    """
    r = _run(as_eis_result(*_rc(3e5, 1e5, 1000.0)), CELL)
    s, fit = r.sigma, r.fit
    reported_ratio = (1.0 / s.R_reported_ohm) / s.conductance_g_lo_S

    assert s.mode == "value" and s.R_basis == "split_bulk", "premise: a split value"
    assert reported_ratio > CONDUCTANCE_MARGIN, "premise: the basis would refuse"
    assert s.conductance_check == PASSED
    assert s.conductance_ratio == pytest.approx(
        (1.0 / (fit.R0 + fit.R1)) / s.conductance_g_lo_S, rel=1e-12)


def test_engine_route_a_foot_window_recorded_unchecked():
    """Ruling §10 Q1: a route-A value is recorded ``unchecked`` with its foot-window ratio."""
    f, Z = _blocking_a()
    r = _run(as_eis_result(f, Z), CELL, regime=True)
    s = r.sigma

    assert s.regime_active and s.mode == "value", "premise: route A states a value"
    assert (s.conductance_check, s.conductance_reason) == (
        UNCHECKED, admission.ROUTE_A_UNVALIDATED)
    assert s.conductance_ratio is not None and s.conductance_ratio < CONDUCTANCE_MARGIN
    assert s.conductance_f_hz > float(np.min(f)), "the window is the foot's, not the sweep's"


def test_engine_sweep_blocking_spike_ratio_recorded():
    """The false-refusal shape §1 predicts, documented: the SAME blocking spectrum on the
    sweep path reads the CPE spike's tiny Re Y and would refuse a sound film value."""
    f, Z = _blocking_a()
    s = _run(as_eis_result(f, Z), CELL, regime=False).sigma

    assert s.mode == "value" and not s.regime_active
    assert s.conductance_check == WOULD_REFUSE
    assert s.conductance_f_hz == pytest.approx(float(np.sort(f)[1]))


def test_engine_route_a_unrouted_shadow_records_sweep_check():
    """The shadow is the sweep's claim, so it carries the flag-off report's record."""
    f, Z = _blocking_a()
    on = _run(as_eis_result(f, Z), CELL, regime=True).sigma
    off = _run(as_eis_result(f, Z), CELL, regime=False).sigma

    assert on.regime_active and on.unrouted is not None, "premise: route A taken"
    assert [getattr(on.unrouted, n) for n in CONDUCTANCE_FIELDS] == [
        getattr(off, n) for n in CONDUCTANCE_FIELDS]
    assert on.unrouted.conductance_check == WOULD_REFUSE


def test_engine_bound_spectrum_conductance_not_applicable():
    s = _case(3805, env=BOUND_ENV).sigma

    assert s.is_bound
    assert s.conductance_check == admission.NOT_APPLICABLE
    assert (s.conductance_ratio, s.conductance_g_lo_S, s.conductance_f_hz) == (None,) * 3


def _without_check(monkeypatch, run):
    monkeypatch.setattr(engine_mod, "apply_conductance_check", lambda sigma, **_: sigma)
    try:
        return run()
    finally:
        monkeypatch.undo()


def _claims(report) -> tuple:
    """Everything the engine CLAIMS, with the record-only fields reset to their defaults.
    ``repr`` because the reports carry NaN, which ``==`` never matches."""
    blank = {f.name: f.default for f in dataclasses.fields(report.sigma)
             if f.name in CONDUCTANCE_FIELDS}
    s = report.sigma
    if s.unrouted is not None:          # a taken route's shadow carries the record too
        s = dataclasses.replace(s, unrouted=dataclasses.replace(s.unrouted, **blank))
    s = dataclasses.replace(s, **blank)
    obs = sigma_observation(report)
    # The observation's provenance legitimately RECORDS the check; everything else is a claim.
    obs = dataclasses.replace(obs, provenance=tuple(
        (k, v) for k, v in (obs.provenance or ()) if k not in CONDUCTANCE_FIELDS))
    return (repr(s), s.as_text(), report.quality.verdict, tuple(report.quality.issues),
            repr(report.headroom), report.headroom_source, repr(obs))


@pytest.mark.parametrize("label, run", [
    ("would_refuse", lambda: _case(3805)),
    ("passed", lambda: _case(4353)),
    ("unchecked", lambda: _case(2010)),
    ("route_a", lambda: _run(as_eis_result(*_blocking_a()), CELL, regime=True)),
])
def test_engine_conductance_check_changes_no_claim(monkeypatch, label, run):
    with_check = run()
    without = _without_check(monkeypatch, run)

    assert with_check.sigma.conductance_check != "", "premise: the check ran"
    assert without.sigma.conductance_check == "", "premise: the no-op replaced it"
    assert _claims(with_check) == _claims(without), label


def test_engine_conductance_check_exception_recorded_unchecked(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("injected")

    def run():
        return _case(3805)

    clean = _without_check(monkeypatch, run)
    monkeypatch.setattr(admission, "_check_for", boom)
    failed = run()

    assert (failed.sigma.conductance_check, failed.sigma.conductance_reason) == (
        UNCHECKED, "error:RuntimeError")
    assert failed.sigma.conductance_ratio is None
    assert _claims(failed) == _claims(clean)
