"""Tests for `SpectrumReport.gate_summary` (report.py) — the Analysis-tab-independent
surface of the Gate column.

`_gate_item` (tab_analysis.py) was fixed first ([p136] section 3) to name a failed
`flag`-severity gate instead of letting it fall through to a bare "pass". That mail
post's own "found, not fixed" note flagged the identical defect here, six lines away in
`gate_summary`, which the docstring says is adopted by `_gate_item` "token-for-token so
the two surfaces cannot disagree" — a claim that was false for exactly this branch until
now.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.admittance import par_capacitance_estimate
from softae.analysis.eis.engine import (
    CEILING_BELOW_FIT,
    CEILING_UNSTATED,
    _note_sigma_ceiling,
    _sigma_from_R,
)
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.gates import FLAG, GateResult
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.policy import reduce_gates
from softae.analysis.eis.report import (
    CEILING_TEXT,
    HeadroomDecision,
    SigmaCeiling,
    SigmaReport,
    SpectrumReport,
    sigma_loss_ceiling,
)

_MASK_OK = np.ones(5, dtype=bool)

#: Same geometry ``tests/test_eis_engine.py`` uses, so the two files' numbers compare.
_CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                     thickness_method="predicted")


def _flag_entry(passed: bool, name: str = "arc_closure") -> dict:
    """A `flag`-severity gate log entry in the real `GateResult.as_log_entry()` shape.

    `passed=False` is `gate_arc_closure` on an OPEN arc: it ran (`checked=True`),
    found the arc did not close, and refuses nothing — no `n_dropped`, no rejection.
    That is the shape with no counter of its own, so it has to be named or it is
    invisible.
    """
    detail = "within tolerance" if passed else "apex not bracketed"
    return GateResult(name, FLAG, passed, detail, _MASK_OK).as_log_entry()


def test_gate_summary_failed_flag_renders_flagged_passed_flag_renders_pass():
    failed = SpectrumReport(engine="gated", gate_log=(_flag_entry(passed=False),))
    passed = SpectrumReport(engine="gated", gate_log=(_flag_entry(passed=True),))

    assert failed.gate_summary() == "arc_closure flagged"
    assert passed.gate_summary() == "pass"


class TestSigmaLossCeiling:
    """T11.34 - the ceiling is evaluated where the comparison was MADE.

    ``sigma_upper_bound`` computed ``K*eps*omega*C`` at ``omega = 2*pi*min(f)`` with
    ``C`` the top-decade median: a verbatim second copy of
    ``InstrumentEnvelope.sigma_min``, the detection FLOOR, taken at the frequency that
    makes a floor smallest and then rendered with a ``≲``. On the eleven bound
    spectra of ``rung3a_fake_cast`` it read ~3.9e-10 S/cm against a fit-implied
    3.1e-06...4.9e-05 - a ceiling three to five decades *under* the point estimate it
    claimed to cap.

    The bound branch fires because ``tan d = G/(omega*C)`` fell under ``eps`` at ONE
    frequency, so the statement it licenses is ``G(omega*) <= eps*omega**C(omega*)`` at
    that omega - the headroom numerator's. Taking the most favourable omega is right
    for a floor and inverted for a ceiling (``SUBAGENT_RULES`` 3.3).
    """

    @staticmethod
    def _pure_capacitor(c_farad: float = 1.5e-9, n: int = 41):
        """``C_app = 1/(omega*|Z''|) = C`` at every frequency.

        A flat ``C_app`` is what makes the scaling test an exact-ratio assertion: the
        ceiling's only frequency dependence left is the explicit omega.
        """
        f = np.logspace(0, 5, n)
        Z = -1j / (2.0 * np.pi * f * c_farad)
        return f, Z

    @staticmethod
    def _envelope(**kw):
        return InstrumentEnvelope(**kw)

    #: A floor far from the default envelope's 0.149° headline, so a ceiling that read
    #: the envelope instead of the decision cannot agree with these tests by accident.
    FLOOR_DEG = 0.5

    @classmethod
    def _decision(cls, f_hz: float, *, headroom: float = 0.0,
                  eps_deg: float | None = None, **kw) -> HeadroomDecision:
        """A decision as ``decide_report_mode`` returns it: numerator, floor, provenance.

        ``headroom = 0`` is what a pure capacitor reads (``tan δ = 0``), so the ceiling
        reduces to ``K·tan ε·ω*·C`` on these spectra.
        """
        eps = cls.FLOOR_DEG if eps_deg is None else eps_deg
        base = dict(numerator_f_hz=f_hz, floor_eps_deg=eps,
                    floor_tand=math.tan(math.radians(eps)), floor_rows_used=2,
                    floor_row_ids=(3898, 4593), floor_z_anchor_ohm=99514.88,
                    z_lookup_ohm=4.3e4)
        base.update(kw)
        return HeadroomDecision("bound", False, headroom, **base)

    def test_sigma_loss_ceiling_at_numerator_frequency_scales_with_that_frequency(self):
        f, Z = self._pure_capacitor()
        env = self._envelope()

        lo = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL,
                                decision=self._decision(100.0))
        hi = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL,
                                decision=self._decision(1000.0))

        assert lo.basis == hi.basis == "loss_at_numerator"
        assert hi.value == pytest.approx(lo.value * 10.0, rel=1e-12)
        assert (lo.f_hz, hi.f_hz) == (100.0, 1000.0)

    def test_sigma_loss_ceiling_missing_numerator_frequency_returns_unavailable(self):
        """The positive control: it must NOT quietly fall back to ``min(f)``.

        The old expression is computed here and asserted finite, so a green result
        proves the branch *could* have produced a number and declined to - rather than
        proving only that some unrelated guard returned NaN first
        (``SUBAGENT_RULES`` 3.1(a)).
        """
        f, Z = self._pure_capacitor()
        env = self._envelope()

        old = (env.eps_rad * 2.0 * np.pi * float(np.min(f))
               * par_capacitance_estimate(f, Z) * _CELL.K_per_cm)
        assert np.isfinite(old) and old > 0

        ceiling = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL,
                                     decision=self._decision(float("nan")))

        assert ceiling.basis == "unavailable"
        assert ceiling.reason == "no numerator frequency"
        assert np.isnan(ceiling.value)
        assert np.isnan(ceiling.f_hz)

    def test_sigma_loss_ceiling_unmeasured_epsilon_returns_magnitude_ceiling(self):
        f, Z = self._pure_capacitor()
        blind = self._envelope(phase_noise_measured=False,
                               phase_noise_deg=float("nan"))

        assert np.isnan(blind.eps_rad)  # the ONLY condition that may reach this basis

        ceiling = sigma_loss_ceiling(f, Z, envelope=blind, cell=_CELL,
                                     decision=self._decision(1000.0))

        assert ceiling.basis == "magnitude_ceiling"
        assert ceiling.value == pytest.approx(_CELL.K_per_cm / blind.z_max_ohm)
        assert np.isnan(ceiling.eps_rad)

    def test_sigma_loss_ceiling_measured_epsilon_without_capacitance_returns_unavailable(self):
        """A missing capacitance is an unknown, NOT the magnitude ceiling.

        The first revision of this function let this case fall out of the ``eps``
        block and into the ``K/Z_max`` return, so a spectrum that simply had no usable
        ``C_app`` came back labelled ``magnitude_ceiling`` — the one basis that means
        *checked, and this is a real ceiling on sigma*. That is ``SUBAGENT_RULES``
        3.1(a) exactly: an unknown spelled with the checked answer's token.

        The positive control is the same shape as the missing-frequency test: the
        ``K/Z_max`` number is computed here and asserted finite, so a green proves the
        function had that answer available and declined to give it.
        """
        f = np.logspace(0, 5, 41)
        purely_real = np.full(f.shape, 1.0e7 + 0j)  # Im Z == 0 => C_app undefined
        env = self._envelope()

        assert np.isfinite(env.eps_rad)
        available = _CELL.K_per_cm / env.z_max_ohm
        assert np.isfinite(available) and available > 0

        ceiling = sigma_loss_ceiling(f, purely_real, envelope=env, cell=_CELL,
                                     decision=self._decision(1000.0))

        assert ceiling.basis == "unavailable"
        assert np.isnan(ceiling.value)
        assert ceiling.reason == "no capacitance at the numerator frequency"
        assert ceiling.eps_rad == math.radians(self.FLOOR_DEG)

    def test_sigma_loss_ceiling_uses_the_capacitance_at_that_frequency(self):
        """``C`` is the one inside the ``tan d`` that decided the label, not a median.

        This spectrum's ``C_app`` is 10x larger below 100 Hz than in the top decade, so
        the top-decade median ``par_capacitance_estimate`` takes and the local value
        differ by exactly that factor and the two cannot be confused.
        """
        f = np.logspace(0, 5, 51)
        c_local = np.where(f < 100.0, 1.5e-8, 1.5e-9)
        Z = -1j / (2.0 * np.pi * f * c_local)
        env = self._envelope()

        assert par_capacitance_estimate(f, Z) == pytest.approx(1.5e-9)

        at = float(f[f < 100.0].max())
        ceiling = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL,
                                     decision=self._decision(at))

        assert ceiling.c_farad == pytest.approx(1.5e-8)
        assert ceiling.value == pytest.approx(
            math.tan(math.radians(self.FLOOR_DEG)) * 2.0 * np.pi * at * 1.5e-8
            * _CELL.K_per_cm)

    # ── ε is the decision's floor, and the formula covers the reading (O1/O2/O3) ──

    def test_sigma_loss_ceiling_eps_from_decision_not_headline_differs(self):
        """Through the real ``decide_report_mode``: the ceiling's ε IS the label's floor.

        Rows: resistive 1e5 Ω @ 0.5°, 1e7 Ω @ 3.8°; capacitive 1.9e8 Ω @ 8.2°. The
        headline is 3.8° (the largest resistor row; 8.2° before ruling O5), while the
        label at the numerator's ``|Z|`` = 8e4 Ω divides by the 0.5° row. Both headline
        candidates differ from the floor, so neither can stand in for it.
        """
        from softae.analysis.eis.calibration import CalibrationSet, PhaseAccuracyTable
        from softae.analysis.eis.report import decide_report_mode
        from tests.support.eis_numerator_spectra import numerator_spectrum

        rows = ((1.0e5, 0.5, "resistive", 1), (1.0e7, 3.8, "resistive", 2),
                (1.9e8, 8.2, "capacitive", 3))
        env = CalibrationSet(
            created_at="2026-12-03",
            phase_acc=PhaseAccuracyTable(
                z_ohm=tuple(r[0] for r in rows), eps_deg=tuple(r[1] for r in rows),
                load_kind=tuple(r[2] for r in rows),
                source_measurement_id=tuple(r[3] for r in rows))).envelope()
        # ε is looked up at the numerator's |Z| (admission wave §4), so the probe goes
        # there. 8e4, not 1e5: a hair above the 1e5 row would bracket it with the 3.8° row.
        f, Z = numerator_spectrum(8.0e4, 0.5 * math.tan(math.radians(0.5)))  # headroom 0.5

        decision = decide_report_mode(f, Z, envelope=env, cell=_CELL)
        ceiling = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL, decision=decision)

        assert decision.mode == "bound" and decision.floor_eps_deg == 0.5
        assert ceiling.basis == "loss_at_numerator"
        assert ceiling.eps_rad == math.radians(decision.floor_eps_deg)
        assert ceiling.eps_rad != pytest.approx(env.eps_rad)
        assert ceiling.eps_rad != pytest.approx(math.radians(8.2))

    def test_sigma_loss_ceiling_floor_nan_envelope_measured_returns_unavailable(self):
        """No floor at the numerator impedance, ε measured: ``unavailable``, never K/Z_max.

        **§3.2 note.** This exact shape — a finite numerator frequency beside a NaN
        floor and no lookup impedance — is not built by production under Step A, where
        a missing floor exits ``decide_report_mode`` before any numerator is chosen
        (that production shape is pinned on the committed asset in
        ``tests/test_eis_bound_floor_at_impedance.py``). It becomes reachable under
        Step B, which keeps the numerator on a no-floor exit.
        """
        f, Z = self._pure_capacitor()
        env = self._envelope()
        assert np.isfinite(env.eps_rad)                        # measured envelope ε
        assert np.isfinite(_CELL.K_per_cm / env.z_max_ohm)    # K/Z_max was available

        ceiling = sigma_loss_ceiling(
            f, Z, envelope=env, cell=_CELL,
            decision=self._decision(1000.0, eps_deg=float("nan"),
                                    floor_tand=float("nan"),
                                    z_lookup_ohm=float("nan")))

        assert ceiling.basis == "unavailable"
        assert ceiling.reason == "no phase floor at the numerator impedance"
        assert np.isnan(ceiling.value)
        assert np.isnan(ceiling.eps_rad)

    def test_sigma_loss_ceiling_reading_above_floor_covers_measured_loss(self):
        """h = 2: the ceiling is ``K·tan(δ*+ε)·ω*·C`` and sits above the reading.

        CONTROL: the formula it replaces, ``K·ε·ω*·C`` with the same ε, is computed and
        asserted to sit *below* the spectrum's own measured loss here — so this test
        distinguishes the two formulas rather than passing on either.
        """
        eps = math.radians(self.FLOOR_DEG)
        tand = 2.0 * math.tan(eps)
        f = np.logspace(0, 5, 41)
        w = 2.0 * np.pi * f
        Z = 1.0 / (tand * w * 1.5e-9 + 1j * w * 1.5e-9)
        at = float(f[20])

        ceiling = sigma_loss_ceiling(f, Z, envelope=self._envelope(), cell=_CELL,
                                     decision=self._decision(at, headroom=2.0))

        omega_c_k = 2.0 * np.pi * at * ceiling.c_farad * _CELL.K_per_cm
        measured = tand * omega_c_k
        assert eps * omega_c_k < measured                       # the old form fails here
        assert ceiling.value >= measured
        assert ceiling.value == pytest.approx(
            math.tan(math.atan(tand) + eps) * omega_c_k, rel=1e-12)
        assert ceiling.delta_rad == pytest.approx(math.atan(tand), rel=1e-12)

    def test_sigma_loss_ceiling_zero_reading_reduces_to_floor_term(self):
        f, Z = self._pure_capacitor()
        eps = math.radians(self.FLOOR_DEG)

        ceiling = sigma_loss_ceiling(f, Z, envelope=self._envelope(), cell=_CELL,
                                     decision=self._decision(1000.0, headroom=1e-4))

        assert ceiling.value == pytest.approx(
            math.tan(eps) * 2.0 * np.pi * 1000.0 * 1.5e-9 * _CELL.K_per_cm, rel=1e-3)

    def test_sigma_loss_ceiling_records_floor_provenance(self):
        f, Z = self._pure_capacitor()
        decision = self._decision(1000.0)

        ceiling = sigma_loss_ceiling(f, Z, envelope=self._envelope(), cell=_CELL,
                                     decision=decision)

        assert ceiling.eps_anchor_ohm == decision.floor_z_anchor_ohm
        assert ceiling.eps_row_ids == decision.floor_row_ids == (3898, 4593)
        assert ceiling.eps_z_ohm == decision.z_lookup_ohm

    def test_sigma_loss_ceiling_no_rows_envelope_uses_single_anchor(self):
        """The uncommissioned envelope: ``floor_at`` answers with its single anchor."""
        from softae.analysis.eis.report import decide_report_mode

        env = self._envelope()
        assert env.phase_rows == ()
        f, Z = self._pure_capacitor()
        Z = Z + 1e-6 * np.abs(Z)            # a sliver of loss, so tan δ > 0 everywhere

        decision = decide_report_mode(f, Z, envelope=env, cell=_CELL)
        ceiling = sigma_loss_ceiling(f, Z, envelope=env, cell=_CELL, decision=decision)

        assert ceiling.basis == "loss_at_numerator"
        assert ceiling.eps_rad == pytest.approx(math.radians(env.phase_noise_deg))
        assert ceiling.eps_row_ids == ()

    def test_sigma_loss_ceiling_reading_plus_floor_past_ninety_returns_unavailable(self):
        """``tan`` has no finite value at 90°, and a NaN or negative must not escape."""
        f, Z = self._pure_capacitor()

        ceiling = sigma_loss_ceiling(
            f, Z, envelope=self._envelope(), cell=_CELL,
            decision=self._decision(1000.0, headroom=1e6, eps_deg=10.0))

        assert ceiling.basis == "unavailable"
        assert "90°" in ceiling.reason
        assert np.isnan(ceiling.value)


class TestSigmaReportCeilingRendering:
    """The ceiling and the fit it disagrees with travel together, or neither is much use."""

    def test_sigma_report_bound_carries_the_fit_implied_sigma(self):
        ceiling = SigmaCeiling(value=3.2e-7, f_hz=1033.0, c_farad=1.5e-9,
                               eps_rad=2.6e-3, basis="loss_at_numerator")

        sigma = _sigma_from_R(1.0e7, _CELL, mode="bound", provisional=False,
                              ceiling=ceiling, phase_headroom=1.2,
                              model_free_R=1.0e7)

        assert sigma.is_bound
        assert sigma.upper_bound == 3.2e-7
        assert sigma.upper_bound_f_hz == 1033.0
        assert sigma.upper_bound_basis == "loss_at_numerator"
        assert sigma.fit_implied_sigma == _CELL.sigma(1.0e7)

    def test_sigma_report_bound_text_names_the_frequency_and_the_fit(self):
        text = SigmaReport(mode="bound", upper_bound=3.2e-7, upper_bound_f_hz=1033.0,
                           fit_implied_sigma=4.2e-6).as_text()

        assert "≲ 3.2e-07 S/cm" in text
        assert "@1.03 kHz" in text
        assert "fit implies 4.2e-06" in text

    def test_sigma_report_loss_ceiling_text_names_the_floor_it_widened_by(self):
        """The number is *the reading plus one floor*, and the text says which floor."""
        loss = SigmaCeiling(value=3.2e-7, f_hz=1033.0, c_farad=1.5e-9,
                            eps_rad=math.radians(3.7998), basis="loss_at_numerator")
        sigma = _sigma_from_R(1.0e7, _CELL, mode="bound", provisional=False,
                              ceiling=loss, phase_headroom=1.2, model_free_R=1.0e7)

        assert sigma.upper_bound_eps_deg == pytest.approx(3.7998)
        assert "@1.03 kHz (loss as read + 3.80° floor)" in sigma.as_text()

    def test_sigma_report_admittance_ceiling_text_names_no_floor(self):
        """A ceiling that carries no ε must not be rendered beside one."""
        admittance = SigmaCeiling(value=3.2e-7, basis="admittance_ceiling")
        sigma = _sigma_from_R(1.0e7, _CELL, mode="bound", provisional=False,
                              ceiling=admittance, phase_headroom=1.2,
                              model_free_R=1.0e7)

        assert np.isnan(sigma.upper_bound_eps_deg)
        assert "floor" not in sigma.as_text()

    def test_sigma_report_ceiling_below_fit_says_so_in_the_text(self):
        text = SigmaReport(mode="bound_unqualified", upper_bound=3.2e-7,
                           upper_bound_f_hz=1033.0, upper_bound_basis="loss_at_numerator",
                           fit_implied_sigma=4.2e-6, provisional=True).as_text()

        assert "loss ceiling below the fit" in text
        assert text.endswith("(provisional)")

    def test_sigma_report_ceiling_above_fit_omits_the_disagreement_clause(self):
        text = SigmaReport(mode="bound", upper_bound=4.2e-6, upper_bound_f_hz=1033.0,
                           fit_implied_sigma=3.2e-7).as_text()

        assert "fit implies 3.2e-07" in text
        assert "below the fit" not in text

    def test_spectrum_report_ceiling_below_fit_raises_a_flag_not_a_refusal(self):
        """A flag, never a gate - the ruling ``arc_closure`` got on 2026-09-10.

        The two numbers are different estimators of different quantities (the loss
        tangent's parallel conductance at one frequency against the fit's DC
        resistance), so their disagreement is information, not evidence the spectrum is
        bad. Refusing on it would refuse real films.
        """
        baseline = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")
        quality = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")
        ceiling = SigmaCeiling(value=3.2e-7, f_hz=1033.0, c_farad=1.5e-9,
                               eps_rad=2.6e-3, basis="loss_at_numerator")
        sigma = _sigma_from_R(1.0e7, _CELL, mode="bound", provisional=False,
                              ceiling=ceiling, phase_headroom=1.2,
                              model_free_R=1.0e7)
        assert sigma.upper_bound < sigma.fit_implied_sigma

        _note_sigma_ceiling(sigma, ceiling, quality)

        assert any(i.startswith(CEILING_BELOW_FIT) for i in quality.issues)
        assert quality.ok
        assert quality.verdict is baseline.verdict


# ── Ruling O3 at eye level: a bound with no ceiling says so, in words ─────────────

_L = TestSigmaLossCeiling


def _purely_real():
    f = np.logspace(0, 5, 41)
    return f, np.full(f.shape, 1.0e7 + 0j)           # Im Z == 0 => no C_app anywhere


#: Every reason ``sigma_loss_ceiling`` gives for a NaN ceiling, each produced by the
#: REAL function on the shape that reaches it — so a renamed reason or a new early
#: return shows up here rather than in a hand-typed string. Past the resistor ladder,
#: the operator's case, is pinned on the committed asset in
#: ``tests/test_eis_bound_floor_at_impedance.py``. ``"no cell constant"`` is absent on
#: purpose: with no cell ``_sigma_from_R`` reports ``unavailable``, never a bound, so it
#: cannot reach this renderer (``SUBAGENT_RULES`` §3.1(e)).
NO_CEILING_CASES = {
    "no numerator frequency": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(), envelope=_L._envelope(), cell=_CELL,
        decision=_L._decision(float("nan"))),
    "no capacitance at the numerator frequency": lambda: sigma_loss_ceiling(
        *_purely_real(), envelope=_L._envelope(), cell=_CELL,
        decision=_L._decision(1000.0)),
    "no loss reading at the numerator frequency": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(), envelope=_L._envelope(), cell=_CELL,
        decision=_L._decision(1000.0, headroom=float("nan"))),
    "90°": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(), envelope=_L._envelope(), cell=_CELL,
        decision=_L._decision(1000.0, headroom=1e6, eps_deg=10.0)),
    "phase floor marked unmeasured": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(), envelope=_L._envelope(phase_noise_measured=False),
        cell=_CELL, decision=_L._decision(1000.0, eps_deg=float("nan"),
                                          floor_tand=float("nan"))),
    "no phase floor at the numerator impedance": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(), envelope=_L._envelope(), cell=_CELL,
        decision=_L._decision(1000.0, eps_deg=float("nan"), floor_tand=float("nan"),
                              z_lookup_ohm=float("nan"))),
    "epsilon unmeasured and no magnitude window": lambda: sigma_loss_ceiling(
        *_L._pure_capacitor(),
        envelope=_L._envelope(phase_noise_deg=float("nan"), z_max_ohm=float("nan")),
        cell=_CELL, decision=_L._decision(1000.0)),
}


class TestSigmaReportNoCeiling:
    """``σ ≲ nan`` was an unknown spelled as a number (``SUBAGENT_RULES`` §3.1(a))."""

    @staticmethod
    def _bound(ceiling: SigmaCeiling) -> SigmaReport:
        return _sigma_from_R(1.0e7, _CELL, mode="bound_unqualified", provisional=True,
                             ceiling=ceiling, phase_headroom=float("nan"),
                             model_free_R=1.0e7)

    @pytest.mark.parametrize("fragment", sorted(NO_CEILING_CASES))
    def test_sigma_report_as_text_each_no_ceiling_reason_renders_reason_never_nan(
            self, fragment):
        ceiling = NO_CEILING_CASES[fragment]()
        assert ceiling.basis == "unavailable" and np.isnan(ceiling.value)
        assert fragment in ceiling.reason                     # premise: the right branch

        sigma = self._bound(ceiling)
        text = sigma.as_text()

        assert sigma.is_bound and sigma.upper_bound_reason == ceiling.reason
        assert text.startswith("σ: bound, no ceiling stated — ")
        assert ceiling.reason in text
        assert "≲" not in text and "nan" not in text.lower()
        assert f"fit implies {_CELL.sigma(1.0e7):.2g}" in text
        assert text.endswith("(provisional)")
        assert "below the fit" not in text and "floor)" not in text

    @pytest.mark.parametrize("fragment", sorted(NO_CEILING_CASES))
    def test_note_sigma_ceiling_no_ceiling_issue_carries_reason_not_a_refusal(
            self, fragment):
        ceiling = NO_CEILING_CASES[fragment]()
        sigma = self._bound(ceiling)
        baseline = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")
        quality = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")

        _note_sigma_ceiling(sigma, ceiling, quality)

        assert quality.issues == baseline.issues + [
            f"{CEILING_UNSTATED}: σ is a bound with no ceiling — {ceiling.reason}"]
        assert quality.ok and quality.verdict is baseline.verdict

    def test_sigma_report_as_text_nan_ceiling_without_reason_says_unrecorded(self):
        """A report that carries no reason says that, rather than going quiet."""
        text = SigmaReport(mode="bound", fit_implied_sigma=4.2e-6).as_text()

        assert text == "σ: bound, no ceiling stated — reason not recorded; fit implies 4.2e-06"

    def test_sigma_report_stated_ceiling_carries_no_reason(self):
        """POSITIVE CONTROL: a stated ceiling still renders as a number, reason empty."""
        sigma = self._bound(SigmaCeiling(value=3.2e-7, f_hz=1033.0,
                                         basis="loss_at_numerator"))

        assert sigma.upper_bound_reason == ""
        assert sigma.as_text().startswith("σ ≲ 3.2e-07 S/cm @1.03 kHz")


class TestSigmaReportBelowFitNamesItsCeiling:
    """"below the fit" was always "loss ceiling", whatever the ceiling's basis."""

    @pytest.mark.parametrize("basis", sorted(CEILING_TEXT))
    def test_sigma_report_as_text_below_fit_names_the_basis_ceiling(self, basis):
        text = SigmaReport(mode="bound", upper_bound=3.2e-7, upper_bound_basis=basis,
                           fit_implied_sigma=4.2e-6).as_text()

        assert text.endswith(f"; fit implies 4.2e-06 — {CEILING_TEXT[basis]} below the fit")
        assert ("loss ceiling" in text) is (basis == "loss_at_numerator")

    @pytest.mark.parametrize("basis", sorted(CEILING_TEXT))
    def test_note_sigma_ceiling_below_fit_issue_names_the_basis_ceiling(self, basis):
        quality = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")
        before = list(quality.issues)
        sigma = SigmaReport(mode="bound", upper_bound=3.2e-7, upper_bound_basis=basis,
                            fit_implied_sigma=4.2e-6)

        _note_sigma_ceiling(sigma, SigmaCeiling(value=3.2e-7, basis=basis), quality)

        assert quality.issues == before + [
            f"{CEILING_BELOW_FIT}: {CEILING_TEXT[basis]} 3.2e-07 S/cm does not cover "
            f"the fit-implied 4.2e-06 S/cm"]

    def test_ceiling_text_covers_every_stated_ceiling_basis(self):
        """Every basis a STATED ceiling can carry has its own noun (``SigmaCeiling.basis``
        lists them), so none falls through to the unrecognised spelling."""
        from softae.analysis.eis.report import (
            ARC_OPEN_CEILING,
            REGIME_A_PASSIVE,
            REGIME_B_NO_ARC,
        )

        assert set(CEILING_TEXT) == {"loss_at_numerator", "magnitude_ceiling",
                                     ARC_OPEN_CEILING, REGIME_A_PASSIVE, REGIME_B_NO_ARC}

    def test_sigma_report_as_text_unrecognised_basis_is_said_to_be_one(self):
        text = SigmaReport(mode="bound", upper_bound=3.2e-7, upper_bound_basis="nova",
                           fit_implied_sigma=4.2e-6).as_text()

        assert "ceiling of unrecognised basis 'nova' below the fit" in text
        assert "loss ceiling" not in text
