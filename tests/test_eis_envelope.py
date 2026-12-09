"""The commissioned envelope, and the two decisions that put it into production.

``CalibrationSet.envelope()`` had **zero call sites in ``src/``** until
``docs/SubAgent docs/envelope_wiring.md`` decisions 1 and 2 landed: the fixture was
commissioned, ``calibration/eis/mux16.toml`` was committed beside the code, and every
gate went on reading the configured fallback. These tests are the wiring made
mechanical.

Two properties carry the weight, and neither existed before:

**A blank is not a sample.** The commissioned window is derived from reference
resistors spanning 795.6 Ω–1.4456×10⁸ Ω. Applied to its own ``sources.blank_short`` —
``measurement_id = 3490``, a jumpered channel at ~7.7 Ω — it leaves 2 of 10 points,
under a ``min_fit_pts`` of 8. Judging a commissioning artifact by a window its own
siblings produced is circular whatever the numbers say, and every path that replays
stored spectra through ``analyze_spectrum`` sees all 25 commissioning rows in the
corpus.

**The floor and the anchor come from the same row.** ``envelope()`` selected both from
``argmin(|Z|)``, which optimises neither: on the committed 19-point table
``argmax(ε)`` is both the *more conservative* floor (tan ε 0.1072 against 0.0761) and
an anchor four decades closer to where films actually sit.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.calibration import (
    CalibrationSet,
    PhaseAccuracyTable,
    load_calibration,
)
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.envelope import (
    SAMPLE_ROLES,
    instrument_envelope,
    magnitude_window_applies,
)
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.policy import BOUND_MODES
from softae.analysis.eis.report import decide_report_mode
from softae.analysis.eis.settings import EISSettings, GateSettings
from tests.eis_synthetic import as_eis_result, log_frequencies, reference_spectrum

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The committed window, as commissioned 2026-09-03.
Z_MIN = 795.6011977999614
Z_MAX = 144560987.92693862

CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")


def _gated(enabled: bool = True) -> EISSettings:
    return EISSettings(engine="gated", gates=GateSettings(enabled=enabled))


def _commissioned(**over) -> CalibrationSet:
    """A calibration carrying the committed window and a two-row phase table.

    The two rows deliberately disagree about which is selected: row 0 is
    ``argmin(|Z|)``, row 1 is ``argmax(ε)``. A single-row table — which is what the
    only pre-existing selection test used — cannot see the difference.
    """
    base = dict(
        fixture_id="mux16", created_at="2026-09-03",
        z_min_ohm=Z_MIN, z_max_ohm=Z_MAX,
        phase_acc=PhaseAccuracyTable(z_ohm=(Z_MIN, 1.01178e7),
                                     eps_deg=(4.3513, 6.1200),
                                     load="capacitive", valid_decades=1.0),
    )
    base.update(over)
    return CalibrationSet(**base)


def _dropped(report, gate_name: str) -> int:
    entries = [e for e in report.gate_log if e["gate"] == gate_name]
    assert entries, f"{gate_name} never ran"
    return int(entries[0]["n_dropped"])


class TestTheRolePredicate:
    def test_only_sample_class_roles_are_judged_against_the_sample_window(self):
        assert magnitude_window_applies("sample")
        assert magnitude_window_applies("drift_repeat")
        for role in ("blank_short", "blank_open", "blank_load",
                     "reference_cap", "reference_r"):
            assert not magnitude_window_applies(role)

    def test_an_unrecognised_role_is_not_treated_as_a_sample(self):
        """An allow-list, because "undeclared" must not be spelled "checked and clean".

        **The predicate reads** ``SAMPLE_ROLES``, **not** ``MEASUREMENT_ROLES``, and
        that is the whole reason this holds: ``SAMPLE_ROLES`` is
        ``{"sample", "drift_repeat"}``, so anything else is excluded by not being a
        sample — whether or not the rest of the pipeline has heard of it.

        ``reference_r_misplaced_lead`` is the case that makes the difference visible. It
        is a live DataStore role — four rows, the quarantined misplaced-lead attempt at
        ids 3892-3895 — and it was in **neither** tuple when this test was written. It
        joined ``MEASUREMENT_ROLES`` at ``5ad5884`` and this assertion did not move,
        because membership there was never what made it ``False``. An earlier docstring
        said it was, which would have licensed a future reader to delete the assertion
        the moment the role was declared.

        The inversion is what the allow-list buys: an exemption *list* would have to
        name every non-sample role in advance, so an undeclared one falls through and
        those reference resistors get narrowed against a window derived from their own
        siblings.
        """
        assert not magnitude_window_applies("reference_r_misplaced_lead")
        assert not magnitude_window_applies("")
        assert not magnitude_window_applies(None)
        assert "sample" in SAMPLE_ROLES


class TestTheCommissionedWindowReachesTheGate:
    """Decision 1 — ``gate_magnitude`` reads the commissioned bounds, not the fallback.

    The configured fallback floor is 10 Ω, hand-mirrored in ``[eis.instrument]``; the
    commissioned floor is 795.6 Ω. A point at 300 Ω is inside one and outside the
    other, so a single spectrum distinguishes "wired" from "not running at all".
    """

    def _spectrum_with_a_point_below_the_commissioned_floor(self):
        f = log_frequencies(f_lo=20.0, f_hi=2.0e5, npts=41)
        _f, Z = reference_spectrum(f)
        Z = np.asarray(Z, dtype=complex).copy()
        Z[0] = 300.0 + 0.0j          # inside [10, z_max], outside [795.6, z_max]
        return f, Z

    def test_a_point_under_the_commissioned_floor_is_dropped_on_a_sample(self):
        f, Z = self._spectrum_with_a_point_below_the_commissioned_floor()
        report = analyze_spectrum(
            as_eis_result(f, Z), cell=CELL, settings=_gated(),
            calibration=_commissioned(), role="sample")

        assert report.envelope.z_min_ohm == pytest.approx(Z_MIN)
        assert report.envelope.z_max_ohm == pytest.approx(Z_MAX)
        assert _dropped(report, "magnitude_window") >= 1

    def test_the_same_point_survives_under_the_configured_fallback(self):
        """The control. Without it the test above passes on a gate that drops anything."""
        f, Z = self._spectrum_with_a_point_below_the_commissioned_floor()
        report = analyze_spectrum(
            as_eis_result(f, Z), cell=CELL, settings=_gated(),
            envelope=instrument_envelope(), role="sample")

        assert report.envelope.z_min_ohm == pytest.approx(10.0)
        assert _dropped(report, "magnitude_window") == 0

    def test_the_commissioned_window_flips_magnitude_window_measured(self):
        f, Z = reference_spectrum()
        report = analyze_spectrum(
            as_eis_result(f, Z), cell=CELL, settings=_gated(),
            calibration=_commissioned(), role="sample")

        assert report.envelope.magnitude_window_measured is True
        assert "not yet verified" not in report.envelope.describe()

    def test_an_uncommissioned_window_leaves_the_flag_where_it_was(self):
        f, Z = reference_spectrum()
        report = analyze_spectrum(
            as_eis_result(f, Z), cell=CELL, settings=_gated(),
            calibration=CalibrationSet(fixture_id="mux16", R_short_ohm={1: 5.4}),
            role="sample")

        assert report.envelope.magnitude_window_measured is False
        assert report.envelope.z_min_ohm == pytest.approx(10.0)


#: ``measurement_id = 3490`` — ``mux16.toml``'s own ``sources.blank_short``, ch25,
#: 2026-08-11. **Magnitudes only**, because ``gate_magnitude`` judges nothing else, and
#: reproduced here rather than loaded: the file lives under the DataStore, not under the
#: repository, so a test that read it would pass on this rig and error on a checkout.
#:
#: The shape is the whole point. Thirty points sit on the 7.7 Ω short itself and are
#: **already below the configured 10 Ω floor**; the ten that clear it are low-frequency
#: noise excursions at the bottom of the sweep. So the margin the carve-out protects is
#: 10 points against ``min_fit_pts = 8`` — two to spare — and under the commissioned
#: 795.6 Ω floor only two survive.
BLANK_SHORT_3490_MAG = (
    7.81391, 7.76849, 7.67505, 7.72728, 7.67773, 7.65523, 7.67964, 7.6772, 7.66102,
    7.62039, 7.68891, 7.7481, 7.72869, 7.78426, 7.76359, 7.72718, 7.73666, 7.76828,
    7.69024, 7.72501, 7.72006, 7.70344, 7.7515, 7.74167, 7.67388, 7.67304, 7.77247,
    7.77284, 7.7254, 7.80343, 174.296, 73.0888, 12.9986, 8.1172, 8.67683, 11.6339,
    435.946, float("nan"), float("nan"), float("nan"), 827.729, 482.15, 29.5626,
    2.02713e+06, 62.2007,
)


class TestTheBlankRoleCarveOut:
    """A blank is not a sample, and the calibration's own source proves it."""

    def _blank_short_3490(self):
        f = log_frequencies(f_lo=1.2, f_hi=2.0e5, npts=len(BLANK_SHORT_3490_MAG))
        return f, np.asarray(BLANK_SHORT_3490_MAG, dtype=complex)

    def _survivors(self, report) -> int:
        return int(report.quality.metrics["n_surviving"])

    def test_a_blank_short_is_not_judged_against_the_sample_magnitude_window(self):
        f, Z = self._blank_short_3490()
        blank = analyze_spectrum(
            as_eis_result(f, Z, channel=25), cell=None, settings=_gated(),
            calibration=_commissioned(), role="blank_short")

        assert blank.envelope.z_min_ohm == pytest.approx(10.0)
        assert blank.envelope.magnitude_window_measured is False
        assert self._survivors(blank) == 10

    def test_the_same_blank_under_the_sample_window_keeps_two_points_of_ten(self):
        """The defect the carve-out exists for, asserted rather than described.

        Without this half the test above would pass against a window that drops
        nothing — ``SUBAGENT_RULES`` §3.1(e).
        """
        f, Z = self._blank_short_3490()
        as_if_sample = analyze_spectrum(
            as_eis_result(f, Z, channel=25), cell=None, settings=_gated(),
            calibration=_commissioned(), role="sample")

        assert as_if_sample.envelope.z_min_ohm == pytest.approx(Z_MIN)
        assert self._survivors(as_if_sample) == 2

    def test_only_the_sample_window_starves_the_short_blank_of_points(self):
        """The regression pin, stated as what the window actually decides.

        ``min_fit_pts`` is 8 against ten surviving points, so this is the exact margin
        the carve-out protects: under its own role 3490 clears the point floor, under
        the sample window it does not and ``min_points`` rejects it outright.

        **It is not thereby a passing spectrum.** Under either role the gated engine
        rejects it — as a blank, on ``kk_truncation``, which is a statement about a
        jumper rather than about a film. That is the right answer for a blank pushed
        through a sample pipeline, and it is why commissioning re-derivation calls
        ``calibration_derive`` directly and runs **no** gate stack at all.
        """
        f, Z = self._blank_short_3490()
        blank = analyze_spectrum(
            as_eis_result(f, Z, channel=25), cell=None, settings=_gated(),
            calibration=_commissioned(), role="blank_short")
        as_if_sample = analyze_spectrum(
            as_eis_result(f, Z, channel=25), cell=None, settings=_gated(),
            calibration=_commissioned(), role="sample")

        def failed(report) -> set[str]:
            return {e["gate"] for e in report.gate_log if not e["passed"]}

        assert self._survivors(blank) >= _gated().gates.min_fit_pts
        assert "min_points" not in failed(blank)
        assert self._survivors(as_if_sample) < _gated().gates.min_fit_pts
        assert "min_points" in failed(as_if_sample)

    def test_the_carve_out_lives_in_envelope_so_no_call_site_can_forget_it(self):
        cal = _commissioned()
        assert cal.envelope(role="sample").magnitude_window_measured is True
        assert cal.envelope(role="blank_short").magnitude_window_measured is False
        # The phase floor is NOT carved out — only the magnitude window is.
        assert (cal.envelope(role="blank_short").phase_noise_deg
                == pytest.approx(cal.envelope(role="sample").phase_noise_deg))


class TestTheEnvelopeSelectsTheLargestEpsilon:
    """Decision 2 / spec §6 — ``argmax(ε)``, not ``argmin(|Z|)``.

    The shipped comment claimed *"the lowest characterised impedance is the
    conservative headline value"*. It is not: on the committed table the lowest-|Z|
    row gives tan ε = 0.0761 while the largest-ε row gives 0.1072, so ``argmin(|Z|)``
    was the *less* conservative of the two — a proxy for conservatism that happens to
    be nearly right on one table, and is not what the comment said.
    """

    def test_the_envelope_takes_the_largest_epsilon_not_the_lowest_impedance(self):
        env = _commissioned().envelope()
        assert env.phase_noise_deg == pytest.approx(6.1200)
        assert env.phase_noise_deg != pytest.approx(4.3513)

    def test_the_floor_and_the_anchor_come_from_the_same_row(self):
        """The property ``argmin(|Z|)`` did not have: it optimised neither field."""
        env = _commissioned().envelope()
        assert env.phase_noise_at_ohm == pytest.approx(1.01178e7)
        assert env.tand_floor == pytest.approx(math.tan(math.radians(6.1200)))

    def test_the_selected_floor_is_the_more_conservative_of_the_two_candidates(self):
        cal = _commissioned()
        selected = cal.envelope().tand_floor
        rejected = math.tan(math.radians(4.3513))
        assert selected > rejected

    def test_a_single_row_table_promotes_that_row_whichever_rule_is_used(self):
        """The pre-existing coverage, restated: it cannot see this decision at all."""
        cal = CalibrationSet(created_at="2026-08-05",
                             phase_acc=PhaseAccuracyTable(z_ohm=(1e6,),
                                                          eps_deg=(0.31,)))
        env = cal.envelope()
        assert env.phase_noise_deg == pytest.approx(0.31)
        assert env.phase_noise_at_ohm == pytest.approx(1e6)

    def test_a_table_of_unusable_epsilons_promotes_nothing(self):
        """NaN ε must not be selected and must not claim ``phase_noise_measured``."""
        cal = CalibrationSet(
            created_at="2026-09-03",
            phase_acc=PhaseAccuracyTable(z_ohm=(1e3, 1e6),
                                         eps_deg=(float("nan"), float("nan"))))
        env = cal.envelope()
        base = instrument_envelope()
        assert env.phase_noise_deg == pytest.approx(base.phase_noise_deg)
        assert env.phase_noise_at_ohm == pytest.approx(base.phase_noise_at_ohm)


class TestTheCommittedCalibrationAsset:
    """Against ``calibration/eis/mux16.toml`` itself, not a fixture of it.

    Framework §8.5 keeps the commissioning data version-controlled beside the code, so
    it is a testable asset. The 2026-09-03 reference-resistor run took the table from
    16 rows to 19 and moved ``argmax(ε)`` off a ``reference_cap`` and onto the 10 MΩ
    reference resistor — a cleaner reference, since a resistor's true phase is exactly
    zero, and a *more* conservative floor. The 2026-09-17 bench pass (T11.39) widened
    the table to 22 rows and dropped ``z_min_ohm`` to a directly-measured 110 Ω-scale
    reference resistor; this class's own local constant tracks the window independently
    of the file-wide ``Z_MIN``/``Z_MAX`` above, which several *other* tests in this
    module use as an arbitrary synthetic gate-boundary value and must not move with the
    real asset. The 2026-12-01 re-derive (25 rows) re-measured the 10 MΩ resistor row at
    3.7998° (9.754e6 Ω), so ``argmax(ε)`` moved back onto a ``reference_cap``: capacitor
    row 3492, 4.5356° at 3.0153e7 Ω. The 2026-12-02 re-derive moved it again, onto
    capacitor 4634's 8.226° at the table's top, 1.872e8 Ω. Ruling O5 (2026-12-03,
    applying T11.41) then restricted the selection to resistor rows, which puts it back
    on the 10 MΩ reference resistor (3.800° at 9.754e6 Ω on this asset). So the headline
    and window tests below take their expectations from the file's rows through the
    production rule, rather than pinning the row of the day.
    """

    #: The committed asset's own ``z_min_ohm`` as of the 2026-09-17 re-derivation
    #: (T11.39/`[p148]`) — deliberately not the shared ``Z_MIN`` above.
    COMMITTED_Z_MIN = 109.60589540190168

    def _committed(self) -> CalibrationSet:
        cal = load_calibration("mux16", root=REPO_ROOT / "calibration" / "eis")
        assert cal is not None, "the committed mux16 calibration must travel with the code"
        return cal

    def test_committed_headline_largest_resistive_epsilon_is_a_resistor_row(self):
        # Renamed 2026-12-03 (ruling O5) from ``..._selects_its_largest_epsilon_row_a_
        # reference_capacitor``. The selected row is not pinned: it is whatever the
        # production rule picks from the file's own resistor rows.
        cal = self._committed()
        rows = cal.phase_acc.rows()
        idx = cal._headline_phase_row()
        assert idx is not None, "the committed table must have a usable headline row"
        z, eps, kind, _mid = rows[idx]

        # The rule this test is named for, stated once: no finite RESISTOR row has a
        # larger ε. The one line a change of selection rule must revisit.
        assert kind == "resistive"
        assert eps == max(e for _z, e, k, _m in rows
                          if k == "resistive" and math.isfinite(e))
        env = cal.envelope()
        assert env.phase_noise_at_ohm == z
        assert env.phase_noise_deg == eps
        assert env.phase_noise_load == kind

    def test_the_committed_anchor_is_not_the_lowest_impedance_row(self):
        cal = self._committed()
        lowest = min(cal.phase_acc.z_ohm)
        assert lowest == pytest.approx(self.COMMITTED_Z_MIN)
        assert cal.envelope().phase_noise_at_ohm != pytest.approx(lowest)

    def test_the_committed_window_is_the_one_the_wiring_publishes(self):
        cal = self._committed()
        # The derive's window is the span of the surviving phase rows. That rule is
        # inline in ``derive_calibration``, not a function, so it is restated here.
        assert cal.z_min_ohm == min(cal.phase_acc.z_ohm)
        assert cal.z_max_ohm == max(cal.phase_acc.z_ohm)
        # ... and the wiring publishes exactly the file's window, flagged measured.
        env = cal.envelope()
        assert env.z_min_ohm == cal.z_min_ohm
        assert env.z_max_ohm == cal.z_max_ohm
        assert env.magnitude_window_measured is True


class TestTheCommissionedFloorInDecideReportMode:
    """Decision 2's behavioural half — a 41× denominator changes what may be claimed.

    ``decide_report_mode`` divides the spectrum's windowed-minimum ``tan δ`` by the
    envelope's floor and calls anything under ``tand_headroom_mult`` (3.0)
    resolution-limited. These spectra are constant in ``tan δ``, so the window (T11.31)
    cannot move the numerator's VALUE and the denominator is the only variable left —
    but which point it is, and so the ``|Z|`` the floor is looked up at, is left to
    rounding; the anchor test below fixes that point by construction.
    The configured floor is tan(0.149°) = 0.0026; the commissioned one is
    tan(6.12°) = 0.1072. A spectrum whose minimum loss sits between 3×0.0026 and
    3×0.1072 is a value under one and a bound under the other.
    """

    FREQ = np.logspace(0.0, 5.0, 41)

    def _spectrum(self, tand: float, C: float = 1e-10) -> np.ndarray:
        w = 2.0 * np.pi * self.FREQ
        return 1.0 / (tand * w * C + 1j * w * C)

    def test_a_commissioned_floor_turns_a_marginal_value_into_a_bound(self):
        Z = self._spectrum(0.05)          # 19x the configured floor, 0.47x the commissioned
        base = decide_report_mode(
            self.FREQ, Z, envelope=instrument_envelope(), cell=CELL)
        wired = decide_report_mode(
            self.FREQ, Z, envelope=_commissioned().envelope(), cell=CELL)

        assert base.mode == "value"
        assert base.headroom > 3.0
        assert wired.mode in BOUND_MODES
        assert wired.headroom < 3.0

    def test_a_genuinely_lossy_spectrum_is_still_a_value_under_the_commissioned_floor(self):
        """Negative control: a 41× floor must not turn *everything* into a bound."""
        Z = self._spectrum(5.0)
        decision = decide_report_mode(
            self.FREQ, Z, envelope=_commissioned().envelope(), cell=CELL)

        assert decision.mode == "value"
        assert decision.headroom > 3.0

    def test_the_anchor_decides_whether_a_bound_is_qualified(self):
        """``argmax(ε)`` moves the anchor to 1.0118e7 Ω, where this rig's films live.

        Same floor to within 4 %, same spectrum, opposite qualification — the effect
        spec §6 attributes entirely to the anchor rather than to the floor.

        The floor is looked up at the headroom numerator's ``|Z|`` (admission wave, spec
        §4), so the spectrum places its numerator at 1e7 Ω by construction; this class's
        constant-``tan δ`` sweep would leave that point, and the lookup, to rounding.
        """
        from tests.support.eis_numerator_spectra import numerator_spectrum

        z_num = 1.0e7
        freq, near_anchor = numerator_spectrum(z_num, 0.05)   # asserts the premise
        assert np.array_equal(freq, self.FREQ)

        at_argmax = _commissioned().envelope()
        at_argmin = _commissioned(
            phase_acc=PhaseAccuracyTable(z_ohm=(Z_MIN,), eps_deg=(4.3513,),
                                         load="capacitive")).envelope()

        assert at_argmax.phase_noise_valid_at(z_num) is True
        assert at_argmin.phase_noise_valid_at(z_num) is False
        assert decide_report_mode(
            self.FREQ, near_anchor, envelope=at_argmax, cell=CELL).mode == "bound"
        assert decide_report_mode(
            self.FREQ, near_anchor, envelope=at_argmin,
            cell=CELL).mode == "bound_unqualified"
