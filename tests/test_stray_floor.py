"""``stray_floor``: the stray-corrected resistor statistic and the capacitor bins (§3.1, §3.2
of ``stray_corrected_phase_floor_spec.md``).

Pure-function tests on synthetic spectra. The real-read reproduction (the spec's §4.1 and
App. §8.5 tables) was checked by a one-off read-only script, not here: no store is read.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis import stray_floor
from softae.analysis.eis.calibration_derive import (
    CAPACITIVE_REFERENCE,
    RESISTIVE_REFERENCE,
    derive_phase_table,
    derive_reference_r,
    phase_table_gate,
)
from softae.analysis.eis.envelope import (
    CAPACITIVE_RESOLVED_MIN_POINTS,
    CAPACITIVE_RESOLVED_MIN_STEPS,
)
from softae.analysis.eis.reference_parallel import current_steps, parallel_resistance
from softae.analysis.eis.stray_floor import (
    NOT_APPLIED,
    REASON_G,
    REASON_NO_RAW,
    REASON_NO_SHORT,
    REASON_WINDOW,
    REASON_WORSE,
    STATUS_CORRECTED,
    STATUS_SERIES_CORRECTED,
    capacitor_rows,
    resistor_stray_corrected,
)

#: The deployed grid's shape: 53 points, 200 kHz down to 1.351 Hz, reported descending.
F = np.geomspace(2e5, 1.351, 53)
R_HI, C_STRAY = 22e6, 12e-12      # the ch3 22 MΩ read's shape (corner ≈ 600 Hz)


def _parallel_rc(f, R, C):
    return R / (1.0 + 1j * 2.0 * math.pi * f * R * C)


def _capacitor(f, C=100e-12, tand=1e-3, R_s=0.0, L=0.0):
    """A lossy capacitor (``Re Z = tanδ·|Im Z|``) behind a series ``R_s + jωL``."""
    w = 2.0 * math.pi * f
    Zc = 1.0 / (1j * w * C)
    return Zc + tand * np.abs(Zc.imag) + R_s + 1j * w * L


# ── §3.1 resistor rows ────────────────────────────────────────────────────────

def test_resistor_stray_corrected_parallel_rc_recovers_c_and_zero_eps():
    Z = _parallel_rc(F, R_HI, C_STRAY)
    out = resistor_stray_corrected(F, Z)
    assert out.correction_status == STATUS_CORRECTED and out.applied
    assert abs(out.c_parallel_F - C_STRAY) / C_STRAY < 0.01
    assert out.eps_corrected_deg < 1e-6
    assert out.n_window >= 3
    # Control: the raw row is the derive's own, bit for bit, and carries the stray's phase.
    raw = derive_reference_r(F, Z, nominal_ohm=R_HI)
    assert out.eps_raw_deg == raw.eps_deg and out.z_at_eps_ohm == raw.z_at_eps_ohm
    assert out.n_points == raw.n_kept
    assert out.eps_raw_deg > 1.0


def test_resistor_stray_corrected_noisy_parallel_rc_c_within_one_percent():
    rng = np.random.default_rng(7)
    Z = _parallel_rc(F, R_HI, C_STRAY)
    Z = Z * (1 + 1e-3 * rng.standard_normal(F.size)) * np.exp(
        1j * np.radians(0.02 * rng.standard_normal(F.size)))
    out = resistor_stray_corrected(F, Z)
    assert out.applied
    assert abs(out.c_parallel_F - C_STRAY) / C_STRAY < 0.01
    assert out.c_rel_scatter > 0
    # Control: noise of 0.02° leaves the corrected ε near the noise, raw far above it.
    assert out.eps_corrected_deg < 0.1 < out.eps_raw_deg


@pytest.mark.parametrize("offset_deg", [0.25, 0.5, 1.0, -0.5])
def test_resistor_stray_corrected_instrument_phase_offset_survives_the_fit(offset_deg):
    """Positive control: a magnitude-only fit cannot absorb a phase error into C."""
    Z = _parallel_rc(F, R_HI, C_STRAY) * np.exp(1j * np.radians(offset_deg))
    out = resistor_stray_corrected(F, Z)
    assert out.applied
    assert abs(out.eps_corrected_deg - abs(offset_deg)) < 0.1 * abs(offset_deg)
    # Control: the same read without the offset comes back at zero, so the number above
    # is the offset and not a residual the fit always leaves.
    clean = resistor_stray_corrected(F, _parallel_rc(F, R_HI, C_STRAY))
    assert clean.eps_corrected_deg < 1e-6


def test_resistor_stray_corrected_frequency_proportional_lead_not_absorbed_into_c():
    """The discriminating positive control. A *constant* offset cannot be absorbed by a
    one-parameter R‖C model however C is fitted (its phase goes as ω at low ωRC), so the
    test above holds for phase-based fits too. A lead proportional to f is the shape a
    phase-based fit WOULD fold into C and report as zero; |Y| does not see it."""
    x = 2.0 * math.pi * F * R_HI * C_STRAY
    lead_deg = 0.2 * x                              # 0.2° at the corner, 2° at ωRC = 10
    Z = _parallel_rc(F, R_HI, C_STRAY) * np.exp(1j * np.radians(lead_deg))
    keep = phase_table_gate(F, Z, load=RESISTIVE_REFERENCE)
    expected = float(np.median(lead_deg[keep]))
    out = resistor_stray_corrected(F, Z)
    assert out.applied
    assert expected > 5e-3                          # control: a lead worth measuring
    assert abs(out.eps_corrected_deg - expected) < 0.05 * expected
    # Mutation-checked: a C from Im(Y)/ω, or from the gated points' phase, returns
    # ≤ 1e-4° here and fails the line above.


@pytest.mark.parametrize("R", [100.0, 1e3, 1e4])
def test_resistor_stray_corrected_low_r_window_empty_bit_identical(R):
    Z = _parallel_rc(F, R, C_STRAY) + 1j * 2.0 * math.pi * F * 1.7e-6   # + lead L
    out = resistor_stray_corrected(F, Z)
    assert out.correction_status == NOT_APPLIED + REASON_WINDOW and not out.applied
    assert out.eps_corrected_deg == out.eps_raw_deg
    assert out.eps_raw_deg == derive_reference_r(F, Z, nominal_ohm=R).eps_deg
    assert math.isnan(out.c_parallel_F)
    # Control: the same stray on a high-R part does fit.
    assert resistor_stray_corrected(F, _parallel_rc(F, R_HI, C_STRAY)).applied


def test_resistor_stray_corrected_inductive_read_refuses():
    # The same |Y| as the R‖C, mirrored to Im Z > 0: only the capacitive-sign test stops
    # the magnitude-only fit from finding a "C" here.
    Z = np.conj(_parallel_rc(F, R_HI, C_STRAY))
    out = resistor_stray_corrected(F, Z)
    assert out.correction_status == NOT_APPLIED + REASON_WINDOW
    assert out.eps_corrected_deg == out.eps_raw_deg
    # Control: the unmirrored read, identical in magnitude, is corrected.
    assert resistor_stray_corrected(F, np.conj(Z)).applied


def test_resistor_stray_corrected_worse_than_raw_falls_back_to_raw():
    # |Z| rolls off like R‖C but the phase sits at -0.1°: the model's phase is not in the
    # data, so subtracting it makes the row worse.
    Z = np.abs(_parallel_rc(F, R_HI, C_STRAY)) * np.exp(-1j * np.radians(0.1))
    out = resistor_stray_corrected(F, Z)
    assert out.correction_status == NOT_APPLIED + REASON_WORSE
    assert out.eps_corrected_deg == out.eps_raw_deg
    # Control: the fit itself ran (a C near the stray, from a full window), so the
    # refusal is the comparison's. (G is biased by the unphysical phase, so C is ~3 % off.)
    assert abs(out.c_parallel_F - C_STRAY) / C_STRAY < 0.1
    assert out.n_window >= 3
    # ... and the true R‖C phase on the same |Z| is corrected.
    assert resistor_stray_corrected(F, _parallel_rc(F, R_HI, C_STRAY)).applied


def test_resistor_stray_corrected_fewer_than_three_resistive_points_refuses_g():
    f = np.geomspace(2e5, 30.0, 40)                 # stops just below a 41 Hz corner
    Z = _parallel_rc(f, 300e6, 13e-12)
    assert parallel_resistance(f, Z).n_used < 3     # precondition
    out = resistor_stray_corrected(f, Z)
    assert out.n_points > 0
    assert out.correction_status == NOT_APPLIED + REASON_G
    assert out.eps_corrected_deg == out.eps_raw_deg
    assert math.isnan(out.current_steps)
    # Control: the same part on a grid reaching below the corner is not refused for G.
    full = resistor_stray_corrected(F, _parallel_rc(F, 300e6, 13e-12))
    assert full.correction_status != NOT_APPLIED + REASON_G


def test_resistor_stray_corrected_no_gated_points_is_not_spelled_corrected():
    Z = -_parallel_rc(F, R_HI, C_STRAY)             # Re Z < 0 everywhere
    out = resistor_stray_corrected(F, Z)
    assert out.correction_status == NOT_APPLIED + REASON_NO_RAW
    assert out.n_points == 0 and math.isnan(out.eps_corrected_deg)
    # Control: the sign-corrected read is gated and corrected.
    assert resistor_stray_corrected(F, -Z).applied


def test_resistor_stray_corrected_keep_must_be_the_raw_gate():
    Z = _parallel_rc(F, R_HI, C_STRAY)
    gate = phase_table_gate(F, Z, load=RESISTIVE_REFERENCE)
    assert resistor_stray_corrected(F, Z, gate) == resistor_stray_corrected(F, Z)
    other = gate.copy()
    other[np.flatnonzero(gate)[0]] = False
    with pytest.raises(ValueError, match="raw row's gate"):
        resistor_stray_corrected(F, Z, other)


def test_resistor_stray_corrected_takes_the_worst_c_edge():
    rng = np.random.default_rng(3)
    Z = _parallel_rc(F, R_HI, C_STRAY) * (1 + 5e-3 * rng.standard_normal(F.size))
    out = resistor_stray_corrected(F, Z)
    assert out.applied and out.c_rel_scatter > 0
    G = 1.0 / parallel_resistance(F, Z).R_ohm
    keep = phase_table_gate(F, Z, load=RESISTIVE_REFERENCE)
    C, s = out.c_parallel_F, out.c_rel_scatter
    edges = [stray_floor._median_abs_residual_deg(F, Z, keep, G, c)
             for c in (C * (1 - s), C, C * (1 + s))]
    assert out.eps_corrected_deg == max(edges)
    # Control: the band matters, so mid-C alone would have under-stated the floor.
    assert max(edges) > edges[1]


def test_resistor_stray_corrected_steps_follow_parallel_r_and_excitation():
    Z = _parallel_rc(F, R_HI, C_STRAY)
    out = resistor_stray_corrected(F, Z)
    assert out.current_steps == current_steps(out.R_parallel_ohm)
    assert abs(out.current_steps - 0.010 / (R_HI * 4.94e-12)) < 1e-6 * out.current_steps
    # Control: ten times the excitation, ten times the steps.
    hi = resistor_stray_corrected(F, Z, excitation_V=0.100)
    assert math.isclose(hi.current_steps, 10 * out.current_steps)


# ── §3.2 capacitor bins ───────────────────────────────────────────────────────

def test_capacitor_rows_bins_match_derive_phase_table_point_for_point():
    Z = _capacitor(F, R_s=7.7, L=1.73e-6)
    k = 30
    Z[k] = complex(-Z[k].real, Z[k].imag)           # wrong quadrant; |Z| (slope) unchanged
    bins = capacitor_rows(F, Z, 7.7, 1.73e-6)
    z_dec, e_dec = derive_phase_table(F, Z, load=CAPACITIVE_REFERENCE)
    assert [b.z_ohm for b in bins] == z_dec
    assert [b.eps_raw_deg for b in bins] == e_dec
    # Points per bin, counted by construction: every point but the injected one, by decade.
    decades = np.floor(np.log10(np.abs(Z))).astype(int)
    expected = {int(d): int(np.count_nonzero(decades == d)) for d in set(decades.tolist())}
    expected[int(decades[k])] -= 1
    assert [b.n_points for b in bins] == [expected[d] for d in sorted(expected)]
    # Control: the injected point is really excluded (the totals differ by exactly one).
    assert sum(b.n_points for b in bins) == F.size - 1


def test_capacitor_rows_zero_short_series_column_equals_raw():
    Z = _capacitor(F, R_s=7.7, L=1.73e-6)
    bins = capacitor_rows(F, Z, 0.0, 0.0)
    assert all(b.correction_status == STATUS_SERIES_CORRECTED for b in bins)
    assert [b.eps_series_corrected_deg for b in bins] == [b.eps_raw_deg for b in bins]
    # Control: the read's own short moves the HF bin down; LF bins barely move.
    corr = capacitor_rows(F, Z, 7.7, 1.73e-6)
    assert corr[0].eps_series_corrected_deg < corr[0].eps_raw_deg - 0.01
    assert abs(corr[-1].eps_series_corrected_deg - corr[-1].eps_raw_deg) < 1e-3


def test_capacitor_rows_series_correction_recovers_the_part_loss():
    Z = _capacitor(F, tand=1e-3, R_s=7.7, L=1.73e-6)
    true = math.degrees(math.atan(1e-3))
    corr = capacitor_rows(F, Z, 7.7, 1.73e-6)
    assert all(abs(b.eps_series_corrected_deg - true) < 1e-6 for b in corr)
    # Control: raw, the series pair inflates the HF bin well above the part's loss.
    assert corr[0].eps_raw_deg > true + 0.05


@pytest.mark.parametrize("R_short, L_lead", [(None, None), (7.7, None), (None, 1e-6),
                                             (math.nan, 1e-6)])
def test_capacitor_rows_without_short_not_applied_equals_raw(R_short, L_lead):
    Z = _capacitor(F, R_s=7.7, L=1.73e-6)
    bins = capacitor_rows(F, Z, R_short, L_lead)
    assert all(b.correction_status == NOT_APPLIED + REASON_NO_SHORT for b in bins)
    assert all(b.eps_series_corrected_deg == b.eps_raw_deg for b in bins)
    # Control: with both constants it is applied.
    assert capacitor_rows(F, Z, 7.7, 1.73e-6)[0].correction_status == STATUS_SERIES_CORRECTED


def test_capacitor_rows_steps_and_points_counted_per_bin():
    Z = _capacitor(F)
    bins = capacitor_rows(F, Z)
    mag = np.abs(Z)
    decades = np.floor(np.log10(mag)).astype(int)
    for b, d in zip(bins, sorted(set(decades.tolist()))):
        in_bin = mag[decades == d]
        assert b.current_steps == pytest.approx(np.median(0.010 / (in_bin * 4.94e-12)),
                                                rel=1e-12)
        assert b.n_points == in_bin.size
    # 100 pF from 200 kHz: one point in the 1e3 decade, ~2 steps at the 1e9 end.
    assert bins[0].n_points < CAPACITIVE_RESOLVED_MIN_POINTS and bins[0].current_steps > 1e5
    assert bins[-1].current_steps < CAPACITIVE_RESOLVED_MIN_STEPS and bins[-1].n_points >= 1
    assert not bins[0].resolved and not bins[-1].resolved
    # Control: a well-populated, high-step middle bin is resolved.
    mid = [b for b in bins if 1e6 <= b.z_ohm < 1e7][0]
    assert mid.resolved
    assert capacitor_rows(F, Z, excitation_V=0.1)[0].current_steps == pytest.approx(
        10 * bins[0].current_steps)


def test_capacitor_rows_binning_drift_from_derive_phase_table_raises(monkeypatch):
    Z = _capacitor(F)
    assert capacitor_rows(F, Z)                     # control: unpatched, no raise

    def shifted(*a, **k):
        z, e = derive_phase_table(*a, **k)
        return [v * 1.01 for v in z], e

    monkeypatch.setattr(stray_floor, "derive_phase_table", shifted)
    with pytest.raises(RuntimeError, match="derive_phase_table"):
        capacitor_rows(F, Z)


def test_capacitor_rows_no_gated_points_is_empty():
    Z = np.conj(_capacitor(F))                      # Im Z > 0: no capacitive point
    assert capacitor_rows(F, Z, 7.7, 1.7e-6) == ()
    # Control: the unmirrored read has bins.
    assert capacitor_rows(F, np.conj(Z), 7.7, 1.7e-6)
