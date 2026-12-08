"""``parallel_resistance``: a stray-shunted reference resistor's R, by conductance.

Pure-function tests on synthetic spectra; no store, no config beyond the preset grid.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.calibration import derive_reference_r
from softae.analysis.eis.reference_parallel import (
    MAX_PARALLEL_REL_SCATTER,
    MIN_PARALLEL_POINTS,
    current_steps,
    parallel_resistance,
    step_resolution_pct,
)


def _deployed_grid() -> np.ndarray:
    """The grid ``softae-commission run`` measures on: its default preset, log-spaced
    high to low as the instrument (and the mock pico, ``mock_espico``) sweeps it."""
    from softae.core.eis_scripts import EISParams
    from softae.tools.commission_run import DEFAULT_PRESET

    p = EISParams.from_preset(DEFAULT_PRESET)
    return np.geomspace(float(p.f_hi), p.f_lo_mHz / 1000.0, int(p.npts))


def _parallel_rc(f: np.ndarray, R: float, C: float) -> np.ndarray:
    return R / (1.0 + 1j * 2.0 * math.pi * f * R * C)


def test_parallel_resistance_pure_resistor_returns_r():
    f = _deployed_grid()
    out = parallel_resistance(f, np.full(f.size, 4.7e3 + 0j))
    assert out.R_ohm == 4.7e3
    assert out.n_used == out.n_total == f.size
    assert (out.f_lo_hz, out.f_hi_hz) == (float(f.min()), float(f.max()))


def test_parallel_resistance_stray_shunted_1e8_recovers_r_where_series_median_does_not():
    f = _deployed_grid()
    # The grid is the real one, not a toy: the default preset's 53 points from 200 kHz.
    assert f.size >= 40 and f.max() >= 1e5
    R, C = 1e8, 15e-12
    Z = _parallel_rc(f, R, C)

    par = parallel_resistance(f, Z)
    series = derive_reference_r(f, Z, nominal_ohm=R).R_ohm

    # Both arms in one test: the conductance recovers R ...
    assert abs(par.R_ohm - R) / R < 1e-3
    # ... and the series median the derive path uses does not (the amendment's reason).
    assert series < 0.5 * R
    # Only points below the RC corner (~106 Hz) are within 45 degrees of resistive.
    corner = 1.0 / (2.0 * math.pi * R * C)
    assert par.f_hi_hz <= corner
    assert 0 < par.n_used < par.n_total == f.size


def test_parallel_resistance_fewer_than_three_points_is_nan():
    f = np.array([10.0, 20.0, 30.0, 40.0])
    Z = np.array([1e6 + 0j, 1e6 + 0j, 1e6 - 5e6j, 1e6 - 5e6j])   # two near-resistive
    out = parallel_resistance(f, Z)
    assert out.n_used == MIN_PARALLEL_POINTS - 1
    assert math.isnan(out.R_ohm)
    assert math.isnan(out.rel_scatter)   # no figure, so no scatter of one
    # Control: one more near-resistive point and the value is reported.
    Z[2] = 1e6 + 0j
    assert parallel_resistance(f, Z).R_ohm == 1e6


def test_parallel_resistance_negative_real_points_excluded():
    f = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    # Three good points; three wrong-quadrant ones that pass the 45-degree test on
    # |Im|/|Re| alone and, admitted, would make the median conductance negative (NaN).
    Z = np.array([2e5 + 0j, 2e5 + 1e3j, 2e5 - 1e3j, -1e3 + 0j, -1e3 + 0j, -1e3 + 0j])
    out = parallel_resistance(f, Z)
    assert out.n_used == 3
    assert abs(out.R_ohm - 2e5) / 2e5 < 1e-3
    assert out.f_hi_hz == 30.0


def test_parallel_resistance_clean_resistor_scatter_near_zero():
    f = _deployed_grid()
    Z = _parallel_rc(f, 1e8, 15e-12)
    out = parallel_resistance(f, Z)
    # Every used point of an R||C carries the same 1/Re(1/Z) = R.
    assert out.rel_scatter < 1e-9
    # Control: the statistic is taken on the parallel figure, not on Re Z — the same
    # points' series readings do spread (stray-shunted toward the 45-degree edge).
    used = (Z.real > 0) & (np.abs(Z.imag) <= np.abs(Z.real))
    re = Z.real[used]
    assert np.median(np.abs(re - np.median(re))) / np.median(re) > 1e-3


def test_parallel_resistance_disagreeing_points_reports_large_scatter():
    f = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    # Five near-resistive points spanning a decade: the no-contact shape.
    Z = np.array([1e6, 2e6, 4e6, 6e6, 1e7], dtype=complex)
    out = parallel_resistance(f, Z)
    # The estimator still returns its number; judging it is the caller's decision.
    assert out.R_ohm == 4e6 and out.n_used == 5
    # MAD = median(|r - 4e6|) = median(3, 2, 0, 2, 6) e6 = 2e6, over 4e6.
    assert out.rel_scatter == 0.5
    assert out.rel_scatter > MAX_PARALLEL_REL_SCATTER
    # Control: the same five points in agreement report no scatter.
    assert parallel_resistance(f, np.full(5, 4e6 + 0j)).rel_scatter == 0.0


# ── current steps: the instrument's resolution at low current ────────────────

def test_current_steps_300_megohm_at_10mV_is_about_six():
    # The rig's 2026-12-08 reads: one step is 2023 MΩ at 10 mV, the 300 MΩ part
    # read 337 MΩ = 2023/6 on every low-frequency point.
    assert abs(current_steps(2023e6 / 6) - 6.0) < 0.01
    assert 6.0 < current_steps(300e6) < 7.0
    assert abs(step_resolution_pct(current_steps(2023e6 / 6)) - 100.0 / 6) < 0.05
    # Control: the open-circuit read (2023 MΩ) is one step, not six.
    assert abs(current_steps(2023e6) - 1.0) < 0.01


def test_current_steps_scales_with_excitation():
    R = 1e8
    assert math.isclose(current_steps(R, 0.100), 10.0 * current_steps(R, 0.010))
    # The default is 10 mV, not 100 mV or 1 V.
    assert current_steps(R) == current_steps(R, 0.010)
    # Control: more resistance, fewer steps (inverse, not proportional).
    assert math.isclose(current_steps(2 * R), current_steps(R) / 2)


@pytest.mark.parametrize("R, V", [(0.0, 0.01), (-1e6, 0.01), (math.nan, 0.01),
                                  (math.inf, 0.01), (1e6, 0.0), (1e6, -0.01),
                                  (1e6, math.nan), (1e6, math.inf)])
def test_current_steps_nonpositive_or_nonfinite_is_nan(R, V):
    assert math.isnan(current_steps(R, V))
    assert math.isnan(step_resolution_pct(current_steps(R, V)))
    # Control: the same call with a finite positive R and V is a number.
    assert math.isfinite(current_steps(1e6, 0.01))


@pytest.mark.parametrize("steps", [0.0, -3.0, math.nan, math.inf])
def test_step_resolution_pct_nonpositive_or_nonfinite_is_nan(steps):
    assert math.isnan(step_resolution_pct(steps))
    # Control: a finite positive count is one step over the reading.
    assert step_resolution_pct(4.0) == 25.0
