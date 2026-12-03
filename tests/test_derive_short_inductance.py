"""``derive_short``'s lead inductance survives a single wild point.

Short blank 4632 (ch27, 2026-12-02) was a good short — Re Z ≈ 7.45 Ω, Im Z rising to
1.23 Ω at 200 kHz — with one railed point at 21.345 Hz, ``Z = −413608 − 396502j``. The
least-squares slope through the origin let that point alone drive ``L`` to −1.75e-5 H, so
``short_is_plausible`` refused the blank. The fixtures here are synthetic and shaped like
that sweep (27 points, 6.475 Hz – 200 kHz, as the instrument reports them, descending); the
live store is not read. See ``docs/SubAgent docs/short_inductance_fit_spec.md``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.calibration import derive_short, short_is_plausible

R_4632 = 7.45
L_4632 = 1.0e-6
WILD_LF = -413608.0 - 396502.0j     # 4632's point at 21.345 Hz, verbatim


def _sweep(n: int = 27) -> np.ndarray:
    return np.logspace(math.log10(200_000), math.log10(6.475), n)


def _short(R: float = R_4632, L: float = L_4632, n: int = 27):
    f = _sweep(n)
    return f, R + 1j * (2 * np.pi * f) * L


def _least_squares_through_origin(f: np.ndarray, Z: np.ndarray) -> float:
    """The estimator ``derive_short`` used before, kept as the reference for clean data."""
    w = 2 * np.pi * f
    return float(np.sum(w * Z.imag) / np.sum(w ** 2))


def test_derive_short_wild_low_frequency_point_keeps_positive_inductance():
    f, Z = _short()
    Z[np.argmin(np.abs(f - 21.345))] = WILD_LF
    R, L = derive_short(f, Z)
    assert L == pytest.approx(L_4632, rel=1e-9)
    assert R == pytest.approx(R_4632, rel=1e-9)


def test_short_is_plausible_4632_shaped_short_accepted():
    f, Z = _short()
    Z[np.argmin(np.abs(f - 21.345))] = WILD_LF
    ok, reason = short_is_plausible(*derive_short(f, Z))
    assert ok, reason


def test_derive_short_clean_short_exact_inductance():
    for L_true in (4.18e-6, 1.7294984432805884e-06, 9.3e-7):
        _R, L = derive_short(*_short(L=L_true))
        assert L == pytest.approx(L_true, rel=1e-12)


def test_derive_short_noisy_clean_short_matches_least_squares():
    # A clean short with the stored sweeps' ~0.02 Ω scatter: the robust rule and the
    # old least-squares rule must describe the same lead, and both the truth.
    rng = np.random.default_rng(4632)
    f, Z = _short(L=1.73e-6)
    Z = Z + rng.normal(0.0, 0.02, f.size) + 1j * rng.normal(0.0, 0.02, f.size)
    _R, L = derive_short(f, Z)
    assert L == pytest.approx(_least_squares_through_origin(f, Z), rel=0.03)
    assert L == pytest.approx(1.73e-6, rel=0.03)


@pytest.mark.parametrize("wild", [7.45 + 500.0j, 7.45 - 500.0j, 1e9 + 0j])
def test_derive_short_wild_top_frequency_point_inductance_unmoved(wild):
    f, Z = _short()
    Z[np.argmax(f)] = wild
    _R, L = derive_short(f, Z)
    assert L == pytest.approx(L_4632, rel=1e-9)


def test_derive_short_capacitive_trace_inductance_stays_negative():
    # An open read as a short (3487/3488/4583): robust is not the same as forgiving.
    f = _sweep()
    Z = 1.0 / (1j * 2 * np.pi * f * 20e-12)
    _R, L = derive_short(f, Z)
    assert L < 0
    assert not short_is_plausible(*derive_short(f, Z))[0]


def test_derive_short_one_usable_point_inductance_nan():
    f, Z = _short(n=5)
    Z[1:] = np.nan
    R, L = derive_short(f, Z)
    assert R == pytest.approx(R_4632)
    assert math.isnan(L)


def test_derive_short_no_usable_points_both_nan():
    f = _sweep(4)
    R, L = derive_short(f, np.full(4, np.nan, dtype=complex))
    assert math.isnan(R) and math.isnan(L)


def test_derive_short_two_usable_points_finite_inductance():
    f, Z = _short(n=5)
    Z[2:] = np.nan
    _R, L = derive_short(f, Z)
    assert L == pytest.approx(L_4632, rel=1e-9)
