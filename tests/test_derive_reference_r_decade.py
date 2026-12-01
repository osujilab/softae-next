"""``derive_reference_r`` reduces over all gated points, not over decade bins.

A flat reference resistor's gated points fall into ``floor(log10|Z|)`` bins by the
accident of where the part sits against a power of ten. The old reduction took a
median of per-decade medians, so a part straddling a boundary averaged its bulk with a
handful of points across it, whatever their counts (the stored 10 MOhm row: 20 points
at 3.53 deg and one at 8.71 deg reduced to 6.12 deg). The statistic is now the median
over every gated point, and the anchor the median ``|Z|`` over the same points.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.calibration import derive_reference_r


def _freqs(n: int) -> np.ndarray:
    """Descending, as the instrument reports them, over the deployed band."""
    return np.logspace(math.log10(200_000.0), math.log10(4.0), n)


def _part(mag: np.ndarray, eps_deg: np.ndarray) -> np.ndarray:
    """A resistor-like Z with the given ``|Z|`` and angular deviation per point."""
    return mag * np.exp(-1j * np.radians(eps_deg))


def _straddling_part(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """34 points just below 1e5 Ohm, then 6 just above it with a larger deviation.

    Near-flat, so the resistive gate keeps every point; *scale* moves the whole part
    without changing its shape.
    """
    n_low, n_high = 34, 6
    mag = np.concatenate([np.full(n_low, 9.9e4), np.full(n_high, 1.02e5)]) * scale
    eps = np.concatenate([np.linspace(0.4, 0.6, n_low), np.full(n_high, 3.0)])
    f = _freqs(n_low + n_high)
    return f, _part(mag, eps)


class TestDeriveReferenceRDecadeBoundary:
    def test_derive_reference_r_straddling_1e5_returns_median_over_all_points(self):
        f, Z = _straddling_part()
        res = derive_reference_r(f, Z, nominal_ohm=1e5)

        assert res.n_kept == res.n_total == Z.size, "fixture must survive the gate"
        eps_all = np.degrees(np.arctan(np.abs(Z.imag) / np.abs(Z.real)))
        assert res.eps_deg == pytest.approx(float(np.median(eps_all)), rel=1e-12)
        assert res.z_at_eps_ohm == pytest.approx(float(np.median(np.abs(Z))),
                                                 rel=1e-12)
        # The bin-median reduction would report the mean of the two bins, ~1.75 deg.
        assert res.eps_deg < 1.0

    def test_derive_reference_r_straddling_part_matches_same_part_inside_one_decade(self):
        f, Z = _straddling_part()
        _f, Z_inside = _straddling_part(scale=0.5)  # 4.95e4 / 5.1e4: one decade
        assert np.all(np.floor(np.log10(np.abs(Z_inside))) == 4)

        straddling = derive_reference_r(f, Z, nominal_ohm=1e5)
        inside = derive_reference_r(f, Z_inside, nominal_ohm=5e4)

        assert straddling.eps_deg == pytest.approx(inside.eps_deg, rel=1e-12)
        assert straddling.z_at_eps_ohm == pytest.approx(2.0 * inside.z_at_eps_ohm,
                                                        rel=1e-12)

    def test_derive_reference_r_lone_point_a_decade_away_reports_the_bulk(self):
        # The shape of stored row 3897 (10 MOhm, ch25): 20 gated points in decade 1e6,
        # one surviving gated point in decade 1e7.
        n_bulk = 20
        bulk_mag = np.linspace(9.60e6, 9.80e6, n_bulk)
        bulk_eps = np.linspace(3.3, 3.75, n_bulk)
        mag = np.concatenate([bulk_mag, [1.005e7]])
        eps = np.concatenate([bulk_eps, [8.714]])
        f = _freqs(n_bulk + 1)
        Z = _part(mag, eps)

        res = derive_reference_r(f, Z, nominal_ohm=1e7)

        assert res.n_kept == res.n_total == Z.size, "the outlier must survive the gate"
        assert np.floor(np.log10(np.abs(Z[-1]))) == 7
        # Median of 21 with one high outlier is the bulk's 11th-smallest point.
        assert res.eps_deg == pytest.approx(float(np.sort(bulk_eps)[10]), rel=1e-9)
        assert res.z_at_eps_ohm == pytest.approx(float(np.sort(bulk_mag)[10]),
                                                 rel=1e-9)
        assert bulk_eps.min() <= res.eps_deg <= bulk_eps.max()
        assert bulk_mag.min() <= res.z_at_eps_ohm <= bulk_mag.max()

    def test_derive_reference_r_single_decade_part_is_unchanged(self):
        # Pre-change values, computed on the bin-median code before this edit:
        #   eps_deg = 0.1935869905687441, z_at_eps_ohm = 9874.999999999998
        # One bin, so the median of bin medians was already the plain median.
        f = _freqs(41)
        mag = np.linspace(9.80e3, 9.95e3, 41)
        eps = np.random.default_rng(7).uniform(0.1, 0.3, 41)
        res = derive_reference_r(f, _part(mag, eps), nominal_ohm=9.9e3)

        assert res.n_kept == res.n_total == 41
        assert res.eps_deg == pytest.approx(0.1935869905687441, rel=1e-12)
        assert res.z_at_eps_ohm == pytest.approx(9874.999999999998, rel=1e-12)
