"""``derive_calibration`` writes the stray-corrected columns beside the raw ones.

``stray_corrected_phase_floor_spec.md`` §3 and §5.1, lane L3. Synthetic spectra on the
deployed grid's shape; the asset is saved only under *tmp_path*.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from softae.analysis.eis import stray_floor
from softae.analysis.eis.calibration import (
    derive_phase_table,
    derive_reference_r,
    derive_short,
)
from softae.analysis.eis.calibration_set import load_calibration, save_calibration
from softae.workflows.commissioning import AcquiredSpectrum, derive_calibration

F = np.geomspace(2e5, 1.351, 53)
W = 2.0 * math.pi * F


def _rc(R: float, C: float = 0.0) -> np.ndarray:
    return R / (1.0 + 1j * W * R * C)


def _lossy_cap(C: float = 100e-12, loss_deg: float = 0.5) -> np.ndarray:
    return 1.0 / (W * C * math.tan(math.radians(loss_deg)) + 1j * W * C)


def _acq(ch: int, Z: np.ndarray, mid: int, **kw) -> AcquiredSpectrum:
    return AcquiredSpectrum(ch, F, Z, electrode_mode="two", measurement_id=mid, **kw)


def _artifacts(**kw) -> dict:
    """Short on ch3; 10 MΩ‖12 pF and 1 kΩ on ch3; a capacitor on ch3 and on ch5."""
    return {
        "blank_short": [_acq(3, 0.5 + 1j * W * 4e-6, 1)],
        "reference_r": [_acq(3, _rc(1e7, 12e-12), 10, nominal=1e7, **kw),
                        _acq(3, _rc(1e3), 11, nominal=1e3, **kw)],
        "reference_cap": [_acq(3, _lossy_cap(), 12, nominal=1e-10, **kw),
                          _acq(5, _lossy_cap(), 13, nominal=1e-10, **kw)],
    }


def _by_read(acc, mid: int) -> list[tuple]:
    return [row for row in zip(acc.source_measurement_id, acc.eps_deg,
                               acc.eps_corrected_deg, acc.correction_status,
                               acc.c_parallel_F, acc.current_steps, acc.n_points)
            if row[0] == mid]


def test_derive_stray_floor_writes_both_columns_and_statuses():
    acc = derive_calibration(_artifacts()).phase_acc
    assert acc.has_corrected
    ((_m, raw, corr, status, c_F, steps, pts),) = _by_read(acc, 10)
    assert status == "corrected" and corr < raw and corr < 0.05 < raw
    assert c_F == pytest.approx(12e-12, rel=0.01)
    assert steps == pytest.approx(0.010 / (1e7 * 4.94e-12), rel=0.01) and pts > 0
    ((_m, raw, corr, status, c_F, _s, _p),) = _by_read(acc, 11)
    assert status == "not_applied:window<3" and corr == raw and math.isnan(c_F)
    own, none = _by_read(acc, 12), _by_read(acc, 13)
    assert own and all(r[3] == "series_corrected" for r in own)
    assert none and all(r[3] == "not_applied:no_short" and r[2] == r[1] for r in none)
    assert all(math.isnan(r[4]) and r[5] > 0 and r[6] > 0 for r in own + none)
    # The columns are the L1 functions' own output, with the same-pass short blank.
    R, L = derive_short(F, 0.5 + 1j * W * 4e-6)
    bins = stray_floor.capacitor_rows(F, _lossy_cap(), R, L)
    assert [r[2] for r in own] == [b.eps_series_corrected_deg for b in bins]
    assert [(r[5], r[6]) for r in own] == [(b.current_steps, b.n_points) for b in bins]
    # Control: the series correction moved something, so equality above is not raw=raw.
    assert any(r[2] != r[1] for r in own)


def _raw_columns(cal) -> tuple:
    acc = cal.phase_acc
    return (acc.z_ohm, acc.eps_deg, acc.load_kind, acc.source_measurement_id, acc.load,
            cal.z_min_ohm, cal.z_max_ohm)


def test_derive_stray_floor_raw_columns_are_todays(monkeypatch):
    arts = _artifacts()
    cal = derive_calibration(arts)
    # Today's derive, recomputed independently: one resistive row per resistor, the
    # capacitive per-decade bins on raw Z, sorted by |Z|, window = first/last anchor.
    rows = []
    for acq in arts["reference_r"]:
        ref = derive_reference_r(acq.freq_hz, acq.Z, nominal_ohm=acq.nominal)
        rows.append((ref.z_at_eps_ohm, ref.eps_deg, "resistive", acq.measurement_id))
    for acq in arts["reference_cap"]:
        z, e = derive_phase_table(acq.freq_hz, acq.Z, load="capacitive")
        rows += [(zz, ee, "capacitive", acq.measurement_id) for zz, ee in zip(z, e)]
    rows.sort(key=lambda r: r[0])
    today = (tuple(r[0] for r in rows), tuple(r[1] for r in rows),
             tuple(r[2] for r in rows), tuple(r[3] for r in rows), "capacitive",
             rows[0][0], rows[-1][0])
    assert _raw_columns(cal) == today

    # Control: corrections that move every corrected number leave the raw ones alone —
    # and the patch did reach the derive, or the corrected columns would not move.
    real_r, real_c = stray_floor.resistor_stray_corrected, stray_floor.capacitor_rows
    monkeypatch.setattr(stray_floor, "resistor_stray_corrected", lambda *a, **k:
                        dataclasses.replace(real_r(*a, **k), eps_corrected_deg=99.0))
    monkeypatch.setattr(stray_floor, "capacitor_rows", lambda *a, **k: tuple(
        b.__class__(b.z_ohm, b.eps_raw_deg, 77.0, "x", 1.0, 1) for b in real_c(*a, **k)))
    moved = derive_calibration(arts)
    assert _raw_columns(moved) == today
    assert set(moved.phase_acc.eps_corrected_deg) == {99.0, 77.0}


def test_derive_stray_floor_inherited_short_is_not_the_channels_own():
    cal = derive_calibration(_artifacts(), all_channels=[3, 5], representative_channel=3)
    assert cal.R_short_ohm[5] == cal.R_short_ohm[3]          # ch5 inherits ch3's pair
    assert all(r[3] == "not_applied:no_short" for r in _by_read(cal.phase_acc, 13))
    # Control: the read on the shorted channel is corrected in the same derive.
    assert all(r[3] == "series_corrected" for r in _by_read(cal.phase_acc, 12))


@pytest.mark.parametrize("volts, factor", [(0.1, 10.0), (None, 1.0), (math.nan, 1.0),
                                           (0.0, 1.0)])
def test_derive_stray_floor_steps_at_the_reads_excitation(volts, factor):
    base = derive_calibration(_artifacts()).phase_acc
    acc = derive_calibration(_artifacts(excitation_V=volts)).phase_acc
    for mid in (10, 12):
        for got, ref in zip(_by_read(acc, mid), _by_read(base, mid)):
            assert got[5] == pytest.approx(factor * ref[5], rel=1e-12)
    # The raw statistic never depends on the excitation.
    assert acc.eps_deg == base.eps_deg


def test_derive_stray_floor_round_trips_through_the_asset(tmp_path):
    cal = derive_calibration(_artifacts(), fixture_id="fx")
    path = save_calibration(cal, root=tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "n_points = [" in text and '"' not in text.split("n_points = [")[1].split("]")[0]
    back = load_calibration("fx", root=tmp_path).phase_acc
    assert back.has_corrected
    for key in ("eps_deg", "eps_corrected_deg", "correction_status", "c_parallel_F",
                "current_steps", "n_points"):
        assert repr(getattr(back, key)) == repr(getattr(cal.phase_acc, key)), key
