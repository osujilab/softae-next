"""ε at the reading's ``|Z|``, and the lookup's provenance (admission wave items 3 and 5).

``docs/SubAgent docs/eis_value_admission_wave_spec.md`` §4 and §5.1–5.2. The headroom
divides the numerator point's ``tan δ`` by ε, so ε is looked up at *that* point's
``|Z|`` — not at the spectrum's median ``|Z|``. The median survives only on the exit with
no positive ``tan δ``, where there is no numerator, and says so in ``z_lookup_basis``.

Every spectrum here is built so the numerator and the median sit in **different**
ladder brackets, and each test asserts that premise, so a lookup put back to the median
changes the answer instead of agreeing by accident.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from softae.analysis.eis.calibration import CalibrationSet, PhaseAccuracyTable
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.regime_route import plateau_decision
from softae.analysis.eis.report import (
    Z_LOOKUP_MEDIAN_FALLBACK,
    Z_LOOKUP_NUMERATOR,
    decide_report_mode,
    headroom_numerator,
    sigma_loss_ceiling,
)
from tests.support.eis_numerator_spectra import numerator_index, numerator_spectrum

CELL =CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
NAN = float("nan")

#: Resistive rows whose brackets differ: ``|Z|`` in (1e4, 5e4) reads 0.5°, ``|Z|`` in
#: (5e4, 1e7) reads 3.8° (the pair's max).
LADDER = ((1.0e4, 0.5, "resistive", 1), (5.0e4, 0.5, "resistive", 2),
          (1.0e7, 3.8, "resistive", 3))

#: ``(z, raw ε, corrected ε, kind, id, status, C_parallel, steps, points)`` — the
#: synthetic table of ``test_eis_phase_floor_statistic.py``. Under ``stray_corrected``
#: capacitors 12 (50 steps) and 13 (4 points) are unresolved; 11 is resolved but two
#: decades away from 2e7 Ω, so a lookup there is ``unresolved``.
STAT_ROWS = (
    (1.0e4, 0.20, 0.10, "resistive", 1, "not_applied:window<3", NAN, 2.0e5, 30),
    (1.0e5, 0.90, 0.90, "capacitive", 11, "series_corrected", NAN, 2000.0, 9),
    (1.0e6, 0.50, 0.45, "resistive", 2, "corrected", 8.0e-11, 207.0, 25),
    (1.0e7, 1.50, 1.50, "capacitive", 12, "series_corrected", NAN, 50.0, 9),
    (3.0e7, 1.40, 1.40, "capacitive", 13, "series_corrected", NAN, 500.0, 4),
    (1.0e8, 1.00, 0.40, "resistive", 3, "corrected", 1.26e-11, 22.0, 18),
)

#: Where :func:`_spectrum` puts the numerator: ``tan δ`` falls monotonically with f,
#: so the lowest window median is the top window's and its middle point is index 38 of
#: 41. The median ``|Z|`` is index 20, 2.25 decades higher.
NUM_INDEX = numerator_index(41)


def _ladder_env(rows=LADDER) -> InstrumentEnvelope:
    table = PhaseAccuracyTable(
        z_ohm=tuple(r[0] for r in rows), eps_deg=tuple(r[1] for r in rows),
        load_kind=tuple(r[2] for r in rows),
        source_measurement_id=tuple(r[3] for r in rows))
    return CalibrationSet(fixture_id="lookup", phase_acc=table).envelope(
        InstrumentEnvelope(), statistic="raw")


def _stat_env(statistic: str, *, corrected: bool = True) -> InstrumentEnvelope:
    kw: dict = dict(
        z_ohm=tuple(r[0] for r in STAT_ROWS), eps_deg=tuple(r[1] for r in STAT_ROWS),
        load="capacitive", load_kind=tuple(r[3] for r in STAT_ROWS),
        source_measurement_id=tuple(r[4] for r in STAT_ROWS))
    if corrected:
        kw.update(
            eps_corrected_deg=tuple(r[2] for r in STAT_ROWS),
            correction_status=tuple(r[5] for r in STAT_ROWS),
            c_parallel_F=tuple(r[6] for r in STAT_ROWS),
            current_steps=tuple(r[7] for r in STAT_ROWS),
            n_points=tuple(r[8] for r in STAT_ROWS))
    cal = CalibrationSet(fixture_id="stat", phase_acc=PhaseAccuracyTable(**kw))
    return cal.envelope(InstrumentEnvelope(), statistic=statistic)


def _spectrum(z_num_ohm: float, tand_num: float) -> tuple:
    """A capacitive sweep whose numerator is index :data:`NUM_INDEX` at ``|Z| = z_num``.

    ``tan δ`` rises by 0.25·tand_num per decade toward low f, so the selection is
    decided by construction, not by rounding among equal readings.
    """
    return numerator_spectrum(z_num_ohm, tand_num, tilt=0.25)


def _median_abs_z(Z) -> float:
    return float(np.median(np.abs(Z)))


# ── Item 3: the lookup impedance ─────────────────────────────────────────────


def test_decide_report_mode_floor_looked_up_at_numerator_abs_z():
    env = _ladder_env()
    f, Z = _spectrum(2.5e4, 0.04)
    z_num, z_med = abs(Z[NUM_INDEX]), _median_abs_z(Z)
    assert env.floor_at(z_num).eps_deg == 0.5
    assert env.floor_at(z_med).eps_deg == 3.8, "premise: the median sits in another bracket"

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert d.z_lookup_basis == Z_LOOKUP_NUMERATOR
    assert d.z_lookup_ohm == pytest.approx(z_num, rel=1e-12)
    assert d.floor_eps_deg == 0.5
    assert d.floor_row_ids == env.floor_at(z_num).rows_used == (1, 2)
    assert d.numerator_f_hz == f[NUM_INDEX]


def test_decide_report_mode_numerator_in_other_ladder_band_uses_numerator_floor():
    """The verdict itself follows the lookup: a value at 0.5°, a bound at 3.8°."""
    env = _ladder_env()
    f, Z = _spectrum(2.5e4, 0.04)
    median_headroom = 0.04 / math.tan(math.radians(env.floor_at(_median_abs_z(Z)).eps_deg))
    assert median_headroom < 3.0, "premise: the median's floor would have said bound"

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert d.mode == "value" and d.provisional is False
    assert d.headroom == pytest.approx(0.04 / math.tan(math.radians(0.5)), rel=1e-9)


def test_decide_report_mode_no_positive_tand_median_fallback_basis():
    """No numerator: the floor stays at the median ``|Z|``, and the basis says so."""
    env = _ladder_env()
    f = np.logspace(0.0, 5.0, 41)
    Z = -1j / (2.0 * np.pi * f * 1e-10)                       # tan δ = 0 everywhere
    Z = Z * (2.5e4 / _median_abs_z(Z))
    assert headroom_numerator(f, Z) is None

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert (d.mode, d.provisional, d.z_lookup_basis) == (
        "bound_unqualified", True, Z_LOOKUP_MEDIAN_FALLBACK)
    assert math.isnan(d.headroom) and math.isnan(d.numerator_f_hz)
    assert d.z_lookup_ohm == pytest.approx(2.5e4, rel=1e-12)
    assert d.floor_eps_deg == env.floor_at(2.5e4).eps_deg == 0.5
    assert d.floor_statistic == "raw"
    assert d.floor_class_state == env.class_consistency_state(2.5e4)


def test_sigma_loss_ceiling_eps_follows_numerator_lookup():
    env = _ladder_env()
    f, Z = _spectrum(2.5e4, 0.01)                            # headroom ≈ 1.15: a bound
    z_num = abs(Z[NUM_INDEX])

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)
    ceiling = sigma_loss_ceiling(f, Z, envelope=env, cell=CELL, decision=d)

    assert d.mode == "bound"
    assert ceiling.basis == "loss_at_numerator"
    assert ceiling.eps_rad == math.radians(0.5)
    assert ceiling.eps_rad != pytest.approx(
        math.radians(env.floor_at(_median_abs_z(Z)).eps_deg))
    assert ceiling.eps_z_ohm == pytest.approx(z_num, rel=1e-12)
    assert ceiling.f_hz == f[NUM_INDEX]


def test_plateau_decision_lookup_at_plateau_numerator():
    """Route A decides on the points at and above the foot; ε follows ITS numerator.

    Below the foot sits a spike whose ``tan δ`` is far smaller, so the whole-sweep
    numerator lands there — the plateau's lookup must not.
    """
    env = _ladder_env()
    f, Z = _spectrum(2.5e4, 0.04)
    foot = 8
    Z = Z.copy()
    Z[:foot] = 1.0 / (2.0 * np.pi * f[:foot] * 1e-8 * (1e-4 + 1j))   # the CPE-ish spike
    plateau = headroom_numerator(f[foot:], Z[foot:])
    whole = headroom_numerator(f, Z)
    assert whole.i < foot <= foot + plateau.i, "premise: the sweep numerator is in the spike"
    verdict = SimpleNamespace(screen=SimpleNamespace(f=f, Z=Z), foot_index=foot)

    d = plateau_decision(verdict, envelope=env, cell=CELL, tand_headroom_mult=3.0)

    assert d.z_lookup_basis == Z_LOOKUP_NUMERATOR
    assert d.z_lookup_ohm == pytest.approx(plateau.z_ohm, rel=1e-12)
    assert d.z_lookup_ohm != pytest.approx(whole.z_ohm)
    assert d.z_lookup_ohm != pytest.approx(_median_abs_z(Z[foot:]))
    assert d.floor_eps_deg == env.floor_at(plateau.z_ohm).eps_deg


def test_headroom_numerator_matches_decision_numerator():
    """Indices name the CALLER's arrays, through a shuffle, a NaN and excluded points."""
    env = _ladder_env()
    f, Z = _spectrum(2.5e4, 0.04)
    Z = Z.copy()
    Z[5] = complex(NAN, NAN)
    Z[30] = -Z[30].real + 1j * Z[30].imag                   # tan δ < 0: excluded
    perm = np.random.default_rng(20261209).permutation(f.size)
    f, Z = f[perm], Z[perm]

    num = headroom_numerator(f, Z)
    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert num.n == f.size - 2
    assert (num.f_hz, num.phase_deg, num.k, num.n) == (
        d.numerator_f_hz, d.numerator_phase_deg, d.window, d.n_tand_used)
    assert (f[num.lo], f[num.hi]) == (d.window_f_lo_hz, d.window_f_hi_hz)
    assert f[num.i] == num.f_hz and abs(Z[num.i]) == num.z_ohm == d.z_lookup_ohm
    assert num.n_saturated == d.n_saturated_in_window
    with pytest.raises(ValueError):
        headroom_numerator(f, Z, 4)


# ── Item 5: the statistic and the cross-check state ──────────────────────────


@pytest.mark.parametrize("asked, corrected, published", [
    ("raw", True, "raw"),
    ("stray_corrected", True, "stray_corrected"),
    ("stray_corrected", False, "raw"),          # asked for, absent: never named
])
def test_decide_report_mode_records_envelope_floor_statistic(asked, corrected, published):
    env = _stat_env(asked, corrected=corrected)
    assert env.phase_floor_statistic == published
    f, Z = _spectrum(2.0e6, 0.5)

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert math.isfinite(d.floor_eps_deg), "premise: a floor was found"
    assert d.floor_statistic == published


def test_decide_report_mode_unresolved_class_state_recorded():
    """``unresolved`` at the numerator, where the median has no floor at all."""
    env = _stat_env("stray_corrected")
    f, Z = _spectrum(2.0e7, 0.5)
    z_num = abs(Z[NUM_INDEX])
    assert env.class_consistency_state(z_num) == "unresolved"
    assert env.floor_at(_median_abs_z(Z)).in_band is False, "premise: median past ladder"

    d = decide_report_mode(f, Z, envelope=env, cell=CELL)

    assert math.isfinite(d.floor_eps_deg)
    assert d.floor_class_state == "unresolved"
    assert d.floor_class_provisional is False and math.isnan(d.floor_class_gap_deg)


def test_decide_report_mode_every_exit_records_lookup_provenance():
    """What each early return carries in the three new fields."""
    f, Z = _spectrum(2.5e4, 0.04)

    unavailable = decide_report_mode(f, Z, envelope=_ladder_env(), cell=None)
    assert (unavailable.z_lookup_basis, unavailable.floor_statistic,
            unavailable.floor_class_state) == ("", "", "")

    # A hand-built stand-in that predates ``floor_at`` and the class methods.
    stand_in = SimpleNamespace(phase_noise_measured=True, tand_floor=0.0026,
                               phase_noise_deg=0.149, phase_noise_at_ohm=1e4,
                               phase_noise_valid_at=lambda _z: True)
    legacy = decide_report_mode(f, Z, envelope=stand_in, cell=CELL)
    assert (legacy.z_lookup_basis, legacy.floor_statistic, legacy.floor_class_state) == (
        Z_LOOKUP_NUMERATOR, "", "")

    # No floor at the numerator's |Z| (past the ladder): the lookup was still made.
    f_far, Z_far = _spectrum(1.0e9, 0.04)
    no_floor = decide_report_mode(f_far, Z_far, envelope=_ladder_env(), cell=CELL)
    assert no_floor.mode == "bound_unqualified" and no_floor.floor_row_ids is None
    assert (no_floor.z_lookup_basis, no_floor.floor_statistic,
            no_floor.floor_class_state) == (Z_LOOKUP_NUMERATOR, "raw", "no_coverage")
    assert no_floor.z_lookup_ohm == pytest.approx(1.0e9, rel=1e-12)
