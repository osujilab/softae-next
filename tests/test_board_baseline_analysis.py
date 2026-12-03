"""``analysis/eis/board_baseline``: every verdict can fire, and the 2 pF rule on real data.

The literals are the stored opens' ``c_bare`` (``derive_open_constants``, 100 Hz–10 kHz)
read ``mode=ro`` from the production store on 2026-12-02, in pF:

* ``SEP17`` — ids 4297–4328 (2026-09-17, RH 51 %).
* ``STRAY`` — mux16 ``C_stray_F`` as of 2026-12-02 15:05, which is the 12-01 set
  (ids 4600–4631) to four decimals.
* ``DEC02`` — ids 4635–4666, run ``20261202T203243Z_commission_blank_open``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from softae.analysis.eis import board_baseline as bb

SEP17 = {1: 10.7477, 2: 12.0619, 3: 12.7481, 4: 14.2736, 5: 13.3293, 6: 13.4652,
         7: 13.0649, 8: 11.5034, 9: 23.7837, 10: 26.7671, 11: 28.1741, 12: 26.8904,
         13: 23.933, 14: 24.9931, 15: 22.8484, 16: 21.5036, 17: 10.3692, 18: 14.4856,
         19: 25.3716, 20: 18.9673, 21: 23.622, 22: 15.0377, 23: 18.9329, 24: 16.8283,
         25: 9.5161, 26: 12.6871, 27: 14.0922, 28: 14.0485, 29: 13.0119, 30: 12.3983,
         31: 10.8431, 32: 11.4814}
STRAY = {1: 10.4598, 2: 11.9955, 3: 12.1275, 4: 13.3595, 5: 12.7659, 6: 12.2152,
         7: 12.5397, 8: 10.7008, 9: 23.9897, 10: 26.4144, 11: 26.2068, 12: 25.8777,
         13: 22.592, 14: 24.4832, 15: 21.8913, 16: 21.1725, 17: 9.9601, 18: 14.3815,
         19: 24.8456, 20: 17.9792, 21: 22.8438, 22: 14.3686, 23: 18.0049, 24: 15.5354,
         25: 9.395, 26: 12.7291, 27: 14.4058, 28: 13.9857, 29: 13.139, 30: 12.6171,
         31: 10.9333, 32: 11.3032}
DEC02 = {1: 10.4326, 2: 11.842, 3: 12.0548, 4: 13.4482, 5: 12.2749, 6: 12.1734,
         7: 12.6062, 8: 10.572, 9: 22.3312, 10: 26.0456, 11: 26.7814, 12: 25.9055,
         13: 23.6058, 14: 24.1955, 15: 22.5542, 16: 20.9468, 17: 9.8222, 18: 13.644,
         19: 24.2899, 20: 17.8941, 21: 22.9405, 22: 14.6446, 23: 18.1976, 24: 16.4645,
         25: 9.3044, 26: 12.5502, 27: 14.318, 28: 13.9606, 29: 12.3082, 30: 11.9337,
         31: 9.9322, 32: 9.8728}
PF = 1e-12


def _inputs(c_bare_pf: dict, stray_pf: dict | None = None) -> list[bb.BaselineInput]:
    stray_pf = STRAY if stray_pf is None else stray_pf
    return [bb.BaselineInput(ch, c * PF, True,
                             None if stray_pf.get(ch) is None else stray_pf[ch] * PF)
            for ch, c in c_bare_pf.items()]


# ── the stored pair ──────────────────────────────────────────────────────────

def test_assess_sep17_against_stray_2pf_flags_none():
    result = bb.assess(_inputs(SEP17))
    assert result.named(bb.DEPARTS) == []
    assert result.counts()[bb.OK] == 32
    assert result.offset_F == pytest.approx(0.518 * PF, abs=0.001 * PF)


def test_assess_sep17_against_stray_1pf_flags_only_ch11():
    """Positive control: the same data and code DO flag at a tighter threshold."""
    assert bb.assess(_inputs(SEP17), threshold_F=1.0 * PF).named(bb.DEPARTS) == [11]


def test_assess_dec02_run_against_stray_2pf_flags_none():
    result = bb.assess(_inputs(DEC02))
    assert result.named(bb.DEPARTS) == []
    assert bb.assess(_inputs(DEC02), threshold_F=1.5 * PF).named(bb.DEPARTS) == [9]


def test_assess_synthetic_3pf_step_one_channel_departs_only_that_channel():
    stepped = {**SEP17, 20: SEP17[20] + 3.0}
    result = bb.assess(_inputs(stepped))
    assert result.named(bb.DEPARTS) == [20]
    (ch20,) = [v for v in result.channels if v.channel == 20]
    assert ch20.d_F == pytest.approx((3.0 + SEP17[20] - STRAY[20] - 0.518) * PF,
                                     abs=0.01 * PF)


def test_assess_against_board_median_would_flag_routing_not_plate():
    """Why the fixture's own channel is the comparison: against the board's median the
    same known-good set departs on most channels (mux group 9-16 sits at 21-28 pF)."""
    median = float(np.median(list(SEP17.values())))
    flat = {ch: median for ch in SEP17}
    assert len(bb.assess(_inputs(SEP17, flat)).named(bb.DEPARTS)) > 16


# ── each verdict fires ───────────────────────────────────────────────────────

def test_assess_missing_stray_one_channel_no_reference_not_ok():
    stray = {**STRAY}
    del stray[5]
    result = bb.assess(_inputs(SEP17, stray))
    assert result.named(bb.NO_REFERENCE) == [5]
    (ch5,) = [v for v in result.channels if v.channel == 5]
    assert ch5.d_F is None and ch5.r_F is None


def test_assess_unusable_read_unusable_open_and_kept_in_report():
    entries = _inputs(SEP17)
    entries[2] = bb.BaselineInput(3, None, False, STRAY[3] * PF)
    result = bb.assess(entries)
    assert result.named(bb.UNUSABLE_OPEN) == [3]
    assert len(result.channels) == 32


def test_assess_two_referenced_channels_uncentred_not_ok():
    result = bb.assess(_inputs({1: SEP17[1], 2: SEP17[2] + 9.0}))
    assert result.offset_F is None
    assert result.named(bb.UNCENTRED) == [1, 2]
    assert result.named(bb.OK) == []


def test_assess_three_referenced_channels_centred():
    result = bb.assess(_inputs({1: SEP17[1], 2: SEP17[2], 3: SEP17[3] + 3.0}))
    assert result.named(bb.DEPARTS) == [3]


@pytest.mark.parametrize("excess, departs", [(0.0, []), (1e-15, [3])])
def test_assess_threshold_boundary_strictly_greater_departs(excess, departs):
    """|d| == threshold is ok; just above departs. Stray 0 keeps r exact in floats."""
    entries = [bb.BaselineInput(1, 0.0, True, 0.0), bb.BaselineInput(2, 0.0, True, 0.0),
               bb.BaselineInput(3, bb.DEPARTURE_THRESHOLD_F + excess, True, 0.0)]
    assert bb.assess(entries).named(bb.DEPARTS) == departs


def test_departure_threshold_is_two_pf():
    assert bb.DEPARTURE_THRESHOLD_F == 2.0e-12


# ── the comparison basis ─────────────────────────────────────────────────────

def _cal(stale: bool, stray: dict | None = None):
    return SimpleNamespace(hardware_hash="abc", created_at="2026-12-02T15:05:49",
                           C_stray_F={k: v * PF for k, v in (stray or STRAY).items()},
                           is_stale=lambda current_hash=None: stale)


def test_reference_from_calibration_missing_every_channel_no_reference():
    ref = bb.reference_from_calibration("mux16", None, "abc")
    assert ref.stray_for(1) == (None, "fixture calibration 'mux16' missing")


def test_reference_from_calibration_stale_every_channel_no_reference():
    ref = bb.reference_from_calibration("mux16", _cal(stale=True), "def")
    stray, note = ref.stray_for(1)
    assert stray is None and "stale" in note and "def" in note


def test_reference_from_calibration_current_channel_absent_named():
    ref = bb.reference_from_calibration("mux16", _cal(False, {1: 10.0}), "abc")
    assert ref.stray_for(1)[0] == pytest.approx(10.0 * PF)
    assert ref.stray_for(2) == (None, "mux16 has no C_stray_F for ch2")
    assert ref.hardware_hash == "abc" and ref.created_at == "2026-12-02T15:05:49"


# ── the estimator on a spectrum ──────────────────────────────────────────────

LENIENT = dict(envelope=SimpleNamespace(z_max_ohm=1e12),
               gates=SimpleNamespace(blank_over_frac=0.5, blank_flip_frac=0.5))


def test_open_from_spectrum_ideal_capacitor_recovers_c():
    f = np.geomspace(2e5, 1.351, 53)
    Z = 1.0 / (1j * 2 * np.pi * f * 15e-12)
    read = bb.open_from_spectrum(4, f, Z, **LENIENT)
    assert read.usable and read.c_bare_F == pytest.approx(15e-12, rel=1e-9)


def test_open_from_spectrum_over_range_band_unusable_c_bare_none():
    f = np.geomspace(2e5, 1.351, 53)
    Z = 1.0 / (1j * 2 * np.pi * f * 15e-12)
    read = bb.open_from_spectrum(4, f, Z, envelope=SimpleNamespace(z_max_ohm=1e3),
                                 gates=LENIENT["gates"])
    assert not read.usable and read.c_bare_F is None and read.over_frac == 1.0
