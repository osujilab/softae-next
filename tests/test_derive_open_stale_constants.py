"""The newest open blank decides a channel's shunt constants, not only its verdict.

Rows reach ``derive_calibration`` oldest first and the newest wins by dict assignment.
``open_usable`` always followed the newest open, but ``C_stray_F`` and ``G_fixture``
were only ever set, never cleared, so an unusable newest open left an older open's
constants sitting beside ``open_usable = False``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.calibration_derive import OPEN_VERDICT_BAND_LO_HZ
from softae.analysis.eis.envelope import instrument_envelope
from softae.analysis.eis.settings import DEFAULT_BLANK_OVER_FRAC, eis_settings
from softae.workflows.commissioning import AcquiredSpectrum, derive_calibration

# Where the unusable open's |Z| meets the ceiling: ~40 % of the judged band lies below it.
_UNUSABLE_CROSSING_HZ = 2.2e3


def _freqs(n: int = 45) -> np.ndarray:
    return np.logspace(math.log10(200_000), math.log10(1.2), n)


def _usable_open(channel: int) -> AcquiredSpectrum:
    # 1 nF stays under the magnitude ceiling across the band, so the open is usable.
    # The 0.05 loss tangent gives it a conductance, so both C_stray and G_fixture are
    # derived and both can be seen to persist or clear.
    f = _freqs()
    omega_C = 2 * np.pi * f * 1e-9
    return AcquiredSpectrum(channel, f, 1.0 / (0.05 * omega_C + 1j * omega_C),
                            electrode_mode="two")


def _unusable_open(channel: int) -> AcquiredSpectrum:
    # The capacitance is derived from the *configured* [eis.instrument] z_max_ohm, read
    # the way derive_calibration reads it, so |Z| crosses the ceiling at ~2.2 kHz and
    # ~40 % of the judged band (f >= 100 Hz) is over range whatever the ceiling is set
    # to. A fixed capacitance was pinned to one ceiling (0.5 pF for 1.4456e8 Ohm) and
    # turned usable when the ceiling was raised. The fixture guard test below checks
    # the fraction against the refusal threshold, so a gate change fails by name.
    f = _freqs()
    C = 1.0 / (2 * np.pi * _UNUSABLE_CROSSING_HZ * instrument_envelope().z_max_ohm)
    return AcquiredSpectrum(channel, f, 1.0 / (1j * 2 * np.pi * f * C),
                            electrode_mode="two")


def test_unusable_open_fixture_over_range_beyond_refusal_fraction():
    acq = _unusable_open(3)
    band = acq.freq_hz >= OPEN_VERDICT_BAND_LO_HZ
    over = float(np.mean(np.abs(acq.Z[band]) > instrument_envelope().z_max_ohm))
    refusal = max(eis_settings().gates.blank_over_frac, DEFAULT_BLANK_OVER_FRAC)

    assert over > refusal + 0.02, (
        f"_unusable_open is only {over:.0%} over the configured ceiling in the judged "
        f"band, not clearly above the refusal fraction {refusal:.0%}: the fixture no "
        "longer builds an unusable open, so the newest-wins tests below are vacuous. "
        "Move _UNUSABLE_CROSSING_HZ up.")


class TestOpenBlankNewestWins:
    def test_derive_open_usable_then_unusable_clears_stray_constants(self):
        cal = derive_calibration({"blank_open": [_usable_open(3), _unusable_open(3)]})

        assert cal.open_usable[3] is False
        assert 3 not in cal.C_stray_F
        assert 3 not in cal.G_fixture

    def test_derive_open_unusable_then_usable_keeps_usable_constants(self):
        cal = derive_calibration({"blank_open": [_unusable_open(3), _usable_open(3)]})
        alone = derive_calibration({"blank_open": [_usable_open(3)]})

        assert cal.open_usable[3] is True
        assert cal.C_stray_F[3] == pytest.approx(1e-9, rel=1e-6)
        assert cal.C_stray_F[3] == alone.C_stray_F[3]
        assert 3 in cal.G_fixture

    def test_derive_open_unusable_open_leaves_other_channels_alone(self):
        cal = derive_calibration({"blank_open": [_usable_open(1), _usable_open(3),
                                                 _unusable_open(3)]})

        assert cal.open_usable == {1: True, 3: False}
        assert cal.C_stray_F[1] == pytest.approx(1e-9, rel=1e-6)
        assert 3 not in cal.C_stray_F
