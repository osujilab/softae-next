"""An open blank is judged over the band its constants are read from, not the sweep floor.

``derive_open`` used to count every finite point. A correct 9-26 pF open on this fixture
crosses the magnitude ceiling below about 122 Hz (9 pF) or 42 Hz (26 pF), so the
over-range fraction measured how far down the preset reached and how small the channel's
capacitance was — and refused correct opens on the Extended and Longest presets — while
``derive_open_constants`` reads the stray only from 100 Hz upward. The verdict now judges
``f >= OPEN_VERDICT_BAND_LO_HZ``, the same floor the constants use.

Every test passes the envelope and the gates explicitly, so none silently tracks the
operator's ``softae_config.toml``. The values mirror that file as of 2026-12-01:
``[eis.instrument] z_max_ohm`` and ``[eis.gates] blank_over_frac`` / ``blank_flip_frac``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from softae.analysis.eis.calibration import derive_open
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.settings import GateSettings

#: ``[eis.instrument] z_max_ohm`` — the phase-verified ceiling.
Z_MAX_OHM = 144560987.92693862
ENVELOPE = InstrumentEnvelope(z_max_ohm=Z_MAX_OHM)
#: ``[eis.gates] blank_over_frac = 0.35``, ``blank_flip_frac = 0.30``.
GATES = GateSettings(blank_over_frac=0.35, blank_flip_frac=0.30)

#: ``[eis_presets.*]``: (npts, f_lo in Hz), all from f_hi = 200 kHz.
PRESETS = {
    "Quick": (27, 6.475),
    "Standard": (34, 3.912),
    "Extended": (53, 1.351),
    "Longest": (39, 0.228),
}


def _grid(npts: int, f_lo: float, f_hi: float = 200_000.0) -> np.ndarray:
    """Descending log grid, as the instrument reports a sweep."""
    return np.logspace(math.log10(f_hi), math.log10(f_lo), npts)


def _capacitor(f: np.ndarray, C: float) -> np.ndarray:
    return 1.0 / (1j * 2 * np.pi * f * C)


def _judge(f: np.ndarray, Z: np.ndarray) -> tuple[bool, float, float]:
    return derive_open(f, Z, envelope=ENVELOPE, gates=GATES)


class TestOpenVerdictBand:
    @pytest.mark.parametrize("preset", sorted(PRESETS))
    def test_derive_open_ideal_9pF_open_usable_on_every_preset(self, preset):
        npts, f_lo = PRESETS[preset]
        f = _grid(npts, f_lo)
        usable, over, flips = _judge(f, _capacitor(f, 9e-12))
        assert usable, f"{preset}: over={over:.3f} flips={flips:.3f}"
        assert flips == 0.0

    def test_derive_open_lower_floor_leaves_verdict_unchanged(self):
        # The same channel, measured once on a sweep that stops at 6.5 Hz and once on
        # one that carries on to 0.23 Hz: the points the second adds are below the band
        # the constants are read from, so they must not move the verdict either.
        upper = _grid(27, 6.475)
        step = upper[0] / upper[1]
        extra = upper[-1] / step ** np.arange(1, 15)
        assert extra[-1] < 0.3
        longer = np.concatenate([upper, extra])

        short_verdict = _judge(upper, _capacitor(upper, 9e-12))
        long_verdict = _judge(longer, _capacitor(longer, 9e-12))
        assert short_verdict == long_verdict
        assert short_verdict[0] is True

    def test_derive_open_over_range_inside_band_refused(self):
        # 0.5 pF crosses the ceiling at about 2.2 kHz, so about 40 % of the 100 Hz-200 kHz
        # band is over range: refused on the band alone, whatever the sweep floor.
        f = _grid(*PRESETS["Quick"])
        usable, over, _flips = _judge(f, _capacitor(f, 0.5e-12))
        assert not usable
        assert over > GATES.blank_over_frac

    def test_derive_open_noise_trace_refused(self):
        rng = np.random.default_rng(7)
        f = _grid(*PRESETS["Standard"])
        Z = rng.normal(0, 1e10, f.size) + 1j * rng.normal(0, 1e10, f.size)
        usable, over, flips = _judge(f, Z)
        assert not usable
        assert over > GATES.blank_over_frac and flips > GATES.blank_flip_frac

    @pytest.mark.parametrize("f_hi", [90.0, 100.0])
    def test_derive_open_fewer_than_two_band_points_refused(self, f_hi):
        # 10 nF sits well under the ceiling everywhere here, so every point outside
        # the band would pass: the refusal is because the band was never reached
        # (90 Hz top) or reached by one point only (100 Hz top), not because of the part.
        f = _grid(20, 1.0, f_hi=f_hi)
        assert int(np.sum(f >= 100.0)) < 2
        assert _judge(f, _capacitor(f, 10e-9)) == (False, 1.0, 1.0)

    def test_derive_open_band_floor_shared_with_constants(self):
        import inspect

        from softae.analysis.eis.calibration_derive import (
            OPEN_VERDICT_BAND_LO_HZ,
            derive_open_constants,
        )

        lo = inspect.signature(derive_open_constants).parameters["lo_hz"].default
        assert lo == OPEN_VERDICT_BAND_LO_HZ == 100.0
