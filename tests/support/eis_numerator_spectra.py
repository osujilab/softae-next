"""The tilted-tan-δ capacitive sweep the EIS floor-lookup tests share.

Since the admission wave (spec ``eis_value_admission_wave_spec.md`` §4) ε is looked up at
the headroom NUMERATOR's ``|Z|``, not the median's, so a test that means to probe one
impedance has to place the numerator there. A constant ``tan δ`` leaves the numerator to
rounding among equal readings, and the lookup impedance with it; a ``tan δ`` that falls
monotonically toward high f makes the top window's middle point (index ``n − 3``) the
numerator by construction. The real rescaling to ``|Z|`` leaves ``tan δ`` unchanged, so the
decision divides exactly *tand*.
"""

from __future__ import annotations

import numpy as np
import pytest

from softae.analysis.eis.report import headroom_numerator


def numerator_index(n: int = 41) -> int:
    """Where :func:`numerator_spectrum` puts the numerator in an *n*-point sweep."""
    return n - 3


def numerator_spectrum(z_ohm: float, tand: float, n: int = 41, *,
                       tilt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """``(freq, Z)``: 1 Hz–100 kHz, whose headroom numerator reads *tand* at ``|Z| = z_ohm``.

    ``tan δ`` rises by ``tilt·tand`` per decade toward low f (1 % by default). The
    premises are asserted, not assumed: the numerator is the probe point, at the probe
    impedance, and it reads *tand*.
    """
    freq = np.logspace(0.0, 5.0, n)
    i = numerator_index(n)
    t = tand * (1.0 + tilt * (np.log10(freq[i]) - np.log10(freq)))
    Z = 1.0 / (2.0 * np.pi * freq * 1e-10 * (t + 1j))
    Z = Z * (z_ohm / abs(Z[i]))
    num = headroom_numerator(freq, Z)
    assert num is not None and num.i == i and num.z_ohm == pytest.approx(z_ohm, rel=1e-12), (
        "premise: the numerator is the probe point")
    assert num.tand == pytest.approx(tand, rel=1e-12), "premise: it reads tand"
    return freq, Z
