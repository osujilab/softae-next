"""A reference resistor's value with the fixture's parallel stray taken off.

Above ~1e5 Ω this fixture's 10-25 pF stray shunts a reference resistor, so the part as
measured is a parallel R‖C. ``derive_reference_r``'s ``median(Re Z)`` is deliberately
ungated and is pulled far below R by that shunt: on a 1e8 Ω part it reads a few percent
of the marking. For a parallel R‖C, though, ``Re(1/Z) = 1/R`` at every frequency — the
stray only adds to ``Im(1/Z)`` — so the conductance recovers R where the series median
cannot.

Informational only. Nothing derived reads this: it exists for the ``derive`` marking
check, which prints it beside the series figure (``nominal_uncertainty_spec.md`` §9).

A high-valued part is also limited by the instrument's current resolution: at 10 mV the
smallest reportable current step corresponds to about 2 GΩ, so a 300 MΩ reading rests on
about six steps and cannot be resolved better than about 17 %. :func:`current_steps` and
:func:`step_resolution_pct` say how coarse a reading is; the caller decides what that
means for a verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Fewer qualifying points than this and no parallel value is reported.
MIN_PARALLEL_POINTS = 3

#: Above this ``rel_scatter`` the points disagree and the figure is not a reading of the
#: part. Measured 2026-12-08: a no-contact read of a 47 MΩ part scattered 0.73 (and its
#: median still landed 1.9 % from the marking); clean 47 MΩ and 22 MΩ reads 0.023, 0.010.
MAX_PARALLEL_REL_SCATTER = 0.10

#: The smallest current step the potentiostat reports on its lowest current range, in
#: amperes. MEASURED on this rig 2026-12-08, not taken from a datasheet: at 10 mV ac on
#: channel 3, open-circuit and 1 GΩ reads landed on ±2021 and ±2002 MΩ (one step), a
#: 300 MΩ part read 337 MΩ (6 steps) and toggled 289/337 (7/6 steps), and 94, 47 and
#: 22 MΩ parts read on about 21, 43 and 92 steps. One step ⇔ 2023 MΩ at 10 mV, so every
#: resistance the instrument can report there is 2023 MΩ over a whole number. It is a
#: property of the instrument's current range, not of any part.
CURRENT_STEP_A = 4.94e-12

#: The ac excitation the commissioning presets use (``softae_config.toml``: mv_ac = 10).
DEFAULT_EXCITATION_V = 0.010


def current_steps(R_ohm: float, excitation_V: float = DEFAULT_EXCITATION_V) -> float:
    """How many :data:`CURRENT_STEP_A` steps a reading of *R_ohm* at *excitation_V* rests on.

    ``excitation_V / (R_ohm · CURRENT_STEP_A)``: the current the part draws, counted in
    the instrument's smallest reportable steps. NaN for a non-finite or non-positive
    resistance or excitation.
    """
    R, V = float(R_ohm), float(excitation_V)
    if not (math.isfinite(R) and math.isfinite(V) and R > 0 and V > 0):
        return float("nan")
    return V / (R * CURRENT_STEP_A)


def step_resolution_pct(steps: float) -> float:
    """One current step as a percentage of a reading on *steps* steps: ``100 / steps``.

    NaN for a non-finite or non-positive step count.
    """
    n = float(steps)
    if not (math.isfinite(n) and n > 0):
        return float("nan")
    return 100.0 / n


@dataclass(frozen=True)
class ParallelResistance:
    """``1 / median(Re(1/Z))`` over the near-resistive points, and which points those were."""

    R_ohm: float
    n_used: int
    n_total: int
    #: Frequency span of the points used; NaN when none qualified.
    f_lo_hz: float
    f_hi_hz: float
    #: Median absolute deviation of the per-point ``1/Re(1/Z)`` over their median, as a
    #: fraction; NaN when ``R_ohm`` is. The estimator reports it; the caller judges it.
    rel_scatter: float = float("nan")


def _rel_scatter(r: np.ndarray) -> float:
    """``median(|r - median r|) / median r`` — robust, so one stray point cannot set it."""
    mid = float(np.median(r))
    return float(np.median(np.abs(r - mid))) / mid


def parallel_resistance(freq_hz, Z) -> ParallelResistance:
    """The resistance of a part read as a parallel R‖C.

    Points used: finite, ``Re Z > 0`` and ``|Im Z| <= |Re Z|`` — within 45° of resistive,
    where a phase error costs the conductance least. Above that, ``Re(1/Z)`` is the
    small real part of a mostly-capacitive admittance, and a degree of instrument phase
    error moves it by a large fraction. ``R_ohm`` is NaN when fewer than
    :data:`MIN_PARALLEL_POINTS` qualify or the median conductance is not positive.
    ``R_ohm`` is returned whatever the points' ``rel_scatter``: judging it against
    :data:`MAX_PARALLEL_REL_SCATTER` is the caller's decision.
    """
    freq = np.asarray(freq_hz, dtype=float)
    Zc = np.asarray(Z, dtype=complex)
    n_total = int(Zc.size)
    used = (np.isfinite(freq) & np.isfinite(Zc.real) & np.isfinite(Zc.imag)
            & (Zc.real > 0) & (np.abs(Zc.imag) <= np.abs(Zc.real)))
    n_used = int(np.count_nonzero(used))
    nan = float("nan")
    if n_used == 0:
        return ParallelResistance(nan, 0, n_total, nan, nan)
    f_lo, f_hi = float(np.min(freq[used])), float(np.max(freq[used]))
    if n_used < MIN_PARALLEL_POINTS:
        return ParallelResistance(nan, n_used, n_total, f_lo, f_hi)
    G_points = (1.0 / Zc[used]).real   # all > 0: Re Z > 0 on every used point
    G = float(np.median(G_points))
    if not G > 0:
        return ParallelResistance(nan, n_used, n_total, f_lo, f_hi)
    return ParallelResistance(1.0 / G, n_used, n_total, f_lo, f_hi,
                              _rel_scatter(1.0 / G_points))
