"""Phase-floor statistics with the reference fixture's own parasitics taken off.

``stray_corrected_phase_floor_spec.md`` §3. Two pure functions, computed *beside* the raw
rows the derive already writes, never instead of them:

- :func:`resistor_stray_corrected` (§3.1). A reference resistor on this fixture is a
  parallel R‖C: the board's stray shunts it, and the raw row's slope gate keeps points up
  to ``ωRC ≈ 1``, so up to ~45° of the *part's own, known* phase is filed as instrument
  error. This fits the stray per read and reduces what is left exactly as the raw row is
  reduced (same gate, same median), so the two numbers stay comparable.
- :func:`capacitor_rows` (§3.2). The raw per-decade bins, unchanged, plus a column with the
  short blank's series pair removed, and the per-bin current-step and point counts the
  "resolved" rule (ruling 3a) reads.

**The C fit is magnitude-only** (``C_i = sqrt(|Y|² − G²)/ω``). A phase-based fit would
absorb the instrument's phase error into C and report a residual of zero, which is the
self-measuring shape (SUBAGENT_RULES §3.1): to first order this one cannot.

**"Not applied" is never spelled like "corrected and unchanged"** (§3.1(a)). Every result
carries a status string; when a correction did not run the corrected value equals raw and
the status says why.

Not here, by operator ruling 3b: the stray-loss ("SD") removal from capacitor rows is
preview only and never feeds a derived number. No I/O, no store, no config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from softae.analysis.eis.calibration_derive import (
    CAPACITIVE_REFERENCE,
    RESISTIVE_REFERENCE,
    derive_phase_table,
    derive_reference_r,
    phase_table_gate,
)
from softae.analysis.eis.envelope import (
    CAPACITIVE_RESOLVED_MIN_POINTS,
    CAPACITIVE_RESOLVED_MIN_STEPS,
)
from softae.analysis.eis.reference_parallel import (
    DEFAULT_EXCITATION_V,
    current_steps,
    parallel_resistance,
)

#: Statuses. A refusal is ``NOT_APPLIED + <reason>``.
STATUS_CORRECTED = "corrected"
STATUS_SERIES_CORRECTED = "series_corrected"
NOT_APPLIED = "not_applied:"
#: Fewer than :data:`MIN_WINDOW_POINTS` points in the C-fit window (low R, inductive read).
REASON_WINDOW = "window<3"
#: No parallel conductance: fewer than three near-resistive points (``parallel_resistance``).
REASON_G = "G<=0"
#: The model made the row worse than raw, so the model is wrong for this read.
REASON_WORSE = "worse_than_raw"
#: The raw row itself is empty (no gated point), so there is nothing to correct beside.
REASON_NO_RAW = "no_raw"
#: No short blank for the capacitor's channel.
REASON_NO_SHORT = "no_short"

#: The C-fit window in ``ωRC``: near and above the corner, where ``|Y|`` carries C.
FIT_WINDOW_WRC = (0.3, 10.0)
#: Points at or above this |Z| sit near the one-step current rail (~2.02 GΩ at 10 mV).
FIT_MAX_Z_OHM = 1e9
MIN_WINDOW_POINTS = 3
#: Re-centring passes of the window on C, after the seed.
FIT_ITERATIONS = 2

_NAN = float("nan")


@dataclass(frozen=True)
class ResistorStrayCorrection:
    """One resistor read: the raw row, its stray-corrected ε (§3.1), and the provenance."""

    #: The raw row, from ``derive_reference_r`` itself (anchor reused per ruling R4).
    eps_raw_deg: float
    #: Equals :attr:`eps_raw_deg` whenever :attr:`correction_status` is not ``corrected``.
    eps_corrected_deg: float
    correction_status: str
    z_at_eps_ohm: float
    #: Gated points the raw row's median ran over (``n_kept``).
    n_points: int
    #: The fitted parallel stray; NaN when the fit did not run. Kept on ``worse_than_raw``.
    c_parallel_F: float = _NAN
    #: ``MAD(C_i)/C`` over the window: the C band the worst edge was taken over.
    c_rel_scatter: float = _NAN
    n_window: int = 0
    R_parallel_ohm: float = _NAN
    #: Current steps the parallel R rests on at the read's excitation.
    current_steps: float = _NAN

    @property
    def applied(self) -> bool:
        return self.correction_status == STATUS_CORRECTED


@dataclass(frozen=True)
class CapacitorBin:
    """One raw per-decade capacitor bin, with its series-corrected ε and resolution."""

    #: The raw bin exactly as ``derive_phase_table`` returns it.
    z_ohm: float
    eps_raw_deg: float
    #: Equals :attr:`eps_raw_deg` under ``not_applied:no_short``.
    eps_series_corrected_deg: float
    correction_status: str
    #: Median over the bin's points of ``current_steps(|Z|)``.
    current_steps: float
    n_points: int

    @property
    def resolved(self) -> bool:
        """Ruling 3a: enough current steps *and* enough points to resolve 0.06°.

        The thresholds are ``envelope``'s, the one definition the 3a rule reads.
        """
        return (self.current_steps >= CAPACITIVE_RESOLVED_MIN_STEPS
                and self.n_points >= CAPACITIVE_RESOLVED_MIN_POINTS)


def _fit_parallel_c(freq: np.ndarray, Zc: np.ndarray, G: float) -> tuple[float, float, int]:
    """``(C, MAD/C, n_window)`` by the magnitude-only per-point C; NaN C when refused.

    Seeded by the median ``C_i`` over points with ``|Y| > 2G`` (well above the corner),
    then the window ``FIT_WINDOW_WRC`` is re-centred on C :data:`FIT_ITERATIONS` times.
    ``Im Z < 0`` is required throughout, so an inductive read refuses rather than fitting.
    """
    omega = 2.0 * math.pi * freq
    with np.errstate(divide="ignore", invalid="ignore"):
        Y_mag = 1.0 / np.abs(Zc)
        C_i = np.sqrt(np.maximum(Y_mag ** 2 - G ** 2, 0.0)) / omega
    usable = (np.isfinite(freq) & (freq > 0) & np.isfinite(Zc.real) & np.isfinite(Zc.imag)
              & (np.abs(Zc) < FIT_MAX_Z_OHM) & (Zc.real > 0) & (Zc.imag < 0)
              & np.isfinite(C_i) & (C_i > 0))
    seed = usable & (Y_mag > 2.0 * G)
    if not np.any(seed):
        return _NAN, _NAN, 0
    C = float(np.median(C_i[seed]))
    lo, hi = FIT_WINDOW_WRC
    for _ in range(FIT_ITERATIONS):
        x = omega * C / G
        window = usable & (x >= lo) & (x <= hi)
        n = int(np.count_nonzero(window))
        if n < MIN_WINDOW_POINTS:
            return _NAN, _NAN, n
        C = float(np.median(C_i[window]))
    s = float(np.median(np.abs(C_i[window] - C))) / C
    return C, s, n


def _median_abs_residual_deg(freq: np.ndarray, Zc: np.ndarray, keep: np.ndarray,
                             G: float, C: float) -> float:
    """``median |angle(Z) + atan(ωC/G)|`` over *keep*: measured minus R‖C model phase."""
    omega = 2.0 * math.pi * freq[keep]
    r = np.angle(Zc[keep], deg=True) + np.degrees(np.arctan(omega * C / G))
    return float(np.median(np.abs(r)))


def resistor_stray_corrected(f, Z, keep=None, *,
                             excitation_V: float = DEFAULT_EXCITATION_V
                             ) -> ResistorStrayCorrection:
    """The §3.1 corrected phase-floor statistic for one reference-resistor read.

    The raw row is ``derive_reference_r``'s own, so ``eps_raw_deg`` and the anchor are
    bit-identical to what the derive files. *keep* is the raw row's gate mask; it is
    recomputed by the same gate here and, if passed, must equal it (``ValueError``
    otherwise), so the corrected median can never run over different points than the raw.

    ε_corr is the largest of the residual medians at ``C(1−s)``, ``C`` and ``C(1+s)``: the
    floor must not be understated. If it exceeds raw the model is wrong for this read and
    the raw value stands, under ``not_applied:worse_than_raw``.
    """
    freq = np.asarray(f, dtype=float)
    Zc = np.asarray(Z, dtype=complex)
    # nominal_ohm only feeds the raw row's R error, which is not used here.
    raw = derive_reference_r(freq, Zc, nominal_ohm=1.0)
    gate = phase_table_gate(freq, Zc, load=RESISTIVE_REFERENCE)
    if keep is not None and not np.array_equal(np.asarray(keep, dtype=bool), gate):
        raise ValueError("keep is not the raw row's gate (phase_table_gate, resistive)")

    def result(status: str, eps: float = raw.eps_deg, **prov) -> ResistorStrayCorrection:
        return ResistorStrayCorrection(raw.eps_deg, eps, status, raw.z_at_eps_ohm,
                                       raw.n_kept, **prov)

    if not raw.n_kept:
        return result(NOT_APPLIED + REASON_NO_RAW)
    par = parallel_resistance(freq, Zc)
    if not par.R_ohm > 0:
        return result(NOT_APPLIED + REASON_G)
    G = 1.0 / par.R_ohm
    prov = {"R_parallel_ohm": par.R_ohm,
            "current_steps": current_steps(par.R_ohm, excitation_V)}
    C, s, n_window = _fit_parallel_c(freq, Zc, G)
    prov["n_window"] = n_window
    # The window admits only C_i > 0, so a fitted C is positive whenever it exists: the
    # spec's "C<=0" refusal is unreachable here and has no branch.
    if n_window < MIN_WINDOW_POINTS:
        return result(NOT_APPLIED + REASON_WINDOW, **prov)
    prov.update(c_parallel_F=C, c_rel_scatter=s)
    eps = max(_median_abs_residual_deg(freq, Zc, gate, G, c)
              for c in (C * (1.0 - s), C, C * (1.0 + s)))
    if eps > raw.eps_deg:
        return result(NOT_APPLIED + REASON_WORSE, **prov)
    return result(STATUS_CORRECTED, eps, **prov)


def _has_short(R_short: float | None, L_lead: float | None) -> bool:
    try:
        return math.isfinite(float(R_short)) and math.isfinite(float(L_lead))
    except (TypeError, ValueError):
        return False


def capacitor_rows(f, Z, R_short: float | None = None, L_lead: float | None = None, *,
                   excitation_V: float = DEFAULT_EXCITATION_V) -> tuple[CapacitorBin, ...]:
    """The §3.2 capacitor bins for one reference-capacitor read.

    The bins are ``derive_phase_table``'s on **raw** Z, and the raw ε is its own output.
    Membership is rebuilt from the same gate and decade rule only to count points and to
    take the series-corrected median over exactly those points; every call checks that
    the rebuilt bins reproduce ``derive_phase_table``'s anchors, and raises if they drift.

    *R_short*/*L_lead* are the channel's short blank from the same derive pass; ``Z_s =
    Z − (R_short + jωL_lead)``. Either one absent or non-finite → the series column is the
    raw value, status ``not_applied:no_short``.
    """
    freq = np.asarray(f, dtype=float)
    Zc = np.asarray(Z, dtype=complex)
    z_raw, eps_raw = derive_phase_table(freq, Zc, load=CAPACITIVE_REFERENCE)
    # The capacitive gate demands finite Z, Re Z > 0 and Im Z < 0, so every point it
    # keeps has a finite loss angle: this is derive_phase_table's mask exactly.
    ok = phase_table_gate(freq, Zc, load=CAPACITIVE_REFERENCE)
    mag = np.abs(Zc[ok])
    decade = np.floor(np.log10(mag)).astype(int)
    members = [decade == d for d in sorted(set(decade.tolist()))]
    anchors = [float(np.median(mag[m])) for m in members]
    if anchors != z_raw:
        raise RuntimeError("capacitor_rows: bins no longer reproduce derive_phase_table's "
                           f"({anchors} vs {z_raw})")

    series = _has_short(R_short, L_lead)
    if series:
        Zs = Zc[ok] - (float(R_short) + 1j * 2.0 * math.pi * freq[ok] * float(L_lead))
        with np.errstate(divide="ignore", invalid="ignore"):
            eps_s = np.degrees(np.arctan(np.abs(Zs.real) / np.abs(Zs.imag)))
    status = STATUS_SERIES_CORRECTED if series else NOT_APPLIED + REASON_NO_SHORT

    bins = []
    for m, z, e in zip(members, z_raw, eps_raw):
        steps = [current_steps(v, excitation_V) for v in mag[m]]
        bins.append(CapacitorBin(
            z_ohm=z, eps_raw_deg=e,
            eps_series_corrected_deg=float(np.median(eps_s[m])) if series else e,
            correction_status=status,
            current_steps=float(np.median(steps)),
            n_points=int(np.count_nonzero(m))))
    return tuple(bins)
