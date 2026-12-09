"""Value admission: the lowest-frequency conductance check and the "not judged" outcome.

``docs/SubAgent docs/eis_value_admission_wave_spec.md`` items 1 and 2, as amended by the
operator rulings of its §10–§12.

**Item 1 is RECORD-ONLY** (§12). A stated value whose fitted *chain* conductance
``1/(R0+R1)`` exceeds :data:`CONDUCTANCE_MARGIN` × the median ``Re Y`` of the three
lowest-frequency points the deciding label used is recorded ``would_refuse`` — and still
stated. Nothing here changes a mode, a σ, a ceiling, a basis, a policy verdict or an
observation: :func:`apply_conductance_check` writes only the five ``conductance_*``
fields, and a failure inside it is recorded, never raised, because a record-only
diagnostic must not be able to take down a read.

**Item 2 is a claim change** (ruled 2026-10-01, F3). A spectrum the regime classifier
labels U for a bad-data reason — any reason outside ``observation.U_SHAPE_REASONS``,
unknown tokens included (fail safe) — is not a measurement: it states neither a value
nor a bound (:func:`not_judged_sigma`). The fit still runs and is kept as evidence.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import structlog

from softae.analysis.eis.report import (
    HEADROOM_REGIME_A_PLATEAU,
    HEADROOM_SWEEP,
    NOT_JUDGED,
    SigmaReport,
)

logger = structlog.get_logger(__name__)

#: Fitted chain conductance over lowest-frequency conductance above which a value
#: would be refused (ruling §10 Q2). A statistic's definition, not a site knob.
CONDUCTANCE_MARGIN = 2.0
#: Points in the lowest-frequency window. Odd, so the median is a measured point.
CONDUCTANCE_WINDOW = 3
#: Median window |phase| at or above which Re Y is phase error, not conductance (§2.3).
CONDUCTANCE_CAPACITIVE_DEG = 80.0

PASSED, WOULD_REFUSE = "passed", "would_refuse"
UNCHECKED, NOT_APPLICABLE = "unchecked", "not_applicable"
#: ``conductance_reason`` tokens for ``unchecked``.
TOO_FEW_FINITE = "fewer_than_3_finite"
NONPOSITIVE = "nonpositive_conductance"
CAPACITIVE = "capacitive_window"
NO_CHAIN = "no_chain_resistance"
ROUTE_A_UNVALIDATED = "route_a_unvalidated"

#: ``SigmaReport.judgement`` tokens.
JUDGED, UNSCREENED = "judged", "unscreened"


class LowFrequencyConductance(NamedTuple):
    """The window's median ``Re Y`` and where it sits; *reason* is ``""`` when usable."""

    g_lo_S: float
    f_hz: float
    reason: str


class ConductanceCheck(NamedTuple):
    check: str
    reason: str = ""
    ratio: float | None = None
    g_lo_S: float | None = None
    f_hz: float | None = None

    def fields(self) -> dict[str, Any]:
        return dict(conductance_check=self.check, conductance_reason=self.reason,
                    conductance_ratio=self.ratio, conductance_g_lo_S=self.g_lo_S,
                    conductance_f_hz=self.f_hz)


#: The record for every report that states no value — the reject path's included.
CHECK_NOT_APPLICABLE = ConductanceCheck(NOT_APPLICABLE)


def lowest_f_conductance(freq: Any, Z: Any) -> LowFrequencyConductance:
    """Median ``Re Y`` over the :data:`CONDUCTANCE_WINDOW` lowest-frequency finite points.

    Sorted ascending first: the statistic must not depend on sweep order. Negative
    ``Re Y`` points are **kept** — dropping them would bias the median upward silently,
    and a non-positive median is evidence of incoherence, not of a tiny conductance.
    """
    f = np.asarray(freq, dtype=float).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):     # non-finite rows drop below
        Y = 1.0 / np.asarray(Z, dtype=complex).ravel()
    ok = np.isfinite(f) & np.isfinite(Y)
    f, Y = f[ok], Y[ok]
    if f.size < CONDUCTANCE_WINDOW:
        return LowFrequencyConductance(math.nan, math.nan, TOO_FEW_FINITE)
    order = np.argsort(f, kind="stable")[:CONDUCTANCE_WINDOW]
    f_w, Y_w = f[order], Y[order]
    mid = int(np.argsort(Y_w.real, kind="stable")[CONDUCTANCE_WINDOW // 2])
    g_lo, f_mid = float(Y_w.real[mid]), float(f_w[mid])
    if not g_lo > 0:
        return LowFrequencyConductance(g_lo, f_mid, NONPOSITIVE)
    if float(np.median(np.abs(np.angle(1.0 / Y_w, deg=True)))) >= CONDUCTANCE_CAPACITIVE_DEG:
        return LowFrequencyConductance(g_lo, f_mid, CAPACITIVE)
    return LowFrequencyConductance(g_lo, f_mid, "")


def conductance_verdict(ratio: float) -> str:
    """``passed`` at or under :data:`CONDUCTANCE_MARGIN`, ``would_refuse`` above it."""
    return WOULD_REFUSE if ratio > CONDUCTANCE_MARGIN else PASSED


def check_conductance(freq: Any, Z: Any, R_chain_ohm: float) -> ConductanceCheck:
    """The check on the CHAIN resistance (§2.2): ``Re Y`` sees the whole series chain."""
    lo = lowest_f_conductance(freq, Z)
    g_lo = lo.g_lo_S if math.isfinite(lo.g_lo_S) else None
    f_hz = lo.f_hz if math.isfinite(lo.f_hz) else None
    R = float(R_chain_ohm)
    ratio = (1.0 / R) / lo.g_lo_S if (R > 0 and math.isfinite(R) and lo.g_lo_S > 0) else None
    if lo.reason:
        return ConductanceCheck(UNCHECKED, lo.reason, ratio, g_lo, f_hz)
    if ratio is None:
        return ConductanceCheck(UNCHECKED, NO_CHAIN, None, g_lo, f_hz)
    return ConductanceCheck(conductance_verdict(ratio), "", ratio, g_lo, f_hz)


def _check_for(sigma: SigmaReport, source: str, f_ok: Any, Z_ok: Any, fit: Any,
               verdict: Any) -> ConductanceCheck:
    if sigma.mode != "value":
        return CHECK_NOT_APPLICABLE
    if source == HEADROOM_REGIME_A_PLATEAU:
        # Ruling §10 Q1: computed over the foot window and recorded, never judged.
        from softae.analysis.eis.regime_route import regime_a_estimates

        est = regime_a_estimates(verdict)
        i = verdict.foot_index
        got = check_conductance(verdict.screen.f[i:], verdict.screen.Z[i:],
                                est.R_fit + est.R_fit_s)
        return got._replace(check=UNCHECKED, reason=ROUTE_A_UNVALIDATED)
    if source != HEADROOM_SWEEP:
        return CHECK_NOT_APPLICABLE                      # a taken regime-B route
    R_chain = float(getattr(fit, "R0", math.nan)) + float(getattr(fit, "R1", math.nan))
    return check_conductance(f_ok, Z_ok, R_chain)


def apply_conductance_check(sigma: SigmaReport, *, source: str, f_ok: Any, Z_ok: Any,
                            fit: Any, verdict: Any, channel: Any = None) -> SigmaReport:
    """*sigma* with the five ``conductance_*`` fields set — and nothing else changed.

    *source* is the deciding label's ``headroom_source``: the sweep's survivors
    (*f_ok*, *Z_ok*) for ``sweep``, the foot window of *verdict* for a taken route A.
    A taken route's ``unrouted`` shadow — the sweep's own claim — is checked as the
    flag-off report would be, so the two stay field-for-field equal; it is not logged.
    """
    unrouted = sigma.unrouted
    if unrouted is not None:
        unrouted = _with_check(unrouted, HEADROOM_SWEEP, f_ok, Z_ok, fit, verdict,
                               channel, log=False)
    return replace(_with_check(sigma, source, f_ok, Z_ok, fit, verdict, channel),
                   unrouted=unrouted)


def _with_check(sigma: SigmaReport, source: str, f_ok: Any, Z_ok: Any, fit: Any,
                verdict: Any, channel: Any, *, log: bool = True) -> SigmaReport:
    try:
        got = _check_for(sigma, source, f_ok, Z_ok, fit, verdict)
    except Exception as exc:  # noqa: BLE001 - a record-only check must never cost a read
        logger.warning("eis_conductance_check_failed", error=repr(exc), channel=channel)
        got = ConductanceCheck(UNCHECKED, f"error:{type(exc).__name__}")
    if log and got.check == WOULD_REFUSE:
        logger.info("eis_conductance_would_refuse", ratio=got.ratio, f_hz=got.f_hz,
                    g_lo_S=got.g_lo_S, regime=sigma.regime, source=source,
                    R_basis=sigma.R_basis, channel=channel,
                    msg="recorded only: the stated value stands (spec §12)")
    return replace(sigma, **got.fields())


# ── Item 2: not judged ───────────────────────────────────────────────────────


def is_not_judged(verdict: Any) -> bool:
    """Bad-data U: every U whose reason is not a recognised *shape*, unknown tokens
    included (fail safe). ``None`` — the classifier failed — is not this."""
    from softae.analysis.eis.observation import U_SHAPE_REASONS
    from softae.analysis.eis.regime import U

    return verdict is not None and verdict.label == U and verdict.reason not in U_SHAPE_REASONS


def judgement_of(verdict: Any) -> tuple[str, str]:
    """``(judgement, judgement_reason)`` from the classifier's verdict; ``None`` (the
    classifier failed) is ``unscreened``, never ``judged``."""
    if verdict is None:
        return UNSCREENED, ""
    if is_not_judged(verdict):
        return NOT_JUDGED, str(verdict.reason)
    return JUDGED, ""


def not_judged_sigma(verdict: Any, R_ohm: float, fit_implied_sigma: float, *,
                     aware: bool, **fields: Any) -> SigmaReport:
    """The statement for a spectrum that is not a measurement: no value, no bound.

    The fit's resistance and the σ it implies are kept as evidence (``R_reported_ohm``,
    ``fit_implied_sigma``), with the model-free cross-check a bound also carries; *fields*
    carries the rest of the fit's provenance. ``rel_uncertainty`` stays NaN: it is the
    uncertainty of a stated value, and there is none. *fit_implied_sigma* is computed by
    the caller: σ from a resistance is the sanctioned route's alone
    (``tests/test_eis_universal_fit_route.py``), never this module's.
    """
    R = float(R_ohm)
    mf = float(fields.get("model_free_R_ohm", math.nan))
    cross = abs(mf - R) / R * 100.0 if (R == R and R > 0 and mf == mf) else math.nan
    return SigmaReport(
        mode=NOT_JUDGED, R_reported_ohm=R, fit_implied_sigma=float(fit_implied_sigma),
        cross_check_pct=cross,
        regime=verdict.label, regime_reason=verdict.reason, regime_aware=aware,
        judgement=NOT_JUDGED, judgement_reason=str(verdict.reason), **fields)


def note_not_judged(sigma: SigmaReport, issues: list[str]) -> None:
    """Append the ``not_judged: <reason>`` issue; the verdict is left alone (§3.3)."""
    if sigma.mode == NOT_JUDGED:
        issues.append(f"not_judged: {sigma.judgement_reason}")
