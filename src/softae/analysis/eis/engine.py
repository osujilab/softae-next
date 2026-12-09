"""One entry point, two engines, one return shape.

``analyze_spectrum`` is the only function the rest of the system needs to know about.
``engine="legacy"`` runs exactly what the rig has always run —
:func:`softae.analysis.circuit_fitting.fit_circuit` and
:func:`~softae.analysis.circuit_fitting.z_to_sigma`, unedited — and wraps the result.
``engine="gated"`` runs the admission gates first, fits only what they admit, and
reports a value or a bound according to what the instrument can actually resolve.

Both return :class:`~softae.analysis.eis.report.SpectrumReport`. That is the point:
the DataStore, the analysis tab and the EIS browser each learn one new type and never
branch on which engine produced it, so flipping ``[eis] engine`` is the entire cutover
and it is reversible per run.

**R18 — a failed gate must surface as a labelled rejection, not a fit with 10³ %
residuals.** So a rejected spectrum is not fitted at all... *while the gates are
enabled*. With ``enabled = false`` the fit still happens, because observing-only mode
must not change behaviour — it exists so the thresholds can be watched, and a mode
that silently stopped fitting would be enforcement wearing an observer's badge.

The route lives here; its arithmetic lives next door in
:mod:`softae.analysis.eis.engine_support`, which holds seven helpers this module calls
and nothing else calls directly — the ``(f, Z)`` convention guarantee, the fixture
correction on bare arrays, the surviving-points repack, the sum-vs-split resistance
decision, the railed-fit demotion, the spectrum fingerprint and the finite-metrics
filter. All seven are re-exported below, so ``engine.<helper>`` still resolves. What
stayed behind stayed for a reason, and that reason is recorded at the two boundaries
it belongs to: ``engine_support``'s own docstring says why ``_legacy_report``,
``_sigma_from_R``, ``analyze_spectrum`` and ``_log_spectrum_metrics`` cannot live
there, and the note on ``__all__`` below says who reaches these names through this
module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import structlog

from softae.analysis.eis.admission import (
    CHECK_NOT_APPLICABLE,
    apply_conductance_check,
    judgement_of,
    not_judged_sigma,
    note_not_judged,
)
from softae.analysis.eis.arc import annotate_arc_closure, arc_closure
from softae.analysis.eis.engine_support import (
    _as_eis,
    _demote_if_railed,
    _finite_metrics,
    _physics_complex,
    _resolve_reported_resistance,
    apply_correction_arrays,
    blocking_open,
    pregate_settings,
    spectrum_key,
)
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.policy import build_context, reduce_gates
from softae.analysis.eis.regime_route import regime_settings
from softae.analysis.eis.report import (
    ARC_OPEN_CEILING,
    CALIBRATION_APPLIED,
    CALIBRATION_NONE,
    CALIBRATION_NOT_CONSULTED,
    CALIBRATION_STALE,
    HEADROOM_REGIME_A_PLATEAU,
    HEADROOM_REGIME_B,
    HEADROOM_SWEEP,
    NOT_JUDGED,
    REGIME_B_ARC_LOWER,
    REGIME_B_FILM_ARC,
    REGIME_B_NO_ARC,
    SigmaCeiling,
    SigmaReport,
    SpectrumReport,
    ceiling_noun,
    decide_report_mode,
    sigma_loss_ceiling,
)
from softae.analysis.eis.settings import eis_settings
from softae.analysis.equilibration import (
    BASIS_FILM_ARC,
    BASIS_FILM_RB,
    BASIS_FILM_UNIDENTIFIED,
)

logger = structlog.get_logger(__name__)

#: Re-exported so ``engine.<helper>`` keeps resolving after the seven moved out for
#: length. They are still *this* module's helpers: it calls them as bare globals, so a
#: test that patches one here still lands, ``tests/test_eis_engine.py`` reaches
#: ``engine_mod._physics_complex`` and imports ``_finite_metrics`` from here,
#: ``tests/test_eis_fitter.py`` imports ``_resolve_reported_resistance`` from here, and
#: ``arc.py`` / ``recommend.py`` / ``shadow_db.py`` name ``engine._demote_if_railed``
#: and ``engine.spectrum_key`` in their prose.
__all__ = [
    "_as_eis",
    "_demote_if_railed",
    "_finite_metrics",
    "_legacy_report",
    "_log_spectrum_metrics",
    "_physics_complex",
    "_resolve_reported_resistance",
    "_sigma_from_R",
    "_two_point_fit",
    "analyze_spectrum",
    "apply_correction_arrays",
    "blocking_open",
    "pregate_settings",
    "spectrum_key",
]

#: What ``fit.estimator`` says when the two-point route produced ``R1``.
#: ``DataStore.record_fit`` reads this off the *fit* — the same deviation
#: ``_arc_columns`` makes, and for the same reason: the label has to survive to a row
#: written by a caller that passes no report.
TWO_POINT = "two_point_debye"


def _cell_fields(cell: CellConstant) -> dict[str, Any]:
    """The seven geometry-provenance fields every :class:`SigmaReport` carries.

    One place rather than two, because :func:`_sigma_from_R` now builds a report on
    **two** paths that both have a cell — the ordinary one, and the bound that
    survives a NaN R₁ — and a second copy of this list is how the two come to disagree
    about which provenance a row carries.
    """
    return dict(
        K_per_cm=cell.K_per_cm,
        K_route=cell.K_route,
        thickness_method=cell.thickness_method,
        electrode_config=cell.electrode_config,
        k_config_factor=cell.k_config_factor,
        config_factor_verified=cell.config_factor_verified,
        re_contact_verified=cell.re_contact_verified,
    )


def _ceiling_eps_deg(ceiling: SigmaCeiling) -> float:
    """The floor a stated loss ceiling widened its reading by, in degrees; else NaN.

    Only ``loss_at_numerator`` carries an ε into its number, so only it is rendered
    with one — an admittance or magnitude ceiling quoted beside a floor would claim a
    provenance it does not have.
    """
    if ceiling.basis != "loss_at_numerator" or not (ceiling.eps_rad == ceiling.eps_rad):
        return float("nan")
    return float(np.degrees(ceiling.eps_rad))


def _sigma_from_R(
    R_ohm: float,
    cell: CellConstant | None,
    *,
    mode: str,
    provisional: bool,
    ceiling: SigmaCeiling,
    phase_headroom: float,
    model_free_R: float,
    R_se: float = float("nan"),
    R_basis: str = "split_bulk",
    rho: float = float("nan"),
    bound_without_fit: bool = False,
) -> SigmaReport:
    # A non-finite resistance is not a small conductivity, it is no conductivity:
    # `cell.sigma(nan)` would return a NaN wearing `mode="value"`, which reads as a
    # measurement to anything that branches on the mode before checking the number.
    if not (R_ohm == R_ohm):
        # …*unless* the ceiling beside it never came from a fit. `bound_without_fit`
        # is set by refusal (a) alone, whose `K·max(Re Y)` is read straight off the
        # admittance, so refusal (b) removing the number does not remove the claim the
        # measurement still supports. Returning "unavailable" here would spell "(b)
        # took the value away, and a true ceiling survives it" with the same token as
        # "there is no cell constant" (`SUBAGENT_RULES` §3.1(a)) — and would throw away
        # the only thing an unclosed arc can honestly say about σ.
        #
        # Narrow on purpose: every other route to a NaN R₁ — a railed fit, a
        # non-converged one — is untouched and still reports "unavailable", so this
        # branch cannot be entered by a path that did not ask for it.
        if (bound_without_fit and cell is not None
                and mode in ("bound", "bound_unqualified")
                and ceiling.value == ceiling.value):
            return SigmaReport(
                mode=mode, upper_bound=ceiling.value,
                upper_bound_f_hz=ceiling.f_hz, upper_bound_basis=ceiling.basis,
                upper_bound_eps_deg=_ceiling_eps_deg(ceiling),
                upper_bound_reason=ceiling.reason,
                provisional=provisional,
                R_reported_ohm=float("nan"), R_reported_se_ohm=float(R_se),
                R_basis=R_basis, rho=rho, model_free_R_ohm=model_free_R,
                phase_headroom=phase_headroom, **_cell_fields(cell),
            )
        return SigmaReport(mode="unavailable", R_reported_ohm=float("nan"),
                           R_reported_se_ohm=R_se, R_basis=R_basis, rho=rho,
                           model_free_R_ohm=model_free_R,
                           phase_headroom=phase_headroom)
    if cell is None:
        return SigmaReport(mode="unavailable", R_reported_ohm=float(R_ohm),
                           R_reported_se_ohm=R_se, R_basis=R_basis, rho=rho,
                           model_free_R_ohm=model_free_R,
                           phase_headroom=phase_headroom)

    cross = float("nan")
    if model_free_R == model_free_R and R_ohm == R_ohm and R_ohm > 0:
        cross = abs(model_free_R - R_ohm) / R_ohm * 100.0

    rel_unc = abs(R_se / R_ohm) if (R_se == R_se and R_ohm not in (0, None)
                                    and R_ohm == R_ohm and R_ohm != 0) else float("nan")

    common = dict(
        R_reported_ohm=float(R_ohm),
        R_reported_se_ohm=float(R_se),
        R_basis=R_basis,
        rho=rho,
        model_free_R_ohm=model_free_R,
        cross_check_pct=cross,
        phase_headroom=phase_headroom,
        **_cell_fields(cell),
    )

    if mode in ("bound", "bound_unqualified"):
        # ``fit_implied_sigma`` costs one call: ``cell`` and ``R_ohm`` are already in
        # scope here, and the pairing used to be discarded. It is the "and the fit says
        # this about the same sample" half that makes a ceiling three decades under the
        # point estimate visible instead of arithmetic a reader has to do.
        return SigmaReport(mode=mode, upper_bound=ceiling.value,
                           upper_bound_f_hz=ceiling.f_hz,
                           upper_bound_basis=ceiling.basis,
                           upper_bound_eps_deg=_ceiling_eps_deg(ceiling),
                           upper_bound_reason=ceiling.reason,
                           fit_implied_sigma=cell.sigma(R_ohm),
                           provisional=provisional, **common)

    # ``provisional`` carries into the value branch too.  A value that merely cleared
    # an *extrapolated* phase floor is still a value taken on trust: the floor it beat
    # was measured three decades away, on a resistive load. Dropping the flag here
    # would make an extrapolated number indistinguishable from a calibrated one.
    return SigmaReport(
        mode="value",
        value=cell.sigma(R_ohm),
        rel_uncertainty=cell.sigma_rel_uncertainty(
            rel_unc if rel_unc == rel_unc else 0.0),
        provisional=provisional,
        **common,
    )


#: Front-2 flag raised when a stated ceiling does not cover the fit-implied σ.
CEILING_BELOW_FIT = "ceiling_below_fit"
#: Front-2 flag raised when a bound states no ceiling at all, carrying the reason (ruling
#: O3) — on ``quality.issues`` beside :data:`CEILING_BELOW_FIT`, the comparable fact about
#: the same ceiling, so it reaches every surface that lists issues. Like that flag it
#: refuses nothing: the verdict is decided before either is appended.
CEILING_UNSTATED = "ceiling_unstated"

#: How far the model-free ``1/max(Re Y)`` may sit **above** the reported resistance
#: before the pair is read as a contradiction rather than as imprecision (T11.46).
#:
#: **One-sided, and the side is not a preference.** ``model_free_r_bulk`` is a LOWER
#: bound on R by construction — ``Re Y`` is non-decreasing in ω, so ``max(Re Y) ≥
#: G_DC`` — and it is measured low: ``admittance.py`` records 9 % low with the plateau
#: in band degrading to 75 % low as it leaves, and ``model_free_R ≤ R1`` holds on 203
#: of 203 stored closed-arc rows. So *below* the reported R it carries no information
#: at all: a **correct** fit of ``reference_spectrum(R_bulk=1e7)`` reports 1.0033e7
#: against a model-free 6.3e4, 159× low, and a two-sided test at this factor would
#: demote it. Above the reported R the same estimator is arithmetically impossible —
#: a lower bound two decades over the number it bounds — which is the only direction
#: that is evidence.
MODEL_FREE_CONTRADICTION = 100.0


def _arc_open_unmild(arc: Any, pregate: Any) -> bool:
    """Refusal (a)'s trigger: did the arc fail to close, *severely*? (T11.46)

    :func:`~softae.analysis.eis.engine_support.blocking_open`'s pair — ``state`` is
    ``OPEN`` and the response at the sweep floor is still essentially capacitive —
    **with its NaN branch inverted**, and the inversion is the whole of the
    difference between the two callers. ``blocking_open`` chooses a *route*, so an
    absent phase conservatively means "take the usual route"; this chooses a *claim
    class*, and there ``state == OPEN`` has already said that R₁ was reached by
    extrapolating off the high-frequency side. An unknown severity cannot turn an
    extrapolation back into a reading.

    ``UNKNOWN`` is never refused: *could not judge* is not *judged open*
    (``SUBAGENT_RULES`` §3.1(a)). Mild-open is exempt — ``phase_low_deg`` finite and
    above ``[eis.pregate] phase_low_max_deg`` (−60°) — because a response already
    two-thirds resistive at the floor is an arc a modestly lower floor would close,
    and on the stored corpus that is 14 of the 87 open rows.
    """
    from softae.analysis.eis.arc import OPEN

    if getattr(arc, "state", None) != OPEN:
        return False
    phase = float(getattr(arc, "phase_low_deg", float("nan")))
    return not (phase == phase and phase > float(pregate.phase_low_max_deg))


def _admittance_ceiling(cell: CellConstant | None, model_free_R: float,
                        loss: SigmaCeiling) -> SigmaCeiling:
    """``σ ≤ K·max(Re Y)`` — refusal (a)'s ceiling, and it never touches the fit.

    ``K / model_free_r_bulk(Z)``, which is ``K·max(Re Y)``: see
    :data:`~softae.analysis.eis.report.ARC_OPEN_CEILING` for why that is an upper
    bound on σ and why the fit cannot supply one here.

    Where a **loss** ceiling is also finite the smaller of the two is reported and
    ``basis`` names the winner. Both are valid ceilings on the same σ, and for a
    ceiling conservatism points down (``SUBAGENT_RULES`` §3.3) — the direction is the
    opposite of a detection floor's, which is exactly the rule §3.3 says must not be
    carried across.

    Only a **stated** loss ceiling competes: a stated basis and a finite, positive
    number. An ``unavailable`` one (no floor past the resistor ladder, no capacitance,
    no numerator) carries a NaN and a reason, and must never displace a ceiling that
    *was* computed — nor may a non-positive number, which is no ceiling on anything.

    Falls back to *loss* — never to a fabricated number — when there is no cell
    constant or no usable ``max(Re Y)``. The caller still forces the bound: a ceiling
    that could not be computed must not promote the row back to ``value``.
    """
    if cell is None or not (model_free_R == model_free_R and model_free_R > 0):
        return loss
    value = cell.sigma(model_free_R)
    if not (value == value):
        return loss
    stated = loss.basis != "unavailable" and np.isfinite(loss.value) and loss.value > 0
    if stated and loss.value < value:
        return loss
    return SigmaCeiling(value=float(value), basis=ARC_OPEN_CEILING)


def _demote_if_undetermined(fit: Any, R: float, R_se: float,
                            model_free_R: float) -> str:
    """Refusal (b): the reported resistance carries no information, so report none.

    Two arithmetic triggers, no tuned threshold on either:

    ``SE ≥ |R|``
        The interval covers zero and therefore both signs, so the number has neither
        magnitude nor sign. On the designed ladder this separates the good rung from
        the collapsed ones by **21 orders** (3e-7 against ~1e15) and fires on 1 of 236
        stored rows carrying an SE — where ``|ρ| ≥ 0.95`` fires on 215 of 236 and
        ``r² < 0.95`` on 207 of 295, which is why neither of those is the test.
    ``model_free_R ≥ 100·|R|``
        A model-free *lower* bound on R sitting two decades above the number reported.
        See :data:`MODEL_FREE_CONTRADICTION` for why this clause is one-sided. It
        covers the case the first misses: ``cov is None`` on the ``legacy_fit_failed``
        fallback, 41 % of one measured run, where there is no SE to compare at all.

    **The shape is** :func:`~softae.analysis.eis.engine_support._demote_if_railed`'s,
    exactly — ``success`` cleared, ``error_msg`` naming the undetermined measurand,
    ``R1`` set to NaN — and the third is not decoration: ``DataStore.record_fit``
    derives σ from ``fit_result.R1`` and never consults ``success``, so a fit left with
    its collapsed R₁ in place would store a conductivity twenty orders out while the
    row beside it said the fit had failed.

    ``parameters``, ``z_fit`` and ``quality`` are untouched, on the same grounds
    ``_demote_if_railed`` leaves them: they are the *evidence* for the demotion.
    """
    if not bool(getattr(fit, "success", False)) or not (R == R):
        return ""

    reason = ""
    if R_se == R_se and abs(R_se) >= abs(R):
        reason = (f"reported resistance {R:.4g} Ω is not determined — its own standard "
                  f"error {R_se:.4g} Ω is at least as large, so the interval covers "
                  f"zero and the value carries neither magnitude nor sign")
    elif (model_free_R == model_free_R and model_free_R > 0
            and model_free_R >= MODEL_FREE_CONTRADICTION * abs(R)):
        reason = (f"reported resistance {R:.4g} Ω is contradicted by the model-free "
                  f"1/max(Re Y) = {model_free_R:.4g} Ω, which is a LOWER bound on R — "
                  f"the two cannot both describe this cell")
    if not reason:
        return ""

    # One string for both the fit's ``error_msg`` and ``quality.issues``, prefix
    # included. ``_demote_if_railed`` returns a bare reason and lets the caller
    # prefix the message, which leaves the *issue* an unlabelled sentence — an
    # operator reading `quality.issues` then sees a claim with no word for what
    # kind of claim it is.
    detail = f"undetermined fit: {reason}"
    fit.success = False
    fit.error_msg = detail
    fit.R1 = float("nan")
    logger.info("eis_split_undetermined", model=getattr(fit, "model_name", "?"),
                r_reported_ohm=float(R), r_se_ohm=float(R_se),
                model_free_R_ohm=float(model_free_R), reason=reason)
    return detail


def _note_sigma_ceiling(sigma: SigmaReport, ceiling: SigmaCeiling,
                        quality: Any) -> None:
    """Log every reported ceiling, and FLAG the ones that sit under the fit.

    ``value < fit_implied_sigma`` is two estimators of two different quantities
    disagreeing — the loss tangent's parallel conductance at one frequency against the
    fit's DC resistance — not evidence the spectrum is bad. So it is a flag on
    ``quality.issues`` and **never a refusing gate**: the verdict is untouched, which
    is the ruling the operator gave ``arc_closure`` on 2026-09-10 for the same reason.
    A gate here would refuse real films over an estimator mismatch.

    A bound with **no** stated ceiling is flagged too (:data:`CEILING_UNSTATED`), with
    the report's own :attr:`~SigmaReport.upper_bound_reason`, so the "why" reaches the
    issue list and this log line rather than only the in-memory report.
    """
    if not sigma.is_bound:
        return
    value, fit = sigma.upper_bound, sigma.fit_implied_sigma
    decades = float("nan")
    if value == value and fit == fit and value > 0 and fit > 0:
        decades = float(np.log10(fit) - np.log10(value))
    logger.info(
        "eis_sigma_ceiling", ceiling_S_per_cm=value, f_hz=ceiling.f_hz,
        c_farad=ceiling.c_farad, basis=ceiling.basis, reason=sigma.upper_bound_reason,
        fit_implied_S_per_cm=fit, decades_below_fit=decades,
    )
    if not np.isfinite(value):
        why = sigma.upper_bound_reason or "reason not recorded"
        quality.issues.append(f"{CEILING_UNSTATED}: σ is a bound with no ceiling — {why}")
        return
    if fit == fit and value < fit:
        quality.issues.append(
            f"{CEILING_BELOW_FIT}: {ceiling_noun(sigma.upper_bound_basis)} {value:.2g} "
            f"S/cm does not cover the fit-implied {fit:.2g} S/cm"
        )


class _LegacyReport(SpectrumReport):
    """A legacy report whose dropped-point count comes from the fitter's own mask.

    :attr:`SpectrumReport.n_dropped` sums ``n_dropped`` over the gate log, and this
    path runs no gates — so it answered ``0`` for every spectrum. That was
    *vacuously* true while ``fit_circuit`` fitted every point it was handed. It
    stopped being true when the finiteness mask landed there: ``ch22_003`` drops one
    non-finite point, its ``FitResult.n_points_dropped`` says ``1``, and the row
    ``_fit_report_columns`` wrote off this property still asserted that none had been
    dropped. A stored zero that used to mean "nothing drops here" now means "one
    point was withheld and this row does not say so", which is worse than absent.

    **Overridden here rather than in** :class:`SpectrumReport` because the two counts
    have different provenance and only this branch may conflate them. The gated
    engine truncates *before* fitting, records every removal in the gate log, and
    hands the fitter data those gates already cleaned — so adding the fitter's own
    mask on top there would double-count, and its counting is deliberately untouched.

    **A subclass rather than a synthesised log entry.** Carrying the number in a
    fabricated ``gate_log`` record would put a gate in the log that never ran, and
    every reader of that column — ``gate_summary``, ``recommend``, the analysis tab —
    would then describe a check this engine does not perform. That trades a wrong
    number for a wrong provenance, which is the worse of the two.

    .. warning::
       **This subclass will not compare equal to a field-identical**
       :class:`SpectrumReport`. A dataclass ``__eq__`` tests
       ``other.__class__ is self.__class__``, so ``legacy_report == SpectrumReport(
       engine="legacy", fit=..., ...)`` is ``False`` no matter how carefully the
       fields are matched. Nothing in the tree compares reports today, which is
       exactly what makes it a trap for whoever writes that comparison first: it
       will present as a *data* mismatch and send them hunting through σ and the
       fit, when it is a *type* mismatch and nothing is wrong with the values.
       ``isinstance`` is unaffected and is what every consumer actually uses.

       **The better home is** ``report.py``: a two-line fallback inside
       :attr:`SpectrumReport.n_dropped` — the gate-log sum when there is a gate log,
       the fit's own count when there is not — removes the subclass and this hazard
       together. It was not done there because at the time of writing that file was
       UNCLAIMED under the shared-tree ownership map, and unclaimed is not free.
       Whoever takes ``report.py`` should collapse this.
    """

    @property
    def n_dropped(self) -> int:
        return int(getattr(self.fit, "n_points_dropped", 0) or 0)


def _legacy_report(
    eis_result: Any, cell: CellConstant | None, model_name: str
) -> SpectrumReport:
    """Exactly the pre-existing behaviour, wrapped in the new return shape."""
    from softae.analysis.circuit_fitting import fit_circuit
    from softae.analysis.quality import grade_fit, quality_config

    fit = fit_circuit(eis_result, model_name)
    # The one behaviour change on this path, and it only ever fires on a fit that
    # was already reporting the model's bound rather than the sample. A converged
    # fit takes the identical route it always has.
    railed = _demote_if_railed(fit)
    arc = annotate_arc_closure(fit, eis_result)
    # The two fit thresholds are read from ``[quality]``. They were not: this call
    # passed neither, so it graded against ``grade_fit``'s defaults — which equal the
    # shipped values exactly, so an operator editing the file saw no effect and no
    # error either, on the engine that is still the default. Resolved per call, like
    # ``eis_settings()`` above and ``quality_config()`` in ``gate_measurement``;
    # ``loader.load`` caches, so the cost is dict lookups.
    thresholds = quality_config()
    quality = grade_fit(getattr(fit, "quality", {}) or {},
                        success=bool(fit.success),
                        min_r_squared=thresholds["min_r_squared"],
                        max_residual_pct=thresholds["max_residual_pct"])
    if railed:
        quality.issues.append(railed)
    if not arc.closed:
        quality.issues.append(arc.detail)

    sigma = SigmaReport(mode="unavailable", R_reported_ohm=float(fit.R1),
                        R_basis="split_bulk")
    if cell is not None and fit.success:
        sigma = SigmaReport(
            mode="value",
            value=cell.sigma(fit.R1),
            R_reported_ohm=float(fit.R1),
            R_basis="split_bulk",
            K_per_cm=cell.K_per_cm,
            K_route=cell.K_route,
            thickness_method=cell.thickness_method,
            electrode_config=cell.electrode_config,
            k_config_factor=cell.k_config_factor,
            config_factor_verified=cell.config_factor_verified,
            re_contact_verified=cell.re_contact_verified,
        )

    # ``gate_log`` stays empty and ``mask`` stays ``None`` — this engine really does
    # run no gates, and saying otherwise is what the subclass above exists to avoid.
    # ``n_dropped`` comes off the fit instead.
    return _LegacyReport(engine="legacy", fit=fit, sigma=sigma, quality=quality,
                         gate_log=(), mask=None, cell=cell,
                         **_calibration_identity(CALIBRATION_NOT_CONSULTED))


def _two_point_fit(eis_result: Any, model_name: str) -> Any | None:
    """``R₁`` from the ideal Debye circle through the two lowest-frequency points.

    Returns ``None`` when the two points do not describe a physical arc, and that is
    the safety property rather than an edge case: a decline falls through to the route
    this engine takes today, so the two-point read can only ever *replace* a fit, never
    fail one.

    **The arithmetic.** A Debye arc is a semicircle centred on the real axis, so two
    points ``(x, y)`` on it — with ``y = −Z″ > 0`` — determine it outright::

        c = [(x₁² + y₁²) − (x₂² + y₂²)] / [2(x₁ − x₂)]        centre
        r = √[(x₁ − c)² + y₁²]                                 radius
        R_series = c − r,   R_bulk = 2r                        the intercepts

    Closed form, three multiplications, no optimiser — against the 87 421 residual
    evaluations the CPE fit spends on the same spectrum before returning nothing.

    **Why the two *lowest* points**, and the risk in it. They are the two nearest the
    end of the arc that was never measured, which is the end ``R₁`` lives at — and they
    are also where this rig is noisiest. That trade is deliberate and it is the reason
    [p35]'s bias measurement, not this docstring, is what licenses the route: on
    truncated arcs the two-point read's median ``R_est/R_true`` is **1.598** against the
    full CPE fit's **2.752**, so the cheap estimator is measurably the *less* biased one
    exactly where it is used.

    **Why it declines rather than clamps.** On a genuinely blocking spectrum the two
    lowest points sit on a near-vertical tail, ``x₁ ≈ x₂``, and the circle through them
    is enormous and meaningless. The physical guards below — a non-negative
    ``R_series`` that does not exceed the smallest measured ``Re Z`` — reject exactly
    that geometry. Returning a confident number there would be the failure [a53] names:
    a biased ``R₁`` flowing through unlabelled.
    """
    from softae.analysis.circuit_fitting import FitResult

    freq, Z = _physics_complex(eis_result)
    order = np.argsort(freq)
    f_s, x, y = freq[order], Z.real[order], -Z.imag[order]
    if f_s.size < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None

    (f1, x1, y1), (f2, x2, y2) = (f_s[0], x[0], y[0]), (f_s[1], x[1], y[1])
    if not (y1 > 0 and y2 > 0) or x1 == x2:
        return None

    centre = ((x1 * x1 + y1 * y1) - (x2 * x2 + y2 * y2)) / (2.0 * (x1 - x2))
    radius = float(np.sqrt((x1 - centre) ** 2 + y1 * y1))
    R_series, R_bulk = float(centre - radius), float(2.0 * radius)

    # The high-frequency intercept of a real arc is non-negative and cannot sit to the
    # right of the smallest resistance actually measured. A blocking tail fails both.
    if not (np.isfinite(R_series) and np.isfinite(R_bulk)) or R_bulk <= 0:
        return None
    if R_series < 0 or R_series > float(np.min(x)):
        return None

    # τ from the same first point, so the reconstructed curve passes through it and the
    # residuals downstream are the honest ones for *this* circle rather than a curve
    # fitted a second time.
    span = x1 - R_series
    if span <= 0:
        return None
    tau = float(y1 / (span * 2.0 * np.pi * f1))
    z_fit = R_series + R_bulk / (1.0 + 1j * 2.0 * np.pi * freq * tau)

    quality: dict[str, float] = {}
    try:
        from softae.analysis.quality import compute_fit_quality

        quality = compute_fit_quality(eis_result, z_fit, n_params=3)
    except Exception:      # noqa: BLE001 - grading must not cost the estimate
        quality = {}

    fit = FitResult(
        model_name=model_name,
        parameters=np.array([R_series, R_bulk, tau], dtype=float),
        R0=R_series, R1=R_bulk, R0_guess=R_series, R1_guess=R_bulk,
        z_indices=[0, 1], z_fit=z_fit, quality=quality,
    )
    # Read by ``DataStore.record_fit`` so the stored row says which estimator produced
    # its ``R1``. Attached to the fit rather than carried on the report because a row
    # can be written with ``report=None``, and an unlabelled epoch is the whole problem.
    fit.estimator = TWO_POINT
    logger.info("eis_two_point_read", channel=getattr(eis_result, "channel", None),
                R_series_ohm=R_series, R_bulk_ohm=R_bulk, tau_s=tau,
                f_low_hz=float(f1))
    return fit


def _log_spectrum_metrics(
    eis_result: Any,
    *,
    freq: np.ndarray,
    Z: np.ndarray,
    quality: Any,
    results: Any,
    mask: np.ndarray,
    enforced: bool,
    report_mode: str,
    fit_ok: bool,
) -> None:
    """One ``eis_spectrum_metrics`` line per spectrum, whatever the verdict.

    :func:`~softae.analysis.eis.policy.reduce_gates` logs ``metrics=`` only where a
    spectrum *fails*, so a shadow run records the failing tail and nothing else — and a
    fence placed on a sample of rejects is a percentile of the wrong population. This
    is the pass side, and the arming decision in ``docs/SHADOW_CAMPAIGN.md`` §8 is the
    thing it exists to supply evidence for.

    Emitted from here rather than from inside the reduction because ``r_squared`` and
    ``residual_rms_pct`` are merged into ``quality.metrics`` *after* ``reduce_gates``
    returns: an event raised one frame earlier could never carry them, and half the
    recommendable keys live in ``[quality]``.

    Purely additive — no verdict, σ, mask or return value depends on it, **and that is
    enforced rather than asserted.** Everything below runs inside a guard, because a
    spectrum is expensive and irreplaceable: it came off real hardware, in a well that
    is now used up. Losing one to a defect in its own telemetry would be the same
    mistake ``run_gates`` refuses when it says a broken gate must not discard a
    measurement. A record that cannot be built is a record not written, and the
    analysis carries on returning exactly what it would have returned anyway.
    """
    try:
        surviving = np.asarray(mask, dtype=bool)
        n_surviving = int(surviving.sum())
        logger.info(
            "eis_spectrum_metrics",
            spectrum_key=spectrum_key(getattr(eis_result, "channel", None), freq, Z),
            channel=getattr(eis_result, "channel", None),
            verdict=str(getattr(quality.verdict, "value", quality.verdict)),
            enforced=bool(enforced),
            report_mode=str(report_mode),
            fit_ok=bool(fit_ok),
            n_surviving=n_surviving,
            n_dropped=int(surviving.size - n_surviving),
            gates_run=[str(r.name) for r in results],
            gates_failed=[str(r.name) for r in results if not r.passed],
            metrics=_finite_metrics(getattr(quality, "metrics", None)),
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never cost a spectrum
        try:
            logger.warning("eis_spectrum_metrics_failed", error=str(exc),
                           msg="metrics event not emitted; the analysis is unaffected, "
                               "but this spectrum is missing from any later threshold "
                               "recommendation")
        except Exception:  # noqa: BLE001 - the logger itself is what failed
            pass


def _resolved_calibration(fixture_cfg: Any) -> Any:
    """This fixture's calibration, from the cache ``resolve_correction`` already keeps.

    Deliberately **the same dict** rather than a second cache of our own. ``fixture.py``
    is another concern's file, so a public accessor cannot be added there; a private
    cache here would not be emptied by
    :func:`~softae.analysis.eis.fixture.clear_calibration_cache`, and an envelope
    surviving a cache clear is a stale measurement wearing a fresh one's clothes.

    ``resolve_calibration`` — never ``load_calibration`` — because it is the one that
    drops the constants when the hardware hash has moved. A stale set then returns an
    empty ``phase_acc`` and a NaN window, ``CalibrationSet.envelope``'s two guards leave
    the base envelope untouched, and the degradation to the configured estimate *with
    its ``measured = False`` flags intact* comes for free.
    """
    from softae.analysis.eis import fixture as fixture_mod
    from softae.analysis.eis.calibration import hardware_hash, resolve_calibration

    key = (str(getattr(fixture_cfg, "fixture_id", "default") or "default"),
           hardware_hash())
    if key not in fixture_mod._CAL_CACHE:
        fixture_mod._CAL_CACHE[key] = resolve_calibration(key[0])
    return fixture_mod._CAL_CACHE[key]


def _calibration_identity(state: str, hardware_hash: str = "",
                          stale_reason: str = "") -> dict[str, str]:
    """The three :class:`SpectrumReport` fields naming the calibration in force."""
    return {"calibration_state": state, "calibration_hash": hardware_hash,
            "calibration_stale_reason": stale_reason}


def _calibration_in_force(fixture_cfg: Any, calibration: Any, *,
                          consulted: bool) -> tuple[Any, dict[str, str]]:
    """The calibration this analysis uses, and its identity for the report.

    Resolved once and handed to both of its consumers — the envelope and the fixture
    correction — so the identity recorded is the set they used, not a second lookup
    that could disagree with it. *consulted* is false when the caller supplied both
    ``envelope=`` and ``correction=``: nothing reads a calibration then, and resolving
    one only to record it would name a set that decided nothing.

    A stale set is told from a fresh one by ``stale_reason``, which only
    ``resolve_calibration`` sets, and only on the copy whose constants it dropped.
    """
    if not consulted:
        return calibration, _calibration_identity(CALIBRATION_NOT_CONSULTED)
    cal = calibration if calibration is not None else _resolved_calibration(fixture_cfg)
    if cal is None:
        return None, _calibration_identity(CALIBRATION_NONE)
    reason = str(getattr(cal, "stale_reason", "") or "")
    return cal, _calibration_identity(
        CALIBRATION_STALE if reason else CALIBRATION_APPLIED,
        str(getattr(cal, "hardware_hash", "") or ""), reason)


def _resolved_envelope(fixture_cfg: Any, *, role: str, calibration: Any = None) -> Any:
    """The commissioned envelope where one exists, the configured estimate otherwise.

    ``CalibrationSet.envelope()`` had **zero call sites in production** until this one:
    the fixture was commissioned, the numbers were on disk and version-controlled, and
    every gate went on reading the configured fallback. This is the wiring.

    An explicit ``envelope=`` argument still wins at the call site above — that is what
    keeps every test injecting its own envelope working, and it is the override a
    caller needs to ask "what would the uncalibrated rig have said?".
    """
    from softae.analysis.eis.envelope import instrument_envelope

    base = instrument_envelope()
    cal = (calibration if calibration is not None
           else _resolved_calibration(fixture_cfg))
    if cal is None:
        return base
    return cal.envelope(base, role=role)


def _classify_quietly(eis_result: Any, freq: np.ndarray, Z_work: np.ndarray) -> Any:
    """The regime verdict on every corrected point, or ``None`` — never an exception.

    ``None`` means *not classified*, which reports ``regime=""``, never ``U``. The same
    posture as :func:`_log_spectrum_metrics`: a spectrum is irreplaceable, and a defect in
    a shadow must not cost one.
    """
    try:
        from softae.analysis.eis.regime import classify_regime

        return classify_regime(freq, Z_work)
    except Exception as exc:  # noqa: BLE001 - the shadow must never cost a spectrum
        logger.warning("eis_regime_classify_failed", error=str(exc),
                       channel=getattr(eis_result, "channel", None))
        return None


def _sigma_or_nan(cell: CellConstant | None, R: float) -> float:
    """``K/R`` for a positive finite R and a cell; NaN otherwise (both regime routes)."""
    return cell.sigma(R) if (cell is not None and R == R and R > 0) else float("nan")


#: The regime-B outcomes in slice 1's ``regime_mode`` vocabulary (spec §3.2, §3.4). A
#: lower bound is spelled as route A's foot lower bound — *unavailable* with
#: ``regime_sigma_lower`` — because that is the shape ``observation.py`` already admits
#: as a censored ``lower_bound``; an upper bound is a ``bound``.
_B_MODE = {"value": "value", "upper_bound": "bound", "lower_bound": "unavailable",
           "unavailable": "unavailable"}


def _regime_b_sigma(verdict: Any, today: SigmaReport, *, cell: CellConstant | None,
                    c_cell: float | None, R_engine: float
                    ) -> tuple[SigmaReport | None, SigmaCeiling | None, dict[str, Any],
                               dict[str, Any]]:
    """The regime-B route (slice 2 spec §3.2): ``(report, ceiling, shadow, log)``.

    *shadow* holds the additive ``SigmaReport`` fields and *log* the route's
    ``sigma_regime_shadow`` fields; both are always returned. *report*
    is today's rebuilt around the route's answer, or ``None`` when the route is
    *unavailable* — then today's report stands, flagged only by the shadow fields. σ
    arithmetic stays here (``regime_b`` returns resistances only). A raising route is
    caught here, not by ``_regime_report``, so it cannot cost route A's shadow.
    """
    from dataclasses import replace

    from softae.analysis.eis import regime_b as rb
    from softae.analysis.eis import regime_route as rr

    nan = float("nan")
    try:
        out = rb.regime_b_route(verdict.screen.f, verdict.screen.Z, c_cell=c_cell,
                                has_cell=cell is not None)
        # Identification needs no K (the settle observable is 1/R_f), so without a cell
        # the film is judged as ``film_arc_resistance`` judges it.
        ident = (out.kind if cell is not None
                 else rb.regime_b_kind(out.estimates, has_cell=True)[0])
    except Exception as exc:  # noqa: BLE001 - the shadow must never cost a spectrum
        logger.warning("eis_regime_b_route_failed", error=str(exc), regime=verdict.label,
                       msg="regime-B route not computed; today's report stands")
        shadow = dict(regime_b_mode=rb.UNAVAILABLE, regime_b_detail=rr.B_ROUTE_ERROR,
                      regime_film_basis=BASIS_FILM_UNIDENTIFIED)
        return None, None, shadow, dict(kind=rb.UNAVAILABLE, detail=rr.B_ROUTE_ERROR)
    est = out.estimates
    stated = _sigma_or_nan(cell, out.R_ohm)
    film = ident in (rb.VALUE, rb.LOWER_BOUND)
    shadow = dict(
        regime_b_mode=out.kind, regime_b_detail=out.detail, regime_b_sigma=stated,
        regime_cx_source=est.fit.cx_source if est.fit is not None else "",
        regime_film_R_ohm=est.R_fit if film else nan,
        regime_film_basis=BASIS_FILM_ARC if film else BASIS_FILM_UNIDENTIFIED,
        regime_b_estimates=est,
    )
    log = dict(kind=out.kind, detail=out.detail, sigma=stated, **est.shadow_fields())
    if out.kind == rb.UNAVAILABLE:
        return None, None, shadow, log
    common = dict(
        shadow, value=nan, upper_bound=nan, upper_bound_f_hz=nan,
        upper_bound_basis="unavailable", upper_bound_eps_deg=nan, upper_bound_reason="",
        rel_uncertainty=nan, R_reported_se_ohm=nan,
        rho=nan, cross_check_pct=nan, fit_implied_sigma=_sigma_or_nan(cell, R_engine),
        regime=verdict.label, regime_reason=verdict.reason, regime_mode=_B_MODE[out.kind],
        regime_sigma=nan, regime_sigma_lower=nan, regime_R_foot_ohm=nan,
        regime_route_detail=out.detail, regime_active=True,
    )
    if out.kind == rb.VALUE:
        # Cross-checked against the route's own model-free partner, as route A's value is;
        # a value implies the pair agreed, so R_mf is finite here.
        pair_rel = abs(est.R_fit - est.R_mf) / est.R_fit
        common.update(mode="value", value=stated, regime_sigma=stated,
                      rel_uncertainty=cell.sigma_rel_uncertainty(pair_rel),
                      R_reported_ohm=out.R_ohm, R_basis=REGIME_B_FILM_ARC,
                      cross_check_pct=pair_rel * 100.0)
        ceiling = SigmaCeiling(reason="regime_b_value")
    elif out.kind == rb.UPPER_BOUND:
        # Model-conditional (spec §3.2: the rigorous passive correction is vacuous at
        # f_lo), so provisional, like route A's passive bound. No frequency: Re Z_lo is
        # the median of the three lowest points, not a reading at one.
        common.update(mode="bound", upper_bound=stated, upper_bound_basis=REGIME_B_NO_ARC,
                      provisional=True, R_reported_ohm=out.R_ohm, R_basis=REGIME_B_NO_ARC,
                      regime_sigma=stated)
        ceiling = SigmaCeiling(value=stated, basis=REGIME_B_NO_ARC)
    else:
        common.update(mode="unavailable", provisional=False, regime_sigma_lower=stated,
                      regime_R_foot_ohm=out.R_ohm, R_reported_ohm=out.R_ohm,
                      R_basis=REGIME_B_ARC_LOWER)
        ceiling = SigmaCeiling(reason=f"regime_b_{out.detail}")
    return replace(today, **common), ceiling, shadow, log


def _regime_a_sigma(verdict: Any, today: SigmaReport, *, cell: CellConstant | None,
                    envelope: Any, tand_headroom_mult: float,
                    R_engine: float) -> tuple[SigmaReport, SigmaCeiling, dict[str, Any]]:
    """The regime-A route's report (spec §4) built over *today*'s, plus its log fields.

    σ arithmetic stays here — ``regime_route`` returns resistances only, because
    ``engine.py`` is the module sanctioned to divide K by R.
    """
    from dataclasses import replace

    from softae.analysis.eis import regime_route as rr

    est = rr.regime_a_estimates(verdict)
    plateau = rr.plateau_decision(verdict, envelope=envelope, cell=cell,
                                  tand_headroom_mult=tand_headroom_mult)
    kind, detail = rr.regime_a_kind(est, plateau.mode)
    nan = float("nan")

    def sig(R: float) -> float:
        return _sigma_or_nan(cell, R)

    # ``plateau`` rides in the log so the 3-tuple shape stays; ``_regime_report`` pops it
    # before ``log_shadow``. It is the decision a taken route's label came from.
    log = dict(estimates=est, plateau_mode=plateau.mode, route_detail=detail,
               sigma_value=sig(est.R_fit), sigma_sum=sig(est.R_fit + est.R_fit_s),
               sigma_lower=sig(est.R_foot), plateau=plateau)
    # The settle observable is 1/R_fit and needs no K, so it is judged on the kind
    # BEFORE the no-cell override below (spec §4; ``regime_b.film_arc_resistance`` alike).
    film = kind in (rr.VALUE, rr.BOUND) and est.R_fit == est.R_fit and est.R_fit > 0
    film_fields = dict(regime_film_R_ohm=est.R_fit if film else nan,
                       regime_film_basis=BASIS_FILM_RB if film else BASIS_FILM_UNIDENTIFIED)
    if cell is None:
        kind, log["route_detail"] = rr.UNAVAILABLE, rr.NO_CELL_CONSTANT
    common = dict(
        value=nan, upper_bound=nan, upper_bound_f_hz=nan, upper_bound_basis="unavailable",
        upper_bound_eps_deg=nan, upper_bound_reason="",
        rel_uncertainty=nan, R_reported_se_ohm=nan, rho=nan, cross_check_pct=nan,
        fit_implied_sigma=sig(R_engine), phase_headroom=plateau.headroom,
        numerator_f_hz=plateau.numerator_f_hz,
        numerator_phase_deg=plateau.numerator_phase_deg,
        numerator_phase_saturated=plateau.numerator_phase_saturated,
        headroom_window=plateau.window,
        regime=verdict.label, regime_reason=verdict.reason, regime_mode=kind,
        regime_sigma_lower=log["sigma_lower"], regime_R_foot_ohm=est.R_foot,
        regime_route_detail=log["route_detail"], **film_fields,
    )
    if kind == rr.VALUE:
        # The cross-check is against the route's own model-free partner R_mf, never
        # today's ``model_free_R_ohm`` = 1/max(Re Y): the route withdrew that estimator,
        # and against it a sound value read 37–93 % (arming review F5). A value implies
        # the pair agreed, so R_mf is finite here.
        pair_rel = abs(est.R_fit - est.R_mf) / est.R_fit
        common.update(
            mode="value", value=log["sigma_value"], regime_sigma=log["sigma_value"],
            rel_uncertainty=cell.sigma_rel_uncertainty(pair_rel),
            provisional=plateau.provisional, R_reported_ohm=est.R_fit,
            R_basis=rr.REGIME_A_FIT_RB, cross_check_pct=pair_rel * 100.0)
        return replace(today, **common), SigmaCeiling(reason="regime_a_value"), log
    if kind == rr.BOUND:
        ub = sig(est.R_b_min)
        common.update(mode="bound", upper_bound=ub, upper_bound_basis=rr.REGIME_A_PASSIVE,
                      provisional=True, R_reported_ohm=est.R_b_min,
                      R_basis=rr.REGIME_A_PASSIVE, regime_sigma=ub)
        return (replace(today, **common),
                SigmaCeiling(value=ub, basis=rr.REGIME_A_PASSIVE), log)
    # Neither a value nor a ceiling. With a lower bound, the resistance behind it is
    # R_foot and the row says so; without one (no cell constant, or no positive R_foot)
    # nothing was stated, and the basis stays the fit's R_b at NaN — never the foot's.
    lower = log["sigma_lower"]
    if lower == lower:
        common.update(R_reported_ohm=est.R_foot, R_basis=rr.REGIME_A_FOOT_LOWER)
    else:
        common.update(R_reported_ohm=nan, R_basis=rr.REGIME_A_FIT_RB)
    common.update(mode="unavailable", provisional=False)
    why = "no cell constant" if cell is None else rr.SERIES_NOT_SEPARABLE
    return replace(today, **common), SigmaCeiling(reason=why), log


def _regime_report(eis_result: Any, verdict: Any, route_a: bool, today: SigmaReport,
                   ceiling: SigmaCeiling, mode: str, *, arc_open: bool,
                   route_b: bool = False, c_cell: float | None = None,
                   **a_kwargs: Any) -> tuple[SigmaReport, SigmaCeiling, str, Any]:
    """Shadow always; a route's answer replaces today's only when that route is live.

    Returns ``(sigma, ceiling, mode, deciding)``. *deciding* is what set a taken route's
    label, as ``(headroom, headroom_source)``: the regime-A plateau decision, or
    ``(None, HEADROOM_REGIME_B)`` for a taken B route, whose label is the two-feature
    fit's and read no phase floor. ``None`` when no route was taken — the sweep decision
    decided. With the flags off, ``sigma`` is *today* with the
    additive regime fields set, so every pre-slice field is today's exactly — and with
    ``route_b`` off, every pre-slice-2 field is too: the B route then writes only its own
    additive fields. Any failure returns *today* untouched — on the A route too, which is
    then the flag-off answer. A B route that is *unavailable* leaves today's report. A
    taken route's report carries the one it replaced as ``unrouted``; no other does.
    """
    from dataclasses import replace

    from softae.analysis.eis.regime_route import b_routed, log_shadow

    if verdict is None:
        return today, ceiling, mode, None
    try:
        a_sigma, a_ceiling, log = None, ceiling, {}
        if verdict.is_a:
            a_sigma, a_ceiling, log = _regime_a_sigma(verdict, today, **a_kwargs)
        plateau = log.pop("plateau", None)
        b_sigma, b_ceiling, b_shadow, b_log = None, None, {}, None
        if b_routed(verdict):
            b_sigma, b_ceiling, b_shadow, b_log = _regime_b_sigma(
                verdict, today, cell=a_kwargs.get("cell"), c_cell=c_cell,
                R_engine=a_kwargs.get("R_engine", float("nan")))
        shadow = dict(regime=verdict.label, regime_reason=verdict.reason, **b_shadow)
        if not route_b:
            # In-memory estimates ride only where the B route is live (the replay's
            # *after*): ``dataclasses.asdict`` ignores ``compare=False``, so carrying
            # them with regime_b off would move every asdict view of today's report.
            shadow.pop("regime_b_estimates", None)
        if a_sigma is not None:
            shadow.update({k: getattr(a_sigma, k) for k in (
                "regime_reason", "regime_mode", "regime_sigma", "regime_sigma_lower",
                "regime_R_foot_ohm", "regime_route_detail", "regime_film_R_ohm",
                "regime_film_basis")})
        # The no-route statement. A taken route keeps it as ``unrouted`` (keep-legacy
        # spec §2.1; operator Q1 extends it to route A), so arming loses no claim.
        unrouted = replace(today, **shadow)
        deciding = None
        if route_a and a_sigma is not None:
            chosen = replace(a_sigma, regime_active=True, unrouted=unrouted)
            taken_ceiling, deciding = a_ceiling, (plateau, HEADROOM_REGIME_A_PLATEAU)
        elif route_b and b_sigma is not None:
            chosen, taken_ceiling = replace(b_sigma, unrouted=unrouted), b_ceiling
            deciding = (None, HEADROOM_REGIME_B)
        else:
            chosen, taken_ceiling = unrouted, ceiling
        log_shadow(getattr(eis_result, "channel", None), verdict, chosen, today,
                   today_arc_gate=arc_open, b_fields=b_log, **log)
    except Exception as exc:  # noqa: BLE001 - the shadow must never cost a spectrum
        logger.warning("eis_regime_shadow_failed", error=str(exc),
                       channel=getattr(eis_result, "channel", None), route_a=route_a,
                       msg="regime shadow not computed; today's report stands")
        return today, ceiling, mode, None
    if chosen.regime_active:
        return chosen, taken_ceiling, chosen.mode, deciding
    return chosen, ceiling, mode, None


def _judged_claim(
    eis_result: Any, *, f_ok: np.ndarray, Z_ok: np.ndarray, env: Any,
    cell: CellConstant | None, gate_cfg: Any, reg_cfg: Any, pre_cfg: Any, verdict: Any,
    arc: Any, fit: Any, R: float, R_se: float, basis: str, rho: Any, model_free_R: float,
    cell_capacitance: float | None, aware: bool, judgement: str, judgement_reason: str,
) -> tuple[SigmaReport, SigmaCeiling, str, Any, str]:
    """The claim a judged spectrum states: label, ceiling, refusal (a), regime route.

    :func:`analyze_spectrum`'s judged branch, moved here unchanged. Returns
    ``(sigma, ceiling, mode, deciding, deciding_source)`` — what that function's tail
    reads; ``deciding`` is the :class:`~softae.analysis.eis.report.HeadroomDecision`
    that set the label, or ``None``.
    """
    decision = decide_report_mode(
        f_ok, Z_ok, envelope=env, cell=cell,
        tand_headroom_mult=gate_cfg.tand_headroom_mult,
    )
    mode, provisional, headroom = (
        decision.mode, decision.provisional, decision.headroom)
    # The ceiling is evaluated at the frequency that DECIDED the label — the headroom
    # numerator's — and with the floor that decided it, which is why the whole
    # ``decision`` is handed over rather than its mode. A missing numerator frequency
    # or floor yields ``basis="unavailable"``, never ``min(f)`` and never the headline.
    ceiling = sigma_loss_ceiling(f_ok, Z_ok, envelope=env, cell=cell, decision=decision)

    route_a = bool(reg_cfg.enabled and verdict is not None and verdict.is_a)
    route_b = getattr(reg_cfg, "b_route", False) is True

    # ── Two arithmetic refusals (T11.46), and NEITHER reads ``gate_cfg.enabled`` ──
    #
    # Same footing as analyze_spectrum's empty-survivor refusal, and for the same reason it
    # gives: an operator may choose to *observe* a verdict rather than enforce it;
    # nobody can choose to fit nothing — and nobody can choose to report an
    # extrapolation as a reading, or a number whose error bar is larger than itself.
    # Both of these are arithmetic on quantities already in hand, not policies with
    # thresholds, so there is no verdict here for an operator to observe.
    #
    # Neither arms the gates wholesale. The P4 ruling stands — the gate stack is
    # advisory and has never been validated on real data — and every Front-2 detector
    # that saw these conditions (``gate_degeneracy``, ``gate_model_free_crosscheck``,
    # ``gate_relative_standard_error``) goes on spending its answer on a log line.
    # Neither touches the fitter: the optimiser runs exactly as it did, and what
    # changes is only what the engine is willing to *say* about what came back.
    arc_open = _arc_open_unmild(arc, pre_cfg)
    if arc_open:
        # (a). The claim class drops to a bound whether or not a ceiling could be
        # computed: a ceiling that failed to evaluate must not promote the row back to
        # a value (``SUBAGENT_RULES`` §3.1(a)).
        ceiling = _admittance_ceiling(cell, model_free_R, ceiling)
        # Promote a value to a bound and NEVER re-label a bound that already exists.
        # ``bound_unqualified`` means the phase floor this row cleared was
        # extrapolated, and that provenance has nothing to do with the arc: writing
        # ``"bound"`` over it would assert a floor had been measured when it had not
        # (``SUBAGENT_RULES`` §3.1(a)) — caught by
        # ``test_an_unmeasured_phase_noise_yields_a_bound_never_a_value``, which is
        # the pin for exactly that claim.
        if mode not in ("bound", "bound_unqualified"):
            mode = "bound"
    # (b) ran in analyze_spectrum, before (a), and the order is free: (a) reads the arc and the
    # admittance and never the fit, (b) rewrites the fit and never the ceiling. That
    # is what lets them compose — (b) removes the value, (a) supplies the bound that
    # stands without one.
    sigma = _sigma_from_R(
        R if fit.success else float("nan"),
        cell, mode=mode, provisional=provisional, ceiling=ceiling,
        phase_headroom=headroom, model_free_R=model_free_R,
        R_se=R_se, R_basis=basis, rho=rho,
        bound_without_fit=arc_open,
    )
    # The numerator's provenance is decided upstream and has nothing to do with the
    # resistance `_sigma_from_R` converts, so it is attached here rather than threaded
    # through that signature. `window` rides as `headroom_window`: 1 means the minimum
    # was taken on a single point, which is a different claim from a windowed one and
    # must not be spelled the same way (`SUBAGENT_RULES` 3.1(a)).
    from dataclasses import replace as _replace

    sigma = _replace(
        sigma,
        numerator_f_hz=decision.numerator_f_hz,
        numerator_phase_deg=decision.numerator_phase_deg,
        numerator_phase_saturated=decision.numerator_phase_saturated,
        headroom_window=decision.window,
    )
    sigma, ceiling, mode, taken = _regime_report(
        eis_result, verdict, route_a, sigma, ceiling, mode, arc_open=arc_open,
        route_b=route_b, c_cell=cell_capacitance,
        cell=cell, envelope=env, tand_headroom_mult=gate_cfg.tand_headroom_mult,
        R_engine=R if fit.success else float("nan"),
    )
    # What set the label travels with the report, so the floor stored beside
    # ``phase_headroom`` is the one that headroom was divided by — and a taken B route,
    # whose label no floor decided, stores none rather than the sweep's.
    deciding, deciding_source = taken or (decision, HEADROOM_SWEEP)
    # Refusal (a) is BYPASSED on a taken regime route (A: spec §4; B: slice 2 §3.2): an
    # A foot is the arc's end and the CPE spike below it is the electrode, and on B
    # today's admittance ceiling *is* K/R_x. Today's answer is still computed — it is the
    # shadow's ``today_*`` and the fallback should the route fail — but not announced.
    if arc_open and not sigma.regime_active:
        logger.info("eis_arc_open_bound",
                    channel=getattr(eis_result, "channel", None),
                    phase_low_deg=float(getattr(arc, "phase_low_deg", float("nan"))),
                    f_peak_hz=float(getattr(arc, "f_peak_hz", float("nan"))),
                    ceiling_S_per_cm=ceiling.value, basis=ceiling.basis,
                    model_free_R_ohm=float(model_free_R),
                    msg="arc did not close in band — R1 is an extrapolation, so the "
                        "row reports a ceiling on sigma and never a fitted value")
    stamp = dict(regime_aware=aware, judgement=judgement, judgement_reason=judgement_reason)
    sigma = _replace(sigma, **stamp, unrouted=(
        None if sigma.unrouted is None else _replace(sigma.unrouted, **stamp)))
    return sigma, ceiling, mode, deciding, deciding_source


def analyze_spectrum(
    eis_result: Any,
    *,
    cell: CellConstant | None = None,
    model_name: str = "simpleSalt",
    engine: str | None = None,
    envelope: Any = None,
    gates: Any = None,
    settings: Any = None,
    blocking: bool = True,
    re_connection: str = "unverified",
    correction: Any = None,
    calibration: Any = None,
    pregate: Any = None,
    role: str = "sample",
    regime: Any = None,
    cell_capacitance: float | None = None,
) -> SpectrumReport:
    """Analyse one spectrum through whichever engine is selected.

    Parameters
    ----------
    eis_result
        An :class:`~softae.analysis.eis_data.EISResult` or anything exposing
        ``frequency`` / ``z_real`` / ``z_imag_neg``.
    cell
        Per-sample geometry. ``None`` means no thickness is known, and conductivity
        is reported as ``unavailable`` rather than computed from a nominal — the same
        posture P7.2 took for deposit area.
    engine
        ``"legacy"`` or ``"gated"``. Defaults to ``[eis] engine``.
    correction
        A :class:`~softae.analysis.eis.fixture.FixtureCorrection`. ``None`` resolves one
        from ``[eis.fixture]`` and the stored calibration. The legacy engine ignores
        this entirely — correcting there would break the parity that makes the two
        engines comparable.
    pregate
        A :class:`~softae.analysis.eis.engine_support.PregateSettings`. ``None`` resolves
        ``[eis.pregate]``, whose two flags both ship false. An override in the same shape
        as ``gates`` and ``envelope``, and for the same reason — it does not choose an
        *engine*, so it is not a second answer to the question ``engine`` asks.
    role
        The measurement's ``measurements.role``. Only a sample is judged against the
        commissioned ``|Z|`` window — see
        :func:`~softae.analysis.eis.envelope.magnitude_window_applies`. The default
        matches the DataStore column's own default, so no existing caller changes
        meaning; a caller replaying a commissioning artifact must say so.
    regime
        A :class:`~softae.analysis.eis.regime_route.RegimeSettings`. ``None`` reads
        ``[eis] regime_aware`` raw (absent = off). The classification and the regime-A
        shadow run either way on the gated post-fit path; the flag decides only whether
        a regime-A answer replaces today's report. ``[eis] regime_b`` (its ``regime_b``
        field) does the same for the regime-B route, and only together with
        ``regime_aware``.
    cell_capacitance
        This spectrum's channel's measured C_cell (F) — the caller looks it up
        (``DataStore.cell_capacitance``); this function does no DB reads. ``None`` means
        unmeasured: the regime-B route then answers *unavailable*
        (``c_cell_unmeasured``) and fits nothing — never a default band.
    """
    cfg = settings if settings is not None else eis_settings()
    chosen = (engine or cfg.engine or "legacy").strip().lower()

    if chosen != "gated":
        return _legacy_report(eis_result, cell, model_name)

    from softae.analysis.circuit_fitting import CIRCUIT_MODELS, fit_circuit
    from softae.analysis.eis.admittance import model_free_r_bulk
    from softae.analysis.eis.gates import (
        FRONT1_POST_CORRECTION,
        FRONT1_PRE_CORRECTION,
        blocked_by,
        run_gates,
    )
    from softae.analysis.quality import Verdict, grade_fit, quality_config

    gate_cfg = gates if gates is not None else cfg.gates
    calibration, cal_id = _calibration_in_force(
        cfg.fixture, calibration, consulted=envelope is None or correction is None)
    env = (envelope if envelope is not None
           else _resolved_envelope(cfg.fixture, role=role, calibration=calibration))
    freq, Z = _physics_complex(eis_result)

    # RE contact is read off the cell rather than accepted as a second parameter here.
    # It is a precondition on the cell constant (R26), so the cell is where it belongs;
    # a duplicate keyword on this function would be a second place to set the same fact
    # and would silently disagree with the one that actually chose K_config_factor.
    ctx = build_context(
        envelope=env, gates=gate_cfg, cell=cell, blocking=blocking,
        re_connection=re_connection,
        re_contact_verified=bool(getattr(cell, "re_contact_verified", False)),
    )

    corr = correction
    if corr is None:
        from softae.analysis.eis.fixture import resolve_correction

        corr = resolve_correction(
            int(getattr(eis_result, "channel", -1) or -1),
            settings=cfg.fixture, calibration=calibration,
        )

    # Framework §6 interleaves fixture correction *between* the Front-1 gates, at
    # step 4, and the split is load-bearing in both directions.
    #
    # Steps 1–3 judge the raw instrument record — "did this measure anything real?"
    # Correcting first would let a subtraction rescue a spectrum the measurement
    # itself failed; a railed point stays railed however much lead you remove.
    #
    # Steps 5–9 ask whether the spectrum contains the physics being extracted, which
    # is only answerable once the fixture's own contribution is gone. §6: the topology
    # triad "must run on corrected, truncated data — an uncorrected series parasitic
    # or an uncorrected HF artifact can invert the very slopes the triad tests."
    # A fixture R_short *is* a series parasitic, so gate_tand_slope is the sharp case.
    mask, results, log = run_gates(freq, Z, ctx, FRONT1_PRE_CORRECTION)

    stopper = blocked_by(results)
    if stopper is None:
        Z_work, corr_outcome = apply_correction_arrays(freq, Z, corr)
        mask, post, post_log = run_gates(
            freq, Z_work, ctx, FRONT1_POST_CORRECTION, initial_mask=mask)
        results = list(results) + list(post)
        log = list(log) + list(post_log)
    else:
        # Admission rejected it. Correcting and re-gating from here would produce
        # verdicts describing a measurement that was already inadmissible.
        from softae.analysis.eis.fixture import CorrectionOutcome

        Z_work = Z
        corr_outcome = CorrectionOutcome(applied=False, n_points=int(Z.size))
        logger.info("eis_correction_skipped", gate=stopper.name, channel=corr.channel,
                    msg="spectrum rejected before the correction stage")

    n_surviving = int(np.asarray(mask, dtype=bool).sum())
    # Regime slice 1: classified on every corrected point, BEFORE the gate mask (spec §1),
    # and before any claim: whether this spectrum is a measurement at all is decided
    # first (admission item 2, spec §3.3), and recorded on every gated return.
    reg_cfg = regime if regime is not None else regime_settings()
    verdict = _classify_quietly(eis_result, freq, Z_work)
    judgement, judgement_reason = judgement_of(verdict)
    pre = reduce_gates(results, n_surviving=n_surviving,
                       min_fit_pts=gate_cfg.min_fit_pts, enabled=gate_cfg.enabled)

    # Two refusals share one return shape, and only ONE of them is a policy.
    #
    # R18: do not hand an inadmissible spectrum to an optimiser. Only when the gates
    # are actually enforcing — observing-only must not change what happens.
    policy_reject = gate_cfg.enabled and pre.verdict is Verdict.REJECT

    # …and the emptiness refusal, which is deliberately NOT behind that flag, because
    # it is not a policy at all. ``run_gates`` applies every ``block_point`` mask
    # regardless of ``enabled`` — only the REJECT short-circuit above reads it — so a
    # spectrum can arrive here with an empty survivor set in EITHER flag state. There
    # is no argmin of an empty sequence: ``extract_features`` raises ``ValueError``
    # straight out of ``analyze_spectrum``, and four GUI call sites do not absorb it
    # (two inside a ``QThread.run``, where the batch's ``finished`` signal then never
    # emits and the window hangs instead of reporting an error).
    #
    # So the flag's own inversion was the bug: with ``enabled=True`` this spectrum
    # returned cleanly and with ``enabled=False`` — the conservative-looking pairing —
    # it raised. An operator may choose to *observe* a verdict rather than enforce it;
    # nobody can choose to fit nothing.
    #
    # Deliberately ``== 0`` rather than ``< min_fit_pts``. The min_fit_pts comparison
    # IS the policy — it is the rule ``reduce_gates`` applies to reach REJECT — and it
    # stays behind the flag with every other threshold. Zero is arithmetic.
    no_surviving_points = n_surviving == 0

    if policy_reject or no_surviving_points:
        # Never reached in a shadow run, and recorded anyway: a spectrum that simply
        # vanishes from the population once the flag flips would bias every later
        # re-review of the same log without leaving a trace that it had.
        #
        # ``report_mode`` is honestly absent here — the decision is taken after the
        # fit, and this spectrum never reached one — and it says WHICH absence, because
        # an operator reading "rejected" wants to know whether the gates judged this
        # spectrum or whether nothing survived for them to judge.
        #
        # ``enforced`` is the policy question, so it tracks ``policy_reject`` and not
        # the return. Reporting ``enforced=True`` for an observing-only run would tell
        # every later reader of this log that the gates had authority over data they
        # did not have; the refusal below is the arithmetic refusing, not the gates.
        if no_surviving_points:
            logger.warning(
                "eis_spectrum_no_surviving_points",
                channel=getattr(eis_result, "channel", None),
                n_dropped=int(np.asarray(mask, dtype=bool).size),
                enforcing=bool(gate_cfg.enabled),
                msg="every point was masked — nothing to fit, so no fit is reported "
                    "regardless of whether the gates are enforcing",
            )
        _log_spectrum_metrics(
            eis_result, freq=freq, Z=Z, quality=pre, results=results, mask=mask,
            enforced=policy_reject,
            report_mode="no_surviving_points" if no_surviving_points else "not_reached",
            fit_ok=False,
        )
        return SpectrumReport(
            engine="gated", fit=None,
            sigma=SigmaReport(mode="unavailable", judgement=judgement,
                              judgement_reason=judgement_reason,
                              **CHECK_NOT_APPLICABLE.fields()),
            quality=pre, gate_log=tuple(log), mask=mask, cell=cell, envelope=env,
            # Which correction was *in force* belongs in the provenance even when the
            # spectrum never reached the fit — the outcome says whether it ran.
            correction=corr, correction_outcome=corr_outcome, **cal_id,
        )

    # Corrected and truncated — what steps 10–11 are specified to fit.
    surviving = (eis_result if (mask.all() and not corr_outcome.applied)
                 else _as_eis(eis_result, freq, Z_work, mask))

    # The gated path fits through the covariance-preserving fitter — which is also
    # the only one that scales the optimiser, without which curve_fit terminates at
    # iteration zero on parameters spanning fourteen orders of magnitude. Falling
    # back to the legacy fitter keeps a spectrum analysable if the backend is absent.
    from softae.analysis.eis.fitter import fit_spectrum

    # ── The pre-gate ─────────────────────────────────────────────────────────
    #
    # `arc_closure` costs ~1 ms and already knows what the optimiser needs 38 s to
    # find out. Until now it was read only *after* the fit, by `annotate_arc_closure`
    # below; reading it first is the entire change.
    #
    # **It does not decide admissibility, and it must not.** `arc.py` says outright
    # that nothing there demotes a fit, because refusing the open third "would throw
    # away most of the cold end of every temperature sweep" — 8 % open at the hot end
    # against 73 % at the cold end, which is precisely where an Arrhenius slope has
    # its leverage. So every spectrum still produces an R₁; the pre-gate only chooses
    # a cheaper route to one.
    #
    # Judged on `surviving` — the same corrected, truncated points the fit and
    # `annotate_arc_closure` see, so the route taken and the closure recorded beside
    # it can never describe different data.
    pre_cfg = pregate if pregate is not None else pregate_settings()
    fit = None
    budget = None
    # Precondition #7 ([a134] §4(3)): FOUR routes below can produce `fit` and three of
    # them are not the gated fitter, so `engine="gated"` names the cascade rather than
    # the estimator. Recorded at each route as it is taken — never inferred afterwards
    # from the result, because a legacy `FitResult` and a gated one are the same type
    # and the fallback is exactly the case where they are indistinguishable.
    fitter_used = ""
    if pre_cfg.engaged and blocking_open(
        arc_closure(surviving.frequency, surviving.z_imag_neg,
                    getattr(surviving, "phase", None)), pre_cfg
    ):
        if pre_cfg.two_point_open:
            # (B). Epoch-grade: this *changes* R₁ on the open population, under an
            # operator authorisation naming that change — "given that the raw data
            # will be better represented" — and on [p35]'s measurement that the CPE
            # fit is the more biased estimator here (175.2 % against 60.9 %). A
            # decline returns None and the ordinary route runs.
            fit = _two_point_fit(surviving, model_name)
            if fit is not None:
                fitter_used = "two_point"
        if fit is None and pre_cfg.budget_cap:
            # (A). Same estimator, bounded effort. The argument that licensed this was
            # *the unbounded fit was measured to exhaust its 20 000 evaluations and
            # return nothing on this exact population, so a bounded run is a strict
            # prefix of that trajectory* — it fails identically and reports the
            # identical R₁ two orders of magnitude sooner.
            #
            # **THAT ARGUMENT IS NOW STALE IN ITS SECOND HALF AND MUST NOT BE REUSED.**
            # "Exhausts and returns nothing" was measured against a 20 000 ceiling that
            # no longer exists — ``fitter.DEFAULT_MAX_NFEV`` is 64 000 as of 2026-09-10,
            # and on the general population 17 of 17 fits that exhausted 20 000 were
            # then shown to CONVERGE given room. Nobody has re-measured whether the
            # blocking-open population still fails to converge at the higher ceiling, so
            # "a cap here cannot move a number" is currently an assumption, not a result.
            #
            # It is left armed because it is the shipped, operator-authorised state and
            # because this cap is read from ``[eis.pregate] max_nfev`` rather than from
            # the ceiling above — so raising the ceiling did not silently change what
            # this route does. Scale of the open question, from the same 600-spectrum
            # sample: 191 fits take this route and 134 of them (70.2 %) exhaust the 2 000
            # cap, which is 22.3 % of the corpus — far more spectra than the raise above
            # touches. Re-measuring it is its own task and its own claim.
            budget = pre_cfg.max_nfev

    if fit is None:
        fitter_used = "gated"
        # `fit_spectrum` raises only for a model in NEITHER registry — a caller error
        # rather than a data condition — and it is left to propagate. It does *not*
        # raise for a legacy-registry model: it resolves those through `CIRCUIT_MODELS`
        # itself, which is why the comment below could truthfully say it never raises.
        #
        # An `except ValueError -> fit_circuit` used to sit here, labelled
        # `legacy_unknown_model`. It was unreachable as a fallback and the label was
        # never assigned: the only way to enter it is a model neither registry knows,
        # and `fit_circuit` then raises the identical `ValueError` one line later.
        fit = fit_spectrum(surviving, model_name, max_nfev=budget)
        # Demotion runs HERE as well as after the fallback, and the two calls answer
        # different questions. This one asks *may the gated fit be reported at all*;
        # the one below asks it of whatever fit is finally reported.
        #
        # Without this call a fit that CONVERGED and then railed was stranded: it is
        # not a measurement — `_demote_if_railed` clears `success` precisely to say so
        # — but it never reached the substitute a non-converging fit reaches, because
        # the only demotion ran after the branch that fetches one. Measured on
        # measurement 1400: the fit converges at nfev 42 924 (`ftol` satisfied) with
        # `R_series` railed to 9.5e-40, and reported NOTHING where the 20 000 ceiling
        # had it report the legacy 3.23e7. Raising the ceiling is what made that
        # reachable, so this is a precondition of the raise and not a companion to it.
        railed_gated = _demote_if_railed(fit)
        if not fit.success:
            # The gated fitter did not converge — [p92] §1 measured this at 22 of 54
            # rows, every one "maximum number of function evaluations exceeded" — or it
            # converged onto a bound and the call above demoted it.
            if model_name in CIRCUIT_MODELS:
                # A legacy equivalent exists. Its number is legacy output, labelled so.
                fit = fit_circuit(surviving, model_name)
                # The two routes are kept apart for the reason `report.py` keeps
                # `legacy_fit_failed` and `gated_no_fallback` apart: one says the
                # optimiser never arrived, the other says it arrived at a wall. Only
                # the second had a converged fit to reject, and collapsing them would
                # make `legacy_fit_failed`'s own documented meaning — "because the
                # gated fit did not converge" — false for part of its population.
                fitter_used = ("legacy_fit_railed" if railed_gated
                               else "legacy_fit_failed")
            else:
                # A gated-registry model has NO legacy equivalent — the two registries
                # have an EMPTY intersection — so there is nothing to fall back *to*.
                # Calling `fit_circuit` here raised `ValueError` straight out of
                # `analyze_spectrum` on roughly half of real `blocking_coplanar`
                # spectra ([a162] §3), which is latent only because the shipped default
                # model is legacy-registry: it detonates on the E6 cutover, not before.
                #
                # The failed gated fit is the honest result — `success=False`, NaN
                # resistances — and the label says a fallback was unavailable rather
                # than untried.
                fitter_used = "gated_no_fallback"
    # After the fallback, and this call is NOT made redundant by the one before it.
    # That one judges the gated fit; this one judges whatever fit is actually reported
    # — which, when a substitute was taken, is the LEGACY fit, and a legacy fit rails
    # too. Deleting this in favour of the earlier call would let a railed legacy number
    # through wearing ``success = True``, which is the whole condition
    # ``_demote_if_railed`` exists to catch.
    #
    # Only ONE object is ever demoted twice — the gated fit on the ``gated_no_fallback``
    # route, where no substitute replaces it — and there the repeat is exact:
    # ``railed_measurand`` answers from ``fit.covariance.pegged()``, which demotion does
    # not touch, so it re-reports the same bound and rewrites the same three fields with
    # the same values. When a substitute IS taken, ``fit`` is a fresh object from
    # ``fit_circuit`` and this is its first and only demotion. (The legacy branch of
    # ``railed_measurand`` does read ``fit.R1``, which demotion sets to NaN, so a second
    # call there could lose the R₁-bound reason — no path reaches that, and this note is
    # here so the next reader does not create one.)
    #
    # ``railed`` therefore always describes the reported fit, which is what
    # ``quality.issues`` below wants.
    railed = _demote_if_railed(fit)
    # Judged on ``surviving`` — the corrected, truncated points R₁ actually came
    # from. Judging the raw sweep would credit the fit with a low-frequency point
    # a gate had already removed.
    arc = annotate_arc_closure(fit, surviving)

    f_ok, Z_ok = _physics_complex(surviving)
    R, R_se, basis, rho = _resolve_reported_resistance(
        fit, rho_degenerate=gate_cfg.rho_degenerate)
    model_free_R = model_free_r_bulk(Z_ok)
    # The flag state this report was analysed under, for observation.py: with it off
    # the campaign decision must be the pre-regime rule, and only this field can say so.
    aware = bool(reg_cfg.enabled)
    # Refusal (b) (T11.46) runs on EVERY fitted spectrum, judged or not, because it acts
    # on the FIT — ``success``, ``error_msg``, ``R1`` — and the settle path reads the fit
    # (``autonomous_wiring._report_sigma``): item 2 must change no campaign-visible fit
    # (spec §3.3). Its only other output is the issue text below. Refusal (a) touches
    # the claim alone (ceiling and mode), so it stays on the judged branch.
    undetermined = _demote_if_undetermined(fit, R, R_se, model_free_R)
    if judgement == NOT_JUDGED:
        # Admission item 2 (spec §3.3): bad-data U is not a measurement, so no label is
        # attempted — no headroom, ceiling, refusal (a), route or conductance check. The
        # fit still ran and its resistance stays on the report as evidence, NaN where
        # (b) removed it, exactly as the pre-wave report would have carried it.
        R_kept = R if fit.success else float("nan")
        sigma = not_judged_sigma(
            verdict, R_kept, _sigma_or_nan(cell, R_kept), aware=aware,
            R_reported_se_ohm=float(R_se), R_basis=basis, rho=rho,
            model_free_R_ohm=model_free_R,
            **(_cell_fields(cell) if cell is not None else {}))
        mode, ceiling = NOT_JUDGED, SigmaCeiling()
        deciding, deciding_source = None, ""
    else:
        sigma, ceiling, mode, deciding, deciding_source = _judged_claim(
            eis_result, f_ok=f_ok, Z_ok=Z_ok, env=env, cell=cell, gate_cfg=gate_cfg,
            reg_cfg=reg_cfg, pre_cfg=pre_cfg, verdict=verdict, arc=arc, fit=fit, R=R,
            R_se=R_se, basis=basis, rho=rho, model_free_R=model_free_R,
            cell_capacitance=cell_capacitance, aware=aware, judgement=judgement,
            judgement_reason=judgement_reason)
    # Admission item 1, record-only (spec §12): judges the STATED value, changes no claim.
    sigma = apply_conductance_check(
        sigma, source=deciding_source, f_ok=f_ok, Z_ok=Z_ok, fit=fit, verdict=verdict,
        channel=getattr(eis_result, "channel", None))

    # Front 2 — how well determined is the answer? These read the fit from ctx and
    # never remove points: by the time a fit exists the data has been admitted.
    from softae.analysis.eis.gates import FRONT2_GATES

    ctx["fit"] = fit
    _, front2, log2 = run_gates(f_ok, Z_ok, ctx, FRONT2_GATES)
    results = list(results) + list(front2)
    log = list(log) + list(log2)

    # Same two thresholds, same source, same per-call resolution as ``_legacy_report``
    # — one grading standard across both engines, which is the whole premise of
    # comparing them. Note this settles only what ``fit_report`` *says*; who acts on it
    # is decided below and is deliberately untouched.
    thresholds = quality_config()
    fit_report = grade_fit(getattr(fit, "quality", {}) or {},
                           success=bool(fit.success),
                           min_r_squared=thresholds["min_r_squared"],
                           max_residual_pct=thresholds["max_residual_pct"])
    quality = reduce_gates(
        results, n_surviving=n_surviving, min_fit_pts=gate_cfg.min_fit_pts,
        report_mode=mode, enabled=gate_cfg.enabled,
    )
    quality.issues.extend(fit_report.issues)
    if railed:
        quality.issues.append(railed)
    if undetermined:
        quality.issues.append(undetermined)
    if not arc.closed:
        quality.issues.append(arc.detail)
    _note_sigma_ceiling(sigma, ceiling, quality)
    note_not_judged(sigma, quality.issues)
    quality.metrics.update(fit_report.metrics)
    # A correction that drove points non-physical is a data-quality fact, so it travels
    # with the verdict rather than living only in the log where nothing reads it.
    quality.issues.extend(corr_outcome.issues)
    if corr_outcome.applied:
        quality.metrics["fixture_shift_pct"] = corr_outcome.max_shift_pct
    if corr_outcome.suspect and quality.verdict is Verdict.ACCEPT:
        quality.verdict = Verdict.SUSPECT
    if fit_report.verdict is Verdict.REJECT and gate_cfg.enabled:
        quality.verdict = Verdict.REJECT
    elif fit_report.verdict is Verdict.SUSPECT and quality.verdict is Verdict.ACCEPT:
        quality.verdict = Verdict.SUSPECT

    # After every merge into ``quality.metrics`` and every verdict adjustment above —
    # the event reports what this spectrum was finally judged to be, not an interim.
    _log_spectrum_metrics(
        eis_result, freq=freq, Z=Z, quality=quality, results=results, mask=mask,
        enforced=bool(gate_cfg.enabled), report_mode=mode, fit_ok=bool(fit.success),
    )

    return SpectrumReport(
        engine="gated", fit=fit, sigma=sigma, quality=quality,
        gate_log=tuple(log), mask=mask, cell=cell, envelope=env,
        correction=corr, correction_outcome=corr_outcome, **cal_id,
        fitter=fitter_used, headroom=deciding, headroom_source=deciding_source,
    )
