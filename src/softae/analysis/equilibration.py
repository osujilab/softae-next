"""σ(t) equilibration statistics — τ, t_tol, and the measured noise floor (P.22).

The equilibration characterization run records EIS repeatedly at a held (T, RH,
leg) and asks one question per channel: **how long does this sample take to stop
changing?** Two statistics answer it, and they are both kept because they fail
differently:

============  ==================================================  ====================
statistic     definition                                          fails when
============  ==================================================  ====================
``τ``         fit of σ(t) = σ_∞ + (σ₀ − σ_∞)·exp(−t/τ)            window < τ; two
                                                                  relaxations; noise
                                                                  ≫ Δσ
``t_tol``     first *t* after which every later σ is within        the series never
              ``tol_rel`` of σ_∞                                   settles → ``None``
============  ==================================================  ====================

τ is the physics and is comparable across samples and temperatures; **t_tol is
the number the campaign will actually configure**, and it is model-free. A τ from
a fit that converged on a bogus σ_∞ can be small with a small residual; t_tol
cannot lie in that direction.

Shape mirrors :mod:`softae.analysis.thermal` — a registry, a factory, and a
model-agnostic entry point — so a caller stays model-agnostic and a new
relaxation model is taught in one place.

**It refuses rather than emitting a bogus τ.** Every refusal sets
``fit_success=False`` and populates ``refusal``; none of them raise. That is the
posture P.11/P.12/P.20 established: an absent number beats a plausible wrong one,
because a plausible wrong τ becomes a conditioning hold duration and then a
campaign's worth of off-equilibrium spectra.

``s_noise`` is measured **in the same run** (:func:`noise_floor`), so the noise
refusal threshold is not a constant somebody typed.

τ from R₁ — a free check on the whole cell-constant path
--------------------------------------------------------
τ is a relaxation *time*, and ``σ = K/R₁`` with ``K`` constant during a hold. So a
τ fitted to the R₁ channel **must equal** the τ fitted to σ: the cell constant
cancels exactly. Computing both therefore costs one extra fit and buys a check on
every link between the circuit fit and the reported conductivity — a per-point
``K`` that is not actually constant (geometry resolved differently on different
rounds), a σ derived from the wrong resistance, a thickness that moved mid-series.
**A material disagreement means something is wrong in the cell-constant path**,
and that is the entire reason to keep it.

*One implementation note, because the identity is not free-form:* the diagnostic
fits the **conductance** ``1/R₁``, not ``R₁``. ``1/R₁ = σ/K`` is σ times a
constant, and an exponential's τ is invariant under a scaling of amplitude — so
τ(1/R₁) ≡ τ(σ) exactly, which is the property the check depends on. Fitting
``R₁`` itself would not have it: if σ(t) is a single exponential then
``R₁(t) = K/σ(t)`` is *not*, and the two τ would differ by an amount that grows
with the relaxation amplitude, turning the diagnostic into a source of false
alarms. See :func:`r1_conductance`.

σ stays the primary observable throughout. The diagnostic never sets
``fit_success``, never fills ``tau_s``, and refuses under exactly the same
discipline — an R₁ that is NULL because a circuit fit failed must not silently
stand in for a missing σ.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np
import structlog

from softae.analysis.conditions import (
    TEMPERATURE_UNAVAILABLE,
    combine_temperature_sources,
    resolve_temperature_C,
)
from softae.analysis.quality import Verdict
from softae.errors import AnalysisError

logger = structlog.get_logger(__name__)

#: Default relative tolerance for "settled" — 2 % of σ_∞.
DEFAULT_TOL_REL = 0.02
#: Rounds at the tail of a series that define the settled block.
DEFAULT_N_SETTLE = 5
#: Three free parameters (σ₀, σ_∞, τ); four points fit any τ.
#:
#: **The acquisition side imports this**, and must: ``settle_floor_rounds`` in
#: :mod:`softae.workflows.equilibration` folds it into the fewest rounds a
#: setpoint may run, and ``EquilibrationConfig.validate`` refuses a
#: ``rounds_per_setpoint`` ceiling below it. That coupling is what stops the run
#: emitting a series this module will then refuse — the failure it closed was a
#: 660 s round period, where every hold floor bought fewer than five rounds. So
#: this is one authority, not a number two modules happen to agree on: raising it
#: lengthens the run, and lowering it shortens it, automatically.
#:
#: It is folded in **only where a τ is wanted**, which is not everywhere. The
#: films dry once, at the start: the 2026-08-11 run measured a per-setpoint σ
#: swing of 1600–2800 % at S0 and 57–1370 % at S1, then 0.5–8.5 % and 0.8–3.1 %
#: at S2/S3 against a 5.98 % noise floor. Past the first setpoint or two there is
#: no relaxation left to fit, so ``EquilibrationConfig.tau_setpoints`` bounds how
#: far into the run this floor applies. Beyond it the acquisition side can stop
#: at the settle/time floor alone — and the series it emits there is one this
#: module will refuse for τ, **on purpose**, because no τ was being bought.
MIN_POINTS_FOR_TAU = 5
#: |σ₀ − σ_∞| must exceed this many noise sigmas for a relaxation to exist.
NOISE_REFUSAL_FACTOR = 3.0
#: A τ longer than half the observation window is an extrapolation, not a fit.
MIN_WINDOWS_PER_TAU = 2.0
#: Symmetric relative difference above which τ(σ) and τ(R₁) *disagree*. They should
#: agree to fit noise, since the cell constant cancels exactly; 5 % is loose enough
#: that ordinary scatter in two fits of the same data does not trip it, and tight
#: enough that a K which is not constant across the series does.
R1_AGREEMENT_TOL_REL = 0.05

REFUSAL_TOO_FEW_POINTS = "too_few_points"
REFUSAL_WINDOW_SHORTER_THAN_TAU = "window_shorter_than_tau"
REFUSAL_NOISE_DOMINATED = "noise_dominated"
REFUSAL_NON_MONOTONIC = "non_monotonic"
REFUSAL_UNCONVERGED = "unconverged"
REFUSAL_SIGMA_UNAVAILABLE = "sigma_unavailable"
#: Not a failure: the ``"none"`` model is asked for the model-free numbers only.
REFUSAL_NO_MODEL = "no_model_requested"
#: The R₁ **diagnostic** has nothing to fit. Spelled separately from
#: ``sigma_unavailable`` so a reader can never mistake "the diagnostic was
#: unavailable" for "the observable was unavailable" — R₁ is NULL whenever a
#: circuit fit failed, and it must not stand in for σ.
REFUSAL_R1_UNAVAILABLE = "r1_unavailable"


@dataclass
class EquilibrationResult:
    """One channel's equilibration statistics at one (leg, setpoint).

    ``tau_s`` is ``NaN`` unless ``fit_success``. ``t_tol_s`` and
    ``noise_floor_rel`` are independent of the fit and are populated whenever the
    data supports them — a refused τ does not cost the campaign its hold time.
    """

    model: str = "exponential"
    channel: int = 0
    run_id: str = ""
    leg: str = ""
    setpoint_index: int = -1
    times_s: list[float] = field(default_factory=list)
    sigmas: list[float] = field(default_factory=list)
    tau_s: float = float("nan")
    tau_stderr_s: float = float("nan")
    sigma_0: float = float("nan")
    sigma_inf: float = float("nan")
    sigma_settled: float = float("nan")
    t_tol_s: float | None = None
    tol_rel: float = DEFAULT_TOL_REL
    n_settle: int = DEFAULT_N_SETTLE
    noise_floor_rel: float | None = None
    #: Measurement noise **plus** residual short-term drift. The two cannot be
    #: separated without a repeat taken with zero time between them, which is not
    #: physically available — so this is an UPPER BOUND on pure measurement noise.
    noise_floor_is_upper_bound: bool = True
    r_squared: float = float("nan")
    n_points: int = 0
    #: The temperature this series was held at, and — inseparably — which
    #: thermometer read it. They travel together because the rig has two, and a
    #: temperature reported without its source is the defect this pair closed:
    #: the air probe read up to 42 °C below the stage at the same setpoint. See
    #: :mod:`softae.analysis.conditions`.
    temperature_C: float = float("nan")
    temperature_source: str = TEMPERATURE_UNAVAILABLE
    fit_success: bool = False
    refusal: str = ""
    error_msg: str = ""
    #: τ from the R₁ channel — a **diagnostic beside** ``tau_s``, never a
    #: replacement for it. See the module docstring: the cell constant cancels, so
    #: these two must agree, and their disagreement is the finding.
    tau_r1_s: float = float("nan")
    tau_r1_stderr_s: float = float("nan")
    r1_fit_success: bool = False
    r1_refusal: str = ""
    #: ``|τ_σ − τ_R₁| / mean(τ_σ, τ_R₁)``; ``None`` unless *both* fits succeeded.
    tau_agreement_rel: float | None = None
    #: ``True`` when the two τ agree inside :data:`R1_AGREEMENT_TOL_REL`, ``False``
    #: when they do not, ``None`` when the comparison could not be made. The third
    #: state is load-bearing: "not checked" is not "checked and fine".
    r1_diagnostic_ok: bool | None = None

    def describe(self) -> str:
        """One line an operator can read at the bench."""
        head = (f"ch{self.channel} {self.leg or '?'}/S{self.setpoint_index}"
                f" {self.describe_temperature()}")
        tau = (f"tau={self.tau_s:.0f}s" if self.fit_success
               else f"tau=REFUSED({self.refusal or 'unknown'})")
        ttol = "t_tol=never" if self.t_tol_s is None else f"t_tol={self.t_tol_s:.0f}s"
        nf = ("noise=?" if self.noise_floor_rel is None
              else f"noise<={self.noise_floor_rel * 100:.2f}%")
        return (f"{head}: {tau}  {ttol}  {nf}  n={self.n_points}"
                f"  {self.describe_r1()}")

    def describe_temperature(self) -> str:
        """The hold temperature **with** its thermometer — never the number alone.

        An operator reading ``T=43C`` cannot tell a stage at 43 °C from a stage at
        85 °C whose air probe read 43. The source label is what makes the number
        actionable, so it is not optional formatting.
        """
        if not np.isfinite(self.temperature_C):
            return f"T=?[{self.temperature_source}]"
        return f"T={self.temperature_C:.1f}C[{self.temperature_source}]"

    def describe_r1(self) -> str:
        """The R₁ cross-check, said in the one place it can be acted on."""
        if not self.r1_fit_success:
            return f"tau(R1)=REFUSED({self.r1_refusal or 'not attempted'})"
        agree = self.tau_agreement_rel
        if agree is None:
            return f"tau(R1)={self.tau_r1_s:.0f}s (no sigma tau to compare)"
        flag = "" if self.r1_diagnostic_ok else "  ** CELL-CONSTANT PATH SUSPECT **"
        return f"tau(R1)={self.tau_r1_s:.0f}s (d={agree * 100:.2f}%){flag}"


# ── Model-free primitives ────────────────────────────────────────────────────

def settled_mean(sigmas: Sequence[float], *, n_settle: int = DEFAULT_N_SETTLE) -> float:
    """Mean of the last *n_settle* finite σ values (σ_∞, model-free)."""
    finite = [float(s) for s in sigmas if np.isfinite(s)]
    if not finite:
        return float("nan")
    tail = finite[-max(1, int(n_settle)):]
    return float(np.mean(tail))


def noise_floor(
    sigmas: Sequence[float], *, n_settle: int = DEFAULT_N_SETTLE
) -> float | None:
    """Relative scatter of the settled tail — an **upper bound** on σ noise.

    A conditioning tolerance below this can never be satisfied, which is why the
    run reports it as a first-class output rather than leaving it implicit. It is
    measurement noise *plus* whatever residual drift is left at the tail; the
    caller must label it as a bound, not as the noise itself.
    """
    finite = [float(s) for s in sigmas if np.isfinite(s)]
    tail = finite[-max(2, int(n_settle)):]
    if len(tail) < 2:
        return None
    mean = float(np.mean(tail))
    if not np.isfinite(mean) or mean == 0.0:
        return None
    return float(np.std(tail, ddof=1) / abs(mean))


def settling_time(
    times_s: Sequence[float],
    sigmas: Sequence[float],
    *,
    tol_rel: float = DEFAULT_TOL_REL,
    n_settle: int = DEFAULT_N_SETTLE,
) -> float | None:
    """First *t* after which **every** later σ is within *tol_rel* of σ_∞.

    ``None`` when the series never settles inside the observation window — an
    honest answer, and the one the campaign needs, because it says the hold was
    not long enough rather than inventing a time that was never demonstrated.

    The settled block must contain at least *n_settle* points: a "settled" run of
    two points at the end of a still-drifting series is scatter, not evidence.
    """
    t = np.asarray(times_s, dtype=float)
    s = np.asarray(sigmas, dtype=float)
    if t.size != s.size or t.size == 0:
        return None
    ok = np.isfinite(t) & np.isfinite(s)
    t, s = t[ok], s[ok]
    if t.size < 2:
        return None

    target = settled_mean(s, n_settle=n_settle)
    if not np.isfinite(target) or target == 0.0:
        return None
    band = abs(target) * float(tol_rel)
    need = max(2, int(n_settle))

    within = np.abs(s - target) <= band
    for i in range(t.size - need + 1):
        if bool(np.all(within[i:])):
            return float(t[i])
    return None


def endorse_tolerance(
    tol_rel: float, noise_floor_rel: float | None
) -> tuple[bool, str]:
    """Can a proposed conditioning tolerance be met at all? (``report``'s refusal)

    A tolerance below the measured noise floor can never be satisfied, so a hold
    time derived from it would be a number with no achievable meaning. Refused
    rather than printed with a caveat.
    """
    if noise_floor_rel is None:
        return False, ("no noise floor measured for this channel — cannot say "
                       "whether the tolerance is achievable")
    if float(tol_rel) <= 0:
        return False, "a tolerance of zero or less can never be satisfied"
    if float(tol_rel) < float(noise_floor_rel):
        return False, (
            f"tol_rel {tol_rel * 100:.2f}% is BELOW the measured noise floor "
            f"{noise_floor_rel * 100:.2f}% — no hold length can satisfy it"
        )
    return True, (f"tol_rel {tol_rel * 100:.2f}% is above the {noise_floor_rel * 100:.2f}% "
                  f"noise floor and is achievable")


def settle_tol_rel_refusal(tol_rel: float) -> str | None:
    """Why *tol_rel* is not a usable settle band at all, or ``None`` if it is.

    The rule :class:`softae.core.run_plan.SettlePlan` has enforced since it was
    written, lifted out so its later callers do not restate it — a settle band
    that means one thing to the campaign path and another to a tool is exactly
    the divergence a shared criterion module exists to prevent.

    It **returns** the reason instead of raising, because the callers differ in
    what they raise and only the criterion is worth sharing: a frozen dataclass
    refusing its own construction wants ``ValueError``, while a tool refusing
    before it heats anything wants its own ``RefuseToStart``.

    Only the non-positive case lives here, because only it is universal — a zero
    or negative band can never be satisfied by any series whatsoever. How
    *loose* a band a caller will accept is that caller's policy: it depends on
    what a false ``settled`` costs there, and this module has no view on it.
    """
    if float(tol_rel) <= 0:
        return "settle_tol_rel must be positive; a zero band can never be satisfied"
    return None


def _sign_changes(diffs: np.ndarray, *, threshold: float) -> int:
    """Sign changes in a smoothed first difference, ignoring sub-noise steps."""
    if diffs.size < 2:
        return 0
    kernel = np.ones(3) / 3.0
    smooth = np.convolve(diffs, kernel, mode="valid") if diffs.size >= 3 else diffs
    signs = np.sign(smooth[np.abs(smooth) > threshold])
    if signs.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(signs) != 0))


# ── Fitters ──────────────────────────────────────────────────────────────────

class _BaseEquilibrationFitter:
    """Shared plumbing: the model-free numbers every model reports."""

    model = "base"

    def _seed(
        self,
        times_s: Sequence[float],
        sigmas: Sequence[float],
        *,
        channel: int,
        run_id: str,
        leg: str,
        setpoint_index: int,
        tol_rel: float,
        n_settle: int,
    ) -> EquilibrationResult:
        t_tol = settling_time(times_s, sigmas, tol_rel=tol_rel, n_settle=n_settle)
        return EquilibrationResult(
            model=self.model,
            channel=channel,
            run_id=run_id,
            leg=leg,
            setpoint_index=setpoint_index,
            times_s=[float(v) for v in times_s],
            sigmas=[float(v) for v in sigmas],
            sigma_settled=settled_mean(sigmas, n_settle=n_settle),
            t_tol_s=t_tol,
            tol_rel=float(tol_rel),
            n_settle=int(n_settle),
            noise_floor_rel=noise_floor(sigmas, n_settle=n_settle),
            n_points=int(len(list(sigmas))),
        )


class ToleranceOnlyFitter(_BaseEquilibrationFitter):
    """``"none"`` — t_tol and the settled mean, with **no fit attempted**.

    A deliberate registry member rather than a placeholder: a run that wants the
    model-free number should be able to ask for it without a fitter pretending to
    have found a τ. ``fit_success`` is False and ``refusal`` says why, so the
    absence of τ is recorded as a choice rather than read as a failure.
    """

    model = "none"

    def fit(
        self,
        times_s: Sequence[float],
        sigmas: Sequence[float],
        *,
        channel: int = 0,
        run_id: str = "",
        leg: str = "",
        setpoint_index: int = -1,
        tol_rel: float = DEFAULT_TOL_REL,
        n_settle: int = DEFAULT_N_SETTLE,
    ) -> EquilibrationResult:
        result = self._seed(times_s, sigmas, channel=channel, run_id=run_id, leg=leg,
                            setpoint_index=setpoint_index, tol_rel=tol_rel,
                            n_settle=n_settle)
        result.refusal = REFUSAL_NO_MODEL
        result.error_msg = "model 'none': t_tol only, no relaxation fitted"
        return result


class ExponentialRelaxationFitter(_BaseEquilibrationFitter):
    """``"exponential"`` — σ(t) = σ_∞ + (σ₀ − σ_∞)·exp(−t/τ).

    **The scaling matters.** ``curve_fit``'s default step is unit-scaled and τ
    lives in the 10²–10⁴ s range, so an unscaled fit wanders and then reports
    convergence — the same class of defect as the E0/E1 ``x_scale`` bug. Time is
    therefore rescaled by a seed taken from the model-free ``t_tol`` and the fit
    is done in units of that seed, then converted back.
    """

    model = "exponential"

    def fit(
        self,
        times_s: Sequence[float],
        sigmas: Sequence[float],
        *,
        channel: int = 0,
        run_id: str = "",
        leg: str = "",
        setpoint_index: int = -1,
        tol_rel: float = DEFAULT_TOL_REL,
        n_settle: int = DEFAULT_N_SETTLE,
    ) -> EquilibrationResult:
        result = self._seed(times_s, sigmas, channel=channel, run_id=run_id, leg=leg,
                            setpoint_index=setpoint_index, tol_rel=tol_rel,
                            n_settle=n_settle)
        t = np.asarray(times_s, dtype=float)
        s = np.asarray(sigmas, dtype=float)

        # Order is deliberate: input validity, then "is there a relaxation at
        # all", then the fit. Each refusal below fires only when the ones above
        # it have already passed, so the reported reason is the first true one.
        if t.size != s.size or t.size == 0 or not np.all(np.isfinite(s)) \
                or not np.all(np.isfinite(t)):
            return _refuse(result, REFUSAL_SIGMA_UNAVAILABLE,
                           "a sigma is NULL or non-finite; P.20 stores NULL when the "
                           "geometry is absent, and a NaN must not become a point")
        if t.size < MIN_POINTS_FOR_TAU:
            return _refuse(result, REFUSAL_TOO_FEW_POINTS,
                           f"{t.size} points; three free parameters need "
                           f"≥ {MIN_POINTS_FOR_TAU}")

        sigma_inf_hat = result.sigma_settled
        sigma_0_hat = float(s[0])
        result.sigma_0, result.sigma_inf = sigma_0_hat, sigma_inf_hat
        tail = s[-max(2, int(n_settle)):]
        s_noise = float(np.std(tail, ddof=1)) if tail.size >= 2 else 0.0
        amplitude = abs(sigma_0_hat - sigma_inf_hat)

        if amplitude < NOISE_REFUSAL_FACTOR * s_noise:
            return _refuse(result, REFUSAL_NOISE_DOMINATED,
                           f"|sigma_0 - sigma_inf| = {amplitude:.3g} is below "
                           f"{NOISE_REFUSAL_FACTOR:g}x the {s_noise:.3g} tail noise; "
                           f"the series is already settled, tau is not zero")
        if _sign_changes(np.diff(s), threshold=s_noise) > 1:
            return _refuse(result, REFUSAL_NON_MONOTONIC,
                           "more than one sign change in the smoothed first "
                           "difference; a one-relaxation model cannot describe two")

        t_span = float(t[-1] - t[0])
        # 2 % of an exponential is reached at ~3.9 tau, so t_tol/3.9 is the right
        # order for the seed; the span/4 fallback covers a series that never met
        # the tolerance at all.
        seed = (result.t_tol_s / 3.9) if result.t_tol_s else (t_span / 4.0)
        seed = float(seed) if np.isfinite(seed) and seed > 0 else max(t_span, 1.0) / 4.0

        def _model(x: np.ndarray, s_inf: float, s_zero: float, tau_scaled: float):
            return s_inf + (s_zero - s_inf) * np.exp(-x / tau_scaled)

        try:
            from scipy.optimize import curve_fit

            popt, pcov = curve_fit(
                _model, (t - t[0]) / seed, s,
                p0=(sigma_inf_hat, sigma_0_hat, 1.0),
                bounds=([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, np.inf]),
                maxfev=20000,
            )
        except Exception as exc:
            return _refuse(result, REFUSAL_UNCONVERGED, f"curve_fit failed: {exc}")

        if not np.all(np.isfinite(pcov)):
            return _refuse(result, REFUSAL_UNCONVERGED,
                           "non-finite covariance; the parameters are not determined")

        tau = float(popt[2]) * seed
        result.sigma_inf = float(popt[0])
        result.sigma_0 = float(popt[1])
        result.tau_s = tau
        result.tau_stderr_s = float(np.sqrt(pcov[2][2])) * seed

        if not np.isfinite(tau) or tau <= 0:
            return _refuse(result, REFUSAL_UNCONVERGED, f"non-physical tau {tau:.3g} s")
        if t_span < MIN_WINDOWS_PER_TAU * tau:
            return _refuse(result, REFUSAL_WINDOW_SHORTER_THAN_TAU,
                           f"window {t_span:.0f}s < {MIN_WINDOWS_PER_TAU:g}x the fitted "
                           f"tau {tau:.0f}s; that is an extrapolation, not a fit")

        pred = _model((t - t[0]) / seed, *popt)
        ss_res = float(np.sum((s - pred) ** 2))
        ss_tot = float(np.sum((s - float(np.mean(s))) ** 2))
        result.r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        result.fit_success = True
        return result


def _refuse(result: EquilibrationResult, refusal: str, why: str) -> EquilibrationResult:
    """Record a refusal on *result* — never raise, never emit a number."""
    result.fit_success = False
    result.tau_s = float("nan")
    result.tau_stderr_s = float("nan")
    result.refusal = refusal
    result.error_msg = why
    logger.info("equilibration_fit_refused", channel=result.channel, leg=result.leg,
                setpoint_index=result.setpoint_index, refusal=refusal, detail=why)
    return result


#: Registry mapping model name → fitter class (mirrors ``THERMAL_MODELS``).
EQUILIBRATION_MODELS: dict[str, type] = {
    "exponential": ExponentialRelaxationFitter,
    "none": ToleranceOnlyFitter,
}


def make_equilibration_fitter(model: str):
    """Return a fitter instance for *model* (``"exponential"`` or ``"none"``)."""
    try:
        return EQUILIBRATION_MODELS[model]()
    except KeyError:
        raise AnalysisError(
            f"unknown equilibration model '{model}'; "
            f"available: {sorted(EQUILIBRATION_MODELS)}"
        ) from None


def r1_conductance(r1_ohms: Sequence[Any]) -> list[float]:
    """``1/R₁`` — the quantity σ is proportional to, with the same τ.

    ``σ = K/R₁``, so ``1/R₁`` is σ divided by the cell constant. Scaling an
    exponential's amplitude leaves its τ untouched, which is what makes
    τ(1/R₁) ≡ τ(σ) an *exact* identity rather than an approximation, and therefore
    what makes a disagreement diagnostic rather than expected.

    A NULL, non-finite or non-positive R₁ becomes ``NaN`` on purpose: the fitter's
    own refusal is the correct outcome, and dropping the point would shorten the
    series behind the caller's back.
    """
    out: list[float] = []
    for value in r1_ohms:
        try:
            r = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            out.append(float("nan"))
            continue
        out.append(1.0 / r if np.isfinite(r) and r > 0 else float("nan"))
    return out


def _matched_to(values: Sequence[float], reference: Sequence[float]) -> list[float]:
    """Rescale *values* to the magnitude of *reference*. τ is unaffected; noise is.

    ``curve_fit``'s convergence criteria are partly absolute, so a series living
    at 10⁻⁶ and the same series at 10⁻⁴ stop at slightly different optima — the two
    τ then differ by ~10⁻⁴ *relative* for purely numerical reasons. That is small,
    but this diagnostic exists to say whether a difference is real, and a floor of
    numerical disagreement is exactly what it must not have.

    A single multiplicative constant cannot change an exponential's τ, so this
    **cannot** hide a genuine disagreement: a cell constant that drifts across the
    series still changes the shape, and shape is all τ sees.
    """
    scale = _matching_scale(values, reference)
    return [float(v) * scale for v in values]


def _matching_scale(values: Sequence[float], reference: Sequence[float]) -> float:
    ref = np.abs(np.asarray(list(reference), dtype=float))
    own = np.abs(np.asarray(list(values), dtype=float))
    if ref.size != own.size or ref.size == 0:
        return 1.0
    ref_mean, own_mean = float(np.mean(ref)), float(np.mean(own))
    if not (np.isfinite(ref_mean) and np.isfinite(own_mean)) or own_mean == 0.0 \
            or ref_mean == 0.0:
        return 1.0
    return ref_mean / own_mean


def add_r1_diagnostic(
    result: EquilibrationResult,
    times_s: Sequence[float],
    r1_ohms: Sequence[Any],
    *,
    tol_rel: float = DEFAULT_TOL_REL,
    n_settle: int = DEFAULT_N_SETTLE,
) -> EquilibrationResult:
    """Fit τ on the R₁ channel and record it **beside** the σ-based τ.

    Mutates and returns *result*. It touches only the ``r1_*`` fields: σ remains
    the primary observable and a refused σ fit is not rescued by a successful R₁
    one. The reverse also holds — an R₁ that is NULL for even one round refuses
    with :data:`REFUSAL_R1_UNAVAILABLE` rather than fitting a shortened series,
    because R₁ goes NULL precisely when a circuit fit failed and that point's σ is
    suspect too.
    """
    conductance = r1_conductance(r1_ohms)
    if not conductance or not all(np.isfinite(g) for g in conductance):
        result.r1_refusal = REFUSAL_R1_UNAVAILABLE
        result.tau_r1_s = float("nan")
        result.r1_fit_success = False
        result.r1_diagnostic_ok = None
        return result
    conductance = _matched_to(conductance, result.sigmas)

    fitted = ExponentialRelaxationFitter().fit(
        times_s, conductance, channel=result.channel, run_id=result.run_id,
        leg=result.leg, setpoint_index=result.setpoint_index, tol_rel=tol_rel,
        n_settle=n_settle)
    result.r1_fit_success = fitted.fit_success
    result.r1_refusal = fitted.refusal
    result.tau_r1_s = fitted.tau_s
    result.tau_r1_stderr_s = fitted.tau_stderr_s
    result.tau_agreement_rel = tau_agreement(result.tau_s, fitted.tau_s) \
        if (result.fit_success and fitted.fit_success) else None
    result.r1_diagnostic_ok = (
        None if result.tau_agreement_rel is None
        else bool(result.tau_agreement_rel <= R1_AGREEMENT_TOL_REL))
    if result.r1_diagnostic_ok is False:
        logger.warning(
            "equilibration_r1_tau_disagrees", channel=result.channel,
            leg=result.leg, setpoint_index=result.setpoint_index,
            tau_sigma_s=result.tau_s, tau_r1_s=result.tau_r1_s,
            relative_difference=result.tau_agreement_rel,
            detail="sigma = K/R1 with K constant, so these must agree; a material "
                   "difference means the cell-constant path is wrong",
        )
    return result


def tau_agreement(tau_sigma_s: float, tau_r1_s: float) -> float | None:
    """Symmetric relative difference between two τ, or ``None`` if either is unusable.

    Symmetric rather than "relative to σ" so the number does not depend on which
    of two equally-good fits is called the reference.
    """
    try:
        a, b = float(tau_sigma_s), float(tau_r1_s)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    mean = (abs(a) + abs(b)) / 2.0
    return None if mean == 0.0 else float(abs(a - b) / mean)


def fit_equilibration(
    model: str,
    times_s: Sequence[float],
    sigmas: Sequence[float],
    *,
    channel: int = 0,
    run_id: str = "",
    leg: str = "",
    setpoint_index: int = -1,
    tol_rel: float = DEFAULT_TOL_REL,
    n_settle: int = DEFAULT_N_SETTLE,
) -> EquilibrationResult:
    """Fit one σ(t) series with the selected relaxation *model*.

    Never raises for data reasons: an unfittable series comes back with
    ``fit_success=False`` and a populated ``refusal``. Only an unknown *model*
    raises, because that is a caller bug rather than a measurement outcome.
    """
    return make_equilibration_fitter(model).fit(
        times_s, sigmas, channel=channel, run_id=run_id, leg=leg,
        setpoint_index=setpoint_index, tol_rel=tol_rel, n_settle=n_settle,
    )


# ── Reading a recorded run back ──────────────────────────────────────────────

#: Columns the σ(t) reconstruction needs. No schema change: every one of these is
#: already written by ``analysis.eis.router`` on an ordinary EIS shot.
#:
#: ``f.R1`` rides along for the τ cross-check. It is already in the row the join
#: reads, so carrying it costs one column and buys the cell-constant diagnostic.
#:
#: ``c.stage_temp_pv_C`` is here because ``c.chamber_air_C`` is the humidity
#: sensor's chamber-air reading, not the sample's. This query selected the air
#: probe alone until 2026-08-11, when the columns were still named ``temp_pv_C`` /
#: ``temp_sp_C`` and read like an SP/PV pair off one instrument; see
#: :mod:`softae.analysis.conditions` for what that cost. Both are read and
#: :func:`~softae.analysis.conditions.resolve_temperature_C`
#: decides between them, so the choice is made in one place for the whole system.
_SERIES_SQL = """
SELECT m.measurement_id, m.channel, m.timestamp, m.eis_file_path,
       f.sigma_S_per_cm, f.R1, c.stage_temp_sp_C, c.stage_temp_pv_C, c.chamber_air_C,
       c.rh_sp_pct, c.rh_pv_pct
FROM measurements m
LEFT JOIN fit_results f ON f.measurement_id = m.measurement_id
LEFT JOIN conditions  c ON c.measurement_id = m.measurement_id
WHERE m.run_id = ?
ORDER BY m.timestamp, m.measurement_id
"""


def load_sigma_series(store: Any, run_id: str, sidecar: dict[str, Any]) -> dict[
        tuple[int, str, int, str], list[dict[str, Any]]]:
    """Reconstruct σ(t) per coordinate by joining measurements × fits × conditions.

    The **coordinate** is the one thing the database cannot supply — ``router``
    reads a fixed list of tags and drops the rest — so it comes from the sidecar
    this run wrote, keyed on the step name. The link is
    ``measurements.eis_file_path``, whose stem the router derives from the step
    name (``<step>_ch<N>.txt`` for any name that is not the Arrhenius sweep's).

    Returns ``{(channel, leg, setpoint_index, kind): [point, …]}`` ordered by
    ``t_since_hold_s``. Points whose σ is NULL are **kept with ``sigma=None``**,
    so the fitter can refuse them rather than silently seeing a shorter series.

    Each point carries ``temperature_C`` **and** ``temperature_source``, never one
    without the other. The two raw reads survive beside them under names that say
    which instrument they came from — ``stage_temp_pv_C`` and ``chamber_air_C`` —
    because the RH physics still needs the humidity sensor's own air temperature
    even though it is the wrong number for the sample.
    """
    by_stem: dict[str, dict[str, Any]] = {
        f"{p['step_name']}_ch{int(p['channel'])}": p
        for p in (sidecar.get("points") or [])
    }
    out: dict[tuple[int, str, int, str], list[dict[str, Any]]] = {}
    for row in store._conn.execute(_SERIES_SQL, (run_id,)).fetchall():
        (mid, channel, timestamp, path, sigma, r1,
         t_sp, stage_pv, air_pv, rh_sp, rh_pv) = row
        stem = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
        if stem.endswith(".txt"):
            stem = stem[:-4]
        point = by_stem.get(stem)
        if point is None:
            continue
        key = (int(channel), str(point["leg"]), int(point["setpoint_index"]),
               str(point.get("kind", "series")))
        temperature_C, temperature_source = resolve_temperature_C(
            stage_pv_C=stage_pv, stage_sp_C=t_sp, chamber_air_C=air_pv)
        out.setdefault(key, []).append({
            "measurement_id": int(mid),
            "t_since_hold_s": float(point["t_since_hold_s"]),
            "round_index": int(point["round_index"]),
            "sigma": None if sigma is None else float(sigma),
            "R1": None if r1 is None else float(r1),
            "timestamp": timestamp,
            "temperature_C": temperature_C,
            "temperature_source": temperature_source,
            "temp_sp_C": t_sp,
            "stage_temp_pv_C": stage_pv,
            # Named for the instrument, matching the column since the 2026-08-11 rename.
            # The RH physics needs the humidity sensor's own air temperature; it is
            # simply not the sample's.
            "chamber_air_C": air_pv,
            "rh_sp_pct": rh_sp, "rh_pv_pct": rh_pv,
        })
    for points in out.values():
        points.sort(key=lambda p: p["t_since_hold_s"])
    return out


#: Every stored spectrum of a run, keyed the way :func:`load_sigma_series` keys it.
_ARC_SQL = """
SELECT m.channel, m.eis_file_path, m.payload_path
FROM measurements m
WHERE m.run_id = ?
ORDER BY m.measurement_id
"""


def _payload_arc(project_dir: Any, payload_path: str) -> Any:
    """One payload's arc-closure state, or ``UNKNOWN`` when it cannot be read."""
    from pathlib import Path

    import xarray as xr

    from softae.analysis.eis.arc import UNKNOWN, ArcClosure, arc_closure
    from softae.analysis.eis_data import FREQ_DIM

    path = Path(payload_path)
    if not path.is_absolute():
        path = Path(project_dir) / path
    try:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            return arc_closure(ds[FREQ_DIM].values, ds["z_imag_neg"].values,
                               ds["phase"].values if "phase" in ds else None)
    except (OSError, KeyError, ValueError):
        return ArcClosure(UNKNOWN, reason="payload unreadable")


def arc_closure_rates(store: Any, run_id: str,
                      sidecar: dict[str, Any]) -> dict[str, Any]:
    """How often the semicircle closed in band, per setpoint block and per channel.

    Read from the stored payloads rather than from ``fit_results``: the check
    post-dates every row already on disk, and the spectrum is the evidence in
    either case. Coordinates come from the sidecar exactly as
    :func:`load_sigma_series` takes them, so these blocks are the blocks the rest
    of the report names.

    Returns ``{"n", "n_open", "n_unknown", "by_block", "by_channel"}``; the two
    maps hold ``[open, total]``.
    """
    from softae.analysis.eis.arc import OPEN, UNKNOWN

    by_stem = {f"{p['step_name']}_ch{int(p['channel'])}": p
               for p in (sidecar.get("points") or [])}
    blocks: dict[tuple[str, int], list[int]] = {}
    channels: dict[int, list[int]] = {}
    total = n_open = n_unknown = 0
    for channel, path, payload in store._conn.execute(_ARC_SQL, (run_id,)).fetchall():
        stem = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
        point = by_stem.get(stem[:-4] if stem.endswith(".txt") else stem)
        if point is None or not payload:
            continue
        arc = _payload_arc(store.project_dir, payload)
        total += 1
        n_open += arc.state == OPEN
        n_unknown += arc.state == UNKNOWN
        key = (str(point["leg"]), int(point["setpoint_index"]))
        for tally in (blocks.setdefault(key, [0, 0]),
                      channels.setdefault(int(channel), [0, 0])):
            tally[0] += arc.state == OPEN
            tally[1] += 1
    return {"n": total, "n_open": n_open, "n_unknown": n_unknown,
            "by_block": blocks, "by_channel": channels}


def series_temperature(points: Sequence[dict[str, Any]]) -> tuple[float, str]:
    """The temperature a held series sat at, and which thermometer says so.

    Median rather than mean: a setpoint's first round is taken while the stage is
    still arriving, and one approach transient must not drag the number that labels
    the whole hold. Points that resolved to no thermometer are skipped — they carry
    no temperature to average — and a series whose rounds resolved to *different*
    instruments comes back labelled ``mixed`` rather than adopting the first one's
    label. See :func:`~softae.analysis.conditions.combine_temperature_sources`.
    """
    usable = [p for p in points
              if str(p.get("temperature_source", TEMPERATURE_UNAVAILABLE))
              != TEMPERATURE_UNAVAILABLE
              and np.isfinite(float(p.get("temperature_C", float("nan"))))]
    if not usable:
        return float("nan"), TEMPERATURE_UNAVAILABLE
    source = combine_temperature_sources(p["temperature_source"] for p in usable)
    return float(np.median([float(p["temperature_C"]) for p in usable])), source


def fit_run(
    series: dict[tuple[int, str, int, str], list[dict[str, Any]]],
    *,
    model: str = "exponential",
    run_id: str = "",
    tol_rel: float = DEFAULT_TOL_REL,
    n_settle: int = DEFAULT_N_SETTLE,
    kind: str = "series",
) -> list[EquilibrationResult]:
    """Fit every ``kind`` coordinate in a loaded run, sorted for stable output.

    A NULL σ is passed through as ``NaN`` on purpose: the fitter's
    ``sigma_unavailable`` refusal is the correct outcome, and dropping the point
    here would hide a geometry gap behind a shorter but apparently clean series.

    Every series also gets the R₁ cross-check (:func:`add_r1_diagnostic`), which
    is why it is not opt-in: a consistency check nobody remembers to ask for is
    one that never runs.

    Each result also carries the hold temperature **and its source**
    (:func:`series_temperature`), so no consumer downstream has to guess which of
    the rig's two thermometers produced the number it is about to put in a 1/T.
    """
    results: list[EquilibrationResult] = []
    for key in sorted(series, key=lambda k: (k[1], k[2], k[0], k[3])):
        channel, leg, sp_idx, point_kind = key
        if kind and point_kind != kind:
            continue
        points = series[key]
        times = [p["t_since_hold_s"] for p in points]
        sigmas = [float("nan") if p["sigma"] is None else p["sigma"] for p in points]
        result = fit_equilibration(
            model, times, sigmas, channel=channel, run_id=run_id, leg=leg,
            setpoint_index=sp_idx, tol_rel=tol_rel, n_settle=n_settle,
        )
        result.temperature_C, result.temperature_source = series_temperature(points)
        results.append(add_r1_diagnostic(
            result, times, [p.get("R1") for p in points],
            tol_rel=tol_rel, n_settle=n_settle))
    return results


# ── Session drift, at zero instrument cost ───────────────────────────────────

def session_drift(
    results: Sequence[EquilibrationResult], *, tol_rel: float = DEFAULT_TOL_REL,
) -> list[dict[str, Any]]:
    """First settled block of the up leg vs last settled block of the down leg.

    Both are at the same nominal condition — the up leg starts where the down leg
    ends — so their disagreement is **session drift**: the sample, the cell or the
    instrument moving over the nine hours between them. It is the same reasoning
    that put ``DRIFT_REPEAT_ROLE`` in the commissioning path, and it doubles as
    question 3's retrace evidence at the reference point.

    It costs **no instrument time**. The spec originally bought this with two
    ``Longest`` rounds per setpoint, retired on the argument that they acquired
    points below a ~9 Hz phase-reliable floor. That floor rested on the ``Z_φ``
    ceiling ``analysis/eis/envelope.py`` has since **withdrawn**, so the retirement
    now stands on cost rather than on a floor — 0.2 Hz for reach nothing here needs.
    Either way the blocks compared here are the ordinary settled tails that the
    σ(t) series already produces.

    The yardstick is the run's **own measured noise floor**, not a typed constant:
    a drift smaller than the scatter of the settled block is not evidence of
    anything. ``significant`` is ``None`` when no noise floor could be measured —
    "not checked" is not "checked and fine".
    """
    by_key = {(r.leg, r.setpoint_index, r.channel): r for r in results}
    down_indices = [sp for (leg, sp, _ch) in by_key if leg == "down"]
    if not down_indices:
        return []
    last_down = max(down_indices)

    rows: list[dict[str, Any]] = []
    for channel in sorted({ch for (_leg, _sp, ch) in by_key}):
        start = by_key.get(("up", 0, channel))
        end = by_key.get(("down", last_down, channel))
        if start is None or end is None:
            continue
        s0, s1 = start.sigma_settled, end.sigma_settled
        mean = (abs(s0) + abs(s1)) / 2.0 if np.isfinite(s0) and np.isfinite(s1) else 0.0
        drift = float(abs(s0 - s1) / mean) if mean > 0 else None
        floors = [f for f in (start.noise_floor_rel, end.noise_floor_rel)
                  if f is not None]
        floor = max(floors) if floors else None
        rows.append({
            "channel": channel,
            "start": {"leg": "up", "setpoint_index": 0,
                      "sigma_settled": _finite_or_none(s0)},
            "end": {"leg": "down", "setpoint_index": last_down,
                    "sigma_settled": _finite_or_none(s1)},
            "drift_rel": drift,
            "noise_floor_rel": floor,
            "tol_rel": float(tol_rel),
            "significant": (None if drift is None or floor is None
                            else bool(drift > max(floor, float(tol_rel)))),
        })
    return rows


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


# ── The adaptive settle criterion — the run's own stopping rule ──────────────
#
# The 2026-08-11 production run held every setpoint for a fixed 15 rounds. The
# evidence says that is right once and wrong seven times: the σ swing at the
# first setpoint was 1600–2800 %, at the second 57–1370 %, and at the third and
# fourth 0.5–8.5 % and 0.8–3.1 % — flat to within the noise. Seven of the eight
# setpoints were over-held, at 45 minutes each.
#
# So `rounds_per_setpoint` becomes a CEILING and the series stops when σ stops
# moving. Everything below is pure: it takes a window of fits and returns a
# verdict, with no clock, no store and no chamber, because the one decision that
# must never be got wrong here is *which channels count as evidence* and that is
# not a decision worth needing a rig to test.
#
# **The σ criterion never reads a setpoint, and no gate here may make σ wait on
# the PV *reaching* one.** In the 2026-08-11 run the chamber took ~5000 s to
# bring 85 °C down to its commanded 15 %RH — it arrives (min PV 13.63 there), but
# far outside the 1800 s `rh_approach_timeout_s`, so 4 of 16 approaches timed
# out. A rule that waited for RH-in-band would therefore fire late or never at
# exactly the setpoints where hold length matters, and the run would degenerate
# to the ceiling. σ is what the campaign configures a hold time from; σ is what
# is graded.
#
# A **stability** test is a different thing and is permitted: `rh_window_spread`
# compares the PV series *to itself* over the judged window and is given no
# setpoint to read. Under a chamber pinned above its command but steady, a
# tracking gate never fires and this one fires immediately. What it withholds is
# `settled` while the environment is genuinely still moving, which is the
# intended behaviour. **If a later edit hands this function a setpoint, the
# prohibition above is back in force.**

#: The setpoint stopped because σ stopped moving.
SETTLE_SETTLED = "settled"
#: The setpoint ran out of rounds. The criterion *was* evaluable and said no.
SETTLE_CEILING = "ceiling"
#: The setpoint ran out of rounds and the criterion was **never evaluable** —
#: too few channels ever carried usable evidence. Spelled apart from
#: :data:`SETTLE_CEILING` because "σ was still moving" and "nothing here could
#: tell us whether σ was moving" are different findings and only one of them is
#: about the sample.
SETTLE_NOT_EVALUABLE = "not_evaluable"
#: The criterion was switched off; the setpoint ran exactly to the ceiling.
SETTLE_DISABLED = "disabled"

#: Must exceed the run's measured noise floor (median 5.98 % over 96 series) or
#: the criterion can never be met. 10 % clears it with room for the 22 of 96
#: series that scattered above 20 % to still fail honestly rather than silently.
DEFAULT_SETTLE_TOL_REL = 0.10
#: Consecutive rounds that must all sit inside the tolerance. Two rounds is a
#: coincidence at this noise level; three is a claim.
DEFAULT_SETTLE_N_ROUNDS = 3
#: Below this many participating channels the window is not evidence, and the
#: setpoint runs to its ceiling instead of "settling" on one channel's opinion.
DEFAULT_SETTLE_MIN_CHANNELS = 3

#: *"The caller never mentioned a board minimum"*, told apart from *"the caller
#: asked for no board minimum at all"*. The two want opposite behaviour and
#: ``None`` already spells the second, so the default cannot also be ``None``.
#:
#: The operator's 2026-09-16 ruling (`[a282]`, T11.33) takes the board-level
#: participating-well minimum **off the autonomous campaign path** — "each
#: individual well valued equally" — and leaves it on the two tool paths
#: (`eis_validate_hold.py`, `workflows/equilibration.py`), which are validation
#: runs and not optimisation runs. So it is a **policy** and not a deletion:
#: ``board_minimum=None`` judges per well, an int refuses below it, and a caller
#: that has never heard of the parameter keeps :attr:`min_channels` exactly.
_BOARD_MINIMUM_UNSET: Any = object()
#: ~3 τ at the session's first setpoint (τ = 425–575 s measured, films drying
#: from ambient to 15 %RH). The first setpoint carries essentially the whole
#: transient, so it gets its own floor.
DEFAULT_MIN_HOLD_FIRST_S = 1500.0
#: Every later setpoint: the films are already dry and the swing is single-digit
#: percent by 65 °C, but the chamber still has to re-establish RH.
DEFAULT_MIN_HOLD_S = 600.0

#: How close to the circuit model's own R₁ lower bound counts as *railed*. The
#: bounded least-squares path lands on the bound to within its own step size
#: rather than exactly on it, so an equality test would miss most railed fits.
RAILED_R1_TOL_REL = 1e-3

#: Range of the per-round RH medians a settle window may span and still count as
#: a *still* room. Measured on ``20260811T023757Z_equilibration_characterization``
#: over 3-round windows with 12 samples per round: steady windows cluster below
#: 1.0 %RH (93 % of 106) and genuine drift windows sit above 1.5, with ~1 % of
#: windows in the band between — so the threshold goes in the gap.
#:
#: **Provisional for small q.** At a campaign's q = 4 the per-round median is
#: taken over 4 samples rather than 12, so the window spread runs somewhat
#: larger. ``SettleOutcome.rh_spread_pct`` records the achieved spread on every
#: phase precisely so this number re-derives itself from real campaigns instead
#: of staying an assertion — the same posture :func:`window_noise_floor` and
#: :func:`endorse_tolerance` already take toward ``settle_tol_rel``.
DEFAULT_RH_STABILITY_PCT = 1.5

#: Why a channel was left out of a settle window.
EXCLUDED_ABSENT = "absent"
EXCLUDED_SIGMA_NULL = "sigma_null"
EXCLUDED_RAILED = "railed_R1"
EXCLUDED_ZERO_MEAN = "zero_mean"

# ── Words only the campaign/adopt policy speaks (F6, rulings 2026-12-15) ─────
#
# Spoken only when a caller passes a :class:`WellPolicy`; the two tool paths
# never do, so their verdicts are unchanged (``settle_unsettleable_wells_spec``
# sec. 7). Each names a well that waiting cannot fix, so none of them blocks.

#: The spectrum ran into ``[eis.instrument] z_max_ohm`` (S1). Neither blocks nor
#: certifies under either criterion; the production read is still taken.
EXCLUDED_ABOVE_CEILING = "above_ceiling"
#: A well the caller removed from the settle on purpose (S2) -- a hand-cast
#: reference well -- told apart from a sweep that never ran.
EXCLUDED_REFERENCE = "reference"
#: A re-read well measured on a sparser cadence and never in the gate (ruling
#: 2026-12-17, ``reread_joint_read_spec`` sec. 3.4). Not :data:`EXCLUDED_REFERENCE`:
#: that names a material role measured every round, this a sample on a schedule.
#: Its own sparser series gets a *spectator* word, which is never stored here.
EXCLUDED_SPECTATED = "spectated"
#: Ruling D1: the share of a round's finite points above the ceiling at which a
#: well is ``above_ceiling``. A failed fit needs only one point over.
ABOVE_CEILING_MIN_SHARE = 0.10
#: A judged well over tolerance whose σ window moves both up and down by more
#: than the tolerance (S5 as amended by ruling E1): scatter, not drift, so more
#: rounds will not settle it.
WELL_ERRATIC = "erratic"
#: A judged well over tolerance that is not :data:`WELL_ERRATIC` -- a one-way
#: move, or one whose reversal is within the tolerance: still moving, and
#: always blocks (S3 names it so a holding board says which well holds it).
WELL_DRIFTING = "drifting"
#: Ruling D4: one erratic well may be set aside per this many judged wells,
#: rounded down, minimum one.
ERRATIC_WELLS_PER_JUDGED = 4
#: Ruling E2: a set-aside must leave at least this many wells deciding, or
#: nothing is set aside and the window is not settled.
MIN_DECIDING_WELLS = 2

#: Why an RH window could not certify. These two must never collapse into one:
#: :data:`RH_MOVED` is a **verdict** — the room was observed and it moved — while
#: :data:`EXCLUDED_RH_UNREADABLE` is an **absence**, and absence of evidence is
#: not evidence. The first leaves the window evaluable and saying "no"; the
#: second makes it non-evaluable, mirroring the ``min_channels`` shortfall.
RH_MOVED = "rh_moved"
EXCLUDED_RH_UNREADABLE = "rh_unreadable"

# ── The rate criterion's vocabulary ──────────────────────────────────────────
#
# The deviation criterion above measures `max|σ − mean| / |mean|` over a window,
# and for a 3-round window that statistic **is** the window's noise floor to
# within a factor in [0.866, 1.000] — a scatter estimate being asked a question
# about motion. Run `20260820T183625Z_eis_validate` is the proof: one channel
# scattering ~90 % about a *stable* mean held a fifteen-channel board at the
# ceiling for an hour, and the verdict it produced was the same word a channel
# genuinely still drying produced. Those two want opposite actions from an
# operator — stop waiting versus wait longer — so they need different names.
#
# The separation is a two-parameter OLS of `ln σ` on `t`: a **slope** (motion)
# and a **residual** (scatter), gated on a confidence bound of the slope. It is
# not a relaxation fit — no σ_∞, no τ, no monotonicity requirement, no model —
# and it therefore survives τ's retirement. See :func:`log_rate`.

#: `U > tol` and the bound is driven by |ĝ|: the slope is itself significant, so
#: the cell is **still moving**. The one refusal here that is evidence about the
#: sample, and so the one that blocks.
RATE_MOVING = "rate_moving"
#: `U > tol` and the bound is driven by SE(ĝ): the cell is too noisy to be judged
#: at this tolerance. Spelled apart from :data:`RATE_MOVING` for the reason
#: :data:`SETTLE_NOT_EVALUABLE` is spelled apart from :data:`SETTLE_CEILING` —
#: "σ is moving" and "nothing here can tell us whether σ is moving" are different
#: findings and only one of them is about the sample.
RATE_UNDETECTABLE = "rate_undetectable"
#: Fewer than ``min_fit_points`` usable rounds in the window.
RATE_TOO_FEW_POINTS = "rate_too_few_points"
#: Even a **perfectly flat** channel could not have certified over this span at
#: this noise: `t(0.975, k−2)·SE(ĝ)` alone already exceeds the tolerance. This is
#: where :data:`MIN_WINDOWS_PER_TAU`'s discipline survives without its constant —
#: "a window shorter than the dynamics is an extrapolation, not a fit" becomes
#: span-vs-noise rather than span-vs-τ. A statement about the *observation* and
#: not about the sample, so it is not evaluable.
RATE_SPAN_TOO_SHORT = "rate_span_too_short"
#: The arc-closure **class** was not the same on every round of this window, so
#: the rounds before and after the change are not measurements of the same cell.
#: Operator ruling 2026-09-17, T11.46 refusal (c): a rate is a slope in log
#: space, so a **constant** extrapolation bias cancels exactly and only a
#: **changing** one corrupts it — and the bias is not constant while a film
#: hydrates and the arc walks closed, it shrinks from ~2.75× toward 1×. The
#: dangerous direction is the quiet one: a shrinking bias working against a
#: rising R₁ cancels to flat, so the board would certify ``settled`` on an
#: artefact and every later σ would inherit it silently.
#:
#: A statement about the *observation* and not about the sample, like
#: :data:`RATE_SPAN_TOO_SHORT` — and spelled apart from it rather than reusing
#: it, because reusing a word spells one finding with another finding's token.
RATE_ARC_CLASS_CHANGED = "rate_arc_class_changed"
#: The σ **basis** was not the same on every round of this window
#: (:func:`_bases_observed`): ``1/R₁`` from a full fit on some rounds,
#: ``1/R_arc`` from a closed film arc on others. Every basis is `1/R` for *some*
#: R, so the numbers are indistinguishable once they are in the window, and a
#: slope across the change measures the change of observable, not the cell.
#: Slice 2 makes this routine: a label flips across a hold (B → C on a drying
#: insulator, A ↔ U on 15/16 across RH).
#:
#: A statement about the *observation* and not about the sample, like
#: :data:`RATE_ARC_CLASS_CHANGED` -- and spelled apart from it because the two
#: are different findings: that one is one observable whose regime moved, this
#: is two observables. :func:`rate_check` **restarts** the well's regression at
#: the change and speaks this word only while the restarted run is too short to
#: judge; :func:`settle_check`, which has no regression to restart, excludes the
#: channel with it.
EXCLUDED_MIXED_BASIS = "mixed_basis"
#: This channel's **own** noise floor exceeds the relative tolerance, so no hold
#: length can ever certify it. :func:`window_noise_floor` takes the MEDIAN across
#: participants — deliberately — while the criterion aggregates with MAX, so the
#: two point in opposite directions by design and a single unsettleable cell can
#: hold a board whose tolerance was endorsed as achievable.
EXCLUDED_UNSETTLEABLE = "unsettleable"

#: df = 2, `t(0.975, 2) = 4.303` — the fewest points at which a confidence
#: interval exists at all, and the hard floor :func:`rate_check` never fits
#: below whatever it is asked for. k = 3 gives df = 1 and t = **12.706**, 6.5×
#: the z ≈ 1.96 a reader assumes, which would make :data:`RATE_UNDETECTABLE` the
#: universal verdict rather than a diagnosis.
SETTLE_MIN_FIT_POINTS = 4
#: df = 4, t = 2.776 — the fewest at which an interval is worth *quoting*, and
#: the default. `SE(ĝ) = s_resid/√Σ(tᵢ−t̄)² ≈ s_resid·√12/(T·√k)`: span enters
#: linearly and count only as √k, so more points is the weaker of the two levers
#: and this is a floor rather than a target.
DEFAULT_SETTLE_MIN_FIT_POINTS = 6

# ── The consensus rule: one round can be a different cell ────────────────────
#
# A round taken mid-transient is a **physically different** cell, not a noisier
# measurement of the same one, and the evidence that it was is on the fit itself:
# the arc closed on five rounds and was open on the sixth, or the fitter withheld
# a whole decade on one round and none on the others. So the exclusion is decided
# on the *shape of the fit*, never on the size of the residual — the operator
# ruled against statistical outlier removal by name (`[a243]`).

#: `n_points_dropped // 5`. The dropped count is the size of ``usable_points``'
#: mask (``circuit_fitting.py``), and at a mask boundary one frequency crossing a
#: finiteness or phase test moves it by ±1 between rounds of an identically
#: behaving cell — book-keeping noise. A swing of ±10 is a whole decade withheld,
#: which is a different spectrum. Exact equality would exclude a round for one
#: point of jitter; the bucket is sized so it cannot manufacture an exclusion out
#: of one. On `20260914T132645Z` it is constant on every cited channel, so
#: ``arc_state`` is the operative half and this guards the case where the state
#: agrees and the fit nonetheless saw a materially different spectrum.
SETTLE_CONSENSUS_DROP_BUCKET = 5
#: **At most one** round per channel per window. Two or more disagreements is not
#: an outlier, it is a channel that is not consensus-stable — the alternating
#: railed/unrailed shape — and nothing is excluded there: that case belongs to the
#: survivors mechanism, which already has a word for it.
SETTLE_CONSENSUS_MAX_EXCLUDED = 1

#: Which element of the shape disagreed. Carried as a word beside the rendered
#: reason so a narrator can re-render it in its own vocabulary without parsing
#: prose — the ``_exclusion_word`` precedent, one level down.
CONSENSUS_ARC_STATE = "arc_state"
CONSENSUS_DROP_BUCKET = "drop_bucket"
#: The two provenance elements T11.32 added to the shape. A round whose σ came
#: back a *bound* rather than a value, or whose fit graded ``reject``, is a round
#: the fitter itself declined to speak for — the same claim ``arc_state`` makes
#: about the spectrum, one level up — so it shares the shape tuple and therefore
#: the **one round per channel per window** budget rather than getting its own.
CONSENSUS_SIGMA_MODE = "sigma_mode"
CONSENSUS_QUALITY_VERDICT = "quality_verdict"
#: How an absent element of the shape is rendered in a reason. ``arc_state`` is
#: ``""`` on a feeder that never asked, and a reason reading "arc_state  vs
#: consensus closed" would lose the distinction in whitespace.
CONSENSUS_UNRECORDED = "unrecorded"
#: The kinds, **in :func:`_fit_shape`'s own tuple order**. The pairing is
#: positional, so the two must be edited together; a kind list out of step with
#: the tuple would label every exclusion with the wrong neighbour's word and
#: nothing would go red.
_CONSENSUS_KINDS = (CONSENSUS_ARC_STATE, CONSENSUS_DROP_BUCKET,
                    CONSENSUS_SIGMA_MODE, CONSENSUS_QUALITY_VERDICT)

# ── Which criterion a tracker gates on ───────────────────────────────────────
#
# :func:`rate_check` is a **sibling** of :func:`settle_check` and never a mode of
# it — the two estimate different things and neither is expressible as an option
# on the other. What is selectable is which of them a :class:`SettleTracker`
# *routes on*, and the middle word exists because a criterion that has never been
# measured against a real board must not be given routing power on the strength
# of an argument. Under ``"both"`` the deviation criterion decides, exactly as it
# does today, and the rate is computed and reported beside it: a shadow run then
# compares the two on identical windows before anything is trusted.

#: Today's criterion, and the default: `max|σ − mean| / |mean|` against a
#: relative tolerance. Every existing verdict is this branch.
SETTLE_CRITERION_DEVIATION = "deviation"
#: :func:`rate_check` routes. Per cell, on a confidence bound of the slope.
SETTLE_CRITERION_RATE = "rate"
#: Deviation routes; the rate is computed and reported and routes on nothing.
#: The shadow mode, and the only honest way to acquire the comparison the
#: cutover needs.
SETTLE_CRITERION_BOTH = "both"
SETTLE_CRITERIA = (SETTLE_CRITERION_DEVIATION, SETTLE_CRITERION_RATE,
                   SETTLE_CRITERION_BOTH)

#: `ln(10)` — the one place decades and ln-units meet. The criterion's own
#: arithmetic is in ln-units, because `d ln σ/dt` is what an OLS on `ln σ`
#: returns; the operator's arithmetic is in **decades**, because
#: :data:`~softae.tools.eis_validate_rule.H3_MAX_HOLD_DRIFT_DEC` is, and §3.6 of
#: the spec derives the settle tolerance from it as `0.05 dec / T_meas`. Two
#: units for one quantity is a slip waiting to happen, so the conversion lives
#: here rather than at each boundary that needs it.
LN_PER_DECADE = float(np.log(10.0))

#: The setpoint ran out of rounds, and rather than refusing outright the phase
#: **partitioned**: these cells were certified quiet, those cells could not be
#: judged and were dropped. Spelled apart from :data:`SETTLE_SETTLED` because it
#: is a weaker claim about a smaller board, and every row it stamps must carry
#: that difference — see :data:`DROPPED_UNEVALUABLE`.
SETTLE_SURVIVORS = "survivors"

#: Why a cell was dropped from a survivor set, as a **row stamp**. Coarse on
#: purpose: the fine-grained refusal (`rate_undetectable`, `rate_span_too_short`,
#: `unsettleable`, an absent fit) goes in the run artifact, where a reader can
#: reconstruct the denominator, while the stamp says only which of the two things
#: happened that a downstream population filter cares about.
#:
#: :data:`DROPPED_STILL_MOVING` is recorded but never proceeds: a cell proven
#: moving blocks the run, so a row can only ever be stamped with it if a later
#: edit lets one through, and then the stamp is the evidence.
#:
#: **The stamp is recorded and nothing downstream acts on it yet.** The spec that
#: asked for this said a dropped row would be "excluded from the statistics by
#: machinery that already exists"; it is not. The only reader of
#: ``hold_certified`` in :mod:`softae.tools.eis_validate_rule` builds the SET of
#: certifications for H1, and D1--D4 are partitioned by *band*, so a dropped row
#: still enters the accuracy tables. What H1 does do is **withhold** on any
#: certification other than ``settled``, which is the conservative direction and
#: is why a survivor run cannot silently produce a GO. Pinned by
#: ``test_a_survivor_stamp_withholds_h1_and_does_not_yet_exclude_the_dropped_row``.
DROPPED_STILL_MOVING = "dropped_moving"
#: The cell was measured and swept, and the gate could not speak for it. **Not**
#: spelled ``dropped_unsettleable``: :data:`EXCLUDED_UNSETTLEABLE` names one
#: specific refusal — the cell's own floor exceeds the tolerance — and using that
#: word for the other three would make the stamp say which refusal fired when it
#: does not know.
DROPPED_UNEVALUABLE = "dropped_unevaluable"


def rate_tol_ln_per_hour(dec_per_hour: float) -> float:
    """Decades per hour → ln-units per hour. The operator's unit → the gate's.

    A one-line function rather than a bare multiplication at three call sites,
    because the direction of a unit conversion is the thing that gets inverted
    and a named function cannot be applied backwards by accident.
    """
    return float(dec_per_hour) * LN_PER_DECADE


#: How a :class:`RoundFit`'s σ was arrived at. Recorded rather than inferred,
#: because every candidate is `1/R` for *some* R and the numbers are therefore
#: indistinguishable once they are in the window — which is precisely how a gate
#: comes to be decided by a quantity nobody chose. A window that mixes bases
#: mixes two different observables and must be refused, never averaged: see
#: :data:`EXCLUDED_MIXED_BASIS`, which is what now reads this field.
BASIS_FITTED = "fitted"
BASIS_RAW = "raw"
#: The fit ran and produced nothing usable. Spelled apart from
#: :data:`BASIS_ABSENT` for the reason :data:`EXCLUDED_SIGMA_NULL` is spelled
#: apart from :data:`EXCLUDED_ABSENT`: a fit that failed and a sweep that never
#: happened send an operator to different places.
BASIS_FIT_FAILED = "fit_failed"
BASIS_ABSENT = "absent"
#: Slice 2's three (``regime_b_slice2_spec.md`` §4). ``film_arc`` is `1/R_arc`
#: from a closed in-band arc -- regime B, or a U routed to the arc;
#: ``film_rb`` is `1/R_fit` from route A's small fit. Neither is ``fitted``:
#: each is `1/R` of a *different* R, which is the whole reason the field exists.
BASIS_FILM_ARC = "film_arc"
BASIS_FILM_RB = "film_rb"
#: B or routed U with no arc, or no C_cell to identify it against. σ is
#: ``None``, so the round drops as ``sigma_null`` like any σ-less round and is
#: never a basis (:func:`_bases_observed`) -- the word is provenance only.
BASIS_FILM_UNIDENTIFIED = "film_unidentified"


@dataclass(frozen=True)
class RoundFit:
    """One channel's fit from one round — the two numbers the criterion reads.

    ``sigma`` is ``None`` whenever the circuit fit produced no conductivity, and
    ``r1_ohms`` is carried beside it because a *successful* fit that railed at the
    model's R₁ bound reports a σ that is a bound artefact, not a measurement.
    """

    channel: int
    sigma: float | None = None
    r1_ohms: float | None = None
    #: Which of the ``BASIS_*`` words above produced ``sigma``. Empty on the
    #: feeders that predate the question — :func:`load_round_fits` and the
    #: campaign path both read a σ the measurement block already fitted and
    #: recorded — which is an absence of the *question*, not of the answer.
    basis: str = ""
    #: The low-frequency real part of Z this round, in ohms, carried **beside**
    #: the fitted R₁ and never in place of it. It is the quantity this gate used
    #: to read, so keeping it is what makes "did fitting actually buy anything?"
    #: answerable from a run's own record instead of from a second bench run.
    r_raw_ohms: float | None = None
    #: ``ArcClosure.state`` for the fit this σ came from — ``closed`` / ``open`` /
    #: ``unknown`` — and ``""`` on a feeder that never asked. Empty on exactly
    #: ``basis``' stated precedent: an absence of the *question*, not of the
    #: answer. It is the operative half of the consensus shape, because a round
    #: whose arc closed and a round whose arc did not are not two measurements of
    #: the same cell.
    arc_state: str = ""
    #: ``FitResult.n_points_dropped`` — the size of the **fitter's** mask, and
    #: deliberately **not** ``fit.arc_closure.n_dropped``, which counts a
    #: different mask (``eis/arc.py``'s ``annotate_arc_closure`` says so outright).
    #:
    #: ``None``, never ``0``, for "never asked": ``0`` is a real count and
    #: "unknown" must not be spelled with the token for "asked, and none"
    #: (``SUBAGENT_RULES.md`` §3.1(a)).
    n_points_dropped: int | None = None
    #: ``SigmaReport.mode`` this round's σ came from — ``value`` / ``bound`` /
    #: ``bound_unqualified`` / ``unavailable`` / ``not_judged`` — and ``""`` on a
    #: feeder that never asked, on ``basis``' stated precedent. A bound is a legitimate
    #: scientific result and *not* a number, so the σ beside it is ``None``
    #: either way; this field is the only thing that says which of the two
    #: ``None``\ s it was.
    #:
    #: Structurally unreachable as ``bound`` on the campaign's settle feeder
    #: today — T11.15 routes it through the legacy engine, which builds only
    #: ``unavailable`` or ``value`` — and kept for provenance and for the feeders
    #: that can still produce it (``eis-validate``'s gated-engine path, or a
    #: campaign path that later re-admits bound mode). ``not_judged`` (bad-data
    #: regime U: neither a value nor a bound) is gated-engine only and likewise
    #: unreachable there: its report carries no film basis, so the film route
    #: falls back to the legacy fit.
    sigma_mode: str = ""
    #: ``report.quality.verdict`` verbatim, and ``""`` on a feeder that never
    #: asked. Spelled apart from :attr:`sigma_mode` because the two answer
    #: different questions and the discriminating one differs by route: on the
    #: legacy settle feeder ``grade_fit``'s residual ``reject`` is enforced
    #: unconditionally, so a *converged* fit with a good-looking σ can still be
    #: a round the fitter declined to speak for, and no σ label records that.
    #:
    #: Both default ``""`` = "never asked", never "asked and got nothing" — a
    #: feeder that has not shipped its half must not be readable as a clean
    #: board (``SUBAGENT_RULES.md`` §3.1(a)).
    quality_verdict: str = ""
    #: This round's finite |Z| points, and how many of them lie above the
    #: instrument ceiling (S1). ``None`` = never asked -- every feeder but the
    #: campaign's -- and then :data:`EXCLUDED_ABOVE_CEILING` cannot fire. Read
    #: only under a :class:`WellPolicy`.
    n_points_finite: int | None = None
    n_points_above_ceiling: int | None = None


@dataclass(frozen=True)
class WellPolicy:
    """The campaign/adopt path's per-well rules, as ruled 2026-12-15 (F6).

    Passing one -- anything, even the empty default -- arms S1 (the ceiling
    word), S2 (failed fit is not absent; *reference_channels* are
    :data:`EXCLUDED_REFERENCE`), S3 (per-well words under deviation) and S5 (the
    erratic set-aside). ``None``, the default everywhere, is today's rule
    byte for byte; the tool paths (``eis_validate_hold``,
    ``workflows/equilibration``) never pass one.
    """

    reference_channels: frozenset[int] = frozenset()
    #: Wells measured on a sparser cadence and kept out of the gate
    #: (:data:`EXCLUDED_SPECTATED`). Disjoint from *reference_channels*.
    spectated_channels: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        overlap = set(self.reference_channels) & set(self.spectated_channels)
        if overlap:
            raise ValueError(f"channel(s) {sorted(overlap)} are both reference and "
                             f"spectated; a well has one settle role")


@dataclass(frozen=True)
class ExcludedRound:
    """One round dropped from **one channel's** regression by the consensus rule.

    Not a channel-level exclusion: :func:`_exclusion` drops a whole channel out of
    the window and is a participation rule, while this drops a single (channel,
    round) cell out of one regression and leaves the channel judged. The two live
    beside each other on :class:`RateCheck` and must never be read as the same
    thing.

    ``round_index`` is the index **within the window**, not the run's round
    number: the window is trailing, so the two differ by however many rounds have
    aged out, and only the caller knows that offset.
    """

    channel: int
    round_index: int
    #: One of :data:`_CONSENSUS_KINDS` — :data:`CONSENSUS_ARC_STATE`,
    #: :data:`CONSENSUS_DROP_BUCKET`, :data:`CONSENSUS_SIGMA_MODE` or
    #: :data:`CONSENSUS_QUALITY_VERDICT`. The **first** element of the shape that
    #: diverged, in that order, when more than one did.
    kind: str
    #: What this round's shape was, and what the rest of the window agreed on.
    #: Carried apart from :attr:`reason` so a narrator bound to a restricted
    #: vocabulary can rebuild the sentence rather than edit it.
    observed: str
    consensus: str
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.reason:
            object.__setattr__(
                self, "reason",
                f"{self.kind} {self.observed} vs consensus {self.consensus}")


@dataclass
class SettleCheck:
    """The verdict on one window of rounds.

    ``evaluable`` and ``settled`` are separate on purpose. A window that could not
    be judged is not a window that said "no": the first must run to the ceiling
    and say why, the second is an ordinary not-yet.
    """

    evaluable: bool
    settled: bool
    participating: list[int] = field(default_factory=list)
    excluded: dict[int, str] = field(default_factory=dict)
    max_deviation_rel: float | None = None
    n_rounds: int = 0
    reason: str = ""
    #: One :class:`WellVerdict` per channel in the window, judged and excluded
    #: alike, carrying its own window deviation (S3). Filled only under a
    #: :class:`WellPolicy`; empty on the tool paths.
    by_well: dict[int, "WellVerdict"] = field(default_factory=dict)
    #: Judged wells the erratic rule (S5) set aside: still participating, still
    #: read, but not deciding. With a set-aside, :attr:`max_deviation_rel` is the
    #: worst over the wells that decided, so ``settled`` still means it is within
    #: tolerance.
    set_aside: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class ChannelRate:
    """One cell's rate verdict — motion and scatter, reported separately.

    The whole point of the pair ``rate_per_hour`` / ``resid_rel`` is that the
    deviation criterion collapses them into one number and then cannot say which
    one it saw. Three shapes, and the third is the one that has no name today:

    ==========  =========  ===========================  ==================
    ĝ           s_resid    U = |ĝ| + t·SE               verdict
    ==========  =========  ===========================  ==================
    ≈ 0         small      small                        settled
    large       any        large, driven by ĝ           ``rate_moving``
    ≈ 0         **large**  large, driven by SE          ``rate_undetectable``
    ==========  =========  ===========================  ==================

    Rates are in **ln-units per hour** — a fractional rate, so a constant
    multiplicative factor on σ (the cell constant) cancels exactly.
    """

    channel: int
    evaluable: bool = False
    settled: bool = False
    #: ĝ, the OLS slope of ``ln σ`` on ``t``. Negative for a drying film, whose
    #: σ falls; the sign is load-bearing and is asserted, never assumed.
    rate_per_hour: float | None = None
    stderr_per_hour: float | None = None
    #: `U = |ĝ| + t(0.975, k−2)·SE(ĝ)` — a one-sided 95 % upper bound on |rate|.
    #: The channel is certified quiet only if even the top of its interval
    #: cannot be moving faster than the tolerance.
    upper_bound_per_hour: float | None = None
    #: Residual RMS in ln units — the per-channel noise floor, measured on the
    #: same window rather than assumed.
    resid_rel: float | None = None
    #: The channel's relative scatter about its own window mean, from
    #: :func:`channel_noise_floors`. What :func:`endorse_tolerance` judges.
    noise_floor_rel: float | None = None
    n_points: int = 0
    span_s: float = 0.0
    #: `t(0.975, k−2)`, carried so a reader can see it is not 1.96.
    t_multiplier: float | None = None
    refusal: str = ""
    reason: str = ""


#: The fit did not converge, as a **well word**. Operator ruling 2026-09-16
#: (`[a289]`, ruling 5): a new token, deliberately **not** a reuse of
#: :data:`EXCLUDED_SIGMA_NULL`'s ``"sigma_null"``.
#:
#: The two are the same event seen from two heights and only one of them is
#: still true after T11.33. ``sigma_null`` names a *participation* refusal — "no
#: usable σ in this channel's window" — and under design A the campaign feeder
#: admits `1/R1` from any converged fit, so a null σ there can only mean the fit
#: itself produced nothing. The word an operator reads should be the one that is
#: true of the well. :data:`EXCLUDED_SIGMA_NULL` is **unchanged** everywhere it
#: already appears, including :attr:`RateCheck.excluded` and every stored run,
#: and :attr:`WellVerdict.reason` still carries it verbatim so the two records
#: can be joined.
WELL_FIT_FAILED = "fit_failed"

#: The grade :attr:`WellVerdict.quality_rejects` counts, taken from
#: :class:`~softae.analysis.quality.Verdict` rather than written down again —
#: a vocabulary restated in a second place is one that disagrees with the grader
#: after the first edit. ``.value``, not ``str()``: ``Verdict`` is a
#: ``str``-mixin ``Enum`` whose ``str()`` renders ``"Verdict.REJECT"``, which is
#: not what :attr:`RoundFit.quality_verdict` carries.
QUALITY_REJECT = Verdict.REJECT.value


@dataclass(frozen=True)
class WellVerdict:
    """One well's word, slope and bound — for **every** well on the board.

    The T11.33 ruling's other half. The board minimum coming off the campaign
    path (:data:`_BOARD_MINIMUM_UNSET`) says no well's evidence is discarded for
    being outnumbered; this says none is discarded for being *unjudgeable*
    either. A well that was absent, whose fit failed, whose R₁ railed or whose
    own noise floor no hold length can beat still leaves the phase with a word,
    so the optimizer's record says what happened to each of its samples rather
    than listing the ones that happened to survive.

    :attr:`word` draws from **one** vocabulary, the union of the two that exist
    today — :attr:`ChannelRate.refusal` for the wells that were judged and
    :attr:`RateCheck.excluded` for the wells that were not:

    ==================================  ==========================  ============
    word                                class                        blocks?
    ==================================  ==========================  ============
    :data:`SETTLE_SETTLED`              certifying                   certifies
    :data:`RATE_MOVING`                 evidence about the sample    **yes**
    :data:`RATE_UNDETECTABLE`           still resolving              **yes**
    :data:`RATE_SPAN_TOO_SHORT`         still resolving              **yes**
    :data:`RATE_ARC_CLASS_CHANGED`      still resolving              **yes**
    :data:`EXCLUDED_MIXED_BASIS`        still resolving              **yes**
    :data:`RATE_TOO_FEW_POINTS`         still resolving              conditional
    :data:`EXCLUDED_UNSETTLEABLE`       no hold can certify it       no
    :data:`WELL_FIT_FAILED`             no information               no
    :data:`EXCLUDED_RAILED`             no information               no
    :data:`EXCLUDED_ZERO_MEAN`          no information               no
    :data:`EXCLUDED_ABSENT`             no information, a different  no
                                        one
    :data:`EXCLUDED_ABOVE_CEILING`      policy only: into z_max      no
    :data:`EXCLUDED_REFERENCE`          policy only: caller removed  no
    :data:`EXCLUDED_SPECTATED`          policy only: sparser read    no
    :data:`WELL_DRIFTING`              deviation, policy only       **yes**
    :data:`WELL_ERRATIC`                deviation, policy only       within D4
    ==================================  ==========================  ============

    The words are the **constants' own values** and not a second spelling of
    them — ``rate_moving``, not ``moving`` — so a reader joining this record to
    :attr:`RateCheck.excluded` or to a stored ``ChannelRate.refusal`` is
    comparing one vocabulary to itself. :data:`WELL_FIT_FAILED` is the single
    exception, and it is an operator ruling rather than a slip.

    Which of these block an early stop is :func:`_campaign_settled`'s business,
    not this class's: a verdict is a record of what was seen, and a rule that
    reads it is free to change without every stored row changing meaning.
    """

    channel: int
    word: str
    #: ĝ and its one-sided 95 % bound, in ln-units per hour — T11.17's pair,
    #: recorded for **every** well including the ones that did not certify,
    #: because "how fast was it moving when we stopped waiting?" is a question
    #: about the sample and a refusal is not an answer to it. ``None`` for a
    #: well that never reached :func:`_channel_rate`.
    rate_per_hour: float | None = None
    upper_bound_per_hour: float | None = None
    stderr_per_hour: float | None = None
    resid_rel: float | None = None
    n_points: int = 0
    span_s: float = 0.0
    #: The one round the consensus rule took out of **this** well's regression,
    #: or ``None``. Carried whole rather than as a flag so the row says which
    #: round and on which element of the shape.
    forgiven_round: ExcludedRound | None = None
    #: The **last** ``sigma_mode`` this well recorded in the window, or ``""``
    #: when no round carried one. Provenance, never a discriminator: T11.15 pins
    #: the campaign's settle feeder to the legacy engine, on which the mode is
    #: only ever ``value`` or ``unavailable``, so a count over it would be
    #: near-degenerate. Last **recorded** rather than last-in-the-window, because
    #: the placeholder :func:`_window_series` inserts for a missing round carries
    #: ``""`` = *never asked*, which must not erase an answer the well gave.
    sigma_mode: str = ""
    #: How many rounds in this well's window the grader called
    #: :data:`QUALITY_REJECT`. The counter that is live today: under design A a
    #: ``reject``-graded converged fit **contributes** its `1/R1` instead of
    #: vanishing, and this is the number that says how often that happened. One
    #: is the consensus rule's forgiven round; two or more is a well whose fits
    #: the grader would not speak for, left in the regression where
    #: :attr:`resid_rel` reports it.
    quality_rejects: int = 0
    reason: str = ""
    #: ``max|σ − mean| / |mean|`` over this well's deviation window -- the
    #: number the deviation criterion compared to its tolerance (S3). ``None``
    #: for a well that was not judged, and always under the rate criterion.
    deviation_rel: float | None = None


@dataclass
class RateCheck:
    """The rate verdict on one window — per cell, and then aggregated.

    ``evaluable`` / ``settled`` carry the same meaning they carry on
    :class:`SettleCheck`, and the per-cell lists below are why the pair is worth
    having: a board that will not clear is now attributable. ``moving`` is the
    only list that blocks. ``undetectable`` and ``unsettleable`` are cells the
    observation cannot speak for, recorded so they can be dropped under an
    explicit budget rather than silently.
    """

    evaluable: bool
    settled: bool
    participating: list[int] = field(default_factory=list)
    excluded: dict[int, str] = field(default_factory=dict)
    by_channel: dict[int, ChannelRate] = field(default_factory=dict)
    quiet: list[int] = field(default_factory=list)
    moving: list[int] = field(default_factory=list)
    undetectable: list[int] = field(default_factory=list)
    unsettleable: list[int] = field(default_factory=list)
    #: The population rate — mean ĝ over the cells that produced a fit. Reported,
    #: **never routed on**: pooling divides SE by √N (3.87× at N = 15) but it
    #: certifies the population rather than the cell, and probe-3ch-v3 is direct
    #: evidence that a population certificate does not carry to a per-cell
    #: endpoint. The ``_status``-vs-``_ok`` discipline, one level down.
    pooled_rate_per_hour: float | None = None
    #: The worst per-cell upper bound — the quantity the gate compares to `tol`.
    max_upper_bound_per_hour: float | None = None
    span_s: float = 0.0
    n_rounds: int = 0
    reason: str = ""
    #: `t(0.975, k−2)·SE` at this window's **median** residual, ln/h — the
    #: narrowest band a *typical* cell on this board could have certified over
    #: this observation. :func:`_reference_half_width` has always computed it and
    #: :func:`_channel_rate` has always read it; it was the one input to a
    #: :data:`RATE_SPAN_TOO_SHORT` verdict that never left the function, so a run
    #: could hold to its ceiling against a band its own window could not resolve
    #: and say nothing. ``None`` when no channel produced a fit. Trailing, with a
    #: default, so every existing construction is unchanged.
    reference_half_width_per_hour: float | None = None
    #: Rounds the consensus rule dropped from a **single channel's** regression,
    #: at most :data:`SETTLE_CONSENSUS_MAX_EXCLUDED` per channel. Empty is the
    #: ordinary case and means every channel's window was one shape throughout —
    #: but only when :attr:`consensus_unavailable` is ``False``, which is the
    #: whole reason the two fields are separate.
    excluded_rounds: list[ExcludedRound] = field(default_factory=list)
    #: **No round in the window carried any element of the shape at all** — no
    #: ``arc_state``, no ``sigma_mode``, no ``quality_verdict`` — so the mode is a
    #: unanimous ``""``, nothing can ever disagree, and the rule returns the
    #: shape of a pass while being structurally unable to fire. Recorded so "no
    #: round disagreed" and "no round was asked" are never the same token
    #: (``SUBAGENT_RULES.md`` §3.1(a)). This is the field that catches a feeder
    #: shipped without its half.
    consensus_unavailable: bool = False
    #: One :class:`WellVerdict` per channel in the window — **participants and
    #: excluded wells alike**, which is the whole point of it and the one thing
    #: the four lists above cannot do: they name the wells that fell into each
    #: bucket, and a well that fell into none of them leaves no trace at all.
    #:
    #: Complete on the campaign path in **every** branch. The one branch that is
    #: partial is the board-minimum count shortfall — an int policy refusing a
    #: window before any well was judged — where a participating well has no
    #: word that is true of it and inventing one would be exactly the token
    #: collapse ``SUBAGENT_RULES.md`` §3.1(a) forbids. That branch is
    #: unreachable under ``board_minimum=None``, and the tool paths that can
    #: reach it do not read this field.
    #:
    #: Trailing, with a default, so every existing construction is unchanged.
    by_well: dict[int, WellVerdict] = field(default_factory=dict)


def r1_lower_bound_ohms(circuit_model: str) -> float | None:
    """The R₁ lower bound *this* circuit model fits against, or ``None``.

    Read off :data:`~softae.analysis.circuit_fitting.CIRCUIT_MODELS` rather than
    written down here, because a bound restated in a second place is a bound that
    will disagree with the fitter after the first edit. ``z_indices`` already
    names which parameter is R₁ (``[R0_index, R1_index]``), so the bound is
    ``bounds[0][z_indices[1]]`` and nothing about the parameter ordering is
    assumed twice.

    ``None`` for a model that declares no bounds — then no fit can be *railed*
    and the participation rule falls back to σ alone, which it says so in the
    exclusion reasons rather than pretending it checked.
    """
    try:
        from softae.analysis.circuit_fitting import CIRCUIT_MODELS

        spec = CIRCUIT_MODELS[str(circuit_model)]
        lower, _upper = spec["bounds"]
        bound = float(lower[spec["z_indices"][1]])
    except (ImportError, KeyError, TypeError, IndexError, ValueError):
        return None
    return bound if np.isfinite(bound) and bound > 0 else None


def is_railed(r1_ohms: Any, bound_ohms: float | None) -> bool:
    """Did this fit come to rest on the model's R₁ floor rather than on the data?

    325 of 1440 fits in the production run (23 %) sat at R₁ = 100 Ω, the
    ``simpleSalt`` lower bound, and every one of them reported ``success = 1``
    with σ = 0.5 S/cm. A railed channel therefore returns *the same number every
    round*, and a constant is trivially "settled" — which is exactly how a board
    with four dead channels would declare equilibrium on round three and
    under-condition the whole run.
    """
    if bound_ohms is None or r1_ohms is None:
        return False
    try:
        r1 = float(r1_ohms)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(r1):
        return False
    return r1 <= float(bound_ohms) * (1.0 + RAILED_R1_TOL_REL)


def _window_series(window: Sequence[Sequence[RoundFit]]) -> dict[int, list[RoundFit]]:
    """Channel → its fit in each round, with a placeholder for the rounds it missed."""
    channels = sorted({int(fit.channel) for rounds in window for fit in rounds})
    out: dict[int, list[RoundFit]] = {ch: [] for ch in channels}
    for rounds in window:
        by_channel = {int(fit.channel): fit for fit in rounds}
        for channel in channels:
            out[channel].append(by_channel.get(channel, RoundFit(channel=channel)))
    return out


def _is_absent(fit: RoundFit, policy: WellPolicy | None) -> bool:
    """Did no sweep run this round?

    Without a policy, today's test: no σ and no R₁. That also catches a fit whose
    R₁ came back non-finite (the campaign feeder reports it as ``None``), which
    is fact 9 of the F6 spec; under a policy the feeder's own
    :data:`BASIS_FIT_FAILED` word says a spectrum existed, so it is not absent.
    """
    if policy is not None and fit.basis == BASIS_FIT_FAILED:
        return False
    return fit.sigma is None and fit.r1_ohms is None


def _round_above_ceiling(fit: RoundFit) -> bool:
    """Ruling D1: ≥ :data:`ABOVE_CEILING_MIN_SHARE` of the finite points over
    the ceiling, or a failed fit with any point over."""
    over, finite = fit.n_points_above_ceiling, fit.n_points_finite
    if not over or not finite:
        return False
    # Integer division into a float, never `share * finite`: 0.1 * 30 rounds to
    # 3.0000000000000004 and would put exactly-10 % on the wrong side.
    return fit.basis == BASIS_FIT_FAILED or over / finite >= ABOVE_CEILING_MIN_SHARE


def _policy_exclusion(channel: int, fits: Sequence[RoundFit],
                      policy: WellPolicy | None) -> str:
    """The words only a :class:`WellPolicy` speaks, or ``""``.

    Asked over the whole window, before :func:`_exclusion`, so it wins over
    ``absent`` / ``sigma_null``: the caller's own removal is the most specific
    fact, and a well into the ceiling is a more useful word than the failed fit
    the ceiling caused. A spectated well's unmeasured rounds are therefore never
    read as ``absent``.
    """
    if policy is None:
        return ""
    if int(channel) in policy.reference_channels:
        return EXCLUDED_REFERENCE
    if int(channel) in policy.spectated_channels:
        return EXCLUDED_SPECTATED
    if any(_round_above_ceiling(fit) for fit in fits):
        return EXCLUDED_ABOVE_CEILING
    return ""


def _exclusion(fits: Sequence[RoundFit], bound_ohms: float | None, *,
               mixed_ok: bool = False, policy: WellPolicy | None = None) -> str:
    """Why this channel cannot carry the window, or ``""`` if it can.

    Order matters: a channel absent from a round is reported as absent rather
    than as a NULL σ, because those send an operator to different places (a step
    that never completed vs. a fit that failed).

    A window mixing σ bases is :data:`EXCLUDED_MIXED_BASIS` -- after the three
    per-round tests, so a channel that is also absent or σ-less is named for
    that first, and before the zero-mean test, whose mean would itself average
    two observables. *mixed_ok* is :func:`rate_check`'s, via
    :func:`_rate_exclusion`: that criterion has a regression to **restart** at
    the change rather than a whole channel to drop.

    *policy* changes only what counts as absent (:func:`_is_absent`); the
    policy's own words come first, from :func:`_policy_exclusion`.
    """
    for fit in fits:
        if _is_absent(fit, policy):
            return EXCLUDED_ABSENT
        if fit.sigma is None or not np.isfinite(float(fit.sigma)):
            return EXCLUDED_SIGMA_NULL
        if is_railed(fit.r1_ohms, bound_ohms):
            return EXCLUDED_RAILED
    if not mixed_ok and len(_bases_observed(fits)) > 1:
        return EXCLUDED_MIXED_BASIS
    mean = float(np.mean([float(fit.sigma) for fit in fits]))  # type: ignore[arg-type]
    if not np.isfinite(mean) or mean == 0.0:
        return EXCLUDED_ZERO_MEAN
    return ""


def _rate_exclusion(fits: Sequence[RoundFit], bound_ohms: float | None,
                    policy: WellPolicy | None = None) -> str:
    """:func:`_exclusion` plus the one refusal the rate criterion adds.

    A conductance that is not strictly positive has no logarithm, and it is not
    a measurement of a conducting cell either. Spelled with the existing name
    because the cause is the existing one: the fit produced no usable σ.

    A function rather than two blocks because :func:`rate_check` now asks it
    twice per channel in the worst case — once on the raw window, once on what
    survives a consensus exclusion — and two copies of a participation rule is
    how the two answers drift apart.

    Never :data:`EXCLUDED_MIXED_BASIS`: the rate criterion restarts the well's
    regression at a basis change instead (see :func:`_restart_at_basis_change`).
    """
    if (why := _exclusion(fits, bound_ohms, mixed_ok=True, policy=policy)):
        return why
    if any(fit.sigma is None or float(fit.sigma) <= 0.0 for fit in fits):
        return EXCLUDED_SIGMA_NULL
    return ""


def _fit_shape(fit: RoundFit) -> tuple[str, int | None, str, str]:
    """The tuple the consensus is taken over, in :data:`_CONSENSUS_KINDS`' order.

    Closure state, bucketed mask size, σ mode, quality verdict. All four are
    statements the *fitter* made about this round, never statistics about the
    number it returned: the operator ruled against outlier removal by size, so a
    round leaves a regression because the fit says a different cell or a
    different spectrum was measured, and never because the residual was large.

    One tuple and not two rules, so the four share
    :data:`SETTLE_CONSENSUS_MAX_EXCLUDED` — a round that is both arc-divergent
    and ``reject``-graded is **one** disagreement, which is what keeps the window
    arithmetic (``rate_window_rounds = min_fit_points + 1``) balanced.
    """
    dropped = fit.n_points_dropped
    return (str(fit.arc_state),
            None if dropped is None
            else int(dropped) // SETTLE_CONSENSUS_DROP_BUCKET,
            str(fit.sigma_mode),
            str(fit.quality_verdict))


def _shape_recorded(fit: RoundFit) -> bool:
    """Did any feeder answer *any* of the shape questions for this round?

    ``SUBAGENT_RULES.md`` §3.1(a): a window where nothing was asked has a
    unanimous shape, so it can never exclude, and "no round disagreed" would
    then be spelled with the same token as "no round was asked".

    ``n_points_dropped`` is deliberately **not** counted. Its bucket has never
    been the availability signal — the rule shipped reading ``arc_state`` alone —
    and a feeder that records a mask size but no word about the fit has not
    answered the question this predicate asks.
    """
    return bool(fit.arc_state or fit.sigma_mode or fit.quality_verdict)


def _arc_classes_observed(fits: Sequence[RoundFit]) -> tuple[str, ...]:
    """The distinct arc-closure classes these rounds recorded, first-seen first.

    More than one is T11.46 refusal (c)'s trigger, and the **order is kept** so
    the reason can say *open then closed* — which way a film went is the half an
    operator reads. One class repeated any number of times is not a change.

    ``""`` is *never asked* and is **not** a class: a window nobody asked must
    not be readable as a window that agreed (``SUBAGENT_RULES.md`` §3.1(a)),
    which is the line :func:`_shape_recorded` already draws. So padding rounds
    neither contribute a class nor can produce a change between them.

    The vocabulary is ``eis/arc.py``'s ``CLOSED`` / ``OPEN`` / ``UNKNOWN`` and it
    is **compared, never imported**, on :func:`_fit_shape`'s precedent: the
    feeders carry the word through verbatim, so a token this module has never
    heard of counts as a class that disagrees with the others rather than as one
    it silently forgives. ``unknown`` is a class like any other — *could not
    judge* on some rounds and *judged* on the rest is exactly the window whose
    rounds are not comparable.
    """
    return tuple(dict.fromkeys(
        str(fit.arc_state) for fit in fits if fit.arc_state))


def _recorded_basis(fit: RoundFit) -> str:
    """This round's σ basis, or ``""`` when it carries none.

    Only a round that **carries a σ** has a basis: a σ-less round
    (:data:`BASIS_FIT_FAILED`, :data:`BASIS_FILM_UNIDENTIFIED`, …) is already
    dealt with by the participation rule, and letting its word count here would
    turn one failed round into a "change of observable" no number ever made.
    ``""`` is *never asked*, on :func:`_arc_classes_observed`' precedent.
    """
    return str(fit.basis) if fit.basis and fit.sigma is not None else ""


def _bases_observed(fits: Sequence[RoundFit]) -> tuple[str, ...]:
    """The distinct σ bases these rounds recorded, first-seen first.

    More than one is :data:`EXCLUDED_MIXED_BASIS`' trigger. Compared, never
    validated against the ``BASIS_*`` list, for :func:`_arc_classes_observed`'
    reason: a word this module has never heard of is a basis that disagrees,
    not one it silently forgives.
    """
    return tuple(dict.fromkeys(b for fit in fits if (b := _recorded_basis(fit))))


def _restart_at_basis_change(
    rows: Sequence[tuple[float, RoundFit]],
) -> tuple[list[tuple[float, RoundFit]], tuple[str, ...], int]:
    """``(trailing run, basis sequence, rounds dropped)`` for one well's window.

    The regression restarts **after the last round whose recorded basis differs
    from the final one** -- σ and time point leave together, as for a
    consensus-forgiven round. Rounds recording no basis (``""``) inside the run
    stay in it, exactly as they do on a one-basis window today: "never asked" is
    not a change. The sequence collapses consecutive repeats and keeps order, so
    a reason can say *fitted then film_arc then fitted* rather than the
    first-seen pair. One basis or none: the rows come back whole, dropped 0.
    """
    bases = [b for _t, fit in rows if (b := _recorded_basis(fit))]
    sequence = tuple(b for i, b in enumerate(bases) if i == 0 or b != bases[i - 1])
    if len(set(sequence)) <= 1:
        return list(rows), sequence, 0
    final = sequence[-1]
    start = next(i + 1 for i in range(len(rows) - 1, -1, -1)
                 if _recorded_basis(rows[i][1]) not in ("", final))
    return list(rows[start:]), sequence, start


def _has_absent_round(fits: Sequence[RoundFit],
                      policy: WellPolicy | None = None) -> bool:
    """Is any round in this channel's window one where **no fit ran at all**?

    :func:`_exclusion`'s own first test, asked separately because absence must
    never enter the one-round forgiveness budget. A round that ran and reported
    nothing usable disagrees in *shape* with the rounds around it and can be
    dropped; a round that never happened has no shape to disagree with, and
    forgiving it would fold a second window's worth of missing evidence into a
    budget sized for one. :func:`_exclusion`'s docstring is the standing reason:
    the two send an operator to different places.
    """
    return any(_is_absent(fit, policy) for fit in fits)


def _consensus_word(element: str | int | None) -> str:
    """One element of a shape, as it is rendered into a reason.

    ``None`` and ``""`` are both "never asked" and both render
    :data:`CONSENSUS_UNRECORDED`; ``0`` is a real bucket and must not.
    """
    if element is None or element == "":
        return CONSENSUS_UNRECORDED
    return str(element)


def _consensus_exclusion(
    channel: int, fits: Sequence[RoundFit]
) -> ExcludedRound | None:
    """The one round whose fit shape disagrees with this channel's own mode.

    ``None`` in all three of the cases that are not a single outlier, and they
    are deliberately not distinguished here because the action is the same:

    - every round agrees — the ordinary window;
    - **two or more** disagree — the channel is not consensus-stable (the r6
      ch4/5/6 shape, alternating round to round), and excluding the "minority"
      would be picking one arbitrary half of a flapping cell. Left whole, for
      the survivors mechanism to judge;
    - the mode is not a strict majority — a two-round window splits 1/1 and has
      no consensus to be an outlier from.
    """
    shapes = [_fit_shape(fit) for fit in fits]
    if not shapes:
        return None
    mode, seen = Counter(shapes).most_common(1)[0]
    dissent = len(shapes) - seen
    if dissent != SETTLE_CONSENSUS_MAX_EXCLUDED or seen <= dissent:
        return None
    index = next(i for i, shape in enumerate(shapes) if shape != mode)
    # The FIRST element that diverged names the exclusion, in
    # `_CONSENSUS_KINDS`' order. More than one may diverge on the same round --
    # a round taken mid-transient can open the arc *and* grade `reject` -- and
    # that is still one disagreement out of one budget, reported under the
    # element nearest the spectrum.
    for kind, observed, consensus in zip(_CONSENSUS_KINDS, shapes[index], mode):
        if observed != consensus:
            return ExcludedRound(
                channel=int(channel), round_index=index, kind=kind,
                observed=_consensus_word(observed),
                consensus=_consensus_word(consensus))
    raise AssertionError(  # unreachable: `index` is where the shape differs
        f"ch{channel} round {index} was selected as divergent from the mode "
        f"{mode!r} and then matched it element for element")


def _board_gate(min_channels: int, board_minimum: Any) -> int | None:
    """How many participating channels this window needs, or ``None`` per-well.

    The one place the T11.33 policy resolves, so the two criteria cannot come to
    different answers about the same pair of arguments. Three inputs and they are
    genuinely three: the sentinel means *"never mentioned"* and falls back to
    *min_channels*, ``None`` means *"no board gate"*, and an int is today's rule.

    A caller that has never heard of ``board_minimum`` therefore gets
    ``max(1, min_channels)`` — byte-identical to the expression this replaced at
    both call sites.
    """
    minimum = (min_channels if board_minimum is _BOARD_MINIMUM_UNSET
               else board_minimum)
    return None if minimum is None else max(1, int(minimum))


def _board_shortfall_reason(participating: Sequence[int], needed: int | None) -> str:
    """Why a window with too few participants is not evidence.

    Two sentences for two situations. Under an int policy the board is *narrower
    than the criterion needs*, which is a statement about the board; with no
    board gate at all the only way to arrive here is that **nothing** was
    judgeable, which is a statement about every well on it.
    """
    if needed is None:
        return ("no channel carried usable evidence in this window; the "
                "criterion cannot be evaluated")
    return (f"{len(participating)} participating channel(s) < {needed} "
            f"required; the criterion cannot be evaluated")


def _window_deviation(fits: Sequence[RoundFit]) -> float:
    """``max|σ − mean| / |mean|`` over one participating channel's window."""
    sigmas = [float(fit.sigma) for fit in fits]  # type: ignore[arg-type]
    mean = float(np.mean(sigmas))
    return max(abs(s - mean) for s in sigmas) / abs(mean)


def _reverses_beyond_tolerance(fits: Sequence[RoundFit], tol_rel: float) -> bool:
    """Does the σ window move both up and down by more than the tolerance (E1)?

    True only when the largest upward step and the largest downward step both
    exceed ``tol_rel * |window mean|``, strictly. A zero difference is no move,
    so a flat step is not a reversal; a reversal within the tolerance (a drop
    that levels off) is not one either. Every doubtful case therefore goes to
    ``drifting``, which blocks, rather than to ``erratic``, which may not.
    """
    sigmas = [float(fit.sigma) for fit in fits]  # type: ignore[arg-type]
    diffs = np.diff(sigmas)
    largest_up = max(0.0, float(diffs.max()))
    largest_down = max(0.0, float(-diffs.min()))
    threshold = tol_rel * abs(float(np.mean(sigmas)))
    return bool(largest_up > 0.0 and largest_down > 0.0
                and min(largest_up, largest_down) > threshold)


def _deviation_words(by_channel: dict[int, list[RoundFit]],
                     deviations: dict[int, float], tol_rel: float) -> dict[int, str]:
    """Each judged well's word under the deviation criterion (S3, E1)."""
    words: dict[int, str] = {}
    for channel, deviation in deviations.items():
        if deviation <= tol_rel:
            words[channel] = SETTLE_SETTLED
        elif _reverses_beyond_tolerance(by_channel[channel], tol_rel):
            words[channel] = WELL_ERRATIC
        else:
            words[channel] = WELL_DRIFTING
    return words


def _erratic_set_aside(words: dict[int, str]) -> tuple[list[int], str]:
    """``(wells set aside, why the window still cannot settle)`` -- S5, D4, E2.

    Set aside only when nothing else holds the board: a drifting well, more
    erratic wells than the allowance, or a set-aside that would leave fewer
    than :data:`MIN_DECIDING_WELLS` deciding sets none aside, because then the
    window is not settled whichever wells are dropped. No erratic well, no
    set-aside, and none of these apply (a one-well board is judged alone).
    """
    drifting = sorted(ch for ch, word in words.items() if word == WELL_DRIFTING)
    erratic = sorted(ch for ch, word in words.items() if word == WELL_ERRATIC)
    allowance = max(1, len(words) // ERRATIC_WELLS_PER_JUDGED)
    if drifting:
        return [], f"{WELL_DRIFTING}: " + " ".join(f"ch{ch}" for ch in drifting)
    if len(erratic) > allowance:
        return [], (f"{len(erratic)} {WELL_ERRATIC} well(s) exceed the allowance "
                    f"of {allowance} for {len(words)} judged")
    deciding = len(words) - len(erratic)
    if erratic and deciding < MIN_DECIDING_WELLS:
        return [], (f"setting aside {len(erratic)} {WELL_ERRATIC} well(s) would "
                    f"leave {deciding} deciding, fewer than {MIN_DECIDING_WELLS}")
    return erratic, ""


def _excluded_verdict(why: str, **fields: Any) -> WellVerdict:
    """A well the window could not judge, in the one well vocabulary.

    The exclusion word is re-spelled for the operator (``sigma_null`` →
    ``fit_failed``, ruling 5 of ``[a289]``) and kept verbatim in the reason, so
    the row still joins to ``excluded`` and to every run stored before the rename.
    """
    return WellVerdict(word=WELL_FIT_FAILED if why == EXCLUDED_SIGMA_NULL else why,
                       reason=f"not judged; excluded from the window ({why})", **fields)


def _deviation_well_verdicts(
    by_channel: dict[int, list[RoundFit]], deviations: dict[int, float],
    words: dict[int, str], excluded: dict[int, str],
) -> dict[int, WellVerdict]:
    """One :class:`WellVerdict` per channel: its word and own deviation (S3)."""
    verdicts: dict[int, WellVerdict] = {}
    for channel in by_channel:
        if channel in excluded:
            verdicts[channel] = _excluded_verdict(excluded[channel], channel=int(channel))
        elif channel in words:
            verdicts[channel] = WellVerdict(channel=int(channel), word=words[channel],
                                            deviation_rel=deviations[channel])
    return verdicts


def _policy_settle_check(
    by_channel: dict[int, list[RoundFit]], deviations: dict[int, float],
    excluded: dict[int, str], *, tol_rel: float, n_rounds: int,
) -> SettleCheck:
    """The deviation verdict under a :class:`WellPolicy`: S3 words, S5 set-aside.

    A well over tolerance blocks unless it is erratic (E1), within the
    allowance, and leaves at least :data:`MIN_DECIDING_WELLS` deciding (E2;
    :func:`_erratic_set_aside`); the wells left decide exactly as every well
    did before. The RH clause is applied afterwards by the tracker, unchanged.
    """
    words = _deviation_words(by_channel, deviations, tol_rel)
    set_aside, blocked = _erratic_set_aside(words)
    deciding = [ch for ch in sorted(deviations) if ch not in set_aside]
    worst = max(deviations[ch] for ch in deciding)
    settled = bool(not blocked and worst <= tol_rel)
    verb = "within" if settled else "outside"
    reason = (f"{n_rounds} rounds, {len(deciding)} channel(s): worst deviation "
              f"{worst * 100:.2f}% is {verb} {tol_rel * 100:.2f}%")
    if set_aside:
        reason += f"; set aside as {WELL_ERRATIC}: " + " ".join(
            f"ch{ch}" for ch in set_aside)
    if blocked:
        reason += f"; {blocked}"
    return SettleCheck(
        evaluable=True, settled=settled, participating=sorted(deviations),
        excluded=excluded, max_deviation_rel=worst, n_rounds=n_rounds,
        reason=reason, set_aside=set_aside,
        by_well=_deviation_well_verdicts(by_channel, deviations, words, excluded))


def settle_check(
    window: Sequence[Sequence[RoundFit]],
    *,
    tol_rel: float = DEFAULT_SETTLE_TOL_REL,
    min_channels: int = DEFAULT_SETTLE_MIN_CHANNELS,
    board_minimum: Any = _BOARD_MINIMUM_UNSET,
    r1_bound_ohms: float | None = None,
    policy: WellPolicy | None = None,
) -> SettleCheck:
    """Has σ stopped moving across *window*? Pure, and it never guesses.

    Settled means: for every **participating** channel, every σ in the window
    lies within *tol_rel* of that channel's mean over the window.

    Participation excludes any channel that is absent from a round, has a NULL or
    non-finite σ in a round, or whose R₁ sits on the model's bound in a round.
    Those three are all the same failure wearing different clothes — a series
    that is constant because nothing measured it — and the whole reason this
    function exists is that a constant passes a stability test perfectly.

    A channel whose window mixes σ bases is excluded too, as
    :data:`EXCLUDED_MIXED_BASIS`: a deviation about a mean of two observables
    measures the change of observable. This criterion has no time regression to
    restart, so the whole channel goes, where :func:`rate_check` restarts.

    Fewer than *min_channels* participants is **not** a "no": it is
    ``evaluable=False``, and the caller must run to its ceiling rather than treat
    an absence of evidence as evidence of settling.

    *board_minimum* is the T11.33 policy (:data:`_BOARD_MINIMUM_UNSET`) and the
    **only** thing it changes here: ``None`` removes the count gate, and what
    remains is the same per-channel rule over whatever participants there are.
    The settled decision — worst deviation against *tol_rel* — is untouched,
    because it is already per channel and aggregates with ``max``, so one
    participant is judged by exactly the rule fifteen would have been.

    *policy* (:class:`WellPolicy`) is the campaign/adopt path's, and ``None``
    leaves every verdict exactly as it was. Given one, the exclusion words are
    tried in this order: ``reference``, ``spectated``, ``above_ceiling`` (whole
    window), then
    ``absent``, ``sigma_null``, ``railed_R1``, ``mixed_basis``, ``zero_mean``;
    every well gets a :class:`WellVerdict` with its own deviation; and the
    erratic set-aside of :func:`_policy_settle_check` decides.
    """
    rounds = [list(r) for r in window]
    if not rounds:
        return SettleCheck(evaluable=False, settled=False, reason="no rounds yet")

    by_channel = _window_series(rounds)
    excluded = {ch: why for ch, fits in by_channel.items()
                if (why := (_policy_exclusion(ch, fits, policy)
                            or _exclusion(fits, r1_bound_ohms, policy=policy)))}
    participating = sorted(ch for ch in by_channel if ch not in excluded)
    needed = _board_gate(min_channels, board_minimum)
    # No participants is never evaluable, whatever the policy: `worst` below is a
    # `max` over an empty sequence, and more to the point an empty board is an
    # absence of evidence under every reading of it.
    if not participating or (needed is not None and len(participating) < needed):
        return SettleCheck(
            evaluable=False, settled=False, participating=participating,
            excluded=excluded, n_rounds=len(rounds),
            reason=_board_shortfall_reason(participating, needed),
            by_well=({} if policy is None else
                     _deviation_well_verdicts(by_channel, {}, {}, excluded)))

    deviations = {ch: _window_deviation(by_channel[ch]) for ch in participating}
    if policy is not None:
        return _policy_settle_check(by_channel, deviations, excluded,
                                    tol_rel=float(tol_rel), n_rounds=len(rounds))
    worst = max(deviations.values())
    settled = bool(worst <= float(tol_rel))
    verb = "within" if settled else "outside"
    return SettleCheck(
        evaluable=True, settled=settled, participating=participating,
        excluded=excluded, max_deviation_rel=worst, n_rounds=len(rounds),
        reason=(f"{len(rounds)} rounds, {len(participating)} channel(s): worst "
                f"deviation {worst * 100:.2f}% is {verb} {float(tol_rel) * 100:.2f}%"))


def channel_noise_floors(
    window: Sequence[Sequence[RoundFit]], participating: Sequence[int],
) -> dict[int, float | None]:
    """Per-channel relative scatter over *window* — one entry per participant.

    Exactly what :func:`window_noise_floor` takes the median of, exposed because
    the median answers a different question from the one an operator asks when a
    gate will not clear. *"Is this setpoint's tolerance achievable?"* is a
    property of the board and wants the median; *"which cell can never satisfy
    it?"* is a property of one cell and the median actively hides it — a single
    channel at 90 % scatter moves a fifteen-channel median by nothing at all,
    while :func:`settle_check` aggregates with ``max`` and lets that one channel
    hold the whole board to its ceiling.

    ``None`` for a channel whose window carries fewer than two usable σ: an
    unmeasured floor is not a floor of zero.
    """
    by_channel = _window_series([list(r) for r in window])
    floors: dict[int, float | None] = {}
    for channel in participating:
        fits = by_channel.get(int(channel)) or []
        sigmas = [fit.sigma for fit in fits if fit.sigma is not None]
        floors[int(channel)] = noise_floor(sigmas, n_settle=len(sigmas))
    return floors


def window_noise_floor(
    window: Sequence[Sequence[RoundFit]], participating: Sequence[int],
) -> float | None:
    """Median relative scatter of the participating channels over *window*.

    The same quantity :func:`noise_floor` measures, taken over the window the
    criterion is actually judging rather than over a settled tail chosen later.
    Median across channels so one noisy channel does not decide whether the whole
    setpoint's tolerance was achievable.

    One line over :func:`channel_noise_floors`, so the per-channel and pooled
    views can never disagree about what a floor is.
    """
    floors = [floor for floor in channel_noise_floors(window, participating).values()
              if floor is not None]
    return float(np.median(floors)) if floors else None


def log_rate(
    times_s: Sequence[float], sigmas: Sequence[float]
) -> tuple[float, float, float] | None:
    """OLS of ``ln σ`` on ``t`` → ``(ĝ, SE(ĝ), s_resid)``, all per **second**.

    A two-parameter slope estimate, closed-form, and deliberately **not** a
    relaxation fit: it assumes no mechanism, has no σ_∞ and no τ, requires no
    monotonicity, and carries none of ``curve_fit``'s scaling hazards — which is
    why it survives τ's retirement while :class:`ExponentialRelaxationFitter`
    does not. A later reader must not take "no τ" to mean "back to thresholds":
    a threshold on a magnitude is precisely what failed.

    ``ln σ`` rather than σ so that ĝ is a *fractional* rate. With ``σ = K/R₁``
    and K constant across the window, ``d ln σ/dt = −d ln R₁/dt``: the cell
    constant becomes an additive offset on ``ln σ``, absorbed by the intercept,
    and cancels from the slope exactly. Non-uniform round spacing is handled by
    construction, because ``t`` is a regressor and not an index.

    ``None`` when the estimate is underdetermined — fewer than three finite,
    strictly positive pairs (df ≥ 1 is needed for a residual at all) or a window
    with no time span. Refused rather than returned with an infinite standard
    error, on this module's standing posture: an absent number beats a plausible
    wrong one.
    """
    t = np.asarray(times_s, dtype=float)
    s = np.asarray(sigmas, dtype=float)
    if t.size != s.size or t.size < 3:
        return None
    usable = np.isfinite(t) & np.isfinite(s) & (s > 0.0)
    t, y = t[usable], np.log(s[usable])
    if t.size < 3:
        return None
    centred = t - t.mean()
    sxx = float(np.sum(centred ** 2))
    if not np.isfinite(sxx) or sxx <= 0.0:
        return None
    slope = float(np.sum(centred * (y - y.mean())) / sxx)
    residual = y - (y.mean() + slope * centred)
    s_resid = float(np.sqrt(float(np.sum(residual ** 2)) / (t.size - 2)))
    return slope, s_resid / float(np.sqrt(sxx)), s_resid


def _t_multiplier(df: int) -> float:
    """``t(0.975, df)`` — computed, never recalled as z ≈ 1.96.

    At the window lengths a settle gate can afford the two are not
    interchangeable: df = 2 (k = 4) wants 4.303, which is 2.20× the normal
    multiplier, and df = 1 (k = 3) wants 12.706, which is 6.48×. An interval
    quoted at z would be a third of its true width exactly where the decision is
    hardest, so the multiplier is taken from the distribution the residual
    actually has.
    """
    from scipy import stats

    return float(stats.t.ppf(0.975, max(1, int(df))))


def _reference_half_width(
    times_s: Sequence[float],
    fits: Sequence[tuple[float, float, float] | None] | Any,
) -> float | None:
    """`t(0.975, k−2)·SE` at the window's **median** residual, in ln/h.

    What a *typical* cell on this board could have certified over this
    observation, and therefore the quantity that separates "the window was too
    short" from "this one cell is too noisy". Median across channels for exactly
    the reason :func:`window_noise_floor` takes one — a single scattering cell
    must not be allowed to declare the whole observation inadequate, which is
    the mirror image of the failure that motivated this criterion.

    ``None`` when no channel produced a fit: without a reference the two
    diagnoses cannot be told apart, and the caller says so rather than guessing.
    """
    residuals = [fit[2] for fit in fits if fit is not None]
    t = np.asarray(list(times_s), dtype=float)
    sxx = float(np.sum((t - t.mean()) ** 2)) if t.size else 0.0
    if not residuals or sxx <= 0.0:
        return None
    return float(_t_multiplier(t.size - 2) * np.median(residuals)
                 / np.sqrt(sxx) * 3600.0)


def _rate_fields(channel: int, times_s: Sequence[float],
                 sigmas: Sequence[float]) -> dict[str, Any]:
    """The four fields a :class:`ChannelRate` carries whether it refused or not.

    One expression and not two, because a refusal built **beside**
    :func:`_channel_rate` rather than inside it — T11.46's class-stability
    precondition is the first of those — has to populate them identically or an
    audit of a withheld well reads differently from an audit of a judged one for
    no reason but which branch spoke.
    """
    return {
        "channel": int(channel), "n_points": len(sigmas),
        "span_s": float(max(times_s) - min(times_s)) if len(times_s) else 0.0,
        "noise_floor_rel": noise_floor(sigmas, n_settle=len(sigmas)),
    }


def _arc_class_refusal(channel: int, times_s: Sequence[float],
                       sigmas: Sequence[float],
                       classes: Sequence[str]) -> ChannelRate:
    """T11.46 refusal (c): this well's window straddles a regime change.

    Built here rather than as one more ordered test inside :func:`_channel_rate`
    because it is a **precondition** on admitting a rate at all: *"were these
    rounds measurements of the same cell?"* is prior to *"was that cell
    moving?"*, and a well whose arc walked closed mid-window has no rate for the
    ordered tests to rank. The numbers that do not depend on the regression are
    filled in anyway, on :func:`_channel_rate`'s own convention, so a withheld
    well can be audited rather than merely named.

    Deliberately **not** implemented by dropping the off-class rounds: that
    lands on :data:`RATE_TOO_FEW_POINTS`, whose split in :func:`_resolving`
    would then read the well as short of *its own* rounds and stop it holding
    the board — the quiet direction the ruling exists to close.
    """
    return ChannelRate(
        evaluable=False, settled=False, refusal=RATE_ARC_CLASS_CHANGED,
        reason=(f"the arc-closure class changed inside this window "
                f"({' then '.join(classes)}), so the rounds before and after "
                f"the change are not measurements of the same cell; the "
                f"regression straddles a regime change, the rate is withheld "
                f"and the well goes on being watched rather than certified"),
        **_rate_fields(channel, times_s, sigmas))


def _mixed_basis_refusal(channel: int, times_s: Sequence[float],
                         sigmas: Sequence[float], sequence: Sequence[str],
                         dropped: int, needed: int) -> ChannelRate:
    """The σ basis changed and the restarted window is too short to judge yet.

    Built like :func:`_arc_class_refusal` and for its reason: the restart was
    asked **before** any rate, so a well here has no regression for
    :func:`_channel_rate` to rank. *times_s* / *sigmas* are the restarted run,
    so the audit numbers describe what would be judged, not what was set aside.

    Never :data:`RATE_TOO_FEW_POINTS`, though "too few points" is literally
    true: that word's split in :func:`_resolving` would read the well as short
    of *its own* rounds and let it stop holding the board on an artefact of the
    observable changing under it.
    """
    return ChannelRate(
        evaluable=False, settled=False, refusal=EXCLUDED_MIXED_BASIS,
        reason=(f"the sigma basis changed inside this window "
                f"({' then '.join(sequence)}); the regression restarts at the "
                f"change and the restarted window holds {len(sigmas)} round(s) "
                f"of the {needed} it needs ({dropped} earlier round(s) not "
                f"used), so the well goes on being watched rather than judged"),
        **_rate_fields(channel, times_s, sigmas))


def _restart_note(sequence: Sequence[str], dropped: int) -> str:
    """The suffix a judged-after-restart verdict carries, so its short point
    count says why rather than reading as missing rounds."""
    return (f" (window restarted at the basis change {sequence[-2]} → "
            f"{sequence[-1]}; {dropped} earlier round(s) not used)")


def _channel_rate(
    channel: int,
    times_s: Sequence[float],
    sigmas: Sequence[float],
    fit: tuple[float, float, float] | None,
    *,
    tol_per_hour: float,
    tol_rel: float | None,
    min_fit_points: int,
    reference_half_width: float | None,
) -> ChannelRate:
    """One cell's verdict. The numbers are filled in even under a refusal, so a
    dropped cell can be audited rather than merely named.

    **The order the tests run in is load-bearing, and it is not the order a
    naive reading gives.** Two of them are worth stating outright, because both
    were got wrong first and both fail toward "do not block":

    1. *Moving is decided before the span guard.* A noisy cell that is
       nonetheless **provably** moving — ĝ significant against its own SE — is
       moving, whatever the span. Checking span first excuses it as
       non-evaluable, which turns a channel that must block into one that may be
       dropped. A drying film has both a large residual and a large slope, so
       this is the common case and not a corner.
    2. *Unsettleable is decided on the* **residual**, *not on the raw scatter.*
       ``noise_floor`` measures `std/|mean|`, which during a transient is
       dominated by the drift rather than by the noise — the exact conflation
       this criterion exists to remove. A drying cell's raw floor is five times
       its residual, so endorsing against the raw floor would condemn every
       moving cell as unachievable. ``s_resid`` is the scatter *with the trend
       taken out*, which is what "this cell's own noise floor" has to mean once
       a slope estimate exists.

    And one ordering fact that is **not** in this function, stated here because
    this is where a reader looks for it: T11.46's arc-class-stability criterion
    runs in :func:`rate_check` *before* this function is called, never as a test
    among these. It asks whether the window's rounds measured one cell at all,
    which is prior to every question below — and a well it withholds must not be
    ranked behind :data:`RATE_MOVING`, because a slope across a regime change is
    not evidence of motion. See :func:`_arc_class_refusal`.
    """
    fields = _rate_fields(channel, times_s, sigmas)
    span_s = float(fields["span_s"])
    needed = max(SETTLE_MIN_FIT_POINTS, int(min_fit_points))
    if fit is None or len(sigmas) < needed:
        return ChannelRate(
            evaluable=False, settled=False, refusal=RATE_TOO_FEW_POINTS,
            reason=(f"{len(sigmas)} point(s) over {span_s:.0f} s; {needed} are "
                    f"needed for an interval worth quoting"),
            **fields)

    slope, stderr, s_resid = fit
    multiplier = _t_multiplier(len(sigmas) - 2)
    half_width = multiplier * stderr * 3600.0
    rate = slope * 3600.0
    bound = abs(rate) + half_width
    fields.update(rate_per_hour=rate, stderr_per_hour=stderr * 3600.0,
                  resid_rel=s_resid, t_multiplier=multiplier,
                  upper_bound_per_hour=bound)

    tol = float(tol_per_hour)
    if tol_rel is not None:
        achievable, why = endorse_tolerance(float(tol_rel), s_resid)
        if not achievable:
            return ChannelRate(evaluable=False, settled=False,
                               refusal=EXCLUDED_UNSETTLEABLE, reason=why, **fields)
    if bound <= tol:
        return ChannelRate(
            evaluable=True, settled=True,
            reason=(f"|rate| is at most {bound:.4f} ln/h at 95 % over "
                    f"{span_s:.0f} s, within {tol:.4f} ln/h"),
            **fields)
    if abs(rate) >= half_width:
        return ChannelRate(
            evaluable=True, settled=False, refusal=RATE_MOVING,
            reason=(f"rate {rate:+.4f} ln/h is significant against its own "
                    f"t*SE {half_width:.4f}, and the 95 % bound {bound:.4f} "
                    f"exceeds {tol:.4f} ln/h"),
            **fields)
    if reference_half_width is not None and reference_half_width > tol:
        return ChannelRate(
            evaluable=False, settled=False, refusal=RATE_SPAN_TOO_SHORT,
            reason=(f"a cell at this window's median residual could itself have "
                    f"certified no better than {reference_half_width:.4f} ln/h "
                    f"over {span_s:.0f} s, above the {tol:.4f} tolerance — the "
                    f"observation was too short, which is not a finding about "
                    f"this cell"),
            **fields)
    return ChannelRate(
        evaluable=False, settled=False, refusal=RATE_UNDETECTABLE,
        reason=(f"the 95 % bound {bound:.4f} ln/h exceeds {tol:.4f}, but it is "
                f"driven by scatter (t*SE {half_width:.4f}) rather than by the "
                f"rate ({rate:+.4f}) — this cell is too noisy to be judged here, "
                f"which is not the same as moving"),
        **fields)


def _last_sigma_mode(fits: Sequence[RoundFit]) -> str:
    """The last ``sigma_mode`` this channel actually recorded, or ``""``.

    Last **recorded**, not last in the window. :func:`_window_series` pads a
    channel's missing rounds with a bare :class:`RoundFit`, whose ``""`` means
    *never asked*; letting that pad overwrite a mode the channel did report
    would spell an absence with the token for an answer.
    """
    return next((str(fit.sigma_mode) for fit in reversed(list(fits))
                 if fit.sigma_mode), "")


def _well_verdicts(
    by_channel: dict[int, list[RoundFit]],
    by_rate: dict[int, ChannelRate],
    excluded: dict[int, str],
    excluded_rounds: Sequence[ExcludedRound],
) -> dict[int, WellVerdict]:
    """One :class:`WellVerdict` per channel the window can say a word about.

    Built once, from the three records that already exist — the raw window, the
    per-cell rates, and the channel-level exclusions — rather than accumulated
    along the way, so the verdict cannot disagree with the lists beside it on
    :class:`RateCheck`.

    A channel that is in neither *by_rate* nor *excluded* gets **no entry**: it
    participated and was never judged, which happens only when an int
    ``board_minimum`` refuses the window on its count, and no word in the
    vocabulary is true of it. See :attr:`RateCheck.by_well`.
    """
    forgiven = {entry.channel: entry for entry in excluded_rounds}
    verdicts: dict[int, WellVerdict] = {}
    for channel, fits in by_channel.items():
        rejects = sum(1 for fit in fits
                      if str(fit.quality_verdict) == QUALITY_REJECT)
        common: dict[str, Any] = {
            "channel": int(channel),
            "forgiven_round": forgiven.get(channel),
            "sigma_mode": _last_sigma_mode(fits),
            "quality_rejects": rejects,
        }
        if (rate := by_rate.get(channel)) is not None:
            verdicts[channel] = WellVerdict(
                word=SETTLE_SETTLED if rate.settled else rate.refusal,
                rate_per_hour=rate.rate_per_hour,
                upper_bound_per_hour=rate.upper_bound_per_hour,
                stderr_per_hour=rate.stderr_per_hour,
                resid_rel=rate.resid_rel, n_points=rate.n_points,
                span_s=rate.span_s, reason=rate.reason, **common)
        elif (why := excluded.get(channel)) is not None:
            verdicts[channel] = _excluded_verdict(why, **common)
    return verdicts


def _resolving(rate: ChannelRate, window_len: int) -> bool:
    """Is this well still on its way to a verdict, as opposed to out of the race?

    The clause of the early-stop rule that is not a lookup, and the one the
    operator refined by name (`[a289]`, ruling 2). :data:`RATE_UNDETECTABLE`,
    :data:`RATE_SPAN_TOO_SHORT` and :data:`RATE_ARC_CLASS_CHANGED` are
    unconditionally still resolving — more rounds is exactly what all three of
    them ask for.

    The third is T11.46 refusal (c) and it is unconditional for the reason the
    ruling gives: **the dangerous direction is the quiet one.** A well whose arc
    closed part-way through the window is mid-transition, and the extrapolation
    bias that moved under it can cancel a genuine rise to flat — so a board
    allowed to stop on it certifies an artefact, and every σ taken afterwards
    inherits that silently. The loud failure, a false *"still moving"*, costs a
    ceiling and some hours. It must therefore hold the board the way
    :data:`RATE_SPAN_TOO_SHORT` does and never the way
    :data:`RATE_TOO_FEW_POINTS` conditionally does: a well in the middle of the
    transition still has its rounds, it is the *window* that cannot speak.
    :data:`EXCLUDED_MIXED_BASIS` is the fourth, for the same reason one level
    down: its restarted run is short because the observable changed, not
    because rounds went missing, and each further round lengthens it.

    :data:`RATE_TOO_FEW_POINTS` splits, and the split is the refinement: a well
    short of points because the **window** has not filled yet is still
    resolving and holds the board, while a well short because **its own** rounds
    went missing is not, and must not. Without the split a well whose sweeps
    keep failing reports ``rate_too_few_points`` on every window for the life of
    the run, the board can never stop early, and every trial spends its whole
    ``max_hold_s`` — on a heater-only rig whose post-anneal descent is already
    the rate limiter.

    The test is a count, not a flag, and it is exact:
    :meth:`SettleTracker._rate_verdict` only calls :func:`rate_check` once the
    window is at its full length, so a participating well regresses on either
    *window_len* points or, having spent the consensus rule's one forgiven
    round, *window_len* − 1. (A genuinely absent round excludes the whole
    channel upstream and never arrives here.) Equal means the window itself is
    short; fewer means this well is.
    """
    if rate.refusal in (RATE_UNDETECTABLE, RATE_SPAN_TOO_SHORT,
                        RATE_ARC_CLASS_CHANGED, EXCLUDED_MIXED_BASIS):
        return True
    return (rate.refusal == RATE_TOO_FEW_POINTS
            and rate.n_points >= int(window_len))


def _campaign_settled(
    by_rate: dict[int, ChannelRate], window_len: int,
) -> tuple[bool, str]:
    """The early-stop rule when there is no board minimum. ``(settled, why)``.

    Operator ruling 2026-09-16 (`[a289]`), verbatim in three clauses: the phase
    is settled when **no** well is moving, **no** well is still resolving, and
    **at least one** well is quiet.

    It replaces ``len(quiet) >= needed`` rather than re-thresholding it, because
    a count is the wrong question once every well is valued equally. The cheaper
    alternative — ``quiet >= 1 and moving == []`` — was offered and declined: it
    stops the hold while a well one round away from a usable interval is still
    being observed, and the ruling this implements says "extract the highest
    fidelity information on each well".

    Wells that can carry no information (:data:`WELL_FIT_FAILED`,
    :data:`EXCLUDED_RAILED`, :data:`EXCLUDED_ZERO_MEAN`,
    :data:`EXCLUDED_ABSENT`) and wells no hold length can certify
    (:data:`EXCLUDED_UNSETTLEABLE`) neither block nor certify — they are not in
    *by_rate* at all, or they are and are counted in neither clause. The
    asymmetry is deliberate: waiting cannot fix either, so waiting for them is
    a hold spent on nothing.
    """
    moving = sorted(ch for ch, rate in by_rate.items()
                    if rate.refusal == RATE_MOVING)
    resolving = sorted(ch for ch, rate in by_rate.items()
                       if _resolving(rate, window_len))
    quiet = sorted(ch for ch, rate in by_rate.items() if rate.settled)
    # The moving clause is stated here as well as acted on by `rate_check`'s own
    # earlier return, so this function is the whole rule rather than the part of
    # it that happened to be left over.
    if moving:
        return False, ("still moving: "
                       + " ".join(f"ch{ch}" for ch in moving))
    if resolving:
        return False, ("still resolving, and more rounds is what they ask for: "
                       + " ".join(f"ch{ch} {by_rate[ch].refusal}"
                                  for ch in resolving))
    if not quiet:
        return False, ("no well certified quiet, and none is still resolving; "
                       "nothing here can be settled by waiting")
    return True, ("every well is judged: "
                  + " ".join(f"ch{ch}" for ch in quiet)
                  + " quiet, none moving, none still resolving")


def rate_check(
    window: Sequence[Sequence[RoundFit]],
    times_s: Sequence[float | None],
    *,
    tol_per_hour: float,
    tol_rel: float | None = None,
    min_fit_points: int = DEFAULT_SETTLE_MIN_FIT_POINTS,
    min_channels: int = DEFAULT_SETTLE_MIN_CHANNELS,
    board_minimum: Any = _BOARD_MINIMUM_UNSET,
    r1_bound_ohms: float | None = None,
    consensus_exclude: bool = True,
    policy: WellPolicy | None = None,
) -> RateCheck:
    """Is σ still *moving*, as distinct from merely noisy? Pure, and per cell.

    Sibling of :func:`settle_check`, never a mode of it. Both read the same
    window and the same participation rule; they differ in what they estimate.
    :func:`settle_check` measures a magnitude and compares it to a drift
    tolerance, which conflates the two components it is made of. This one
    regresses ``ln σ`` on ``t`` for every participating channel and gates on a
    one-sided 95 % **upper bound** of the slope, so a cell is certified quiet
    only if even the top of its interval cannot be moving faster than
    *tol_per_hour*.

    Aggregation is **per cell**, matching the validator's endpoints, which are
    per cell too. A channel proven moving blocks the window; a channel that is
    merely too noisy to judge is identified and recorded rather than allowed to
    block, which is the whole difference between this and today's ``max``.

    *times_s* is elapsed seconds, one per round, index-aligned with *window*. A
    window with any round time missing is refused rather than assumed evenly
    spaced — the spacing is the regressor, and inventing it would invent the
    answer. **No setpoint is read here**, and none may ever be passed: like
    :func:`rh_window_spread` this compares a series to itself, and *tol_per_hour*
    is a tolerance rather than a target.

    *tol_rel* is optional and buys the second finding: given the *relative*
    tolerance the deviation criterion is configured with, a cell whose residual
    exceeds it is named :data:`EXCLUDED_UNSETTLEABLE` — no hold length can
    certify it, so waiting is the wrong instruction. Omit it and the window is
    judged on rate alone.

    *board_minimum* is the T11.33 policy, and it changes the verdict in two
    places rather than one. ``None`` removes the participation count gate — no
    window is refused for being narrow — **and** replaces the settled decision
    with :func:`_campaign_settled`, the operator's early-stop rule: no well
    moving, no well still resolving, at least one well quiet. An int, or the
    default (:data:`_BOARD_MINIMUM_UNSET`, meaning *min_channels*), keeps both
    halves exactly as they are today. The two are one parameter because a board
    with no minimum and a settled rule phrased as a count would certify on the
    first quiet well while its neighbour was one round from an interval, which
    is the opposite of what the ruling asked for.

    *consensus_exclude* arms the **physical** consensus rule: a channel whose
    fits were one shape on every round but one had that round taken from a
    different cell, not measured more noisily, so it leaves that channel's
    regression — σ **and** its time point together, or the regressor is mis-paced.
    See :func:`_consensus_exclusion` for what it refuses to do, and
    :attr:`RateCheck.consensus_unavailable` for what it says when it could not
    look at all.

    The rule is asked **before** the participation gate, not after it. A round
    that ran and reported no usable σ — a bound, or a fit graded ``reject`` — is
    a shape disagreement like any other, but it is also what
    :func:`_exclusion` whole-channel-excludes on, so on the old ordering such a
    channel was gone before the rule could spend its one round on it. What a
    round can never buy is *absence*: a channel missing a round entirely
    (:func:`_has_absent_round`) is routed straight to the participation gate on
    its full window, because nothing ran there to disagree with anything.

    **The third precondition on admitting a rate, beside those two: the arc
    class must hold still across the window** (T11.46 refusal (c), operator
    ruling 2026-09-17). A rate is a slope in log space, so a *constant*
    extrapolation bias cancels exactly and only a *changing* one corrupts it —
    and while a film hydrates the bias is not constant. Where a channel's
    surviving rounds carry more than one arc-closure class, that channel is
    :data:`RATE_ARC_CLASS_CHANGED` and never reaches :func:`_channel_rate` at
    all: the question is whether those rounds measured one cell, which is prior
    to whether the cell was moving. It is the **complement** of the consensus
    rule rather than a duplicate of it — consensus forgives **one** round that
    was a different cell, this refuses a window that was **two** — and the two
    compose in that order, so a single off-class round is forgiven and only what
    survives is asked to agree.

    **And a fourth, asked before the class check: one σ basis.** Where a
    channel's surviving rounds carry more than one (:func:`_bases_observed`),
    its regression **restarts** at the last change -- only the trailing run on
    the final basis is regressed, σ and time together, and the earlier rounds
    are never averaged in. A run shorter than the fit needs is
    :data:`EXCLUDED_MIXED_BASIS`, which holds the board like
    :data:`RATE_ARC_CLASS_CHANGED`; a run long enough is judged as any other,
    with the restart named in its reason. A restart is a fact about the
    observable, never a channel exclusion, so :func:`_rate_exclusion` does not
    whole-channel-exclude on mixing the way :func:`settle_check` does.

    **Nothing calls this yet, by design.** It ships as a pure unit so that the
    criterion can be measured against real windows before it is given any
    routing power; the selector that would call it is a later stage.

    *policy* (:class:`WellPolicy`, ``None`` = today exactly) adds the
    ``reference``, ``spectated`` and ``above_ceiling`` exclusions, asked over the
    whole window before the consensus rule, and lets a failed-fit round be forgiven like any
    other shape disagreement instead of being read as absent. The erratic
    set-aside is the deviation criterion's and does not apply here.
    """
    rounds = [list(r) for r in window]
    if not rounds:
        return RateCheck(evaluable=False, settled=False, reason="no rounds yet")

    times = list(times_s)
    known = [t for t in times if t is not None and np.isfinite(float(t))]
    if len(times) != len(rounds) or len(known) != len(rounds):
        return RateCheck(
            evaluable=False, settled=False, n_rounds=len(rounds),
            reason=(f"{len(known)} of {len(rounds)} round times are known; the "
                    "rate criterion needs a time axis and will not assume even "
                    "spacing"))
    axis = [float(t) for t in known]

    by_channel = _window_series(rounds)
    # THE CONSENSUS RULE, asked BEFORE the participation gate and not after it.
    #
    # It used to run second, on the channels `_exclusion` had already let
    # through, and that ordering made it unreachable for the case it is most
    # needed on: one round with no usable σ whole-channel-excludes at the first
    # gate, so the channel never arrived to have that round forgiven. Rung-3a's
    # ch13 lost seven consecutive rounds to a single one, and took the board
    # under `min_channels` with it. The rule is still capped at one round per
    # channel per window; what changed is which channels get to spend it.
    excluded_rounds: list[ExcludedRound] = []
    consensus_unavailable = False
    if consensus_exclude:
        # Asked over the WHOLE window rather than over the survivors, because
        # the survivors are no longer known yet at this point -- and a window
        # carrying no shape at all can never exclude, so "nothing disagreed"
        # would be the same token as "nothing was asked". Spectated wells are
        # left out, so their presence cannot change the gating wells' verdict.
        spectated = policy.spectated_channels if policy is not None else frozenset()
        consensus_unavailable = not any(
            _shape_recorded(fit)
            for ch, fits in by_channel.items() if ch not in spectated
            for fit in fits)

    excluded: dict[int, str] = {}
    for channel, fits in by_channel.items():
        # The policy's words are about the whole window, so no round forgiven
        # below may hide them.
        if (why := _policy_exclusion(channel, fits, policy)):
            excluded[channel] = why
            continue
        # A genuinely absent round is not forgivable and goes to `_exclusion` on
        # the full window, exactly as it always has.
        candidate = (
            None if consensus_unavailable or not consensus_exclude
            or _has_absent_round(fits, policy)
            else _consensus_exclusion(channel, fits))
        judged = fits if candidate is None else [
            fit for index, fit in enumerate(fits)
            if index != candidate.round_index]
        # The final channel-level gate runs on what SURVIVES the forgiveness, so
        # a second problem among the remaining rounds -- railed, zero-mean, a
        # second round with no usable σ -- still takes the whole channel.
        if (why := _rate_exclusion(judged, r1_bound_ohms, policy)):
            excluded[channel] = why
        elif candidate is not None:
            excluded_rounds.append(candidate)
    participating = sorted(ch for ch in by_channel if ch not in excluded)
    span_s = max(axis) - min(axis)
    needed = _board_gate(min_channels, board_minimum)
    # No participants is never evaluable, whatever the policy. Under
    # `board_minimum=None` it is the ONLY way to arrive here, and it is exactly
    # the board word `not_evaluable` is reserved for -- so every well carries
    # its exclusion word out, which is the one thing that makes that verdict
    # attributable rather than a bare refusal.
    if not participating or (needed is not None and len(participating) < needed):
        return RateCheck(
            evaluable=False, settled=False, participating=participating,
            excluded=excluded, n_rounds=len(rounds), span_s=span_s,
            by_well=_well_verdicts(by_channel, {}, excluded, ()),
            reason=_board_shortfall_reason(participating, needed))

    # One entry per channel that both spent its exclusion AND survived to be
    # judged: a channel the window dropped outright regresses on nothing, so a
    # round dropped from it is not a fact about any regression.
    dropped_index = {entry.channel: entry.round_index for entry in excluded_rounds}

    # Per channel, not one shared axis: an excluded round must leave BOTH the σ
    # and its time point, or the surviving points are regressed against a pacing
    # they were not measured at.
    kept = {
        channel: [(t, fit)
                  for index, (t, fit) in enumerate(zip(axis, by_channel[channel]))
                  if index != dropped_index.get(channel)]
        for channel in participating
    }
    # THE BASIS PRECONDITION, asked on the same surviving rounds and BEFORE the
    # class check below: a different observable is prior to a different regime
    # of one observable. A well whose σ basis changed has its regression
    # RESTARTED at the change -- `kept` is cut to the trailing run, so `paired`,
    # `fitted` and the class check all read only that run and nothing from
    # before the change is ever averaged in.
    restarts: dict[int, tuple[tuple[str, ...], int]] = {}
    for channel in participating:
        kept[channel], sequence, dropped = _restart_at_basis_change(kept[channel])
        if dropped:
            restarts[channel] = (sequence, dropped)
    needed_points = max(SETTLE_MIN_FIT_POINTS, int(min_fit_points))
    paired = {
        channel: tuple(zip(*[(t, float(fit.sigma))  # type: ignore[arg-type]
                             for t, fit in rows]))
        for channel, rows in kept.items()
    }
    series = {channel: list(sigmas) for channel, (_t, sigmas) in paired.items()}
    fitted = {channel: log_rate(list(times), list(sigmas))
              for channel, (times, sigmas) in paired.items()}
    # The board-level reference stays on the FULL axis: it is what a *typical*
    # cell over *this observation* could have certified, and a per-channel
    # exclusion is a fact about that channel rather than about the window.
    reference = _reference_half_width(axis, fitted.values())
    # THE CLASS-STABILITY PRECONDITION (T11.46 refusal (c)), asked per channel
    # BEFORE `_channel_rate` and never after it: it decides whether this window
    # has a rate to judge, not how a rate it has should be ranked. It reads the
    # rounds that SURVIVED the forgiveness above -- the same set `paired`
    # regresses, built from `kept` so the two cannot drift apart -- so a single
    # off-class round the consensus rule already took out cannot refuse the well
    # a second time on the strength of a round no longer in the regression.
    by_rate: dict[int, ChannelRate] = {}
    for channel, sigmas in series.items():
        times = list(paired[channel][0])
        restart = restarts.get(channel)
        if restart is not None and len(sigmas) < needed_points:
            by_rate[channel] = _mixed_basis_refusal(
                channel, times, sigmas, *restart, needed_points)
            continue
        classes = _arc_classes_observed([fit for _t, fit in kept[channel]])
        rate = (
            _arc_class_refusal(channel, times, sigmas, classes)
            if len(classes) > 1 else
            _channel_rate(
                channel, times, sigmas, fitted[channel],
                tol_per_hour=tol_per_hour, tol_rel=tol_rel,
                min_fit_points=min_fit_points, reference_half_width=reference))
        by_rate[channel] = (rate if restart is None else
                            replace(rate, reason=rate.reason + _restart_note(*restart)))
    grouped = {name: sorted(ch for ch, rate in by_rate.items()
                            if rate.refusal == name)
               for name in (RATE_MOVING, RATE_UNDETECTABLE,
                            EXCLUDED_UNSETTLEABLE, RATE_SPAN_TOO_SHORT,
                            RATE_ARC_CLASS_CHANGED, EXCLUDED_MIXED_BASIS,
                            RATE_TOO_FEW_POINTS)}
    quiet = sorted(ch for ch, rate in by_rate.items() if rate.settled)
    bounds = [rate.upper_bound_per_hour for rate in by_rate.values()
              if rate.upper_bound_per_hour is not None]
    rates = [rate.rate_per_hour for rate in by_rate.values()
             if rate.rate_per_hour is not None]
    common = {
        "participating": participating, "excluded": excluded,
        "by_channel": by_rate, "quiet": quiet,
        "moving": grouped[RATE_MOVING],
        "undetectable": grouped[RATE_UNDETECTABLE],
        "unsettleable": grouped[EXCLUDED_UNSETTLEABLE],
        "pooled_rate_per_hour": float(np.mean(rates)) if rates else None,
        "max_upper_bound_per_hour": max(bounds) if bounds else None,
        "span_s": span_s, "n_rounds": len(rounds),
        "reference_half_width_per_hour": reference,
        "excluded_rounds": excluded_rounds,
        "consensus_unavailable": consensus_unavailable,
        "by_well": _well_verdicts(by_channel, by_rate, excluded,
                                  excluded_rounds),
    }
    tol = float(tol_per_hour)
    if grouped[RATE_MOVING]:
        return RateCheck(
            evaluable=True, settled=False,
            reason=(f"{len(grouped[RATE_MOVING])} channel(s) still moving above "
                    f"{tol:.4f} ln/h: "
                    + " ".join(f"ch{ch}" for ch in grouped[RATE_MOVING])),
            **common)
    # THE EARLY-STOP RULE. The two policies differ here in what `settled`
    # MEANS and not merely in where a threshold sits, which is why
    # `board_minimum=None` REPLACES this decision rather than lowering it: a
    # count answers "were enough wells quiet?", and once every well is valued
    # equally the question is "is any well still owed rounds?".
    if needed is None:
        settled, why = _campaign_settled(by_rate, len(rounds))
    else:
        settled, why = len(quiet) >= needed, ""
    if settled:
        # **The worst bound among the CERTIFYING channels, not among all
        # participants.** `bounds` spans every participant, including cells that
        # came back `rate_undetectable` or `unsettleable` — whose bounds are by
        # definition *above* the tolerance. Quoting that maximum made the settled
        # sentence read "worst 95 % bound 17.12 ln/h is within 0.23 ln/h", which
        # is false as written and was the first thing an operator saw on the only
        # certification in six runs (`20260914T132645Z`). The number that
        # certified is the worst one over `quiet`.
        certifying = [by_rate[ch].upper_bound_per_hour for ch in quiet
                      if by_rate[ch].upper_bound_per_hour is not None]
        certificate = (f"worst 95 % bound "
                       f"{max(certifying) if certifying else float('nan'):.4f} "
                       f"ln/h is within {tol:.4f} ln/h")
        observed = f"{len(rounds)} rounds over {span_s:.0f} s"
        return RateCheck(
            evaluable=True, settled=True,
            reason=(f"{observed}, {why}; {certificate}" if why else
                    f"{observed}, {len(quiet)} quiet channel(s): {certificate}"),
            **common)
    tally = ", ".join(
        f"{len(grouped[name])} {name}" for name in
        (RATE_UNDETECTABLE, EXCLUDED_UNSETTLEABLE, RATE_SPAN_TOO_SHORT,
         RATE_ARC_CLASS_CHANGED, EXCLUDED_MIXED_BASIS, RATE_TOO_FEW_POINTS)
        if grouped[name])
    if needed is None:
        # `evaluable` under this policy is "did ANY well produce a rate
        # estimate", certified or not — the input to the board word, where
        # `ceiling` says the hold ran out on a board that could be judged and
        # `not_evaluable` says no well on it ever could. A count shortfall is no
        # longer one of the ways to be unjudgeable, so it must not be spelled
        # like one.
        return RateCheck(
            evaluable=any(rate.rate_per_hour is not None
                          for rate in by_rate.values()),
            settled=False,
            reason=(f"{why} ({tally})" if tally else why),
            **common)
    return RateCheck(
        evaluable=False, settled=False,
        reason=(f"{len(quiet)} channel(s) certified quiet < {needed} required "
                f"({tally or 'no channel could be judged'}); an absence of "
                f"evidence, not a verdict"),
        **common)


def as_settle_check(rate: RateCheck) -> SettleCheck:
    """A :class:`RateCheck` in :class:`SettleCheck`'s clothes, for the callers.

    Not a conversion between criteria — the two measure different things and one
    cannot be recovered from the other. It is the **verdict surface** the phase,
    the RH clause and the console already speak: ``evaluable`` / ``settled`` /
    ``participating`` / ``excluded`` / ``reason``, which the rate criterion fills
    with exactly the same meanings.

    ``max_deviation_rel`` is left ``None``, and that is the honest value: under
    the rate criterion no window deviation was computed, so a number there would
    be one nobody measured. Every consumer already handles the absence, because a
    window judged before it is full has always produced it.
    """
    return SettleCheck(
        evaluable=rate.evaluable, settled=rate.settled,
        participating=list(rate.participating), excluded=dict(rate.excluded),
        max_deviation_rel=None, n_rounds=rate.n_rounds, reason=rate.reason)


def round_rh_median(samples: Sequence[Any] | None) -> float | None:
    """The %RH this round stood at — median over its samples, or ``None``.

    The **median**, not the mean, because the PID loop and the sensor together
    put ~1.4 %RH of ripple across a round's channels on the reference run, and
    ripple is not environmental change.

    ``None`` — and never ``0.0`` — for an empty or all-non-finite sample list: a
    plausible-looking humidity is worse than an admitted absence. Non-finite
    entries are dropped, but the *count* is deliberately not judged here. "Two
    channels reported RH" and "twelve did" are different confidence claims and
    only the caller can weigh them.
    """
    values: list[float] = []
    for sample in samples or []:
        try:
            value = float(sample)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    return float(np.median(values)) if values else None


def rh_window_spread(round_medians: Sequence[float | None]) -> float | None:
    """Range of the per-round medians across a window — ``None`` if any is missing.

    Step 2 of the stability test, and the step a per-round range test cannot do.
    Within one round the ~5000 s approach measured on the reference run
    contributes ~0.2 %RH, buried under the ripple, so a round-local test rejects
    oscillation and is **blind to drift**; across the window that same drift is
    the whole signal. A draining basin walking the PV down a few tenths per round
    is exactly this shape.

    **Given no setpoint, and it must never be given one.** It compares the series
    to itself, which is the entire reason it is permitted beside the σ criterion
    — see the note above :data:`SETTLE_SETTLED`.

    ``None`` when any round in the window lacks a median: a window with a hole in
    it has not been *observed* to be stable.
    """
    medians = list(round_medians)
    if not medians or any(m is None for m in medians):
        return None
    values = [float(m) for m in medians]  # type: ignore[arg-type]
    return float(max(values) - min(values))


class SettleTracker:
    """Accumulates a setpoint's rounds and answers "may this setpoint stop?".

    Deliberately holds no clock and no store: the caller owns the floor and the
    ceiling, because those are time and this is evidence. Testable end-to-end by
    feeding it lists of :class:`RoundFit`.

    *criterion* selects which of the two sibling gates **routes** —
    :data:`SETTLE_CRITERION_DEVIATION` (the default, and today's behaviour
    unchanged), :data:`SETTLE_CRITERION_RATE`, or :data:`SETTLE_CRITERION_BOTH`,
    which routes on deviation while computing and reporting the rate. The last
    exists so a bench run can compare the two on identical windows before either
    is trusted; it is a shadow, and :attr:`last_rate` is where it lands.

    *board_minimum* selects the **policy** the T11.33 ruling made per-tracker —
    ``None`` to judge per well on the autonomous campaign path, an int to refuse
    a narrow board on the two tool paths, and unmentioned to keep
    *min_channels*. See :attr:`board_minimum`.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        tol_rel: float = DEFAULT_SETTLE_TOL_REL,
        n_rounds: int = DEFAULT_SETTLE_N_ROUNDS,
        min_channels: int = DEFAULT_SETTLE_MIN_CHANNELS,
        board_minimum: Any = _BOARD_MINIMUM_UNSET,
        r1_bound_ohms: float | None = None,
        rh_stability_pct: float | None = None,
        criterion: str = SETTLE_CRITERION_DEVIATION,
        rate_tol_per_hour: float | None = None,
        min_fit_points: int = DEFAULT_SETTLE_MIN_FIT_POINTS,
        settle_consensus_exclude: bool = True,
        policy: WellPolicy | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        #: The campaign/adopt path's per-well rules (:class:`WellPolicy`), handed
        #: to both criteria. ``None`` -- every tool path -- is today's rule.
        self.policy = policy
        self.tol_rel = float(tol_rel)
        self.n_rounds = max(2, int(n_rounds))
        self.min_channels = max(1, int(min_channels))
        #: The board-minimum **policy**, resolved once at construction so it is
        #: always an ``int | None`` and never the sentinel: an int refuses a
        #: window below it, ``None`` judges per well. A tracker built without
        #: mentioning it resolves to :attr:`min_channels`, which is what keeps
        #: the two tool paths — ``eis_validate_hold.py`` and
        #: ``workflows/equilibration.py``, the second of them a hardware-
        #: actuating hold executor — on today's behaviour with no edit of their
        #: own. Threaded into **both** criteria, because a tracker under
        #: ``"both"`` routes on deviation and reports the rate, and a policy
        #: applied to only one of them would make the shadow comparison a
        #: comparison of two different policies.
        self.board_minimum: int | None = _board_gate(min_channels, board_minimum)
        self.r1_bound_ohms = r1_bound_ohms
        #: Which criterion **routes**. Defaults to today's, so every existing
        #: construction keeps every existing verdict. Refused at construction
        #: rather than silently falling back, because the fallback would be the
        #: criterion the caller was trying to leave and the run would look
        #: exactly like a correct one.
        if str(criterion) not in SETTLE_CRITERIA:
            raise ValueError(
                f"criterion {criterion!r} is not one of {SETTLE_CRITERIA}")
        self.criterion = str(criterion)
        #: The rate tolerance in **ln-units per hour**, or ``None``. Required by
        #: the two branches that compute a rate and read by nothing else, so the
        #: default cannot change a deviation verdict.
        self.rate_tol_per_hour = (None if rate_tol_per_hour is None
                                  else float(rate_tol_per_hour))
        self.min_fit_points = max(SETTLE_MIN_FIT_POINTS, int(min_fit_points))
        #: Arms the physical consensus rule inside :func:`rate_check`, and with
        #: it the extra round on :attr:`rate_window_rounds`. Read by nothing
        #: under ``"deviation"``, so the default cannot change a deviation
        #: verdict; **on** under the two criteria that compute a rate, per the
        #: operator's 2026-09-14 ruling.
        self.settle_consensus_exclude = bool(settle_consensus_exclude)
        #: How far the room may move across the judged window and still count as
        #: still. ``None`` — the default — is the gate off, so every existing
        #: caller keeps today's verdicts exactly.
        self.rh_stability_pct = (None if rh_stability_pct is None
                                 else float(rh_stability_pct))
        self.rounds: list[list[RoundFit]] = []
        #: One per round, aligned with :attr:`rounds`. ``None`` = this round's RH
        #: was never observed, which is not the same as "was steady".
        self.rh_medians: list[float | None] = []
        #: Elapsed seconds at each round, aligned with :attr:`rounds` on exactly
        #: the :attr:`rh_medians` precedent. ``None`` = this round carried no
        #: clock, and a rate estimate over a window containing one refuses
        #: rather than assuming even spacing. A **duration**, never a target:
        #: the setpoint prohibition above applies to this axis unchanged.
        self.times_s: list[float | None] = []
        self.last: SettleCheck | None = None
        #: The rate verdict on the last judged window, under either criterion
        #: that computes one, and ``None`` under ``"deviation"``. Under
        #: ``"both"`` it is **reported and never routed on** — the pair
        #: :attr:`last` / :attr:`last_rate` is then the shadow comparison, the
        #: same window read two ways.
        self.last_rate: RateCheck | None = None
        #: Achieved spread of the **last** judged window, for the record. It is
        #: deliberately not the discriminator below: the binding window may have
        #: been an earlier one.
        self.rh_spread_pct: float | None = None
        #: Was the criterion ever evaluable at this setpoint? The difference
        #: between CEILING and NOT_EVALUABLE, and it must survive a later window
        #: that happened to lose a channel.
        self.ever_evaluable = False
        #: *"This phase would have certified but for the humidity."* Set at the
        #: one moment the RH clause is the **binding** constraint — σ said yes and
        #: RH overrode it — and never inferred from :attr:`rh_spread_pct`, which
        #: records the last window rather than the binding one. A window already
        #: failing on σ must leave it alone, or the discriminator degrades into
        #: "RH was imperfect at some point", which is true of nearly every phase.
        self.rh_blocked_settle = False
        #: The room could not be judged at all in a window that was otherwise
        #: evaluable. Same binding-constraint discipline as
        #: :attr:`rh_blocked_settle`: a window already short on channels says
        #: nothing about the RH channel's health.
        self.rh_unreadable = False

    def observe(
        self, fits: Sequence[RoundFit], *, rh_median_pct: float | None = None,
        t_s: float | None = None,
    ) -> SettleCheck | None:
        """Record one round; return the verdict on the trailing window, if any.

        *rh_median_pct* is this round's :func:`round_rh_median` and defaults to
        ``None`` so every pre-existing caller compiles unchanged. **The default
        is also the value that means "unreadable"**, which is why
        :func:`~softae.core.autonomous_wiring.drive_settle_phase` refuses at entry
        to run a configured tolerance with no supplier wired: a missing wire and a
        dead sensor are otherwise indistinguishable at the point of harm.

        *t_s* is elapsed seconds since the phase began — a duration and not a
        target — and follows the same convention: ``None`` records the absence,
        and :func:`rate_check` refuses a window containing one rather than
        guessing at the spacing. Nothing reads it under the deviation criterion,
        so every existing verdict is unchanged.

        Under :data:`SETTLE_CRITERION_RATE` the first verdict arrives later than
        it does under the default -- :attr:`rate_window_rounds` rather than
        :attr:`n_rounds` -- and ``None`` until then, which is the same "no window
        yet" every caller already handles.
        """
        self.rounds.append(list(fits))
        self.rh_medians.append(
            None if rh_median_pct is None else float(rh_median_pct))
        self.times_s.append(None if t_s is None else float(t_s))
        self.last = None
        self.last_rate = None
        if not self.enabled:
            return None
        if self.criterion != SETTLE_CRITERION_DEVIATION:
            self.last_rate = self._rate_verdict()
        if self.criterion == SETTLE_CRITERION_RATE:
            if self.last_rate is None:
                return None
            self.last = as_settle_check(self.last_rate)
        else:
            if len(self.rounds) < self.n_rounds:
                return None
            self.last = settle_check(
                self.rounds[-self.n_rounds:], tol_rel=self.tol_rel,
                min_channels=self.min_channels,
                board_minimum=self.board_minimum,
                r1_bound_ohms=self.r1_bound_ohms, policy=self.policy)
        self._apply_rh_clause(self.last)
        # After the clause, never before: a window the room made non-evaluable
        # must not be counted as evidence that the criterion was ever evaluable.
        self.ever_evaluable = self.ever_evaluable or self.last.evaluable
        return self.last

    @property
    def rate_window_rounds(self) -> int:
        """How many trailing rounds the **rate** criterion reads.

        Longer than the deviation criterion's window, and that difference is the
        point rather than an implementation detail. Three rounds is `df = 1` and
        `t(0.975, 1) = 12.706`, so a 3-round rate interval is ~6.5× wider than a
        reader assumes and :data:`RATE_UNDETECTABLE` becomes the universal
        verdict; :data:`DEFAULT_SETTLE_MIN_FIT_POINTS` is the length at which an
        interval is worth quoting, so it is also the window.

        It is what makes a *transient* fit excursion visible at all. On
        ``20260821T173111Z_eis_validate`` ch18 ran 13, 11, **164**, 90, 7 % — one
        bad fitted R₁ entering and leaving a trailing 3-round window, which the
        deviation criterion then certified as settled the moment the excursion
        aged out of it. Over six rounds the same excursion is a residual, and a
        residual is what the rate criterion refuses on.

        **A count, where the spec asks for a trailing span.** Selecting by span
        would need a duration knob that nothing on this rig derives, and over a
        uniformly paced hold the two windows are the same window; the achieved
        span is reported on every :class:`RateCheck` so a reader can see which
        one they got.

        **One longer while the consensus rule is armed, and that is a collision
        being paid for rather than a margin.** The shipped window is
        ``max(n_rounds, min_fit_points)`` = 6 and :func:`_channel_rate` refuses
        :data:`RATE_TOO_FEW_POINTS` below 6, so excluding one round would leave 5
        and turn every consensus exclusion into a channel going **non-evaluable**
        instead of quiet — the rule returning the safe answer, with nothing red.
        Operator ruling 2026-09-14: buy the exclusion in observation rather than
        in confidence. The survivors of an excluded channel then regress on 6
        points at `t(0.975, 4) = 2.776`, and an unexcluded channel is
        statistically unchanged on 7.
        """
        window = max(self.n_rounds, self.min_fit_points)
        return window + (SETTLE_CONSENSUS_MAX_EXCLUDED
                         if self.settle_consensus_exclude else 0)

    @property
    def judged_rounds(self) -> int:
        """Length of the window the **routing** criterion actually judged.

        One property rather than three copies of the same conditional, because
        the RH clause and both endorsements have to be measured over the same
        window the σ verdict was, or they answer a question about a window
        nobody was judging. Equal to :attr:`n_rounds` under ``"deviation"`` and
        under ``"both"``, where deviation routes.
        """
        return (self.rate_window_rounds
                if self.criterion == SETTLE_CRITERION_RATE else self.n_rounds)

    def _rate_verdict(self) -> RateCheck | None:
        """:func:`rate_check` over the trailing rate window, or ``None``.

        ``None`` before the window is full, and ``None`` — never a verdict — when
        no rate tolerance was configured: a gate given no tolerance has nothing
        to compare against, and inventing one would invent the answer.
        """
        if self.rate_tol_per_hour is None:
            return None
        window = self.rate_window_rounds
        if len(self.rounds) < window:
            return None
        return rate_check(
            self.rounds[-window:], self.times_s[-window:],
            tol_per_hour=self.rate_tol_per_hour, tol_rel=self.tol_rel,
            min_fit_points=self.min_fit_points,
            min_channels=self.min_channels, board_minimum=self.board_minimum,
            r1_bound_ohms=self.r1_bound_ohms,
            consensus_exclude=self.settle_consensus_exclude, policy=self.policy)

    def _apply_rh_clause(self, check: SettleCheck) -> None:
        """Was the room still across this window? Mutates *check* in place.

        A **stability** test, never a tracking test: no setpoint is read here or
        anywhere below it. Three outcomes, and the third is the one that is easy
        to get wrong —

        =========================  ==========================================
        window RH state            result
        =========================  ==========================================
        spread ≤ tolerance         unchanged; the environment held still
        spread > tolerance         ``settled=False``, reason gains ``rh_moved``
        any round's median missing ``evaluable=False``, ``settled=False``
        =========================  ==========================================

        A window already non-evaluable on σ is left entirely alone: the σ
        shortfall was checked first and owns the reason, and neither
        :attr:`rh_blocked_settle` nor :attr:`rh_unreadable` may be set off it.
        """
        if self.rh_stability_pct is None:
            return
        # The window the SIGMA verdict was taken over, which under the rate
        # criterion is longer than `n_rounds`. Judging the room over a shorter
        # window than the sample would leave part of the sample's window
        # unwatched, and "sigma flat under a moving room is not evidence" is a
        # statement about the same window or it is not a statement at all.
        # Identical to `n_rounds` under `deviation` and under `both`.
        judged = self.judged_rounds
        spread = rh_window_spread(self.rh_medians[-judged:])
        self.rh_spread_pct = spread
        if not check.evaluable:
            return
        if spread is None:
            self.rh_unreadable = True
            check.evaluable = False
            check.settled = False
            check.reason = (f"{EXCLUDED_RH_UNREADABLE}: no RH reading for at "
                            f"least one of the last {judged} round(s); "
                            f"the room was not observed, so it cannot be called "
                            f"still")
            return
        if spread > self.rh_stability_pct:
            if check.settled:
                self.rh_blocked_settle = True
            check.settled = False
            check.reason = (f"{check.reason}; {RH_MOVED}: RH spread "
                            f"{spread:.2f}%RH over the window exceeds "
                            f"{self.rh_stability_pct:.2f}%RH — σ flat under a "
                            f"moving room is not evidence")

    @property
    def settled(self) -> bool:
        return bool(self.enabled and self.last is not None and self.last.settled)

    @property
    def participating(self) -> list[int]:
        return list(self.last.participating) if self.last is not None else []

    def outcome(self, *, stopped_early: bool) -> str:
        """:data:`SETTLE_SETTLED` / ``CEILING`` / ``NOT_EVALUABLE`` / ``DISABLED``."""
        if not self.enabled:
            return SETTLE_DISABLED
        if stopped_early:
            return SETTLE_SETTLED
        return SETTLE_CEILING if self.ever_evaluable else SETTLE_NOT_EVALUABLE

    def endorsement(self) -> tuple[bool | None, str, float | None]:
        """Could the configured tolerance be met **at all**, on this run's own noise?

        One rule, :func:`endorse_tolerance`, applied to the noise floor this
        setpoint measured. A tolerance below the floor cannot be satisfied by any
        number of rounds, so the honest thing is to say it once and let the
        ceiling do its job rather than to widen the tolerance behind the operator.

        ``(None, …)`` when there is nothing to judge — never ``True``.
        """
        if not self.enabled or self.last is None or not self.last.participating:
            return None, "not evaluated: no participating channels", None
        floor = window_noise_floor(self.rounds[-self.judged_rounds:],
                                   self.last.participating)
        ok, why = endorse_tolerance(self.tol_rel, floor)
        return ok, why, floor

    def per_channel_endorsement(
        self,
    ) -> dict[int, tuple[bool | None, str, float | None]]:
        """The same question, asked of each cell instead of of the board.

        :meth:`endorsement` aggregates with the **median** and the criterion
        aggregates with the **max**; they point in opposite directions by design,
        so a board can be told its tolerance is achievable while one cell it can
        never satisfy holds it at the ceiling. That is not hypothetical — it is
        run ``20260820T183625Z_eis_validate``, where a channel at ~90 % scatter
        about a stable mean cost an hour and was never named.

        Returned per channel as :meth:`endorsement` returns it for the board,
        with the same discipline: ``None`` — never ``True`` — where the floor
        could not be measured, because "not checked" is not "checked and fine".
        """
        if not self.enabled or self.last is None or not self.last.participating:
            return {}
        floors = channel_noise_floors(self.rounds[-self.judged_rounds:],
                                      self.last.participating)
        judged: dict[int, tuple[bool | None, str, float | None]] = {}
        for channel, floor in floors.items():
            ok, why = endorse_tolerance(self.tol_rel, floor)
            judged[channel] = (None if floor is None else ok, why, floor)
        return judged


#: This round's fits, keyed the way :func:`load_sigma_series` keys the whole run —
#: on the stem of ``measurements.eis_file_path``, which the router derives from
#: the step name. Restricted to the run, because a step name repeats across runs.
_ROUND_FITS_SQL = """
SELECT m.channel, m.eis_file_path, f.sigma_S_per_cm, f.R1
FROM measurements m
LEFT JOIN fit_results f ON f.measurement_id = m.measurement_id
WHERE m.run_id = ?
ORDER BY m.measurement_id
"""


def load_round_fits(
    store: Any, run_id: str, step_names: dict[int, str],
) -> list[RoundFit]:
    """σ and R₁ for one round, read back mid-run so the series can decide to stop.

    Returns **one entry per requested channel**, always. A channel whose step did
    not complete, or whose fit produced no row, comes back as an all-``None``
    :class:`RoundFit` rather than being dropped — a shorter list would read to
    :func:`settle_check` as a smaller board rather than as missing evidence.
    """
    wanted = {f"{name}_ch{int(channel)}": int(channel)
              for channel, name in step_names.items()}
    found: dict[int, RoundFit] = {}
    for channel, path, sigma, r1 in store._conn.execute(
            _ROUND_FITS_SQL, (str(run_id),)).fetchall():
        stem = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
        if stem.endswith(".txt"):
            stem = stem[:-4]
        if stem not in wanted:
            continue
        found[int(channel)] = RoundFit(
            channel=int(channel),
            sigma=None if sigma is None else float(sigma),
            r1_ohms=None if r1 is None else float(r1))
    return [found.get(int(ch), RoundFit(channel=int(ch)))
            for ch in sorted(step_names)]
