"""One σ observation per spectrum: the number the engine stated, and what kind of claim it is.

The single reading of a :class:`~softae.analysis.eis.report.SpectrumReport` that the store
(``fit_results`` / ``doe_parameters``) and the campaign loop both key on, so the mapping
from ``SigmaReport`` to *value / lower bound / upper bound* exists exactly once
(``[e150]`` §3, with R3's amendments and R7's basis in
``docs/SubAgent docs/censored_tell_path_recommendations.md``).

=================================  ===============  ========================  ====================
Engine state                       ``kind``         ``reported``              admitted
=================================  ===============  ========================  ====================
``value``                          ``value``        ``value``                 unless withheld (†)
``bound`` / ``bound_unqualified``  ``upper_bound``  ``upper_bound``           route A only
``unavailable``, active route,     ``lower_bound``  ``regime_sigma_lower``    yes
finite ``regime_sigma_lower``
anything else                      ``None``         ``None``                  no
=================================  ===============  ========================  ====================

(†) withheld when the regime is B or U (except a taken regime-B route's film-arc value,
below), or when ``R_basis`` is not in :data:`VALUE_ADMITTED_BASES` — in **both** flag
states. Every row is also gated on ``report.ok``: a gate-rejected number is recorded,
never admitted, and its *classified* status is unaffected. A value that is not told says
why in :attr:`SigmaObservation.withheld` (:data:`WITHHELD_REASONS`).

**Admitted** means the number may become the campaign objective. An old-route upper bound
is recorded but never admitted: on regime-A films the legacy loss ceiling sits 0.5–3.5
decades below the film's σ, so it is a statement about the instrument, not the sample.

**A value from regime B or U is never admitted** (operator ruling 2026-10-02, enforcing
the 09-30 Q5 ruling): a regime-B spectrum carries two features, and today's single-arc fit
picks one of them — on rung 3c, twins whose series resistance and double-layer capacitance
agree within 0.08 dec were told σ 0.74 dec apart. Its value, and an unrecognised-shape
U's, is recorded but not told until a two-feature analysis exists; the spectrum still
counts as measured, so it never parks a run (:data:`VALUE_WITHHELD_REGIMES`).

**A value is told only on an allowlisted basis** (operator ruling 2026-11-17, Q2 of
``trust_wave_spec.md`` §6): ``sum`` and ``sum_unqualified`` are ``R_series + R_bulk``,
reported when the split is degenerate, so the series element sits inside the resistance
the σ divides by. Such a value — on rung 3c, regime C, the only values HEAD would have
told — is recorded and withheld, never demoted to a lower bound; it stays classified, so
it counts as measured. An allowlist rather than a denylist: a new or unknown basis token
is withheld until someone files it, the fail-safe side (as for :data:`U_BAD_DATA_REASONS`).

**The regime-B route (slice 2, ``[eis] regime_b``) is that two-feature analysis**, and its
outcomes map onto the rows above without a new row (spec §3.4): a film-arc *value*
(``R_basis`` ``regime_b_film_arc`` on a taken route) is admitted — the one B value that
is; a *lower bound* (``regime_b_arc_lower``) is an admitted censored ``lower_bound`` like
route A's foot; a *no-arc upper bound* (``regime_b_no_arc``) is recorded and never
admitted (Q5, :data:`ROUTE_A_BOUND_BASES`); *unavailable* leaves today's report, whose B
value stays withheld. With ``regime_b`` off the engine produces none of these, so nothing
here moves.

**Flag off rolls back the routes and bound admission, never the withholding** (operator
ruling 2026-11-17, Q3 option B, partly reversing the 2026-10-01 "clean rollback"). The
report's ``sigma.regime_aware`` is the flag state ``analyze_spectrum`` stamped. With it
``False`` (flag off, or any report that never passed the stamp) no bound is admitted and
nothing is classified — the pre-``5234d37`` rule — **except** that a value is withheld
exactly as with the flag on (B, U of either family, or a basis off the allowlist), and a
withheld value keeps its classification, so B, shape-U and C-``sum`` reads still count as
measured and bad-data U still counts toward a park. A told value is the pre-``5234d37``
rule's: ``report.ok``, finite, > 0. ``regime_active`` cannot gate any of this: it marks
only a taken regime route, and an untaken one's report is otherwise identical in both
flag states. The stored kind, number and basis are unchanged by the flag.

**Regime U splits by its reason** (operator ruling 2026-10-01, narrowing arming review F3):

=====================  ==================================  ================  ==============
U family               ``regime_reason``                   value admitted    classified
=====================  ==================================  ================  ==============
bad data               ``incoherent``,                     no                no
                       ``too_many_nonphysical``,
                       ``too_few_points``,
                       ``a_too_many_nonphysical``,
                       ``phase_incoherent``, *any other*
unrecognised shape     ``non_monotone``,                   no                yes
                       ``floor_phase_ambiguous``,
                       ``no_cpe_drop``
=====================  ==================================  ================  ==============

*Bad data* means the spectrum itself is not a measurement (an unclosed reference electrode,
a jagged phase trace — Q5): a number today's route still extracts from it is recorded and
never told, and the read counts toward a park. *Unrecognised shape* means the data are
coherent but fit none of A/B/C: treated exactly like B, so any number is a measured,
untold read. ``""`` (the classifier did not run: legacy engine, early return) is not U
and keeps the value admitted.

**Classified** is independent of admission: a spectrum labelled A, B, C or
unrecognised-shape U was acquired and screened, which is what the park counter means by
*measured* (R1), whether or not its σ is admissible.

**A taken route keeps the statement it displaced** (``regime_b_keep_legacy_spec.md``
§2.2; operator Q1 covers route A too). When ``report.sigma.unrouted`` is set,
:attr:`SigmaObservation.unrouted` is that report read through the same mapping — its
:data:`UNROUTED_OBSERVATION_FIELDS` — plus its :data:`UNROUTED_REPORT_FIELDS`, as an
ordered, hashable record. The label, reason, classification and flag stamp are the
routed observation's and are not repeated. ``None`` whenever no route replaced the report.
Its ``admitted`` is the displaced statement read under **today's** rules, the basis
allowlist included — what it would be told as now, not what it was told as when the
mapping was older; its withholding reason is not carried (it follows from the record's
regime, ``R_basis`` and ``admitted``).

No I/O and no config reads (a warning is logged on an unreadable report); never raises.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import structlog

from softae.analysis.eis.regime import A, B, C, U
from softae.analysis.eis.report import (
    REGIME_A_FIT_RB,
    REGIME_A_FOOT_LOWER,
    REGIME_A_PASSIVE,
    REGIME_B_ARC_LOWER,
    REGIME_B_FILM_ARC,
)

logger = structlog.get_logger(__name__)

VALUE = "value"
LOWER_BOUND = "lower_bound"
UPPER_BOUND = "upper_bound"
KINDS = (VALUE, LOWER_BOUND, UPPER_BOUND)

#: Regime labels that are always *acquired, screened and classified*. ``U`` is classified
#: only for an unrecognised-shape reason (:data:`U_SHAPE_REASONS`); ``""`` means the
#: classifier did not run, which is never a classification.
CLASSIFIED_REGIMES = (A, B, C)
#: ``regime_reason`` tokens of a U whose data are coherent but whose shape is none of
#: A/B/C — measured, treated like B/C. Retyped from ``regime.classify_regime``, which has
#: no constants for its reasons; ``tests/test_eis_observation.py`` pins both families
#: against that source so a new token cannot slip in unfiled.
U_SHAPE_REASONS = ("non_monotone", "floor_phase_ambiguous", "no_cpe_drop")
#: ``regime_reason`` tokens of a U whose data are not a measurement. Documentation and
#: test anchor only: the code never consults it, because **any U reason outside
#: :data:`U_SHAPE_REASONS` -- these, or a new/unknown token -- is bad data.** Fail safe: an
#: unfiled reason must cost a park, never tell a number from an unscreened spectrum.
U_BAD_DATA_REASONS = ("incoherent", "too_many_nonphysical", "too_few_points",
                      "a_too_many_nonphysical", "phase_incoherent")
#: Upper-bound bases the regime-A route produces. Only these may be admitted. Regime B's
#: no-arc ceiling (``regime_b_no_arc``) is deliberately absent: it is model-conditional,
#: recorded and never admitted until the shadow review rules (slice 2 Q5).
ROUTE_A_BOUND_BASES = (REGIME_A_PASSIVE,)
#: Lower-bound bases a taken regime route states, each in its own spelling. A lower bound
#: carrying none of them reads ``""`` (unmeasured), never borrows route A's (§3.1(a)) —
#: except on an A spectrum, where route A's foot is the only lower bound there is.
LOWER_BOUND_BASES = (REGIME_A_FOOT_LOWER, REGIME_B_ARC_LOWER)
#: Regimes whose ``value`` is recorded but never admitted under the regime rules
#: (ruling 2026-10-02). U covers both families: bad data was already refused (F3), and
#: an unrecognised shape now is too. A, C and ``""`` keep the value admitted.
VALUE_WITHHELD_REGIMES = (B, U)
#: ``R_basis`` tokens on which a value may be told (ruling 2026-11-17, Q2): the fit's
#: R_bulk alone, route A's R_b, route B's film-arc R_f — each excludes the series
#: element. Everything else (``sum``, ``sum_unqualified``, an unknown token) is withheld.
VALUE_ADMITTED_BASES = ("split_bulk", REGIME_A_FIT_RB, REGIME_B_FILM_ARC)
#: :attr:`SigmaObservation.withheld` — why a stated value is not told, first match wins:
#: its regime (:data:`VALUE_WITHHELD_REGIMES`), its basis (:data:`VALUE_ADMITTED_BASES`),
#: or the gates (``report.ok`` false). ``""`` on a told value and on every non-value.
WITHHELD_REGIME = "withheld_regime"
WITHHELD_BASIS = "withheld_basis"
WITHHELD_GATES = "withheld_gates"
WITHHELD_REASONS = (WITHHELD_REGIME, WITHHELD_BASIS, WITHHELD_GATES)
#: What the unrouted record keeps, in order: the displaced statement as an observation
#: (these fields of :func:`_observe` on ``sigma.unrouted``), then the report fields behind
#: it — persisted for a campaign spectrum nowhere else (spec §2.2, operator Q2).
UNROUTED_OBSERVATION_FIELDS = ("kind", "reported", "lower", "basis", "R_film_ohm",
                               "R_film_basis", "admitted")
UNROUTED_REPORT_FIELDS = ("mode", "value", "upper_bound", "upper_bound_f_hz",
                          "upper_bound_basis", "R_reported_ohm", "R_reported_se_ohm",
                          "R_basis", "rho", "cross_check_pct", "fit_implied_sigma",
                          "rel_uncertainty", "provisional")

__all__ = ["VALUE", "LOWER_BOUND", "UPPER_BOUND", "KINDS", "CLASSIFIED_REGIMES",
           "U_SHAPE_REASONS", "U_BAD_DATA_REASONS", "VALUE_WITHHELD_REGIMES",
           "VALUE_ADMITTED_BASES", "WITHHELD_REGIME", "WITHHELD_BASIS", "WITHHELD_GATES",
           "WITHHELD_REASONS", "UNROUTED_OBSERVATION_FIELDS", "UNROUTED_REPORT_FIELDS",
           "SigmaObservation", "is_classified", "sigma_observation", "unmeasured"]


@dataclass(frozen=True)
class SigmaObservation:
    """What one spectrum says about σ, in the store's and the optimizer's vocabulary."""

    kind: str | None        # one of KINDS; None = nothing stateable
    reported: float | None  # the σ (S/cm) the engine stated: the value, or the bound
    lower: float | None     # interval's other side when kind == UPPER_BOUND (K/R_foot)
    regime: str             # classifier label (A/B/C/U); "" if the classifier did not run
    #: Where :attr:`reported` came from: ``R_basis`` for a value, ``upper_bound_basis``
    #: for an upper bound (the ceiling's source, e.g. ``loss_at_numerator`` or
    #: ``regime_a_passive``), ``regime_a_foot_lower`` for a lower bound.
    basis: str
    R_film_ohm: float | None
    admitted: bool          # may become the campaign objective
    classified: bool        # see :func:`is_classified`
    #: The basis of :attr:`R_film_ohm` itself (``SigmaReport.R_basis``). Differs from
    #: :attr:`basis` on an old-route upper bound, where the reported number is a loss
    #: ceiling and the resistance is the fit's — pairing them would name the wrong source.
    R_film_basis: str = ""
    #: The classifier's reason (``SigmaReport.regime_reason``); what splits regime U.
    regime_reason: str = ""
    #: The report's ``SigmaReport.regime_aware``: whether the regime rules above decided
    #: :attr:`admitted` and :attr:`classified`. Carried so a caller rebuilding an
    #: observation (the replicate merge) can pass it on to :func:`unmeasured`.
    regime_aware: bool = True
    #: The statement a taken regime route displaced, as ``((field, value), ...)`` over
    #: :data:`UNROUTED_OBSERVATION_FIELDS` + :data:`UNROUTED_REPORT_FIELDS`; ``None`` when
    #: no route replaced the report. A record only: nothing here decides on it.
    unrouted: tuple[tuple[str, Any], ...] | None = None
    #: Why a stated value is not told: one of :data:`WITHHELD_REASONS`, or ``""`` (told,
    #: or not a value). In memory and on the ``result_untold`` event only: it is not one
    #: of ``DataStore.DOE_OBSERVATION_FIELDS``, so ``observation_json`` does not carry it.
    withheld: str = ""

    @property
    def counts_as_measured(self) -> bool:
        """R1: the park counter's *measured* — an admitted number, or a classified spectrum."""
        return (self.admitted and self.kind is not None) or self.classified


def is_classified(regime: str, reason: str = "") -> bool:
    """R1's *measured*: A, B, C, or a U whose reason is an unrecognised shape."""
    return regime in CLASSIFIED_REGIMES or (regime == U and reason in U_SHAPE_REASONS)


def unmeasured(regime: str = "", reason: str = "", *,
               regime_aware: bool) -> SigmaObservation:
    """Nothing stateable — for acquisition failures and unreadable reports.

    A ``"U"`` with no *reason* is bad data (unclassified), by the fail-safe rule above.
    With *regime_aware* ``False`` nothing is classified (the flag-off rollback).
    """
    return SigmaObservation(kind=None, reported=None, lower=None, regime=regime, basis="",
                            R_film_ohm=None, admitted=False,
                            classified=regime_aware and is_classified(regime, reason),
                            regime_reason=reason, regime_aware=regime_aware)


def _positive(x: Any) -> float | None:
    """``float(x)`` when finite and > 0, else ``None``."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _label(report: Any, field: str) -> str:
    try:
        label = getattr(report.sigma, field)
    except Exception:  # noqa: BLE001 - never raises, by contract
        return ""
    return label if isinstance(label, str) else ""


def _regime_aware(report: Any) -> bool:
    """The stamped flag state; anything but a literal ``True`` is the pre-regime rule."""
    try:
        return getattr(report.sigma, "regime_aware", False) is True
    except Exception:  # noqa: BLE001 - never raises, by contract
        return False


def sigma_observation(report: Any) -> SigmaObservation:
    """Map a ``SpectrumReport`` to its :class:`SigmaObservation`. Never raises."""
    regime, reason = _label(report, "regime"), _label(report, "regime_reason")
    aware = _regime_aware(report)
    try:
        ok = bool(report.ok)
        obs = _observe(report.sigma, ok, regime, reason, aware)
    except Exception:  # noqa: BLE001 - a malformed report is unmeasured, not a crash
        logger.warning("sigma_observation_unreadable", regime=regime, reason=reason,
                       regime_aware=aware, exc_info=True)
        # A crash is never a measurement, whatever the label (ruling 2026-10-01); the
        # labels stay as a record.
        return replace(unmeasured(regime, reason, regime_aware=aware), classified=False)
    record = _unrouted_record(report.sigma, ok, regime, reason, aware)
    return obs if record is None else replace(obs, unrouted=record)


def _unrouted_record(s: Any, ok: bool, regime: str, reason: str,
                     aware: bool) -> tuple[tuple[str, Any], ...] | None:
    """``s.unrouted`` as :attr:`SigmaObservation.unrouted`; ``None`` if absent or unreadable.

    Never raises: the routed observation stands whatever happens here.
    """
    unrouted = getattr(s, "unrouted", None)
    if unrouted is None:
        return None
    try:
        obs = _observe(unrouted, ok, regime, reason, aware)
        return (tuple((f, getattr(obs, f)) for f in UNROUTED_OBSERVATION_FIELDS)
                + tuple((f, getattr(unrouted, f)) for f in UNROUTED_REPORT_FIELDS))
    except Exception:  # noqa: BLE001 - the record is never worth the routed observation
        logger.warning("sigma_observation_unrouted_unreadable", regime=regime,
                       reason=reason, exc_info=True)
        return None


def _lower_basis(s: Any, regime: str) -> str:
    """The basis a lower bound states: its route's own token, never another route's."""
    stated = s.R_basis if isinstance(s.R_basis, str) else ""
    if stated in LOWER_BOUND_BASES:
        return stated
    return REGIME_A_FOOT_LOWER if regime == A else ""


def _value_withheld(s: Any, regime: str, active: bool) -> str:
    """The withholding rule for a stated value, in both flag states; ``""`` = may be told.

    B and U never tell (F3; ruling 2026-10-02) except a taken regime-B route's film-arc
    value (slice 2 §3.4), keyed on the basis token plus active, never on the label; and
    no value tells off the basis allowlist (ruling 2026-11-17, Q2).
    """
    basis = s.R_basis if isinstance(s.R_basis, str) else ""
    if regime in VALUE_WITHHELD_REGIMES and not (active and basis == REGIME_B_FILM_ARC):
        return WITHHELD_REGIME
    return "" if basis in VALUE_ADMITTED_BASES else WITHHELD_BASIS


def _observe(s: Any, ok: bool, regime: str, reason: str, aware: bool) -> SigmaObservation:
    active = bool(s.regime_active)    # what is STATED; the flag gates only admission
    classified = aware and is_classified(regime, reason)
    R_film = _positive(s.R_reported_ohm)
    withheld = ""
    if s.mode == "value":
        kind, reported, lower, basis = VALUE, _positive(s.value), None, s.R_basis
        withheld = _value_withheld(s, regime, active)
        admitted = not withheld
        # Q3 option B: withholding does not wait on the flag, so neither can the
        # classification that keeps a withheld read measured (no park).
        classified = classified or (bool(withheld) and is_classified(regime, reason))
        withheld = withheld or ("" if ok else WITHHELD_GATES)
    elif s.mode in ("bound", "bound_unqualified"):
        kind, reported, basis = UPPER_BOUND, _positive(s.upper_bound), s.upper_bound_basis
        lower = _positive(s.regime_sigma_lower) if active else None
        admitted = aware and active and basis in ROUTE_A_BOUND_BASES
    elif s.mode == "unavailable" and active and _positive(s.regime_sigma_lower) is not None:
        kind, reported, lower = LOWER_BOUND, _positive(s.regime_sigma_lower), None
        basis, R_film = _lower_basis(s, regime), _positive(s.regime_R_foot_ohm)
        admitted = aware
    else:
        return unmeasured(regime, reason, regime_aware=aware)
    if reported is None:
        return unmeasured(regime, reason, regime_aware=aware)
    return SigmaObservation(
        kind=kind, reported=reported, lower=lower, regime=regime, basis=str(basis),
        R_film_ohm=R_film, admitted=admitted and ok, classified=classified,
        R_film_basis=(basis if kind == LOWER_BOUND else str(s.R_basis)),
        regime_reason=reason, regime_aware=aware, withheld=withheld,
    )
