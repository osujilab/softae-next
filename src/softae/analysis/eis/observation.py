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
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import structlog

from softae.analysis.eis.regime import A, B, C, U
from softae.analysis.eis.report import (
    CALIBRATION_STATES,
    HEADROOM_REGIME_A_PLATEAU,
    HEADROOM_REGIME_B,
    HEADROOM_SWEEP,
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
#: The floor group of :func:`bound_provenance`, off ``report.headroom``: which floor the
#: label was judged against. ``floor_source`` first: it discriminates the rest.
FLOOR_PROVENANCE_FIELDS = ("floor_source", "floor_z_lookup_ohm", "tand_floor",
                           "phase_noise_at_ohm", "floor_row_ids", "floor_class_provisional")
#: The ceiling group, off ``report.sigma``: the ceiling a bound states or why it states none.
CEILING_PROVENANCE_FIELDS = ("ceiling_basis", "ceiling_f_hz", "ceiling_eps_deg",
                             "ceiling_reason")
#: The sigma-borne part of the admission group (``eis_value_admission_wave_spec.md``
#: §12): the record-only conductance test and whether the spectrum was judged at all.
ADMISSION_FIELDS = ("conductance_check", "conductance_reason", "conductance_ratio",
                    "conductance_g_lo_S", "conductance_f_hz", "judgement",
                    "judgement_reason")
#: The admission group, in ``fit_results`` column order (§5.3): :data:`ADMISSION_FIELDS`
#: off ``report.sigma``; ``floor_z_lookup_basis`` and ``floor_class_state`` off
#: ``report.headroom`` (``HeadroomDecision.z_lookup_basis`` / ``.floor_class_state``);
#: ``phase_floor_statistic`` off ``report.envelope``, the statistic it published.
ADMISSION_PROVENANCE_FIELDS = (*ADMISSION_FIELDS, "floor_z_lookup_basis",
                               "phase_floor_statistic", "floor_class_state")
#: What :func:`bound_provenance` reads off a report, in order: the floor group, the
#: ceiling group (``floor_provenance_persist_spec.md`` §3.2), then the admission group
#: (``eis_value_admission_wave_spec.md`` §5.3). The same names are ``fit_results``
#: columns and the keys of ``observation_json``'s ``bound_provenance`` record. Built from
#: the named groups, never sliced back into them: a field appended here must say which
#: group it belongs to.
BOUND_PROVENANCE_FIELDS = (FLOOR_PROVENANCE_FIELDS + CEILING_PROVENANCE_FIELDS
                           + ADMISSION_PROVENANCE_FIELDS)
#: The fields each independently-read part of a report supplies — by the object they
#: come off, so one unreadable object costs one part. Together they are
#: :data:`BOUND_PROVENANCE_FIELDS` exactly (pinned in ``test_eis_observation.py``).
_LOOKUP_FIELDS = ("floor_z_lookup_basis", "floor_class_state")
_HEADROOM_PART = FLOOR_PROVENANCE_FIELDS + _LOOKUP_FIELDS
_SIGMA_PART = CEILING_PROVENANCE_FIELDS + ADMISSION_FIELDS
_ENVELOPE_PART = ("phase_floor_statistic",)
#: The pair of fields whose ``''`` means *checked, nothing to say*; ``None`` = not checked.
_REASON_OF = {"conductance_check": "conductance_reason", "judgement": "judgement_reason"}
#: ``HeadroomDecision.floor_class_state`` values under which no class comparison was made,
#: so ``floor_class_provisional`` is not recorded rather than ``False`` (§5.2; §3.1(a)).
FLOOR_CLASS_UNCHECKED_STATES = ("unresolved", "no_coverage")
#: ``floor_source`` of a report that was read and no floor decided it: no deciding
#: decision (legacy engine, reject path), or one holding no floor number (the gated
#: engine with no cell, ``mode='unavailable'``). Distinct from ``None``/NULL, which
#: means *not recorded*.
FLOOR_SOURCE_NONE = "none"
#: ``floor_source`` of a report carrying a decision whose source it does not name
#: (``headroom_source`` absent, ``""`` or an unknown token — a hand-built or
#: ``provenance=`` object). Never presumed to be the sweep's: nothing guarantees it.
FLOOR_SOURCE_UNLABELLED = "unlabelled"
#: Every value :func:`bound_provenance` gives ``floor_source``, listed once. The first two
#: name the decision whose floor the other floor fields carry — at least its lookup
#: ``|Z|``, the floor itself NULL when none applied there (past the ladder);
#: ``regime_b`` and ``none`` carry no floor (a taken B route's label read none; no
#: decision was made, or the one carried holds no floor number);
#: ``unlabelled`` carries a floor of unknown origin. ``None`` (NULL) is *not recorded*
#: — no report, or one that could not be read — and ``""`` is never written.
FLOOR_SOURCES = (HEADROOM_SWEEP, HEADROOM_REGIME_A_PLATEAU, HEADROOM_REGIME_B,
                 FLOOR_SOURCE_NONE, FLOOR_SOURCE_UNLABELLED)
_DECISION_SOURCES = (HEADROOM_SWEEP, HEADROOM_REGIME_A_PLATEAU)
_FLOOR_KEYS = tuple(f for f in _HEADROOM_PART if f != "floor_source")
#: What :func:`calibration_identity` reads off a report: the calibration in force, as
#: ``fit_results`` columns of the same names. ``calibration_state`` takes only
#: :data:`~softae.analysis.eis.report.CALIBRATION_STATES` and discriminates the other two.
CALIBRATION_IDENTITY_FIELDS = ("calibration_state", "calibration_hash",
                               "calibration_stale_reason")
#: :attr:`SigmaObservation.basis` of the told mean of two or more replicate values
#: (:func:`replicate_mean`): a statement about the trial, not one spectrum's basis.
REPLICATE_MEAN = "replicate_mean"

__all__ = ["VALUE", "LOWER_BOUND", "UPPER_BOUND", "KINDS", "CLASSIFIED_REGIMES",
           "U_SHAPE_REASONS", "U_BAD_DATA_REASONS", "VALUE_WITHHELD_REGIMES",
           "VALUE_ADMITTED_BASES", "WITHHELD_REGIME", "WITHHELD_BASIS", "WITHHELD_GATES",
           "WITHHELD_REASONS", "UNROUTED_OBSERVATION_FIELDS", "UNROUTED_REPORT_FIELDS",
           "FLOOR_PROVENANCE_FIELDS", "CEILING_PROVENANCE_FIELDS",
           "BOUND_PROVENANCE_FIELDS", "ADMISSION_FIELDS", "ADMISSION_PROVENANCE_FIELDS",
           "FLOOR_CLASS_UNCHECKED_STATES", "FLOOR_SOURCE_NONE", "FLOOR_SOURCE_UNLABELLED",
           "FLOOR_SOURCES", "CALIBRATION_IDENTITY_FIELDS", "REPLICATE_MEAN",
           "SigmaObservation", "bound_provenance", "calibration_identity",
           "calibration_json", "is_classified", "merge_calibrations", "replicate_mean",
           "sigma_observation", "unmeasured"]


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
    #: :func:`bound_provenance` of the report, as ``((field, value), ...)`` over
    #: :data:`BOUND_PROVENANCE_FIELDS`; attached by :func:`sigma_observation` on every
    #: return, a kind-``None`` one included, so a bound with no ceiling still records
    #: why. ``None`` = not read (built by :func:`unmeasured` alone, or unreadable).
    provenance: tuple[tuple[str, Any], ...] | None = field(default=None, compare=False)
    #: The calibration the report was analysed under, as ``((field, value), ...)`` over
    #: :data:`CALIBRATION_IDENTITY_FIELDS` — three ``None`` when the report states none;
    #: ``None`` = not read. A replicate merge whose members disagree holds one such
    #: record (or ``None``) per member instead (:func:`merge_calibrations`).
    calibration: tuple[Any, ...] | None = field(default=None, compare=False)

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
    """Map a ``SpectrumReport`` to its :class:`SigmaObservation`. Never raises.

    Every return carries :attr:`SigmaObservation.provenance` and
    :attr:`~SigmaObservation.calibration`, the kind-``None`` ones too: a ceiling-less
    bound states nothing and is exactly the row that most needs to say why.
    """
    prov = bound_provenance(report)
    record = None if prov is None else tuple(prov.items())
    return replace(_sigma_observation(report), provenance=record,
                   calibration=_calibration_record(report))


def _sigma_observation(report: Any) -> SigmaObservation:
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


def _finite(x: Any) -> float | None:
    """``float(x)`` when finite, else ``None`` — a NaN never leaks into a record."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _text(x: Any) -> str | None:
    return x if isinstance(x, str) else None


def _row_ids(ids: Any) -> tuple[int, ...] | None:
    """``None`` = no floor was looked up; ``()`` = the legacy single anchor (T11.43)."""
    if ids is None:
        return None
    try:
        return tuple(int(i) for i in ids)
    except (TypeError, ValueError):
        return None


def _flag(x: Any) -> bool | None:
    return bool(x) if isinstance(x, (bool, int)) and x in (0, 1) else None


def _floor_fields(report: Any) -> dict[str, Any]:
    """Which floor the label was judged against, off ``report.headroom``.

    ``floor_source`` is always one of :data:`FLOOR_SOURCES` — never ``None`` once a
    report is read, since it is what tells a recorded row from an unrecorded one.

    A decision holding **no floor number** — no lookup impedance, no floor, no anchor,
    no row ids (``decide_report_mode`` with no cell: ``mode='unavailable'``) — is
    :data:`FLOOR_SOURCE_NONE` whatever source it rides under: naming a source beside
    empty floor columns would spell "looked up, none applied" for "never looked up".
    The past-ladder exit keeps its source: its lookup impedance is a floor number.

    The decision's ``z_lookup_basis`` and ``floor_class_state`` ride with the floor
    numbers and are ``None`` wherever those are: no lookup was made to describe.
    """
    h = getattr(report, "headroom", None)
    source = getattr(report, "headroom_source", None)
    if h is None:
        no_floor = HEADROOM_REGIME_B if source == HEADROOM_REGIME_B else FLOOR_SOURCE_NONE
        return {"floor_source": no_floor, **dict.fromkeys(_FLOOR_KEYS)}
    numbers = {
        "floor_z_lookup_ohm": _finite(getattr(h, "z_lookup_ohm", None)),
        "tand_floor": _finite(getattr(h, "floor_tand", None)),
        "phase_noise_at_ohm": _finite(getattr(h, "floor_z_anchor_ohm", None)),
        "floor_row_ids": _row_ids(getattr(h, "floor_row_ids", None)),
    }
    if all(v is None for v in numbers.values()):
        return {"floor_source": FLOOR_SOURCE_NONE, **dict.fromkeys(_FLOOR_KEYS)}
    state = _token(getattr(h, "floor_class_state", None))
    return {
        "floor_source": source if source in _DECISION_SOURCES else FLOOR_SOURCE_UNLABELLED,
        **numbers,
        "floor_class_provisional": (
            None if state in FLOOR_CLASS_UNCHECKED_STATES
            else _flag(getattr(h, "floor_class_provisional", None))),
        "floor_z_lookup_basis": _token(getattr(h, "z_lookup_basis", None)),
        "floor_class_state": state,
    }


def _ceiling_fields(s: Any) -> dict[str, Any]:
    """The ceiling a bound states, or why it states none. ``""`` = not a bound."""
    if getattr(s, "mode", None) not in ("bound", "bound_unqualified"):
        return {"ceiling_basis": "", "ceiling_f_hz": None, "ceiling_eps_deg": None,
                "ceiling_reason": ""}
    return {
        "ceiling_basis": _text(getattr(s, "upper_bound_basis", None)),
        "ceiling_f_hz": _finite(getattr(s, "upper_bound_f_hz", None)),
        "ceiling_eps_deg": _finite(getattr(s, "upper_bound_eps_deg", None)),
        "ceiling_reason": _text(getattr(s, "upper_bound_reason", None)),
    }


def _token(x: Any) -> str | None:
    """A non-empty ``str``, else ``None``: ``""`` and a missing field are *not recorded*."""
    return x if isinstance(x, str) and x else None


def _admission_fields(s: Any) -> dict[str, Any]:
    """:data:`ADMISSION_FIELDS` off a ``SigmaReport``, each by ``getattr`` with a default.

    A reason is ``""`` beside a recorded check that had nothing to say, and ``None``
    beside an unrecorded check — never a reason for a check that is not there (§12).
    """
    out: dict[str, Any] = {
        "conductance_check": _token(getattr(s, "conductance_check", None)),
        "conductance_ratio": _finite(getattr(s, "conductance_ratio", None)),
        "conductance_g_lo_S": _finite(getattr(s, "conductance_g_lo_S", None)),
        "conductance_f_hz": _finite(getattr(s, "conductance_f_hz", None)),
        "judgement": _token(getattr(s, "judgement", None)),
    }
    for check, reason in _REASON_OF.items():
        text = getattr(s, reason, None)
        out[reason] = None if out[check] is None else (text if isinstance(text, str) else "")
    return out


def _sigma_fields(report: Any) -> dict[str, Any]:
    """The ceiling and admission fields of ``report.sigma``; all ``None`` (*not
    recorded*) without one.

    No ``sigma`` is a report shape, not an error: a ``provenance=`` object may carry the
    floor alone. Its ceiling is unknown, which is ``None`` — not ``""`` ("not a bound").
    """
    sigma = getattr(report, "sigma", None)
    if sigma is None:
        return dict.fromkeys(_SIGMA_PART)
    return {**_ceiling_fields(sigma), **_admission_fields(sigma)}


def _envelope_fields(report: Any) -> dict[str, Any]:
    """The statistic the envelope **published** — ``raw`` when ``stray_corrected`` was
    asked for and the asset lacks it — so it never names a correction that did not run.
    ``None`` with no envelope (the legacy engine)."""
    env = getattr(report, "envelope", None)
    return {"phase_floor_statistic": _token(getattr(env, "phase_floor_statistic", None))}


def _read_part(read: Any, report: Any, fields: tuple[str, ...]) -> dict[str, Any] | None:
    """``read(report)``, or ``None`` after a warning when it raises."""
    try:
        return read(report)
    except Exception:  # noqa: BLE001 - never raises, by contract
        logger.warning("bound_provenance_unreadable", part=fields[0], exc_info=True)
        return None


#: Each part :func:`bound_provenance` reads, with the fields it supplies.
_PARTS = ((_floor_fields, _HEADROOM_PART), (_sigma_fields, _SIGMA_PART),
          (_envelope_fields, _ENVELOPE_PART))


def bound_provenance(report: Any) -> dict[str, Any] | None:
    """The floor, ceiling and admission provenance of one report, keyed by
    :data:`BOUND_PROVENANCE_FIELDS` in that order. Never raises.

    Three parts are read independently, one per object they come off: the floor and its
    lookup basis and class state (``report.headroom`` / ``headroom_source``), the ceiling
    and the admission fields (``report.sigma``), and the statistic in force
    (``report.envelope``). A part that is missing or cannot be read costs its own fields
    only — ``None`` each, *not recorded* — never another part's. ``None`` overall only
    when *every* part is unreadable, or for no report. Every admission field is read by
    ``getattr`` with a default, so a report predating them reads ``None`` for each.

    One reading for ``fit_results`` and ``observation_json`` alike, as
    :func:`sigma_observation` is for the stated σ. No ceiling row ids are kept: on a
    ``loss_at_numerator`` ceiling they *are* ``floor_row_ids`` (the same tuple, passed
    through ``sigma_loss_ceiling``), and every other basis used no ε.
    """
    if report is None:
        return None
    parts = [(_read_part(read, report, fields), fields) for read, fields in _PARTS]
    if all(part is None for part, _ in parts):
        return None
    read = {}
    for part, fields in parts:
        read.update(part if part is not None else dict.fromkeys(fields))
    return {name: read.get(name) for name in BOUND_PROVENANCE_FIELDS}


def calibration_identity(report: Any) -> dict[str, Any]:
    """The calibration a report was analysed under, keyed by
    :data:`CALIBRATION_IDENTITY_FIELDS`. Never raises.

    All ``None`` — *not recorded* — unless ``calibration_state`` is one of
    :data:`~softae.analysis.eis.report.CALIBRATION_STATES`. The state is what gives the
    hash and the reason their meaning, so without it they are not stored either: a
    hand-built report's ``""`` pair would otherwise read as a fresh calibration applied.
    """
    read = _read_part(_calibration_fields, report, CALIBRATION_IDENTITY_FIELDS)
    return read if read is not None else dict.fromkeys(CALIBRATION_IDENTITY_FIELDS)


def _calibration_fields(report: Any) -> dict[str, Any]:
    state = getattr(report, "calibration_state", None)
    if state not in CALIBRATION_STATES:
        return dict.fromkeys(CALIBRATION_IDENTITY_FIELDS)
    return {"calibration_state": state,
            "calibration_hash": _text(getattr(report, "calibration_hash", None)),
            "calibration_stale_reason": _text(
                getattr(report, "calibration_stale_reason", None))}


def _calibration_record(report: Any) -> tuple[tuple[str, Any], ...] | None:
    """:func:`calibration_identity` as a record — or ``None`` when *not read* (no report,
    or one whose calibration part raises), never the three nulls that
    :func:`calibration_identity` returns for both, which mean *read, none stated*."""
    if report is None:
        return None
    read = _read_part(_calibration_fields, report, CALIBRATION_IDENTITY_FIELDS)
    return None if read is None else tuple(read.items())


def merge_calibrations(members: Any) -> tuple[Any, ...] | None:
    """The calibration record of replicate *members*, in order. Never raises.

    Anything without a record (a bare float, an unread report) counts as *not read*.
    ``None`` when no member's was read; the one shared record when every member's was
    read and all agree, so the trial reads like a single well; otherwise a tuple of one
    record (or ``None``) per member, logged — one record would claim a single
    calibration for a value read under several (spec §5.3).
    """
    records = tuple(getattr(m, "calibration", None) for m in members)
    if all(r is None for r in records):
        return None
    # Equality, not a set: a hand-built record may hold an unhashable value.
    if None not in records and all(r == records[0] for r in records[1:]):
        return records[0]
    logger.info("objective_replicate_calibration_mixed", n_members=len(records),
                n_unread=sum(r is None for r in records))
    return records


def _calibration_dict(x: Any) -> dict[str, Any] | None:
    """One well's calibration as a dict — from a mapping (:func:`calibration_identity`'s
    shape) or a record of ``(field, value)`` pairs — else ``None`` (not one well's)."""
    if isinstance(x, Mapping):
        return dict(x)
    if (isinstance(x, tuple) and x
            and all(isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str)
                    for p in x)):
        return dict(x)
    return None


def _unrecognised_calibration(x: Any) -> None:
    logger.warning("calibration_json_unrecognised", type=type(x).__name__)
    return None


def _member_json(member: Any) -> dict[str, Any] | None:
    if member is None:
        return None
    one = _calibration_dict(member)
    return one if one is not None else _unrecognised_calibration(member)


def calibration_json(record: Any) -> dict[str, Any] | list[Any] | None:
    """:attr:`SigmaObservation.calibration` as ``observation_json`` writes it: ``None``
    (not read); a dict keyed by :data:`CALIBRATION_IDENTITY_FIELDS`; or, for replicates
    that disagreed, a list of one such dict (or ``None``) per member. Never raises.

    A mapping is taken as one well's dict and a tuple or list of such is a merge. Any
    other shape — whole, or as a member — is written ``None`` (*not read*) after a
    warning, never raised: this runs inside ``record_doe_observation``, whose caller
    swallows a raise, so one unreadable key would otherwise cost the well's whole
    record. Members are converted one level deep, so no input recurses.
    """
    if record is None:
        return None
    one = _calibration_dict(record)
    if one is not None:
        return one
    if isinstance(record, (tuple, list)):
        return [_member_json(member) for member in record]
    return _unrecognised_calibration(record)


def replicate_mean(members: Any, reported: float) -> SigmaObservation:
    """The told mean of two or more replicate values, as a value observation.

    *reported* is the caller's mean, kept exactly as given: the number told is the one
    computed before this record existed (spec §5.2 (ii)). The rest describes the trial,
    not one spectrum — the members' shared label (else ``""``), classified only if every
    member was, no route record, no provenance — plus :func:`merge_calibrations`.
    """
    def shared(name: str) -> Any:
        values = {getattr(m, name, "") for m in members}
        return values.pop() if len(values) == 1 else ""

    return SigmaObservation(
        kind=VALUE, reported=reported, lower=None, regime=shared("regime"),
        basis=REPLICATE_MEAN, R_film_ohm=None, admitted=True,
        classified=all(getattr(m, "classified", False) for m in members),
        regime_reason=shared("regime_reason"),
        regime_aware=all(getattr(m, "regime_aware", False) is True for m in members),
        calibration=merge_calibrations(members))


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
