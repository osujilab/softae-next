"""The record contract of the analysis suite (spec ``conductivity_analysis_suite.md`` §2).

One read is one record. This module names the vocabulary every other module speaks:
the realness classes, the σ-claim classes that make up the poolability key, the flag
columns, the spelling of *unknown*, and the selection a loader call is given. Nothing
here reads a store.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

#: Absent values. ``NA`` for a missing number or text, ``unknown`` for a missing fact
#: that has its own word (§2.2); never 0 and never "" (SUBAGENT_RULES §3.1a).
NA = "NA"
UNKNOWN = "unknown"

REALNESS = ("simulated", "fake_dispense", "validation", "instrument", "real",
            "real_manual", UNKNOWN)

SIGMA_STORED, SIGMA_REPLAY, SIGMA_LEGACY, SIGMA_NONE = (
    "stored_observation", "replay", "legacy_fit_results", "none")

SCALE_FILM = "relative_unqualified_geometry"
SCALE_R_ONLY = "absolute_R_only"

FILM_ONLY_BASES = frozenset({"split_bulk", "regime_a_fit_rb", "regime_b_film_arc"})
SERIES_INCLUDED_BASES = frozenset({"sum", "sum_unqualified"})
#: Bounds validated on regime-A films; ``loss_at_numerator`` sat 0.5–3.5 dec below
#: truth there and is shown, never used as censored data (§6.3, H10).
VALIDATED_BOUND_BASES = frozenset({"regime_a_passive", "regime_a_foot_lower"})

#: The poolability key (§2.4). ``realness`` has no facet override.
POOL_KEY = ("realness", "sigma_source", "scale_class", "cal_class", "kind_class",
            "basis_class")
UNFACETABLE = frozenset({"realness"})

FLAGS = ("flag_invalid", "flag_not_poolable", "flag_settle_round", "flag_verdict",
         "flag_spectated", "flag_reference", "flag_ceiling", "flag_settle_excluded",
         "flag_unmeasured", "flag_above_zmax", "flag_re_open", "flag_cond_missing",
         "flag_run_live")

#: Statuses a run reaches only once it stops writing rows.
FINAL_STATUSES = frozenset({"done", "partial", "stopped", "aborted", "error", "interrupted"})

T_BASIS = "stage_reading_uncalibrated_reads_high"
T_BASIS_WORDS = "stage reading, reads high, uncalibrated (ruling 2026-12-18)"
RH_BASIS = "chamber_as_read"
SCALE_WORDS = "Absolute scale unqualified; uniform-film thickness assumed"

RULINGS = (
    "T_basis: stage reading as read, reads high, uncalibrated, no offset applied (2026-12-18)",
    "scale: film sigma relative only, edge-fillet morphology (2026-12-15)",
    "R1-R12 of conductivity_analysis_suite.md adopted at their recommended defaults "
    "(2026-12-18)",
)


def kind_class(kind: str | None, lower: Any = None) -> str:
    """Exact, left- or right-censored, interval, or ``none`` (no stated σ)."""
    if kind == "value":
        return "exact"
    if kind == "upper_bound":
        return "interval" if lower is not None else "left_censored"
    if kind == "lower_bound":
        return "right_censored"
    return "none"


def basis_class(basis: str | None, kind: str | None) -> str:
    """The quantity a σ divides by; an unrecognised basis is its own class, never merged."""
    if not basis or kind in (None, "none"):
        return "none"
    if basis in FILM_ONLY_BASES:
        return "film_only"
    if basis in SERIES_INCLUDED_BASES:
        return "series_included"
    if basis in VALIDATED_BOUND_BASES:
        return "bound_validated"
    if basis == "loss_at_numerator":
        return "bound_loss_ceiling"
    return f"other:{basis}"


def bound_validated(basis: str | None, kind: str | None) -> Any:
    """True / False for a bound; NA for a value or no claim (not a bound at all)."""
    if kind not in ("upper_bound", "lower_bound"):
        return NA
    return basis in VALIDATED_BOUND_BASES


def cal_class(cal_state: str | None, floor_class_state: str | None, kind: str | None) -> str:
    """Calibration class for the pool key.

    The phase-floor class enters only for a bound, because only a bound's number is
    read off that floor; a value's floor provenance belongs to its gates, not its σ.
    """
    if not cal_state:
        return UNKNOWN
    if cal_state != "applied":
        return str(cal_state)
    if kind in ("upper_bound", "lower_bound") and floor_class_state == "provisional":
        return "provisional"
    return "applied"


@dataclass(frozen=True)
class Selection:
    """Which runs a loader call reads. Values within a field OR; fields AND.

    ``runs`` match an exact run id or a unique run-id prefix (``20261218T023632Z``).
    """

    runs: tuple[str, ...] = ()
    campaigns: tuple[str, ...] = ()
    stages: tuple[str, ...] = ()
    boards: tuple[str, ...] = ()
    modes: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    since: datetime | None = None
    until: datetime | None = None
    allow_live: bool = False
    read_spectra: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {"runs": list(self.runs), "campaigns": list(self.campaigns),
                "stages": list(self.stages), "boards": list(self.boards),
                "modes": list(self.modes), "roles": list(self.roles),
                "since": self.since.isoformat() if self.since else None,
                "until": self.until.isoformat() if self.until else None,
                "allow_live": self.allow_live, "read_spectra": self.read_spectra}

    def describe(self) -> str:
        parts = [f"{name} {', '.join(values)}" for name, values in (
            ("run", self.runs), ("campaign", self.campaigns), ("stage", self.stages),
            ("board", self.boards), ("mode", self.modes), ("role", self.roles)) if values]
        if self.since or self.until:
            parts.append(f"{self.since or '…'} to {self.until or '…'} UTC")
        return "; ".join(parts) or "every run in the store"


class LiveRunRefused(RuntimeError):
    """The selection holds a run still writing rows, and ``allow_live`` was not given."""

    def __init__(self, run_ids: list[str]) -> None:
        super().__init__("run(s) still live (rows still arriving): " + ", ".join(run_ids)
                         + "; pass --allow-live to read them anyway")
        self.run_ids = run_ids


class SelectionError(ValueError):
    """A selection names a run that does not exist, or a prefix matching several."""
