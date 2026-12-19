"""Flag columns and the pool guard (spec §2.4).

Every exclusion is a column; nothing filters at load. :func:`pool` is the only function
that hands rows to a statistic. It always sets aside invalid and not-poolable rows, sets
aside the caller's exclusions, and refuses a frame whose poolability key is mixed in a
field the caller has not named as a facet. ``realness`` cannot be named: simulated and
fake-dispense rows never pool with real ones, and there is no override. It serves values
only: a bound is censoring, never a number, and the censored methods get their own
entry point.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from softae.reports.contract import FLAGS, NA, POOL_KEY, UNFACETABLE, UNKNOWN

#: Set aside from every statistic, whatever the pipeline asks for. Not-poolable first:
#: an altered well also carries ``invalid_reason``, and the ruling is the better word.
ALWAYS_EXCLUDED = ("flag_not_poolable", "flag_invalid")
#: Settle-roles words that have their own flag, so they do not also raise this one.
_OWN_FLAG_EXCLUSIONS = frozenset({"spectated", "reference"})
_VERDICT_FLAGGED = frozenset({"drifting", "fit_failed"})
_RE_CLOSED = frozenset({"bridged_by_sample", "tied_to_ce"})


class PoolRefused(ValueError):
    """A statistic was asked to pool rows that the contract keeps apart."""

    def __init__(self, fields: dict[str, list[Any]], why: str = "") -> None:
        self.fields = fields
        detail = "; ".join(f"{name} = {sorted(map(str, values))}"
                           for name, values in fields.items())
        super().__init__(f"pool refused: {', '.join(fields)} ({detail})"
                         + (f"; {why}" if why else ""))


def _known(value: Any) -> bool:
    return value is not None and value is not pd.NA and value != NA and value != UNKNOWN \
        and not (isinstance(value, float) and value != value)


def record_flags(rec: dict[str, Any]) -> dict[str, Any]:
    """The ``flag_*`` values of one assembled record (§2.4); NA where it cannot be told.

    Reads only the raw fields the loader stores, so the rule for each flag is visible
    in one place.
    """
    sample = rec.get("role") == "sample"
    invalid = str(rec["invalid_reason"]) if _known(rec.get("invalid_reason")) else ""
    n_above = rec.get("n_above_zmax")
    re_conn = rec.get("re_connection")
    return {
        "flag_invalid": bool(invalid),
        "flag_not_poolable": invalid.startswith("not_poolable") or bool(rec.get("altered")),
        "flag_settle_round": bool(rec.get("settle_round")),
        "flag_verdict": rec.get("well_verdict") in _VERDICT_FLAGGED,
        "flag_spectated": rec.get("well_verdict") == "spectated",
        "flag_reference": bool(rec.get("reference")),
        "flag_ceiling": rec.get("certification") == "ceiling",
        "flag_settle_excluded": (_known(rec.get("settle_excluded_reason"))
                                 and rec.get("settle_excluded_reason")
                                 not in _OWN_FLAG_EXCLUSIONS),
        "flag_unmeasured": sample and rec.get("kind") == "none",
        "flag_above_zmax": (int(n_above) > 0) if _known(n_above) else pd.NA,
        "flag_re_open": (re_conn not in _RE_CLOSED) if _known(re_conn) else pd.NA,
        "flag_cond_missing": sample and not _known(rec.get("read_at_utc")),
        "flag_run_live": bool(rec.get("run_live")),
    }


def as_flag_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag columns as nullable booleans, so NA (could not tell) survives a round trip."""
    for name in FLAGS:
        if name in frame:
            frame[name] = frame[name].astype("boolean")
    return frame


def poolability_key(frame: pd.DataFrame) -> pd.Series:
    return frame[list(POOL_KEY)].astype(str).agg("|".join, axis=1)


@dataclass
class Pool:
    """Rows a statistic may use, and what was set aside on the way."""

    frame: pd.DataFrame
    set_aside: Counter = field(default_factory=Counter)
    facets: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()

    @property
    def n(self) -> int:
        return len(self.frame)


def pool(frame: pd.DataFrame, *, facets: Iterable[str] = (),
         exclude: Iterable[str] = (), allow_repeat_samples: bool = False) -> Pool:
    """The rows of *frame* a statistic may pool, or :class:`PoolRefused`.

    *facets* names key fields the caller declares may vary within the statistic (it
    must say so in its output). *exclude* adds flag columns to set aside. Every row left
    after the set-aside must be ``kind = value``; one refusal names each mixed key field
    and each non-value kind together. A repeated ``sample_uuid`` is refused unless
    *allow_repeat_samples*: a re-read is not a replicate (R9, H8).
    """
    facets = tuple(facets)
    if bad := [f for f in facets if f in UNFACETABLE]:
        raise PoolRefused({f: [] for f in bad}, "realness has no facet override")
    if unknown := [f for f in facets if f not in POOL_KEY]:
        raise ValueError(f"not a poolability-key field: {unknown}")
    rows, counts = set_aside(frame, exclude)
    refused = {f: sorted(rows[f].astype(str).unique()) for f in POOL_KEY
               if f not in facets and rows[f].astype(str).nunique() > 1}
    why = ["key fields mixed without a facet"] if refused else []
    if kinds := sorted(set(rows["kind"].astype(str)) - {"value"}):
        refused["kind"] = kinds
        why.append("statistics take values only; censored data has its own entry point")
    if refused:
        raise PoolRefused(refused, "; ".join(why))
    if not allow_repeat_samples:
        uuids = rows["sample_uuid"][rows["sample_uuid"].map(_known)]
        repeats = sorted(uuids[uuids.duplicated()].unique())
        if repeats:
            raise PoolRefused({"sample_uuid": repeats},
                              "a re-read is not a replicate (R9); choose one read per sample")
    keys = tuple(sorted(poolability_key(rows).unique())) if len(rows) else ()
    return Pool(rows, counts, facets, keys)


def set_aside(frame: pd.DataFrame, exclude: Iterable[str] = ()) -> tuple[pd.DataFrame, Counter]:
    """Rows carrying none of the excluded flags, and the count set aside per flag.

    A row is counted once, under the first of its flags in order (always-excluded first),
    so the counts sum to the rows removed.
    """
    keep = pd.Series(True, index=frame.index)
    counts: Counter = Counter()
    for flag in dict.fromkeys((*ALWAYS_EXCLUDED, *exclude)):
        hit = keep & flag_hits(frame, flag)
        counts[flag] += int(hit.sum())
        keep &= ~hit
    return frame[keep], counts


def flag_hits(frame: pd.DataFrame, flag: str) -> pd.Series:
    """Rows carrying *flag*, as plain booleans; refused if any row could not tell (NA).

    NA means the flag's input was unknown (§3.1a): read as False it would pass an
    unchecked row as clean, read as True it would set aside a row nothing found wrong.
    """
    column = frame[flag]
    if n_na := int(column.isna().sum()):
        raise ValueError(f"{flag} is NA (could not tell) on {n_na} of {len(column)} rows; "
                         "an unknown flag cannot be excluded as if clean or as if set")
    return column.astype(bool)
