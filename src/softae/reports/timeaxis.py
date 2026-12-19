"""One time axis for stored stamps that were written on three different clocks (H14).

``measurements.timestamp`` and ``eis_calibrations.created_at`` / ``superseded_at`` are
naive *local* time (``datetime.now()``); ``conditions.timestamp`` and run stamps are
UTC with an offset. Every comparison goes through :func:`to_utc` first.

The local zone defaults to the machine's own (``datetime.astimezone()`` on a naive
stamp, as ``tools.c_cell._aware`` does), which applies the DST rule of the stamp's
date; tests pass an explicit zone.

A naive stamp carries no ``fold``, so the repeated hour at the autumn fall-back (01:00 to
02:00 local, twice) is read as its **first** occurrence, daylight time (``fold=0``, the
``datetime`` default on both paths). A stamp written during the second pass lands one
hour early on the UTC axis; the store cannot say which pass wrote it. A spring-forward
stamp that never existed on the wall clock is read with the offset in force before the
gap, again ``fold=0``.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from typing import Any, Sequence

from softae.reports.contract import UNKNOWN


def to_utc(text: Any, *, naive_is: str, tz: tzinfo | None = None) -> datetime | None:
    """An aware UTC datetime, or ``None`` when *text* is absent or unparseable.

    *naive_is* is ``"local"`` or ``"utc"``: what a stamp without an offset means.
    """
    if text is None or text == "":
        return None
    try:
        stamp = datetime.fromisoformat(str(text))     # 3.11 accepts the space separator
    except ValueError:
        return None
    if stamp.tzinfo is None:
        if naive_is == "utc":
            stamp = stamp.replace(tzinfo=timezone.utc)
        elif tz is not None:
            stamp = stamp.replace(tzinfo=tz)
        else:
            stamp = stamp.astimezone()          # the machine's zone, DST-aware
    return stamp.astimezone(timezone.utc)


def iso(stamp: datetime | None) -> str | None:
    return stamp.isoformat() if stamp is not None else None


@dataclass(frozen=True)
class CalibrationEpoch:
    calibration_id: int
    hardware_hash: str
    start: datetime
    end: datetime | None


def calibration_epochs(rows: Sequence[dict], tz: tzinfo | None = None) -> list[CalibrationEpoch]:
    """``eis_calibrations`` rows as UTC intervals ``[created_at, superseded_at)``."""
    out = []
    for row in rows:
        start = to_utc(row.get("created_at"), naive_is="local", tz=tz)
        if start is None:
            continue
        out.append(CalibrationEpoch(int(row["calibration_id"]), str(row["hardware_hash"]),
                                    start, to_utc(row.get("superseded_at"), naive_is="local",
                                                  tz=tz)))
    return sorted(out, key=lambda e: e.start)


def epoch_for(when: datetime | None, epochs: Sequence[CalibrationEpoch]) -> str:
    """The hardware hash whose calibration was in force at *when*; ``unknown`` if none."""
    if when is None or not epochs:
        return UNKNOWN
    i = bisect_right([e.start for e in epochs], when) - 1
    if i < 0:
        return UNKNOWN
    epoch = epochs[i]
    if epoch.end is not None and when >= epoch.end:
        return UNKNOWN
    return epoch.hardware_hash
