"""Pre-cast check of a bare board against the fixture's own per-channel stray.

Pure: no store, no CLI. ``board_baseline_spec.md`` §2.4 is the design. Per channel::

    c_bare = derive_open_constants(f, Z)[0]     # median Im(Y)/ω over 100 Hz–10 kHz
    r      = c_bare − C_stray_F[ch]             # against the fixture's OWN channel
    m      = median(r)                          # the board offset, always printed
    d      = r − m                              # the per-well departure

Comparing a well with the board's own median instead would measure the fixture's mux
routing (9–28 pF across channels), not the plate.

**Report only.** Nothing here gates a cast, and nothing here may feed ``C_cell``, the
regime classifier, a shunt subtraction or σ (ruling 2026-09-30: an empty well is not an
anchor). A verdict that could not be reached is spelled as such (``no_reference``,
``uncentred``), never as ``ok``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from softae.analysis.eis.calibration_derive import (
    OPEN_VERDICT_BAND_LO_HZ,
    derive_open,
    derive_open_constants,
)

#: Stored with every baseline row so a later change of estimator or threshold is visible.
METHOD = "board_open_dC_v1"

#: Per-well departure |d| above which a well is reported ``departs``. PROVISIONAL
#: (operator ruling 2026-12-02): set from the only two known-good 32-channel open sets
#: (2026-09-17 and 2026-12-01), where |d| peaked at 1.45 pF with sd 0.54 pF, so 2 pF
#: false-alarms on neither while 1 pF would flag ch11. That bounds the false-alarm rate
#: only: no defective plate has been measured, so detection power is unknown. It moves
#: to config once three or more boards exist.
DEPARTURE_THRESHOLD_F = 2.0e-12

#: Fewest referenced channels the board offset is taken over. With one channel d is 0 by
#: construction, and with two it is ±half their difference, so either would report every
#: well ``ok`` without having compared anything.
MIN_CENTRED_CHANNELS = 3

#: The band c_bare is read from; the verdict is judged at or above its low edge.
BAND_HI_HZ = 1e4

UNUSABLE_OPEN = "unusable_open"
NO_REFERENCE = "no_reference"
UNCENTRED = "uncentred"
DEPARTS = "departs"
OK = "ok"
VERDICTS = (UNUSABLE_OPEN, NO_REFERENCE, UNCENTRED, DEPARTS, OK)


def _finite(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


@dataclass(frozen=True)
class ChannelOpen:
    """One bare well's open read: the stray it shows and whether the read is usable."""

    channel: int
    c_bare_F: float | None
    usable: bool
    over_frac: float
    flip_frac: float


def open_from_spectrum(channel: int, f: Any, Z: Any, *, envelope: Any = None,
                       gates: Any = None) -> ChannelOpen:
    """The fixture-stray estimator and the open verdict, applied to a bare well.

    ``c_bare`` is ``None`` when the verdict refuses the read: a number from an
    over-range or sign-flipping band is not a capacitance.
    """
    usable, over, flips = derive_open(f, Z, envelope=envelope, gates=gates)
    c_bare = derive_open_constants(f, Z, lo_hz=OPEN_VERDICT_BAND_LO_HZ, hi_hz=BAND_HI_HZ)[0]
    return ChannelOpen(int(channel), _finite(c_bare) if usable else None, bool(usable),
                       float(over), float(flips))


@dataclass(frozen=True)
class FixtureReference:
    """The fixture stray a board is compared against, or why there is none."""

    fixture_id: str
    stray_F: Mapping[int, float]
    hardware_hash: str | None = None
    created_at: str | None = None
    #: Empty when the calibration applies; otherwise why every channel is unreferenced.
    unavailable: str = ""

    def stray_for(self, channel: int) -> tuple[float | None, str]:
        """``(C_stray_F, note)``; the note says why the stray is ``None``."""
        if self.unavailable:
            return None, self.unavailable
        stray = _finite(self.stray_F.get(int(channel)))
        if stray is None:
            return None, f"{self.fixture_id} has no C_stray_F for ch{int(channel)}"
        return stray, ""


def reference_from_calibration(fixture_id: str, calibration: Any,
                               current_hash: str | None) -> FixtureReference:
    """The comparison basis: refused when the calibration is missing or stale."""
    if calibration is None:
        return FixtureReference(fixture_id, {},
                                unavailable=f"fixture calibration '{fixture_id}' missing")
    recorded = str(getattr(calibration, "hardware_hash", "") or "")
    stray = {int(k): float(v) for k, v in dict(calibration.C_stray_F).items()}
    created = str(getattr(calibration, "created_at", "") or "") or None
    if calibration.is_stale(current_hash=current_hash):
        return FixtureReference(
            fixture_id, stray, recorded or None, created,
            unavailable=(f"fixture '{fixture_id}' is stale: hardware_hash "
                         f"{recorded or '(none)'} vs current {current_hash or '(none)'}"))
    return FixtureReference(fixture_id, stray, recorded or None, created)


@dataclass(frozen=True)
class BaselineInput:
    """What :func:`assess` reads: one channel's stored record, nothing recomputed."""

    channel: int
    c_bare_F: float | None
    usable: bool
    stray_F: float | None
    reference_note: str = ""


@dataclass(frozen=True)
class ChannelVerdict:
    channel: int
    c_bare_F: float | None
    stray_F: float | None
    r_F: float | None
    d_F: float | None
    verdict: str
    detail: str = ""


@dataclass(frozen=True)
class BoardAssessment:
    channels: tuple[ChannelVerdict, ...]
    #: The board offset m, or ``None`` when too few channels were referenced to take it.
    offset_F: float | None
    threshold_F: float = DEPARTURE_THRESHOLD_F
    method: str = METHOD

    def counts(self) -> dict[str, int]:
        return {v: sum(1 for c in self.channels if c.verdict == v) for v in VERDICTS}

    def named(self, verdict: str) -> list[int]:
        return [c.channel for c in self.channels if c.verdict == verdict]


def _referenced(entry: BaselineInput) -> tuple[ChannelVerdict | None, float | None]:
    """A terminal verdict for an unusable or unreferenced channel, else its residual."""
    c_bare, stray = _finite(entry.c_bare_F), _finite(entry.stray_F)
    if not entry.usable or c_bare is None:
        return ChannelVerdict(entry.channel, c_bare, stray, None, None, UNUSABLE_OPEN,
                              "open verdict refused this read (over-range or Im flips "
                              "at or above 100 Hz)"), None
    if stray is None:
        return ChannelVerdict(entry.channel, c_bare, None, None, None, NO_REFERENCE,
                              entry.reference_note or "no fixture stray recorded"), None
    return None, c_bare - stray


def assess(entries: Iterable[BaselineInput], *,
           threshold_F: float = DEPARTURE_THRESHOLD_F) -> BoardAssessment:
    """r, m, d and a verdict per channel. Every channel given is returned, none dropped."""
    entries = sorted(entries, key=lambda e: e.channel)
    terminal: dict[int, ChannelVerdict] = {}
    residual: dict[int, float] = {}
    for entry in entries:
        verdict, r = _referenced(entry)
        if verdict is not None:
            terminal[entry.channel] = verdict
        else:
            residual[entry.channel] = r  # type: ignore[assignment]

    offset = (statistics.median(residual.values())
              if len(residual) >= MIN_CENTRED_CHANNELS else None)
    out: list[ChannelVerdict] = []
    for entry in entries:
        if entry.channel in terminal:
            out.append(terminal[entry.channel])
            continue
        r = residual[entry.channel]
        c_bare, stray = float(entry.c_bare_F), float(entry.stray_F)  # type: ignore[arg-type]
        if offset is None:
            out.append(ChannelVerdict(
                entry.channel, c_bare, stray, r, None, UNCENTRED,
                f"only {len(residual)} referenced channel(s); the board offset needs "
                f"{MIN_CENTRED_CHANNELS}"))
            continue
        d = r - offset
        verdict = DEPARTS if abs(d) > threshold_F else OK
        out.append(ChannelVerdict(entry.channel, c_bare, stray, r, d, verdict))
    return BoardAssessment(tuple(out), offset, threshold_F)


__all__ = [
    "BAND_HI_HZ", "DEPARTS", "DEPARTURE_THRESHOLD_F", "METHOD", "MIN_CENTRED_CHANNELS",
    "NO_REFERENCE", "OK", "UNCENTRED", "UNUSABLE_OPEN", "VERDICTS", "BaselineInput",
    "BoardAssessment", "ChannelOpen", "ChannelVerdict", "FixtureReference", "assess",
    "open_from_spectrum", "reference_from_calibration",
]
