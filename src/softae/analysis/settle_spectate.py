"""Spectated wells: read on a sparser settle cadence, never in the gate.

Operator rulings 2026-12-17 (``reread_joint_read_spec.md`` sec. 3.4 and sec. 10):
re-read wells are measured in settle round 0 and at the production read only (the
default, ``every = 0``), or on rounds ``0, N, 2N, ...`` when a cadence ``N >= 1`` is
asked for; the settle never holds on their basis. The gate names them
:data:`~softae.analysis.equilibration.EXCLUDED_SPECTATED` through
:class:`~softae.analysis.equilibration.WellPolicy`; this module owns the cadence and
the *spectator* word their own series earns.

A spectator word is the deviation criterion run over the spectated wells' own
planned rounds. It is informational: it is recorded under ``spectator_word`` and
never where a gate verdict lives, and the window's board-level ``settled`` is
discarded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from softae.analysis.equilibration import RoundFit, WellPolicy, WellVerdict, settle_check

#: The ruled default (sec. 10): round 0 and the production read only.
DEFAULT_SPECTATE_EVERY = 0
#: Every spectator reason starts with this, so no reader can take it for a gate's.
SPECTATOR_REASON = "spectator, not a gate verdict"


def cadence_words(every: int) -> str:
    """``at the start of settle and at the production read only`` (0) /
    ``every round`` / ``every 2nd round`` / ``every 3rd round`` / ..."""
    every = int(every)
    if every == 0:
        return "at the start of settle and at the production read only"
    if every == 1:
        return "every round"
    suffix = ("th" if 10 <= every % 100 <= 20
              else {1: "st", 2: "nd", 3: "rd"}.get(every % 10, "th"))
    return f"every {every}{suffix} round"


@dataclass(frozen=True)
class SpectatePlan:
    """Which wells are spectated, and every how many rounds they are measured
    (0: round 0 only)."""

    channels: frozenset[int]
    every: int = DEFAULT_SPECTATE_EVERY

    def __post_init__(self) -> None:
        if isinstance(self.every, bool) or not isinstance(self.every, int) or self.every < 0:
            raise ValueError(f"spectate_every must be an integer >= 0 (0 = round 0 only), "
                             f"not {self.every!r}")
        object.__setattr__(self, "channels", frozenset(int(ch) for ch in self.channels))

    def measures(self, round_index: int) -> bool:
        """Is a spectated well measured in round *round_index*? Round 0 always is."""
        if self.every == 0:
            return int(round_index) == 0
        return int(round_index) % self.every == 0

    def planned_rounds(self, n_rounds: int) -> list[int]:
        """The spectated rounds among the first *n_rounds*."""
        return [i for i in range(int(n_rounds)) if self.measures(i)]

    def round_channels(self, round_index: int, channels: Sequence[int]) -> list[int]:
        """Round *round_index*'s channels: gating and reference wells first, in
        *channels*' order, then the spectated wells when the round includes them."""
        gating = [int(ch) for ch in channels if int(ch) not in self.channels]
        if not self.measures(round_index):
            return gating
        return gating + [int(ch) for ch in channels if int(ch) in self.channels]


@dataclass(frozen=True)
class SpectatorRecord:
    """One spectated well's settle record. ``spectator_word``, never ``word``,
    so no join on gate words can pick it up."""

    channel: int
    #: Rounds in which this well returned a spectrum.
    rounds: tuple[int, ...]
    #: The planned rounds the spectator word was taken over; empty when none was.
    window_rounds: tuple[int, ...]
    spectator_word: str | None
    deviation_rel: float | None
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"rounds": list(self.rounds), "window_rounds": list(self.window_rounds),
                "spectator_word": self.spectator_word, "deviation_rel": self.deviation_rel,
                "reason": self.reason}


def _window_rounds(n_measured: int, plan: SpectatePlan, n_rounds: int) -> list[int]:
    """The last *n_rounds* PLANNED rounds: a missed sweep stays in the window as
    ``absent`` rather than silently reaching back to an older round."""
    return plan.planned_rounds(n_measured)[-max(2, int(n_rounds)):]


def spectator_verdicts(
    rounds: Sequence[Sequence[RoundFit]], plan: SpectatePlan, *, n_rounds: int,
    tol_rel: float, r1_bound_ohms: float | None,
) -> dict[int, WellVerdict] | None:
    """Each spectated well's word over its last *n_rounds* planned rounds.

    ``None`` (not computed, never a word) until that many planned rounds exist --
    so always with ``every = 0``, whose single settle point can earn no word.
    No RH clause, no board minimum, and the window's board-level ``settled`` is
    discarded: only ``by_well`` is kept, each reason prefixed
    :data:`SPECTATOR_REASON`.
    """
    window_rounds = _window_rounds(len(rounds), plan, n_rounds)
    if len(window_rounds) < max(2, int(n_rounds)):
        return None
    channels = sorted(plan.channels)
    window = []
    for index in window_rounds:
        by_channel = {int(fit.channel): fit for fit in rounds[index]}
        window.append([by_channel.get(ch, RoundFit(channel=ch)) for ch in channels])
    check = settle_check(window, tol_rel=tol_rel, board_minimum=None,
                         r1_bound_ohms=r1_bound_ohms, policy=WellPolicy())
    return {ch: WellVerdict(channel=ch, word=verdict.word, deviation_rel=verdict.deviation_rel,
                            reason=("; ".join(filter(None, (SPECTATOR_REASON, verdict.reason)))))
            for ch, verdict in check.by_well.items()}


def spectator_records(
    rounds: Sequence[Sequence[RoundFit]], plan: SpectatePlan,
    returned: Mapping[int, Sequence[int]], *, n_rounds: int, tol_rel: float,
    r1_bound_ohms: float | None,
) -> dict[int, SpectatorRecord]:
    """One :class:`SpectatorRecord` per spectated well; *returned* maps a well to
    the rounds it returned a spectrum in."""
    verdicts = spectator_verdicts(rounds, plan, n_rounds=n_rounds, tol_rel=tol_rel,
                                  r1_bound_ohms=r1_bound_ohms)
    window = tuple(_window_rounds(len(rounds), plan, n_rounds)) if verdicts is not None else ()
    no_word = (f"{SPECTATOR_REASON}; {cadence_words(0)}, one settle point by design, "
               f"no word" if plan.every == 0 else
               f"{SPECTATOR_REASON}; fewer than {max(2, int(n_rounds))} spectated rounds, "
               f"no word")
    records: dict[int, SpectatorRecord] = {}
    for ch in sorted(plan.channels):
        verdict = (verdicts or {}).get(ch)
        records[ch] = SpectatorRecord(
            channel=ch, rounds=tuple(returned.get(ch, ())), window_rounds=window,
            spectator_word=None if verdict is None else verdict.word,
            deviation_rel=None if verdict is None else verdict.deviation_rel,
            reason=verdict.reason if verdict is not None else no_word)
    return records
