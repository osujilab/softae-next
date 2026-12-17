"""Which rig-lock kinds the E-Stop ladder serves — declared, never inferred.

Operator ruling 2026-12-16 (``docs/SubAgent docs/estop_uniform_spec.md`` §3, Q1):
the E-Stop treats adoption reads, hand-cast reads and the hand-cast chain the
way it treats a campaign, rung 4 included. That eligibility is a **table**, keyed
by kind, and a test forces its keys to equal
:data:`~softae.core.campaign_discovery.CONTROLLABLE_KINDS`. Reusing that tuple
bare would make the next controllable kind killable the day it is added; the
table makes it fail a test until somebody classifies it on purpose.

The kind is read with :func:`~softae.core.campaign_discovery.parse_run_claim` —
exact and case-sensitive — so a lock this table can serve is exactly a lock the
Pause/Abort bar can discover. A kind missing here reaches no rung at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from softae.core.campaign_discovery import KIND_NOUNS, parse_run_claim


@dataclass(frozen=True)
class LadderKind:
    """How the ladder treats one controllable kind."""

    #: The operator's word for it (``campaign_discovery.KIND_NOUNS``).
    noun: str
    #: Whether rung 4 (break the lock, terminate, park from here) is offered.
    takeover: bool
    #: The command that finishes the job after a takeover. Fields: ``{name}``,
    #: ``{run_id}``, ``{park_utc}``; ``<…>`` is left for the operator to fill.
    recovery: str


_HANDCAST = "softae-campaign-handcast"

LADDER_KINDS: dict[str, LadderKind] = {
    "campaign": LadderKind(
        KIND_NOUNS["campaign"], True,
        "softae-campaign run <spec.toml for '{name}'> --resume"),
    "campaign_adopt": LadderKind(
        KIND_NOUNS["campaign_adopt"], True,
        "python -m softae.tools.campaign_adopt run <spec.toml for '{name}'> "
        "--project <project> --run <the adopted run>  (read {run_id} is ignored). "
        f"If this was a hand-cast read: {_HANDCAST} read <sheet> --project "
        "<project> --run <run A>"),
    "campaign_handcast": LadderKind(
        KIND_NOUNS["campaign_handcast"], True,
        f"check the board's occupancy, then {_HANDCAST} measure <sheet '{{name}}'> "
        "--project <project>  (run A {run_id} was registering)"),
    "campaign_handcast_chain": LadderKind(
        KIND_NOUNS["campaign_handcast_chain"], True,
        f"{_HANDCAST} measure <sheet '{{name}}'> --project <project> --with-run "
        "<campaign run> --anneal-ended-utc {park_utc}"),
}


def ladder_kind(lock: Any) -> LadderKind | None:
    """The table's entry for *lock*'s kind, or ``None`` — which means no rung."""
    claim = parse_run_claim(getattr(lock, "what", ""))
    return None if claim is None else LADDER_KINDS.get(claim.kind)


def kind_noun(kind: str, default: str = "run") -> str:
    """The operator word for *kind*; *default* for a kind the table does not hold."""
    entry = LADDER_KINDS.get(kind)
    return entry.noun if entry is not None else default
