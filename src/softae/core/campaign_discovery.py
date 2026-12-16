"""Which campaign a stop request would reach — one answer for every surface.

Two surfaces can now ask a running campaign to pause or abort: ``softae-campaign
control`` in a terminal, and the Pause/Abort buttons in the tab that surfaces the
run. Both need the same two things before they can write anything:

* **where** the campaign's ``control.json`` goes, and
* **why there is nowhere to write it**, when that is the answer.

Those live here rather than in either surface, because the failure this prevents
is not a crash. If the CLI and the GUI each carry their own account of "no
campaign to control", they can disagree — the terminal refusing while the button
is live, or the reverse — and an operator holding a mouse in one hand and a
prompt in the other has no way to tell which one is right about a rig that is
mid-anneal. One implementation, three refusal branches, quoted identically by
both.

**Discovery is the rig lock and nothing else.** The campaign already publishes
``what = "campaign:<name>:<run_id>"`` and ``log_path = <run directory>`` when it
claims the rig, so a controller reads one file it did not have to invent. A
second registry that could disagree with the lock is how a rig ends up with two
owners and two stories about it.

**Nothing here swallows.** :func:`softae.core.run_lock.read_run_lock` can fail on
a filesystem this process does not control, and the conservative answer to that
differs by caller: the CLI has always let it surface rather than start blind,
while a GUI timer must not take a tab down. That choice belongs at the call site,
which can resolve it to the conservative answer for *its* surface — the same
argument :mod:`softae.gui.launch_mode` makes for reading the lock with the
raising reader and swallowing one level up.

The latency sentences live here for the same reason as the refusals: they are the
operator-facing statement of what a Pause actually guarantees, and a tooltip that
paraphrases them into a promise the code cannot keep is worse than no tooltip.
The CLI prints them and the buttons show them, from one string each.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

from softae.core.run_lock import read_run_lock

#: The lock kinds that publish a control channel — every ``<kind>`` here opens a
#: ``control.json`` watcher in its run directory (or, for the chain, at its
#: boundary). **Declared, not inferred by prefix**: a kind invented later is not
#: controllable until it is added here on purpose, so a bench sequence, an HT
#: workflow, ``gui:desktop`` and every ``tool:`` claim stay refused exactly as
#: before. ``campaign_handcast_chain`` is the one-command hand-cast chain
#: (``docs/SubAgent docs/handcast_single_read_spec.md`` §2.5c).
CONTROLLABLE_KINDS = (
    "campaign",
    "campaign_adopt",
    "campaign_handcast",
    "campaign_handcast_chain",
)

KIND_CAMPAIGN = "campaign"

#: How each kind is named to the operator (ruled Q16): the word says what a
#: Pause will hold, which "campaign" would misstate for a read. Keyed by
#: :data:`CONTROLLABLE_KINDS`, and a test asserts the two stay in step.
KIND_NOUNS: dict[str, str] = {
    "campaign": "campaign",
    "campaign_adopt": "adoption read",
    "campaign_handcast": "hand-cast read",
    "campaign_handcast_chain": "chain",
}


class RunClaim(NamedTuple):
    """A controllable lock ``what``, parsed: ``<kind>:<name>:<run_id>``."""

    kind: str
    name: str
    #: ``""`` while the claim carries no run id yet (the CLI claims the rig
    #: before the run exists, then retitles).
    run_id: str

    @property
    def noun(self) -> str:
        """The kind's operator-facing word — ``"hand-cast read"``, ``"chain"``."""
        return KIND_NOUNS[self.kind]


def parse_run_claim(what: Any) -> RunClaim | None:
    """``(kind, name, run_id)`` for a controllable kind's claim, else ``None``.

    The grammar is ``<kind>:<name>:<run_id>``, documented by
    :mod:`softae.core.rig_session`. The kind must match one of
    :data:`CONTROLLABLE_KINDS` **exactly**: ``campaign_adopt`` is its own kind,
    not a ``campaign`` with a suffix, and ``workflow '<name>'`` (no colon),
    ``gui:desktop`` and ``tool:<x>:<id>`` all answer ``None``.
    """
    kind, separator, rest = str(what or "").partition(":")
    if not separator or kind not in CONTROLLABLE_KINDS:
        return None
    name, _, run_id = rest.partition(":")
    return RunClaim(kind, name, run_id)

#: What Abort costs and when it lands. Printed by ``softae-campaign control
#: abort`` and shown on the Abort button — said plainly, because the latency is
#: not uniform and promising that it is would be the wrong kind of reassurance.
ABORT_LATENCY_NOTE = (
    "Abort is immediate during a temperature hold and takes effect at the next "
    "step boundary otherwise. The rig is parked and the checkpoint is kept."
)

#: What Pause does **not** do. The second sentence is the load-bearing one: a
#: Pause that dropped the setpoint would destroy the anneal it exists to
#: preserve, so the operator is told what is left running.
PAUSE_LATENCY_NOTE = (
    "Pause stops the run issuing new steps and then holds; a step already "
    "running finishes first. Setpoints, lamp and head are left exactly as they "
    "are."
)

#: The inverse. Nothing is re-driven and nothing is re-initialised, which is what
#: makes "resume" mean *continue* rather than *restart*
#: (:meth:`softae.core.autonomous_loop.AutonomousLoop.resume`).
RESUME_LATENCY_NOTE = (
    "Resume lifts a pause: the run continues from the step it was holding. The "
    "iteration counter and the checkpoint are untouched by the round trip."
)

#: Keyed by :data:`softae.core.campaign_events.CONTROL_ACTIONS`, so a surface
#: that grows a button gets the sentence rather than writing one. These are the
#: **campaign** kind's sentences; :func:`latency_notes` picks by kind.
CONTROL_LATENCY_NOTES: dict[str, str] = {
    "abort": ABORT_LATENCY_NOTE,
    "pause": PAUSE_LATENCY_NOTE,
    "resume": RESUME_LATENCY_NOTE,
}

#: An adoption or hand-cast read. Its Abort has **no checkpoint** to keep:
#: recovery is re-running the read, so the campaign sentence would promise
#: something false. Pause gates at the read's own step boundaries, and paused
#: time is excluded from the settle hold (spec §2.5b).
READ_LATENCY_NOTES: dict[str, str] = {
    "abort": (
        "Abort cuts a conditions wait within one poll and takes effect at the "
        "next step boundary otherwise. The rig is parked and the read ends "
        "aborted. There is no checkpoint: recovery is re-running the read, as "
        "the run prints."
    ),
    "pause": (
        "Pause holds the read at its next step boundary: before the next settle "
        "round, between channels of the production read, or before the next "
        "conditions step; a step already running finishes first. Setpoints, "
        "lamp and head are left exactly as they are, and paused time does not "
        "count toward the settle hold."
    ),
    "resume": (
        "Resume lifts a pause: the read continues from the round it was "
        "holding, and the settle clock counts only unpaused time."
    ),
}

#: The hand-cast chain, at the boundary between its cure and its read — the
#: only stage at which the lock carries the chain's own kind with a run
#: directory (spec §2.5c). During the cure and the read the lock names the
#: campaign or the read, and their own sentences apply.
CHAIN_LATENCY_NOTES: dict[str, str] = {
    "abort": (
        "Abort parks the rig and ends the chain before its read: no read is "
        "taken. The recovery printed names the two-command route."
    ),
    "pause": (
        "Pause holds the chain between the cure and the read, at the conditions "
        "the anneal restored; nothing is parked. A pause still held when the "
        "read starts, starts the read paused."
    ),
    "resume": (
        "Resume lifts the hold: the chain continues to its read."
    ),
}

_NOTES_BY_KIND: dict[str, dict[str, str]] = {
    "campaign": CONTROL_LATENCY_NOTES,
    "campaign_adopt": READ_LATENCY_NOTES,
    "campaign_handcast": READ_LATENCY_NOTES,
    "campaign_handcast_chain": CHAIN_LATENCY_NOTES,
}


def latency_notes(kind: str) -> dict[str, str]:
    """The latency sentences for a controllable *kind*. Raises on any other.

    Raising rather than defaulting to the campaign's sentences: an unknown kind
    has no control channel, so there is no true sentence to show, and the
    campaign's would promise a checkpoint the run may not have.
    """
    return _NOTES_BY_KIND[kind]


@dataclass(frozen=True)
class CampaignTarget:
    """Where a control request goes, or why it has nowhere to go."""

    #: The campaign's run directory (``lock.log_path``) — where ``control.json``
    #: and ``events.jsonl`` live. ``None`` on every refusal branch.
    run_dir: str | None

    #: On success, the lock's ``what`` (``<kind>:<name>:<run_id>``). On a
    #: refusal, one lower-case clause naming what was found instead, written to
    #: read after "No campaign to control: ".
    detail: str

    #: The run's kind, one of :data:`CONTROLLABLE_KINDS` on success. ``""`` on
    #: a refusal that found no controllable kind.
    kind: str = ""

    @property
    def controllable(self) -> bool:
        """Whether there is a campaign to pause or abort."""
        return self.run_dir is not None

    @property
    def noun(self) -> str:
        """The kind's operator word (``"adoption read"``), ``"campaign"`` if none."""
        return KIND_NOUNS.get(self.kind, "campaign")

    @property
    def latency_notes(self) -> dict[str, str]:
        """The sentences for this target's kind (the campaign's when it has none)."""
        return latency_notes(self.kind or KIND_CAMPAIGN)

    @property
    def refusal(self) -> str:
        """The refusal as an operator reads it. Empty when there is a target."""
        return "" if self.controllable else f"No campaign to control: {self.detail}"


def find_running_campaign(
    *,
    lock_reader: Callable[[], Any] | None = None,
) -> CampaignTarget:
    """The live campaign's run directory, or why we cannot say.

    Three refusal branches, and each is a different fact about the rig rather
    than three spellings of "busy":

    ============================  ==================================================
    Nothing holds the rig         there is no run to control, and starting one is
                                  the operator's next move, not stopping one
    Something else holds it       a bench sequence or an HT workflow publishes no
                                  control channel — the answer is *not* "abort it"
    A campaign with no run dir    it holds the rig but named no directory, so there
                                  is nowhere to put the request
    ============================  ==================================================

    "Campaign" here means any of :data:`CONTROLLABLE_KINDS` — an adoption or
    hand-cast read, or the chain, as well as a campaign — and the target carries
    the kind, so a surface can name it and quote that kind's latency sentences.

    *lock_reader* is injected for tests only — production callers pass nothing,
    because a controller that reads a different lock than the one the campaign
    wrote is the disagreement this module exists to prevent. It is resolved
    here rather than as a default *value* so that a test which substitutes
    :func:`~softae.core.run_lock.read_run_lock` on this module reaches every
    surface at once, which is what makes "the CLI and the GUI share one
    implementation" assertable rather than merely intended.
    """
    lock = (lock_reader or read_run_lock)()
    if lock is None:
        return CampaignTarget(None, "no process holds the rig.")
    claim = parse_run_claim(lock.what)
    if claim is None:
        return CampaignTarget(
            None,
            f"the rig is held by something that is not a campaign — {lock.describe()}",
        )
    if not lock.log_path:
        return CampaignTarget(
            None,
            f"the {claim.noun} did not publish a run directory — {lock.describe()}",
            claim.kind,
        )
    return CampaignTarget(lock.log_path, lock.what, claim.kind)
