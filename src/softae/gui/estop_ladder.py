"""The E-Stop escalation ladder — how an attached window reaches a rig it cannot drive.

An attached window holds no instrument sessions, so its E-Stop cannot park
anything: :func:`~softae.core.safe_park.safe_park` against a manager with nothing
connected files every subsystem under ``skipped``, raises nothing, and reports
``ok is True`` having sent not one byte to the rig. The stop has to reach the
*campaign*, which does hold the sessions. That is a request, it travels by file,
and it can fail in ways a red button must not hide — so it is a **ladder**, with
each rung's budget stated and each rung's answer shown.

The four rungs
--------------
======  =============================================================  ==========
1       ``abort`` written to ``control.json``                          automatic
2       wait for a ``control_ack`` carrying our ``seq``                T1 = 15 s
3       wait for ``park`` **and** ``safe_park`` records                T2 = 120 s
4       break the lock, terminate the recorded PID, connect, park      **never**
======  =============================================================  ==========

**The timeouts bound how long this waits before *offering* the next rung. They
never perform one.** That is the single most important property in this module.
Auto-advancing would convert a slow park — a long EIS sweep in flight, a
contended serial bus, a heater taking its full Modbus retry window — into a
killed process mid-dispense, which is precisely the un-parked death the whole
control channel exists to avoid. So every timeout lands in an ``offered_*``
state, and only :meth:`EstopLadder.advance` and :meth:`EstopLadder.take_over`
move out of one; neither is reachable from :meth:`EstopLadder.poll`.

The budgets, and their arithmetic
---------------------------------
**T1 = 15 s** is the 1 s control poll
(:data:`~softae.core.campaign_events.DEFAULT_CONTROL_POLL_S`) plus slack. No ack
by then does not mean "slow"; it means the watcher is not running — wrong run
directory, wedged loop, or a dead process behind a live-looking lock.

**T2 = 120 s** is 1 s of control poll, up to a 60 s humidity hold poll
(``DEFAULT_RH_POLL_S``), and ``safe_park`` itself — four subsystems at up to 10 s
of Modbus retry each — which sums to about 101 s. 120 s is *"it should be here by
now"*, not *"it has failed"*, and the difference is why rung 4 is a question and
not a consequence.

Why the cross-host limit is declared before the press
-----------------------------------------------------
:attr:`softae.core.run_lock.RunLock.is_alive` reports a lock from another host as
**always alive**, deliberately — guessing "dead" would hand the rig to two
machines. So against a cross-host holder there is no PID this process may check,
no PID it may kill, and the sessions are on a machine it cannot reach. Rungs 3
and 4 are unreachable, and :attr:`EstopLadder.reachable_rungs` says so at
construction. A red button whose guarantee silently varies by launch location is
worse than one that admits its limit.

Rung 4 is a CLAUDE.md class-4 act
---------------------------------
It terminates a process. :func:`terminate_pid` takes an **integer**, never a
name: on this machine the operator's GUI, the VS Code extension hosts and pytest
all run the same interpreter out of the same virtualenv, so no image-name or
path filter can separate them, and an image-name kill has already taken the
operator's live GUI down twice. PID reuse remains an unmitigated limit
(``run_lock`` says so), which is why the caller shows ``started_at`` and ``what``
as plausibility evidence and requires the operator to type the number.

And rung 4 **acquires before it parks**: ``break_run_lock`` → terminate → claim →
``connect_all`` → ``safe_park``. A park issued before the connect would command
nothing and report ``ok`` for it.

Rung 4 is offered against a **declared controllable run**, and nothing else
---------------------------------------------------------------------------
The kill has exactly two justifications:

* a headless run may be wedged and unable to park *itself*, so something
  outside it has to; and
* the operator is asked to judge wedged-from-working, and the run's
  ``events.jsonl`` is the evidence they judge from.

Both hold for a campaign, an adoption read, a hand-cast read and the hand-cast
chain (operator ruling 2026-12-16, ``estop_uniform_spec.md`` §3), and the set is
the table :data:`softae.gui.estop_kinds.LADDER_KINDS` — never a prefix match.
Widening it was safe only together with four fixes, all here: the target is read
at the press, the holder is followed across run directories by identity
(:mod:`softae.gui.estop_target`), an ack's *outcome* decides the next state (an
``ended`` or ``ignored_*`` answer is not progress toward a park), and a holder
that has gone ends the ladder in :data:`STATE_HOLDER_GONE`, which offers nothing.

Neither justification holds for a window. A ``gui:desktop`` holder **does** park on close
(``closeEvent`` → ``_safe_park_on_exit``), so killing it is strictly worse than
closing it — a terminated window runs no ``closeEvent`` and leaves the heater at
its setpoint, the lamp on and the head wherever it was. And a window publishes
no event stream, so the judgement the offer delegates to the operator has
nothing to stand on. Neither holds for a bench workflow or a ``tool:`` claim
either, for the second reason.

So kill-eligibility is decided by the lock's ``what`` **kind**
(:func:`holder_kind`, on the ``<kind>:<name>:<run_id>`` grammar
``core.rig_session`` documents, read exactly and case-sensitively) and not by
the absence of a run directory, which is what it used to be decided by. Every
kind the table does not hold — ``gui``, ``tool``, the executor's kind-less
``workflow '<name>'``, an unreadable lock, and any kind not invented yet —
reaches no rung and is told where the stop actually lives. **An unknown kind
must not be killable**: the one thing known about a future holder is that this
module has never been taught how it parks, and the direction that cannot cause
an un-parked rig is the direction that does not kill.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import structlog

from softae.core.campaign_discovery import parse_run_claim
from softae.core.campaign_events import (
    CONTROL_PRE_EXISTING,
    CONTROL_STALE,
    EventCursor,
    ack_answers_request,
    read_events,
    write_control_request,
)
from softae.core.preflight import EIS_MEASURED_S_PER_CHANNEL
from softae.core.safe_park import SafeParkResult, safe_park_async
from softae.gui.estop_kinds import LADDER_KINDS, kind_noun
from softae.gui.estop_target import (
    FOLLOW_GONE,
    FOLLOW_OTHER,
    FOLLOW_SAME,
    ClaimFollower,
    append_record,
    recovery_line,
    stamped_at_or_after,
)

logger = structlog.get_logger(__name__)

#: Rung 2's budget: the campaign's 1 s control poll plus slack. See the module
#: docstring — an expiry here is evidence about the *watcher*, not about speed.
T1_ACK_S = 15.0

#: Rung 3's budget: control poll + a 60 s hold poll + ``safe_park``'s own Modbus
#: retry window ≈ 101 s, rounded up. "It should be here by now", not "it failed".
T2_PARK_S = 120.0

#: The reason stamped on the abort request, and on the park rung 4 performs.
ESTOP_REASON = "operator E-Stop"

#: Ack outcomes the ladder routes on. Mirrors ``autonomous_loop.CONTROL_APPLIED``
#: / ``CONTROL_ENDED`` (a test keeps them equal; that module is not imported here).
OUTCOME_APPLIED = "applied"
OUTCOME_ENDED = "ended"
#: Answers that mean "your request predates my watcher" — re-sent once, with a
#: higher seq the watcher will obey.
OUTCOMES_REISSUE = (CONTROL_PRE_EXISTING, CONTROL_STALE)

#: Who the takeover's park records name, so a reader can tell them from the run's.
TAKEOVER_BY = "gui_takeover"

#: The slowest per-channel EIS sweep that can be in flight when an abort lands —
#: the bound the takeover offer states, because T2 is not one.
_EIS_PRESET, _EIS_S = max(EIS_MEASURED_S_PER_CHANNEL.items(), key=lambda kv: kv[1])
EIS_IN_FLIGHT_NOTE = (
    f"A spectrum already being measured finishes first — up to "
    f"{math.ceil(_EIS_S)} s per channel on the {_EIS_PRESET} preset.")

#: Rung 1 has been written; waiting for the run to acknowledge it.
STATE_AWAITING_ACK = "awaiting_ack"
#: Acknowledged, and waiting for the park the abort should produce.
STATE_AWAITING_PARK = "awaiting_park"
#: Answered ``ended``: this stage will not park. Waiting for the holder to leave
#: or for a later stage to carry the abort (a superseding ``applied``).
STATE_AWAITING_END = "awaiting_end"
#: The process the press was aimed at no longer holds the rig. Terminal, and it
#: offers nothing: there is no process left to stop, and the PID may be reused.
STATE_HOLDER_GONE = "holder_gone"
#: T1 expired with no ack. Rung 3 is *offered*, not entered.
STATE_OFFERED_WAIT = "offered_wait"
#: T2 expired with no park. Rung 4 is *offered*, not performed.
STATE_OFFERED_TAKEOVER = "offered_takeover"
#: The campaign parked. Terminal, and the outcome this ladder wants.
STATE_PARKED = "parked"
#: Acknowledged, and this machine can go no further — the cross-host terminal.
STATE_ACKED_ONLY = "acked_only"
#: No rung remains that this process may reach. The cross-host dead end.
STATE_EXHAUSTED = "exhausted"
#: Rung 4 ran. Terminal.
STATE_TAKEN_OVER = "taken_over"
#: Nothing pressed yet.
STATE_IDLE = "idle"

#: What the operator is told in each state, and what the next act would be.
#: Written here rather than in the dialog so the sentences are testable and so a
#: second surface cannot invent a softer one. Templates: ``{noun}`` is the
#: current holder's kind word ("campaign", "adoption read", "chain"…),
#: ``{outcome}`` the ack's outcome, ``{park}`` whether a park record was seen.
STATE_NOTES: dict[str, str] = {
    STATE_IDLE: "Nothing has been requested yet.",
    STATE_AWAITING_ACK: (
        "Abort written. Waiting for the {noun} to acknowledge it — it polls "
        "once a second."
    ),
    STATE_AWAITING_PARK: (
        "The {noun} acknowledged the abort. Waiting for it to park the rig: a "
        "step already running finishes first, so this is normally where the time "
        "goes."
    ),
    STATE_AWAITING_END: (
        "The {noun} answered that it had already ended, so this stage will not "
        "park. Waiting for it to release the rig, or for a later stage to carry "
        "the abort. If it was already stopping from an earlier abort, that park "
        "may still arrive."
    ),
    STATE_OFFERED_WAIT: (
        "NO ACKNOWLEDGEMENT. The {noun} has not read the request, which means "
        "the watcher is not running — a wrong run directory, a wedged loop, or a "
        "dead process behind a live-looking lock. Waiting longer is still "
        "reasonable; taking the rig is the other answer."
    ),
    STATE_OFFERED_TAKEOVER: (
        "NO PARK RECORD. The {noun} was asked to stop and has not reported "
        f"parking. {EIS_IN_FLIGHT_NOTE} Take the rig only if it is wedged rather "
        "than working — check the elapsed time and the last event line first."
    ),
    STATE_PARKED: "The {noun} parked the rig. Its own sessions issued the stop.",
    STATE_ACKED_ONLY: (
        "The {noun} answered the abort ('{outcome}'). Nothing further can be "
        "done from this machine — the sessions are on another host."
    ),
    STATE_EXHAUSTED: (
        "No acknowledgement, and no rung left: the {noun} is on another host, "
        "so this process can neither check its PID nor reach its instruments. "
        "Stop it at that machine."
    ),
    STATE_TAKEN_OVER: "The rig was taken from the {noun} and parked from here.",
    STATE_HOLDER_GONE: (
        "The {noun} the abort was sent to no longer holds the rig — it exited, "
        "or another process holds it now. {park} Nothing is offered: there is no "
        "process left to stop, and its process id may already belong to "
        "something else. If the rig is not parked, park it by hand at the "
        "instruments."
    ),
}

#: :data:`STATE_HOLDER_GONE`'s ``{park}``, by what the stream showed.
PARK_SEEN = "Its park record was seen."
PARK_NOT_SEEN = "NO PARK RECORD was seen — the rig may be un-parked."

#: :data:`STATE_OFFERED_WAIT` when it was reached by an answer, not by silence.
NOTE_REFUSED_ACK = (
    "The {noun} answered the abort '{outcome}' and did not act on it. Waiting "
    "longer is still reasonable; taking the rig is the other answer."
)

#: Shown instead of :data:`STATE_NOTES`' idle line when a controllable run holds
#: the rig but published no run directory. There is nowhere to write an abort and
#: no stream to follow, so the ladder opens at its last rung rather than
#: pretending to have asked. It is still a run that may not park itself.
NOTE_NO_CHANNEL = (
    "The {noun} that holds the rig published no run directory, so it reads no "
    "control file and there is nothing to request: rungs 1-3 do not exist here. "
    "The only act left is taking the rig, which is manual and confirmed — it is "
    "not something this window will do on its own."
)

#: …and when that run is also on another machine, there is no act left.
NOTE_NOTHING_REACHABLE = (
    "The {noun} that holds the rig is on another machine and published no run "
    "directory. This window can neither ask it to stop nor reach its "
    "instruments. Stop it at that machine."
)

#: The press found no holder: the run ended and released the rig, or the lock
#: could not be read. Either way there is nothing to ask and no one to stop.
NOTE_NO_HOLDER = (
    "No process holds the rig now — the run has ended and released it, or the "
    "rig lock could not be read. There is nothing to ask and no process to stop. "
    "If the rig is not parked, park it by hand at the instruments."
)

#: A ``gui:`` holder. **Not** a refusal note — a routing note: it names the act
#: that works. The stop this window cannot perform is one the *other* window
#: performs perfectly, and closing that window parks the rig on the way out,
#: which is the whole reason terminating it would be worse than useless.
NOTE_HOLDER_IS_A_WINDOW = (
    "ANOTHER SOFTAE WINDOW holds the rig — not a campaign. That window opened "
    "the instrument sessions, so its own E-Stop is the one that can park them; "
    "this window holds none and will not terminate it.\n\n"
    "Closing that window parks the rig on its way out. Terminating it does NOT: "
    "no closeEvent runs, so the heater stays at its setpoint, the lamp stays on "
    "and the dispenser head stays where it is.\n\n"
    "Go to that window and press its E-Stop, or close it. If it has stopped "
    "responding, park the rig by hand at the instruments."
)

#: Any other non-campaign holder — an HT workflow, a ``tool:`` claim, a lock this
#: window could not read, a kind that does not exist yet. It publishes no event
#: stream, so the wedged-versus-working judgement rung 4 asks of the operator has
#: no evidence behind it, and this window does not know how that process parks.
NOTE_HOLDER_IS_NOT_A_CAMPAIGN = (
    "The rig is held by something that is not a campaign. It publishes no event "
    "stream and reads no control file, so there is nothing to ask it and nothing "
    "to judge it by — and this window does not know whether it parks the rig "
    "when it stops.\n\n"
    "So no rung is offered here: terminating a process instead of stopping it "
    "leaves the rig un-parked. Stop it where it runs, or park the rig by hand at "
    "the instruments."
)

#: The states a timeout can put the ladder into. Nothing leaves one of these
#: except an operator act — asserted by the tests, and the reason they are named.
OFFERED_STATES = (STATE_OFFERED_WAIT, STATE_OFFERED_TAKEOVER)

#: Terminal states: the ladder stops polling the clock in them.
TERMINAL_STATES = (
    STATE_PARKED, STATE_ACKED_ONLY, STATE_EXHAUSTED, STATE_TAKEN_OVER,
    STATE_HOLDER_GONE)


#: The campaign kind — one of the :data:`~softae.gui.estop_kinds.LADDER_KINDS`.
KIND_CAMPAIGN = "campaign"

#: A desktop window's claim (``core.rig_session.DESKTOP_SESSION`` = ``gui:desktop``).
#: Never killable: it parks on close, and it publishes nothing to judge.
KIND_GUI = "gui"


def holder_kind(lock: Any) -> str:
    """The ``<kind>`` of a rig lock's ``what``, **exactly**. ``""`` when it has none.

    The grammar is ``<kind>:<name>:<run_id>``, documented by
    :mod:`softae.core.rig_session`; ``campaign:<name>:<run_id>`` and
    ``gui:desktop`` are the shipped instances, with ``tool:eis-validate:<id>``
    and ``tool:env-hold:<id>`` alongside them. The executor's
    ``workflow '<name>'`` predates the grammar and carries no colon, so it has no
    kind — and ``""`` is the right answer for it: *unknown*, which is what a
    missing lock (``None``) also returns.

    No case folding and no stripping: discovery's
    :func:`~softae.core.campaign_discovery.parse_run_claim` matches exactly, and
    a ``Campaign:`` this module treated as eligible would be a run the
    Pause/Abort bar cannot find — kill-only, the worst shape (spec D5).
    """
    claim = parse_run_claim(getattr(lock, "what", "") if lock is not None else "")
    if claim is not None:
        return claim.kind
    kind, separator, _ = str(getattr(lock, "what", "") or "").partition(":")
    return kind if separator else ""


def holder_noun(kind: str) -> str:
    """How a header names the holder when the run has no identity of its own."""
    if kind == KIND_GUI:
        return "Another softae window"
    noun = kind_noun(kind, default="")
    return f"The {noun}" if noun else "The process"


def reachable_rungs(
    *, run_dir: str | None, cross_host: bool, kind: str
) -> tuple[int, ...]:
    """Which rungs a press can ever enter, from the three facts that decide it.

    A module function rather than only a property, because the **button** must
    answer this before it is pressed and the **ladder** must answer it while it
    is climbing. Two copies of the rule is how a red button comes to promise a
    rung the machinery behind it cannot take.

    *kind* is required rather than defaulted, and deliberately: a default in
    either direction is a rule a caller can forget, and forgetting it one way
    offers a kill against a holder nobody classified.

    ================================  ==============  ===========================
    Holder (a kind in LADDER_KINDS)   Rungs           Why
    ================================  ==============  ===========================
    this host                         ``(1,2,3,4)``   the full ladder
    another host                      ``(1,2)``       its lock reads as alive by
                                                      design, so there is no PID
                                                      here to check or stop, and
                                                      the sessions are on a
                                                      machine we cannot reach
    no run directory                  ``(4,)``        nothing to ask, but it may
                                                      be unable to park itself,
                                                      and nothing else can reach
                                                      it
    any kind not in the table         ``()``          a window parks on close and
                                                      publishes nothing to judge;
                                                      a workflow, a tool or an
                                                      unknown kind publishes
                                                      nothing to judge either.
                                                      The kill's two
                                                      justifications both fail,
                                                      so it is not offered
    ================================  ==============  ===========================

    Rung 4 is dropped wherever the table's ``takeover`` is false.
    """
    entry = LADDER_KINDS.get(kind)
    if entry is None:
        return ()
    requestable = run_dir is not None
    if cross_host:
        return (1, 2) if requestable else ()
    if requestable:
        return (1, 2, 3, 4) if entry.takeover else (1, 2, 3)
    return (4,) if entry.takeover else ()


def session_report(result: Any) -> dict[str, bool] | None:
    """``connect_all``'s ``{name: opened}``, or ``None`` when none was reported.

    :meth:`softae.server.manager.InstrumentManager.connect_all` **never raises**
    — it catches each instrument's failure and returns ``{name: success}``. So
    "the coroutine returned" is not the question a takeover has to answer and
    never was; "did any port open" is, and only the dict answers it.

    ``None`` means *not reported*, which is distinct from "nothing opened": an
    injected connector may legitimately return nothing at all, and a report that
    guessed in either direction from that silence would be the same defect this
    function exists to remove.
    """
    if isinstance(result, dict):
        return {str(name): bool(opened) for name, opened in result.items()}
    return None


def terminate_pid(pid: int) -> bool:
    """Terminate exactly one process, **by number**. Whether it was signalled.

    The signature is the safety property: this takes an ``int``, so there is no
    argument that could name ``python.exe``. ``taskkill /IM``, ``pkill``,
    ``killall`` and ``Get-Process <name> | Stop-Process`` are forbidden here
    without exception — on this machine the operator's GUI, the VS Code extension
    hosts and pytest share one interpreter and one virtualenv, and only the
    command line separates them.

    Two refusals, both unconditional:

    * a PID at or below zero is not a process, and on POSIX a non-positive
      argument to ``kill`` is a *broadcast* — the one way this function could
      become the thing it exists to prevent;
    * this process's own PID, because the window asking is not the one to stop.
    """
    pid = int(pid)
    if pid <= 0:
        logger.warning("estop_terminate_refused", pid=pid,
                       msg="not a process id — nothing was signalled")
        return False
    if pid == os.getpid():
        logger.warning("estop_terminate_refused", pid=pid,
                       msg="that is this window; refusing to terminate ourselves")
        return False

    logger.warning("estop_terminate_pid", pid=pid,
                   msg="operator took the rig — terminating the recorded PID only")
    if os.name == "nt":
        import ctypes

        PROCESS_TERMINATE = 0x0001
        kernel32 = ctypes.windll.kernel32       # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if not handle:
            logger.warning("estop_terminate_unreachable", pid=pid,
                           msg="could not open the process — already gone, or "
                               "owned by another user")
            return False
        try:
            return bool(kernel32.TerminateProcess(handle, 1))
        finally:
            kernel32.CloseHandle(handle)

    import signal

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        logger.warning("estop_terminate_failed", pid=pid, exc_info=True)
        return False
    return True


@dataclass(frozen=True)
class TakeoverResult:
    """What rung 4 actually did — or why it did nothing.

    ``refused`` is the important field: it is set whenever the gate declined, and
    a gate that declines silently is indistinguishable from one that fired.
    """

    refused: str = ""
    broke_lock: bool = False
    terminated: bool = False
    #: Whether **at least one instrument session is known to have opened**. Not
    #: "the connect returned": ``connect_all`` always returns, so that would be
    #: ``True`` on a rig where every port was still held by the process rung 4
    #: had just terminated. Derived from :data:`sessions`.
    connected: bool = False
    #: What ``connect_all`` reported, per instrument. ``None`` when it reported
    #: nothing — see :func:`session_report`.
    sessions: dict[str, bool] | None = None
    claimed: bool = False
    park: SafeParkResult | None = None
    #: Every step attempted, in order. The ordering property rung 4 depends on —
    #: connect *before* park — is asserted against this.
    steps: tuple[str, ...] = field(default_factory=tuple)
    #: The holder's kind word, for the report ("adoption read", "chain"…).
    noun: str = ""
    #: The run directories that received ``park``/``safe_park`` records
    #: (``by: gui_takeover``). Empty when the park commanded nothing.
    records: tuple[str, ...] = ()
    #: The command that finishes the job for this kind, or ``""``.
    recovery: str = ""

    @property
    def performed(self) -> bool:
        return not self.refused

    def headline(self) -> tuple[str, bool]:
        """The park's verdict, or the refusal. ``(text, severe)``.

        Delegated to :meth:`~softae.core.safe_park.SafeParkResult.headline` so
        the takeover's report and every other park's are chosen by one rule — in
        particular so a takeover whose connect failed is headed *"NOTHING WAS
        COMMANDED"* rather than reported as a stop.
        """
        if self.refused:
            return f"The rig was NOT taken: {self.refused}", True
        if self.park is None:
            return "The rig was taken, but no park was attempted.", True
        return self.park.headline()

    def describe(self) -> str:
        """What each step did, then the park's own account of itself."""
        if self.refused:
            return self.refused
        lines = [
            f"rig lock broken: {'yes' if self.broke_lock else 'no'}",
            f"{self.noun or 'holder'} process terminated: "
            f"{'yes' if self.terminated else 'no'}",
            f"rig claimed by this window: {'yes' if self.claimed else 'no'}",
            f"instrument sessions opened: {self.sessions_line()}",
            "park records written to: " + (
                ", ".join(self.records) if self.records
                else "none — the park commanded nothing, or there was no run "
                     "directory"),
        ]
        if self.recovery:
            lines.append(f"to finish the job: {self.recovery}")
        if self.park is not None:
            lines.append("")
            lines.append(self.park.describe())
        return "\n".join(lines)

    def sessions_line(self) -> str:
        """The connect's outcome as a **count**, because a yes/no was not evidence.

        This line used to read ``yes`` whenever the coroutine returned, which on
        the real rig it always does — so it read ``yes`` after a takeover that
        opened nothing. Counting the dict makes the interesting case visible too:
        a partial connect, where some ports came back after the kill and some did
        not, is a park that reaches only half the rig.
        """
        if self.sessions is None:
            return ("NOT REPORTED — the connect returned no per-instrument "
                    "result; read the park below, not this line")
        opened = sorted(name for name, ok in self.sessions.items() if ok)
        failed = sorted(name for name, ok in self.sessions.items() if not ok)
        if not opened:
            return f"NONE — 0 of {len(self.sessions)} opened"
        line = f"{len(opened)} of {len(self.sessions)}"
        return f"{line} — FAILED: {', '.join(failed)}" if failed else line


@dataclass
class _Channel:
    """One run directory the ladder reads, and the abort it wrote there."""

    path: str
    #: Opened by following the holder, after the press: its cursor was cut late,
    #: so park records in it count by timestamp instead (spec A3).
    followed: bool = False
    cursor: EventCursor | None = None
    request: Any = None
    #: An ``ignored_*`` answer here was already answered with a fresh request.
    reissued: bool = False


class EstopLadder:
    """One press of an attached window's E-Stop, and everything it can escalate to.

    Headless on purpose — no Qt anywhere in here — so the rule that matters most
    ("no timer path reaches the kill") is testable on an injected clock without a
    window, and so a script could reuse the same guarantee.

    Parameters
    ----------
    run_dir
        The campaign's run directory, from the rig lock's ``log_path``. ``None``
        when the holder publishes no control channel: rungs 1–3 are then
        unreachable and :attr:`reachable_rungs` says so.
    lock
        The :class:`~softae.core.run_lock.RunLock` behind the attach decision.
        Rung 4's PID comes from here and from nowhere else — and so does
        :attr:`holder_kind`, which decides whether rung 4 exists at all.
    cross_host
        Whether the holder is on another machine. Forced by the caller from
        ``lock.host`` versus ``socket.gethostname()`` — the same comparison
        ``RunLock.is_alive`` makes — rather than re-derived here, so the button's
        label and this ladder cannot disagree about what a press can reach.
    manager
        This process's instrument manager, for rung 4 only. Rungs 1–3 never
        touch it.
    writer, reader, clock, breaker, terminator, claimer, connector, parker
        Every collaborator with a consequence is injected, which is what lets a
        test drive the whole ladder past both timeouts and then assert that
        *breaker* and *terminator* were never called.
    lock_reader
        Re-reads the rig lock on every poll and before a takeover
        (:class:`~softae.gui.estop_target.ClaimFollower`). ``None`` follows
        nothing; production passes it through :func:`default_ladder_collaborators`.
    recorder, utc_now
        The takeover's park-record writer, and the wall clock the press is
        stamped with (park records in a *followed* directory count only from it).
    """

    def __init__(
        self,
        run_dir: str | None,
        *,
        lock: Any = None,
        cross_host: bool = False,
        campaign: tuple[str, str] | None = None,
        manager: Any = None,
        writer: Callable[..., Any] = write_control_request,
        reader: Callable[..., Any] = read_events,
        clock: Callable[[], float] = time.monotonic,
        breaker: Callable[[], Any] | None = None,
        terminator: Callable[[int], bool] = terminate_pid,
        claimer: Callable[[Any], Any] | None = None,
        connector: Callable[[], Any] | None = None,
        parker: Callable[..., Any] = safe_park_async,
        requested_by: str | None = None,
        lock_reader: Callable[[], Any] | None = None,
        recorder: Callable[..., str] = append_record,
        utc_now: Callable[[], datetime] = lambda: datetime.now(tz=timezone.utc),
    ) -> None:
        self.run_dir = str(run_dir) if run_dir else None
        self.lock = lock
        # Read once, from the lock, so this ladder and the button that opened it
        # classify the holder by one rule and cannot disagree about whether the
        # thing on the rig is killable.
        self.holder_kind = holder_kind(lock)
        self.cross_host = bool(cross_host)
        self.campaign = campaign
        self._manager = manager
        self._writer = writer
        self._reader = reader
        self._clock = clock
        self._breaker = breaker
        self._terminator = terminator
        self._claimer = claimer
        self._connector = connector
        self._parker = parker
        self._recorder = recorder
        self._utc_now = utc_now
        self._requested_by = requested_by or f"softae GUI E-Stop (pid {os.getpid()})"
        self._follower = (ClaimFollower(lock, self.run_dir, lock_reader)
                          if lock_reader is not None else None)

        self._state = STATE_IDLE
        self._dirs: dict[str, _Channel] = {}
        self._pressed_at: datetime | None = None
        self._request: Any = None
        self._rung_started_at: float | None = None
        self._ack: dict[str, Any] | None = None
        self._applied = False
        self._saw_park = False
        self._saw_safe_park = False
        self._park_record: dict[str, Any] | None = None
        self._last_record: dict[str, Any] | None = None

    # ── What a press can reach, known before it happens ──────────────────────

    @property
    def reachable_rungs(self) -> tuple[int, ...]:
        """Which rungs this ladder may ever enter. Fixed at construction.

        The rule is :func:`reachable_rungs`, shared with the button so the label
        the operator read and the ladder they are now watching cannot disagree.
        """
        return reachable_rungs(run_dir=self.run_dir, cross_host=self.cross_host,
                               kind=self.holder_kind)

    @property
    def state(self) -> str:
        return self._state

    @property
    def noun(self) -> str:
        """The holder's kind word, following the **current** lock — so a chain
        reads "campaign" during its campaign stage (spec A5)."""
        current = self._follower.lock if self._follower is not None else self.lock
        return kind_noun(holder_kind(current), default="process")

    @property
    def note(self) -> str:
        """The operator-facing sentence for the current state."""
        return self._note_template().format(
            noun=self.noun,
            outcome=(self._ack or {}).get("outcome", "?"),
            park=PARK_SEEN if self._saw_park and self._saw_safe_park else PARK_NOT_SEEN)

    def _note_template(self) -> str:
        if self._state == STATE_OFFERED_WAIT and self._ack is not None:
            return NOTE_REFUSED_ACK
        if self._state != STATE_IDLE:
            return STATE_NOTES.get(self._state, self._state)
        if not self.reachable_rungs:
            return self._nothing_to_offer_note()
        if self.run_dir is None:
            return NOTE_NO_CHANNEL
        return STATE_NOTES[STATE_IDLE]

    def _nothing_to_offer_note(self) -> str:
        """Why no rung is on offer — and, for a window, where the stop *is*."""
        if self.lock is None:
            return NOTE_NO_HOLDER
        if self.holder_kind == KIND_GUI:
            return NOTE_HOLDER_IS_A_WINDOW
        if self.holder_kind not in LADDER_KINDS:
            return NOTE_HOLDER_IS_NOT_A_CAMPAIGN
        return NOTE_NOTHING_REACHABLE

    @property
    def request(self) -> Any:
        """The abort request rung 1 wrote, or ``None``."""
        return self._request

    @property
    def ack(self) -> dict[str, Any] | None:
        """The ``control_ack`` that answered rung 1, or ``None``."""
        return self._ack

    @property
    def park_record(self) -> dict[str, Any] | None:
        """The campaign's ``safe_park`` record, once it lands."""
        return self._park_record

    @property
    def elapsed_s(self) -> float:
        """How long the current rung has been waiting.

        Shown throughout, because *elapsed time beside the newest event line* is
        what lets an operator tell "still working" from "wedged" — the same
        discipline CLAUDE.md §5 requires of a human deciding whether to kill a
        process, offered to the person who has to decide it here.
        """
        if self._rung_started_at is None:
            return 0.0
        return max(0.0, self._clock() - self._rung_started_at)

    @property
    def budget_s(self) -> float | None:
        """The current rung's budget, or ``None`` where waiting is not timed."""
        if self._state == STATE_AWAITING_ACK:
            return T1_ACK_S
        if self._state in (STATE_AWAITING_PARK, STATE_AWAITING_END):
            return T2_PARK_S
        return None

    @property
    def last_event_line(self) -> str:
        """The newest record of ``events.jsonl``, on one line.

        Deliberately the *raw* record rather than a gloss: this is shown next to
        the elapsed clock so a wedged campaign can be told from a busy one, and
        an interpretation layer is exactly what could hide the difference.
        """
        record = self._last_record
        if record is None:
            return "(no events read yet)"
        rest = {k: v for k, v in record.items() if k not in ("ts", "type")}
        try:
            detail = json.dumps(rest, default=str)
        except Exception:              # pragma: no cover - defensive
            detail = str(rest)
        if len(detail) > 200:
            detail = detail[:197] + "…"
        return f"{record.get('ts', '?')}  {record.get('type', '?')}  {detail}"

    @property
    def may_advance(self) -> bool:
        """Whether the operator may enter rung 3 from here."""
        return self._state == STATE_OFFERED_WAIT and 3 in self.reachable_rungs

    @property
    def may_take_over(self) -> bool:
        """Whether the operator may perform rung 4 from here.

        ``True`` in exactly two places, and **only against a declared kind**:
        after rung 3's budget expired, and from the outset when such a run holds
        the rig with no run directory (nothing to request, so nothing to escalate
        *through*). Never as a consequence of a poll, and never once the holder
        has gone (:data:`STATE_HOLDER_GONE` is terminal).

        The kind gate is the first line, through :attr:`reachable_rungs`, and it
        is the single choke point: a window, a workflow, a tool or an unknown
        holder can reach this by no path, driven past both budgets or not.
        """
        if 4 not in self.reachable_rungs:
            return False
        if self._state == STATE_OFFERED_TAKEOVER:
            return True
        return self._state == STATE_IDLE and self.run_dir is None

    @property
    def takeover_pid(self) -> int:
        """The one PID rung 4 may terminate. ``0`` when there is none."""
        try:
            return int(getattr(self.lock, "pid", 0) or 0)
        except (TypeError, ValueError):
            return 0

    # ── Rung 1 ───────────────────────────────────────────────────────────────

    def start(self) -> Any:
        """Write the abort and begin waiting for the ack. Raises if the write fails.

        Raising rather than degrading is
        :func:`~softae.core.campaign_events.write_control_request`'s deliberate
        contract and it is right here too: the write is the operator's only
        evidence that a red button did anything, so a failure is the one failure
        they must see.

        The cursor is snapshotted **before** the write, so an ack already on disk
        — the previous operator's, or an answer to the CLI — can never be
        mistaken for the answer to this press. The same snapshot is why rung 3
        cannot be satisfied by history: this reads the run's whole past and keeps
        **only the newest line for display**, deliberately not the ``park`` and
        ``safe_park`` flags. A campaign that parked once already, recovered and
        carried on would otherwise answer rung 3 the instant it was entered, with
        a record written hours before the operator's press.
        """
        if self.run_dir is None:
            raise RuntimeError(
                "There is no run to ask: whatever holds the rig published no run "
                "directory, so there is nowhere to write an abort.")
        self._pressed_at = self._utc_now()
        channel = self._dirs[self.run_dir] = _Channel(self.run_dir)
        events, channel.cursor = self._reader(self.run_dir)
        for record in events:
            if record.get("ts"):
                self._last_record = record
        self._send(channel)
        self._enter(STATE_AWAITING_ACK)
        return self._request

    def _send(self, channel: _Channel) -> Any:
        """Write an abort into *channel*; it becomes the request its acks answer."""
        channel.request = self._request = self._writer(
            channel.path, "abort", reason=ESTOP_REASON,
            requested_by=self._requested_by)
        self._ack = None
        logger.warning("estop_abort_requested", run_dir=channel.path,
                       seq=getattr(channel.request, "seq", None))
        return channel.request

    # ── Rungs 2 and 3: waiting, and the offers a budget produces ─────────────

    def poll(self) -> str:
        """Fold in whatever is new, apply the current rung's budget, return the state.

        **This method cannot reach rung 4, and cannot enter rung 3 either.** Both
        transitions out of an ``offered_*`` state are operator acts
        (:meth:`advance`, :meth:`take_over`); all a budget expiry does here is
        change which offer is on screen. Never raises: a run directory that
        vanished mid-wait leaves the last known state standing, which is honest —
        the run was doing that when we last heard, and the elapsed clock is what
        says we have not heard since.
        """
        if self._state == STATE_IDLE:
            return self._poll_idle()
        if self._state in TERMINAL_STATES:
            return self._state
        status = self._follow()
        for channel in list(self._dirs.values()):
            self._read(channel)

        if self._saw_park and self._saw_safe_park:
            # The run parked — whichever rung we were on, and whichever offer was
            # on screen. **An offer withdraws itself the moment the thing it
            # exists for happens.** A takeover offer left standing after a late
            # park is an invitation to kill a process that has already done what
            # it was asked, which is the same mistake as auto-advancing with the
            # operator's hand on the button instead of a timer's.
            return self._enter(STATE_PARKED)
        if status in (FOLLOW_GONE, FOLLOW_OTHER):
            # The process we asked is not the one holding the rig any more. Its
            # PID may already name something else: nothing here may offer to
            # terminate it (spec P2).
            return self._enter(STATE_HOLDER_GONE)

        if self._state == STATE_AWAITING_ACK and self.elapsed_s >= T1_ACK_S:
            self._enter(STATE_OFFERED_WAIT if 3 in self.reachable_rungs
                        else STATE_EXHAUSTED)
        elif (self._state in (STATE_AWAITING_PARK, STATE_AWAITING_END)
              and self.elapsed_s >= T2_PARK_S):
            self._enter(STATE_OFFERED_TAKEOVER)
        return self._state

    def _poll_idle(self) -> str:
        """Only the no-channel ladder waits in IDLE with an offer on screen, and
        that offer withdraws itself once the holder has gone."""
        if self._follower is not None and self.may_take_over:
            status, _ = self._follower.check()
            if status in (FOLLOW_GONE, FOLLOW_OTHER):
                return self._enter(STATE_HOLDER_GONE)
        return self._state

    def _follow(self) -> str:
        """Re-read the lock; open any directory the same holder has moved into."""
        if self._follower is None:
            return FOLLOW_SAME
        status, new_dir = self._follower.check()
        if new_dir is not None:
            self._open_followed(new_dir)
        return status

    def _open_followed(self, path: str) -> None:
        """Read its history (park records count from the press), then — unless
        an ``applied`` ack has already been seen — send the abort there, once."""
        channel = self._dirs[path] = _Channel(path, followed=True)
        self._read(channel)
        if self._applied:
            return
        try:
            self._send(channel)
        except Exception:
            logger.warning("estop_follow_write_failed", run_dir=path, exc_info=True)
            return
        self._enter(STATE_AWAITING_ACK, restart=True)

    def advance(self) -> str:
        """Operator act: take the offered rung 3 and keep waiting for the park."""
        if not self.may_advance:
            return self._state
        self._enter(STATE_AWAITING_PARK)
        return self._state

    def _read(self, channel: _Channel) -> None:
        try:
            events, channel.cursor = self._reader(channel.path, cursor=channel.cursor)
        except Exception:
            logger.warning("estop_ladder_poll_failed", run_dir=channel.path)
            return
        for record in events:
            if record.get("ts"):
                self._last_record = record
            kind = record.get("type")
            if kind == "control_ack":
                if channel.request is not None and ack_answers_request(
                        record, channel.request):
                    self._route(channel, record)
            elif kind in ("park", "safe_park") and self._counts(channel, record):
                if kind == "park":
                    self._saw_park = True
                else:
                    self._saw_safe_park = True
                    self._park_record = record

    def _counts(self, channel: _Channel, record: dict[str, Any]) -> bool:
        """A park counts after our cursor in the pressed directory, or — in a
        followed one, whose cursor was cut later — from the press time on."""
        if not channel.followed:
            return True
        return self._pressed_at is not None and stamped_at_or_after(
            record, self._pressed_at)

    def _route(self, channel: _Channel, ack: dict[str, Any]) -> None:
        """The ack's **outcome** decides the next state (spec A4).

        Only ``applied`` is progress toward a park. ``ended`` says this stage
        will not park; ``ignored_*`` says the request predates the watcher and is
        re-sent once; anything else is named to the operator as a refusal.
        """
        outcome = str(ack.get("outcome") or "")
        logger.warning("estop_abort_acknowledged", outcome=outcome,
                       run_dir=channel.path)
        if self._applied:
            return                     # a park is already owed; nothing to add
        if outcome == OUTCOME_APPLIED:
            self._applied, self._ack = True, ack
            self._enter(STATE_AWAITING_PARK if 3 in self.reachable_rungs
                        else STATE_ACKED_ONLY)
        elif self._state == STATE_AWAITING_END:
            return                     # only a (carried) `applied` supersedes it
        elif outcome in OUTCOMES_REISSUE and not channel.reissued:
            channel.reissued = True
            try:
                self._send(channel)
            except Exception:
                logger.warning("estop_reissue_failed", run_dir=channel.path,
                               exc_info=True)
                return
            self._enter(STATE_AWAITING_ACK, restart=True)
        else:
            self._ack = ack
            if 3 not in self.reachable_rungs:
                self._enter(STATE_ACKED_ONLY)
            else:
                self._enter(STATE_AWAITING_END if outcome == OUTCOME_ENDED
                            else STATE_OFFERED_WAIT)

    def _enter(self, state: str, *, restart: bool = False) -> str:
        if state != self._state or restart:
            logger.info("estop_ladder_state", was=self._state, now=state)
            self._state = state
            self._rung_started_at = self._clock()
        return self._state

    # ── Rung 4: never automatic, and never by image name ─────────────────────

    async def take_over(self, *, confirmed: bool) -> TakeoverResult:
        """Break the lock, terminate the recorded PID, connect, park. In that order.

        Three gates, and each refuses rather than proceeding:

        * the ladder must be *offering* rung 4 (:attr:`may_take_over`), which no
          poll can bring about;
        * *confirmed* must be ``True`` — the caller's evidence that a human read
          ``lock.describe()`` and typed the PID back;
        * the lock must carry a PID this process is allowed to signal, which
          :func:`terminate_pid` checks again on its own account.

        **The connect precedes the park and that ordering is the point.** A park
        against a manager with nothing connected files every subsystem under
        ``skipped``, raises nothing, and reports ``ok`` — so parking first would
        produce a reassuring result about a rig this process had not yet spoken
        to. The claim sits between them because ``rig_session`` rules that
        whoever opens the ports is who holds the lock; it is best-effort, because
        bookkeeping must never be what stops a stop.
        """
        if not self.may_take_over:
            return TakeoverResult(refused=self._why_not_offered())
        if not confirmed:
            return TakeoverResult(refused="the operator did not confirm it.")
        changed = self._holder_changed()
        if changed:
            return TakeoverResult(refused=changed)

        pid = self.takeover_pid
        steps: list[str] = []
        logger.warning(
            "estop_takeover_begin", pid=pid,
            what=getattr(self.lock, "what", ""),
            started_at=getattr(self.lock, "started_at", ""),
            msg=f"operator took the rig from the {self.noun} after the E-Stop "
                "ladder reached its last rung")

        broke = self._call(self._breaker, steps, "break_lock") is not None
        terminated = bool(self._call(
            self._terminator, steps, "terminate", pid) if pid else False)
        claimed = self._call(self._claimer, steps, "claim", self._manager) is not None

        sessions: dict[str, bool] | None = None
        try:
            steps.append("connect")
            sessions = session_report(await self._connect())
        except Exception:
            # Not fatal: some ports may have opened, and a park across a
            # partially connected rig is worth strictly more than no park.
            # `SafeParkResult` reports exactly how far it got.
            logger.warning("estop_takeover_connect_failed", exc_info=True,
                           msg="the connect raised — no port is known to be open")
        connected = bool(sessions) and any(sessions.values())
        self._log_connect(sessions, connected)

        steps.append("park")
        park = await self._parker(
            self._manager, reason=f"{ESTOP_REASON} — takeover", retract_head=None)
        records, park_utc = self._write_park_records(park)

        self._enter(STATE_TAKEN_OVER)
        current = self._follower.lock if self._follower is not None else self.lock
        return TakeoverResult(
            broke_lock=broke, terminated=terminated, connected=connected,
            sessions=sessions, claimed=claimed, park=park, steps=tuple(steps),
            noun=self.noun, records=records,
            recovery=recovery_line(current, self._run_dirs(), park_utc))

    def _holder_changed(self) -> str:
        """Why the lock no longer names the process this ladder asked; ``""`` if it does.

        ``break_run_lock`` breaks **whoever** holds the lock (spec D3), so the
        identity is checked here, immediately before it. An unreadable lock
        refuses too: the PID cannot be vouched for.
        """
        if self._follower is None:
            return ""
        status, _ = self._follower.check()
        if status == FOLLOW_SAME:
            return ""
        if status in (FOLLOW_GONE, FOLLOW_OTHER):
            self._enter(STATE_HOLDER_GONE)
            return (f"the {self.noun} this E-Stop asked no longer holds the rig — "
                    "it exited, or another process holds it now — so its process "
                    "id may belong to something else. Nothing was touched.")
        return (f"the rig lock could not be re-read, so this window cannot "
                f"confirm the process id still belongs to the {self.noun}. "
                "Nothing was touched.")

    def _run_dirs(self) -> list[str]:
        if self._follower is not None:
            return list(self._follower.dirs)
        return [self.run_dir] if self.run_dir else []

    def _write_park_records(self, park: Any) -> tuple[tuple[str, ...], str]:
        """``park`` + ``safe_park`` (``by: gui_takeover``) into every followed dir.

        Only when the park commanded something: a ``park`` record is what the
        chain's recovery reads as the end of the cure (``--anneal-ended-utc``),
        and a park that reached no heater did not end it.
        """
        if park is None or not getattr(park, "actions", None):
            return (), ""
        written: list[str] = []
        park_utc = ""
        for path in self._run_dirs():
            ts = self._recorder(path, "park", reason=f"{ESTOP_REASON} — takeover",
                                by=TAKEOVER_BY)
            self._recorder(path, "safe_park", by=TAKEOVER_BY, ok=park.ok,
                           actions=list(park.actions), errors=list(park.errors),
                           skipped=list(park.skipped))
            if ts:
                written.append(path)
                park_utc = park_utc or ts
        return tuple(written), park_utc

    @staticmethod
    def _log_connect(sessions: dict[str, bool] | None, connected: bool) -> None:
        """Say what the connect actually did, on the shape production produces.

        The all-``False`` dict is the rung-4 failure the bench procedure exists
        to hunt: Windows need not release a COM/HID handle the instant
        ``TerminateProcess`` returns, so "killed the campaign, connected nothing,
        parked nothing" is a real outcome — and until now it logged nothing at
        all, because the only failure path was an exception the production
        manager cannot raise.
        """
        if sessions is None:
            return
        if not connected:
            logger.warning(
                "estop_takeover_connect_failed", sessions=sessions,
                msg="connect_all opened no port — the park that follows will "
                    "command nothing")
        elif not all(sessions.values()):
            logger.warning(
                "estop_takeover_connect_partial", sessions=sessions,
                msg="some ports opened and some did not — the park reaches only "
                    "what opened")

    async def _connect(self) -> Any:
        """Open this process's sessions, and **return what the connect said**."""
        if self._connector is not None:
            result = self._connector()
        else:
            result = self._manager.connect_all()
        if hasattr(result, "__await__"):
            result = await result
        return result

    def _why_not_offered(self) -> str:
        """The refusal, and for a non-campaign holder *where the stop lives*.

        A gate that declines by saying only "not offered" tells the operator
        nothing they can act on — and this gate declines most often in the one
        situation where there is a correct act available in the next window.
        """
        if self.holder_kind == KIND_GUI:
            return (
                "the rig is held by another softae window, not by a campaign. "
                "That window parks the rig when it is closed, and terminating it "
                "would skip the park — go to it and press its E-Stop, or close "
                "it. Nothing was touched.")
        if self.holder_kind not in LADDER_KINDS:
            return (
                "the rig is held by something that is not a campaign, so there "
                "is no event stream to judge it by and no knowing whether it "
                "parks when it stops. Stop it where it runs. Nothing was "
                "touched.")
        return "the ladder is not offering it — nothing was touched."

    def _call(self, fn: Any, steps: list[str], name: str, *args: Any) -> Any:
        """Run one best-effort takeover step, recording that it was attempted.

        ``None`` on absence or failure. Every step here is repair, not the stop
        itself: the park at the end is the safety act, and it must not be
        skippable because a lock file would not unlink.
        """
        if fn is None:
            return None
        steps.append(name)
        try:
            return fn(*args)
        except Exception:
            logger.warning("estop_takeover_step_failed", step=name, exc_info=True)
            return None


def default_ladder_collaborators() -> dict[str, Any]:
    """The production wiring for rung 4 and for following the holder, resolved late.

    Imported inside the function rather than at module scope so this module stays
    importable — and testable — without dragging in the lock and session machinery
    a test has no use for. ``lock_reader`` is here rather than a constructor
    default so a test ladder never reads the machine's real lock by accident.
    """
    from softae.core.rig_session import claim_rig_session
    from softae.core.run_lock import break_run_lock, read_run_lock

    return {"breaker": break_run_lock, "claimer": claim_rig_session,
            "lock_reader": read_run_lock}
