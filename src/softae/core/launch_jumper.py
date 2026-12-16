"""Ask, at launch, whether the reference electrode is tied to the counter electrode.

A jumper left on after a reference session is invisible to the run: every sample
spectrum was stamped ``bridged_by_sample`` whatever was on the connector. So the
launch asks, and the answer becomes the spectrum's ``re_connection`` (spec:
``docs/SubAgent docs/launch_jumper_question_spec.md``, RULED 2026-12-15).

**Provenance, not physics, under the shipped config.** The label reaches the cell
constant only when ``re_contact_verified`` is true and a ``k_config_factor`` other
than 1 is set (``analysis/eis/geometry.py``); neither holds on the campaign path.
What it does change is the quadrant gate's detail text and the stored column.

Five parts, each usable alone:

* :data:`RE_UNTIED` / :data:`RE_TIED` — the two labels, checked against
  :data:`~softae.analysis.eis.policy.RE_STATES` at import; :func:`require_label`.
* :func:`resolve` — the prompt, the flag, or the refusal; prompt and output injected.
* :func:`record` / :func:`declared_label` — the :data:`DECLARED_EVENT` line in a
  run's ``events.jsonl``, and reading it back (Q4: never a default).
* :func:`last_on_board` — the board's last recorded state, read-only; an unreadable
  store is :class:`Unreadable`, never "nothing recorded".
* :func:`disagrees` — the tied/untied comparison Final Check warns on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from softae.analysis.eis.policy import RE_STATES

#: No jumper: the cast film closes the loop. Today's label for every sample spectrum.
RE_UNTIED = "bridged_by_sample"
#: Jumper on: RE reads CE, a two-electrode measurement by construction.
RE_TIED = "tied_to_ce"
if not {RE_UNTIED, RE_TIED} <= set(RE_STATES):  # pragma: no cover - vocabulary drift
    raise ImportError(f"{RE_UNTIED!r}/{RE_TIED!r} are not both in RE_STATES {RE_STATES}")
LABELS = (RE_UNTIED, RE_TIED)

#: Event type of the declaration, appended to the run's ``events.jsonl`` at ``run_started``.
DECLARED_EVENT = "re_connection_declared"
FLAG_TIED = "--re-tied"
FLAG_UNTIED = "--re-untied"
QUESTION = "Is RE tied to CE (jumper on)?"
SOURCE_PROMPT = "prompt"
#: Unanswered prompts (empty or unreadable) before the launch is declined.
MAX_ATTEMPTS = 5

_NO_TERMINAL = (f"RE-to-CE jumper state unknown: pass {FLAG_TIED} or {FLAG_UNTIED} "
                "(it is recorded on every spectrum, so it must not be guessed).")


class LaunchJumperDeclined(Exception):
    """No answer: no terminal and no flag, EOF, or every attempt unanswered (exit 3)."""


def label_for(tied: bool) -> str:
    return RE_TIED if tied else RE_UNTIED


def require_label(label: str | None) -> None:
    """Raise :class:`ValueError` unless *label* is ``None`` (not asked) or one of
    :data:`LABELS`. The one check; a caller may wrap it into its own refusal."""
    if label is not None and label not in LABELS:
        raise ValueError(f"re_connection {label!r} is not one of {LABELS}")


def describe_label(label: str | None) -> str:
    if label == RE_TIED:
        return f"RE tied to CE, jumper on ({RE_TIED})"
    if label == RE_UNTIED:
        return f"RE not tied, jumper off ({RE_UNTIED})"
    return "not declared"


@dataclass(frozen=True)
class JumperAnswer:
    """The launch's answer, where it came from, and an earlier run's (Q4)."""

    tied: bool
    source: str
    previous: str | None = None

    @property
    def label(self) -> str:
        return label_for(self.tied)

    @property
    def changed(self) -> bool:
        return self.previous is not None and self.previous != self.label

    def event(self) -> dict[str, Any]:
        out: dict[str, Any] = {"tied": self.tied, "re_connection": self.label,
                               "source": self.source}
        if self.previous is not None:
            out.update(previous_re_connection=self.previous, changed=self.changed)
        return out


# ── the choice ───────────────────────────────────────────────────────────────

def flag_value(tied: bool, untied: bool) -> str | None:
    """The one flag given, or ``None``; argparse keeps the two mutually exclusive."""
    return FLAG_TIED if tied else FLAG_UNTIED if untied else None


def resolve(flag: str | None, *, tty: bool, ask_over_flag: bool = True,
            not_asked: str | None = None, previous: str | None = None,
            ask_fn: Callable[[str], str] | None = None,
            out: Callable[[str], Any] = print) -> JumperAnswer:
    """The answer, or :class:`LaunchJumperDeclined`. The head question's table:

    ====== ======== ============= ==========================================
    flag   terminal ask_over_flag answer
    ====== ======== ============= ==========================================
    none   no       any           declines (Q1)
    none   yes      any           the prompt, NO default: empty re-asks
    given  yes      True          the prompt; the flag is its default
    given  yes      False         the flag
    given  no       any           the flag
    ====== ======== ============= ==========================================

    *not_asked* (a source string, e.g. adopt's ``"mock (not asked)"``) asks
    nothing: the flag if given, else untied under that source. *previous* is an
    earlier run's declared label; it is never the default, and a different answer
    is said in one line.
    """
    if not_asked is not None:
        answer = JumperAnswer(flag == FLAG_TIED, flag or not_asked, previous)
    elif flag is not None and not (tty and ask_over_flag):
        answer = JumperAnswer(flag == FLAG_TIED, flag, previous)
    elif not tty:
        raise LaunchJumperDeclined(_NO_TERMINAL)
    else:
        # `input` resolved at call time, as the head and temperature prompts do.
        tied, source = _ask(ask_fn or input, out, flag)
        answer = JumperAnswer(tied, source, previous)
    out(f"   RE jumper: {describe_label(answer.label)} [{answer.source}]")
    if answer.changed:
        out(f"   note: the earlier run declared {describe_label(previous)}; this "
            f"launch declares {describe_label(answer.label)} (both recorded)")
    return answer


def _ask(ask_fn: Callable[[str], str], out: Callable[[str], Any],
         flag: str | None) -> tuple[bool, str]:
    default = None if flag is None else flag == FLAG_TIED
    choices = "[y/n]" if default is None else "[Y/n]" if default else "[y/N]"
    hint = "" if flag is None else f" ({flag} given)"
    for _ in range(MAX_ATTEMPTS):
        try:
            reply = ask_fn(f"{QUESTION}{hint} {choices} ").strip().lower()
        except EOFError:
            raise LaunchJumperDeclined("RE-to-CE jumper: no answer on the terminal") from None
        if reply in ("y", "yes", "n", "no"):
            tied = reply.startswith("y")
        elif not reply and default is not None:
            tied = default
        else:
            out("   answer y or n: the jumper state is recorded on every spectrum")
            continue
        if flag is None:
            return tied, SOURCE_PROMPT
        return tied, f"{SOURCE_PROMPT} ({'confirmed' if tied == default else 'overrode'} {flag})"
    raise LaunchJumperDeclined(f"RE-to-CE jumper: {MAX_ATTEMPTS} prompts unanswered; "
                               "not starting")


# ── the record ───────────────────────────────────────────────────────────────

def record(run_dir: Any, answer: JumperAnswer | None) -> None:
    """Append :data:`DECLARED_EVENT` to *run_dir*'s ``events.jsonl``. Never raises.

    No ``seq``: that is the narrator's counter, as for the head and the pin.
    """
    if answer is None:
        return
    from softae.core.campaign_events import events_path

    line = {"ts": datetime.now(tz=timezone.utc).isoformat(), "type": DECLARED_EVENT,
            **answer.event()}
    try:
        with open(events_path(run_dir), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    except Exception as exc:
        print(f"   note: could not record the RE jumper declaration ({exc})", flush=True)


def declared_label(run_dir: Any) -> str | None:
    """The label the run in *run_dir* last declared, or ``None``. Never raises."""
    from softae.core.campaign_events import read_events

    try:
        events = read_events(run_dir)[0]
    except Exception:
        return None
    labels = [e.get("re_connection") for e in events if e.get("type") == DECLARED_EVENT]
    return labels[-1] if labels and labels[-1] in LABELS else None


# ── the board's last state ───────────────────────────────────────────────────

@dataclass(frozen=True)
class LastRecorded:
    """The newest tied/untied measurement on a board: what the jumper was last time."""

    board_id: int
    re_connection: str
    measurement_id: int
    run_id: str
    role: str
    timestamp: str

    @property
    def is_baseline(self) -> bool:
        """A board baseline row: empty wells, read ``tied_to_ce`` by construction
        (``workflows/board_baseline.py``), so it says nothing about the jumper a
        later launch should find. Told by the row's own ``role``, which the baseline
        workflow sets on every sweep and the store keeps (G2), rather than by
        ``board_baselines`` membership, which is a second query."""
        from softae.workflows.board_baseline import BOARD_OPEN_ROLE

        return self.role == BOARD_OPEN_ROLE

    def describe(self) -> str:
        kind = f"board baseline read ({self.role})" if self.is_baseline else self.role
        return (f"{describe_label(self.re_connection)}: {kind} measurement "
                f"#{self.measurement_id}, run {self.run_id}, {self.timestamp}")


@dataclass(frozen=True)
class Unreadable:
    """:func:`last_on_board` could not read the store: unknown, never "nothing recorded"."""

    reason: str


#: A measurement is on the board when its sample was cast there, or when it is one
#: of the board's own baselines (an empty well read with RE tied to CE).
_ON_BOARD_SAMPLES = ("m.sample_uuid IN (SELECT sample_uuid FROM electrode_occupancy "
                     "WHERE board_id = ? AND sample_uuid IS NOT NULL)")
_ON_BOARD_BASELINES = ("m.measurement_id IN (SELECT b.measurement_id FROM board_baselines b "
                       "JOIN board_assignments a ON a.label = b.label WHERE a.board_id = ?)")
_LAST_SQL = ("SELECT m.measurement_id, m.re_connection, m.run_id, m.role, m.timestamp "
             "FROM measurements m WHERE m.re_connection IN (?, ?) AND ({where}) "
             "ORDER BY m.measurement_id DESC LIMIT 1")


def last_on_board(data_store: Any,
                  board_id: int | None = None) -> LastRecorded | Unreadable | None:
    """The board's newest tied/untied measurement; ``None`` when nothing is recorded;
    :class:`Unreadable` when the store could not be read. Read-only; never raises.

    *board_id* defaults to the store's current board. A store without the board
    registry tables is read for its samples alone.
    """
    conn = getattr(data_store, "_conn", None)
    if conn is None:
        return Unreadable("no database connection")
    try:
        board = int(data_store.current_board_id() if board_id is None else board_id)
    except Exception as exc:
        return Unreadable(f"current board: {exc}")
    failure: Exception | None = None
    for where, args in ((f"{_ON_BOARD_SAMPLES} OR {_ON_BOARD_BASELINES}", (board, board)),
                        (_ON_BOARD_SAMPLES, (board,))):
        try:
            row = conn.execute(_LAST_SQL.format(where=where), (*LABELS, *args)).fetchone()
        except Exception as exc:
            failure = exc
            continue
        if row is None:
            return None
        return LastRecorded(board, str(row[1]), int(row[0]), str(row[2]),
                            str(row[3]), str(row[4]))
    return Unreadable(f"query: {failure}")


def disagrees(label: str | None, last: LastRecorded | Unreadable | None) -> bool:
    """Whether the declared *label* and the board's last state differ, tied vs untied.

    A board baseline never disagrees: it is read tied by construction, so it says
    nothing about where the jumper was left.
    """
    if label not in LABELS or not isinstance(last, LastRecorded) or last.is_baseline:
        return False
    return (label == RE_TIED) != (last.re_connection == RE_TIED)
