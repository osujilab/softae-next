"""Who the E-Stop is talking to — resolved at the press, followed while it waits.

Two defects this module exists to close (``estop_uniform_spec.md`` §1.4):

* **P4 — a target frozen at window launch.** A window launched while a CLI was
  still at its prompts saw a lock with no run directory and kept that view for
  its whole life. :func:`resolve_press_target` reads the lock when the button is
  pressed instead.
* **P2/P3 — a holder that moved or left.** A hand-cast ``measure`` moves from run
  A to run B, and the chain moves through three directories, all under one PID.
  :class:`ClaimFollower` re-reads the lock on every poll and compares the
  holder's **identity** — ``(pid, started_at, host)``, which
  :func:`~softae.core.run_lock.retitle_run_lock` carries over unchanged — so the
  ladder can follow the same process into a new directory, and can tell when the
  process it asked has gone (or the PID now names someone else) instead of
  offering to kill whatever holds that number now.

Nothing here writes a control request or terminates anything; the ladder does.
The one write is :func:`append_record`, used by the takeover for its park records.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple

import structlog

from softae.core.campaign_discovery import find_running_campaign, parse_run_claim
from softae.core.campaign_events import events_path
from softae.core.run_lock import foreign_run_lock
from softae.gui.estop_kinds import ladder_kind

logger = structlog.get_logger(__name__)

#: Mirrors ``core.handcast_chain.CHAIN_SIDECAR`` (a test keeps them equal) — not
#: imported, because that module drags the whole read stack into the GUI.
CHAIN_SIDECAR = "handcast_chain.json"

FOLLOW_SAME = "same"        # same holder; maybe a new directory
FOLLOW_GONE = "gone"        # no live lock
FOLLOW_OTHER = "other"      # a different process holds the rig now
FOLLOW_UNREAD = "unread"    # the lock could not be read; nothing concluded


class Holder(NamedTuple):
    """A rig claim's identity: what a retitle preserves and PID reuse does not."""

    pid: int
    started_at: str
    host: str


def holder_identity(lock: Any) -> Holder | None:
    if lock is None:
        return None
    try:
        pid = int(getattr(lock, "pid", 0) or 0)
    except (TypeError, ValueError):
        pid = 0
    return Holder(pid, str(getattr(lock, "started_at", "") or ""),
                  str(getattr(lock, "host", "") or ""))


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


class ClaimFollower:
    """The holder the press was aimed at, re-read on every poll.

    ``dirs`` is every run directory that holder has published since the press,
    in order, the pressed one first.
    """

    def __init__(self, lock: Any, run_dir: str | None,
                 lock_reader: Callable[[], Any]) -> None:
        self.identity = holder_identity(lock)
        self.lock = lock
        self.dirs: list[str] = [str(run_dir)] if run_dir else []
        self._reader = lock_reader

    def check(self) -> tuple[str, str | None]:
        """``(status, new directory or None)``. Never raises."""
        try:
            current = self._reader()
        except Exception:
            logger.warning("estop_follow_unreadable", exc_info=True)
            return FOLLOW_UNREAD, None
        if current is None:
            return FOLLOW_GONE, None
        if holder_identity(current) != self.identity:
            return FOLLOW_OTHER, None
        self.lock = current
        new = str(getattr(current, "log_path", "") or "").strip()
        if not new or any(_same_dir(new, known) for known in self.dirs):
            return FOLLOW_SAME, None
        self.dirs.append(new)
        logger.warning("estop_follow_new_dir", run_dir=new, what=current.what)
        return FOLLOW_SAME, new


def stamped_at_or_after(record: dict[str, Any], moment: datetime) -> bool:
    """Whether *record*'s ``ts`` is at or after *moment*. Unparseable → ``False``."""
    try:
        stamp = datetime.fromisoformat(str(record.get("ts")))
    except (TypeError, ValueError):
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp >= moment


def append_record(run_dir: Any, event_type: str, **payload: Any) -> str:
    """One record in *run_dir*'s ``events.jsonl``; its ``ts``, or ``""`` on failure."""
    ts = datetime.now(tz=timezone.utc).isoformat()
    record = {"ts": ts, "type": event_type, **payload}
    try:
        with open(events_path(run_dir), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:
        logger.warning("estop_record_write_failed", run_dir=str(run_dir),
                       event=event_type, exc_info=True)
        return ""
    return ts


@dataclass(frozen=True)
class PressTarget:
    """The holder at the moment of the press, and where it reads requests."""

    lock: Any
    run_dir: str | None
    #: The lock could not be read: no holder is known, so no rung is offered.
    unread: bool = False


def resolve_press_target(*, lock_reader: Callable[[], Any] | None = None) -> PressTarget:
    """Read the lock now. The run directory follows discovery's rule exactly.

    *lock_reader* is for tests; the default is resolved at call time, like
    :func:`~softae.core.campaign_discovery.find_running_campaign`'s.
    """
    try:
        lock = (lock_reader or foreign_run_lock)()
    except Exception:
        logger.warning("estop_press_lock_unreadable", exc_info=True)
        return PressTarget(None, None, unread=True)
    if lock is None:
        return PressTarget(None, None)
    return PressTarget(lock, find_running_campaign(lock_reader=lambda: lock).run_dir)


def recovery_line(lock: Any, dirs: list[str], park_utc: str) -> str:
    """The command that finishes the job after a takeover, or ``""``."""
    when = park_utc or "<park time, ISO>"
    sidecar = _chain_sidecar(dirs)
    if sidecar is not None:
        return _chain_recovery(sidecar, when)
    entry = ladder_kind(lock)
    claim = parse_run_claim(getattr(lock, "what", ""))
    if entry is None or claim is None:
        return ""
    return entry.recovery.format(name=claim.name, run_id=claim.run_id or "<run>",
                                 park_utc=when)


def _chain_sidecar(dirs: list[str]) -> dict[str, Any] | None:
    for run_dir in reversed(dirs):
        try:
            data = json.loads((Path(run_dir) / CHAIN_SIDECAR).read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _chain_recovery(sidecar: dict[str, Any], when: str) -> str:
    """By the stage the chain reached: spec §3's recovery table, chain rows."""
    runs = sidecar.get("runs") if isinstance(sidecar.get("runs"), dict) else {}
    base = f"{sidecar.get('sheet') or '<sheet>'} --project <project>"
    if runs.get("read"):
        return (f"softae-campaign-handcast read {base} --run "
                f"{runs.get('register') or '<run A>'}")
    campaign = runs.get("campaign") or "<campaign run>"
    measure = f"softae-campaign-handcast measure {base} --with-run {campaign}"
    if runs.get("register"):
        return f"check the board's occupancy, then {measure}"
    return f"{measure} --anneal-ended-utc {when}"
