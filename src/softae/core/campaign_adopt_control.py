"""Pause, resume and abort for an adoption read (adopt, hand-cast ``measure``/``read``).

``docs/SubAgent docs/handcast_single_read_spec.md`` §2.5(b), Q13 reversed: the read
follows the campaign's control template. The watcher, the request file and the acks
are the campaign's own (:func:`~softae.core.campaign_events.open_control_watcher`,
dispatched as ``run_autonomous_campaign`` dispatches to ``AutonomousLoop``); only the
three handlers are this module's, because a read has no loop to hand them to.

* **pause** — no park, no setpoint, no head. :meth:`AdoptionControl.gate` closes
  before the conditions workflow, before each settle round and before the production
  read; a workflow already running holds at its next step boundary
  (``executor.pause()``). Unbounded, as the loop's.
* **resume** — opens the gate; the held round keeps its index.
* **abort** — ``executor.abort()``, every instrument's mid-hold flag set (a
  conditions wait returns within one poll), every gate and sleep released.
  :class:`AdoptionAborted` is raised at the next boundary into the run's catch-all
  park, which clears those flags first (else the real controller refuses the
  park's own ``write_sp``) and closes the row ``aborted``.

**Paused time is not settle time.** :meth:`AdoptionControl.unpaused` wraps the
settle's ``now`` so ``min_hold_s``/``max_hold_s`` and ``held_s`` count only unpaused
seconds. A hold is timed from when it *lands* (a gate, or the executor's
``on_pause_hold``), not from the request.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Awaitable, Callable, Iterator

import structlog

from softae.core.autonomous_loop import (
    CONTROL_ALREADY_PAUSED,
    CONTROL_APPLIED,
    CONTROL_ENDED,
    CONTROL_NOT_PAUSED,
    AutonomousLoop,
)
from softae.core.campaign_events import (
    CONTROL_PRE_EXISTING,
    DEFAULT_CONTROL_POLL_S,
    ControlRequest,
    open_control_watcher,
)

logger = structlog.get_logger(__name__)

#: The watcher's poll; a module attribute so a test can shorten it.
CONTROL_POLL_S = DEFAULT_CONTROL_POLL_S
#: The campaign's pause event (``tools/campaign.py`` prints ``phase``/``detail``).
PAUSE_EVENT = "campaign_pause"
#: The run status an operator's abort closes the row with (acknowledged vocabulary).
ABORTED_STATUS = "aborted"

#: The running read's control, for ``campaign_adopt._run_workflow``, whose
#: four-argument signature is a seam tests replace and so cannot grow a parameter.
_ACTIVE: ContextVar["AdoptionControl | None"] = ContextVar("adopt_control", default=None)


def active_control() -> "AdoptionControl":
    """The active read's control, or a fresh inert one (never paused, never aborted)."""
    return _ACTIVE.get() or AdoptionControl()


class AdoptionAborted(RuntimeError):
    """An operator's abort, raised at the read's next boundary. The rig is parked.

    *run_id* is the aborted read's run and *adopted_from* the run it adopted (the
    caller names the recovery command from them); *stage* is where it landed.
    """

    def __init__(self, reason: str, *, stage: str = "", run_id: str | None = None,
                 adopted_from: str | None = None) -> None:
        super().__init__(reason)
        self.reason, self.stage = reason, stage
        self.run_id, self.adopted_from = run_id, adopted_from


class AdoptionControl:
    """One read's control state. Inert (never paused, never aborted) until a request.

    Built bare so a caller can hand one in already paused (a chain carrying a
    pause into its read); :meth:`open` binds it to a run and starts the watcher.
    """

    def __init__(self, *, clock: Callable[[], float] | None = None,
                 obey_pre_existing: bool = False) -> None:
        self.clock = clock or time.monotonic
        #: The hand-cast chain's read (spec §2.5c): the run directory is brand new,
        #: so a request already in it when the watcher opens was written for THIS
        #: run — between the lock's retitle and the watcher — not left over from an
        #: earlier one. It is obeyed, and the ack says so (``pre_existing``).
        self.obey_pre_existing = obey_pre_existing
        self.stage, self.round = "start", None
        self._emit: Callable[..., Any] | None = None
        self._manager: Any = None
        self._watcher: Any = None
        self._executor: Any = None
        self._pause_requested = False
        self._pause_reason = ""
        self._abort_reason: str | None = None
        self._ended = False
        self._resume = asyncio.Event()
        self._resume.set()
        self._aborted = asyncio.Event()
        self._paused_total = 0.0
        self._held_since: float | None = None

    # ── State ───────────────────────────────────────────────────────────

    @property
    def abort_requested(self) -> bool:
        return self._abort_reason is not None

    @property
    def is_paused(self) -> bool:
        """Whether a pause has been *requested* (not necessarily held yet)."""
        return self._pause_requested

    def paused_s(self) -> float:
        """Seconds held so far, including a hold still running."""
        running = 0.0 if self._held_since is None else self.clock() - self._held_since
        return self._paused_total + max(0.0, running)

    def unpaused(self, now: Callable[[], float]) -> Callable[[], float]:
        """*now* minus every paused second: the settle clock (spec §2.5b)."""
        return lambda: now() - self.paused_s()

    # ── Lifecycle ───────────────────────────────────────────────────────

    def open(self, run_dir: Any, *, emit: Callable[..., Any], manager: Any) -> None:
        """Bind to the run and start polling its ``control.json``.

        A request already in the file is acknowledged ``ignored_pre_existing`` and
        never obeyed (the watcher's rule), unless :attr:`obey_pre_existing`. The
        acks go on the run's stream exactly as the campaign's do,
        ``emit("control_ack", **ack)``. A pause handed in before this (carried by
        the chain) is said on the stream first, as ``requested``.
        """
        self._emit, self._manager = emit, manager
        if self._pause_requested:
            self._notify("requested", self._pause_reason)
        handlers = {"pause": lambda req: self.pause(req.reason),
                    "resume": lambda req: self.resume(),
                    "abort": lambda req: self.abort(
                        req.reason or "operator abort (control.json)")}

        def _ack(ack: dict[str, Any]) -> None:
            action = ack.get("action")
            if (self.obey_pre_existing and ack.get("outcome") == CONTROL_PRE_EXISTING
                    and action in handlers):
                request = ControlRequest(seq=int(ack["seq"]), action=str(action),
                                         reason=str(ack.get("reason") or ""))
                ack = {**ack, "outcome": handlers[action](request), "pre_existing": True}
            emit("control_ack", **ack)

        self._watcher = open_control_watcher(run_dir, handlers=handlers, on_ack=_ack,
                                             poll_s=CONTROL_POLL_S)
        if self._watcher is not None:
            self._watcher.start()

    def activate(self) -> Token:
        """Make this :func:`active_control`; hand the token to :meth:`deactivate`."""
        return _ACTIVE.set(self)

    @staticmethod
    def deactivate(token: Token) -> None:
        _ACTIVE.reset(token)

    def end(self) -> None:
        """The rig work is over: later requests answer ``ended``, never park."""
        self._ended = True

    async def aclose(self) -> None:
        self._ended = True
        watcher, self._watcher = self._watcher, None
        if watcher is not None:
            await watcher.aclose()

    # ── Handlers (MIRROR AutonomousLoop.pause / resume / abort) ─────────

    def pause(self, reason: str = "") -> str:
        if self.abort_requested or self._ended:
            return CONTROL_ENDED
        if self._pause_requested:
            return CONTROL_ALREADY_PAUSED
        self._pause_requested = True
        self._pause_reason = reason or "operator request"
        self._resume.clear()
        self._call_executor("pause")
        logger.warning("adopt_pause_requested", stage=self.stage, round=self.round)
        self._notify("requested", self._pause_reason)
        return CONTROL_APPLIED

    def resume(self) -> str:
        if not self._pause_requested:
            return CONTROL_NOT_PAUSED
        self._pause_requested = False
        self._resume.set()
        self._call_executor("resume")
        logger.warning("adopt_resumed", stage=self.stage, round=self.round)
        self._notify("resumed", "operator request")
        return CONTROL_APPLIED

    def abort(self, reason: str = "operator abort") -> str:
        if self.abort_requested or self._ended:
            return CONTROL_ENDED
        self._abort_reason = reason
        logger.error("adopt_abort_requested", stage=self.stage, round=self.round,
                     reason=reason)
        self._call_executor("abort")         # before the flags: see AutonomousLoop.abort
        self._set_hold_flags(True)
        self._resume.set()
        self._aborted.set()
        return CONTROL_APPLIED

    # ── Boundaries ──────────────────────────────────────────────────────

    def aborted_error(self, stage: str | None = None) -> AdoptionAborted:
        return AdoptionAborted(self._abort_reason or "operator abort",
                               stage=stage or self.stage)

    def check(self, stage: str | None = None) -> None:
        """Raise :class:`AdoptionAborted` if an abort was requested."""
        if self.abort_requested:
            raise self.aborted_error(stage)

    async def gate(self, stage: str, round_: int | None = None) -> None:
        """Hold here while a pause is outstanding; raise on abort."""
        self.stage, self.round = stage, round_
        self.check()
        if not self._pause_requested:
            return
        self._hold_started(f"before {stage}" + ("" if round_ is None else f" {round_}"))
        try:
            while self._pause_requested and not self.abort_requested:
                await self._resume.wait()
        finally:
            self._hold_ended()
        self.check()

    async def sleep(self, base_sleep: Callable[[float], Awaitable[Any]],
                    seconds: float) -> None:
        """*base_sleep(seconds)*, cut short by an abort (then raises)."""
        self.check()
        nap = asyncio.ensure_future(base_sleep(seconds))
        cut = asyncio.ensure_future(self._aborted.wait())
        try:
            await asyncio.wait({nap, cut}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (nap, cut):
                if not task.done():
                    task.cancel()
        self.check()
        nap.result()                             # surface the sleep's own error

    @contextmanager
    def attached(self, executor: Any) -> Iterator[Any]:
        """Route pause/abort to *executor* while it runs; time its pause holds."""
        self._executor = executor
        executor.on_pause_hold = self._on_executor_hold
        try:
            yield executor
        finally:
            self._executor = None
            if self._held_since is not None:
                self._hold_ended()

    def release_hold_flags(self) -> None:
        """Clear the mid-hold flags an abort set — before the park, never after."""
        if self.abort_requested:
            self._set_hold_flags(False)

    # ── Internals ───────────────────────────────────────────────────────

    def _on_executor_hold(self, held: bool) -> None:
        if held:
            self._hold_started("at a step boundary")
        else:
            self._hold_ended()

    def _hold_started(self, detail: str) -> None:
        if self._held_since is None:
            self._held_since = self.clock()
            self._notify("holding", detail)

    def _hold_ended(self) -> None:
        if self._held_since is not None:
            self._paused_total += max(0.0, self.clock() - self._held_since)
            self._held_since = None

    def _call_executor(self, method: str) -> None:
        if self._executor is None:
            return
        try:
            getattr(self._executor, method)()
        except Exception:
            logger.warning(f"adopt_executor_{method}_failed", exc_info=True)

    def _set_hold_flags(self, on: bool) -> None:
        """MIRRORS ``AutonomousLoop._set_stop_wait`` / ``_release_stop_wait``."""
        for event in self._hold_flags():
            try:
                event.set() if on else event.clear()
            except Exception:
                logger.warning("adopt_hold_flag_failed", on=on, exc_info=True)

    def _hold_flags(self) -> list[Any]:
        """MIRRORS ``AutonomousLoop._hold_abort_events``: every instrument, by duck type."""
        flags: list[Any] = []
        try:
            names = list(self._manager.names)
        except Exception:
            return flags
        for name in names:
            try:
                inst = self._manager.get(name)
            except Exception:
                continue
            for attribute in AutonomousLoop.HOLD_ABORT_FLAGS:
                flag = getattr(inst, attribute, None)
                if flag is not None and callable(getattr(flag, "set", None)):
                    flags.append(flag)
        return flags

    def _notify(self, phase: str, detail: str) -> None:
        if self._emit is None:
            return
        try:
            self._emit(PAUSE_EVENT, phase=phase, detail=detail, stage=self.stage,
                       round=self.round)
        except Exception:
            logger.warning("adopt_pause_notify_failed", exc_info=True)
