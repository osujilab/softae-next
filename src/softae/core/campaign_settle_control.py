"""Pause and Abort for the campaign's reads outside the trial executor.

``docs/SubAgent docs/campaign_settle_control_spec.md``. On the campaign path the
settle rounds, the production read and the confirmation sweeps run inside
``AutonomousLoop.on_trial_measured`` on executors the loop never built, so until
this module they were blind to both controls. :class:`LoopSettleControl` gives
them the adopt read's control surface (:class:`~softae.core.campaign_adopt_control.
AdoptionControl`) while the **loop** keeps owning the state: the watcher's handlers
still dispatch to ``loop.pause`` / ``loop.resume`` / ``loop.abort``, so there is one
pause flag and one abort flag, and an abort here parks through the loop's own
``AbortedError → STOPPED → _park`` path.

* **abort** — a gate or a check raises :class:`~softae.errors.AbortedError`; a sleep
  is cut within one watcher poll; an attached executor refuses its next step.
* **pause** — holds at the next gate (before a round, the production read or a
  confirmation sweep), or at an attached executor's next step boundary. No
  setpoint, no park, no pose gate: these workflows drive no motion.

**Paused time is not settle time.** :meth:`LoopSettleControl.unpaused` wraps the
settle clock, exactly as the adopt read's does.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, ContextManager, Iterator, Protocol, TypeVar

import structlog

from softae.core.campaign_adopt_control import PAUSE_EVENT
from softae.errors import AbortedError

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class SettleControl(Protocol):
    """The control surface a settle phase and its reads are driven through.

    :class:`LoopSettleControl` (campaign) and ``AdoptionControl`` (adopt, hand-cast)
    both satisfy it; only the exception each raises differs (``AbortedError`` here,
    ``AdoptionAborted`` there), because each must reach its own run's park.
    """

    @property
    def abort_requested(self) -> bool: ...

    async def gate(self, stage: str, round_: int | None = None) -> None: ...

    async def sleep(self, base_sleep: Callable[[float], Awaitable[Any]],
                    seconds: float) -> None: ...

    def unpaused(self, now: Callable[[], float]) -> Callable[[], float]: ...

    def paused_s(self) -> float: ...

    def attached(self, executor: Any) -> ContextManager[Any]: ...

    def check(self, stage: str | None = None) -> None: ...


class LoopSettleControl:
    """The campaign's settle-phase control, reading its state from *loop*.

    *emit* receives the hold notices (``campaign_pause``, ``phase="holding"``);
    the request and resume notices are the loop's own (``on_pause_change``).
    """

    def __init__(self, loop: Any, emit: Callable[..., Any] | None = None, *,
                 clock: Callable[[], float] | None = None) -> None:
        self._loop = loop
        self._emit = emit
        self.clock = clock or time.monotonic
        #: Where the phase is, for the ``settle_aborted`` record and hold notices.
        self.stage: str = "start"
        self.round: int | None = None
        self._paused_total = 0.0
        self._held_since: float | None = None

    # ── State ───────────────────────────────────────────────────────────

    @property
    def abort_requested(self) -> bool:
        return self._loop.abort_requested

    def paused_s(self) -> float:
        """Seconds held so far, including a hold still running."""
        running = 0.0 if self._held_since is None else self.clock() - self._held_since
        return self._paused_total + max(0.0, running)

    def unpaused(self, now: Callable[[], float]) -> Callable[[], float]:
        """*now* minus every paused second: the settle clock (spec §2.2)."""
        return lambda: now() - self.paused_s()

    # ── Boundaries ──────────────────────────────────────────────────────

    def aborted_error(self, stage: str | None = None) -> AbortedError:
        return AbortedError(f"campaign aborted during {stage or self.stage}")

    def check(self, stage: str | None = None) -> None:
        """Raise :class:`AbortedError` if an abort was requested."""
        if self.abort_requested:
            raise self.aborted_error(stage)

    async def gate(self, stage: str, round_: int | None = None) -> None:
        """Hold here while a pause is outstanding; raise on abort."""
        self.stage, self.round = stage, round_
        self.check()
        if not self._loop.is_paused:
            return
        self._hold_started(f"before {stage}" + ("" if round_ is None else f" {round_}"))
        try:
            await self._loop.wait_resumed()
        finally:
            self._hold_ended()
        self.check()

    async def sleep(self, base_sleep: Callable[[float], Awaitable[Any]],
                    seconds: float) -> None:
        """*base_sleep(seconds)*, cut short by an abort (then raises).

        A pause arriving mid-sleep lets the sleep finish; the hold lands at the
        next gate, as on the adopt path.
        """
        self.stage = "settle_sleep"
        self.check()
        nap = asyncio.ensure_future(base_sleep(seconds))
        cut = asyncio.ensure_future(self._loop.wait_aborted())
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
        """Route pause/abort to *executor* while it runs; time its pause holds.

        Raises :class:`AbortedError` before registering if an abort is already
        requested (an IDLE executor cannot be aborted, only not started).
        """
        with self._loop.attached(executor, reads_only=True):
            executor.on_pause_hold = self._on_executor_hold
            try:
                yield executor
            finally:
                if self._held_since is not None:
                    self._hold_ended()

    async def run(self, stage: str, executor: Any,
                  go: Callable[[Any], Awaitable[T]]) -> T:
        """``await go(executor)`` attached; an abort, however it surfaces, raises.

        A workflow an abort reached may fail with something other than
        ``AbortedError`` — a step the hold flags made raise — and that must not
        read as an ordinary failure. An abort during the **last** step lets the
        run return normally, so the check after it is what stops a reading taken
        after the operator's abort from being used.

        **A pause already outstanding is held here, before** ``go``. ``loop.pause``
        reaches only an executor registered at that moment, and *executor* is not
        started yet: an IDLE one ignores ``pause()`` and ``run()`` sets RUNNING
        over it, so a pause that landed after the caller's ``gate`` would run the
        whole workflow. No ``await`` separates the two today; this keeps one
        added later from opening that window.
        """
        try:
            with self.attached(executor):
                if self._loop.is_paused:
                    await self.gate(self.stage, self.round)
                result = await go(executor)
        except Exception as exc:
            if self.abort_requested and not isinstance(exc, AbortedError):
                raise self.aborted_error(stage) from exc
            raise
        self.check(stage)
        return result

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

    def _notify(self, phase: str, detail: str) -> None:
        if self._emit is None:
            return
        try:
            self._emit(PAUSE_EVENT, phase=phase, detail=detail, stage=self.stage,
                       round=self.round, iteration=self._loop.iteration)
        except Exception:
            logger.warning("settle_pause_notify_failed", exc_info=True)
