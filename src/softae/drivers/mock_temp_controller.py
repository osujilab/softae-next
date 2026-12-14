"""Mock Novus N1040 temperature controller + thermocouple — runs without hardware.

Simulates setpoint/PV behaviour with a first-order thermal lag.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time as _time
from typing import Any, Callable

from softae.drivers.async_temp_controller import (
    ANNEAL_APPROACH_TIMEOUT_S,
    ANNEAL_DESCENT_TIMEOUT_S,
    COOLDOWN_HELD,
    anneal_direction,
    approach_timed_out,
    approach_timeout_for,
    check_hold_request,
    cooldown_hold_setpoint,
    setpoint_matches,
)
from softae.drivers.contracts import validate_temp_setpoint
from softae.drivers.temp_ramp import (
    ProgressNotifier,
    RampReport,
    RampStep,
    ramp_schedule,
    ramp_span_s,
    refuse_unknown_anneal_kwargs,
    zero_span_report,
)
from softae.server.base_instrument import BaseInstrument, InstrumentState

import structlog

logger = structlog.get_logger(__name__)


class MockTempController(BaseInstrument):
    """In-memory temperature controller simulator.

    Simulates a first‑order thermal response: PV drifts toward the setpoint
    at a configurable rate each time :meth:`get_pv` is called.
    """

    def __init__(self, name: str = "temp_controller", config: dict[str, Any] | None = None):
        super().__init__(name, config)
        self._sp: float = 25.0   # setpoint °C
        self._pv: float = 22.0   # process variable °C
        self._pv_surf: float = 21.5
        self._last_update: float = _time.time()
        self._stop_wait: threading.Event = threading.Event()
        # Mirrors AsyncTempController._sp_write_lock: a ramp re-checks cancel
        # and writes under it, so a park that cancels then writes lands last.
        self._sp_write_lock = threading.RLock()
        #: Test hook: when ``True``, :meth:`wait` never arrives. PV stays where it
        #: is and the wait returns ``False``, as a real approach that ran out its
        #: ceiling does, so :meth:`anneal`'s refusal is reachable on a mock rig.
        #: Applies to every wait, the phase-conditions approach included.
        self.never_arrives: bool = False
        #: As on the real driver: the host's event sink, and the last held cool-down.
        #: The mock reports only the two commanded-band events through it.
        self.on_event: Callable[[str, dict[str, Any]], Any] | None = None
        self.cooldown_hold: dict[str, float] | None = None

    async def connect(self) -> None:
        logger.info("mock_temp_connect", port=self.config.get("port", "SIM"))
        await asyncio.sleep(0.02)
        self._state = InstrumentState.CONNECTED

    async def disconnect(self) -> None:
        self._state = InstrumentState.DISCONNECTED

    def status(self) -> dict[str, Any]:
        self._update_sim()
        s = self._base_status()
        s.update(setpoint=self._sp, pv=self._pv, pv_surface=self._pv_surf)
        return s

    # --- tempControl API (mirrors tempControl_class.tempControl) ---------------

    def get_sp(self) -> float:
        return self._sp

    def get_pv(self, n_avg: int = 1) -> float:
        self._update_sim()
        return round(self._pv, 1)

    def get_pv_surf(self, n_avg: int = 1) -> float:
        self._update_sim()
        return round(self._pv_surf, 1)

    def write_sp(self, T_SP: float, print_flag: int = 1) -> None:
        validate_temp_setpoint(T_SP, self.config, self.name)
        with self._sp_write_lock:
            old = self._sp
            self._sp = T_SP
        if print_flag:
            logger.info("mock_temp_setpoint", old=old, new=T_SP)

    def wait(self, within: float, equilibration_time: float = 0, timeout: float = 900, *,
             target: float | None = None,
             hold_on_cooldown_timeout: bool = False) -> bool | str:
        """Block until PV is within *within* °C of setpoint, or *target* (instant in mock).

        Returns ``True`` when reached, ``False`` on an abort or under
        :attr:`never_arrives`, as the real driver's ``wait`` does; never raises.
        *target* and *hold_on_cooldown_timeout* mirror the real driver: PV snaps to
        the target rather than the setpoint, a setpoint that disagrees with the
        target is reported once, and under :attr:`never_arrives` a cool-down within
        the hold limit is held at the current PV and returns :data:`COOLDOWN_HELD`.
        """
        check_hold_request(target, hold_on_cooldown_timeout)
        if target is not None:
            self.cooldown_hold = None
        if self._stop_wait.is_set():
            logger.info("mock_temp_wait_aborted")
            return False
        if target is not None and not setpoint_matches(target, self._sp):
            self._note("temp_wait_setpoint_changed", target_C=float(target),
                       sp_C=self._sp, pv_C=self.get_pv())
        if self.never_arrives:
            if hold_on_cooldown_timeout and self._hold_cooldown(target, within, timeout):
                return COOLDOWN_HELD
            logger.warning("mock_temp_wait_timeout", sp=self._sp, pv=self._pv,
                           timeout=timeout)
            return False
        # In mock, just snap PV to the band's centre
        centre = self._sp if target is None else float(target)
        self._pv = centre + random.gauss(0, within * 0.3)
        self._pv_surf = self._pv - 0.5
        logger.debug("mock_temp_wait_done", pv=self._pv)
        return True

    def _hold_cooldown(self, target: float, within: float, timeout: float) -> bool:
        """The real driver's hold, on a mock that never moves: PV now is PV at the start."""
        pv = self.get_pv()
        held = cooldown_hold_setpoint(target, pv, pv, within)
        if held is None or not setpoint_matches(target, self._sp):
            return False
        self.write_sp(held, print_flag=0)
        self.cooldown_hold = {"nominal_sp_C": float(target), "held_sp_C": held}
        logger.warning("mock_temp_wait_cooldown_held", target=target, held=held, pv=pv)
        self._note("temp_wait_cooldown_held", nominal_sp_C=float(target), held_sp_C=held,
                   pv_C=pv, within_C=within, timeout_s=timeout, waited_s=0.0)
        return True

    def _note(self, event_type: str, **payload: Any) -> None:
        """Report one event to :attr:`on_event`, if set. Never raises (as the real driver)."""
        hook = self.on_event
        if hook is None:
            return
        try:
            hook(event_type, payload)
        except Exception:
            logger.warning("temp_event_hook_failed", event_type=event_type, exc_info=True)

    def ramp_linear(
        self,
        T_start: float,
        T_end: float,
        t_span: float,
        up_int: float | None = None,
        print_flag: int = 1,
        *,
        on_step: Callable[[RampStep], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> RampReport:
        """Simulate a linear temperature ramp (instant in mock).

        Mirrors :meth:`AsyncTempController.ramp_linear`'s signature and report:
        the step count comes from :func:`~softae.drivers.temp_ramp.ramp_schedule`,
        but only the first and last setpoints are written, with no waiting.
        *on_step* is called after each of the two writes (indices ``1`` and
        ``total``) and *cancel* is checked under ``_sp_write_lock`` before each
        write, as the real driver does, so a test aborts
        "mid-ramp" deterministically by setting the event inside the first
        callback. Both endpoints are validated against the safety limits via
        :meth:`write_sp`, as the real driver's first out-of-range step is.
        """
        times, temps = ramp_schedule(T_start, T_end, t_span, up_int)
        total = len(times)
        if total == 0:
            return zero_span_report(T_start, T_end)
        notify = ProgressNotifier(on_step)
        last_sp = None
        for index, sp in ((1, float(temps[0])), (total, float(temps[-1]))):
            # Check-and-write under the SP lock, as the real driver's run_ramp does.
            with self._sp_write_lock:
                cancelled = cancel is not None and cancel.is_set()
                if not cancelled:
                    self.write_sp(sp, print_flag=0)
            if cancelled:
                steps_done = 0 if last_sp is None else 1
                logger.info("ramp_cancelled", steps_done=steps_done, total=total,
                            last_sp=last_sp)
                return RampReport(total, steps_done, last_sp, cancelled=True,
                                  zero_span=False, elapsed_s=0.0)
            last_sp = sp
            notify(RampStep(index=index, total=total, sp_C=sp, T_start=T_start,
                            T_end=T_end, elapsed_s=0.0, t_span=t_span, next_in_s=0.0))
        self._pv = self._sp + random.gauss(0, 0.2)
        self._pv_surf = self._pv - 0.5
        if print_flag:
            logger.info(
                "mock_ramp_done",
                start=T_start, end=T_end, t_span=t_span, up_int=up_int,
            )
        return RampReport(total, total, last_sp, cancelled=False, zero_span=False,
                          elapsed_s=0.0)

    def anneal(
        self,
        target_temp_C: float,
        hold_time_s: float,
        ramp_rate_C_per_min: float | None = None,
        tolerance: float = 1.0,
        approach_timeout_s: float = ANNEAL_APPROACH_TIMEOUT_S,
        descent_timeout_s: float = ANNEAL_DESCENT_TIMEOUT_S,
        **legacy: Any,
    ) -> None:
        """Ramp to *target_temp_C*, hold for *hold_time_s*, then restore the original setpoint.

        Parameters
        ----------
        target_temp_C:
            Target anneal temperature (°C).
        hold_time_s:
            Duration to hold at the target temperature (seconds).
        ramp_rate_C_per_min:
            Rate of temperature change (**°C/min**).  If *None* the setpoint is
            written directly without a controlled ramp.  The retired
            ``ramp_rate`` key (°C/s) is refused, as on the real driver.
        tolerance:
            Acceptable deviation from target before the hold begins (°C).
        approach_timeout_s, descent_timeout_s:
            As on the real driver. The mock never waits them out; they name the
            ceiling in the refusal :attr:`never_arrives` produces.

        Raises :class:`~softae.errors.SafetyError` before the hold when the approach
        does not arrive (and was not aborted), restoring the setpoint, as the real
        driver does.
        """
        refuse_unknown_anneal_kwargs(legacy)
        original_sp = self.get_sp()
        direction = anneal_direction(target_temp_C, self.get_pv(), tolerance)
        logger.info("anneal_start", target=target_temp_C, hold_time=hold_time_s,
                    original_sp=original_sp, direction=direction)
        try:
            if ramp_rate_C_per_min is not None and ramp_rate_C_per_min > 0:
                t_span = ramp_span_s(original_sp, target_temp_C, ramp_rate_C_per_min)
                self.ramp_linear(original_sp, target_temp_C, t_span, None, print_flag=0)
            else:
                self.write_sp(target_temp_C, print_flag=0)
            timeout = approach_timeout_for(direction, approach_timeout_s, descent_timeout_s)
            if self.wait(within=tolerance, timeout=timeout) is False \
                    and not self._stop_wait.is_set():
                pv = self.get_pv()
                logger.error("anneal_approach_timed_out", target=target_temp_C, pv=pv,
                             direction=direction, waited_s=timeout)
                raise approach_timed_out(instrument=self.name, target_C=target_temp_C,
                                         pv_C=pv, waited_s=timeout, direction=direction)
            logger.info("anneal_hold_start", target=target_temp_C, duration_s=hold_time_s,
                        direction=direction)
            # The mock hold is instant *by design* — a faithful one would make
            # every campaign test wait out real anneal times. This is the one
            # place the mock deliberately does not mirror the real driver, which
            # runs a watched hold (contracts.run_anneal_hold) that can abort on a
            # sustained thermal excursion. The watchdog's own behaviour is
            # covered directly against contracts.monitored_hold with injected
            # clocks, so the skip here does not leave it untested.
            logger.debug("mock_anneal_hold_skipped", duration_s=hold_time_s)
        finally:
            logger.info("anneal_return", original_sp=original_sp)
            self.write_sp(original_sp, print_flag=0)

    # --- Internal simulation --------------------------------------------------

    def _update_sim(self) -> None:
        """First-order drift of PV toward SP."""
        now = _time.time()
        dt = now - self._last_update
        self._last_update = now
        tau = 30.0  # thermal time constant (seconds)
        alpha = min(dt / tau, 1.0)
        self._pv += alpha * (self._sp - self._pv) + random.gauss(0, 0.05)
        self._pv_surf = self._pv - 0.5 + random.gauss(0, 0.1)
