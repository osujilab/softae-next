"""Mock Harvard Apparatus syringe pump + pneumatic head — runs without hardware.

Simulates dispensing and head flip/retract/descend, and accumulates dispensed
volume per pump.  Note that ``single_pump``'s ``res_vol`` is the syringe volume
declared to the pump firmware, not stock on hand — remaining stock lives in
:class:`~softae.core.reservoir.ReservoirLedger`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from softae.drivers.async_syringe import (
    HALT_RATE_UL_PER_MIN,
    HALT_SVOLUME_ML,
    HALT_VOLUME_UL,
)
from softae.drivers.contracts import ParallelSyringeMixin
from softae.server.base_instrument import BaseInstrument, InstrumentState

import structlog

logger = structlog.get_logger(__name__)


class MockSyringe(ParallelSyringeMixin, BaseInstrument):
    """In-memory syringe pump simulator.

    Parameters
    ----------
    name : str
        Label (default ``"syringe"``).
    config : dict
        Expected keys: ``port``, ``baud``, ``diameter``.
    """

    def __init__(self, name: str = "syringe", config: dict[str, Any] | None = None):
        super().__init__(name, config)
        self._diameter: float = self.config.get("diameter", 14.4)
        self._max_rate: float = float(self.config.get("max_rate", 2120.0))
        self._min_rate: float = float(self.config.get("min_rate", 0.001))
        self._init_parallel_syringes(self.config)
        self._is_up: bool = True  # head retracted (the software's belief)
        # --- Simulated head line (no sensor on the real rig) ---
        # The belief above and the physical head below are separate so a test can
        # show them diverge. The head toggles on each high-to-low edge of the line;
        # ``head_line_high`` starts the line idling high, the suspected state after
        # a DAQ power-up, in which the first unprimed flip moves the head twice.
        self._head_line_high: bool = bool(self.config.get("head_line_high", False))
        self._physical_head_up: bool = True
        self._dispensed: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}  # uL per pump
        #: Pump IDs passed to :meth:`halt_pump`, in order — the mock's record of
        #: what a park actually stopped.
        self._halted: list[int] = []
        # --- Fault injection (tests only) ---
        # Fail the next N single_pump calls with a simulated timeout, to exercise
        # the *committed*-dispense skip path (a pump failure means elution was
        # commanded, so the channel must be skipped, never replayed).
        self._fail_next_n: int = int(self.config.get("fail_next_n", 0))
        self._fail_error_msg: str = self.config.get(
            "fail_error_msg",
            "VI_ERROR_TMO (-1073807339): Timeout expired before operation completed.",
        )

    async def connect(self) -> None:
        logger.info("mock_syringe_connect", port=self.config.get("port", "SIM"))
        await asyncio.sleep(0.02)
        self._state = InstrumentState.CONNECTED
        # Mirrors AsyncSyringe: connecting must NOT assert a head position, or it
        # overwrites the operator's launch-time answer with a guess.

    async def disconnect(self) -> None:
        self._state = InstrumentState.DISCONNECTED

    def status(self) -> dict[str, Any]:
        s = self._base_status()
        s.update(
            diameter=self._diameter,
            head_up=self._is_up,
            dispensed_uL=dict(self._dispensed),
            parallel_syringes=self._parallel_syringes,
            parallel_syringes_by_pump=dict(self._parallel_syringes_by_pump),
        )
        return s

    # --- Syringe API (mirrors syringe_class.syringe) --------------------------
    #
    # set_parallel_syringes(), effective_per_syringe_volume(),
    # effective_per_syringe_rate() and the non-actuating check_pump_rates()
    # pre-check are provided by ParallelSyringeMixin (shared with AsyncSyringe).

    def single_pump(self, res_vol: float, ID: int, rate: float, dispense_vol: float) -> None:
        """Simulate dispensing *dispense_vol* µL from pump *ID*.

        *rate* is the delivered channel rate, as on :class:`AsyncSyringe`; the
        simulated delay uses the per-syringe values the real pump would be sent.

        A commanded ``dispense_vol`` of ``0`` (or less) is a no-op ("leave this
        pump alone") — returned before fault injection, since a pump that is
        never commanded cannot time out.
        """
        if self._is_noop_pump_command(dispense_vol, ID):
            logger.debug("mock_pump_skip", ID=ID, reason="below_noop_floor")
            return
        if self._fail_next_n > 0:
            self._fail_next_n -= 1
            from softae.errors import CommunicationError

            raise CommunicationError(self._fail_error_msg, instrument=self.name)
        sent_rate = self.effective_per_syringe_rate(rate, ID)
        self._validate_single_pump(res_vol, rate, dispense_vol, ID, sent_rate=sent_rate)
        rate = max(rate, 0.001)
        sent_rate = max(sent_rate, 0.001)
        dispense_vol = max(dispense_vol, 0.001)

        hw_vol = self.effective_per_syringe_volume(dispense_vol, ID)

        import time

        delay = (hw_vol / sent_rate) * 60  # seconds
        time.sleep(min(delay, 0.1))  # capped
        self._dispensed[ID] = self._dispensed.get(ID, 0.0) + hw_vol
        logger.debug("mock_pump", ID=ID, rate=rate, rate_sent=sent_rate, vol=hw_vol,
                     vol_sent=hw_vol, requested_vol=dispense_vol,
                     parallel_syringes=self._parallel_count(ID))

    def halt_pump(self, ID: int) -> None:
        """Stop pump *ID* now — the mock half of :meth:`AsyncSyringe.halt_pump`.

        Mirrors the real driver's semantics rather than its bytes: **no**
        validation, **no** reservoir check or debit, **no** no-op filter. A halt
        that a stock interlock can refuse is the defect this method exists to fix,
        so the mock must be un-refusable too or the tests would pass against a
        driver that still had the hole.

        It also does not accrue ``_dispensed``: the near-zero volume is a trigger
        for a fresh pump program, not fluid anybody wanted moved.
        """
        pump_id = int(ID)
        self._halted.append(pump_id)
        logger.debug("mock_syringe_halt", ID=pump_id,
                     rate=HALT_RATE_UL_PER_MIN, vol=HALT_VOLUME_UL,
                     svolume_mL=HALT_SVOLUME_ML)

    def _drive_head_line(self, high: bool) -> None:
        if self._head_line_high and not high:
            self._physical_head_up = not self._physical_head_up
        self._head_line_high = high

    def head_flip(self) -> None:
        """Toggle the believed head position; pulse the simulated line 0, 1, 0."""
        for level in (False, True, False):
            self._drive_head_line(level)
        self._is_up = not self._is_up
        logger.debug("mock_head_flip", is_up=self._is_up,
                     physical_up=self._physical_head_up)

    def prime_head_line(self) -> str:
        """Drive the simulated line low; moves the physical head only if it was high."""
        self._drive_head_line(False)
        logger.debug("mock_head_line_primed", physical_up=self._physical_head_up)
        return "mock"

    def head_check(self, confirm_fn=None) -> None:
        """Confirm head position via callback (no ``input()`` in mock)."""
        if confirm_fn is None:
            # In mock mode, assume retracted
            self._is_up = True
            return
        if not confirm_fn("Is the head retracted? (y/n) "):
            self.head_flip()

    def is_head_up(self) -> bool:
        """Registered head position (``True`` = retracted/raised, safe)."""
        return self._is_up

    def set_head_state(self, is_up: bool) -> None:
        """Register the head position without motion (operator verification)."""
        self._is_up = bool(is_up)
        logger.debug("mock_head_state_registered", is_up=self._is_up)

    def head_retract(self) -> None:
        """Ensure head is retracted."""
        if not self._is_up:
            self.head_flip()

    def head_descend(self) -> None:
        """Ensure head is lowered."""
        if self._is_up:
            self.head_flip()

    def syr_end(self) -> None:
        pass
