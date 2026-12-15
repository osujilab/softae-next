"""Liquid-handling coordinator — composite stage+syringe deposition routines.

Faithful ports of the legacy ``SoftAE_classPkg/liquid_handling.py`` routines,
which coordinate the linear **stage** and the **syringe** pump as a single
higher-level operation (move → descend → dispense → wait → retract → wick).
Because the :class:`~softae.workflows.workflow_executor.WorkflowExecutor`
dispatches one ``instrument.method`` per step, these multi-instrument
sequences cannot live on the stage or syringe driver alone; they are hosted
here on a coordinator instrument that reaches the stage and syringe through the
shared :class:`~softae.server.manager.InstrumentManager`.

Design notes
------------
* **Positions are split by concern.** ``flush``/``wick`` are apparatus-fixed
  (same every run) and are passed as bound task params.  The *electrode* target
  (``x``/``y`` in :meth:`single_drop_simul`) is per-channel and is injected at
  run time by the HT Experiment tab — Process Config never encodes a channel.
* **Timing is faithful but scalable.** Each routine derives its dwell/elution
  waits from rate/volume exactly as the legacy code did, but multiplies every
  wait by ``time_scale`` (default ``1.0``) so tests and mock runs can pass a
  small factor and complete quickly.
* Sub-instrument calls go through ``inst.execute(...)`` so each acquires its own
  per-instrument lock; the coordinator holds only its own lock for the duration
  of a routine, which is a different lock and therefore never deadlocks.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import structlog

from softae.drivers import contracts
from softae.errors import InstrumentError
from softae.server.base_instrument import BaseInstrument, InstrumentState

logger = structlog.get_logger(__name__)

#: Attribute name used to tag an in-flight deposition error with whether elution
#: was already commanded (the double-dispense point of no return).
DISPENSE_COMMITTED_ATTR = "dispense_committed"


def _annotate_dispense_committed(exc: BaseException, committed: bool) -> None:
    """Tag *exc* with the deposition point-of-no-return flag, best-effort.

    Read by :class:`~softae.workflows.workflow_executor.WorkflowExecutor` to
    decide, on a recoverable deposit failure, between replay-from-precondition
    (``committed=False`` — nothing dispensed) and skip-channel (``committed=True``
    — a retry would double-dispense). A deeper composite call may have already
    set the flag, so it is never overwritten; some built-in exceptions reject
    attribute assignment, hence the guard.
    """
    try:
        if not hasattr(exc, DISPENSE_COMMITTED_ATTR):
            setattr(exc, DISPENSE_COMMITTED_ATTR, committed)
    except Exception:
        pass


def _star_coordinates(
    n_points: int, cx: float, cy: float, outer_radius: float, inner_radius: float
) -> tuple[list[float], list[float]]:
    """Vertices of an ``n_points`` star about ``(cx, cy)`` — port of ``star_coordinates``.

    Alternates outer/inner radius vertices (a negative ``inner_radius`` inverts
    the inner points, giving the classic star path used for in-drop mixing).
    """
    xs: list[float] = []
    ys: list[float] = []
    for i in range(n_points + 1):
        a_out = math.pi / 2 + 2 * math.pi * i / n_points
        xs.append(round(cx + outer_radius * math.cos(a_out), 3))
        ys.append(round(cy + outer_radius * math.sin(a_out), 3))
        a_in = a_out + math.pi / n_points
        xs.append(round(cx + inner_radius * math.cos(a_in), 3))
        ys.append(round(cy + inner_radius * math.sin(a_in), 3))
    return xs, ys


# --- Pump plans: every single_pump call a routine will make, before it moves --
#
# Each dispensing routine computes its pump commands ONCE, here, hands the whole
# list to the syringe's non-actuating ``check_pump_rates``, and then dispenses
# from that same list. The plan-time report (``core.preflight``) reaches the same
# planners through :func:`planned_pump_commands`, with the routine's own
# defaults, so there is one derivation of "which pump at which rate" and not two.


class PumpPlanError(ValueError):
    """A routine's pump lists do not line up; the routine refuses before motion."""


@dataclass(frozen=True)
class PumpCommand:
    """One ``single_pump`` call: its arguments exactly as the routine sends them."""

    pump_id: int
    rate: Any
    dispense_vol: Any
    res_vol: Any


@dataclass(frozen=True)
class PumpPlan:
    """A routine's resolved pump lists and the commands they produce, in order."""

    ids: list[int]
    vols: list[Any]
    rates: list[Any]
    #: The rinsing plug (``precondition_flush`` only), commanded before ``commands``.
    plug: list[PumpCommand] = field(default_factory=list)
    commands: list[PumpCommand] = field(default_factory=list)
    #: ``(pump_id, vol)`` left alone below the no-op floor, dead volume and all
    #: (``single_drop_simul`` only).
    skipped: list[tuple[int, float]] = field(default_factory=list)

    @property
    def all_commands(self) -> list[PumpCommand]:
        return [*self.plug, *self.commands]


def plan_single_drop(
    *, ids, vols, deadvols, disp_rate, disp_rates, disp_rate_total, res_vol,
    dispense, **_unused: Any,
) -> PumpPlan:
    """Rates by ``disp_rates`` > split ``disp_rate_total`` > scalar ``disp_rate``.

    A target at or below the no-op floor is skipped with its dead volume.
    """
    deadvols = list(deadvols) if deadvols is not None else [0.0] * len(list(ids))
    ids = list(ids)
    vols = list(vols)
    if disp_rates is not None:
        rates = list(disp_rates)
    elif disp_rate_total is not None:
        from softae.core.dropcast_plan import split_rate

        rates = split_rate(disp_rate_total, vols)
    else:
        rates = [disp_rate] * len(ids)
    if not (len(ids) == len(vols) == len(deadvols) == len(rates)):
        raise PumpPlanError(
            f"ids/vols/deadvols/disp_rates length mismatch: "
            f"{len(ids)}/{len(vols)}/{len(deadvols)}/{len(rates)}")
    commands: list[PumpCommand] = []
    skipped: list[tuple[int, float]] = []
    if dispense:
        for idx, pump_id in enumerate(ids):
            if contracts.is_below_noop_floor(vols[idx]):
                skipped.append((int(pump_id), float(vols[idx])))
                continue
            commands.append(PumpCommand(
                int(pump_id), float(rates[idx]),
                float(vols[idx]) + float(deadvols[idx]), res_vol))
    return PumpPlan(ids, vols, rates, commands=commands, skipped=skipped)


def plan_precondition(
    *, ids, vol_list, rate_list, rate_total, flush_factor, plug_ids, plug_rate,
    plug_vol, plug_res_vol, preload_res_vol, dispense, **_unused: Any,
) -> PumpPlan:
    """The plug on ``plug_ids``, then the preload at ``vol_list × flush_factor``."""
    ids = [int(p) for p in ids]
    vol_list = list(vol_list) if vol_list is not None else []
    if not vol_list:
        raise PumpPlanError("precondition_flush requires vol_list")
    if rate_list is not None:
        rate_list = list(rate_list)
    elif rate_total is not None:
        from softae.core.dropcast_plan import split_rate

        rate_list = split_rate(rate_total, vol_list)
    else:
        raise PumpPlanError("precondition_flush needs rate_list or rate_total")
    if not (len(ids) == len(rate_list) == len(vol_list)):
        raise PumpPlanError(
            f"ids/rate_list/vol_list length mismatch: "
            f"{len(ids)}/{len(rate_list)}/{len(vol_list)}")
    plug = [PumpCommand(int(p), plug_rate, plug_vol, plug_res_vol) for p in plug_ids]
    preload = [
        PumpCommand(pump_id, rate_list[idx], vol_list[idx] * flush_factor,
                    preload_res_vol)
        for idx, pump_id in enumerate(ids)
    ] if dispense else []
    return PumpPlan(ids, vol_list, rate_list, plug=plug, commands=preload)


def preload_wait_s(preload_uL: float, rate_uL_min: float, scale: float = 1.0) -> float:
    """``precondition_flush``'s post-preload wait, in seconds before ``time_scale``.

    ``scale x (60 + 2 x pump time)``. The one definition: the routine sleeps it,
    and the compiler's step-timeout refusal and the Final Check duration estimate
    (through :func:`softae.core.deposition_recipe.precondition_dwell_s`) price
    it. It lives with the routine that sleeps it, which both already import.
    """
    return float(scale) * (60.0 + float(preload_uL) / max(float(rate_uL_min), 1e-9)
                           * 2 * 60.0)


def plan_startup_flush(
    *, ids, disp_rate, disp_vol, disp_vols, disp_rates, res_vol, **_unused: Any,
) -> PumpPlan:
    """Per-pump ``disp_vols`` / ``disp_rates``, else the scalars on every pump."""
    ids = [int(p) for p in ids]
    vols = list(disp_vols) if disp_vols is not None else [disp_vol] * len(ids)
    rates = list(disp_rates) if disp_rates is not None else [disp_rate] * len(ids)
    if not (len(ids) == len(vols) == len(rates)):
        raise PumpPlanError(
            f"ids/disp_vols/disp_rates length mismatch: "
            f"{len(ids)}/{len(vols)}/{len(rates)}")
    commands = [PumpCommand(pump_id, rates[idx], vols[idx], res_vol)
                for idx, pump_id in enumerate(ids)]
    return PumpPlan(ids, vols, rates, commands=commands)


_PLANNERS = {
    "single_drop_simul": plan_single_drop,
    "precondition_flush": plan_precondition,
    "startup_flush": plan_startup_flush,
}


def planned_pump_commands(
    method: str, params: Mapping[str, Any]
) -> list[PumpCommand] | None:
    """The ``single_pump`` calls ``method(**params)`` would make, or ``None``.

    ``None`` means *method* is not a dispensing routine of this handler. The
    params are bound to the routine's own signature first, so the routine's
    defaults (plug ids and rate, ``res_vol``…) apply exactly as at run time.
    Raises ``TypeError`` / :class:`PumpPlanError` where the routine would.
    """
    planner = _PLANNERS.get(method)
    if planner is None:
        return None
    bound = inspect.signature(getattr(AsyncLiquidHandler, method)).bind_partial(
        None, **dict(params))
    bound.apply_defaults()
    args = dict(bound.arguments)
    args.pop("self", None)
    return planner(**args).all_commands


class AsyncLiquidHandler(BaseInstrument):
    """Coordinator instrument for composite stage+syringe deposition routines.

    Holds no hardware of its own.  It drives the ``stage`` and ``syringe``
    instruments registered alongside it in the :class:`InstrumentManager`,
    which must be assigned to :attr:`manager` after construction (the factories
    do this at registration time).
    """

    def __init__(self, name: str = "liquid_handler", config: dict[str, Any] | None = None):
        super().__init__(name, config)
        self.manager: Any = None
        self._stage_name: str = self.config.get("stage_name", "stage")
        self._syringe_name: str = self.config.get("syringe_name", "syringe")

    # --- BaseInstrument interface ---------------------------------------------

    async def connect(self) -> None:
        # Purely a coordinator — nothing to open. Ready as soon as its stage and
        # syringe exist; those are connected independently by the manager.
        logger.info("liquid_handler_connect")
        self._state = InstrumentState.CONNECTED

    async def disconnect(self) -> None:
        self._state = InstrumentState.DISCONNECTED
        logger.info("liquid_handler_disconnect")

    def status(self) -> dict[str, Any]:
        s = self._base_status()
        s.update(stage=self._stage_name, syringe=self._syringe_name)
        return s

    # --- Internal helpers -----------------------------------------------------

    def _instr(self, name: str) -> BaseInstrument:
        """Resolve a sub-instrument from the manager (raises if unavailable)."""
        if self.manager is None:
            raise InstrumentError(
                "no manager wired — cannot reach sub-instruments", instrument=self.name
            )
        return self.manager.get(name)

    async def _stage(self, method: str, **params: Any) -> Any:
        return await self._instr(self._stage_name).execute(method, **params)

    async def _syringe(self, method: str, **params: Any) -> Any:
        return await self._instr(self._syringe_name).execute(method, **params)

    def _log_floor_skips(self, skipped: Sequence[tuple[int, float]]) -> None:
        """Announce targets a plan left alone below the pump no-op floor.

        A skip here never reaches the driver, so the driver's own
        ``pump_skipped_below_floor`` would not fire; a non-zero skip is logged
        here instead, or a sub-floor component would vanish without a record.
        Exact zero is the ordinary "pump unused" case and stays silent.
        """
        for pump_id, value in skipped:
            if value == 0.0:
                continue
            logger.info(
                "pump_skipped_below_floor",
                pump_id=int(pump_id),
                dispense_vol_uL=value,
                floor_uL=contracts.PUMP_NOOP_VOLUME_UL,
                instrument=self._syringe_name,
                site="liquid_handler",
            )

    def _plan(self, planner: Any, **args: Any) -> PumpPlan:
        """Run a pump planner; a misaligned plan refuses as this instrument."""
        try:
            return planner(**args)
        except PumpPlanError as exc:
            raise InstrumentError(str(exc), instrument=self.name) from exc

    async def _precheck_rates(self, commands: Sequence[PumpCommand]) -> None:
        """Ask the syringe, once and without actuating, whether it would refuse any rate.

        Called before the routine's first stage move or head motion, so a refused
        rate leaves the head where it was and nothing dispensed — instead of being
        found by ``single_pump`` on pump *k* with pumps before *k* already running
        and the head down. Goes through the syringe driver (its live counts and
        limits). A refusal is tagged ``dispense_committed = False``: it is true.
        """
        if not commands:
            return
        try:
            await self._syringe(
                "check_pump_rates",
                ids=[c.pump_id for c in commands],
                rates=[c.rate for c in commands],
                vols=[c.dispense_vol for c in commands],
            )
        except Exception as exc:
            _annotate_dispense_committed(exc, False)
            raise

    async def _pump(self, command: PumpCommand) -> None:
        await self._syringe(
            "single_pump", res_vol=command.res_vol, ID=command.pump_id,
            rate=command.rate, dispense_vol=command.dispense_vol,
        )

    @staticmethod
    async def _dwell(seconds: float, time_scale: float) -> None:
        """Sleep ``seconds * time_scale`` (never negative), yielding the loop."""
        await asyncio.sleep(max(0.0, float(seconds) * float(time_scale)))

    # --- Composite routines (ports of liquid_handling.py) ---------------------

    async def startup_flush(
        self,
        flush_x: float,
        flush_y: float,
        wick_x: float,
        wick_y: float,
        disp_rate: float,
        disp_vol: float,
        ids: Sequence[int] = (0, 1),
        disp_vols: Sequence[float] | None = None,
        disp_rates: Sequence[float] | None = None,
        res_vol: float = 1000.0,
        settle_factor: float = 1.5,
        post_flush_dwell_s: float = 60.0,
        wick_dwell_s: float = 5.0,
        time_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Prime the syringe lines at startup — port of ``startUpFlush``.

        A daily line-clearing prime.  Retracts the head, moves to the flush
        basin, dispenses from each pump in ``ids``, waits for the flush to
        complete, then wicks residual liquid.  Apparatus-fixed positions only.

        Per-pump volumes/rates: pass ``disp_vols`` / ``disp_rates`` (lists
        matching ``ids``) to use different amounts per pump; otherwise the scalar
        ``disp_vol`` / ``disp_rate`` is applied to every pump.

        Every pump's rate is checked by the syringe before the head or stage moves.
        """
        plan = self._plan(
            plan_startup_flush, ids=ids, disp_rate=disp_rate, disp_vol=disp_vol,
            disp_vols=disp_vols, disp_rates=disp_rates, res_vol=res_vol)
        ids, vols, rates = plan.ids, plan.vols, plan.rates
        await self._precheck_rates(plan.all_commands)

        await self._syringe("head_retract")
        await self._stage("move_to", x=flush_x, y=flush_y)
        await self._syringe("head_descend")
        for command in plan.commands:
            await self._pump(command)
        # Legacy: sleep(vol/rate * settle_factor * 60 + post_flush_dwell); the
        # longest single-pump dispense governs the settle wait.
        longest = max((v / max(r, 1e-9) for v, r in zip(vols, rates)), default=0.0)
        settle = longest * settle_factor * 60.0 + post_flush_dwell_s
        await self._dwell(settle, time_scale)

        await self._syringe("head_retract")
        await self._stage("move_to", x=wick_x, y=wick_y)
        await self._syringe("head_descend")
        await self._dwell(wick_dwell_s, time_scale)
        await self._syringe("head_retract")

        logger.info("startup_flush_done", ids=ids, disp_vols=vols)
        return {"flushed_ids": ids, "dispensed_uL": vols}

    async def single_drop_simul(
        self,
        x: float,
        y: float,
        wick_x: float,
        wick_y: float,
        ids: Sequence[int],
        disp_rate: float,
        vols: Sequence[float],
        deadvols: Sequence[float] | None = None,
        disp_rates: Sequence[float] | None = None,
        disp_rate_total: float | None = None,
        settle_factor: float = 2.0,
        settle_base_s: float = 30.0,
        res_vol: float = 10000.0,
        elution_wait_s: float = 240.0,
        wick_dwell_s: float = 5.0,
        dispense: bool = True,
        time_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Dispense one drop at the electrode ``(x, y)`` — port of ``singleDrop_simul``.

        All components are dispensed simultaneously (varied by volume), then a
        single ``elution_wait_s`` allows the pumps to finish and the drop to mix,
        before the head retracts and wicks.  ``(x, y)`` is the per-channel
        electrode target injected by the HT tab at run time.

        Rate precedence (each pump extrudes at its own rate for equal duration):

        * ``disp_rates`` — an explicit per-pump list (the HT tab precomputes this);
        * else ``disp_rate_total`` — a single total rate **split** here across the
          pumps in proportion to ``vols`` (the autonomous path, whose per-pump
          volumes are only known at run time). When given with ``settle_factor``,
          the settling wait is derived: ``(Σvol / disp_rate_total) × 60 ×
          settle_factor + settle_base_s`` (overriding ``elution_wait_s``);
        * else the scalar ``disp_rate`` applied to every pump (legacy behavior).

        Both split paths reuse :func:`softae.core.dropcast_plan.split_rate`.

        The pump commands are computed once (:func:`plan_single_drop`), checked
        by the syringe **before the stage move and head descent**, and dispensed
        from that same list. A component at or below the pump no-op floor (zero,
        or a solver residue) means "leave this pump alone": it is skipped with
        its dead volume, and does not mark the drop committed, so a later
        real-pump failure can still safely replay rather than skip the channel.
        """
        plan = self._plan(
            plan_single_drop, ids=ids, vols=vols, deadvols=deadvols,
            disp_rate=disp_rate, disp_rates=disp_rates,
            disp_rate_total=disp_rate_total, res_vol=res_vol, dispense=dispense)
        ids, vols = plan.ids, plan.vols
        self._log_floor_skips(plan.skipped)
        # Derive the settling wait from the total rate when requested (the
        # autonomous path, where the drop volume is only known at run time).
        if disp_rate_total is not None and settle_factor is not None:
            total_v = sum(float(v) for v in vols)
            duration_s = (total_v / max(float(disp_rate_total), 1e-9)) * 60.0
            elution_wait_s = duration_s * float(settle_factor) + float(settle_base_s)

        # Track the point of no return: once any pump has been commanded to
        # elute, this drop cannot be safely re-cast (a retry would double-
        # dispense). We tag any raised error with `dispense_committed` so the
        # executor can choose replay-from-precondition (not yet committed) vs
        # skip-channel (already committed). See WorkflowExecutor recovery.
        dispense_committed = False
        try:
            await self._precheck_rates(plan.commands)
            await self._stage("move_to", x=x, y=y)
            await self._syringe("head_descend")
            for command in plan.commands:
                dispense_committed = True  # about to command elution
                await self._pump(command)
            await self._dwell(elution_wait_s, time_scale)

            await self._syringe("head_retract")
            await self._stage("move_to", x=wick_x, y=wick_y)
            await self._syringe("head_descend")
            await self._dwell(wick_dwell_s, time_scale)
            await self._syringe("head_retract")
        except Exception as exc:
            _annotate_dispense_committed(exc, dispense_committed)
            raise

        logger.info("single_drop_simul_done", x=x, y=y, ids=ids, vols=vols)
        return {"electrode_xy": [x, y], "dispensed_ids": ids}

    async def precondition_flush(
        self,
        flush_x: float,
        flush_y: float,
        wick_x: float,
        wick_y: float,
        ids: Sequence[int],
        rate_list: Sequence[float] | None = None,
        vol_list: Sequence[float] | None = None,
        rate_total: float | None = None,
        flush_factor: float = 3.0,
        plug_ids: Sequence[int] = (0, 2),
        plug_rate: float = 1500.0,
        plug_vol: float = 30.0,
        plug_res_vol: float = 1000.0,
        preload_res_vol: float = 1000.0,
        plug_settle_s: float = 80.0,
        plug_dwell_s: float = 20.0,
        wick_dwell_s: float = 5.0,
        dispense: bool = True,
        time_scale: float = 1.0,
        preload_wait_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Precondition the lines with the next formulation — port of ``preconditionFlush``.

        Unlike :meth:`startup_flush` (a fixed daily prime), this varies by the
        formulation fed to it: it wicks, pushes a water/rinsing-agent **plug**
        (``plug_ids``), then **pre-loads** the next composition at scaled volumes
        (``vol_list[i] * flush_factor``) and per-pump rates.

        Rates: pass an explicit per-pump ``rate_list`` (the HT tab precomputes it),
        or a single ``rate_total`` that is **split** here across the pumps in
        proportion to ``vol_list`` (the autonomous path) via
        :func:`softae.core.dropcast_plan.split_rate`.

        (The legacy plug loop referenced an undefined ``idx``; here the plug uses
        the explicit ``plug_rate`` / ``plug_vol``.)

        ``preload_wait_scale`` multiplies the post-preload wait
        (``60 + 2 x pump time``). Pumps are triggered and return at once, so that
        wait is the only thing between the preload and the head leaving the
        basin. ``wick_dwell_s`` is paid at both wick visits.
        """
        plan = self._plan(
            plan_precondition, ids=ids, vol_list=vol_list, rate_list=rate_list,
            rate_total=rate_total, flush_factor=flush_factor, plug_ids=plug_ids,
            plug_rate=plug_rate, plug_vol=plug_vol, plug_res_vol=plug_res_vol,
            preload_res_vol=preload_res_vol, dispense=dispense)
        ids, vol_list, rate_list = plan.ids, plan.vols, plan.rates
        # Plug and preload rates together, before the first motion (the wick).
        await self._precheck_rates(plan.all_commands)

        # Wick first.
        await self._stage("move_to", x=wick_x, y=wick_y)
        await self._syringe("head_descend")
        await self._dwell(wick_dwell_s, time_scale)
        await self._syringe("head_retract")

        # Go to the flush basin and descend. **Not part of the plug block**, even
        # though it reads like it: the head stays down from here through the
        # preload below, which dispenses at this basin. Skipping the move with
        # the plug would preload into wherever the head happened to be.
        await self._stage("move_to", x=flush_x, y=flush_y)
        await self._syringe("head_descend")

        # Push a rinsing-agent plug. An empty ``plug_ids`` is a deliberate
        # configuration (operator ruling 2026-09-24: the campaign's precondition
        # keeps the composition preload and drops the plug), and the loop is then
        # empty on its own — but ``plug_settle_s`` is a settle for a plug that
        # was never pushed, and at 80 s per channel that is 640 s of dead time on
        # an 8-well run. It is skipped with the thing it waits for.
        if plan.plug:
            for command in plan.plug:
                await self._pump(command)
                await self._dwell(plug_dwell_s, time_scale)
            await self._dwell(plug_settle_s, time_scale)
        else:
            logger.info("precondition_plug_skipped", ids=ids,
                        skipped_settle_s=float(plug_settle_s))

        # Pre-load the next composition at scaled volumes (empty unless dispense).
        for command in plan.commands:
            await self._pump(command)
        await self._dwell(preload_wait_s(sum(vol_list) * flush_factor, sum(rate_list),
                                         preload_wait_scale), time_scale)

        # Wick again.
        await self._syringe("head_retract")
        await self._stage("move_to", x=wick_x, y=wick_y)
        await self._syringe("head_descend")
        await self._dwell(wick_dwell_s, time_scale)
        await self._syringe("head_retract")

        logger.info("precondition_flush_done", ids=ids, vol_list=vol_list,
                    flush_factor=flush_factor, preload_wait_scale=preload_wait_scale,
                    wick_dwell_s=wick_dwell_s)
        return {"preconditioned_ids": ids, "preload_uL": [v * flush_factor for v in vol_list]}

    async def star_mix(
        self,
        x: float,
        y: float,
        r_extent: float = 1.5,
        n_points: int = 6,
        dwell_s: float = 0.3,
        descend: bool = True,
        time_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Star-pattern in-drop mixing at ``(x, y)`` — port of ``mix`` / ``move_and_mix``.

        Moves to the drop centre, (optionally) lowers the head, traces an
        ``n_points`` star of radius ``r_extent`` dwelling ``dwell_s`` at each
        vertex, returns to centre, then retracts.  Set ``descend=False`` to trace
        the pattern with the head already positioned (the bare legacy ``mix``).
        """
        await self._stage("move_to", x=x, y=y)
        if descend:
            await self._syringe("head_descend")
        await self._dwell(dwell_s, time_scale)

        # The ONLY sequence that legitimately translates the stage with the head
        # lowered — tracing the pattern *is* the point, so it opts out of the
        # head guard explicitly rather than being silently exempt.
        # Unconditional: with descend=True this method just lowered the head, and
        # with descend=False the caller lowered it before handing over (the bare
        # legacy ``mix``). Either way the tip is in the drop for the whole trace.
        xs, ys = _star_coordinates(n_points, x, y, r_extent, -r_extent)
        for vx, vy in zip(xs, ys):
            await self._stage("move_to", x=vx, y=vy, head_may_be_down=True)
            await self._dwell(dwell_s, time_scale)
        await self._stage("move_to", x=x, y=y, head_may_be_down=True)

        if descend:
            await self._syringe("head_retract")

        logger.info("star_mix_done", x=x, y=y, n_points=n_points, r_extent=r_extent)
        return {"center": [x, y], "vertices": len(xs)}
