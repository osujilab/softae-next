"""Run A's anneal on the ``run`` route of ``softae-campaign-handcast`` (build step 2, H9).

``docs/SubAgent docs/handcast_adopt_spec.md`` §3, §6 H9-H10. After run A registers
the wells (:mod:`softae.core.campaign_handcast`), :func:`anneal_or_park` commands
the ANNEAL phase's rest conditions, retracts the head if the registered belief says
lowered, and executes the anneal steps the plan compiled
(:func:`~softae.core.campaign_handcast_plan.anneal_phase_steps`, a mirror of the
campaign engine's). Any failure or interrupt here has moved the rig, so it PARKS
exactly once and marks the exception (:func:`parked_by_run_a`), so that no caller
parks a second time.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import structlog

from softae.core import campaign_adopt as adopt
from softae.core.campaign_events import open_conditions_publisher
from softae.core.campaign_handcast_plan import HANDCAST_MODE, HandcastPlan

logger = structlog.get_logger(__name__)

REST_CONDITIONS_EVENT = "handcast_rest_conditions"
HEAD_RETRACT_EVENT = "handcast_head_retract"
ANNEAL_STARTED_EVENT = "handcast_anneal_started"
ANNEAL_COMPLETED_EVENT = "handcast_anneal_completed"
ANNEAL_FAILED_EVENT = "handcast_anneal_failed"
#: Set on an exception once run A has parked for it: ``{"run_a", "rest_head"}``.
_PARKED_ATTR = "handcast_run_a_parked"


class AnnealFailed(RuntimeError):
    """Run A's anneal failed after the rig moved: parked, ``error``, no run B."""

    def __init__(self, run_a: str, cause: BaseException) -> None:
        super().__init__(f"run A {run_a} anneal failed: {type(cause).__name__}: {cause}")
        self.run_a = run_a


def parked_by_run_a(exc: BaseException) -> dict[str, Any] | None:
    """``{"run_a", "rest_head"}`` if run A already parked for *exc*, else ``None``."""
    return getattr(exc, _PARKED_ATTR, None)


def _workflow(plan: HandcastPlan, stem: str, steps: Any) -> Any:
    from softae.workflows.workflow_model import Workflow

    return Workflow(name=f"{plan.spec.name}_handcast_{stem}",
                    description=f"Hand cast run A: {stem}", setup=list(steps), iterations=1,
                    metadata={"source": HANDCAST_MODE, "campaign": plan.spec.name})


async def _rest_conditions(plan: HandcastPlan, run_ctx: tuple, emit: Callable) -> None:
    """The ANNEAL phase's conditions, as the engine emits them at that boundary ("all").

    Written first because the anneal restores the setpoint it FINDS (F11). A
    temperature wait that times out returns ``False`` and the run proceeds, as the
    campaign's does; the RH wait raises, which parks.
    """
    cond = plan.anneal_phase.conditions
    steps = cond.establish_steps("all")
    results = await adopt._run_workflow(*run_ctx, _workflow(plan, "rest_conditions", steps))
    emit(REST_CONDITIONS_EVENT, condition=cond.name, label=cond.label(),
         temp_waits={s.name: results.get(s.name) for s in steps
                     if s.instrument == "temp_controller" and s.method == "wait"})


async def _retract_head(plan: HandcastPlan, run_ctx: tuple, emit: Callable) -> None:
    """Belief-guarded: a retract is issued only when the registered belief says lowered.

    ``head_retract`` flips on the belief with no sensor behind it, so the belief is
    read and recorded first; an unreadable one refuses rather than reads as raised.
    """
    from softae.workflows.workflow_model import WorkflowStep

    is_up = getattr(run_ctx[0].get("syringe"), "is_head_up", None)
    if not callable(is_up):
        raise RuntimeError("the head position cannot be read; refusing to anneal")
    believed_up = bool(is_up())
    if not believed_up:
        step = WorkflowStep(name="handcast_head_retract", instrument="syringe",
                            method="head_retract", params={})
        await adopt._run_workflow(*run_ctx, _workflow(plan, "head_retract", [step]))
    emit(HEAD_RETRACT_EVENT, believed_up=believed_up, commanded=not believed_up)


async def _anneal_on_rig(plan: HandcastPlan, *, manager: Any, data_store: Any,
                         run_id: str, emit: Any) -> None:
    """Rest conditions -> belief-guarded retract -> the compiled anneal steps.

    The driver's ``anneal_*`` events reach run A's transcript through the D8 hook,
    as the campaign wires it, and a conditions publisher + heartbeat watch the hold.
    """
    run_ctx = (manager, data_store, run_id)
    temp = manager.get("temp_controller")
    hook = lambda t, p: emit(t, **p)  # noqa: E731 - the D8 hook, as the campaign
    temp.run_id, temp.data_store, temp.on_event = run_id, data_store, hook
    publisher = open_conditions_publisher(data_store.run_dir(run_id), manager=manager)
    if publisher is not None:
        publisher.start()
    if emit.narrator is not None:
        emit.narrator.start_heartbeat()
    try:
        await _rest_conditions(plan, run_ctx, emit)
        await _retract_head(plan, run_ctx, emit)
        anneal = next(s for s in plan.anneal_steps if s.method == "anneal")
        emit(ANNEAL_STARTED_EVENT, task=plan.anneal_phase.anneal_task,
             params=dict(anneal.params), timeout_s=anneal.timeout_s,
             rest_head=plan.rest_head, steps=[s.name for s in plan.anneal_steps])
        t0 = time.monotonic()
        await adopt._run_workflow(*run_ctx, _workflow(plan, "anneal", plan.anneal_steps))
        emit(ANNEAL_COMPLETED_EVENT, elapsed_s=round(time.monotonic() - t0, 1))
    finally:
        if publisher is not None:
            await publisher.aclose()
        if getattr(temp, "on_event", None) is hook:
            temp.on_event = None


def _park_run_a(manager: Any, plan: HandcastPlan, run_id: str, data_store: Any,
                emit: Callable, exc: BaseException) -> None:
    """MIRRORS ``campaign_adopt._park_on_abort``'s park and alert. Never raises.

    Not reused: that one names the run "campaign adopt" in its reason and alert, and
    closes the row itself; run A's row is closed by its own caller, with its event.
    """
    from softae.core.alerts import CRITICAL, Alert, raise_alert
    from softae.core.shutdown import park_on_shutdown

    reason = (f"hand cast '{plan.spec.name}' anneal aborted: "
              f"{type(exc).__name__}: {exc}")[:300]
    try:
        result = park_on_shutdown(manager, reason)
        if result is not None:
            emit("park", reason=reason)
            emit("safe_park", ok=result.ok, actions=result.actions,
                 errors=result.errors, skipped=result.skipped)
            raise_alert(Alert(kind="park", severity=CRITICAL, run_id=run_id,
                              message=f"Hand cast '{plan.spec.name}' anneal aborted and "
                                      f"was parked: {type(exc).__name__}",
                              details={"error": str(exc)[:500],
                                       "safe_park_ok": bool(result.ok),
                                       "safe_park_errors": list(result.errors)}),
                        data_store=data_store)
    except Exception:
        logger.warning("handcast_anneal_park_failed", exc_info=True)


async def anneal_or_park(plan: HandcastPlan, *, manager: Any, data_store: Any,
                         run_id: str, emit: Any) -> None:
    """H9-H10: anneal; on ANY failure or interrupt park once, mark, and raise.

    An ``Exception`` becomes :class:`AnnealFailed`; an interrupt (``KeyboardInterrupt``,
    ``asyncio.CancelledError``) is re-raised as itself. Both carry the
    :func:`parked_by_run_a` marker, so an outer unwind does not park again.
    """
    try:
        await _anneal_on_rig(plan, manager=manager, data_store=data_store,
                             run_id=run_id, emit=emit)
    except BaseException as exc:
        _park_run_a(manager, plan, run_id, data_store, emit, exc)
        marker = {"run_a": run_id, "rest_head": plan.rest_head}
        setattr(exc, _PARKED_ATTR, marker)
        if not isinstance(exc, Exception):
            raise
        failed = AnnealFailed(run_id, exc)
        setattr(failed, _PARKED_ATTR, marker)
        raise failed from exc
