"""Register hand-cast wells (run A), then read them on the adopt route (run B).

``docs/SubAgent docs/handcast_adopt_spec.md`` §3, §5, §6 (build step 1: the
``measure`` and ``read`` routes; rulings 2026-12-14). Run A writes what a campaign
cast would have left — occupancy, formulation rows with the twin's thickness and
area, ``suggestion`` and ``well_cast`` events — moves nothing, and finishes
``done``. Run B is an ordinary :func:`~softae.core.campaign_adopt.run_adoption` of
run A, with the sheet's reference wells kept out of the settle criterion (Q11).
The operator's own anneal is recorded on run A (:data:`HANDCAST_ANNEAL_EVENT`) and
carried into run B's anneal record by ``campaign_adopt_plan._anneal_record`` (E1).

On the ``run`` route (build step 2, H9) run A goes on, after registering, to
command the ANNEAL phase's rest conditions, retract the head if the registered
belief says lowered, and execute the anneal steps the plan compiled
(:func:`~softae.core.campaign_handcast_plan.anneal_phase_steps`, a mirror of the
campaign engine's). The driver's ``anneal_*`` events land in run A's transcript,
which is where run B's anneal record reads the hold from (E1, source run-record).
A failure there PARKS (the heater may be at the cure temperature) and no run B
follows; a failure during registration still does not. The anneal half lives in
:mod:`softae.core.campaign_handcast_anneal`.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, Callable

import structlog

from softae.core import campaign_adopt as adopt
from softae.core.campaign_adopt import _Emitter
from softae.core.campaign_adopt_plan import HANDCAST_ANNEAL_EVENT
from softae.core.campaign_events import open_narrator, read_events
from softae.core.campaign_handcast_anneal import (  # AnnealFailed re-exported for the CLI
    ANNEAL_FAILED_EVENT,
    AnnealFailed,
    anneal_or_park,
    parked_by_run_a,
)
from softae.core.campaign_handcast_plan import (
    CURED_BY_EVENT,
    HANDCAST_MODE,
    ROUTE_RUN,
    HandcastPlan,
)
from softae.core.handcast_sheet import ROLE_REFERENCE, HandcastSheet

logger = structlog.get_logger(__name__)

#: Byte copy of the input sheet in run A's directory.
HANDCAST_SOURCE = "handcast_source.toml"
#: Resolved wells, twin outputs, composition and the anneal report, in run A's directory.
HANDCAST_SIDECAR = "handcast.json"
SHEET_EVENT = "handcast_sheet"
INCONSISTENT_EVENT = "handcast_anneal_inconsistent"
#: A stage setpoint within this of the stated cure setpoint means the hold is still on.
_SP_STILL_ON_C = 1.0


@dataclass
class HandcastResult:
    run_a: str
    adoption: Any = None          # AdoptionResult | None


class RegistrationFailed(RuntimeError):
    """Run A failed. It moved nothing, so nothing is parked; the row is finalised ``error``."""

    def __init__(self, run_a: str, cause: BaseException) -> None:
        super().__init__(f"run A {run_a or '(not started)'} failed: "
                         f"{type(cause).__name__}: {cause}")
        self.run_a = run_a


def _start_run_a(plan: HandcastPlan, data_store: Any) -> str:
    from softae.config import loader
    from softae.core.autonomous_wiring import config_snapshot
    from softae.core.deposition_steps import resolve_pcb

    spec, sheet = plan.spec, plan.sheet
    try:
        config_hash = loader.config_hash()
    except Exception:
        logger.warning("handcast_config_hash_unavailable", exc_info=True)
        config_hash = ""
    snapshot, _source, _reason = config_snapshot()
    return data_store.start_run(
        f"{spec.name}_handcast", snapshot, mode=HANDCAST_MODE,
        pcb_name=resolve_pcb(spec.pcb_name)[0], eis_preset=spec.measurement.preset,
        campaign=spec.name, config_hash=config_hash,
        annotation=json.dumps({"sheet_sha256": sheet.sha256, "operator": sheet.operator,
                               "route": plan.route, "sheet": str(sheet.path)}))


def _write_sidecars(plan: HandcastPlan, run_dir: Any) -> None:
    sheet = plan.sheet
    (run_dir / HANDCAST_SOURCE).write_bytes(sheet.path.read_bytes())
    (run_dir / HANDCAST_SIDECAR).write_text(json.dumps({
        "sheet": str(sheet.path), "sheet_sha256": sheet.sha256, "board_id": sheet.board_id,
        "wells": [w.as_dict() for w in plan.wells],
        "reference_channels": sorted(sheet.reference_channels),
        "confounding": None if plan.confound is None else {
            "correlation": plan.confound.correlation, "verdict": plan.confound.verdict},
        "anneal": None if sheet.anneal is None else sheet.anneal.as_event(),
    }, indent=2, default=str), encoding="utf-8")


def _register_wells(plan: HandcastPlan, data_store: Any, run_id: str,
                    emit: Callable) -> dict[int, str]:
    """Formulation, occupancy and the two events per well. No pump moves (F7, Q6)."""
    from softae.core.autonomous_wiring import mint_sample_uuid, resolve_pcb
    from softae.core.geometry import deposit_area_mm2

    sheet = plan.sheet
    area = deposit_area_mm2(resolve_pcb(plan.spec.pcb_name)[1])
    uuids: dict[int, str] = {}
    for i, w in enumerate(plan.wells):
        emit("suggestion", iteration=i, params=dict(w.params))
    for i, w in enumerate(plan.wells):
        uuid = uuids[w.electrode] = mint_sample_uuid()
        label = sheet.solutions[w.solution].label
        data_store.record_formulation(
            run_id, w.electrode, total_uL=w.volume_uL, solution_name=label,
            dep_fraction=w.dep_fraction, predicted_thickness_um=w.predicted_um,
            deposit_area_mm2=area, thickness_method="predicted", sample_uuid=uuid,
            notes=f"handcast: by {sheet.operator} {sheet.cast_started_at}..."
                  f"{sheet.cast_ended_at}; stocks {json.dumps(w.per_stock_uL)}")
        data_store.record_electrode_cast(sheet.board_id, w.electrode, run_id=run_id,
                                         iteration=i, sample_uuid=uuid)
        emit("well_cast", board=sheet.board_id, channel=w.electrode, iteration=i,
             params=dict(w.params), sample_uuid=uuid, confirmed=True, cast_by="hand",
             cast_at=sheet.cast_started_at, cast_ended_at=sheet.cast_ended_at,
             solution=w.solution, role=w.role, volume_uL=w.volume_uL,
             predicted_thickness_um=w.predicted_um)
    return uuids


def _record_thickness_plan(plan: HandcastPlan, data_store: Any, run_id: str) -> None:
    """Q8: ``handcast-<run A>`` so ``softae-thickness check/fit`` know the levels."""
    from softae.core.thickness_series import ThicknessPlan

    sample = {w.electrode: w.target_um for w in plan.wells if w.role != ROLE_REFERENCE}
    if not sample:
        return
    data_store.record_thickness_plan(ThicknessPlan(
        plan_id=f"handcast-{run_id}", levels_um=tuple(sorted(set(sample.values()))),
        assignment=sample,
        achieved_correlation=(plan.confound.correlation if plan.confound is not None
                              else float("nan")),
        notes=f"hand cast {plan.spec.name}; reference wells "
              f"{sorted(plan.sheet.reference_channels)} not in the series"))


def _anneal_events(plan: HandcastPlan, env: dict[str, Any], emit: Callable) -> None:
    """The operator's anneal, verbatim; a warning if the stage contradicts it (never blocks)."""
    anneal = plan.sheet.anneal
    if anneal is None:
        return
    emit(HANDCAST_ANNEAL_EVENT, **anneal.as_event())
    sp = env.get("stage_temp_sp_C")          # setpoint_C was validated finite by the plan
    if sp is not None and abs(sp - float(anneal.setpoint_C)) <= _SP_STILL_ON_C:
        emit(INCONSISTENT_EVENT, reason="hold_ended_at is in the past but the stage "
             f"setpoint still reads {sp} C (stated cure {anneal.setpoint_C} C)",
             hold_ended_at=anneal.hold_ended_at, stage_temp_sp_C=sp)


def _finalise_error(data_store: Any, run_id: str, emit: Callable, exc: BaseException,
                    event: str = "handcast_registration_failed") -> None:
    """Close run A ``error`` and say why. Never raises."""
    try:
        emit(event, error=f"{type(exc).__name__}: {exc}"[:300])
        if run_id and not (data_store.run_outcome(run_id) or {}).get("finished", True):
            data_store.finish_run(run_id, "error")
    except Exception:
        logger.warning("handcast_finalize_failed", run_id=run_id, exc_info=True)


async def run_handcast_register(plan: HandcastPlan, *, manager: Any, data_store: Any,
                                on_event: Callable[[dict[str, Any]], Any] | None = None,
                                chain_id: str | None = None) -> str:
    """Run A on a CONNECTED manager: register, record, (route ``run``) anneal, ``done``.

    *chain_id* (the one-command chain, single-read spec §2.4) joins the cure link.

    Registration writes records and moves nothing, so a failure there does NOT
    park: a safe-park would change heater, lamp and valve state on a rig whose
    conditions the operator set by hand. The row is finalised ``error``, the
    failure is an event, and :class:`RegistrationFailed` is raised. A failure in the
    anneal (route ``run``) has moved the rig: it parks, finalises ``error`` and
    raises :class:`AnnealFailed`.
    """
    from softae.core.conditions_capture import read_environment
    from softae.core.run_lock import held_run_lock, retitle_run_lock, rig_is_simulated

    if not plan.ok:
        raise adopt.AdoptionRefused("; ".join(plan.refusals))
    emit, run_id, claim = _Emitter(on_event), "", ExitStack()
    sheet = plan.sheet
    try:
        run_id = _start_run_a(plan, data_store)
        run_dir = data_store.run_dir(run_id)
        if not rig_is_simulated(manager):
            what = f"{HANDCAST_MODE}:{plan.spec.name}:{run_id}"
            claim.enter_context(held_run_lock(what=what, log_path=str(run_dir)))
            retitle_run_lock(what=what, log_path=str(run_dir))
        emit.narrator = open_narrator(run_dir)
        emit("run_started", run_id=run_id, spec=plan.spec.name, mode=HANDCAST_MODE)
        _write_sidecars(plan, run_dir)
        emit(SHEET_EVENT, path=str(sheet.path), sha256=sheet.sha256, operator=sheet.operator,
             board_id=sheet.board_id, board_label=sheet.board_label,
             cast_started_at=sheet.cast_started_at, cast_ended_at=sheet.cast_ended_at,
             reference_channels=sorted(sheet.reference_channels))
        emit("handcast_route", route=plan.route)
        env = dict(read_environment(manager))
        emit("stage_at_registration", **env)
        _register_wells(plan, data_store, run_id, emit)
        _record_thickness_plan(plan, data_store, run_id)
        _anneal_events(plan, env, emit)
        if plan.with_run:                    # §2.2: the link is recorded once, here
            emit(CURED_BY_EVENT, campaign=sheet.cure_campaign, run_id=plan.with_run,
                 **({"chain_id": chain_id} if chain_id else {}))
        if plan.route == ROUTE_RUN:
            await anneal_or_park(plan, manager=manager, data_store=data_store,
                                 run_id=run_id, emit=emit)
        data_store.finish_run(run_id, "done")
        emit("run_finished", run_id=run_id, status="done", n_wells=len(plan.wells))
        return run_id
    except AnnealFailed as exc:
        _finalise_error(data_store, run_id, emit, exc.__cause__ or exc, ANNEAL_FAILED_EVENT)
        raise
    except Exception as exc:
        _finalise_error(data_store, run_id, emit, exc)
        raise RegistrationFailed(run_id, exc) from exc
    except BaseException as exc:            # an interrupt: recorded; parked only if annealing
        _finalise_error(data_store, run_id, emit, exc,
                        ANNEAL_FAILED_EVENT if parked_by_run_a(exc) else
                        "handcast_registration_failed")
        raise
    finally:
        if emit.narrator is not None:
            await emit.narrator.aclose()
        claim.close()


def _cured_by(data_store: Any, run_a: str, with_run: str | None,
               sheet: HandcastSheet) -> tuple[str | None, list[str]]:
    """``(the campaign run that cured run A's board, refusals)`` (§2.2 recovery).

    ``--with-run`` defaults to run A's :data:`CURED_BY_EVENT`; a different value
    refuses (the link is recorded once). A cure sheet with neither refuses.
    """
    try:
        events = read_events(data_store.run_dir(run_a))[0]
    except OSError:
        events = []
    recorded = next((e.get("run_id") for e in reversed(events)
                     if e.get("type") == CURED_BY_EVENT), None)
    if with_run and recorded and with_run != recorded:
        return None, [f"--with-run {with_run} differs from the campaign run {run_a} "
                      f"recorded as its cure ({recorded}); the link is recorded once"]
    chosen = with_run or recorded
    if chosen is None and sheet.cure_campaign:
        return None, [f"[handcast.cure] names campaign '{sheet.cure_campaign}', but run "
                      f"{run_a} recorded no `{CURED_BY_EVENT}` and no --with-run was given"]
    return chosen, []


def plan_read(sheet: HandcastSheet, data_store: Any, run_a: str, *,
              anneal_ended_utc: str | None = None, anneal_note: str | None = None,
              with_run: str | None = None) -> Any:
    """Run B's plan: adopt's own, plus the hand-cast refusals.

    Run A must be a hand-cast registration, and the sheet's reference wells must be
    the ones run A recorded — the settle exclusion is read from the file, so a file
    edited since registration must not quietly change which wells hold the gate.
    A board cured by a campaign (``[handcast.cure]``) is read with that campaign
    run's wells as the extra source (*with_run*, defaulting to run A's record).
    The sheet's ``[handcast.reread]`` (reread spec §3.2) also reads again the wells
    of the finished reads it names, and its ``[handcast.roles]`` (§11) is resolved
    over the wells planned here, as run B will resolve it; without either section the
    plan is exactly as before.
    """
    from softae.core.handcast_sheet import altered_refusals, reread_refusals, roles_refusals

    cured_by, link_refusals = (_cured_by(data_store, run_a, with_run, sheet)
                               if data_store.run_outcome(run_a) is not None else (None, []))
    asked = sheet.reread
    plan = adopt.plan_adoption(sheet.spec, data_store, run_a,
                               anneal_ended_utc=anneal_ended_utc, anneal_note=anneal_note,
                               extra_runs=(cured_by,) if cured_by else (),
                               reread=asked.to_reread() if asked is not None else None)
    if plan.run_unknown:
        return plan
    extra = list(link_refusals) + reread_refusals(sheet) + roles_refusals(sheet)
    if asked is not None:
        extra += altered_refusals(sheet, [w.channel for w in plan.wells if w.reread_of],
                                  read=plan.channels)
    if sheet.settle_declared and not roles_refusals(sheet):
        _roles, why = resolved_roles(sheet, plan)
        extra += why
    row = next((r for r in data_store.query_runs() if r["run_id"] == run_a), {})
    if row.get("workflow_mode") != HANDCAST_MODE:
        extra.append(f"run {run_a} is a {row.get('workflow_mode')!r} run, not a hand-cast "
                     f"registration ({HANDCAST_MODE!r})")
    try:
        recorded = next((e.get("reference_channels") for e in
                         read_events(data_store.run_dir(run_a))[0]
                         if e.get("type") == SHEET_EVENT), None)
    except OSError:
        recorded = None
    if recorded is None:
        extra.append(f"run {run_a} recorded no `{SHEET_EVENT}` event, so its reference "
                     "wells are unknown")
    elif sorted(recorded) != sorted(sheet.reference_channels):
        extra.append(f"the sheet's reference wells {sorted(sheet.reference_channels)} "
                     f"differ from those run {run_a} registered {sorted(recorded)}")
    return replace(plan, refusals=plan.refusals + tuple(extra)) if extra else plan


async def run_read(sheet: HandcastSheet, adoption: Any, *, manager: Any, data_store: Any,
                   on_event: Callable | None = None, sleep: Any = None,
                   now: Any = None, re_connection: str | None = None,
                   control: Any = None) -> Any:
    """Run B: the adoption of run A, reference wells out of the settle criterion (Q11).

    *re_connection* is the launch's RE-jumper label (``None``: not asked, as before).
    *control* is :func:`~softae.core.campaign_adopt.run_adoption`'s (``None``: a fresh
    one); the chain hands one in, already paused when it carried a pause.
    A ``[handcast.reread]`` or ``[handcast.roles]`` sheet passes ``spectate_every``
    (the spectated wells' cadence, reread spec §3.4, §10), and a roles section its
    groups and ``allow_no_gating`` (§11); with neither section the call is as before.
    """
    return await adopt.run_adoption(
        sheet.spec, adoption, manager=manager, data_store=data_store, on_event=on_event,
        sleep=sleep, now=now, settle_exclude=sheet.reference_channels,
        re_connection=re_connection, control=control, **settle_kwargs(sheet))


def settle_kwargs(sheet: Any) -> dict[str, Any]:
    """``run_adoption``'s cadence and roles for *sheet*; ``{}`` with neither section.

    A sheet stand-in without the attributes (a test double) counts as neither.
    """
    if not getattr(sheet, "settle_declared", False):
        return {}
    out: dict[str, Any] = {"spectate_every": sheet.spectate_every}
    if sheet.roles is not None:
        out.update(roles=dict(sheet.roles.groups),
                   allow_no_gating=sheet.roles.allow_no_gating)
    return out


def resolved_roles(sheet: HandcastSheet, plan: Any) -> tuple[Any, list[str]]:
    """``(ResolvedRoles | None, refusals)``: *sheet*'s roles over run B's planned wells,
    by the resolver ``run_adoption`` itself calls (§11)."""
    from softae.core.settle_roles import RolesRefused, resolve_roles

    kw = settle_kwargs(sheet)
    try:
        return resolve_roles(plan.wells, kw.get("roles"),
                             hand_references=sheet.reference_channels,
                             allow_no_gating=kw.get("allow_no_gating", False)), []
    except RolesRefused as exc:
        return None, [str(exc)]


def roles_line(sheet: HandcastSheet, plan: Any) -> str | None:
    """The ROLES line for ``read``'s page (§11); ``None`` when there is none to print:
    no roles section and no spectated well, or a plan that refused."""
    if not sheet.settle_declared or not plan.ok:
        return None
    roles, _why = resolved_roles(sheet, plan)
    if roles is None or (sheet.roles is None and not roles.spectated):
        return None
    return f"ROLES: {roles.describe()}"


class HandcastReadRefused(adopt.AdoptionRefused):
    """Run A registered the wells, but run B's plan refused; ``read`` finishes later."""

    def __init__(self, run_a: str, adoption: Any) -> None:
        super().__init__("; ".join(adoption.refusals))
        self.run_a, self.adoption = run_a, adoption


async def run_handcast(plan: HandcastPlan, *, manager: Any, data_store: Any,
                       on_event: Callable | None = None, sleep: Any = None,
                       now: Any = None, re_connection: str | None = None) -> HandcastResult:
    """Run A (on the plan's route), then run B. A run-B plan refusal raises after run A."""
    run_a = await run_handcast_register(plan, manager=manager, data_store=data_store,
                                        on_event=on_event)
    adoption = plan_read(plan.sheet, data_store, run_a, with_run=plan.with_run,
                         anneal_ended_utc=plan.anneal_ended_utc)
    if not adoption.ok:
        raise HandcastReadRefused(run_a, adoption)
    result = await run_read(plan.sheet, adoption, manager=manager, data_store=data_store,
                            on_event=on_event, sleep=sleep, now=now,
                            re_connection=re_connection)
    return HandcastResult(run_a=run_a, adoption=result)


async def run_handcast_full(plan: HandcastPlan, *, manager: Any, data_store: Any,
                            on_event: Callable | None = None, sleep: Any = None,
                            now: Any = None,
                            re_connection: str | None = None) -> HandcastResult:
    """``run``: run A registers AND anneals, then run B reads. Refuses a measure plan."""
    if plan.route != ROUTE_RUN:
        raise adopt.AdoptionRefused(f"run_handcast_full needs a {ROUTE_RUN!r} plan, "
                                    f"got {plan.route!r}")
    return await run_handcast(plan, manager=manager, data_store=data_store,
                              on_event=on_event, sleep=sleep, now=now,
                              re_connection=re_connection)
