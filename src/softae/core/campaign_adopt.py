"""Adopt the cast wells of an interrupted campaign run and read them — nothing else.

``docs/SubAgent docs/campaign_adopt_spec.md`` (RULED 2026-12-10: no anneal). A run
killed after its cast and before any well closed leaves occupancy and formulation
rows, no spectra and no checkpoint, so ``softae-campaign resume`` would cast new
wells rather than read the ones already on the board. This module reads them:
measure conditions -> settle (the spec's own plan) -> production read -> sigma from
the ORIGINAL run's thickness. Nothing is cast or annealed, the optimizer is not
told, no checkpoint or occupancy row is written; each spectrum carries the well's
EXISTING ``sample_uuid``.

The read-only plan half is :mod:`softae.core.campaign_adopt_plan`, re-exported here
(``__all__``). Monkeypatch a plan-side name on that module, a run-side one
(``resolve_direction``, ``settle_clock``, ``build_settle_round_workflow``) here.

**Called vs mirrored.** ``_settle_round``, ``_settle_round_rh``, ``_record_settle``
and ``_equilibrate`` are closures inside
:func:`~softae.core.autonomous_wiring.run_autonomous_campaign`, so
:func:`_settle_and_read` rebuilds them from the public pieces they call, in the same
order with the same arguments. Each mirror is marked ``# MIRRORS``.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import structlog

from softae.analysis.settle_spectate import SpectatePlan
from softae.core.autonomous_wiring import (
    CellCapacitanceLookup,
    SettleBasisWatch,
    _stamp_re_connection,
    _stamp_sample_uuids,
    build_settle_round_workflow,
    config_snapshot,
    drive_settle_phase,
    make_thickness_lookup,
    resolve_direction,
    settle_r1_bound_ohms,
    settle_relay_tags,
    settle_round_fits,
    settle_step_name,
    settle_z_max_ohm,
    step_re_connection,
)
from softae.core.campaign_adopt_control import (
    ABORTED_STATUS,
    AdoptionAborted,
    AdoptionControl,
    active_control,
)
from softae.core.campaign_adopt_plan import (
    ADOPT_MODE,
    ADOPTED_FROM_EVENT,
    ANNEAL_DEVIATION_EVENT,
    ANNEAL_SOURCE_OPERATOR,
    ANNEAL_SOURCE_UNKNOWN,
    AdoptedWell,
    AdoptionPlan,
    AdoptionRefused,
    AnnealRecord,
    adoption_record,
    measure_conditions,
    parse_utc,
    plan_adoption,
)
from softae.core.campaign_adopt_sources import thickness_lookup
from softae.core.campaign_events import open_conditions_publisher, open_narrator
from softae.core.launch_jumper import require_label
from softae.core.run_summary import write_run_summary_safely

__all__ = [  # the plan half's public names, then the run half's
    "ADOPT_MODE", "ADOPTED_FROM_EVENT", "ANNEAL_DEVIATION_EVENT", "ANNEAL_SOURCE_OPERATOR",
    "ANNEAL_SOURCE_UNKNOWN", "AdoptedWell", "AdoptionPlan", "AdoptionRefused", "AnnealRecord",
    "adoption_record", "measure_conditions", "parse_utc", "plan_adoption",
    "ADOPTION_SIDECAR", "EXTRACTION_FAILED_EVENT", "AdoptionAborted", "AdoptionControl",
    "AdoptionResult", "ConditionsNotReached", "run_adoption", "settle_clock",
]

logger = structlog.get_logger(__name__)

#: Step-name stem the extractor reads each adopted well's production raw under.
_READ_STEP = "adopted_read"
#: Sidecar in the NEW run's directory carrying the adoption record.
ADOPTION_SIDECAR = "adoption.json"
#: One well's extractor raised; that well is unmeasured, the others proceed (R2).
EXTRACTION_FAILED_EVENT = "well_extraction_failed"


def settle_clock() -> tuple[Any, Any]:
    """``(sleep, now)`` for the settle hold; ``(None, None)`` is real time.

    The one seam the CLI reads, so a test can drive ``run`` end to end on a fake
    clock instead of spending real hours of settle rounds.
    """
    return None, None


@dataclass
class AdoptionResult:
    run_id: str
    status: str
    settle: dict[str, Any] = field(default_factory=dict)
    by_channel: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def n_measured(self) -> int:
        return sum(1 for v in self.by_channel.values() if v.get("measured"))


@dataclass(frozen=True)
class _Analysis:
    """What scoring a well needs, resolved once per run (A8: thickness of the DEAD run)."""

    thickness_for: Callable
    regime: Any
    c_cell: Any
    objective: Any
    kind: str
    #: The launch's RE-jumper label; ``None`` (not asked) tags nothing, as before.
    re_connection: str | None = None

    def step_tags(self) -> dict[str, str]:
        """The tag a measurement step carries for :attr:`re_connection`; ``{}`` when unasked."""
        return {} if self.re_connection is None else {"re_connection": self.re_connection}


class _Emitter:
    """The run's one event sink: its transcript, once open, and the caller's hook."""

    def __init__(self, on_event: Callable[[dict[str, Any]], Any] | None) -> None:
        self.narrator: Any = None
        self._on_event = on_event

    def __call__(self, event_type: str, **payload: Any) -> None:
        if self.narrator is not None:
            self.narrator.record(event_type, payload)
        if self._on_event:
            self._on_event({"type": event_type, **payload})


async def _run_workflow(manager: Any, data_store: Any, run_id: str, wf: Any) -> dict[str, Any]:
    """Run *wf*; the run's control (if one is active) reaches its executor.

    The control comes from :func:`active_control`, not a parameter: this
    four-argument signature is the seam tests replace.
    """
    from softae.workflows.workflow_executor import WorkflowExecutor

    captured: dict[str, Any] = {}
    executor = WorkflowExecutor(manager, data_store=data_store, run_id=run_id)
    executor.on_step_complete = (
        lambda step, idx, total, result, *_: captured.update({step.name: result}))
    with active_control().attached(executor):
        await executor.run(wf)
    return captured


def _spectate_every(every: int) -> int:
    """*every*, validated (``reread_joint_read_spec`` sec. 10: an integer >= 0)."""
    try:
        return SpectatePlan(frozenset(), every).every
    except ValueError as exc:
        raise AdoptionRefused(str(exc)) from None


def _resolve_roles(plan: AdoptionPlan, roles: Any, settle_exclude: frozenset[int],
                   allow_no_gating: bool) -> Any:
    """Each well's settle role (sec. 11), through the plan page's own resolver."""
    from softae.core.settle_roles import RolesRefused, resolve_roles

    try:
        return resolve_roles(plan.wells, roles, hand_references=settle_exclude,
                             allow_no_gating=allow_no_gating)
    except RolesRefused as exc:
        raise AdoptionRefused(str(exc)) from None


def _well_tags(plan: AdoptionPlan) -> dict[int, dict[str, str]]:
    """Per-channel row tags a re-read adds: ``thermal_history`` (sec. 3.1). ``{}`` otherwise."""
    if getattr(plan, "reread", None) is None:
        return {}
    from softae.core.campaign_adopt_reread import thermal_history_json

    return {w.channel: {"thermal_history": thermal_history_json(w)} for w in plan.wells}


def _not_poolable_reasons(plan: AdoptionPlan) -> dict[int, str]:
    """Altered wells' ``invalid_reason`` (sec. 3.5): every row they get in this run."""
    return {w.channel: (f"not_poolable: altered {w.altered.get('at', 'at an unstated time')} "
                        f"({w.altered.get('note', 'no note')})")
            for w in plan.wells if getattr(w, "altered", None)}


def _stamp_channel_tags(wf: Any, tags_by_channel: dict[int, dict[str, str]]) -> None:
    """Add *tags_by_channel* to each channel-bearing step (as ``_stamp_sample_uuids``)."""
    if wf is None or not tags_by_channel:
        return
    by_channel = {str(ch): tags for ch, tags in tags_by_channel.items()}

    def _stamp(step: Any) -> Any:
        tags = by_channel.get(str(step.tags.get("channel", "")))
        return step.with_tags(**tags) if tags else step

    wf.setup = [_stamp(s) for s in wf.setup]
    wf.loop_steps = [_stamp(s) for s in wf.loop_steps]
    wf.teardown = [_stamp(s) for s in wf.teardown]


def _mark_not_poolable(data_store: Any, run_id: str, reasons: dict[int, str]) -> None:
    """Mark this run's rows of each altered well. Never raises: it runs in ``finally``."""
    if not reasons:
        return
    try:
        for row in data_store.query_measurements(run_id=run_id):
            reason = reasons.get(int(row.get("channel") or 0))
            if reason and row.get("invalid_reason") != reason:
                data_store.set_measurement_invalid(int(row["measurement_id"]), reason)
    except Exception:
        logger.warning("adopt_not_poolable_mark_failed", run_id=run_id, exc_info=True)


class ConditionsNotReached(RuntimeError):
    """An approach wait ended without the chamber arriving. Parks the run."""


async def _establish_conditions(plan: AdoptionPlan, spec: Any, *, manager: Any,
                                data_store: Any, run_id: str, emit: Callable,
                                control: AdoptionControl | None = None) -> None:
    """A6, first half: pick up the cool-down and the humidity, and WAIT for both.

    The steps are :meth:`PhaseSetpoints.establish_steps`, the call the deposition
    engine makes at the ANNEAL→EQUILIBRATE boundary. This is the settle phase, so
    ``rh_with_ramp`` is set here whatever the plan carried (operator ruling
    2026-12-14): ``write_sp``, RH setpoint, ``start`` (re-starts the PID a recovery
    park's dry purge stopped), a temperature ``wait`` bounded by
    ``approach_timeout_s``, then an RH ``wait`` that raises.

    Stricter than the campaign, on purpose: the temperature ``wait`` *returns*
    ``False`` on a timeout and the campaign proceeds; here that raises
    :class:`ConditionsNotReached`, parking before any spectrum at the wrong temperature.
    A cool-down the wait *held* (:data:`COOLDOWN_HELD`, within 5 °C above target) is
    the campaign's rule too and is not a miss: conditions are established
    off-nominal, and ``conditions_established`` says so with both setpoints.

    An operator abort that cut a wait is reported as the abort, not as a miss.
    """
    import time

    from softae.core.conditions_capture import read_environment
    from softae.drivers.async_temp_controller import COOLDOWN_HELD
    from softae.workflows.workflow_model import Workflow

    control = control or active_control()
    cond = plan.conditions
    if cond is None:
        emit("conditions_not_driven")
        return
    await control.gate("conditions")
    before = read_environment(manager)
    emit("conditions_approach_started", condition=cond.name,
         temp_setpoint_C=cond.temp_setpoint_C, rh_setpoint_pct=cond.rh_setpoint_pct,
         start_stage_pv_C=before.get("stage_temp_pv_C"),
         start_stage_sp_C=before.get("stage_temp_sp_C"),
         start_rh_pv_pct=before.get("rh_pv_pct"),
         approach_timeout_s=cond.approach_timeout_s,
         rh_approach_timeout_s=cond.rh_approach_timeout_s)
    steps = replace(cond, rh_with_ramp=True).establish_steps("adopt")
    wf = Workflow(name=f"{spec.name}_adopt_conditions",
                  description="Adopt: establish the measure conditions",
                  setup=steps, iterations=1,
                  metadata={"source": ADOPT_MODE, "campaign": spec.name})
    t0 = time.monotonic()
    try:
        results = await _run_workflow(manager, data_store, run_id, wf)
    except Exception as exc:
        if control.abort_requested:
            raise control.aborted_error("conditions") from exc
        emit("conditions_approach_failed", condition=cond.name,
             waited_s=round(time.monotonic() - t0, 1),
             error=f"{type(exc).__name__}: {exc}")
        raise ConditionsNotReached(f"{cond.label()}: {exc}") from exc
    control.check("conditions")           # a wait the abort cut returned False
    waited = round(time.monotonic() - t0, 1)
    after = read_environment(manager)
    temp_waits = [s.name for s in steps
                  if s.instrument == "temp_controller" and s.method == "wait"]
    missed = [name for name in temp_waits if results.get(name) is False]
    if missed:
        emit("conditions_approach_failed", condition=cond.name, waited_s=waited,
             stage_pv_C=after.get("stage_temp_pv_C"),
             error="temperature wait timed out")
        raise ConditionsNotReached(
            f"{cond.label()}: stage did not reach {cond.temp_setpoint_C:g} C within "
            f"{cond.approach_timeout_s:g} s (PV {after.get('stage_temp_pv_C')})")
    held = any(results.get(name) == COOLDOWN_HELD for name in temp_waits)
    off_nominal = ({"nominal_temp_sp_C": cond.temp_setpoint_C,
                    "held_temp_sp_C": after.get("stage_temp_sp_C")} if held else {})
    emit("conditions_established", condition=cond.name, label=cond.label(),
         waited_s=waited, stage_pv_C=after.get("stage_temp_pv_C"),
         rh_pv_pct=after.get("rh_pv_pct"), off_nominal=held, **off_nominal)


async def _settle_and_read(plan: AdoptionPlan, spec: Any, analysis: _Analysis, *,
                           manager: Any, data_store: Any, run_id: str, emit: Callable,
                           sleep: Any = None, now: Any = None,
                           settle_exclude: frozenset[int] = frozenset(),
                           control: AdoptionControl | None = None,
                           spectate: Any = None,
                           ) -> tuple[Any, dict[int, Any]]:
    """A6 second half + A7. MIRRORS ``_equilibrate`` minus the loop bookkeeping.

    *settle_exclude* channels are measured every round and in the production read,
    but their fits never reach the settle gate, which names them ``reference``
    (Q11, hand-cast reference wells; F6 S2).

    *control* (§2.5b) gates each round and the read, cuts a sleep on abort, and
    takes its paused seconds off the settle clock; ``settle.json`` records them as
    ``paused_s`` when there were any.

    *spectate* (:class:`~softae.analysis.settle_spectate.SpectatePlan`, sec. 3.4):
    re-read wells measured only on its rounds, after the others, and never in the
    gate; every well is still in the production read. ``None``: today's path.
    """
    import asyncio
    import time

    from softae.analysis.equilibration import round_rh_median
    from softae.core.data_store import _now_iso
    from softae.core.production_read import take_production_read
    from softae.workflows.workflow_executor import WorkflowExecutor

    control = control or active_control()
    channels = plan.channels
    uuids = plan.sample_uuid_by_channel
    window: dict[int, tuple[str, str]] = {}
    well_tags, not_poolable = _well_tags(plan), _not_poolable_reasons(plan)

    def _measured(i: int) -> list[int]:
        return list(channels) if spectate is None else spectate.round_channels(i, channels)

    async def _round(i: int) -> dict[int, Any]:         # MIRRORS _settle_round
        await control.gate("settle_round", i)
        measured = _measured(i)
        wf = _stamp_re_connection(build_settle_round_workflow(spec, measured, i),
                                  analysis.re_connection)
        if wf is None:
            return {}
        _stamp_sample_uuids(wf, uuids)
        _stamp_channel_tags(wf, well_tags)
        started = _now_iso()
        try:
            captured = await _run_workflow(manager, data_store, run_id, wf)
        except Exception as exc:
            if control.abort_requested:
                raise control.aborted_error("settle_round") from exc
            raise
        finally:
            window[int(i)] = (started, _now_iso())
            _mark_not_poolable(data_store, run_id, not_poolable)
        return {ch: captured.get(settle_step_name(ch, i)) for ch in measured}

    def _rh(i: int) -> float | None:                    # MIRRORS _settle_round_rh
        bounds = window.get(int(i))
        if bounds is None:
            return None
        rows = data_store.query_conditions(run_id=run_id)
        return round_rh_median([r["rh_pv_pct"] for r in rows
                                if r.get("rh_pv_pct") is not None
                                and bounds[0] <= r["timestamp"] <= bounds[1]])

    watch = SettleBasisWatch(lambda **kw: emit("settle_basis_changed", **kw))
    z_max = settle_z_max_ohm()
    base_sleep = sleep or asyncio.sleep
    paused_before = control.paused_s()
    outcome, last_raws = await drive_settle_phase(
        plan.settle, channels=channels, measure_round=_round,
        fits_from=lambda raws: watch(settle_round_fits(
            {ch: r for ch, r in raws.items() if ch not in settle_exclude},
            channels, thickness_for=analysis.thickness_for, regime=analysis.regime,
            cell_capacitance_for=analysis.c_cell, z_max_ohm=z_max,
            re_connection=step_re_connection(analysis.step_tags()))),
        r1_bound_ohms=settle_r1_bound_ohms(), rh_for_round=_rh,
        on_round=lambda i, check: emit(
            "settle_round", channels=list(channels), round=i, judged=check is not None,
            **({} if spectate is None else {"measured": _measured(i)}),
            **(asdict(check) if check is not None else {})),
        sleep=lambda s: control.sleep(base_sleep, s),
        now=control.unpaused(now or time.monotonic),
        reference_channels=sorted(settle_exclude), spectate=spectate)
    paused_s = round(control.paused_s() - paused_before, 1)

    tags = settle_relay_tags(outcome, channels, reference_channels=sorted(settle_exclude),
                             spectated_channels=() if spectate is None
                             else sorted(spectate.channels))
    for ch, extra in well_tags.items():
        tags[ch] = {**tags.get(ch, {}), **extra}
    await control.gate("production_read")
    try:
        with control.attached(WorkflowExecutor(manager, data_store=data_store,
                                               run_id=run_id)) as executor:
            raws = await take_production_read(
                spec, channels, measurement=plan.production_measurement,
                executor=executor, sample_uuid_by_channel=uuids,
                extra_tags_by_channel=tags, re_connection=analysis.re_connection)
    except Exception as exc:
        if control.abort_requested:
            raise control.aborted_error("production_read") from exc
        raws = {}
        emit("production_read_failed", channels=list(channels),
             error=f"{type(exc).__name__}: {exc}")
    finally:
        _mark_not_poolable(data_store, run_id, not_poolable)
    control.check("production_read")       # an abort during the last well
    control.end()
    for ch in channels:                                 # MIRRORS the labelled fallback
        if raws.get(ch) is None and last_raws.get(ch) is not None:
            raws[ch] = last_raws[ch]
            emit("production_read_incomplete", channel=ch,
                 fell_back_to=_fallback_round(outcome, ch))
    payload = {"channels": list(channels), **outcome.as_dict()}   # MIRRORS _record_settle
    if settle_exclude:
        payload["settle_excluded_references"] = sorted(settle_exclude)
    if paused_s > 0:
        payload["paused_s"] = paused_s
    emit("settle_verdict", **payload)
    try:
        (data_store.run_dir(run_id) / "settle.json").write_text(
            json.dumps([payload], indent=2), encoding="utf-8")
    except Exception:
        logger.warning("adopt_settle_sidecar_failed", run_id=run_id, exc_info=True)
    return outcome, raws


def _fallback_round(outcome: Any, channel: int) -> str:
    """Which settle round a production fallback took: a spectated well's newest
    spectrum may predate the last round, and then the event names its round."""
    record = outcome.spectated.get(int(channel))
    if record is None or not record.rounds or record.rounds[-1] == outcome.n_rounds - 1:
        return "last_settle_round"
    return f"settle_round_{record.rounds[-1]}"


def _extract(well: AdoptedWell, raw: Any, analysis: _Analysis, emit: Callable) -> Any:
    """One well's observation. An extractor failure is THAT well's: recorded, not raised (R2)."""
    if raw is None:
        return None
    name = f"{_READ_STEP}_ch{well.channel}"
    try:
        return analysis.objective.channel_extractor(
            {name: raw}, well.channel, thickness_for=analysis.thickness_for,
            kind=analysis.kind,
            step_tags={name: {"channel": str(well.channel), **analysis.step_tags()}},
            regime=analysis.regime, cell_capacitance_for=analysis.c_cell)
    except Exception as exc:
        logger.warning("adopt_well_extraction_failed", channel=well.channel, exc_info=True)
        emit(EXTRACTION_FAILED_EVENT, channel=well.channel, iteration=well.iteration,
             sample_uuid=well.sample_uuid, error=f"{type(exc).__name__}: {exc}")
        return None


def _record_well(data_store: Any, run_id: str, well: AdoptedWell, obs: Any,
                 emit: Callable) -> dict[str, Any]:
    """A9: one DOE row, MIRRORING ``AutonomousLoop._close_well`` minus the tell."""
    doe_id = data_store.record_doe_parameter(run_id, well.channel, well.iteration,
                                             dict(well.params))
    summary: dict[str, Any] = {"doe_id": doe_id, "iteration": well.iteration,
                               "sample_uuid": well.sample_uuid, "measured": obs is not None}
    if obs is not None and hasattr(obs, "counts_as_measured"):
        data_store.record_doe_observation(doe_id, obs)
        summary.update(kind=obs.kind, reported=obs.reported, admitted=obs.admitted,
                       measured=bool(obs.counts_as_measured))
        if obs.kind == "value" and obs.admitted:
            data_store.update_doe_objective(doe_id, float(obs.reported))
            emit("result", iteration=well.iteration, channel=well.channel,
                 params=dict(well.params), objective=float(obs.reported))
        elif obs.counts_as_measured:
            if obs.admitted and obs.kind in ("lower_bound", "upper_bound"):
                data_store.update_doe_objective(doe_id, None, kind=obs.kind,
                                                reported=obs.reported, lower=obs.lower)
            emit("result_untold", iteration=well.iteration, channel=well.channel,
                 params=dict(well.params), kind=obs.kind, reported=obs.reported)
        else:
            emit("trial_unmeasured", iteration=well.iteration, channel=well.channel)
    elif obs is not None:
        data_store.update_doe_objective(doe_id, float(obs))
        summary.update(kind="value", reported=float(obs))
        emit("result", iteration=well.iteration, channel=well.channel,
             params=dict(well.params), objective=float(obs))
    else:
        emit("trial_unmeasured", iteration=well.iteration, channel=well.channel)
    return summary


def _start_run(spec: Any, plan: AdoptionPlan, data_store: Any, spectate: Any = None,
               roles: Any = None) -> str:
    """A3: a NEW run row, ``mode="campaign_adopt"``, carrying the adoption record.

    ``experiments`` has no metadata column, so the record rides in the row's
    ``annotation`` (also written by ``start_run`` as ``<run_id>_notes.txt``), and in
    full in the run directory's ``adoption.json``.
    """
    from softae.config import loader
    from softae.core.deposition_steps import resolve_pcb

    try:
        config_hash = loader.config_hash()
    except Exception:
        logger.warning("adopt_config_hash_unavailable", exc_info=True)
        config_hash = ""
    snapshot, _source, _reason = config_snapshot()
    record = adoption_record(plan)
    if spectate is not None:
        record["settle_spectated"] = {"channels": sorted(spectate.channels),
                                      "every": spectate.every}
    if roles is not None and roles.declared:
        record["settle_roles"] = roles.as_record()
    run_id = data_store.start_run(
        f"{spec.name}_adopt", snapshot, mode=ADOPT_MODE,
        pcb_name=resolve_pcb(spec.pcb_name)[0], eis_preset=spec.measurement.preset,
        campaign=spec.name, config_hash=config_hash,
        annotation=json.dumps({"adopted_from": record["adopted_from"],
                               "anneal": record["anneal"],
                               **({"sources": [s["run_id"] for s in record["sources"]]}
                                  if "sources" in record else {})}, default=str))
    try:
        (data_store.run_dir(run_id) / ADOPTION_SIDECAR).write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8")
    except Exception:
        logger.warning("adopt_sidecar_failed", run_id=run_id, exc_info=True)
    return run_id


def _open_run(spec: Any, plan: AdoptionPlan, *, manager: Any, data_store: Any,
              run_id: str, emit: _Emitter, rig_claim: ExitStack) -> Any:
    """Rig claim, transcript, the adoption events, conditions publisher. Returns the publisher."""
    from softae.core.run_lock import held_run_lock, retitle_run_lock, rig_is_simulated

    run_dir = data_store.run_dir(run_id)
    if not rig_is_simulated(manager):
        what = f"campaign_adopt:{spec.name}:{run_id}"
        rig_claim.enter_context(held_run_lock(what=what, log_path=str(run_dir)))
        retitle_run_lock(what=what, log_path=str(run_dir))
    emit.narrator = open_narrator(run_dir)
    emit("run_started", run_id=run_id, spec=spec.name, mode=ADOPT_MODE)
    record = adoption_record(plan)
    emit(ADOPTED_FROM_EVENT, **{k: v for k, v in record.items() if k != "anneal"})
    if record["anneal"] is not None:
        emit(ANNEAL_DEVIATION_EVENT, **record["anneal"])
    if emit.narrator is not None:
        emit.narrator.start_heartbeat()
    conditions_pub = open_conditions_publisher(run_dir, manager=manager)
    if conditions_pub is not None:
        conditions_pub.start()
    return conditions_pub


def _resolve_analysis(spec: Any, plan: AdoptionPlan, data_store: Any,
                      emit: Callable, re_connection: str | None = None) -> _Analysis:
    """The modality's scripts, the regime settings, C_cell, A8's thickness, the objective."""
    from softae.analysis.eis.regime_route import regime_settings
    from softae.core.modality_registry import get_modality

    modality = get_modality(spec.measurement.modality)
    modality.prepare_run(spec.measurement, plan.channels, emit=emit)
    regime = regime_settings()
    emit("regime_settings", regime_aware=regime.enabled, regime_b=regime.regime_b)
    c_cell = CellCapacitanceLookup(data_store, plan.channels, emit=emit)
    c_cell.resolve()
    thickness_for, runs = thickness_lookup(               # A8, per source (S5)
        plan, lambda run: make_thickness_lookup(data_store, run))
    direction, kind = resolve_direction(spec)
    emit("objective_resolved", objective=kind, direction=direction,
         thickness_run_id=plan.dead_run_id,
         **({"thickness_run_ids": runs} if len(runs) > 1 else {}))
    return _Analysis(thickness_for=thickness_for, regime=regime, c_cell=c_cell,
                     objective=modality.objective(kind), kind=kind,
                     re_connection=re_connection)


def _park_on_abort(manager: Any, spec: Any, run_id: str, data_store: Any,
                   emit: Callable, exc: BaseException, status: str = "error") -> None:
    """MIRRORS ``run_autonomous_campaign``'s catch-all park, then closes an open row *status*.

    Never raises.
    """
    from softae.core.alerts import CRITICAL, Alert, raise_alert
    from softae.core.shutdown import park_on_shutdown

    reason = f"campaign adopt '{spec.name}' aborted: {type(exc).__name__}: {exc}"[:300]
    try:
        result = park_on_shutdown(manager, reason)
        if result is not None:
            emit("park", reason=reason)
            emit("safe_park", ok=result.ok, actions=result.actions,
                 errors=result.errors, skipped=result.skipped)
            raise_alert(Alert(kind="park", severity=CRITICAL, run_id=run_id,
                              message=f"Campaign adopt '{spec.name}' aborted and was "
                                      f"parked: {type(exc).__name__}",
                              details={"error": str(exc)[:500],
                                       "safe_park_ok": bool(result.ok),
                                       "safe_park_errors": list(result.errors)}),
                        data_store=data_store)
    except Exception:
        logger.warning("adopt_abort_park_failed", exc_info=True)
    finally:
        try:
            if run_id and not (data_store.run_outcome(run_id) or {}).get("finished", True):
                data_store.finish_run(run_id, status)
        except Exception:
            logger.warning("adopt_finalize_failed", run_id=run_id, exc_info=True)


async def run_adoption(
    spec: Any,
    plan: AdoptionPlan,
    *,
    manager: Any,
    data_store: Any,
    on_event: Callable[[dict[str, Any]], Any] | None = None,
    sleep: Any = None,
    now: Any = None,
    settle_exclude: frozenset[int] = frozenset(),
    re_connection: str | None = None,
    control: AdoptionControl | None = None,
    spectate_every: int = 0,
    roles: Mapping[str, Sequence[int]] | None = None,
    allow_no_gating: bool = False,
) -> AdoptionResult:
    """A3-A9 on a CONNECTED manager. Refuses a plan with refusals before writing.

    On any exception the rig is parked exactly as the campaign's catch-all parks
    it, the run row is finalized ``error`` and the exception propagates. Nothing
    here writes occupancy, formulations or a checkpoint, and the settle-round
    spectra it stores sit under a run that did not finish ``done``, which
    :func:`plan_adoption` does not count (R1) — so a parked adoption can simply be
    run again. A well whose extractor raises is recorded unmeasured and the run
    ends ``partial`` (R2).

    *settle_exclude* (Q11): the hand sheet's ``role = "reference"`` wells, measured like
    every other well but kept out of the settle criterion; an excluded channel the plan
    does not adopt is refused.

    *re_connection* is the launch's RE-jumper label (``launch_jumper``): tagged on
    every settle-round and production step and used in their analysis. ``None``
    tags nothing, and every row is ``bridged_by_sample`` as before.

    Operator control (§2.5b): the run polls its ``control.json`` like a campaign
    (:mod:`~softae.core.campaign_adopt_control`). An abort parks as above but closes
    the row ``aborted``, emits ``run_finished`` and raises :class:`AdoptionAborted`
    carrying ``run_id`` and ``adopted_from`` for the caller's recovery line.
    *control* lets a caller pass one in (already paused, say); ``None`` makes one.

    *roles* (``reread_joint_read_spec`` sec. 11): the sheet's roles section, resolved
    by :func:`~softae.core.settle_roles.resolve_roles` with *settle_exclude* as the hand
    references and *allow_no_gating* as its opt-in; ``None`` gives the defaults (a
    re-read well is spectated, a sheet reference is a reference, every other well
    gates). A declared section is recorded as ``adoption.json["settle_roles"]``; a
    resolution the resolver refuses is refused here before a write.

    *spectate_every* (sec. 3.4, 10): spectated wells never gate the settle. ``0`` (the
    default) measures them in settle round 0 and at the production read only; ``N >=
    1`` also on rounds ``N, 2N, ...``. Anything but an integer ``>= 0`` is refused
    before a write. ``settle.json`` and ``adoption.json`` record the cadence. A read
    with no spectated well ignores it, and every path is unchanged.
    """
    import time

    if not plan.ok:
        raise AdoptionRefused("; ".join(plan.refusals))
    try:
        require_label(re_connection)
    except ValueError as exc:
        raise AdoptionRefused(str(exc)) from None
    settle_exclude = frozenset(int(ch) for ch in settle_exclude)
    if not settle_exclude <= set(plan.channels):
        raise AdoptionRefused(f"settle_exclude {sorted(settle_exclude - set(plan.channels))} "
                              "names channel(s) this adoption does not read")
    every = _spectate_every(spectate_every)
    resolved = _resolve_roles(plan, roles, settle_exclude, allow_no_gating)
    settle_exclude = resolved.reference
    spectate = SpectatePlan(resolved.spectated, every) if resolved.spectated else None

    emit = _Emitter(on_event)
    control = control or AdoptionControl()
    control.clock = now or time.monotonic       # the settle's clock, paused time and all
    active = control.activate()                 # reaches every _run_workflow executor
    conditions_pub = None
    run_id: str | None = None
    rig_claim = ExitStack()
    temp = manager.get("temp_controller")
    _temp_event = lambda t, p: emit(t, **p)  # noqa: E731 - the D8 hook, as the campaign
    try:
        run_id = _start_run(spec, plan, data_store, spectate, resolved)
        temp.run_id, temp.data_store, temp.on_event = run_id, data_store, _temp_event
        conditions_pub = _open_run(spec, plan, manager=manager, data_store=data_store,
                                   run_id=run_id, emit=emit, rig_claim=rig_claim)
        control.open(data_store.run_dir(run_id), emit=emit, manager=manager)
        analysis = _resolve_analysis(spec, plan, data_store, emit, re_connection)
        await _establish_conditions(plan, spec, manager=manager, data_store=data_store,
                                    run_id=run_id, emit=emit, control=control)
        outcome, raws = await _settle_and_read(
            plan, spec, analysis, manager=manager, data_store=data_store, run_id=run_id,
            emit=emit, sleep=sleep, now=now, settle_exclude=settle_exclude,
            control=control, spectate=spectate)

        result = AdoptionResult(run_id=run_id, status="done", settle=outcome.as_dict())
        for well in plan.wells:                          # A8 + A9
            obs = _extract(well, raws.get(well.channel), analysis, emit)
            result.by_channel[well.channel] = _record_well(
                data_store, run_id, well, obs, emit)
        if result.n_measured < len(plan.wells):
            result.status = "partial"
        data_store.finish_run(run_id, result.status)
        emit("run_finished", run_id=run_id, status=result.status,
             n_wells=len(plan.wells), n_measured=result.n_measured)
        return result
    except BaseException as exc:
        aborted = control.abort_requested and isinstance(exc, Exception)
        control.release_hold_flags()             # before the park: AutonomousLoop._run
        _park_on_abort(manager, spec, run_id or "", data_store, emit, exc,
                       status=ABORTED_STATUS if aborted else "error")
        if not aborted:
            raise
        error = exc if isinstance(exc, AdoptionAborted) else control.aborted_error()
        error.run_id, error.adopted_from = run_id, plan.dead_run_id
        emit("run_finished", run_id=run_id, status=ABORTED_STATUS, stage=error.stage,
             reason=error.reason, n_wells=len(plan.wells), n_measured=0)
        if error is exc:
            raise
        raise error from exc
    finally:
        await control.aclose()                   # first: no request reaches a finished run
        control.deactivate(active)
        if conditions_pub is not None:
            await conditions_pub.aclose()
        if getattr(temp, "on_event", None) is _temp_event:
            temp.on_event = None
        if emit.narrator is not None:
            await emit.narrator.aclose()
        rig_claim.close()
        # Last: never raises Exception, so the result or the error stands (no run id: skip).
        write_run_summary_safely(getattr(data_store, "project_dir", None), run_id)
