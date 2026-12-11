"""The read-only half of ``softae-campaign-adopt``: decide, from the store, what ``run`` would do.

``docs/SubAgent docs/campaign_adopt_spec.md`` (A1/A2, §8 R1/R3). Nothing here opens an
instrument or writes a row; :func:`plan_adoption` is what both ``plan`` and ``run``
call before anything is asked or touched. The run half is
:mod:`softae.core.campaign_adopt`, which re-exports the public names below so
``from softae.core import campaign_adopt`` keeps answering for both.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import structlog

from softae.core.autonomous_wiring import make_thickness_lookup, production_measurement_override
from softae.core.campaign_events import conditions_path, events_path, read_events
from softae.core.run_plan import PhaseKind

logger = structlog.get_logger(__name__)

#: ``experiments.workflow_mode`` of an adoption run.
ADOPT_MODE = "campaign_adopt"
#: The event naming the run whose wells this run reads.
ADOPTED_FROM_EVENT = "adopted_from"
#: The event recording that the cure was not completed as specified.
ANNEAL_DEVIATION_EVENT = "anneal_deviation"
#: ``AnnealRecord.source`` values. The actual hold is either reported by the
#: operator or unknown — never inferred from the last read, which is only a floor.
ANNEAL_SOURCE_OPERATOR = "operator-reported"
ANNEAL_SOURCE_UNKNOWN = "unknown"


class AdoptionRefused(RuntimeError):
    """The plan carries refusals; nothing is opened, written or measured."""


@dataclass(frozen=True)
class AdoptedWell:
    """One cast well of the dead run: where it is, what it is, how thick."""

    channel: int
    sample_uuid: str
    iteration: int
    params: dict[str, Any]
    predicted_thickness_um: float


@dataclass(frozen=True)
class AnnealRecord:
    """The interrupted cure: the dead run's record plus the operator's report.

    ``actual_hold_s`` is set ONLY from an operator-reported end time. Without one
    it is ``None`` and ``lower_bound_hold_s`` (hold start → the last in-run
    conditions read) says how much is known for certain.
    """

    spec_hold_s: float | None
    target_C: float | None
    hold_started_at: str | None
    last_conditions_at: str | None
    last_stage_pv_C: float | None
    lower_bound_hold_s: float | None
    operator_ended_at: str | None
    actual_hold_s: float | None
    source: str
    note: str | None = None

    def as_event(self, dead_run_id: str) -> dict[str, Any]:
        return {"adopted_from": dead_run_id, **asdict(self),
                "anneal_performed_by_adopt": False}

    def describe(self) -> str:
        def _s(v: Any) -> str:
            return "unknown" if v is None else f"{float(v):.0f} s"
        actual = (f"{_s(self.actual_hold_s)} (operator-reported end "
                  f"{self.operator_ended_at})" if self.actual_hold_s is not None
                  else f"UNKNOWN (no --anneal-ended-utc; at least "
                       f"{_s(self.lower_bound_hold_s)} by the last in-run read)")
        pv = "" if self.last_stage_pv_C is None else f", stage {self.last_stage_pv_C:g} C"
        target = self.target_C if self.target_C is not None else "?"
        lines = [f"Anneal (recorded only, NOT performed by adopt): spec hold "
                 f"{_s(self.spec_hold_s)} at {target} C",
                 f"   hold started {self.hold_started_at or 'unrecorded'}; last in-run "
                 f"read {self.last_conditions_at or 'unrecorded'}{pv}",
                 f"   actual hold: {actual}; source {self.source}"]
        if self.note:
            lines.append(f"   note: {self.note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class AdoptionPlan:
    dead_run_id: str
    board_id: int | None
    wells: tuple[AdoptedWell, ...]
    conditions: Any            # PhaseSetpoints | None
    settle: Any                # SettlePlan | None
    production_measurement: Any
    anneal: AnnealRecord | None
    refusals: tuple[str, ...] = ()
    run_unknown: bool = False

    @property
    def ok(self) -> bool:
        return not self.refusals

    @property
    def channels(self) -> list[int]:
        return [w.channel for w in self.wells]

    @property
    def sample_uuid_by_channel(self) -> dict[int, str]:
        return {w.channel: w.sample_uuid for w in self.wells}

    def describe(self) -> str:
        lines = [f"Adopt run {self.dead_run_id} on board {self.board_id}: "
                 f"{len(self.wells)} well(s)"]
        for w in self.wells:
            lines.append(f"   ch{w.channel:<3} it{w.iteration:<3} {w.sample_uuid}  "
                         f"{_fmt(w.params)}  t={w.predicted_thickness_um:.4g} um")
        c = self.conditions
        if c is None:
            lines.append("Conditions: none driven")
        else:
            lines.append(f"Conditions: {c.label()} — commanded, then BOTH axes waited for "
                         f"(temperature <= {c.approach_timeout_s:g} s, then RH <= "
                         f"{c.rh_approach_timeout_s:g} s)")
            if c.temp_setpoint_C is not None:
                lines.append(f"   overwrites whatever setpoint the stage holds now (e.g. a "
                             f"manual 15 C) with {c.temp_setpoint_C:g} C; the rig is "
                             "heater-only, so a hot board descends passively")
            lines.append("   runs AFTER any unclean-shutdown recovery park (which writes "
                         "the safe setpoint and a dry purge) and re-starts RH control")
            lines.append("   an approach that times out parks the rig and exits non-zero; "
                         "the wells stay untouched, so the command can be re-run")
        s = self.settle
        lines.append("Settle: none" if s is None else
                     f"Settle: min_hold {s.min_hold_s:g} s, round {s.round_period_s:g} s, "
                     f"max_hold {s.max_hold_s:g} s, tol {s.settle_tol_rel:g}, "
                     f"{s.settle_n_rounds} rounds, criterion {s.criterion}, "
                     f"RH stability {s.rh_stability_pct}")
        preset = getattr(self.production_measurement, "preset", None)
        lines.append(f"Production read: {preset or 'the spec measurement block'}")
        if self.anneal is not None:
            lines.append(self.anneal.describe())
        lines.append("Not done: cast, anneal, optimizer tell, checkpoint, occupancy write.")
        for r in self.refusals:
            lines.append(f"REFUSED: {r}")
        return "\n".join(lines)


def adoption_record(plan: AdoptionPlan) -> dict[str, Any]:
    """What an analysis reader of the new run needs: whose wells, and the cure."""
    return {
        "adopted_from": plan.dead_run_id,
        "board_id": plan.board_id,
        "wells": [{"channel": w.channel, "sample_uuid": w.sample_uuid,
                   "iteration": w.iteration, "params": w.params,
                   "predicted_thickness_um": w.predicted_thickness_um,
                   "thickness_run_id": plan.dead_run_id} for w in plan.wells],
        "anneal": None if plan.anneal is None else plan.anneal.as_event(plan.dead_run_id),
    }


def _fmt(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def _parse_ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def parse_utc(value: str) -> datetime:
    """An operator's ISO time; a naive one is read as UTC (the flag says ``-utc``)."""
    parsed = datetime.fromisoformat(str(value).strip())
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def measure_conditions(spec: Any) -> Any:
    """The setpoints standing when the trial workflow reaches its MEASURE phase.

    The deposition engine establishes a phase's conditions at each boundary and
    the chamber holds the last one, so the standing condition at MEASURE is the
    last phase (up to and including it) that carries any — the EQUILIBRATE
    phase's on every settling spec — else the campaign baseline.
    """
    standing = None
    for phase in (getattr(spec.run_plan, "phases", ()) or ()):
        if phase.conditions is not None:
            standing = phase.conditions
        if phase.kind is PhaseKind.MEASURE:
            break
    return standing if standing is not None else getattr(spec, "conditions", None)


def _spec_hold_s(spec: Any) -> float | None:
    """The cure the spec asks for: the ANNEAL task's hold with the phase's overrides."""
    phases = [p for p in (getattr(spec.run_plan, "phases", ()) or ())
              if p.kind is PhaseKind.ANNEAL]
    if not phases:
        return None
    params: dict[str, Any] = {}
    try:
        from softae.config import loader
        from softae.core.task_catalog import TaskCatalog

        params.update(TaskCatalog.load_toml(loader.tasks_toml_path())
                      .get(phases[0].anneal_task).params)
    except (KeyError, OSError, ValueError):     # task not catalogued / file unreadable or bad TOML
        logger.warning("adopt_anneal_task_unreadable", exc_info=True)
    params.update(phases[0].cure_overrides())
    hold = params.get("hold_time_s")
    return None if hold is None else float(hold)


def _last_conditions_read(run_dir: Path) -> tuple[Any, Any]:
    """``(completed_at, stage PV)`` of the dead run's last conditions read, or ``(None, None)``."""
    try:
        sidecar = json.loads(conditions_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.info("adopt_conditions_sidecar_unreadable", run_dir=str(run_dir))
        return None, None
    if not isinstance(sidecar, dict):
        return None, None
    env = sidecar.get("env")
    return (sidecar.get("completed_at"),
            env.get("stage_temp_pv_C") if isinstance(env, dict) else None)


def _anneal_record(spec: Any, events: Sequence[dict], run_dir: Path, *,
                   ended_utc: str | None, note: str | None) -> tuple[AnnealRecord, list[str]]:
    """The cure record: the dead run's own files, plus the operator's end time.

    The actual hold is the operator-reported end minus the recorded hold start,
    or unknown. The last in-run conditions read is a floor, never the answer:
    the host died there, and nothing recorded what the heater did afterwards.
    """
    holds = [e for e in events if e.get("type") == "anneal_hold_started"]
    started = holds[-1] if holds else {}
    last_at, last_pv = _last_conditions_read(run_dir)
    t0, t_last = _parse_ts(started.get("ts")), _parse_ts(last_at)
    lower = (t_last - t0).total_seconds() if t0 and t_last else None
    spec_hold = _spec_hold_s(spec)
    if spec_hold is None and started.get("hold_s") is not None:
        spec_hold = float(started["hold_s"])

    refusals: list[str] = []
    ended_iso, actual = None, None
    if ended_utc:
        try:
            ended = parse_utc(ended_utc)
            ended_iso = ended.isoformat()
        except ValueError:
            ended = None
            refusals.append(f"--anneal-ended-utc {ended_utc!r} is not an ISO time")
        if ended is not None and t0 is None:
            refusals.append("--anneal-ended-utc was given but the dead run recorded no "
                            "`anneal_hold_started` event, so no hold can be computed")
        elif ended is not None:
            actual = (ended - t0).total_seconds()
            if actual < 0 or (lower is not None and actual < lower):
                refusals.append(f"--anneal-ended-utc {ended_iso} is before the hold "
                                "start or the last in-run read")
    record = AnnealRecord(
        spec_hold_s=spec_hold, target_C=started.get("target_C"),
        hold_started_at=started.get("ts"), last_conditions_at=last_at,
        last_stage_pv_C=last_pv, lower_bound_hold_s=lower,
        operator_ended_at=ended_iso, actual_hold_s=actual,
        source=ANNEAL_SOURCE_OPERATOR if actual is not None else ANNEAL_SOURCE_UNKNOWN,
        note=note or None)
    return record, refusals


def _locate_board(data_store: Any, dead_run_id: str) -> tuple[int, list[dict], list[str]]:
    """``(current board, the run's rows on it, refusals)``."""
    board = int(data_store.current_board_id())
    rows = [r for r in data_store.electrode_occupancy_rows(board)
            if r.get("run_id") == dead_run_id]
    if rows:
        return board, rows, []
    elsewhere = sorted({b for b in range(board) for r in
                        data_store.electrode_occupancy_rows(b)
                        if r.get("run_id") == dead_run_id})
    if elsewhere:
        return board, [], [f"the board pointer is board {board}, but run {dead_run_id}'s "
                           f"wells are on board(s) {elsewhere}; adopt reads the board "
                           "that is on the rig, so the pointer must name it"]
    return board, [], [f"run {dead_run_id} has no occupancy rows on any board"]


def _unfinished_adoptions(data_store: Any) -> set[str]:
    """Run ids of adoptions that did not finish ``done`` (R1).

    Their settle-round spectra carry the adopted sample ids, so counting them would
    make a parked or crashed adoption un-adoptable. "Finished" needs BOTH a ``done``
    status and a ``finished_at``: a host death leaves ``running`` and NULL, and the
    next launch's recovery sweep only later rewrites it ``interrupted`` — either way
    it is unfinished, as are ``error``, ``partial`` and every other status.
    """
    return {r["run_id"] for r in data_store.query_runs()
            if r.get("workflow_mode") == ADOPT_MODE
            and not (r.get("status") == "done" and r.get("finished_at") is not None)}


def _already_measured(data_store: Any, sample_uuids: set[str]) -> set[str]:
    """The adopted ids carrying a spectrum from any run but an unfinished adoption."""
    ignored = _unfinished_adoptions(data_store)
    return {m.get("sample_uuid") for m in data_store.query_measurements()
            if m.get("run_id") not in ignored} & sample_uuids


def _well_from_rows(occ: dict, formulations: list[dict], suggestions: dict[int, dict],
                    well_casts: dict[int, dict], thickness_for: Callable,
                    space: set[str]) -> tuple[AdoptedWell | None, list[str]]:
    ch = int(occ["electrode"])
    uuid = occ.get("sample_uuid")
    if not uuid:
        return None, [f"ch{ch}: the occupancy row carries no sample id"]
    rows = [f for f in formulations if int(f["channel"]) == ch]
    mine = [f for f in rows if f.get("sample_uuid") == uuid]
    if not mine:
        return None, [f"ch{ch}: no formulation row carries sample id {uuid}"]
    latest = max(rows, key=lambda f: int(f["formulation_id"]))
    if latest.get("sample_uuid") != uuid:
        return None, [f"ch{ch}: the newest formulation row is {latest.get('sample_uuid')}, "
                      f"not the occupant {uuid}; the thickness lookup would read the wrong cast"]
    reading = thickness_for(ch)
    if mine[-1].get("predicted_thickness_um") is None or reading is None:
        return None, [f"ch{ch}: no usable predicted thickness (value or deposit area "
                      "missing), so sigma cannot be computed"]
    iteration = occ.get("iteration")
    if iteration is None:
        return None, [f"ch{ch}: the occupancy row carries no iteration"]
    params = suggestions.get(int(iteration))
    if params is None:
        return None, [f"ch{ch}: no `suggestion` event for iteration {iteration}"]
    refusals = []
    if set(params) != space:
        refusals.append(f"ch{ch}: suggestion params {sorted(params)} do not match the "
                        f"spec's parameter space {sorted(space)}")
    cast = well_casts.get(ch)
    if cast is not None and (int(cast.get("iteration", -1)) != int(iteration)
                             or cast.get("sample_uuid") not in (None, uuid)
                             or dict(cast.get("params") or {}) != dict(params)):
        refusals.append(f"ch{ch}: the `well_cast` event (iteration {cast.get('iteration')}, "
                        f"{cast.get('sample_uuid')}) disagrees with the occupancy row "
                        f"(iteration {iteration}, {uuid}) or its suggestion")
    if refusals:
        return None, refusals
    return AdoptedWell(channel=ch, sample_uuid=str(uuid), iteration=int(iteration),
                       params=dict(params), predicted_thickness_um=float(reading)), []


def plan_adoption(spec: Any, data_store: Any, dead_run_id: str, *,
                  anneal_ended_utc: str | None = None,
                  anneal_note: str | None = None) -> AdoptionPlan:
    """A1/A2: everything ``run`` would do, decided from the store. **Writes nothing.**"""
    def _plan(**kw: Any) -> AdoptionPlan:
        base = dict(dead_run_id=dead_run_id, board_id=None, wells=(),
                    conditions=measure_conditions(spec), settle=None,
                    production_measurement=None, anneal=None)
        base.update(kw)
        return AdoptionPlan(**base)

    if data_store.run_outcome(dead_run_id) is None:
        return _plan(refusals=(f"run id {dead_run_id!r} is unknown to this store",),
                     run_unknown=True)
    refusals: list[str] = []
    try:
        settle = spec.settle_plan()
        production = production_measurement_override(spec)
    except ValueError as exc:
        settle, production = None, None
        refusals.append(f"spec: {exc}")
    if settle is None and not refusals:
        refusals.append("the spec carries no settle plan; adopt settles before it reads")
    if dead_run_id not in {r["run_id"] for r in data_store.query_runs(campaign=spec.name)}:
        refusals.append(f"run {dead_run_id} was not a run of campaign '{spec.name}'")

    board, occupancy, board_refusals = _locate_board(data_store, dead_run_id)
    refusals += board_refusals
    if data_store.query_measurements(run_id=dead_run_id):
        refusals.append(f"run {dead_run_id} already has recorded spectra")

    run_dir = data_store.run_dir(dead_run_id)
    events: list[dict] = []
    if not events_path(run_dir).exists():
        refusals.append(f"{events_path(run_dir)} is missing; the wells' compositions "
                        "cannot be read back")
    else:
        events = read_events(run_dir)[0]
    suggestions = {int(e["iteration"]): dict(e.get("params") or {})
                   for e in events if e.get("type") == "suggestion"
                   and e.get("iteration") is not None}
    well_casts = {int(e["channel"]): e for e in events
                  if e.get("type") == "well_cast" and e.get("channel") is not None}

    already = _already_measured(data_store,
                                {o.get("sample_uuid") for o in occupancy} - {None})
    if already:
        refusals.append(f"{len(already)} adopted sample id(s) already carry spectra in "
                        "this store (a finished adoption, or another run's read)")

    formulations = data_store.query_formulations(run_id=dead_run_id)
    thickness_for = make_thickness_lookup(data_store, dead_run_id)      # A8's own lookup
    space = set((spec.parameter_space or {}).keys())
    wells: list[AdoptedWell] = []
    for occ in occupancy:
        well, why = _well_from_rows(occ, formulations, suggestions, well_casts,
                                    thickness_for, space)
        refusals += why
        if well is not None:
            wells.append(well)
    anneal, anneal_refusals = _anneal_record(spec, events, run_dir,
                                             ended_utc=anneal_ended_utc, note=anneal_note)
    return _plan(board_id=board, wells=tuple(wells), settle=settle,
                 production_measurement=production, anneal=anneal,
                 refusals=tuple(refusals + anneal_refusals))
