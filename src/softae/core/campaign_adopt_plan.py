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

from softae.core.autonomous_wiring import production_measurement_override
from softae.core.campaign_events import conditions_path
from softae.core.run_plan import PhaseKind

logger = structlog.get_logger(__name__)

#: ``experiments.workflow_mode`` of an adoption run.
ADOPT_MODE = "campaign_adopt"
#: The event naming the run whose wells this run reads.
ADOPTED_FROM_EVENT = "adopted_from"
#: The event recording that the cure was not completed as specified.
ANNEAL_DEVIATION_EVENT = "anneal_deviation"
#: ``AnnealRecord.source`` values. The actual hold is reported by the operator,
#: recorded by the driver's own hold events, or unknown — never inferred from the
#: last read, which is only a floor.
ANNEAL_SOURCE_OPERATOR = "operator-reported"
ANNEAL_SOURCE_RUN_RECORD = "run-record"
ANNEAL_SOURCE_UNKNOWN = "unknown"
#: ``AnnealRecord.reported_via`` for an operator-reported end: the hand-cast sheet
#: (run A's :data:`HANDCAST_ANNEAL_EVENT`) or ``--anneal-ended-utc``.
REPORTED_VIA_SHEET = "sheet"
REPORTED_VIA_FLAG = "flag"
#: Run A's event carrying the operator's own anneal, verbatim from the sheet
#: (``handcast_adopt_spec.md`` §5). Read here, written by ``campaign_handcast``.
HANDCAST_ANNEAL_EVENT = "handcast_anneal_reported"
#: How far ``--anneal-ended-utc`` may sit from the sheet's own end before the plan
#: refuses: the two are one fact, so a wider gap means one of them is wrong.
FLAG_SHEET_AGREEMENT_S = 60.0


class AdoptionRefused(RuntimeError):
    """The plan carries refusals; nothing is opened, written or measured."""


@dataclass(frozen=True)
class AdoptedWell:
    """One cast well of the dead run: where it is, what it is, how thick.

    The four defaulted fields are set only on a multi-source plan
    (:mod:`softae.core.campaign_adopt_sources`): the run the well came from (its
    thickness is that run's), ``"hand"`` or ``"rig"``, and its cast window. The last
    three only on a re-read (:mod:`softae.core.campaign_adopt_reread`): the named
    reads that read this sample before (empty for a first read), every recorded
    anneal since its cast in time order, and the operator's alteration, if any.
    """

    channel: int
    sample_uuid: str
    iteration: int
    params: dict[str, Any]
    predicted_thickness_um: float
    source_run_id: str = ""
    method: str = ""
    cast_started_at: str | None = None
    cast_ended_at: str | None = None
    reread_of: tuple[str, ...] = ()
    anneals: tuple[dict[str, Any], ...] = ()
    altered: dict[str, Any] | None = None


@dataclass(frozen=True)
class AnnealRecord:
    """The interrupted cure: the dead run's record plus the operator's report.

    ``actual_hold_s`` is set ONLY from a reported end time: the operator's (the
    hand-cast sheet or ``--anneal-ended-utc``, named by ``reported_via``) or the
    driver's own ``anneal_hold_ended`` (``source="run-record"``, end in
    ``recorded_ended_at``). Without one it is ``None`` and ``lower_bound_hold_s``
    (hold start → the last in-run conditions read) says how much is known for certain.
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
    reported_via: str | None = None
    recorded_ended_at: str | None = None

    def as_event(self, dead_run_id: str) -> dict[str, Any]:
        return {"adopted_from": dead_run_id, **asdict(self),
                "anneal_performed_by_adopt": False}

    def describe(self) -> str:
        def _s(v: Any) -> str:
            return "unknown" if v is None else f"{float(v):.0f} s"
        end = self.operator_ended_at or self.recorded_ended_at
        via = f" via {self.reported_via}" if self.reported_via else ""
        actual = (f"{_s(self.actual_hold_s)} ({self.source}{via} end {end})"
                  if self.actual_hold_s is not None
                  else f"UNKNOWN (no reported end{', end ' + end if end else ''}; at least "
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
    #: Multi-source only (``extra_runs``): every source, primary first, and the run
    #: whose own hold events are the anneal record. ``dead_run_id`` stays the primary.
    sources: tuple[Any, ...] = ()
    anneal_run_id: str | None = None
    warnings: tuple[str, ...] = ()
    #: Re-read only: the request as planned (``campaign_adopt_reread.Reread``).
    reread: Any = None

    @property
    def ok(self) -> bool:
        return not self.refusals

    @property
    def channels(self) -> list[int]:
        return [w.channel for w in self.wells]

    @property
    def sample_uuid_by_channel(self) -> dict[int, str]:
        return {w.channel: w.sample_uuid for w in self.wells}

    def source_of(self, channel: int) -> str:
        """The run *channel*'s well came from: its own source, else the primary."""
        found = next((w.source_run_id for w in self.wells if w.channel == channel), "")
        return found or self.dead_run_id

    def describe(self) -> str:
        lines = [f"Adopt run {self.dead_run_id} on board {self.board_id}: "
                 f"{len(self.wells)} well(s)"]
        for s in self.sources:
            lines.append(f"   source {s.role}: {s.run_id} ({s.mode}, {s.method or '?'}, "
                         f"campaign '{s.campaign}', channels {list(s.channels)})")
        for w in self.wells:
            how = f"  [{w.method} from {w.source_run_id}]" if w.method else ""
            lines.append(f"   ch{w.channel:<3} it{w.iteration:<3} {w.sample_uuid}  "
                         f"{_fmt(w.params)}  t={w.predicted_thickness_um:.4g} um{how}")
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
                     f"Settle: rounds from the start, no early stop before "
                     f"{s.min_hold_s:g} s, gap {s.round_period_s:g} s, "
                     f"max_hold {s.max_hold_s:g} s, tol {s.settle_tol_rel:g}, "
                     f"{s.settle_n_rounds} rounds, criterion {s.criterion}, "
                     f"RH stability {s.rh_stability_pct}")
        preset = getattr(self.production_measurement, "preset", None)
        lines.append(f"Production read: {preset or 'the spec measurement block'}")
        if self.anneal is not None:
            lines.append(self.anneal.describe())
            if self.anneal_run_id:
                lines.append(f"   from campaign run {self.anneal_run_id}'s own hold "
                             f"events; applies to all {len(self.wells)} wells")
        lines.append("Not done: cast, anneal, optimizer tell, checkpoint, occupancy write.")
        if self.reread is not None:
            from softae.core.campaign_adopt_reread import describe_reread
            lines += describe_reread(self)
        for w in self.warnings:
            lines.append(f"WARNING: {w}")
        for r in self.refusals:
            lines.append(f"REFUSED: {r}")
        return "\n".join(lines)


def adoption_record(plan: AdoptionPlan) -> dict[str, Any]:
    """What an analysis reader of the new run needs: whose wells, and the cure.

    A single-source record is unchanged. A multi-source one adds ``sources``,
    ``anneal_run_id`` and, per well, its source run, method and cast window; each
    well's ``thickness_run_id`` is its own source. A re-read adds ``reread`` and,
    per well, ``reread_of``, ``prior_measurement_ids``, ``anneals``, ``altered`` and
    ``poolable``; without one the record is byte-identical to before re-reads.
    """
    multi = bool(plan.sources)

    def _well(w: AdoptedWell) -> dict[str, Any]:
        row = {"channel": w.channel, "sample_uuid": w.sample_uuid,
               "iteration": w.iteration, "params": w.params,
               "predicted_thickness_um": w.predicted_thickness_um,
               "thickness_run_id": plan.source_of(w.channel)}
        if multi:
            row.update(source_run_id=plan.source_of(w.channel), method=w.method,
                       cast_started_at=w.cast_started_at, cast_ended_at=w.cast_ended_at)
        if plan.reread is not None:
            row.update(plan.reread.well_record(w))
        return row

    record = {
        "adopted_from": plan.dead_run_id,
        "board_id": plan.board_id,
        "wells": [_well(w) for w in plan.wells],
        "anneal": None if plan.anneal is None else plan.anneal.as_event(plan.dead_run_id),
    }
    if multi:
        record.update(sources=[s.as_record() for s in plan.sources],
                      anneal_run_id=plan.anneal_run_id)
        if record["anneal"] is not None:
            record["anneal"]["anneal_run_id"] = plan.anneal_run_id
    if plan.reread is not None:
        record["reread"] = plan.reread.as_record()
    return record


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


def _last_event(events: Sequence[dict], event_type: str) -> dict:
    found = [e for e in events if e.get("type") == event_type]
    return found[-1] if found else {}


def _aware(value: Any) -> datetime | None:
    """An ISO time WITH an offset, else ``None`` (``"unknown"`` included)."""
    parsed = _parse_ts(value)
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def _hold_start(sheet: dict, driver: dict) -> tuple[str | None, Any]:
    """``(hold start ISO, target °C)``: the sheet's statement first, else the driver's event."""
    if sheet and _aware(sheet.get("hold_started_at")) is not None:
        return str(sheet["hold_started_at"]), sheet.get("setpoint_C")
    if driver:
        return driver.get("ts"), driver.get("target_C")
    return None, sheet.get("setpoint_C") if sheet else None


def _sheet_note(sheet: dict, note: str | None) -> str | None:
    """The sheet's method, ramp and RH beside its note, then the operator's flag note."""
    parts = []
    if sheet:
        parts.append(f"{sheet.get('method', 'manual')}; ramp {sheet.get('ramp', 'unknown')}; "
                     f"RH {sheet.get('rh_pct', 'unknown')}")
        if sheet.get("note"):
            parts.append(str(sheet["note"]))
    if note:
        parts.append(note)
    return "; ".join(parts) or None


def _reported_end(ended_utc: str | None, sheet: dict, driver_end: dict,
                  refusals: list[str]) -> tuple[datetime | None, str | None, str]:
    """``(end, reported_via, source)`` in E1's precedence: flag, sheet, driver, unknown."""
    flag = None
    if ended_utc:
        try:
            flag = parse_utc(ended_utc)
        except ValueError:
            refusals.append(f"--anneal-ended-utc {ended_utc!r} is not an ISO time")
            return None, None, ANNEAL_SOURCE_UNKNOWN
    stated = _aware(sheet.get("hold_ended_at")) if sheet else None
    if flag is not None and stated is not None and \
            abs((flag - stated).total_seconds()) > FLAG_SHEET_AGREEMENT_S:
        refusals.append(f"--anneal-ended-utc {flag.isoformat()} disagrees with the sheet's "
                        f"hold_ended_at {stated.isoformat()} by more than "
                        f"{FLAG_SHEET_AGREEMENT_S:g} s; correct one of them")
    if flag is not None:
        return flag, REPORTED_VIA_FLAG, ANNEAL_SOURCE_OPERATOR
    if stated is not None:
        return stated, REPORTED_VIA_SHEET, ANNEAL_SOURCE_OPERATOR
    recorded = _aware(driver_end.get("ts")) if driver_end else None
    if recorded is not None:
        return recorded, None, ANNEAL_SOURCE_RUN_RECORD
    return None, None, ANNEAL_SOURCE_UNKNOWN


def _anneal_record(spec: Any, events: Sequence[dict], run_dir: Path, *,
                   ended_utc: str | None, note: str | None) -> tuple[AnnealRecord, list[str]]:
    """The cure record: the dead run's own files, plus the operator's end time.

    E1 (``handcast_adopt_spec.md`` §9). The hold START is the hand-cast sheet's
    statement (run A's :data:`HANDCAST_ANNEAL_EVENT`) or the driver's
    ``anneal_hold_started``; the END is, in order, ``--anneal-ended-utc``, the
    sheet's ``hold_ended_at``, the driver's ``anneal_hold_ended``, else unknown.
    The actual hold is end minus start, or unknown.

    The last in-run conditions read is a floor on the FLAG only, never the answer:
    the flag reports a hold the host died during, so the hold outlived that read.
    The other two ends do not: a driver's ``anneal_hold_ended`` precedes the
    cool-down reads of a run that died later, and a sheet's end precedes run A
    altogether (the operator ends the hold before registering), so a read after
    either is expected and is not grounds to refuse.
    """
    sheet = _last_event(events, HANDCAST_ANNEAL_EVENT)
    driver = _last_event(events, "anneal_hold_started")
    driver_end = _last_event(events, "anneal_hold_ended") if driver else {}
    start_iso, target = _hold_start(sheet, driver)
    last_at, last_pv = _last_conditions_read(run_dir)
    t0, t_last = _parse_ts(start_iso), _parse_ts(last_at)
    lower = (t_last - t0).total_seconds() if t0 and t_last else None
    spec_hold = _spec_hold_s(spec)
    if spec_hold is None and driver.get("hold_s") is not None:
        spec_hold = float(driver["hold_s"])

    refusals: list[str] = []
    ended, via, source = _reported_end(ended_utc, sheet, driver_end, refusals)
    actual = None
    if ended is not None and t0 is None and via == REPORTED_VIA_FLAG:
        refusals.append("--anneal-ended-utc was given but the dead run recorded no hold "
                        "start from any source (no `anneal_hold_started` event and no "
                        "sheet `hold_started_at`), so no hold can be computed" if sheet else
                        "--anneal-ended-utc was given but the dead run recorded no "
                        "`anneal_hold_started` event, so no hold can be computed")
        source = ANNEAL_SOURCE_UNKNOWN          # an end with no start measures nothing
    elif ended is not None and t0 is not None:
        actual = (ended - t0).total_seconds()
        if via == REPORTED_VIA_FLAG and (actual < 0 or (lower is not None and actual < lower)):
            refusals.append(f"--anneal-ended-utc {ended.isoformat()} is before the hold "
                            "start or the last in-run read")
        elif actual < 0:          # no measurement; the sheet's own validation refuses it
            actual = None
    ended_iso = ended.isoformat() if ended is not None else None
    record = AnnealRecord(
        spec_hold_s=spec_hold, target_C=target,
        hold_started_at=start_iso, last_conditions_at=last_at,
        last_stage_pv_C=last_pv, lower_bound_hold_s=lower,
        operator_ended_at=ended_iso if via is not None else None,
        actual_hold_s=actual, source=source,
        note=_sheet_note(sheet, note), reported_via=via,
        recorded_ended_at=ended_iso if source == ANNEAL_SOURCE_RUN_RECORD else None)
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


def spectra_runs(data_store: Any, sample_uuids: set[str]) -> dict[str, set[str]]:
    """Each of *sample_uuids* carrying a spectrum -> the runs holding its spectra (R1:
    an unfinished adoption's are not counted)."""
    ignored = _unfinished_adoptions(data_store)
    runs: dict[str, set[str]] = {}
    for m in data_store.query_measurements():
        uuid = m.get("sample_uuid")
        if uuid in sample_uuids and m.get("run_id") not in ignored:
            runs.setdefault(uuid, set()).add(m.get("run_id"))
    return runs


def _already_measured(data_store: Any, sample_uuids: set[str]) -> set[str]:
    """The adopted ids carrying a spectrum from any run but an unfinished adoption."""
    return set(spectra_runs(data_store, sample_uuids))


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


def already_measured_refusal(data_store: Any, sample_uuids: set[str], *,
                             admitted: Sequence[str] = ()) -> list[str]:
    """R1 over *sample_uuids* (one source's, or the union of every source's).

    *admitted* is a re-read's named reads (``reread_joint_read_spec`` §3.2): an id
    whose every spectrum is from one of them passes
    (:func:`~softae.core.campaign_adopt_reread.admitted_ids`); any other measured id
    is still refused, naming the runs that hold its spectra. Empty: R1 unchanged.
    """
    ids = set(sample_uuids) - {None}
    if not admitted:
        already = _already_measured(data_store, ids)
        return ([f"{len(already)} adopted sample id(s) already carry spectra in this store "
                 "(a finished adoption, or another run's read)"] if already else [])
    from softae.core.campaign_adopt_reread import admitted_ids

    runs = spectra_runs(data_store, ids)
    refused = set(runs) - admitted_ids(data_store, ids, admitted)
    if not refused:
        return []
    others = sorted({r for uuid in refused for r in runs[uuid]} - set(admitted))
    return [f"{len(refused)} adopted sample id(s) carry spectra from run(s) the re-read "
            f"does not name: {others}; a re-read admits an id only when every spectrum "
            f"it carries is from a named read ({list(admitted)})"]


def plan_adoption(spec: Any, data_store: Any, dead_run_id: str, *,
                  anneal_ended_utc: str | None = None,
                  anneal_note: str | None = None,
                  extra_runs: Sequence[str] = (),
                  reread: Any = None) -> AdoptionPlan:
    """A1/A2: everything ``run`` would do, decided from the store. **Writes nothing.**

    *extra_runs* (``handcast_single_read_spec`` §2.2) adds the cast wells of other
    runs — today one cast-only campaign — each checked against its OWN spec, with
    the anneal record taken from the campaign run's own hold events
    (:mod:`softae.core.campaign_adopt_sources`).

    *reread* (``campaign_adopt_reread.Reread``, ``reread_joint_read_spec`` §3.2) also
    reads again the wells of the finished reads it names, beside the campaign cure;
    ``None`` leaves every behaviour above unchanged.
    """
    from softae.core.campaign_adopt_sources import merge_extra_sources, plan_source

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
    primary = plan_source(spec, data_store, dead_run_id)
    settings = dict(settle=settle, production_measurement=production)
    if extra_runs or reread is not None:
        return _plan(**settings, **merge_extra_sources(
            spec, data_store, primary, extra_runs, refusals=refusals,
            anneal_ended_utc=anneal_ended_utc, anneal_note=anneal_note, reread=reread))
    refusals += primary.refusals
    refusals += already_measured_refusal(data_store, primary.occupancy_uuids)
    anneal, anneal_refusals = _anneal_record(spec, primary.events, primary.run_dir,
                                             ended_utc=anneal_ended_utc, note=anneal_note)
    return _plan(board_id=primary.source.board_id, wells=primary.wells, **settings,
                 anneal=anneal, refusals=tuple(refusals + anneal_refusals))
