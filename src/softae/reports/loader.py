"""One loader: stored records → one tidy table, one row per read (spec §2).

Read-only, and it never drops a row: every exclusion is a ``flag_*`` column (§2.4).
The production-row choice is the run summary's own (``run_summary._spectrum``), imported
rather than copied, so the two reports cannot pick different spectra for one well.

Records that are not reads are kept too: a DOE row with no production spectrum (a
simulated trial, a cast never read) becomes a record ``d<doe_id>``, so the σ claims and
the synthetic objective values stay visible to the pool guard.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import Path
from typing import Any

import pandas as pd

from softae.core import run_summary as rs
from softae.reports import composition, sources, stages, timeaxis
from softae.reports.contract import (
    FINAL_STATUSES,
    NA,
    UNKNOWN,
    LiveRunRefused,
    Selection,
)
from softae.reports.flags import as_flag_dtypes, record_flags
from softae.reports.manifest import Manifest, new_manifest
from softae.reports.read_fields import (
    condition_fields,
    sigma_fields,
    spectrum_fields,
    thermal_fields,
)


def is_live(run: dict) -> bool:
    """Still writing rows: no ``finished_at``, or a status that is not final."""
    return run.get("finished_at") is None or run.get("status") not in FINAL_STATUSES


@dataclass
class LoadContext:
    conn: sqlite3.Connection
    project_dir: Path
    selection: Selection
    tz: tzinfo | None
    epochs: list[timeaxis.CalibrationEpoch]
    conditions: dict[int, dict]
    occupancy: dict[str, str]
    runs: dict[str, dict]
    thickness: dict[str, dict[int, tuple[float, str]]] = field(default_factory=dict)
    pinned_cache: dict[str, tuple[dict[str, float], list[dict]]] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def cast_spec(self, run_id: str) -> tuple[dict[str, float], list[dict]]:
        """``(pinned values, axes)`` of the run that cast a well, read once."""
        if run_id not in self.pinned_cache:
            run_dir = self.project_dir / "runs" / run_id
            axes = sources.read_axes(self.project_dir, run_dir, None) or []
            if (run_dir / "provenance.json").is_file():
                self.inputs[f"runs/{run_id}/provenance.json"] = \
                    sources.sha256_file(run_dir / "provenance.json") or UNKNOWN
            self.pinned_cache[run_id] = (composition.pinned_values(axes), axes)
        return self.pinned_cache[run_id]

    def formulation(self, run_id: str, channel: int | None) -> tuple[Any, Any]:
        """``(predicted_thickness_um, thickness_method)`` from ``formulations``, or NA."""
        if run_id not in self.thickness:
            self.thickness[run_id] = {ch: v for (_r, ch), v in
                                      sources.formulation_thickness(self.conn, [run_id]).items()}
        return self.thickness[run_id].get(channel, (NA, NA)) if channel else (NA, NA)

    def run_row(self, run_id: str) -> dict:
        if run_id not in self.runs:
            self.runs.update(sources.experiments(self.conn, [run_id]))
        return self.runs.get(run_id) or {}


@dataclass
class RunScope:
    """One run's sidecars and the well-level lookups built from them."""

    run: dict
    files: sources.RunFiles
    parse: stages.StageParse
    realness: str
    live: bool
    cast: dict[tuple[int, int], dict]
    cast_by_channel: dict[int, list[dict]]
    adoption_wells: dict[int, dict]
    settle_excluded: dict[int, str]
    references: set[int]
    untold: dict[tuple[int | None, int | None], str]


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _run_scope(ctx: LoadContext, run: dict) -> RunScope:
    files = sources.read_run_files(ctx.project_dir, run["run_id"])
    ctx.inputs.update(files.hashes)
    parse = stages.parse_campaign(run["campaign"])
    try:
        cast = rs._cast_records(files.events, files.adoption)
    except rs.SummaryReadError as exc:
        ctx.notes.append(f"{run['run_id']}: cast records unreadable ({exc}); cast fields unknown")
        cast = {}
    by_channel: dict[int, list[dict]] = {}
    for (channel, _it), rec in cast.items():
        by_channel.setdefault(channel, []).append(rec)
    wells = {ch: w for w in (files.adoption or {}).get("wells") or []
             if (ch := _int_or_none(w.get("channel"))) is not None}
    refs = {int(c) for s in files.settle for c in s.get("settle_excluded_references") or []
            if _int_or_none(c) is not None}
    return RunScope(run, files, parse, stages.realness(run["workflow_mode"], parse.stage),
                    is_live(run), cast, by_channel, wells, rs._settle_excluded(files.settle),
                    refs, sources.untold_reasons(files.events))


def _production_map(scope: RunScope, samples: list[dict],
                    doe: list[dict]) -> tuple[dict[int, tuple[dict, dict | None]], list]:
    """``measurement_id → (doe row, cast record)`` and the DOE rows with no spectrum."""
    events = scope.files.events
    incomplete = {_int_or_none(e.get("channel")) for e in events
                  if e.get("type") == "production_read_incomplete"}
    certified = any(m["certification"] is not None for m in samples)
    production: dict[int, tuple[dict, dict | None]] = {}
    orphans = []
    for d in doe:
        channel, iteration = _int_or_none(d["channel"]) or 0, _int_or_none(d["iteration"]) or 0
        cast = (rs._unique_cast_for_channel((channel, iteration), scope.cast,
                                            scope.cast_by_channel) if channel else None)
        well = rs.WellSummary(well=str(channel), channel=channel, iteration=iteration,
                              sample_uuid=(cast or {}).get("sample_uuid"), params={})
        row = rs._spectrum(well, samples, incomplete, certified) if channel else None
        if row is not None and row["measurement_id"] not in production:
            production[row["measurement_id"]] = (d, cast)
        else:
            orphans.append((d, cast))
    return production, orphans


def _cast_run(scope: RunScope, adoption_well: dict | None) -> str:
    """Adoption source, else the adopted-from run, else the read run itself (it cast)."""
    adoption = scope.files.adoption or {}
    if adoption_well and adoption_well.get("source_run_id"):
        return str(adoption_well["source_run_id"])
    if adoption.get("adopted_from"):
        return str(adoption["adopted_from"])
    return scope.run["run_id"]


def _cast_method(ctx: LoadContext, adoption_well: dict | None, cast_run_id: str,
                 cast: dict | None) -> str:
    if adoption_well and adoption_well.get("method"):
        return str(adoption_well["method"])
    if cast is not None and cast.get("type") == "well_cast":
        return "rig"
    mode = ctx.run_row(cast_run_id).get("workflow_mode")
    return {"autonomous": "rig", "campaign_handcast": "hand"}.get(str(mode), UNKNOWN)


def _well_fields(ctx: LoadContext, scope: RunScope, channel: int | None, role: str,
                 doe: dict | None, cast: dict | None, sample_uuid: str | None) -> dict:
    """Identity, cast, composition and read-index fields of one well's record."""
    aw = scope.adoption_wells.get(channel) if channel else None
    adoption = scope.files.adoption or {}
    sample = role in ("sample", "reference")
    cast_run = _cast_run(scope, aw) if sample else NA
    cast_parse = stages.parse_campaign(ctx.run_row(cast_run).get("campaign")) if sample else None
    cast_real = stages.realness(ctx.run_row(cast_run).get("workflow_mode"),
                                cast_parse.stage) if sample else None
    doe_params = rs._params(doe["parameters_json"], doe["doe_id"]) if doe else {}
    pinned, _axes = ctx.cast_spec(cast_run) if sample else ({}, [])
    comp = composition.resolve(doe_params, (aw or {}).get("params"), pinned)
    board = adoption.get("board_id", (cast or {}).get("board"))
    if board is None and sample_uuid:
        board = ctx.occupancy.get(sample_uuid)
    reread = (aw or {}).get("reread_of") or []
    pred = (aw or {}).get("predicted_thickness_um")
    formulation = ctx.formulation(cast_run, channel) if sample else (NA, NA)
    out = {
        "cast_run_id": cast_run,
        "cast_campaign": (ctx.run_row(cast_run).get("campaign") or UNKNOWN) if sample else NA,
        "cast_batch": ((stages.batch_label(cast_parse) or ctx.run_row(cast_run).get("campaign")
                        or UNKNOWN) if sample else NA),
        "cast_method": _cast_method(ctx, aw, cast_run, cast) if sample else NA,
        "board_id": str(board) if board is not None else UNKNOWN,
        "read_index": len(reread) + 1, "reread_of": ";".join(map(str, reread)) or NA,
        "realness": (cast_real if cast_real in ("simulated", "fake_dispense")
                     else scope.realness),
        "material_class": composition.material_class({k: v for k, (v, _s) in comp.items()}),
        "thickness_target_um": composition.thickness_target(doe_params or (aw or {}).get("params")),
        "thickness_pred_um": pred if pred is not None else formulation[0],
        "thickness_basis": "predicted" if pred is not None else formulation[1],
        "cast_started_at": (aw or {}).get("cast_started_at") or NA,
        "cast_ended_at": (aw or {}).get("cast_ended_at") or NA,
        "altered": (aw or {}).get("altered") or None,
    }
    for key, (value, source) in comp.items():
        out[f"comp.{key}"], out[f"comp_source.{key}"] = value, source
    return out


def _record(ctx: LoadContext, scope: RunScope, m: dict | None, doe: dict | None,
            cast: dict | None, settle_round: bool) -> dict[str, Any]:
    run = scope.run
    channel = _int_or_none((m or doe or {}).get("channel"))
    iteration = _int_or_none((doe or {}).get("iteration"))
    role = str((m or {}).get("role") or "sample")
    if role == "sample" and channel in scope.references:
        role = "reference"
    sample_uuid = (m or {}).get("sample_uuid") or (cast or {}).get("sample_uuid")
    measured = timeaxis.to_utc((m or {}).get("timestamp"), naive_is="local", tz=ctx.tz)
    rec: dict[str, Any] = {
        "record_id": f"m{m['measurement_id']}" if m else f"d{doe['doe_id']}",
        "measurement_id": m["measurement_id"] if m else NA,
        "doe_id": doe["doe_id"] if doe else NA,
        "read_run_id": run["run_id"], "sample_uuid": sample_uuid or UNKNOWN,
        "well": channel if channel else NA,             # channel 0: a pointwise trial
        "iteration": iteration if iteration is not None else NA,
        "workflow_mode": run["workflow_mode"], "campaign": run["campaign"] or NA,
        "run_status": run["status"], "stage": scope.parse.stage,
        "stage_token": scope.parse.stage_token, "system": scope.parse.system,
        "board_token": scope.parse.board_token, "date_token": scope.parse.date_token,
        "suffix": scope.parse.suffix or NA, "role": role,
        "reference": role == "reference", "run_live": scope.live,
        "measured_at_utc": timeaxis.iso(measured) or NA,
        "cal_epoch": timeaxis.epoch_for(measured, ctx.epochs),
        "settle_round": settle_round,
        "settle_excluded_reason": scope.settle_excluded.get(channel, NA) if channel else NA,
    }
    rec.update(_well_fields(ctx, scope, channel, role, doe, cast, sample_uuid))
    rec.update(thermal_fields(m, scope.adoption_wells.get(channel) if channel else None,
                              scope.files.adoption, scope.files.events,
                              rec["cast_run_id"] == run["run_id"]))
    rec.update(condition_fields(ctx.conditions.get(m["measurement_id"]) if m else None))
    rec.update(sigma_fields(doe, scope.untold, role))
    read = ctx.selection.read_spectra and m is not None and not settle_round
    rec.update(spectrum_fields(ctx.project_dir, m, scope.files.z_max, read, ctx.inputs))
    rec.update(record_flags(rec))
    return rec


def _run_records(ctx: LoadContext, run: dict, measurements: list[dict],
                 doe: list[dict]) -> list[dict]:
    scope = _run_scope(ctx, run)
    samples = [m for m in measurements if (m["role"] or "sample") == "sample"]
    production, orphans = _production_map(scope, samples, doe)
    certified = any(m["certification"] is not None for m in samples)
    out = []
    for m in measurements:
        found = production.get(m["measurement_id"])
        settle_round = (m in samples and certified and found is None
                        and m["certification"] is None)
        out.append(_record(ctx, scope, m, found[0] if found else None,
                           found[1] if found else None, settle_round))
    out += [_record(ctx, scope, None, d, cast, False) for d, cast in orphans]
    return out


def _runs_in_scope(conn: sqlite3.Connection, selection: Selection) -> list[dict]:
    runs = sources.select_runs(conn, selection)
    if selection.stages:
        runs = [r for r in runs
                if stages.parse_campaign(r["campaign"]).stage in selection.stages]
    if selection.since or selection.until:
        def started(r: dict):
            return timeaxis.to_utc(r["started_at"], naive_is="utc")
        runs = [r for r in runs if (s := started(r)) is not None
                and (selection.since is None or s >= selection.since)
                and (selection.until is None or s < selection.until)]
    return runs


def load(conn: sqlite3.Connection, project_dir: Path | str, selection: Selection, *,
         tz: tzinfo | None = None, db_path: Path | None = None,
         pipeline: str = "load") -> tuple[pd.DataFrame, Manifest]:
    """Every record of the selected runs, and the manifest of what was read.

    Raises :class:`~softae.reports.contract.LiveRunRefused` for a live run unless the
    selection allows it, before anything else is read.
    """
    project_dir = Path(project_dir)
    runs = _runs_in_scope(conn, selection)
    live = [r["run_id"] for r in runs if is_live(r)]
    if live and not selection.allow_live:
        raise LiveRunRefused(live)
    ids = [r["run_id"] for r in runs]
    ctx = LoadContext(conn, project_dir, selection, tz,
                      timeaxis.calibration_epochs(sources.calibration_rows(conn), tz),
                      sources.conditions_by_measurement(conn, ids),
                      sources.occupancy_boards(conn), {r["run_id"]: r for r in runs})
    measurements, doe = sources.measurement_rows(conn, ids), sources.doe_rows(conn, ids)
    records: list[dict] = []
    for run in runs:
        rid = run["run_id"]
        records += _run_records(ctx, run, [m for m in measurements if m["run_id"] == rid],
                                [d for d in doe if d["run_id"] == rid])
    frame = _frame(records, ctx, selection)
    manifest = new_manifest(pipeline, selection.as_dict())
    manifest.store = sources.store_snapshot(conn, db_path or sources.store_path(project_dir))
    manifest.inputs = dict(sorted(ctx.inputs.items()))
    manifest.notes = list(ctx.notes)
    if live:
        manifest.overrides["allow_live"] = live
    return frame, manifest


def _frame(records: list[dict], ctx: LoadContext, selection: Selection) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    for col in [c for c in frame if c.startswith("comp_source.")]:
        frame[col] = frame[col].fillna(composition.UNRESOLVED)
    for col in [c for c in frame if c.startswith("comp.")]:
        frame[col] = pd.to_numeric(frame[col].replace(NA, None), errors="coerce")
    if selection.boards:
        frame = frame[frame["board_id"].isin(selection.boards)]
    if selection.roles:
        frame = frame[frame["role"].isin(selection.roles)]
    frame = as_flag_dtypes(frame.reset_index(drop=True))
    frame.attrs["axes"] = {a["name"]: a for _pins, axes in ctx.pinned_cache.values()
                           for a in axes}
    return frame


# ── command line (``softae-analyze load``) ───────────────────────────────────

HELP = "the tidy table (observations.csv) and its manifest only"


def add_arguments(p: Any) -> None:
    """``load`` takes the shared selection flags only."""


def run(args: Any, conn: sqlite3.Connection, project_dir: Path, selection: Selection) -> int:
    from softae.reports import report_dir
    from softae.reports.manifest import record_entries

    frame, manifest = load(conn, project_dir, selection)
    out = Path(args.out) if args.out else report_dir.default_report_dir(
        project_dir, "load", selection.describe())
    report_dir.create_report_dir(out)
    manifest.records = record_entries(frame)
    report_dir.write_text(out, "observations.csv", frame.to_csv(index=False, na_rep="NA"))
    report_dir.write_text(out, "manifest.json", manifest.to_json())
    stated = int((frame["sigma_source"] == "stored_observation").sum()) if len(frame) else 0
    print(f"{len(frame)} records ({stated} with a stored σ) from "
          f"{frame['read_run_id'].nunique() if len(frame) else 0} run(s); report: {out}")
    return 0
