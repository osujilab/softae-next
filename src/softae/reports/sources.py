"""Readers for the analysis suite: the store through ``mode=ro`` and the run directories.

Readers only. The connection comes from ``core.run_summary_sources.connect_ro`` (no
third ``connect_ro``), and the sidecar readers are the run summary's own, so the two
reports cannot disagree about what a file says.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from softae.core.run_summary_sources import (
    connect_ro,
    read_abs_z,
    read_axes,
    read_events,
    read_json_file,
    read_z_max,
    store_path,
)
from softae.reports.contract import Selection, SelectionError

__all__ = ["connect_ro", "read_abs_z", "read_axes", "store_path", "RunFiles",
           "read_run_files", "select_runs", "experiments", "measurement_rows", "doe_rows",
           "conditions_by_measurement", "calibration_rows", "occupancy_boards",
           "formulation_thickness", "store_snapshot", "sha256_file", "untold_reasons",
           "thermal_from_text"]

_CHUNK = 500


def _chunks(values: list[str]) -> Iterator[list[str]]:
    for i in range(0, len(values), _CHUNK):
        yield values[i:i + _CHUNK]


def _rows_in(conn: sqlite3.Connection, sql: str, values: Iterable[str]) -> list[dict]:
    """*sql* has one ``{in}`` placeholder for an ``IN (...)`` list over *values*."""
    out: list[dict] = []
    for part in _chunks(sorted(set(values))):
        marks = ", ".join("?" * len(part))
        out += [dict(r) for r in conn.execute(sql.format(**{"in": marks}), part)]
    return out


def _match_runs(all_ids: list[str], wanted: tuple[str, ...]) -> set[str]:
    chosen: set[str] = set()
    for want in wanted:
        if want in all_ids:
            chosen.add(want)
            continue
        hits = [r for r in all_ids if r.startswith(want)]
        if len(hits) != 1:
            raise SelectionError(f"--run {want!r} matches {len(hits)} runs"
                                 + (": " + ", ".join(hits) if hits else ""))
        chosen.add(hits[0])
    return chosen


def select_runs(conn: sqlite3.Connection, selection: Selection) -> list[dict]:
    """The ``experiments`` rows the run-level fields of *selection* name, oldest first.

    Stage and board filters need parsed names and sidecars, so the loader applies them.
    """
    rows = [dict(r) for r in conn.execute(
        "SELECT run_id, workflow_mode, campaign, status, started_at, finished_at "
        "FROM experiments ORDER BY started_at, run_id")]
    if selection.runs:
        chosen = _match_runs([r["run_id"] for r in rows], selection.runs)
        rows = [r for r in rows if r["run_id"] in chosen]
    if selection.campaigns:
        rows = [r for r in rows if r["campaign"] in selection.campaigns]
    if selection.modes:
        rows = [r for r in rows if r["workflow_mode"] in selection.modes]
    return rows


def experiments(conn: sqlite3.Connection, run_ids: Iterable[str]) -> dict[str, dict]:
    return {r["run_id"]: r for r in _rows_in(
        conn, "SELECT run_id, workflow_mode, campaign, status FROM experiments "
              "WHERE run_id IN ({in})", run_ids)}


def measurement_rows(conn: sqlite3.Connection, run_ids: Iterable[str]) -> list[dict]:
    return sorted(_rows_in(
        conn, "SELECT measurement_id, run_id, channel, timestamp, role, sample_uuid, "
              "certification, well_verdict, invalid_reason, thermal_history, re_connection, "
              "payload_path, eis_file_path, npts FROM measurements WHERE run_id IN ({in})",
        run_ids), key=lambda r: r["measurement_id"])


def doe_rows(conn: sqlite3.Connection, run_ids: Iterable[str]) -> list[dict]:
    return sorted(_rows_in(
        conn, "SELECT doe_id, run_id, channel, iteration, parameters_json, objective_value, "
              "outcome, failure_reason, observation_json FROM doe_parameters "
              "WHERE run_id IN ({in})", run_ids), key=lambda r: r["doe_id"])


def conditions_by_measurement(conn: sqlite3.Connection,
                              run_ids: Iterable[str]) -> dict[int, dict]:
    """The measurement-stage ``conditions`` row of each measurement (last one wins)."""
    rows = _rows_in(
        conn, "SELECT condition_id, measurement_id, timestamp, stage_temp_sp_C, "
              "stage_temp_pv_C, chamber_air_C, rh_sp_pct, rh_pv_pct FROM conditions "
              "WHERE stage = 'measurement' AND measurement_id IS NOT NULL "
              "AND run_id IN ({in})", run_ids)
    return {int(r["measurement_id"]): r for r in sorted(rows, key=lambda r: r["condition_id"])}


def calibration_rows(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT calibration_id, hardware_hash, created_at, superseded_at "
        "FROM eis_calibrations ORDER BY calibration_id")]


def occupancy_boards(conn: sqlite3.Connection) -> dict[str, str]:
    """``sample_uuid → board_id`` from ``electrode_occupancy``."""
    return {str(r["sample_uuid"]): str(r["board_id"]) for r in conn.execute(
        "SELECT sample_uuid, board_id FROM electrode_occupancy WHERE sample_uuid IS NOT NULL")}


def formulation_thickness(conn: sqlite3.Connection,
                          run_ids: Iterable[str]) -> dict[tuple[str, int], tuple[float, str]]:
    """``(run, channel) → (predicted_thickness_um, thickness_method)``, last row wins."""
    rows = _rows_in(
        conn, "SELECT formulation_id, run_id, channel, predicted_thickness_um, "
              "thickness_method FROM formulations WHERE predicted_thickness_um IS NOT NULL "
              "AND run_id IN ({in})", run_ids)
    return {(r["run_id"], int(r["channel"])): (float(r["predicted_thickness_um"]),
                                               str(r["thickness_method"] or "predicted"))
            for r in sorted(rows, key=lambda r: r["formulation_id"]) if r["channel"] is not None}


def store_snapshot(conn: sqlite3.Connection, db_path: Path) -> dict[str, Any]:
    """What the report saw: enough to tell whether the store has moved since."""
    def scalar(sql: str) -> Any:
        try:
            return conn.execute(sql).fetchone()[0]
        except sqlite3.Error:
            return None

    return {"db_path": str(db_path),
            "size_bytes": Path(db_path).stat().st_size if Path(db_path).is_file() else None,
            "max_measurement_id": scalar("SELECT MAX(measurement_id) FROM measurements"),
            "max_doe_id": scalar("SELECT MAX(doe_id) FROM doe_parameters"),
            "schema_version": scalar("SELECT MAX(version) FROM schema_version")}


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


SIDECARS = ("events.jsonl", "adoption.json", "settle.json", "provenance.json",
            "config_snapshot.toml")


@dataclass
class RunFiles:
    """One run directory's sidecars, read once."""

    run_dir: Path
    events: list[dict] = field(default_factory=list)
    adoption: dict | None = None
    settle: list[dict] = field(default_factory=list)
    z_max: float | None = None
    z_max_reason: str = ""
    hashes: dict[str, str] = field(default_factory=dict)


def read_run_files(project_dir: Path, run_id: str) -> RunFiles:
    run_dir = Path(project_dir) / "runs" / run_id
    adoption = read_json_file(run_dir / "adoption.json")
    settle = read_json_file(run_dir / "settle.json") or []
    z_max, reason = read_z_max(run_dir)
    hashes = {f"runs/{run_id}/{name}": digest for name in SIDECARS
              if (digest := sha256_file(run_dir / name)) is not None}
    return RunFiles(run_dir, read_events(run_dir),
                    adoption if isinstance(adoption, dict) else None,
                    [s for s in settle if isinstance(s, dict)] if isinstance(settle, list)
                    else [], z_max, reason, hashes)


def untold_reasons(events: list[dict]) -> dict[tuple[int | None, int | None], str]:
    """``(iteration, channel) → withheld token`` from ``result_untold`` events.

    The reason token is not in the store (H27). An event without one, or with an empty
    one, is ``not_recorded``; an event without a channel keys on ``(iteration, None)``.
    """
    out: dict[tuple[int | None, int | None], str] = {}
    for e in events:
        if e.get("type") != "result_untold":
            continue
        try:
            key = (int(e["iteration"]) if e.get("iteration") is not None else None,
                   int(e["channel"]) if e.get("channel") is not None else None)
        except (TypeError, ValueError):
            continue
        out[key] = str(e.get("withheld") or "not_recorded")
    return out


def thermal_from_text(text: Any) -> list[dict] | None:
    """``measurements.thermal_history`` → its anneal list; ``None`` when not recorded."""
    if not text:
        return None
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    anneals = value.get("anneals") if isinstance(value, dict) else value
    return anneals if isinstance(anneals, list) else None
