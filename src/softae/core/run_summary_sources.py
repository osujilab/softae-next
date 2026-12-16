"""What the run summary reads (spec ``docs/SubAgent docs/run_summary.md``).

Readers only, never writers: the store through a ``mode=ro`` connection, and the run
directory's files, each of which returns ``None`` / an empty list when the file is absent
or unreadable. Classification and well assembly live in :mod:`softae.core.run_summary`.
"""

from __future__ import annotations

import json
import sqlite3
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


def connect_ro(db_path: Path) -> sqlite3.Connection:
    """A read-only connection; never ``DataStore(...)``, whose constructor migrates."""
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"DataStore not found: {db_path}")
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def store_path(project_dir: Path | str) -> Path:
    """``<project>/db/<[data] db_filename>``: the one resolution the hook and the CLI share."""
    from softae.config import loader

    return Path(project_dir) / "db" / loader.data_db_filename()


def load_rows(conn: sqlite3.Connection,
              run_id: str) -> tuple[list[dict], list[dict], dict[int, dict]]:
    """The run's DOE rows, sample measurement rows and measurement-stage conditions."""
    doe_rows = [dict(r) for r in conn.execute(
        "SELECT doe_id, channel, iteration, parameters_json, outcome, failure_reason, "
        "observation_json FROM doe_parameters WHERE run_id = ? ORDER BY doe_id", (run_id,))]
    rows = [dict(r) for r in conn.execute(
        "SELECT measurement_id, channel, sample_uuid, certification, well_verdict, "
        "payload_path, eis_file_path FROM measurements WHERE run_id = ? "
        "AND COALESCE(role, 'sample') = 'sample' ORDER BY measurement_id", (run_id,))]
    conditions = {int(r["measurement_id"]): dict(r) for r in conn.execute(
        "SELECT measurement_id, timestamp, stage_temp_sp_C, stage_temp_pv_C, rh_sp_pct, "
        "rh_pv_pct FROM conditions WHERE run_id = ? AND stage = 'measurement'", (run_id,))}
    return doe_rows, rows, conditions


def read_json_file(path: Path) -> Any:
    """A JSON sidecar (``adoption.json``, ``settle.json``); ``None`` if absent or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        logger.warning("run_summary_sidecar_unreadable", path=str(path))
        return None


def read_events(run_dir: Path) -> list[dict[str, Any]]:
    """``events.jsonl`` as a list of event dicts; unparseable lines are skipped."""
    path, out = run_dir / "events.jsonl", []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue                                    # a torn last line is not fatal
        if isinstance(event, dict):
            out.append(event)
    return out


def read_z_max(run_dir: Path) -> tuple[float | None, str]:
    """``[eis.instrument] z_max_ohm`` from the run's own snapshot only (Q3)."""
    path = run_dir / "config_snapshot.toml"
    try:
        value = tomllib.loads(path.read_text(encoding="utf-8"))["eis"]["instrument"]["z_max_ohm"]
        return float(value), ""
    except FileNotFoundError:
        return None, "the run has no config_snapshot.toml"
    except (OSError, ValueError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return None, "config_snapshot.toml has no readable [eis.instrument] z_max_ohm"


def read_abs_z(project_dir: Path, row: dict[str, Any]) -> np.ndarray | None:
    """|Z| from the netCDF payload, else the text file via ``EISResult.load``."""
    import xarray as xr

    from softae.analysis.eis_data import EISResult

    def resolve(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else project_dir / p

    if row.get("payload_path"):
        try:
            with xr.open_dataset(resolve(row["payload_path"]), engine="h5netcdf") as ds:
                return np.abs(np.asarray(ds["z_mag"].values, dtype=float))
        except (OSError, KeyError, ValueError):
            pass
    if row.get("eis_file_path"):
        try:
            return np.abs(np.asarray(EISResult.load(resolve(row["eis_file_path"])).z_magnitude,
                                     dtype=float))
        except (OSError, KeyError, ValueError, IndexError):
            pass
    return None


def read_axes(project_dir: Path, run_dir: Path, adoption: dict | None) -> list[dict] | None:
    """The spec's composition axes from ``provenance.json`` (an adopt run: its source's).

    A multi-source adoption unions the axes of every source's ``provenance.json``,
    first source first, one axis per name.
    """
    if adoption and adoption.get("sources"):
        found: dict[str, dict] = {}
        for s in adoption["sources"]:
            for a in _axes(project_dir / "runs" / str(s.get("run_id"))) or []:
                found.setdefault(a["name"], a)
        return list(found.values()) or None
    source = run_dir
    if adoption and adoption.get("adopted_from"):
        source = project_dir / "runs" / str(adoption["adopted_from"])
    return _axes(source)


def _axes(run_dir: Path) -> list[dict] | None:
    from softae.core.composition_axes import CompositionAxis

    prov = read_json_file(run_dir / "provenance.json") or {}
    try:
        axes = prov["spec"]["general_formulation"]["axes"]
        return [{**a, "name": CompositionAxis(**a).name} for a in axes] or None
    except (KeyError, TypeError, ValueError):        # no spec: headers decode the keys
        return None
