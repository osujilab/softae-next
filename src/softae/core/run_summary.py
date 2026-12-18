"""Per-well conductivity summary of a finished campaign run (``docs/SubAgent docs/run_summary.md``).

One builder, two callers: the finish hook (:func:`write_run_summary_safely`) and the CLI
(``softae-run-summary``). It reads what the run stored and never re-fits, re-admits or
writes to the store. Conductivity runs only: a run whose resolved objective is not σ is
refused. Forward-only (Q5): a σ run whose DOE rows predate ``observation_json`` is
refused, never rendered as a table of blanks.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from softae.analysis.equilibration import WELL_ERRATIC
from softae.core import run_summary_sources as sources
from softae.core.run_summary_render import (
    altered_note,
    composition_header,
    read_label,
    render_csv,
    render_markdown,
    run_notes,
)
from softae.core.run_summary_sources import connect_ro, store_path

logger = structlog.get_logger(__name__)

MD_NAME, CSV_NAME = "run_summary.md", "run_summary.csv"
CAMPAIGN_MODES = ("autonomous", "campaign_adopt")
#: C1/C3: the launch event of a plan with no MEASURE phase, and its wells' DOE
#: outcome (written by ``autonomous_wiring`` / ``autonomous_loop.OUTCOME_CAST_ONLY``).
CAST_ONLY_PLAN_EVENT, OUTCOME_CAST_ONLY = "cast_only_plan", "cast_only"
OBSERVATION_KINDS = (None, "value", "upper_bound", "lower_bound")
REFUSALS = {
    "not_campaign": "not a campaign run (workflow_mode {mode!r}); no summary is produced",
    "not_conductivity": ("run objective is {objective}, not conductivity; the run summary "
                         "covers conductivity runs only"),
    "pre_inception": ("run predates per-well observation records (2026-10-02); "
                      "no summary is produced"),
    "nothing_cast": "no wells were cast; no summary is produced",
}
STALE_TMP = ("stale temporary file(s) from an interrupted earlier write; check and remove "
             "them by hand")


class UnknownRunError(LookupError):
    """No ``experiments`` row for the run id."""


class SummaryReadError(RuntimeError):
    """A stored record the summary cannot read; the message names the row."""


class SummaryRefused(RuntimeError):
    """The run is classified as one that gets no summary (§7)."""

    def __init__(self, run_class: str, message: str) -> None:
        super().__init__(message)
        self.run_class = run_class


class SummaryExists(FileExistsError):
    """An output file (or a stale ``.tmp`` of one) already exists; nothing was written."""

    def __init__(self, paths: list[Path], what: str = "summary already exists") -> None:
        super().__init__(f"{what}: " + ", ".join(str(p) for p in paths))
        self.paths = paths


@dataclass
class WellSummary:
    well: str
    channel: int
    iteration: int
    sample_uuid: str | None
    params: dict[str, Any]
    observation: dict[str, Any] | None = None
    measurement_id: int | None = None
    spectrum_path: str = ""
    n_points: int | None = None
    n_nonfinite: int | None = None
    n_above: int | None = None              # None = unknown, never "No"
    max_abs_z: float | None = None
    conditions: dict[str, Any] | None = None
    certification: str | None = None
    well_verdict: str | None = None
    settle_excluded: str = ""
    notes: list[str] = field(default_factory=list)
    #: ``hand`` / ``rig`` from a multi-source ``adoption.json``; ``""`` otherwise.
    method: str = ""
    #: A re-read run only (``adoption.json`` ``reread``): ``first`` / ``re-read (anneal N)``.
    read: str = ""
    #: A re-read run with an altered well only: ``yes`` / ``no — altered``.
    pool: str = ""

    @property
    def kind(self) -> str | None:
        return (self.observation or {}).get("kind")

    @property
    def reported(self) -> float | None:
        return (self.observation or {}).get("reported")


@dataclass
class RunSummary:
    run_id: str
    mode: str
    status: str
    finished_at: str | None
    board: str
    pcb_name: str
    n_cast: int
    n_closed: int
    wells: list[WellSummary]
    param_keys: list[str]
    headers: dict[str, str]
    z_max_ohm: float | None = None
    z_max_reason: str = ""
    notes: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    #: A rendered key read from any of several params keys (Q7: one thickness column).
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)


#: Q7: a multi-source read carries the hand wells' ``target_thickness_um`` and the
#: rig wells' ``thickness_um``; the summary renders them as ONE column.
THICKNESS_KEYS = ("target_thickness_um", "thickness_um")
THICKNESS_LEVEL_KEY, THICKNESS_LEVEL_HEADER = "thickness_level_um", "Thickness level (µm)"


def classify_run(mode: str, n_doe: int, n_observed: int, n_cast: int,
                 objective: str = "sigma", *, cast_only_plan: bool = False) -> str:
    """§7 in order, first match wins: ``forward`` / ``cast_only`` or a refusal class.

    *cast_only_plan* (C3): the run announced a plan with no MEASURE phase, so its
    DOE rows carry no observation by design — a cast table, not ``pre_inception``.
    """
    if mode not in CAMPAIGN_MODES:
        return "not_campaign"
    if objective != "sigma":
        return "not_conductivity"
    if cast_only_plan:
        return "cast_only" if n_cast or n_doe else "nothing_cast"
    if n_doe and not n_observed:
        return "pre_inception"
    if n_doe:
        return "forward"
    return "cast_only" if n_cast else "nothing_cast"


def resolved_objective(events: list[dict]) -> str:
    """The run's ``objective_resolved`` objective (``unknown`` if unnamed); none emitted → σ.

    Every production launch resolves its objective; only a caller-supplied extractor skips
    the event, so a run without one is not refused on objective grounds.
    """
    named = [str(e.get("objective") or "unknown") for e in events
             if e.get("type") == "objective_resolved"]
    return next((o for o in named if o != "sigma"), "sigma")


def _int_field(record: Any, key: str, where: str, default: int | None = None) -> int:
    """``int(record[key])`` (``record.get(key, default)`` with a default), else a read error."""
    try:
        return int(record[key] if default is None else record.get(key, default))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SummaryReadError(f"{where}: {key} is missing or not an integer") from exc


def _observation(text: str | None, doe_id: int) -> dict[str, Any] | None:
    if text is None:
        return None
    try:
        obs = json.loads(text)
    except ValueError as exc:
        raise SummaryReadError(f"doe_parameters {doe_id}: observation_json is not JSON") from exc
    reported = obs.get("reported") if isinstance(obs, dict) else None
    if (not isinstance(obs, dict) or obs.get("kind") not in OBSERVATION_KINDS
            or not (reported is None or isinstance(reported, (int, float)))):
        raise SummaryReadError(f"doe_parameters {doe_id}: malformed observation_json")
    return obs


def _params(text: str | None, doe_id: int) -> dict[str, Any]:
    try:
        params = json.loads(text or "{}")
    except (TypeError, ValueError) as exc:
        raise SummaryReadError(f"doe_parameters {doe_id}: parameters_json is not JSON") from exc
    if not isinstance(params, dict):
        raise SummaryReadError(f"doe_parameters {doe_id}: parameters_json is not an object")
    return params


def _cast_records(events: list[dict], adoption: dict | None) -> dict[tuple[int, int], dict]:
    found = [(f"events.jsonl well_cast event (seq {e.get('seq', '?')})", e)
             for e in events if e.get("type") == "well_cast"]
    found += [(f"adoption.json wells[{i}]", w)
              for i, w in enumerate((adoption or {}).get("wells") or [])]
    return {(_int_field(w, "channel", where), _int_field(w, "iteration", where, default=0)): w
            for where, w in found}


def _event_channels(events: list[dict], kind: str) -> list[tuple[int, dict]]:
    return [(_int_field(e, "channel", f"events.jsonl {kind} event (seq {e.get('seq', '?')})"), e)
            for e in events if e.get("type") == kind and "channel" in e]


def _spectrum(well: WellSummary, rows: list[dict], incomplete: set[int],
              certified_run: bool) -> dict | None:
    """§3.4: the production row for this well (or the last row after an incomplete read)."""
    cands = [r for r in rows if r["channel"] == well.channel]
    if well.sample_uuid:
        cands = [r for r in cands if r["sample_uuid"] == well.sample_uuid]
    if well.channel in incomplete:
        well.notes.append("production read incomplete; the spectrum is the channel's "
                          "last settle round")
        return cands[-1] if cands else None
    prod = [r for r in cands if r["certification"] is not None] if certified_run else cands
    if well.sample_uuid:
        return prod[-1] if prod else None
    if len(prod) > 1:
        well.notes.append(f"{len(prod)} production rows and no sample id: spectrum not chosen")
    return prod[0] if len(prod) == 1 else None


def _attach_spectrum(well: WellSummary, row: dict | None, project_dir: Path,
                     z_max: float | None, conditions: dict[int, dict]) -> None:
    if row is None:
        if well.observation is not None:
            well.notes.append("no production spectrum found")
        return
    well.measurement_id = int(row["measurement_id"])
    well.spectrum_path = row["payload_path"] or row["eis_file_path"] or ""
    well.certification, well.well_verdict = row["certification"], row["well_verdict"]
    well.conditions = conditions.get(well.measurement_id)
    z = sources.read_abs_z(project_dir, row)
    if z is None:
        well.notes.append(f"spectrum unreadable ({well.spectrum_path})")
        return
    finite = np.isfinite(z)
    well.n_points, well.n_nonfinite = int(z.size), int((~finite).sum())
    well.max_abs_z = float(z[finite].max()) if finite.any() else None
    if z_max is not None:
        well.n_above = int((z[finite] > z_max).sum())


def _not_measured_note(well: WellSummary, doe: dict | None, failures: dict[int, str]) -> None:
    if doe is None:
        well.notes.append("cast, never closed (no DOE row)")
    elif doe.get("outcome") == OUTCOME_CAST_ONLY:
        well.notes.append("cast only: the plan has no MEASURE phase, so this run does "
                          "not read it")
    elif well.channel in failures:
        well.notes.append(f"not measured: well extraction failed ({failures[well.channel]})")
    elif doe["failure_reason"]:
        well.notes.append(f"not measured: {doe['failure_reason']}")
    elif doe["observation_json"] is None:
        well.notes.append(f"no observation record on doe_parameters {doe['doe_id']} "
                          "(a failed record logs doe_observation_record_failed)")
    else:
        well.notes.append(f"nothing stateable (regime {well.observation.get('regime') or '?'})")


def _unique_cast_for_channel(key: tuple[int, int], cast: dict[tuple[int, int], dict],
                             by_channel: dict[int, list[dict]]) -> dict | None:
    """A closed row's cast record: exact (channel, iteration), else the channel's only one."""
    if key in cast:
        return cast[key]
    recs = by_channel.get(key[0], [])
    return recs[0] if len(recs) == 1 else None


def _build_wells(doe_rows: list[dict], cast: dict[tuple[int, int], dict],
                 events: list[dict]) -> list[WellSummary]:
    failures = {ch: str(e.get("error", ""))
                for ch, e in _event_channels(events, "well_extraction_failed")}
    by_channel: dict[int, list[dict]] = {}
    for (channel, _it), rec in cast.items():
        by_channel.setdefault(channel, []).append(rec)
    wells, closed = [], set()
    for doe in doe_rows:
        where = f"doe_parameters {doe['doe_id']}"
        key = (_int_field(doe, "channel", where), _int_field(doe, "iteration", where))
        closed.add(key)
        rec = _unique_cast_for_channel(key, cast, by_channel)
        wells.append((WellSummary(
            well=str(key[0]) if key[0] else f"trial {key[1]}", channel=key[0],
            iteration=key[1], sample_uuid=(rec or {}).get("sample_uuid"),
            params=_params(doe["parameters_json"], doe["doe_id"]),
            observation=_observation(doe["observation_json"], doe["doe_id"]),
            method=str((rec or {}).get("method") or "")), doe))
    for key, rec in cast.items():
        if key not in closed:
            wells.append((WellSummary(well=str(key[0]), channel=key[0], iteration=key[1],
                                      sample_uuid=rec.get("sample_uuid"),
                                      params=dict(rec.get("params") or {}),
                                      method=str(rec.get("method") or "")), None))
    for well, doe in wells:
        if well.channel == 0:
            well.notes.append("pointwise objective, not assigned to a channel")
        if well.observation is None or well.kind is None:
            _not_measured_note(well, doe, failures)
    return sorted((w for w, _ in wells), key=lambda w: (w.channel == 0, w.channel, w.iteration))


def _columns(wells: list[WellSummary], axes: list[dict] | None,
             catalog: Any) -> tuple[list[str], dict[str, str], list[str], dict]:
    seen = [k for w in wells for k in w.params]
    by_name = {a["name"]: a for a in axes or []}
    keys = [a["name"] for a in axes or [] if a["name"] in seen]
    keys += [k for k in dict.fromkeys(seen) if k not in keys]
    headers = {k: composition_header(k, by_name.get(k), catalog) for k in keys}
    pinned = [f"Pinned: {composition_header(a['name'], a, catalog)} = {float(a['low']):g}"
              for a in axes or [] if float(a["high"]) <= float(a["low"])]
    aliases: dict[str, tuple[str, ...]] = {}
    if all(k in keys for k in THICKNESS_KEYS):            # Q7: both sources' keys
        at = min(keys.index(k) for k in THICKNESS_KEYS)
        keys = [k for k in keys if k not in THICKNESS_KEYS]
        keys.insert(at, THICKNESS_LEVEL_KEY)
        headers[THICKNESS_LEVEL_KEY] = THICKNESS_LEVEL_HEADER
        aliases[THICKNESS_LEVEL_KEY] = THICKNESS_KEYS
    return keys, headers, pinned, aliases


def _source_list(run_id: str, run_dir: Path, wells: list[WellSummary]) -> list[str]:
    out = [f"DataStore (read-only): experiments, doe_parameters, measurements, conditions "
           f"for run {run_id}"]
    out += [f"`runs/{run_id}/{name}`" for name in ("events.jsonl", "adoption.json",
            "settle.json", "config_snapshot.toml") if (run_dir / name).is_file()]
    return out + [f"spectrum: `{w.spectrum_path}`" for w in wells if w.spectrum_path]


def _settle_excluded(settle: list[dict]) -> dict[int, str]:
    """Each well's word for being kept out of the settle decision, later phases winning.

    A well the erratic rule set aside (F6 S5) was judged, not excluded, but it did
    not decide the verdict either, and its production read can still be certified
    ``settled``; the note that says so is the reader's only cue.
    """
    out: dict[int, str] = {}
    for s in settle:
        out.update({int(ch): str(why) for ch, why in (s.get("excluded") or {}).items()})
        out.update({int(ch): WELL_ERRATIC for ch in s.get("set_aside") or []})
    return out


def _apply_reread(wells: list[WellSummary], adoption: dict | None) -> None:
    """A re-read's Read and Pool cells and each altered well's note (spec sec. 3.5-3.6).

    A no-op unless ``adoption.json`` carries ``reread``, so every other summary is
    unchanged. Pool is filled only when some well is altered.
    """
    if not adoption or not adoption.get("reread"):
        return
    records = {_int_field(w, "channel", f"adoption.json wells[{i}]"): w
               for i, w in enumerate(adoption.get("wells") or [])}
    any_altered = any(r.get("altered") for r in records.values())
    for well in wells:
        record = records.get(well.channel)
        if record is None:
            continue
        well.read = read_label(record)
        if any_altered:
            well.pool = "no — altered" if record.get("altered") else "yes"
        if record.get("altered"):
            well.notes.append(altered_note(record["altered"]))


def collect_run_summary(conn: sqlite3.Connection, project_dir: Path | str, run_id: str, *,
                        catalog: Any = None, catalog_source: str | None = None) -> RunSummary:
    """Everything the summary states, read from the store and the run directory."""
    project_dir = Path(project_dir)
    exp = conn.execute("SELECT workflow_mode, status, finished_at, pcb_name FROM experiments "
                       "WHERE run_id = ?", (run_id,)).fetchone()
    if exp is None:
        raise UnknownRunError(f"no run {run_id!r} in the store")
    run_dir = project_dir / "runs" / run_id
    events = sources.read_events(run_dir)
    adoption = sources.read_json_file(run_dir / "adoption.json")
    if adoption is not None and not isinstance(adoption, dict):
        raise SummaryReadError(f"runs/{run_id}/adoption.json is not a JSON object")
    doe_rows, rows, conditions = sources.load_rows(conn, run_id)
    cast, objective = _cast_records(events, adoption), resolved_objective(events)
    run_class = classify_run(exp["workflow_mode"], len(doe_rows),
                             sum(d["observation_json"] is not None for d in doe_rows), len(cast),
                             objective, cast_only_plan=any(
                                 e.get("type") == CAST_ONLY_PLAN_EVENT for e in events))
    if run_class in REFUSALS:
        raise SummaryRefused(run_class, REFUSALS[run_class].format(
            mode=exp["workflow_mode"], objective=objective))
    if catalog is None:
        from softae.config import loader
        from softae.core.formulation import ChemicalCatalog

        path = loader.data_root() / "chemicals.csv"
        catalog, catalog_source = ChemicalCatalog.load_csv(path), str(path)
    wells = _build_wells(doe_rows, cast, events)
    _apply_reread(wells, adoption)
    z_max, z_reason = sources.read_z_max(run_dir)
    incomplete = {ch for ch, _e in _event_channels(events, "production_read_incomplete")}
    certified_run = any(r["certification"] is not None for r in rows)
    settle = [s for s in (sources.read_json_file(run_dir / "settle.json") or [])
              if isinstance(s, dict)]
    excluded = _settle_excluded(settle)
    for well in wells:
        well.settle_excluded = excluded.get(well.channel, "")
        if well.channel:
            _attach_spectrum(well, _spectrum(well, rows, incomplete, certified_run),
                             project_dir, z_max, conditions)
    keys, headers, pinned, aliases = _columns(
        wells, sources.read_axes(project_dir, run_dir, adoption), catalog)
    boards = sorted({str(r["board"]) for r in cast.values() if r.get("board") is not None})
    if adoption and adoption.get("board_id") is not None:
        boards = [str(adoption["board_id"])]
    notes = pinned + run_notes(wells, settle, adoption)
    notes.append(f"Labels from the chemical catalog at {catalog_source or '(injected)'}.")
    return RunSummary(
        run_id=run_id, mode=exp["workflow_mode"], status=exp["status"],
        finished_at=exp["finished_at"], board=", ".join(boards), pcb_name=exp["pcb_name"] or "",
        n_cast=max(len(cast), len(doe_rows)), n_closed=len(doe_rows), wells=wells,
        param_keys=keys, headers=headers, z_max_ohm=z_max, z_max_reason=z_reason, notes=notes,
        sources=_source_list(run_id, run_dir, wells), aliases=aliases)


def write_run_summary(out_dir: Path | str, markdown: str, csv_text: str) -> list[Path]:
    """Write the pair together or not at all; never replace an existing file."""
    out_dir = Path(out_dir)
    targets = [out_dir / MD_NAME, out_dir / CSV_NAME]
    existing = [p for p in targets if p.exists()]
    if existing:
        raise SummaryExists(existing)
    tmps = [t.with_name(t.name + ".tmp") for t in targets]
    stale = [t for t in tmps if t.exists()]
    if stale:                                      # a hard crash's leftovers: not ours to delete
        raise SummaryExists(stale, STALE_TMP)
    made: list[Path] = []                          # only what this call created is removed
    try:
        for tmp, text in zip(tmps, (markdown, csv_text)):
            with open(tmp, "x", encoding="utf-8", newline="") as fh:   # "x": never clobber
                made.append(tmp)
                fh.write(text)
        for tmp, target in zip(list(made), targets):
            if target.exists():                    # Path.rename replaces on POSIX
                raise SummaryExists([target])
            tmp.rename(target)                     # Windows: FileExistsError, never os.replace
            made[made.index(tmp)] = target
    except BaseException:
        for path in made:
            path.unlink(missing_ok=True)
        raise
    return targets


def render_pair(summary: RunSummary, origin: str) -> tuple[str, str]:
    from softae import __version__

    return (render_markdown(summary, origin=origin, version=__version__,
                            generated_at=datetime.now(timezone.utc)), render_csv(summary))


def write_run_summary_safely(project_dir: Any, run_id: str | None) -> list[Path] | None:
    """The finish hook: write the pair into the run directory. Never raises ``Exception``."""
    if run_id is None or not isinstance(project_dir, (str, Path)):
        logger.info("run_summary_skipped", run_id=run_id, reason="no run id or project dir")
        return None
    try:
        conn = connect_ro(store_path(project_dir))
        try:
            summary = collect_run_summary(conn, project_dir, run_id)
        finally:
            conn.close()
        md, csv_text = render_pair(summary, "hook")
        paths = write_run_summary(Path(project_dir) / "runs" / run_id, md, csv_text)
    except (SummaryRefused, SummaryExists) as exc:
        logger.info("run_summary_skipped", run_id=run_id, reason=str(exc))
        return None
    except Exception:
        logger.warning("run_summary_failed", run_id=run_id, exc_info=True)
        return None
    logger.info("run_summary_written", run_id=run_id, paths=[str(p) for p in paths])
    return paths
