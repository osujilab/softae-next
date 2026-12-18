"""A re-read: wells of finished reads, read again under the SAME sample ids in a NEW run.

``docs/SubAgent docs/reread_joint_read_spec.md`` §3.1-3.3 (lane R1). A re-read is
asked for by name: :class:`Reread` lists the finished ``campaign_adopt`` reads whose
wells are read again. Each named read's ``adoption.json`` gives the runs it adopted
from; each becomes a ``reread`` source planned against its own spec
(:func:`~softae.core.campaign_adopt_sources.source_spec`). Admission is scoped
(:func:`admitted_ids`): an id passes only when every spectrum it carries is from a
named read, so any other run's spectrum still refuses.

Every well gets its anneal history (:func:`anneal_history`): the hold records of
every campaign source of the plan whose ramp began after the well's cast ended,
read from each source's own ``events.jsonl``, never from a prior ``adoption.json``.
A stage history set between runs (a GUI setpoint) is not recorded by any run, so
the history is "anneals recorded by runs", not all thermal history.

Read-only, like the plan it feeds; imported lazily by
:mod:`softae.core.campaign_adopt_sources` and :mod:`softae.core.campaign_adopt_plan`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from softae.core.campaign_adopt_plan import (
    ADOPT_MODE,
    AdoptedWell,
    AnnealRecord,
    _aware,
    _unfinished_adoptions,
    spectra_runs,
)
from softae.core.campaign_adopt_sources import (
    EXTRA_MODE,
    ROLE_EXTRA,
    ROLE_REREAD,
    SourcePlan,
    _objective_kind,
    _run_row,
    plan_source,
    source_spec,
)

#: The modes a re-read source may have: the casts a first read adopts.
REREAD_MODES = ("campaign_handcast", EXTRA_MODE)


@dataclass(frozen=True)
class Reread:
    """``[handcast.reread]``: the finished reads whose wells are read again.

    *altered* maps an electrode to the operator's statement of a physical change to
    its film (``at``, ``note``, ``evidence_measurement_ids``): the well is read, and
    marked not poolable. ``prior_measurement_ids`` is filled by planning (sample id
    -> the ids of its spectra under the named reads); callers leave it empty.
    """

    reads: tuple[str, ...]
    reason: str = ""
    altered: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)
    prior_measurement_ids: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {"reads": list(self.reads), "reason": self.reason}

    def well_record(self, well: AdoptedWell) -> dict[str, Any]:
        """The per-well keys a re-read adds to ``adoption.json``."""
        return {"reread_of": list(well.reread_of),
                "prior_measurement_ids": list(self.prior_measurement_ids.get(
                    well.sample_uuid, ())),
                "anneals": [dict(a) for a in well.anneals],
                "altered": None if well.altered is None else dict(well.altered),
                "poolable": well.altered is None}


@dataclass(frozen=True)
class PriorRead:
    """One named read: the runs it adopted from and the wells it read."""

    run_id: str
    sources: tuple[str, ...]
    wells: tuple[dict[str, Any], ...]

    @property
    def uuids(self) -> set[str]:
        return {w.get("sample_uuid") for w in self.wells} - {None}


# ── the named reads ──────────────────────────────────────────────────────────

def _prior_read(data_store: Any, row: dict | None, run_id: str, unfinished: set[str],
                board_id: int | None) -> tuple[PriorRead | None, str | None]:
    from softae.core.campaign_adopt import ADOPTION_SIDECAR

    if row is None:
        return None, f"re-read names {run_id!r}, which is unknown to this store"
    if row.get("workflow_mode") != ADOPT_MODE:
        return None, (f"re-read names {run_id}, a {row.get('workflow_mode')!r} run, not a "
                      f"read ({ADOPT_MODE!r})")
    if run_id in unfinished:
        return None, (f"re-read names {run_id}, which ended {row.get('status')!r}: only a "
                      "finished read ('done') is read again")
    path = data_store.run_dir(run_id) / ADOPTION_SIDECAR
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"re-read names {run_id}, whose {ADOPTION_SIDECAR} cannot be read: {exc}"
    if not isinstance(record, dict) or record.get("board_id") != board_id:
        board = record.get("board_id") if isinstance(record, dict) else None
        return None, (f"re-read names {run_id}, a read of board {board}, not of board "
                      f"{board_id} (the board on the rig)")
    sources = tuple(s.get("run_id") for s in record.get("sources") or ()) \
        or (record.get("adopted_from"),)
    return PriorRead(run_id, tuple(s for s in sources if s),
                     tuple(record.get("wells") or ())), None


def expand_reads(data_store: Any, reads: Sequence[str], *, board_id: int | None
                 ) -> tuple[tuple[PriorRead, ...], list[str]]:
    """``(the named reads, refusals)``: each a finished ``campaign_adopt`` read of *board_id*."""
    if not reads:
        return (), ["the re-read names no read: a re-read is asked for by name"]
    rows = {r["run_id"]: r for r in data_store.query_runs()}
    unfinished = _unfinished_adoptions(data_store)
    priors, refusals = [], []
    for run_id in dict.fromkeys(reads):
        prior, why = _prior_read(data_store, rows.get(run_id), run_id, unfinished, board_id)
        if prior is None:
            refusals.append(str(why))
        else:
            priors.append(prior)
    return tuple(priors), refusals


def recast_refusals(data_store: Any, priors: Sequence[PriorRead],
                    board_id: int | None) -> list[str]:
    """A named read's well whose occupancy no longer holds the sample it read."""
    if board_id is None:
        return []
    held = {int(r["electrode"]): r.get("sample_uuid")
            for r in data_store.electrode_occupancy_rows(board_id)}
    out = []
    for prior in priors:
        for well in prior.wells:
            ch, uuid = int(well["channel"]), well.get("sample_uuid")
            if held.get(ch) != uuid:
                out.append(f"ch{ch}: read {prior.run_id} read sample {uuid}, but board "
                           f"{board_id} now holds {held.get(ch) or 'no sample'} there: the "
                           "well was recast or released since, and a re-read reads the "
                           "same cast")
    return out


def plan_reread_source(spec: Any, data_store: Any, run_id: str
                       ) -> tuple[SourcePlan | None, list[str]]:
    """One re-read source, checked against its OWN spec; *spec* is run B's (objective)."""
    row = _run_row(data_store, run_id)
    if not row:
        return None, [f"re-read source {run_id} is unknown to this store"]
    mode = row.get("workflow_mode")
    if mode not in REREAD_MODES:
        return None, [f"re-read source {run_id} is a {mode!r} run, not a cast "
                      f"{list(REREAD_MODES)}"]
    own, why = source_spec(data_store, run_id)
    if own is None:
        return None, [str(why)]
    plan = plan_source(own, data_store, run_id, role=ROLE_REREAD)
    refusals = list(plan.refusals)
    ours, theirs = _objective_kind(spec), _objective_kind(own)
    if ours != theirs:
        refusals.append(f"re-read source {run_id} resolves its objective to {theirs!r}, run "
                        f"B's spec to {ours!r}: one read scores one objective")
    return plan, refusals


def plan_rereads(spec: Any, data_store: Any, reread: Reread, *, primary: SourcePlan,
                 cure: SourcePlan) -> tuple[list[SourcePlan], tuple[PriorRead, ...], list[str]]:
    """``(re-read source plans, the named reads, refusals)``.

    A named read's source that is already the primary or the cure (a board read
    once with its current cure) is not planned twice.
    """
    board = primary.source.board_id
    priors, refusals = expand_reads(data_store, reread.reads, board_id=board)
    refusals += recast_refusals(data_store, priors, board)
    taken = {primary.source.run_id, cure.source.run_id}
    plans = []
    for run_id in dict.fromkeys(r for p in priors for r in p.sources):
        if run_id in taken:
            continue
        plan, why = plan_reread_source(spec, data_store, run_id)
        refusals += why
        if plan is not None:
            plans.append(plan)
    return plans, priors, refusals


def admitted_ids(data_store: Any, sample_uuids: set[str], reads: Sequence[str]) -> set[str]:
    """The measured ids whose every spectrum (unfinished adoptions aside) is from *reads*."""
    named = set(reads)
    return {uuid for uuid, runs in spectra_runs(data_store, set(sample_uuids) - {None}).items()
            if runs <= named}


# ── anneal history ───────────────────────────────────────────────────────────

def _held_s(started: Any, ended: Any) -> float | None:
    t0, t1 = _aware(started), _aware(ended)
    return None if t0 is None or t1 is None else (t1 - t0).total_seconds()


def campaign_anneals(run_id: str, events: Sequence[dict]) -> list[dict[str, Any]]:
    """Every anneal *run_id*'s transcript records, in order; ``ramp_started`` is kept
    for :func:`anneal_history`'s filter and dropped from its output."""
    out: list[dict[str, Any]] = []
    for e in events:
        kind = e.get("type")
        opens = kind == "anneal_started" or (
            kind == "anneal_hold_started" and (not out or out[-1]["hold_started"]))
        if opens:
            out.append({"run": run_id, "target_C": e.get("target_C"), "held_s": None,
                        "hold_started": None, "hold_ended": None, "ramp_started": e.get("ts")})
        if not out:
            continue
        if kind == "anneal_hold_started":
            out[-1].update(hold_started=e.get("ts"),
                           target_C=e.get("target_C", out[-1]["target_C"]))
        elif kind == "anneal_hold_ended":
            out[-1]["hold_ended"] = e.get("ts")
            if e.get("aborted"):
                out[-1]["aborted"] = True
    for a in out:
        a["held_s"] = _held_s(a["hold_started"], a["hold_ended"])
    return out


def _cure_anneals(cure: SourcePlan, record: AnnealRecord | None) -> list[dict[str, Any]]:
    """The cure's anneals, its last hold ended as the plan's record says (the flag)."""
    entries = campaign_anneals(cure.source.run_id, cure.events)
    if entries and record is not None and entries[-1]["hold_ended"] is None:
        end = record.operator_ended_at or record.recorded_ended_at
        entries[-1].update(hold_ended=end, held_s=record.actual_hold_s)
    return entries


def anneal_history(anneals: Sequence[Mapping[str, Any]], cast_ended_at: str | None
                   ) -> tuple[dict[str, Any], ...]:
    """The anneals whose ramp began at or after *cast_ended_at*, in time order.

    "At" as ``cure_record`` reads it (only a cast ending AFTER the ramp refuses): a
    campaign's last ``well_cast`` and its ``anneal_started`` can share one clock tick.
    An unknown cast end or ramp time keeps the anneal: it cannot be ruled out.
    """
    cast = _aware(cast_ended_at)

    def _ramp(a: Mapping[str, Any]) -> Any:
        return _aware(a.get("ramp_started")) or _aware(a.get("hold_started"))

    kept = [a for a in anneals if cast is None or _ramp(a) is None or _ramp(a) >= cast]
    kept.sort(key=lambda a: (_ramp(a) is None, _ramp(a).timestamp() if _ramp(a) else 0.0))
    return tuple({k: v for k, v in a.items() if k != "ramp_started"} for a in kept)


def thermal_history_json(well: AdoptedWell) -> str:
    """``measurements.thermal_history`` for a row of *well*: compact JSON (§3.1)."""
    return json.dumps({"cast_ended": well.cast_ended_at, "anneals": list(well.anneals)},
                      separators=(",", ":"), default=str)


def _prior_ids(data_store: Any, uuids: set[str], reads: Sequence[str]
               ) -> dict[str, tuple[int, ...]]:
    named, out = set(reads), {}
    for m in data_store.query_measurements():
        if m.get("run_id") in named and m.get("sample_uuid") in uuids:
            out.setdefault(m["sample_uuid"], []).append(int(m["measurement_id"]))
    return {uuid: tuple(sorted(ids)) for uuid, ids in out.items()}


def annotate_wells(data_store: Any, wells: Sequence[AdoptedWell], reread: Reread, *,
                   priors: Sequence[PriorRead], plans: Sequence[SourcePlan],
                   anneal: AnnealRecord | None
                   ) -> tuple[tuple[AdoptedWell, ...], Reread, list[str]]:
    """``(wells with reread_of / anneals / altered, the planned Reread, refusals)``.

    A re-read well's history must hold the cure: the cure's record is the plan's for
    every well, so a well cast after the cure's ramp began was not cured by it.
    """
    entries: list[dict[str, Any]] = []
    cure_last = None
    for plan in plans:
        if plan.source.role == ROLE_EXTRA:
            mine = _cure_anneals(plan, anneal)
            cure_last = mine[-1] if mine else None
            entries += mine
        elif plan.source.mode == EXTRA_MODE:
            entries += campaign_anneals(plan.source.run_id, plan.events)
    reread_runs = {p.source.run_id for p in plans if p.source.role == ROLE_REREAD}
    refusals, out = [], []
    for w in wells:
        history = anneal_history(entries, w.cast_ended_at)
        if cure_last is not None and w.source_run_id in reread_runs and \
                anneal_history([cure_last], w.cast_ended_at) == ():
            refusals.append(f"ch{w.channel}: cast ended {w.cast_ended_at}, after the cure "
                            f"{cure_last['run']}'s ramp began {cure_last['ramp_started']}: "
                            "the cure did not cover it")
        out.append(replace(w, reread_of=tuple(p.run_id for p in priors
                                              if w.sample_uuid in p.uuids),
                           anneals=history, altered=_altered(reread, w.channel)))
    stray = sorted(set(reread.altered) - {w.channel for w in wells})
    if stray:
        refusals.append(f"altered well(s) {stray} are not read by this plan")
    planned = replace(reread, prior_measurement_ids=_prior_ids(
        data_store, {w.sample_uuid for w in wells}, reread.reads))
    return tuple(out), planned, refusals


def _altered(reread: Reread, channel: int) -> dict[str, Any] | None:
    found = reread.altered.get(channel)
    return None if found is None else dict(found)


def describe_reread(plan: Any) -> list[str]:
    """The page's RE-READ block, printed above every refusal."""
    r = plan.reread
    again = [w.channel for w in plan.wells if w.reread_of]
    lines = [f"RE-READ: wells {again} from {list(r.reads)}"
             + (f"; reason: {r.reason}" if r.reason else "")]
    groups: dict[tuple[str, ...], list[int]] = {}
    for w in plan.wells:
        groups.setdefault(tuple(a["run"] for a in w.anneals), []).append(w.channel)
    for runs, channels in groups.items():
        lines.append(f"   anneals recorded by runs, wells {channels}: "
                     f"{' then '.join(runs) or 'none'}")
    for w in plan.wells:
        if w.altered is not None:
            lines.append(f"   ALTERED ch{w.channel} at {w.altered.get('at', '?')}: "
                         f"{w.altered.get('note', '')} (read; not poolable)")
    return lines
