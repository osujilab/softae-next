"""Multi-source adoption: one settle and one read over wells from more than one run.

``docs/SubAgent docs/handcast_single_read_spec.md`` §2.2 (S1-S7). The primary source is
run A (the hand-cast registration); the extra source is a cast-only campaign run
(C1) on the same board. Each source is planned against its OWN spec — the primary
against run B's (the sheet's ``[spec]``), an extra against the spec its own
``provenance.json`` recorded — so each well keeps its own params, sample id and
thickness run. Conditions, settle, production read and objective are run B's.

The anneal record for every well is the campaign run's own ``anneal_hold_started``
/ ``anneal_hold_ended`` (source ``run-record``), refused when absent, aborted, or
ended without a reported end; a hand cast that ended after the campaign's ramp
began is refused (those wells were not on the board for the whole cure).

A re-read (``reread_joint_read_spec.md`` §3.3) adds any number of ``reread``
sources — the runs whose wells the named reads adopted, hand-cast or rig — beside
the one cure; the merge checks every pair (:mod:`softae.core.campaign_adopt_reread`).

Read-only, like :mod:`softae.core.campaign_adopt_plan`, which imports this module
lazily inside :func:`~softae.core.campaign_adopt_plan.plan_adoption`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from softae.core.autonomous_wiring import make_thickness_lookup
from softae.core.campaign_adopt_plan import (
    HANDCAST_ANNEAL_EVENT,
    AdoptedWell,
    AnnealRecord,
    _anneal_record,
    _aware,
    _last_event,
    _locate_board,
    _well_from_rows,
    already_measured_refusal,
)
from softae.core.campaign_events import events_path, read_events

#: ``extra`` is the campaign cure (the stored word predates re-reads and is kept);
#: ``reread`` is a run whose wells a named, finished read adopted before.
ROLE_PRIMARY, ROLE_EXTRA, ROLE_REREAD = "primary", "extra", "reread"
METHOD_HAND, METHOD_RIG = "hand", "rig"
#: ``experiments.workflow_mode`` → the method a well of that run was cast by.
_METHOD_BY_MODE = {"campaign_handcast": METHOD_HAND, "autonomous": METHOD_RIG}
#: The only mode an extra source may have: a campaign cast on the rig (S3).
EXTRA_MODE = "autonomous"
PROVENANCE = "provenance.json"


@dataclass(frozen=True)
class AdoptionSource:
    """One run whose cast wells this adoption reads."""

    run_id: str
    mode: str
    campaign: str
    board_id: int | None
    channels: tuple[int, ...]
    spec_name: str
    anneal: AnnealRecord | None = None
    role: str = ROLE_PRIMARY
    #: The campaign's ``anneal_started`` (the ramp), for the hand-cast-order check.
    anneal_started_at: str | None = None

    @property
    def method(self) -> str:
        return _METHOD_BY_MODE.get(self.mode, "")

    def as_record(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "role": self.role, "mode": self.mode,
                "method": self.method, "campaign": self.campaign,
                "board_id": self.board_id, "channels": list(self.channels),
                "spec_name": self.spec_name, "anneal_started_at": self.anneal_started_at,
                "anneal": None if self.anneal is None else self.anneal.as_event(self.run_id)}


@dataclass(frozen=True)
class SourcePlan:
    """S1: one source checked against its own spec. Refusals are not raised."""

    source: AdoptionSource
    spec: Any
    wells: tuple[AdoptedWell, ...]
    events: list[dict]
    run_dir: Path
    occupancy_uuids: set[str]
    refusals: list[str] = field(default_factory=list)


def _run_row(data_store: Any, run_id: str) -> dict:
    return next((r for r in data_store.query_runs() if r["run_id"] == run_id), {})


def plan_source(spec: Any, data_store: Any, run_id: str, *,
                role: str = ROLE_PRIMARY) -> SourcePlan:
    """S1: *run_id*'s wells, checked against *spec* (that source's own). Writes nothing.

    Campaign membership, board, no spectra, the transcript, and per well the
    formulation, thickness, ``suggestion``/``well_cast`` agreement and parameter
    space — the per-run body ``plan_adoption`` had before it took extra sources.
    """
    refusals: list[str] = []
    if run_id not in {r["run_id"] for r in data_store.query_runs(campaign=spec.name)}:
        refusals.append(f"run {run_id} was not a run of campaign '{spec.name}'")
    board, occupancy, board_refusals = _locate_board(data_store, run_id)
    refusals += board_refusals
    if data_store.query_measurements(run_id=run_id):
        refusals.append(f"run {run_id} already has recorded spectra")

    run_dir = data_store.run_dir(run_id)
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

    formulations = data_store.query_formulations(run_id=run_id)
    thickness_for = make_thickness_lookup(data_store, run_id)      # A8: this run's own
    space = set((spec.parameter_space or {}).keys())
    wells: list[AdoptedWell] = []
    for occ in occupancy:
        well, why = _well_from_rows(occ, formulations, suggestions, well_casts,
                                    thickness_for, space)
        refusals += why
        if well is not None:
            wells.append(well)
    row = _run_row(data_store, run_id)
    source = AdoptionSource(
        run_id=run_id, mode=str(row.get("workflow_mode") or ""),
        campaign=str(row.get("campaign") or ""), board_id=board,
        channels=tuple(w.channel for w in wells), spec_name=spec.name, role=role)
    return SourcePlan(source=source, spec=spec, wells=tuple(wells), events=events,
                      run_dir=run_dir, refusals=refusals,
                      occupancy_uuids={o.get("sample_uuid") for o in occupancy} - {None})


def source_spec(data_store: Any, run_id: str) -> tuple[Any, str | None]:
    """``(spec, None)`` from the run's own ``provenance.json`` — or, for a hand-cast
    registration, which has none, the ``[spec]`` of its sheet copy
    ``handcast_source.toml`` — else ``(None, refusal)``."""
    from softae.core.campaign_handcast import HANDCAST_SOURCE
    from softae.core.campaign_spec_io import spec_from_dict

    path = data_store.run_dir(run_id) / PROVENANCE
    sheet = data_store.run_dir(run_id) / HANDCAST_SOURCE
    if not path.exists() and sheet.exists():
        return _sheet_spec(sheet, run_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))["spec"]
        return spec_from_dict(data, source=f"{path} [spec]"), None
    except FileNotFoundError:
        return None, f"run {run_id} has no {PROVENANCE}, so its own spec cannot be read"
    except Exception as exc:  # noqa: BLE001 - any unloadable spec is a refusal, named
        return None, (f"run {run_id}'s {PROVENANCE} spec cannot be loaded: "
                      f"{type(exc).__name__}: {exc}")


def _sheet_spec(path: Path, run_id: str) -> tuple[Any, str | None]:
    """The ``[spec]`` of a hand run's byte copy of its sheet, parsed as ``load_sheet`` does."""
    import tomllib

    from softae.core.campaign_spec_io import spec_from_dict

    try:
        data = tomllib.loads(path.read_bytes().decode("utf-8"))
        return spec_from_dict(data["spec"], source=f"{path} [spec]"), None
    except Exception as exc:  # noqa: BLE001 - any unloadable spec is a refusal, named
        return None, (f"run {run_id}'s {path.name} spec cannot be loaded: "
                      f"{type(exc).__name__}: {exc}")


def _objective_kind(spec: Any) -> str | None:
    from softae.core.autonomous_wiring import resolve_direction

    try:
        return resolve_direction(spec)[1]
    except Exception:  # noqa: BLE001 - an unresolvable objective is compared as None
        return None


def plan_extra(spec: Any, data_store: Any, run_id: str
               ) -> tuple[SourcePlan | None, list[str], bool]:
    """S1-S3 for one extra source: ``(plan or None, refusals, run unknown)``.

    *spec* is run B's: the extra source must resolve to the same objective kind.
    """
    if data_store.run_outcome(run_id) is None:
        return None, [f"--with-run {run_id!r} is unknown to this store"], True
    mode = _run_row(data_store, run_id).get("workflow_mode")
    if mode != EXTRA_MODE:
        return None, [f"extra source {run_id} is a {mode!r} run, not a campaign cast on "
                      f"the rig ({EXTRA_MODE!r})"], False
    extra_spec, why = source_spec(data_store, run_id)
    if extra_spec is None:
        return None, [str(why)], False
    plan = plan_source(extra_spec, data_store, run_id, role=ROLE_EXTRA)
    refusals = list(plan.refusals)
    ours, theirs = _objective_kind(spec), _objective_kind(extra_spec)
    if ours != theirs:
        refusals.append(f"extra source {run_id} resolves its objective to {theirs!r}, run "
                        f"B's spec to {ours!r}: one read scores one objective")
    return plan, refusals, False


def _ts(events: Sequence[dict], kind: str) -> str | None:
    found = _last_event(events, kind)
    return str(found["ts"]) if found.get("ts") else None


def cure_record(extra: SourcePlan, *, hand_cast_ended_at: str | None, sheet_anneal: bool,
                ended_utc: str | None, note: str | None
                ) -> tuple[AnnealRecord | None, list[str], list[str]]:
    """S4: the campaign run's own anneal, for every well. ``(record, refusals, warnings)``."""
    events = extra.events
    run = extra.source.run_id
    refusals: list[str] = []
    warnings: list[str] = []
    if sheet_anneal:
        refusals.append("the sheet states its own anneal ([handcast.anneal]) and a campaign "
                        "cure is named too: one cure, stated once ([handcast.cure])")
    start = _last_event(events, "anneal_hold_started")
    end = _last_event(events, "anneal_hold_ended") if start else {}
    if not start:
        refusals.append(f"campaign run {run} recorded no `anneal_hold_started`: its wells "
                        "and the hand wells were not cured by it")
    elif end.get("aborted"):
        refusals.append(f"campaign run {run}'s anneal hold was aborted "
                        f"(held {end.get('held_s')} s)")
    elif not end and not ended_utc:
        refusals.append(f"campaign run {run} recorded no `anneal_hold_ended`; give the "
                        "end with --anneal-ended-utc (the park time) if the hold ended")
    elif end and ended_utc:
        refusals.append(f"--anneal-ended-utc is for a MISSING hold end; campaign run {run} "
                        "recorded its own `anneal_hold_ended`")
    ramp_at = _ts(events, "anneal_started") or start.get("ts")
    hand_end, ramp = _aware(hand_cast_ended_at), _aware(ramp_at)
    if hand_end is not None and ramp is not None and hand_end > ramp:
        refusals.append(f"the hand cast ended {hand_cast_ended_at}, after campaign run "
                        f"{run}'s anneal ramp began {ramp_at}: those wells were not on the "
                        "board for the whole cure")
    run_started = _aware(_ts(events, "run_started"))
    if hand_end is not None and run_started is not None and hand_end > run_started:
        warnings.append(f"the hand cast ended {hand_cast_ended_at}, after campaign run "
                        f"{run} started; it was on the board before the ramp, so it is read")
    if refusals:
        return None, refusals, warnings
    record, more = _anneal_record(extra.spec, events, extra.run_dir,
                                  ended_utc=ended_utc, note=note)
    return record, more, warnings


def cure_candidates(data_store: Any, campaign: str, board_id: int) -> list[str]:
    """Runs of *campaign* cast on the rig with wells on *board_id*, newest last."""
    on_board = {r.get("run_id") for r in data_store.electrode_occupancy_rows(board_id)}
    return [r["run_id"] for r in data_store.query_runs(campaign=campaign)
            if r.get("workflow_mode") == EXTRA_MODE and r["run_id"] in on_board]


def cure_temperatures(data_store: Any, run_id: str) -> list[float]:
    """The campaign's cure setpoints (provenance anneal + hold events): never a measure T."""
    run_dir = data_store.run_dir(run_id)
    temps: list[Any] = []
    try:
        prov = json.loads((run_dir / PROVENANCE).read_text(encoding="utf-8"))
        temps += [(a.get("effective") or {}).get("target_temp_C")
                  for a in prov.get("anneal") or []]
    except (OSError, ValueError, AttributeError):
        pass
    try:
        temps += [e.get("target_C") for e in read_events(run_dir)[0]
                  if e.get("type") == "anneal_hold_started"]
    except OSError:
        pass
    out = []
    for t in temps:
        try:
            out.append(float(t))
        except (TypeError, ValueError):
            continue
    return out


def _stamped(plan: SourcePlan) -> tuple[AdoptedWell, ...]:
    """Each well with its source run, method and cast window (``well_cast`` event)."""
    casts = {int(e["channel"]): e for e in plan.events
             if e.get("type") == "well_cast" and e.get("channel") is not None}

    def _one(w: AdoptedWell) -> AdoptedWell:
        e = casts.get(w.channel, {})
        return replace(w, source_run_id=plan.source.run_id, method=plan.source.method,
                       cast_started_at=e.get("cast_at") or e.get("ts"),
                       cast_ended_at=e.get("cast_ended_at") or e.get("ts"))
    return tuple(_one(w) for w in plan.wells)


def _pair_refusals(a: SourcePlan, b: SourcePlan) -> list[str]:
    """S3 for one pair: one board, disjoint channels, distinct sample ids."""
    out = []
    if a.source.board_id != b.source.board_id:
        out.append(f"sources on different boards: {a.source.run_id} on "
                   f"{a.source.board_id}, {b.source.run_id} on {b.source.board_id}")
    clash = sorted(set(a.source.channels) & set(b.source.channels))
    if clash:
        out.append(f"channel(s) {clash} are cast by both {a.source.run_id} and "
                   f"{b.source.run_id}")
    dup = sorted(a.occupancy_uuids & b.occupancy_uuids)
    if dup:
        out.append(f"sample id(s) {dup} belong to both sources")
    return out


def _merge_refusals(*plans: SourcePlan) -> list[str]:
    """S3 over every pair of sources, and at most one cure (``reread`` §3.3)."""
    out = [r for i, a in enumerate(plans) for b in plans[i + 1:] for r in _pair_refusals(a, b)]
    cures = [p.source.run_id for p in plans if p.source.role == ROLE_EXTRA]
    if len(cures) > 1:
        out.append(f"more than one cure source {cures}: one read follows one cure, "
                   "and every other source is a re-read")
    return out


def _cure_count_refusal(extra_runs: Sequence[str], reread: Any) -> str:
    if reread is not None and not extra_runs:
        return ("a re-read is read with its campaign cure ([handcast.cure] / --with-run): "
                "exactly one cure source, got none")
    return f"one extra source is supported (the campaign cure); got {list(extra_runs)}"


def merge_extra_sources(spec: Any, data_store: Any, primary: SourcePlan,
                        extra_runs: Sequence[str], *, refusals: list[str],
                        anneal_ended_utc: str | None, anneal_note: str | None,
                        reread: Any = None) -> dict[str, Any]:
    """S1-S6: the ``AdoptionPlan`` fields of a multi-source plan (*refusals* prefixes).

    *reread* (``campaign_adopt_reread.Reread``) adds the named reads' sources, admits
    only the ids those reads measured, and gives every well its anneal history.
    """
    refusals = list(refusals) + list(primary.refusals)
    if len(extra_runs) != 1:
        return dict(board_id=primary.source.board_id, wells=primary.wells,
                    refusals=tuple(refusals + [_cure_count_refusal(extra_runs, reread)]))
    extra, extra_refusals, unknown = plan_extra(spec, data_store, extra_runs[0])
    refusals += extra_refusals
    if extra is None:
        return dict(board_id=primary.source.board_id, wells=primary.wells,
                    refusals=tuple(refusals), run_unknown=unknown)
    rereads: list[SourcePlan] = []
    priors: tuple = ()
    if reread is not None:
        from softae.core.campaign_adopt_reread import plan_rereads
        rereads, priors, more = plan_rereads(spec, data_store, reread,
                                             primary=primary, cure=extra)
        refusals += more
    plans = (primary, extra, *rereads)
    refusals += _merge_refusals(*plans)
    refusals += already_measured_refusal(
        data_store, set().union(*(p.occupancy_uuids for p in plans)),
        admitted=reread.reads if reread is not None else ())
    hand = _stamped(primary)
    ends = [w.cast_ended_at for w in hand if _aware(w.cast_ended_at) is not None]
    anneal, anneal_refusals, warnings = cure_record(
        extra, hand_cast_ended_at=max(ends, key=_aware) if ends else None,
        sheet_anneal=bool(_last_event(primary.events, HANDCAST_ANNEAL_EVENT)),
        ended_utc=anneal_ended_utc, note=anneal_note)
    refusals += anneal_refusals
    sources = (primary.source,
               replace(extra.source, anneal=anneal,
                       anneal_started_at=_ts(extra.events, "anneal_started")),
               *(p.source for p in rereads))
    wells = tuple(sorted(hand + _stamped(extra) + tuple(w for p in rereads
                                                         for w in _stamped(p)),
                         key=lambda w: w.channel))
    fields = dict(board_id=primary.source.board_id, wells=wells, anneal=anneal,
                  sources=sources, anneal_run_id=extra.source.run_id,
                  warnings=tuple(warnings))
    if reread is not None:
        from softae.core.campaign_adopt_reread import annotate_wells
        fields["wells"], fields["reread"], more = annotate_wells(
            data_store, wells, reread, priors=priors, plans=plans, anneal=anneal)
        refusals += more
    return {**fields, "refusals": tuple(refusals)}


def thickness_lookup(plan: Any, factory: Callable[[str], Callable]) -> tuple[Callable, dict]:
    """S5: ``(channel -> thickness, {run id: [channels]})``; each well its own run's.

    *factory* is ``run id -> lookup`` (``make_thickness_lookup`` bound to a store). A
    single-source plan gets the one lookup it always had.
    """
    runs: dict[str, list[int]] = {}
    for ch in plan.channels:
        runs.setdefault(plan.source_of(ch), []).append(ch)
    if len(runs) <= 1:
        return factory(plan.dead_run_id), {plan.dead_run_id: plan.channels}
    lookups = {run: factory(run) for run in runs}
    by_channel = {ch: lookups[run] for run, chs in runs.items() for ch in chs}
    return (lambda channel: by_channel.get(int(channel), _none)(channel)), runs


def _none(_channel: int) -> None:
    """A channel no source cast has no thickness (never an invented one)."""
    return None
