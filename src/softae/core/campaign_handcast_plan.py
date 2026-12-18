"""The read-only half of ``softae-campaign-handcast``: what ``measure`` or ``run`` would do.

``docs/SubAgent docs/handcast_adopt_spec.md`` §3 H1-H4, H9 (rulings 2026-12-14).
:func:`plan_handcast` opens no instrument and writes nothing; ``plan``, ``measure``
and ``run`` call it before anything is asked or touched. On the ``run`` route it
also compiles the anneal steps (:func:`anneal_phase_steps`, a MIRROR of the
campaign engine's), so the page shows exactly what run A will execute. The run
half is :mod:`softae.core.campaign_handcast`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from softae.core.handcast_sheet import (
    ROLE_REFERENCE,
    HandcastSheet,
    HandcastWell,
    resolve_wells,
    validate_sheet,
)

#: ``experiments.workflow_mode`` of run A (the registration run).
HANDCAST_MODE = "campaign_handcast"
#: Run A's event naming the campaign run that cured the board ({campaign, run_id}).
CURED_BY_EVENT = "handcast_cured_by"
ROUTE_MEASURE = "measure"
ROUTE_RUN = "run"
#: ``run <sheet> --campaign <spec>`` (single-read spec §2.4): the campaign casts and
#: cures in-process, so the cure run id does not exist yet when this route is planned.
ROUTE_CHAIN = "chain"
#: The Final-Check sections that fit a hand cast (F15): no stock, no board allocation.
FINAL_CHECK_SECTIONS = ("Sequence", "Environment & calibration")
_NO_ANNEAL = ("no [handcast.anneal] block: the anneal is not stated and run B records "
              "it as unknown")


@dataclass(frozen=True)
class HandcastPlan:
    route: str
    sheet: HandcastSheet
    wells: tuple[HandcastWell, ...]
    labels: dict[str, str]
    board_id: int | None
    settle: Any
    production_measurement: Any
    conditions: Any
    confound: Any
    final_check: Any
    refusals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    objective: str | None = None
    #: Route ``run`` only: the spec's ANNEAL phase, the steps compiled from it, and
    #: the ``[purge] rest_head`` they were compiled under (read once, here).
    anneal_phase: Any = None
    anneal_steps: tuple[Any, ...] = ()
    rest_head: str | None = None
    #: ``--with-run`` (single-read spec §2.3): the cast-only campaign run that cured
    #: the board, planned as run B's extra source BEFORE run A registers anything.
    with_run: str | None = None
    anneal_ended_utc: str | None = None
    extra: Any = None                  # campaign_adopt_sources.SourcePlan | None
    cure_anneal: Any = None            # AnnealRecord | None
    run_unknown: bool = False
    #: ``[handcast.reread]`` (reread spec §3.2): the named reads' sources, each a
    #: ``SourcePlan`` against its own spec, and the wells those reads read before
    #: (spectated in run B's settle, §3.4). Empty without the block.
    rereads: tuple[Any, ...] = ()
    reread_channels: tuple[int, ...] = ()
    #: §11: every well run B reads in one settle role (``settle_roles.ResolvedRoles``),
    #: ``None`` when the resolver refused. *roles_provisional*: the cure campaign's
    #: wells are not known yet, so run B's plan resolves them again.
    roles: Any = None
    roles_provisional: bool = False

    @property
    def ok(self) -> bool:
        return not self.refusals

    @property
    def spec(self) -> Any:
        return self.sheet.spec

    @property
    def channels(self) -> list[int]:
        return [w.electrode for w in self.wells]

    @property
    def settle_exclude(self) -> frozenset[int]:
        return self.sheet.reference_channels

    def describe(self) -> str:
        s = self.sheet
        lines = [f"Hand cast '{self.spec.name}' ({self.route}): board {s.board_id} "
                 f"'{s.board_label}', {len(s.wells)} well(s), cast by {s.operator} "
                 f"{s.cast_started_at} .. {s.cast_ended_at}", ""]
        lines += self._well_table()
        lines.append("")
        lines += self._sequence_lines()
        lines += self._reread_lines()
        lines += self._roles_lines()
        for w in self.warnings:
            lines.append(f"WARNING: {w}")
        for r in self.refusals:
            lines.append(f"REFUSED: {r}")
        return "\n".join(lines)

    def _well_table(self) -> list[str]:
        keys = [k for k in self.labels if k != "target_thickness_um"]
        head = (f"   {'ch':>3} {'sol':<4}{'role':<10}{'uL':>7}{'target':>8}{'pred':>9}"
                + "".join(f"{self.labels[k]:>9}" for k in keys))
        rows = [head]
        for w in self.wells:
            pred = "?" if w.predicted_um is None else f"{w.predicted_um:.2f}"
            cells = "".join(f"{'—' if w.params.get(k) is None else f'{w.params[k]:g}':>9}"
                            for k in keys)
            rows.append(f"   {w.electrode:>3} {w.solution:<4}{w.role:<10}{w.volume_uL:>7g}"
                        f"{w.target_um:>8g}{pred:>9}{cells}")
        if self.confound is not None:
            rows.append(f"   thickness layout (sample wells): r = "
                        f"{self.confound.correlation:+.3f}, {self.confound.verdict}")
        if self.extra is not None:
            rows.append(f"   {len(self.wells)} to register (hand), "
                        f"{len(self.extra.wells)} adopted from campaign run "
                        f"{self.extra.source.run_id} (rig):")
            rows += [f"   {w.channel:>3} rig  {w.sample_uuid}  pred {w.predicted_thickness_um:.4g}"
                     f"  {', '.join(f'{k}={v}' for k, v in w.params.items())}"
                     for w in self.extra.wells]
        return rows + self._reread_rows()

    def _reread_rows(self) -> list[str]:
        """The re-read sources' wells and run B's total (spec §3.2); ``[]`` without one."""
        if self.sheet.reread is None:
            return []
        wells = sorted(((p.source, w) for p in self.rereads for w in p.wells),
                       key=lambda sw: sw[1].channel)
        again = set(self.reread_channels)
        rows = [f"   {len(again)} re-read (read before by {list(self.sheet.reread.reads)}) "
                f"from run(s) {[p.source.run_id for p in self.rereads]}:"]
        rows += [f"   {w.channel:>3} {s.method or '?':<4} {w.sample_uuid}  pred "
                 f"{w.predicted_thickness_um:.4g}  from {s.run_id}"
                 + ("" if w.channel in again else "  (never read: first read, gates)")
                 for s, w in wells]
        rig = len(self.extra.wells) if self.extra is not None else 0
        first = len(wells) - len(again)
        rows.append(f"   run B reads {len(self.wells) + rig + len(wells)} well(s): "
                    f"{len(self.wells)} hand, {rig} rig, {len(again)} re-read"
                    + (f", {first} first read from re-read sources" if first else ""))
        return rows

    def _reread_lines(self) -> list[str]:
        """The RE-READ block, printed above every warning and refusal (spec §3.2)."""
        r = self.sheet.reread
        if r is None:
            return []
        lines = [f"RE-READ: wells {list(self.reread_channels)} from {list(r.reads)}"
                 + (f"; reason: {r.reason}" if r.reason else "")]
        lines += [f"   ALTERED ch{a.electrode} at {a.at or '?'}: {a.note} (read; not poolable)"
                  for a in r.altered]
        return lines

    def _roles_lines(self) -> list[str]:
        """§11: the ROLES line once a roles section or a spectated well exists."""
        if self.roles is None:
            return (["ROLES: not resolved (see the refusals below)"]
                    if self.sheet.roles is not None else [])
        if self.sheet.roles is None and not self.roles.spectated:
            return []
        text = self.roles.describe()
        if not self.roles_provisional:
            return [f"ROLES: {text}"]
        # The cure campaign's wells are not known yet, and unlisted they gate by default.
        gating, rest = text.split("; ", 1)
        known = "" if gating == "gating none" else f"{gating[len('gating '):]} and "
        return ["ROLES (the cure campaign's wells are not known yet; checked again at the "
                f"read): gating {known}the cure campaign's unlisted wells; {rest}"]

    def _run_a_lines(self) -> list[str]:
        if self.route != ROUTE_RUN:
            anneal = self.sheet.anneal
            lines = ["Run A (registration): occupancy, formulations (no pump volumes), "
                     "suggestion + well_cast events; NO anneal, NO motion, NO dispense"]
            if self.sheet.cure_campaign is None:
                return lines + [f"   anneal (operator-reported, NOT performed): "
                                f"{anneal.describe() if anneal else 'not stated'}"]
            pending = ("(this chain's campaign run)" if self.route == ROUTE_CHAIN
                       else "(not given)")
            lines.append(f"   cured by campaign '{self.sheet.cure_campaign}' run "
                         f"{self.with_run or pending} (event {CURED_BY_EVENT})")
            if self.cure_anneal is not None:
                lines.append("   " + self.cure_anneal.describe().replace("\n", "\n   "))
            return lines
        rp, lines = self.anneal_phase, ["Run A (registration, then ANNEAL ON THE RIG): "
                                        "occupancy, formulations (no pump volumes), "
                                        "suggestion + well_cast events, then"]
        if rp is not None and rp.conditions is not None:
            lines.append(f"   rest conditions {rp.conditions.label()}: written and waited "
                         "for first; the anneal restores them when its hold ends")
        lines.append("   head retracted if the registered belief says lowered")
        for step in self.anneal_steps:
            p = step.params
            what = (f"{p.get('target_temp_C')} C, hold {p.get('hold_time_s')} s, ramp "
                    f"{p.get('ramp_rate_C_per_min')} C/min, timeout {step.timeout_s:g} s"
                    if step.method == "anneal" else "")
            lines.append(f"   {step.name}: {step.instrument}.{step.method} {what}".rstrip())
        lines.append(f"   head rests '{self.rest_head}' during the hold ([purge] rest_head)")
        return lines

    def _sequence_lines(self) -> list[str]:
        lines = self._run_a_lines()
        c, st = self.conditions, self.settle
        lines.append("Run B (adopt read of run A): conditions "
                     + (c.label() if c is not None else "none driven")
                     + (f" (temperature wait <= {c.approach_timeout_s:g} s)" if c else ""))
        if st is not None:
            lines.append(f"   settle on '{self.spec.measurement.preset}': rounds from the "
                         f"start, no early stop before {st.min_hold_s:g} s, gap "
                         f"{st.round_period_s:g} s, max_hold {st.max_hold_s:g} s, "
                         f"tol {st.settle_tol_rel:g}")
        references = self.roles.reference if self.roles is not None else self.settle_exclude
        if references:
            lines.append(f"   reference wells {sorted(references)}: measured every "
                         "round and in the production read, EXCLUDED from the settle "
                         "criterion (Q11)")
        if self.roles is not None and self.roles.spectated:
            lines.append(f"   spectated wells {sorted(self.roles.spectated)}: "
                         f"{spectate_words(self.sheet.spectate_every)[1]}")
        preset = getattr(self.production_measurement, "preset", None)
        lines.append(f"   production read on '{preset}'; objective {self.objective}")
        return lines


def spectate_words(every: Any) -> tuple[str, str]:
    """``(short, full)``: the spectated wells' cadence in words (spec §3.4, §10).

    0 (the default, ruling 2026-12-17): settle round 0 and the production read only.
    N >= 1: round 0, then every Nth round. Never "every 0th round".
    """
    gate = "NOT in the settle gate"
    if isinstance(every, bool) or not isinstance(every, int) or every < 0:
        words = f"at a refused cadence ({every!r})"
        return words, f"{words}, {gate}"
    if every == 0:
        return ("measured at the start of settle and at the production read only",
                f"measured at the start of settle (round 0) and at the production read "
                f"only, {gate}")
    if every == 1:
        nth, rounds = "every round", "0, 1, 2, ..."
    else:
        suffix = ("th" if every % 100 in (11, 12, 13)
                  else {1: "st", 2: "nd", 3: "rd"}.get(every % 10, "th"))
        nth, rounds = f"every {every}{suffix} round", f"0, {every}, {2 * every}, ..."
    return (f"spectated {nth}",
            f"spectated {nth} (rounds {rounds}), {gate}; all read in the production read")


def _reread_plan(sheet: HandcastSheet, data_store: Any,
                 extra: Any) -> tuple[dict[str, Any], list[str]]:
    """§3.2: the named reads, expanded before run A exists. Writes nothing.

    The steps of lane R1's ``plan_rereads``, which takes run A's source plan (not
    yet in existence) only for its board and run id: the board is the sheet's, and
    the cure (*extra*, when ``--with-run`` gave one) is not planned twice. Admission
    is scoped to the named reads; the wells they read before are the spectated ones.
    """
    if sheet.reread is None:
        return {}, []
    from softae.core.campaign_adopt_plan import already_measured_refusal
    from softae.core.campaign_adopt_reread import (
        expand_reads,
        plan_reread_source,
        recast_refusals,
    )
    from softae.core.campaign_adopt_sources import _merge_refusals
    from softae.core.handcast_sheet import altered_refusals

    reads = sheet.reread.reads
    priors, refusals = expand_reads(data_store, reads, board_id=sheet.board_id)
    refusals += recast_refusals(data_store, priors, sheet.board_id)
    taken = {extra.source.run_id} if extra is not None else set()
    plans = []
    for run_id in dict.fromkeys(r for p in priors for r in p.sources):
        if run_id in taken:
            continue
        plan, why = plan_reread_source(sheet.spec, data_store, run_id)
        refusals += why
        if plan is not None:
            plans.append(plan)
    refusals += _merge_refusals(*([extra] if extra is not None else []), *plans)
    refusals += already_measured_refusal(
        data_store, set().union(*(p.occupancy_uuids for p in plans)), admitted=reads)
    before = set().union(*(p.uuids for p in priors))
    channels = tuple(sorted(w.channel for p in plans for w in p.wells
                            if w.sample_uuid in before))
    if priors:                      # an unexpanded read leaves nothing to check against
        refusals += altered_refusals(sheet, channels)
    return {"rereads": tuple(plans), "reread_channels": channels}, refusals


@dataclass(frozen=True)
class _PlannedWell:
    """What :func:`~softae.core.settle_roles.resolve_roles` reads of a well before run A."""

    channel: int
    reread_of: tuple[str, ...] = ()


def _planned_wells(sheet: HandcastSheet, extra: Any, rereads: tuple[Any, ...],
                   reread_channels: tuple[int, ...]) -> dict[int, _PlannedWell]:
    """Every well run B would read that is known now: the sheet's, the cure's, the re-read."""
    again = set(reread_channels)
    wells = {ch: _PlannedWell(ch) for ch in sheet.electrodes}
    wells.update({w.channel: _PlannedWell(w.channel)
                  for w in (extra.wells if extra is not None else ())})
    wells.update({w.channel: _PlannedWell(w.channel, ("re-read",) if w.channel in again else ())
                  for p in rereads for w in p.wells})
    return wells


def _roles_plan(sheet: HandcastSheet, extra: Any, rereads: tuple[Any, ...],
                reread_channels: tuple[int, ...]
                ) -> tuple[dict[str, Any], list[str], list[str]]:
    """§11: run B's wells, each in one settle role, by run B's own resolver.

    ``(HandcastPlan fields, refusals, warnings)``. Before the cure campaign has cast
    (the chain route, or a cure sheet without ``--with-run``) its wells are unknown:
    the listed wells are taken as part of the read, the campaign's unlisted wells gate by
    default, and "no well gates" is left to run B's plan, which resolves the roles again —
    the page says so. A roles section the
    sheet's own validation refuses is not resolved (its refusal is already on the page).
    """
    from softae.core.handcast_sheet import roles_refusals
    from softae.core.settle_roles import RolesRefused, resolve_roles

    known = extra is not None or sheet.cure_campaign is None
    declared = None if sheet.roles is None else sheet.roles.groups
    if roles_refusals(sheet):
        return {}, [], []
    wells = _planned_wells(sheet, extra, rereads, reread_channels)
    if not known and declared:
        wells.update({ch: _PlannedWell(ch) for vs in declared.values() for ch in vs
                      if ch not in wells})
    allow = bool(sheet.roles.allow_no_gating) if sheet.roles is not None else False
    try:
        roles = resolve_roles(wells.values(), declared, hand_references=sheet.reference_channels,
                              allow_no_gating=allow or not known)
    except RolesRefused as exc:
        return {"roles_provisional": not known}, [str(exc)], []
    fields = {"roles": replace(roles, allow_no_gating=allow), "roles_provisional": not known}
    if roles.gating or declared is not None or not known:
        return fields, [], []
    return fields, [], [_no_gating_warning(roles)]


def _no_gating_warning(roles: Any) -> str:
    """No roles section and no well gates: a warning, never a refusal (as before §11).

    The settle then stops only at ``max_hold_s`` and records ``not_evaluable`` (no well
    was ever judged), not ``ceiling`` (``equilibration.SettleTracker.outcome``).
    """
    if not roles.spectated:
        return ("every well is a reference: no well gates the settle, so it holds to "
                "max_hold_s and records not_evaluable")
    return (f"no well gates the settle: wells {sorted(roles.reference)} are references and "
            f"wells {sorted(roles.spectated)} are spectated; it holds to max_hold_s and "
            "records not_evaluable")


def _board_refusals(sheet: HandcastSheet, data_store: Any, channels: list[int]) -> list[str]:
    import sqlite3

    from softae.core.board_registry import NO_TABLE, label_for_board

    board = int(data_store.current_board_id())
    out = []
    if board != sheet.board_id:
        out.append(f"the board pointer is board {board}, but the sheet names board "
                   f"{sheet.board_id}")
    conn = getattr(data_store, "_conn", None)
    label = (label_for_board(conn, sheet.board_id)
             if isinstance(conn, sqlite3.Connection) else NO_TABLE)
    if label == NO_TABLE:
        out.append(f"the store cannot say which plate board {sheet.board_id} is (no "
                   "board registry), so board_label cannot be checked")
    elif label != sheet.board_label:
        out.append(f"board {sheet.board_id} is labelled {label!r} in the store, the sheet "
                   f"says {sheet.board_label!r}")
    taken = sorted(set(channels) & set(data_store.occupied_electrodes(sheet.board_id)))
    if taken:
        out.append(f"electrode(s) {taken} on board {sheet.board_id} are already occupied")
    return out


def _route_refusals(sheet: HandcastSheet, route: str) -> tuple[list[str], list[str]]:
    if route == ROUTE_MEASURE:
        return [], ([] if sheet.anneal or sheet.cure_campaign is not None else [_NO_ANNEAL])
    if route == ROUTE_CHAIN:
        return _chain_route_refusals(sheet), []
    if route != ROUTE_RUN:
        return [f"unknown route {route!r} (expected {ROUTE_MEASURE!r}, {ROUTE_RUN!r} "
                f"or {ROUTE_CHAIN!r})"], []
    if sheet.anneal is not None:
        return ["the file declares a manual anneal ([handcast.anneal]); `run` would cure "
                "the board a second time — use `measure` (ruling Q13)"], []
    if sheet.cure_campaign is not None:
        return [f"the file names its cure campaign ([handcast.cure] "
                f"'{sheet.cure_campaign}'); `run`'s rig anneal would cure the board a "
                "second time — give `--campaign <its spec.toml>` (the one-command chain), "
                "or use `measure --with-run <campaign run>`"], []
    return [], []


def _chain_route_refusals(sheet: HandcastSheet) -> list[str]:
    """``run --campaign``: the sheet must name its cure campaign, and state no anneal."""
    out = []
    if sheet.anneal is not None:
        out.append("the file declares a manual anneal ([handcast.anneal]) and --campaign "
                   "cures the board too: one cure, stated once ([handcast.cure])")
    if sheet.cure_campaign is None:
        out.append("--campaign needs the sheet to name its cure campaign: add "
                   "[handcast.cure] campaign = \"<the spec's name>\"")
    return out


def _cure_plan(sheet: HandcastSheet, data_store: Any, route: str, with_run: str | None,
               ended_utc: str | None) -> tuple[dict[str, Any], list[str], list[str]]:
    """§2.3: ``--with-run`` planned as run B's extra source, before run A exists.

    ``(HandcastPlan fields, refusals, warnings)``. Writes nothing.
    """
    from softae.core.campaign_adopt_plan import already_measured_refusal
    from softae.core.campaign_adopt_sources import cure_candidates, cure_record, plan_extra

    if with_run is None:
        out = []
        if ended_utc:
            out.append("--anneal-ended-utc corrects a campaign cure's MISSING hold end; it "
                       "needs --with-run (a hand anneal's end is the sheet's)")
        if sheet.cure_campaign and route == ROUTE_MEASURE:
            found = cure_candidates(data_store, sheet.cure_campaign, sheet.board_id)
            out.append(f"[handcast.cure] names campaign '{sheet.cure_campaign}': give "
                       f"--with-run <run id> (runs of it on board {sheet.board_id}: "
                       f"{found or 'none'})")
        return {}, out, []
    if route == ROUTE_RUN:
        return {}, ["--with-run on the `run` route: its rig anneal would be a second "
                    "cure — use `measure --with-run`"], []
    fields: dict[str, Any] = {"with_run": with_run, "anneal_ended_utc": ended_utc}
    refusals: list[str] = []
    if not sheet.cure_campaign:
        refusals.append("--with-run names a campaign cure, but the sheet has no "
                        "[handcast.cure] block naming its campaign")
    extra, more, unknown = plan_extra(sheet.spec, data_store, with_run)
    refusals += more
    if extra is None:
        return {**fields, "run_unknown": unknown}, refusals, []
    if sheet.cure_campaign and extra.source.campaign != sheet.cure_campaign:
        refusals.append(f"--with-run {with_run} is a run of campaign "
                        f"'{extra.source.campaign}', not '{sheet.cure_campaign}' "
                        "([handcast.cure])")
    clash = sorted(set(sheet.electrodes) & set(extra.source.channels))
    if clash:
        refusals.append(f"electrode(s) {clash} are both on the sheet and cast by campaign "
                        f"run {with_run}")
    refusals += already_measured_refusal(
        data_store, extra.occupancy_uuids,
        admitted=sheet.reread.reads if sheet.reread is not None else ())
    record, cure_refusals, warnings = cure_record(
        extra, hand_cast_ended_at=sheet.cast_ended_at, sheet_anneal=sheet.anneal is not None,
        ended_utc=ended_utc, note=None)
    return ({**fields, "extra": extra, "cure_anneal": record},
            refusals + cure_refusals, warnings)


def resolve_rest_head() -> str:
    """``[purge] rest_head``; an invalid value refuses. MIRRORS the engine's ``_rest_head``."""
    from softae.core.deposition_recipe import PlanCompileError
    from softae.core.purge import purge_settings

    try:
        return purge_settings().rest_head
    except ValueError as exc:
        raise PlanCompileError(
            f"cannot decide where the head rests during the anneal: {exc}") from exc


def anneal_phase_steps(rp: Any, catalog: Any, rest_head: str) -> list[Any]:
    """The whole-plate anneal steps for ANNEAL phase *rp*.

    MIRRORS ``deposition_recipe._anneal_steps(rp, None)``, a closure inside
    ``build_recipe_deposition_workflow`` that cannot be imported (D2 lifts it to a
    public function and this mirror goes). The order is the engine's and is the
    safety claim: the run's cure overrides are written BEFORE the ceiling is derived
    from them. ``rest_head == "up"`` emits the anneal alone; otherwise the hold is
    bracketed by travel to the flush basin + head descend, and a trailing retract.
    ``tests/test_handcast_anneal_mirror.py`` pins this to the engine's compile.
    """
    from softae.core.deposition_recipe import (
        PlanCompileError,
        _require_task,
        anneal_timeout_s,
        warn_if_resting_at_the_cure_temperature,
    )
    from softae.core.deposition_steps import deposition_positions
    from softae.workflows.workflow_model import WorkflowStep

    if not rp.anneal_task:
        raise PlanCompileError(
            "the ANNEAL phase over the whole plate names no task, so nothing would "
            "hold the plate at temperature — refusing to compile a cure that would "
            "silently not happen")
    step = _require_task(catalog, rp.anneal_task,
                         phase="anneal phase over the whole plate").to_step("anneal_all")
    step = step.with_params(**rp.cure_overrides())
    step = step.with_timeout(anneal_timeout_s(step.params, step.timeout_s))
    warn_if_resting_at_the_cure_temperature(rp, step, None)
    tags = {"phase": "anneal"}
    if rest_head == "up":
        return [step.with_tags(**tags, purge_window="concurrent")]
    flush = deposition_positions().flush
    return [
        WorkflowStep(name="anneal_to_flush_all", instrument="stage", method="move_to",
                     params={"x": flush[0], "y": flush[1]}).with_tags(**tags),
        WorkflowStep(name="anneal_rest_all", instrument="syringe", method="head_descend",
                     params={}).with_tags(**tags),
        step.with_tags(**tags, purge_window="concurrent"),
        WorkflowStep(name="anneal_leave_rest_all", instrument="syringe",
                     method="head_retract", params={}).with_tags(**tags),
    ]


def _anneal_plan(spec: Any, tasks: Any) -> tuple[dict[str, Any], list[str], list[str]]:
    """Route ``run``, H3: one ANNEAL phase, a catalogued task, rest conditions; compiled."""
    from softae.core.deposition_recipe import PlanCompileError
    from softae.core.run_plan import PhaseKind, PhaseScope

    run_plan = getattr(spec, "run_plan", None)
    phases = [p for p in (run_plan.phases if run_plan else ()) if p.kind is PhaseKind.ANNEAL]
    if len(phases) != 1:
        return {}, [f"the `run` route needs exactly one ANNEAL phase in [spec] run_plan; "
                    f"it has {len(phases)}"], []
    rp, refusals, warnings = phases[0], [], []
    if rp.conditions is None:
        refusals.append("the ANNEAL phase names no rest conditions: the anneal restores "
                        "the setpoint it finds, which would be whatever the stage holds "
                        "at launch")
    if rp.scope is not PhaseScope.PER_BATCH:
        warnings.append("the ANNEAL phase is per-sample; a hand cast is annealed once, "
                        "over the whole plate")
    if tasks is None:
        return {"anneal_phase": rp}, refusals + ["the task catalog cannot be read, so the "
                                                 "anneal task cannot be resolved"], warnings
    try:
        rest_head = resolve_rest_head()
        steps = tuple(anneal_phase_steps(rp, tasks, rest_head))
    except PlanCompileError as exc:
        return {"anneal_phase": rp}, refusals + [str(exc)], warnings
    return ({"anneal_phase": rp, "anneal_steps": steps, "rest_head": rest_head},
            refusals, warnings)


def _read_settings(spec: Any) -> tuple[Any, Any, list[str]]:
    from softae.core.autonomous_wiring import production_measurement_override

    try:
        settle, production = spec.settle_plan(), production_measurement_override(spec)
    except ValueError as exc:
        return None, None, [f"[spec]: {exc}"]
    out = []
    if settle is None:
        out.append("[spec] carries no settle plan; run B settles before it reads")
    if production is None:
        out.append("[spec] names no production read preset on its MEASURE phase "
                   "(ruling Q2: Long)")
    return settle, production, out


def _objective(spec: Any) -> tuple[str | None, list[str]]:
    from softae.core.autonomous_wiring import resolve_direction

    try:
        _direction, kind = resolve_direction(spec)
    except Exception as exc:  # noqa: BLE001 - any failure is a refusal, named
        return None, [f"[spec] objective cannot be resolved: {type(exc).__name__}: {exc}"]
    if kind != "sigma":
        return kind, [f"[spec] resolves the objective to {kind!r}, not 'sigma': run B would "
                      "score impedance. Give [spec] a [spec.general_formulation] (pinned "
                      "axes) so it is in composition mode"]
    return kind, []


def _confounding(wells: tuple[HandcastWell, ...]) -> Any:
    from softae.core.thickness_series import detect_confounding

    sample = [w for w in wells if w.role != ROLE_REFERENCE]
    if len(sample) < 3:
        return None
    return detect_confounding([w.electrode for w in sample], [w.target_um for w in sample])


def load_tasks() -> Any:
    """The task catalog, or ``None`` when it cannot be read (as ``softae-campaign``)."""
    from softae.config import loader
    from softae.core.task_catalog import TaskCatalog

    try:
        return TaskCatalog.load_toml(loader.tasks_toml_path())
    except Exception:  # noqa: BLE001 - an unreadable catalog costs a row, not the page
        return None


def handcast_final_check(spec: Any, data_store: Any, source: str | None = None,
                         tasks: Any = None) -> Any:
    """``build_final_check`` narrowed to the sections that fit a hand cast (BLOCKs kept)."""
    from softae.core.final_check import FinalCheck, build_final_check

    if tasks is None:
        tasks = load_tasks()
    full = build_final_check(spec, data_store=data_store, source=source, task_catalog=tasks)
    return FinalCheck(title=full.title, sections=tuple(
        s for s in full.sections if s.title in FINAL_CHECK_SECTIONS))


def plan_handcast(sheet: HandcastSheet, data_store: Any, *, route: str = ROUTE_MEASURE,
                  now: datetime | None = None, chem: Any = None,
                  sols: Any = None, tasks: Any = None, with_run: str | None = None,
                  anneal_ended_utc: str | None = None) -> HandcastPlan:
    """H1-H4: everything ``measure`` or ``run`` would do, from the sheet and the store.

    **Writes nothing, opens nothing.** Every problem is a refusal on one page.
    *tasks* is the task catalog (loaded from ``data/tasks.toml`` when omitted).
    *with_run* is the cast-only campaign run that cured the board (``[handcast.cure]``),
    planned here as run B's extra source so a wrong id refuses before run A exists.
    """
    from softae.core.anneal_override import cure_setpoint_limits
    from softae.core.campaign_adopt_plan import measure_conditions

    if chem is None or sols is None:
        from softae.core.campaign_spec_fields import catalogs

        chem, sols = catalogs()
    spec = sheet.spec
    refusals = validate_sheet(sheet, now=now, setpoint_limits=cure_setpoint_limits())
    res = resolve_wells(sheet, chem=chem, sols=sols, pcb_name=spec.pcb_name)
    refusals += list(res.refusals)
    route_refusals, warnings = _route_refusals(sheet, route)
    refusals += route_refusals
    if tasks is None:
        tasks = load_tasks()
    anneal: dict[str, Any] = {}
    if route == ROUTE_RUN:
        anneal, anneal_refusals, anneal_warnings = _anneal_plan(spec, tasks)
        refusals += anneal_refusals
        warnings += anneal_warnings
    refusals += _board_refusals(sheet, data_store, sheet.electrodes)
    cure, cure_refusals, cure_warnings = _cure_plan(sheet, data_store, route, with_run,
                                                    anneal_ended_utc)
    refusals += cure_refusals
    warnings += cure_warnings
    reread, reread_refusals = _reread_plan(sheet, data_store, cure.get("extra"))
    refusals += reread_refusals
    settle, production, read_refusals = _read_settings(spec)
    refusals += read_refusals
    objective, objective_refusals = _objective(spec)
    refusals += objective_refusals
    confound = _confounding(res.wells)
    if confound is not None and confound.verdict == "confounded":
        warnings.append(f"thickness is confounded with channel (r = "
                        f"{confound.correlation:+.3f})")
    roles, roles_refused, roles_warnings = _roles_plan(
        sheet, cure.get("extra"), reread.get("rereads", ()),
        reread.get("reread_channels", ()))
    refusals += roles_refused
    warnings += roles_warnings
    return HandcastPlan(
        route=route, sheet=sheet, wells=res.wells, labels=res.labels,
        board_id=sheet.board_id, settle=settle, production_measurement=production,
        conditions=measure_conditions(spec), confound=confound,
        final_check=handcast_final_check(spec, data_store, str(sheet.path), tasks),
        refusals=tuple(refusals), warnings=tuple(warnings), objective=objective, **anneal,
        **cure, **reread, **roles)
