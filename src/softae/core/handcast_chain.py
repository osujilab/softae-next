"""One command: the campaign casts and cures, run A registers the hand wells, run B reads all.

``docs/SubAgent docs/handcast_single_read_spec.md`` §2.4 (rulings 2026-12-15, Q11/Q12/Q14).
:func:`plan_chain` is the read-only preflight (P1): the sheet's plan on the chain route,
the chain's own refusals, the campaign's Final-Check and the predicted 16-well layout.
:class:`ChainRunner` runs the stages on ONE connected manager, in one process:

=========  ==================================================================  ==============
stage      what                                                                parks on error
=========  ==================================================================  ==============
campaign   ``run_autonomous_campaign`` (cast-only, C1): casts, cures, rests      its own park
gate       ``plan_handcast(route=measure, with_run=<campaign run>)`` (S1-S4)     no: refuses
register   run A: ``run_handcast_register`` + ``handcast_cured_by`` {chain_id}   no (as today)
read       run B: ``plan_read`` + ``run_read``: one settle, one production read  yes
=========  ==================================================================  ==============

The campaign hands the connected manager back unparked (verified on the mock rig:
a caller's manager is never disconnected, and C1 removes the cast-only park), and its
anneal restores the rest conditions P1 required to equal run B's, so the chamber is
already commanded to the measurement setpoints when the hold ends.

**Operator control across the stages (spec §2.5c, Q13 reversed).** A Pause, Resume
or Abort goes to whichever run directory the rig claim names (:func:`lock_label`):
the campaign's own watcher obeys it during the campaign, run B's during the read.
:class:`ChainControl` covers the rest. At each boundary — after the campaign, after
run A — :meth:`ChainRunner._boundary` retitles the claim to the chain's label at the
campaign run directory, THEN drains the directory (or two) just left: a request
nobody answered (or that a finished stage answered only ``ended``) is obeyed by the
chain and acknowledged where it was written. The chain keeps polling every directory
it has left until it ends, so a writer that resolved an old target still gets an
answer. A pause is carried: gate and run A (seconds, nothing moves) run on, and run B
starts with its gate closed, before it commands anything. An abort stops the chain at
the boundary (:class:`ChainAborted`; the CLI parks). :class:`ChainState` is the
mutable record of how far the chain got, read by the CLI's recovery lines.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import structlog

from softae.core import campaign_adopt_control as adopt_control
from softae.core.autonomous_loop import (
    CONTROL_ALREADY_PAUSED,
    CONTROL_APPLIED,
    CONTROL_ENDED,
    CONTROL_NOT_PAUSED,
)
from softae.core.campaign_events import (
    ControlRequest,
    control_path,
    read_control_request,
    read_events,
    unanswered_request,
)
from softae.core.campaign_handcast_plan import (
    ROUTE_CHAIN,
    ROUTE_MEASURE,
    HandcastPlan,
    plan_handcast,
)
from softae.core.handcast_sheet import HandcastSheet

logger = structlog.get_logger(__name__)

#: The chain's own rig-claim kind (``campaign_discovery.CONTROLLABLE_KINDS``).
CHAIN_KIND = "campaign_handcast_chain"
#: Written into each of the three run directories at its ``run_started``.
CHAIN_SIDECAR = "handcast_chain.json"
#: Q12: the campaign cast fewer wells than it planned, but cured; the chain reads on.
PARTIAL_CAST_EVENT = "chain_partial_cast"
#: A request the chain answered in a directory it had left: {from_run, seq, action,
#: outcome, to_stage}. Written in that directory, beside its ``control_ack``.
CARRIED_EVENT = "chain_control_carried"
#: An abort obeyed at a boundary, in the campaign run's transcript.
ABORTED_EVENT = "chain_aborted"

STAGE_PREFLIGHT = "preflight"
STAGE_CAMPAIGN = "campaign"
STAGE_GATE = "gate"
STAGE_REGISTER = "register"
STAGE_READ = "read"
STAGE_DONE = "done"

_STAMP = "%Y%m%dT%H%M%SZ"


def mint_chain_id(sheet_name: str, now: datetime | None = None) -> str:
    """``<UTC stamp>_<sheet spec name>``, minted once at P0."""
    when = (now or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)
    return f"{when.strftime(_STAMP)}_{sheet_name}"


def lock_label(stage: str, *, sheet_name: str, chain_id: str, campaign: str = "",
               run_id: str = "") -> str:
    """The rig claim's ``what`` at *stage* — the one place each stage's label is spelled.

    The campaign, run A and run B write their own labels (``campaign:``,
    ``campaign_handcast:``, ``campaign_adopt:``); the chain writes its own at P0 and at
    every boundary (:data:`STAGE_PREFLIGHT`, :data:`STAGE_GATE`).
    """
    if stage == STAGE_CAMPAIGN:
        return f"campaign:{campaign}:{run_id}"
    if stage == STAGE_REGISTER:
        return f"campaign_handcast:{sheet_name}:{run_id}"
    if stage == STAGE_READ:
        return f"campaign_adopt:{sheet_name}:{run_id}"
    return f"{CHAIN_KIND}:{sheet_name}:{chain_id}"


# ── P1: the read-only preflight ──────────────────────────────────────────────

def _phases(spec: Any) -> tuple[Any, ...]:
    return tuple(getattr(getattr(spec, "run_plan", None), "phases", ()) or ())


def allocator_window(spec: Any) -> set[int]:
    """Every electrode the campaign may cast: ``electrode_start..electrode_capacity``
    (the allocator's walk) plus its declared ``channels``."""
    window = {int(c) for c in (getattr(spec, "channels", ()) or ())}
    capacity = getattr(spec, "electrode_capacity", None)
    if capacity is not None:
        window |= set(range(int(getattr(spec, "electrode_start", 1) or 1), int(capacity) + 1))
    return window


def _same_conditions(a: Any, b: Any) -> bool:
    def _pair(c: Any) -> tuple[Any, Any]:
        return (None if c.temp_setpoint_C is None else round(float(c.temp_setpoint_C), 2),
                None if c.rh_setpoint_pct is None else round(float(c.rh_setpoint_pct), 2))
    return _pair(a) == _pair(b)


def _plan_shape_refusals(campaign: Any) -> list[str]:
    from softae.core.run_plan import PhaseKind

    kinds = [p.kind for p in _phases(campaign)]
    out = []
    if not kinds:
        out.append(f"campaign '{campaign.name}' has no run plan: the chain needs a "
                   "cast-only plan (formulate + anneal)")
    reads = sorted({k.value for k in kinds if k in (PhaseKind.EQUILIBRATE, PhaseKind.MEASURE)})
    if reads:
        out.append(f"campaign '{campaign.name}' is not cast-only: its plan has {reads}; the "
                   "chain reads once, in run B (delete those phases from the campaign file)")
    if kinds and PhaseKind.ANNEAL not in kinds:
        out.append(f"campaign '{campaign.name}' has no ANNEAL phase: nothing would cure "
                   "the board")
    return out


def _rest_refusals(campaign: Any, sheet_spec: Any) -> list[str]:
    """The anneal's rest conditions are the hold-over state: they must be run B's."""
    from softae.core.campaign_adopt_plan import measure_conditions
    from softae.core.launch_temperature import file_setpoint, spec_setpoints
    from softae.core.run_plan import PhaseKind

    out = []
    if not file_setpoint(campaign)[0]:
        out.append(f"campaign '{campaign.name}' names more than one temperature "
                   f"({spec_setpoints(campaign)} C): the chain measures the whole board at "
                   "one temperature (Q14)")
    measure = measure_conditions(sheet_spec)
    for phase in (p for p in _phases(campaign) if p.kind is PhaseKind.ANNEAL):
        rest = phase.conditions
        if rest is None:
            out.append("the campaign's ANNEAL phase names no rest conditions, so the chamber "
                       "would hold whatever it finds between the hold's end and the read")
        elif measure is None or not _same_conditions(rest, measure):
            out.append(f"the campaign's anneal rests at {rest.label()}, run B measures at "
                       f"{measure.label() if measure is not None else 'no conditions'}: the "
                       "rest must equal the measure conditions (no excursion before the read)")
    return out


def _board_refusals(campaign: Any, sheet: HandcastSheet, data_store: Any) -> list[str]:
    from softae.core.autonomous_wiring import resolve_direction

    out = []
    window = allocator_window(campaign)
    overlap = sorted(window & set(sheet.electrodes))
    if overlap:
        out.append(f"the campaign may cast electrode(s) {overlap} (its window "
                   f"{min(window)}..{max(window)}), "
                   "which the sheet's hand wells occupy, unregistered until after it: fence "
                   "the campaign with electrode_start / electrode_capacity")
    if campaign.pcb_name != sheet.spec.pcb_name:
        out.append(f"the campaign's pcb_name {campaign.pcb_name!r} differs from the sheet's "
                   f"{sheet.spec.pcb_name!r}: one board")
    kinds = []
    for spec in (campaign, sheet.spec):
        try:
            kinds.append(resolve_direction(spec)[1])
        except Exception as exc:  # noqa: BLE001 - named as a refusal
            kinds.append(f"unresolvable ({type(exc).__name__})")
    if kinds[0] != kinds[1]:
        out.append(f"the campaign resolves its objective to {kinds[0]!r}, the sheet to "
                   f"{kinds[1]!r}: one read scores one objective")
    try:
        checkpoint = data_store.campaign_checkpoint(campaign.name)
    except Exception:  # noqa: BLE001 - an unreadable checkpoint table is reported
        checkpoint = {"run_id": "(unreadable)"}
    if checkpoint:
        out.append(f"a resume checkpoint exists for campaign '{campaign.name}' (run "
                   f"{checkpoint.get('run_id')}): the chain always starts fresh; resuming "
                   "is a decision for `softae-campaign run --resume`")
    return out


def predict_rig_wells(campaign: Any, data_store: Any = None
                      ) -> tuple[tuple[tuple[int, dict[str, Any]], ...], str]:
    """``((channel, params), ...)`` the campaign is predicted to cast, and a note.

    PREDICTED, not planned: the campaign's own optimizer (seed, grid order, replicate
    layout) asked for its whole budget, laid on the free wells of its window in order.
    Writes nothing; a failure is a note, never a refusal.
    """
    from softae.core.autonomous_wiring import build_optimizer, twin_feasibility_fn
    from softae.optimizers.replicated import ReplicatingOptimizer

    try:
        optimizer = build_optimizer(campaign)
        if campaign.replicates > 1:
            optimizer = ReplicatingOptimizer(optimizer, campaign.replicates,
                                             layout=campaign.replicate_layout)
        feasible = twin_feasibility_fn(campaign)
        if feasible is not None:
            optimizer.feasibility_fn = feasible
        params = optimizer.suggest_batch(int(campaign.budget) * max(1, campaign.replicates))
        board = data_store.current_board_id() if data_store is not None else None
        taken = set(data_store.occupied_electrodes(board)) if board is not None else set()
    except Exception as exc:  # noqa: BLE001 - the layout is advisory
        return (), f"prediction unavailable: {type(exc).__name__}: {exc}"
    wells = [ch for ch in sorted(allocator_window(campaign)) if ch not in taken]
    return tuple(zip(wells, (dict(p) for p in params))), ""


@dataclass(frozen=True)
class ChainPlan:
    """P1: everything ``run --campaign`` would do. Refusals are not raised."""

    chain_id: str
    sheet_plan: HandcastPlan
    campaign_spec: Any
    campaign_source: str
    campaign_fc: Any
    refusals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    predicted: tuple[tuple[int, dict[str, Any]], ...] = ()
    prediction_note: str = ""

    @property
    def sheet(self) -> HandcastSheet:
        return self.sheet_plan.sheet

    @property
    def all_refusals(self) -> tuple[str, ...]:
        return self.sheet_plan.refusals + self.refusals

    @property
    def blocked(self) -> bool:
        return self.campaign_fc.has_block or self.sheet_plan.final_check.has_block

    @property
    def ok(self) -> bool:
        return not self.all_refusals and not self.blocked

    def describe(self) -> str:
        c = self.campaign_spec
        lines = [f"Chain {self.chain_id}: campaign '{c.name}' casts and cures, then "
                 f"hand-cast '{self.sheet.spec.name}' registers and reads every well",
                 f"   sheet {self.sheet.path} · campaign {self.campaign_source}", "",
                 self.sheet_plan.describe(), "", *self._layout(), "", *self._sequence()]
        lines += [f"WARNING: {w}" for w in self.warnings]
        lines += [f"REFUSED: {r}" for r in self.refusals]
        return "\n".join(lines)

    def _layout(self) -> list[str]:
        rows = {w.electrode: f"   {w.electrode:>3}  hand  {w.target_um:>6g} um  declared "
                             f"({w.role})" for w in self.sheet_plan.wells}
        for ch, params in self.predicted:
            level = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
                              for k, v in params.items())
            rows[ch] = f"   {ch:>3}  rig   {level}  predicted (grid order)"
        head = [f"Board layout, {len(rows)} well(s) (hand as declared; rig predicted):"]
        note = [f"   {self.prediction_note}"] if self.prediction_note else []
        return head + [rows[ch] for ch in sorted(rows)] + note

    def _sequence(self) -> list[str]:
        from softae.core.launch_temperature import cure_temperatures
        from softae.core.run_plan import PhaseKind

        c = self.campaign_spec
        anneal = next((p for p in _phases(c) if p.kind is PhaseKind.ANNEAL), None)
        cure = ", ".join("unknown" if t is None else f"{t:g} C" for t in cure_temperatures(c))
        rest = anneal.conditions.label() if anneal is not None and anneal.conditions else "?"
        window = sorted(allocator_window(c))
        return [
            "Sequence (one process, one connection, no park between stages):",
            f"   1 campaign: casts up to {int(c.budget) * max(1, c.replicates)} well(s) in "
            f"{window[0] if window else '?'}..{window[-1] if window else '?'}, anneals "
            f"'{getattr(anneal, 'anneal_task', None)}' (cure {cure or 'none'}), then rests "
            f"at {rest}",
            "   G source gate: the campaign run's wells, its anneal hold start and end (not "
            "aborted), the hand cast ended before the ramp",
            f"   2 run A registers the {len(self.sheet_plan.wells)} hand well(s) (no motion), "
            "linked to the campaign run (handcast_cured_by)",
            "   3 run B: commands the measure conditions at once, waits, one settle over "
            "every well, one production read",
        ]


def plan_chain(sheet: HandcastSheet, data_store: Any, campaign_spec: Any, *,
               chain_id: str, campaign_source: str, chem: Any = None, sols: Any = None,
               tasks: Any = None, now: datetime | None = None,
               extra_refusals: tuple[str, ...] = ()) -> ChainPlan:
    """P1. **Writes nothing, opens nothing.** Every problem is a refusal on one page.

    *campaign_spec* and the sheet are taken as given — the CLI re-plans after the
    measurement temperature has replaced the setpoints of both (P2).
    """
    from softae.core.campaign_handcast_plan import load_tasks
    from softae.core.final_check import build_final_check

    if tasks is None:
        tasks = load_tasks()
    sheet_plan = plan_handcast(sheet, data_store, route=ROUTE_CHAIN, now=now, chem=chem,
                               sols=sols, tasks=tasks)
    refusals = list(extra_refusals)
    if sheet.cure_campaign is not None and sheet.cure_campaign != campaign_spec.name:
        refusals.append(f"the sheet's [handcast.cure] names campaign "
                        f"'{sheet.cure_campaign}', --campaign is '{campaign_spec.name}'")
    refusals += _plan_shape_refusals(campaign_spec)
    refusals += _rest_refusals(campaign_spec, sheet.spec)
    refusals += _board_refusals(campaign_spec, sheet, data_store)
    predicted, note = predict_rig_wells(campaign_spec, data_store)
    return ChainPlan(
        chain_id=chain_id, sheet_plan=sheet_plan, campaign_spec=campaign_spec,
        campaign_source=campaign_source,
        campaign_fc=build_final_check(campaign_spec, data_store=data_store,
                                      source=campaign_source, task_catalog=tasks),
        refusals=tuple(refusals), predicted=predicted, prediction_note=note)


# ── The run ──────────────────────────────────────────────────────────────────

@dataclass
class ChainState:
    """How far the chain got: the CLI's recovery lines (and lane 3c's control) read it."""

    chain_id: str
    stage: str = STAGE_PREFLIGHT
    campaign_run: str | None = None
    run_a: str | None = None
    run_b: str | None = None
    partial_cast: bool = False
    runs_by_role: dict[str, str] = field(default_factory=dict)


@dataclass
class ChainResult:
    state: ChainState
    campaign: Any = None          # CampaignResult
    adoption: Any = None          # AdoptionResult


class CampaignNotCured(RuntimeError):
    """The campaign ended without raising, but parked (or not on purpose). It parked itself."""

    def __init__(self, run_id: str, reason: str) -> None:
        super().__init__(f"campaign run {run_id} ended parked: {reason}")
        self.run_id, self.reason = run_id, reason


class SourceGateRefused(RuntimeError):
    """The finished campaign run cannot be read as run B's extra source. Nothing parks."""

    def __init__(self, run_id: str, refusals: tuple[str, ...]) -> None:
        super().__init__("; ".join(refusals))
        self.run_id, self.refusals = run_id, refusals


def hold_state(data_store: Any, run_id: str) -> tuple[str, str | None]:
    """``(state, park ts)`` of *run_id*'s anneal hold: ``none`` (never started),
    ``open`` (started, no end), ``ended`` or ``aborted``. Never raises."""
    try:
        events = read_events(data_store.run_dir(run_id))[0]
    except Exception:  # noqa: BLE001 - an unreadable transcript is "none"
        return "none", None
    park = next((e.get("ts") for e in reversed(events) if e.get("type") == "park"), None)
    if not any(e.get("type") == "anneal_hold_started" for e in events):
        return "none", park
    end = next((e for e in reversed(events) if e.get("type") == "anneal_hold_ended"), None)
    if end is None:
        return "open", park
    return ("aborted" if end.get("aborted") else "ended"), park


def _sha256(path: str | None) -> str | None:
    try:
        return hashlib.sha256(Path(str(path)).read_bytes()).hexdigest() if path else None
    except OSError:
        return None


def append_event(run_dir: Any, event_type: str, **payload: Any) -> None:
    """One chain record in *run_dir*'s ``events.jsonl`` (no ``seq``). Never raises."""
    from softae.core.campaign_events import events_path

    record = {"ts": datetime.now(tz=timezone.utc).isoformat(), "type": event_type, **payload}
    try:
        with open(events_path(run_dir), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:  # noqa: BLE001 - a transcript line never stops the chain
        logger.warning("chain_event_write_failed", event=event_type, exc_info=True)


# ── Operator control across the stages (spec §2.5c) ─────────────────────────

class ChainAborted(RuntimeError):
    """An operator's abort, obeyed at a stage boundary. The caller parks the rig.

    *stage* is the stage the chain was about to enter; *campaign_run* and *run_a*
    are what exists (the CLI names the recovery from them).
    """

    def __init__(self, reason: str, *, stage: str, campaign_run: str | None,
                 run_a: str | None) -> None:
        super().__init__(reason)
        self.reason, self.stage = reason, stage
        self.campaign_run, self.run_a = campaign_run, run_a


def outstanding_request(run_dir: Any) -> ControlRequest | None:
    """The request in *run_dir* the chain still owes an answer, or ``None``.

    :func:`~softae.core.campaign_events.unanswered_request`, plus one case: a request
    the stage answered only ``ended``. The stage was over when it arrived — the
    campaign's loop ends a little before its watcher closes — but the chain was not,
    so the request is the chain's to obey. Never raises.
    """
    request = unanswered_request(run_dir)
    if request is not None:
        return request
    request = read_control_request(run_dir)
    if request is None:
        return None
    try:
        acks = [e for e in read_events(run_dir)[0] if e.get("type") == "control_ack"
                and e.get("action") and e.get("seq") == request.seq]
    except Exception:  # noqa: BLE001 - read_events never raises; belt and braces
        return None
    return request if acks and all(a.get("outcome") == CONTROL_ENDED for a in acks) else None


def _signature(run_dir: Path) -> tuple[int, int] | None:
    try:
        info = control_path(run_dir).stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


@dataclass
class _LeftDir:
    """A run directory the chain has left, and how far its requests were answered."""

    run_id: str
    seen: int = 0
    signature: tuple[int, int] | None = None


class ChainControl:
    """Pause/Resume/Abort for the stretches only the chain can answer (spec §2.5c).

    State: a carried pause, an abort, and run B's
    :class:`~softae.core.campaign_adopt_control.AdoptionControl` once it exists — a
    request then goes straight to it. :meth:`leave` drains a directory at a boundary
    and keeps polling it; :meth:`close` answers what is left ``ended``.
    """

    def __init__(self, chain_id: str, *, say: Callable[[str], Any] = print) -> None:
        self.chain_id, self._say = chain_id, say
        self.stage = STAGE_CAMPAIGN
        self.paused, self.pause_reason = False, ""
        self.abort_reason: str | None = None
        self.read: Any = None                       # run B's AdoptionControl
        self._left: dict[Path, _LeftDir] = {}
        self._task: asyncio.Task[None] | None = None
        self._ended = False

    # ── what a request does ──────────────────────────────────────────────

    def dispatch(self, request: ControlRequest) -> str:
        """Obey *request*; the outcome in the campaign's acknowledged vocabulary."""
        if self._ended:
            return CONTROL_ENDED
        if self.read is not None:
            handler = {"pause": lambda: self.read.pause(request.reason),
                       "resume": self.read.resume,
                       "abort": lambda: self.read.abort(
                           request.reason or "operator abort (control.json)")}
            return handler[request.action]()
        if self.abort_reason is not None:
            return CONTROL_ENDED
        if request.action == "abort":
            self.abort_reason = request.reason or "operator abort (control.json)"
            return CONTROL_APPLIED
        if request.action == "pause":
            if self.paused:
                return CONTROL_ALREADY_PAUSED
            self.paused, self.pause_reason = True, request.reason or "operator request"
            return CONTROL_APPLIED
        if not self.paused:
            return CONTROL_NOT_PAUSED
        self.paused = False
        return CONTROL_APPLIED

    def attach_read(self) -> Any:
        """Run B's control, carrying the chain's state into it: held if paused."""
        control = adopt_control.AdoptionControl(obey_pre_existing=True)
        if self.paused:
            control.pause(f"carried from the chain: {self.pause_reason}")
        if self.abort_reason is not None:
            control.abort(self.abort_reason)
        self.read = control
        return control

    # ── the directories the chain has left ───────────────────────────────

    @property
    def left_dirs(self) -> tuple[Path, ...]:
        """Every run directory the chain has left, in the order it left them."""
        return tuple(self._left)

    def leave(self, run_dir: Any, run_id: str) -> None:
        """At a boundary, AFTER the retitle: answer what *run_dir* owes, keep polling it."""
        run_dir = Path(run_dir)
        if run_dir not in self._left:
            current = read_control_request(run_dir)
            self._left[run_dir] = _LeftDir(run_id, signature=_signature(run_dir),
                                           seen=current.seq if current else 0)
        self.drain(run_dir)
        if self._task is None:
            self._task = asyncio.ensure_future(self._poll_loop())

    def drain(self, run_dir: Path) -> None:
        request = outstanding_request(run_dir)
        if request is not None:
            self._answer(run_dir, request)

    def poll_once(self) -> None:
        for run_dir, left in self._left.items():
            signature = _signature(run_dir)
            if signature is None or signature == left.signature:
                left.signature = signature
                continue
            left.signature = signature
            request = read_control_request(run_dir)
            if request is not None and request.seq > left.seen:
                self._answer(run_dir, request)

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(adopt_control.CONTROL_POLL_S)
            self.poll_once()

    def _answer(self, run_dir: Path, request: ControlRequest) -> None:
        left = self._left.get(run_dir) or _LeftDir(run_dir.name)
        left.seen = max(left.seen, request.seq)
        outcome = self.dispatch(request)
        self._ack(run_dir, request, outcome)
        append_event(run_dir, CARRIED_EVENT, chain_id=self.chain_id, from_run=left.run_id,
                     seq=request.seq, action=request.action, outcome=outcome,
                     to_stage=self.stage)
        where = ("the chain has ended" if self._ended
                 else f"carried to the {self.stage} stage")
        self._say(f"   chain control: {request.action} (seq {request.seq}) written to run "
                  f"{left.run_id} -> {outcome}; {where}")

    def _ack(self, run_dir: Path, request: ControlRequest, outcome: str) -> None:
        """The answer the GUI bar, ``softae-campaign control`` and the E-stop wait on."""
        append_event(run_dir, "control_ack", outcome=outcome, path=str(control_path(run_dir)),
                     seq=request.seq, action=request.action, reason=request.reason,
                     requested_by=request.requested_by, carried_by=self.chain_id)

    async def aclose(self, also: tuple[Any, ...] = ()) -> None:
        """Stop polling; answer ``ended`` whatever is still owed here and in *also*."""
        self._ended = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 - including the CancelledError asked for
                pass
        for run_dir in {*self._left, *(Path(d) for d in also)}:
            request = unanswered_request(run_dir)
            if request is not None:
                self._left.setdefault(run_dir, _LeftDir(run_dir.name))
                self._answer(run_dir, request)


class ChainRunner:
    """Stages 1-3 and the gate, on a CONNECTED manager. See the module docstring."""

    def __init__(self, plan: ChainPlan, *, manager: Any, data_store: Any,
                 on_event_for: Callable[[str], Callable[[dict[str, Any]], Any]],
                 sleep: Any = None, now: Any = None, re_connection: str | None = None,
                 chem: Any = None, sols: Any = None, tasks: Any = None,
                 say: Callable[[str], Any] = print) -> None:
        self.plan, self.manager, self.store = plan, manager, data_store
        self.state = ChainState(chain_id=plan.chain_id)
        self.control = ChainControl(plan.chain_id, say=say)
        self._on_event_for, self._sleep, self._now = on_event_for, sleep, now
        self._re_connection, self._catalogs = re_connection, (chem, sols, tasks)
        self._say = say

    # -- records --------------------------------------------------------------

    def _sidecar(self, role: str) -> dict[str, Any]:
        sheet = self.plan.sheet
        return {"chain_id": self.state.chain_id, "role": role, "sheet": str(sheet.path),
                "sheet_sha256": sheet.sha256, "campaign_spec": self.plan.campaign_source,
                "campaign_spec_sha256": _sha256(self.plan.campaign_source),
                "runs": dict(self.state.runs_by_role)}

    def _write_sidecar(self, role: str, run_id: str) -> None:
        try:
            (self.store.run_dir(run_id) / CHAIN_SIDECAR).write_text(
                json.dumps(self._sidecar(role), indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001 - a sidecar never stops the chain
            logger.warning("chain_sidecar_failed", run_id=run_id, exc_info=True)

    def _events(self, role: str) -> Callable[[dict[str, Any]], Any]:
        """The CLI's sink for *role*, plus the sidecar and the run id at ``run_started``."""
        downstream = self._on_event_for(role)

        def _on_event(event: dict[str, Any]) -> None:
            if event.get("type") == "run_started" and event.get("run_id"):
                self.state.runs_by_role[role] = str(event["run_id"])
                if role == STAGE_CAMPAIGN:
                    self.state.campaign_run = str(event["run_id"])
                self._write_sidecar(role, str(event["run_id"]))
            if downstream is not None:
                downstream(event)
        return _on_event

    def _refresh_sidecars(self) -> None:
        for role, run_id in self.state.runs_by_role.items():
            self._write_sidecar(role, run_id)

    # -- seams ----------------------------------------------------------------

    async def _boundary(self, next_stage: str) -> None:
        """Between stages: the claim says "chain" again, at the campaign run directory.

        THEN the directories just left are drained (after the retitle, so a writer
        that resolved the old target just before it is still caught) and an abort,
        carried or received, stops the chain here. A pause is carried on.
        """
        from softae.core.run_lock import retitle_run_lock, rig_is_simulated

        campaign_dir = self.store.run_dir(self.state.campaign_run)
        if not rig_is_simulated(self.manager):
            retitle_run_lock(what=lock_label(STAGE_GATE, sheet_name=self.plan.sheet.spec.name,
                                             chain_id=self.state.chain_id),
                             log_path=str(campaign_dir))
        self.control.stage = next_stage
        self.control.leave(campaign_dir, str(self.state.campaign_run))
        if self.state.run_a:
            self.control.leave(self.store.run_dir(self.state.run_a), self.state.run_a)
        if self.control.abort_reason is not None:
            append_event(campaign_dir, ABORTED_EVENT, chain_id=self.state.chain_id,
                         before=next_stage, reason=self.control.abort_reason,
                         run_a=self.state.run_a)
            raise ChainAborted(self.control.abort_reason, stage=next_stage,
                               campaign_run=self.state.campaign_run, run_a=self.state.run_a)

    def _banner(self, stage: str, text: str) -> None:
        self.state.stage = stage
        self._say(f"\n== chain {self.state.chain_id}: {stage} — {text}")

    # -- stages ---------------------------------------------------------------

    async def run(self) -> ChainResult:
        try:
            campaign = await self._campaign()
            await self._boundary(STAGE_GATE)
            gate = self._gate()
            run_a = await self._register(gate)
            await self._boundary(STAGE_READ)
            adoption = await self._read(run_a)
        finally:          # nothing a GUI or `softae-campaign control` waits on is left open
            await self.control.aclose(also=tuple(
                self.store.run_dir(r) for r in (self.state.campaign_run, self.state.run_a)
                if r))
        self.state.stage = STAGE_DONE
        self._refresh_sidecars()
        return ChainResult(state=self.state, campaign=campaign, adoption=adoption)

    async def _campaign(self) -> Any:
        from softae.core import autonomous_wiring as wiring

        spec = self.plan.campaign_spec
        self._banner(STAGE_CAMPAIGN, f"'{spec.name}' casts and cures")
        result = await wiring.run_autonomous_campaign(
            spec, manager=self.manager, data_store=self.store,
            on_event=self._events(STAGE_CAMPAIGN), on_board_exchange=None,
            on_board_check=None, resume=False, re_connection=self._re_connection)
        if result.park_reason or result.final_state not in ("CONVERGED", "STOPPED"):
            raise CampaignNotCured(result.run_id, result.park_reason or result.final_state)
        return result

    def _gate(self) -> HandcastPlan:
        run = str(self.state.campaign_run)
        self._banner(STAGE_GATE, f"campaign run {run} as run B's second source")
        chem, sols, tasks = self._catalogs
        gate = plan_handcast(self.plan.sheet, self.store, route=ROUTE_MEASURE, with_run=run,
                             chem=chem, sols=sols, tasks=tasks)
        if not gate.ok:
            raise SourceGateRefused(run, gate.refusals)
        planned = int(self.plan.campaign_spec.budget) * max(1, self.plan.campaign_spec.replicates)
        cast = [w.channel for w in gate.extra.wells]
        if len(cast) < planned:                       # Q12: read what exists, exit 1 later
            self.state.partial_cast = True
            append_event(self.store.run_dir(run), PARTIAL_CAST_EVENT,
                         chain_id=self.state.chain_id, planned=planned, cast=len(cast),
                         channels=cast)
            self._say(f"!! the campaign cast {len(cast)} of {planned} planned well(s); the "
                      "chain reads what exists and will exit 1")
        return gate

    async def _register(self, gate: HandcastPlan) -> str:
        from softae.core import campaign_handcast as core

        self._banner(STAGE_REGISTER, f"run A registers {len(gate.wells)} hand well(s)")
        run_a = await core.run_handcast_register(
            gate, manager=self.manager, data_store=self.store,
            on_event=self._events(STAGE_REGISTER), chain_id=self.state.chain_id)
        self.state.run_a = run_a
        return run_a

    async def _read(self, run_a: str) -> Any:
        from softae.core import campaign_handcast as core

        sheet = self.plan.sheet
        self._banner(STAGE_READ, f"run B reads run A {run_a} and campaign run "
                                 f"{self.state.campaign_run}")
        adoption = core.plan_read(sheet, self.store, run_a, with_run=self.state.campaign_run)
        if not adoption.ok:
            raise core.HandcastReadRefused(run_a, adoption)
        if self.control.paused:
            self._say("   run B starts PAUSED (a pause was carried to it): resume it with "
                      "`softae-campaign control resume` or the control bar")
        result = await core.run_read(
            sheet, adoption, manager=self.manager, data_store=self.store,
            on_event=self._events(STAGE_READ), sleep=self._sleep, now=self._now,
            re_connection=self._re_connection, control=self.control.attach_read())
        self.state.run_b = result.run_id
        return result
