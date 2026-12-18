"""The hand-cast sheet: wells cast by hand, read back into the system's own chemistry.

``docs/SubAgent docs/handcast_adopt_spec.md`` §4 (rulings 2026-12-14). One TOML file
carries the cast (``[handcast]``), an optional operator anneal (``[handcast.anneal]``)
OR the campaign that cures the board (``[handcast.cure]``, never both), the
solutions as parts of catalog stocks (``[solutions.<key>]``), the wells
(``[[wells]]``) and an embedded campaign spec (``[spec]``). The campaign loader refuses
the file as a whole (``handcast`` is not a spec field), so it cannot be launched as a
campaign by mistake.

``[handcast.reread]`` (``reread_joint_read_spec.md`` §3.2, ruled 2026-12-17) asks, BY
NAME, for the wells of finished reads to be read again in run B: ``reads``, a
``reason``, ``spectate_every`` and optional ``[[handcast.reread.altered]]`` wells. No
flag can stand in for it.

``[handcast.roles]`` (§11, ruled 2026-12-17) names each well's settle role per run:
``gating``, ``reference`` and ``spectated`` (lists of electrodes, each optional; an
unlisted well takes its default — a sheet ``role = "reference"`` is a reference, a
re-read well is spectated, every other well gates), ``allow_no_gating`` (the explicit
opt-in to a read no well gates) and ``spectate_every``. It needs no re-read: a plain
read may spectate a fresh well. The roles themselves are resolved against the read's
wells by :func:`~softae.core.settle_roles.resolve_roles`, on the page and at the run.

``spectate_every`` — the cadence of whichever wells are spectated (§10: 0, the
default, = settle round 0 and the production read only; N = also rounds N, 2N, ...) —
may be stated under either section: ``[handcast.reread]`` keeps it for the sheets
written before §11, ``[handcast.roles]`` because spectating no longer needs a re-read.
Stated in both, the two must agree. :attr:`HandcastSheet.spectate_every` is the value.

:func:`load_sheet` raises :class:`SheetLoadError` only for a file that cannot be read
as a sheet at all (exit 2) — including an unknown key under ``[handcast]`` or its
re-read or roles tables, because a misspelt ``[handcast.reread]`` would otherwise be read,
silently, as no re-read at all (spec K5). Everything about the *values* is a refusal
string from :func:`validate_sheet` / :func:`resolve_wells`, so the operator sees every
problem on one page rather than one per attempt.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from softae.core.campaign_spec_io import SpecLoadError, spec_from_dict
from softae.core.handcast_composition import (
    TARGET_KEY,
    composition_params,
    expect_refusals,
    param_label,
    universe,
)

#: Prefix of a value the operator must still fill in. The plan refuses while any remain.
PLACEHOLDER = "FILL-ME"
ROLE_SAMPLE = "sample"
#: A reference well is measured every settle round and in the production read but is
#: kept out of the settle criterion (operator ruling Q11, 2026-12-14).
ROLE_REFERENCE = "reference"
#: The keys each table may carry; any other refuses the file (spec K5).
HANDCAST_KEYS = frozenset({"board_id", "board_label", "operator", "cast_started_at",
                           "cast_ended_at", "target_tolerance_pct", "anneal", "cure",
                           "reread", "roles"})
REREAD_KEYS = frozenset({"reads", "reason", "spectate_every", "altered"})
ALTERED_KEYS = frozenset({"electrode", "at", "note", "evidence_measurement_ids"})
ROLE_GROUPS = ("gating", "reference", "spectated")
ROLES_KEYS = frozenset({*ROLE_GROUPS, "allow_no_gating", "spectate_every"})
#: Spectated wells' settle cadence (spec §10, ruling 2026-12-17): 0 = settle round 0 and
#: the production read only (the default); N >= 1 = rounds 0, N, 2N, ... (spec §3.4).
DEFAULT_SPECTATE_EVERY = 0


class SheetLoadError(SpecLoadError):
    """The file is not a readable hand-cast sheet (unparseable, missing tables, bad spec)."""


@dataclass(frozen=True)
class SheetSolution:
    key: str
    label: str
    parts_uL: dict[str, float]
    expect: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SheetWell:
    electrode: int
    solution: str
    volume_uL: float
    target_thickness_um: float
    role: str = ROLE_SAMPLE
    note: str = ""


@dataclass(frozen=True)
class AnnealReport:
    """The operator's own anneal, as stated on the sheet. Recorded, never performed."""

    method: str
    setpoint_C: Any
    rh_pct: Any
    ramp: str
    hold_started_at: str
    hold_ended_at: str
    note: str = ""

    def as_event(self) -> dict[str, Any]:
        return {**asdict(self), "source": "operator (sheet)"}

    def describe(self) -> str:
        return (f"{self.method}, {self.ramp}, setpoint {self.setpoint_C} C, RH {self.rh_pct}; "
                f"hold {self.hold_started_at} -> {self.hold_ended_at}")


@dataclass(frozen=True)
class AlteredWell:
    """``[[handcast.reread.altered]]``: a re-read well whose film the operator changed.

    It is read, kept out of the settle gate like every re-read well, and marked not
    poolable (spec §3.5). Values are checked by :func:`reread_refusals`.
    """

    electrode: int
    at: str
    note: str
    evidence_measurement_ids: Any = ()

    def statement(self) -> dict[str, Any]:
        """The value of ``Reread.altered[electrode]`` (lane R1's shape)."""
        return {"at": self.at, "note": self.note,
                "evidence_measurement_ids": list(self.evidence_measurement_ids)}


@dataclass(frozen=True)
class SheetReread:
    """``[handcast.reread]``: the finished reads whose wells run B reads again."""

    reads: tuple[str, ...]
    reason: str = ""
    spectate_every: Any = None                # as written; None = not stated here
    altered: tuple[AlteredWell, ...] = ()

    @property
    def altered_channels(self) -> tuple[int, ...]:
        return tuple(a.electrode for a in self.altered)

    def to_reread(self) -> Any:
        """The request as :func:`~softae.core.campaign_adopt_plan.plan_adoption` takes it."""
        from softae.core.campaign_adopt_reread import Reread

        return Reread(reads=self.reads, reason=self.reason,
                      altered={a.electrode: a.statement() for a in self.altered})


@dataclass(frozen=True)
class SheetRoles:
    """``[handcast.roles]`` as written: values are checked by :func:`roles_refusals`."""

    #: Only the groups the section names: ``{"gating": [...], ...}`` — exactly what
    #: ``resolve_roles`` / ``run_adoption(roles=)`` take as *declared*.
    groups: dict[str, Any]
    allow_no_gating: Any = False
    spectate_every: Any = None                # None = not stated here


@dataclass(frozen=True)
class HandcastSheet:
    path: Path
    sha256: str
    raw: dict[str, Any]
    board_id: int
    board_label: str
    operator: str
    cast_started_at: str
    cast_ended_at: str
    tolerance_pct: float
    anneal: AnnealReport | None
    solutions: dict[str, SheetSolution]
    wells: tuple[SheetWell, ...]
    spec: Any
    #: ``[handcast.cure] campaign``: the campaign that cures this board (single-read
    #: spec §2.3). Exclusive with :attr:`anneal`; the run id is passed in (``--with-run``).
    cure_campaign: str | None = None
    #: ``[handcast.reread]``; ``None``: no re-read, and every behaviour is as before.
    reread: SheetReread | None = None
    #: ``[handcast.roles]``; ``None``: every well takes its default role (§11).
    roles: SheetRoles | None = None

    @property
    def electrodes(self) -> list[int]:
        return sorted(w.electrode for w in self.wells)

    @property
    def reference_channels(self) -> frozenset[int]:
        return frozenset(w.electrode for w in self.wells if w.role == ROLE_REFERENCE)

    @property
    def spectate_every(self) -> Any:
        """The spectated wells' cadence: ``[handcast.roles]``'s, else ``[handcast.reread]``'s,
        else :data:`DEFAULT_SPECTATE_EVERY` (a disagreement is refused by validation)."""
        for stated in (self.roles, self.reread):
            if stated is not None and stated.spectate_every is not None:
                return stated.spectate_every
        return DEFAULT_SPECTATE_EVERY

    @property
    def settle_declared(self) -> bool:
        """A re-read or a roles section: run B's settle call carries cadence (and roles)."""
        return self.reread is not None or self.roles is not None


@dataclass(frozen=True)
class HandcastWell:
    """One well resolved through the twin: what it is, how thick, its parameters."""

    electrode: int
    solution: str
    role: str
    volume_uL: float
    target_um: float
    per_stock_uL: dict[str, float]
    predicted_um: float | None
    dep_uL: float | None
    fill_band: str
    params: dict[str, Any]

    @property
    def dep_fraction(self) -> float | None:
        return None if self.dep_uL is None else self.dep_uL / self.volume_uL

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "dep_fraction": self.dep_fraction}


@dataclass(frozen=True)
class Resolution:
    wells: tuple[HandcastWell, ...]
    refusals: tuple[str, ...]
    labels: dict[str, str]


# ── loading ──────────────────────────────────────────────────────────────────

def _table(data: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise SheetLoadError(f"{where}: [{key}] table is required")
    return value


def _anneal(block: Any) -> AnnealReport | None:
    if block is None:
        return None
    return AnnealReport(
        method=str(block.get("method", "unknown")), setpoint_C=block.get("setpoint_C"),
        rh_pct=block.get("rh_pct", "unknown"), ramp=str(block.get("ramp", "unknown")),
        hold_started_at=_text(block.get("hold_started_at")),
        hold_ended_at=_text(block.get("hold_ended_at")), note=str(block.get("note", "")))


def _cure(block: Any) -> str | None:
    """``[handcast.cure] campaign``; ``""`` for a block that names none (a refusal)."""
    if block is None:
        return None
    return str(block.get("campaign", "")).strip() if isinstance(block, dict) else ""


def _text(value: Any) -> str:
    """A TOML datetime (unquoted) or a string, as text; ``""`` when absent."""
    if isinstance(value, datetime):
        return value.isoformat()
    return "" if value is None else str(value)


def _strict(table: Mapping[str, Any], allowed: frozenset[str], where: str, p: Path) -> None:
    """K5: a key the sheet does not know refuses the file, never reads as absent."""
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise SheetLoadError(f"{p}: [{where}] has unknown key(s) {unknown}; it takes "
                             f"{sorted(allowed)} (a misspelt key would otherwise be read "
                             "as absent)")


def _altered(entry: Any, p: Path) -> AlteredWell:
    if not isinstance(entry, dict):
        raise SheetLoadError(f"{p}: [[handcast.reread.altered]] must be a table per well")
    _strict(entry, ALTERED_KEYS, "handcast.reread.altered", p)
    electrode = entry.get("electrode")
    if isinstance(electrode, bool) or not isinstance(electrode, int):
        raise SheetLoadError(f"{p}: [[handcast.reread.altered]] electrode must be an "
                             f"integer, got {electrode!r}")
    return AlteredWell(electrode=electrode, at=_text(entry.get("at")),
                       note=str(entry.get("note", "")),
                       evidence_measurement_ids=entry.get("evidence_measurement_ids", []))


def _reread(block: Any, p: Path) -> SheetReread | None:
    """``[handcast.reread]``; ``None`` when the sheet asks for no re-read."""
    if block is None:
        return None
    if not isinstance(block, dict):
        raise SheetLoadError(f"{p}: [handcast.reread] must be a table")
    _strict(block, REREAD_KEYS, "handcast.reread", p)
    reads = block.get("reads", [])
    if not isinstance(reads, list) or not all(isinstance(r, str) for r in reads):
        raise SheetLoadError(f"{p}: [handcast.reread] reads must be a list of run ids "
                             f"(strings), got {reads!r}")
    altered = block.get("altered", [])
    if not isinstance(altered, list):
        raise SheetLoadError(f"{p}: [handcast.reread] altered must be an array of tables "
                             "([[handcast.reread.altered]])")
    return SheetReread(reads=tuple(r.strip() for r in reads),
                       reason=str(block.get("reason", "")),
                       spectate_every=block.get("spectate_every"),
                       altered=tuple(_altered(a, p) for a in altered))


def _roles(block: Any, p: Path) -> SheetRoles | None:
    """``[handcast.roles]``; ``None`` when the sheet declares no roles."""
    if block is None:
        return None
    if not isinstance(block, dict):
        raise SheetLoadError(f"{p}: [handcast.roles] must be a table")
    _strict(block, ROLES_KEYS, "handcast.roles", p)
    return SheetRoles(groups={g: block[g] for g in ROLE_GROUPS if g in block},
                      allow_no_gating=block.get("allow_no_gating", False),
                      spectate_every=block.get("spectate_every"))


def load_sheet(path: str | Path) -> HandcastSheet:
    """Parse the file and its ``[spec]``. Values are checked later, as refusals."""
    import tomllib

    p = Path(path)
    try:
        payload = p.read_bytes()
        data = tomllib.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SheetLoadError(f"could not read hand-cast sheet {p}: {exc}") from exc
    head = _table(data, "handcast", str(p))
    _strict(head, HANDCAST_KEYS, "handcast", p)
    reread = _reread(head.get("reread"), p)
    roles = _roles(head.get("roles"), p)
    sols = _table(data, "solutions", str(p))
    wells = data.get("wells")
    if not isinstance(wells, list) or not wells:
        raise SheetLoadError(f"{p}: at least one [[wells]] entry is required")
    spec = spec_from_dict(_table(data, "spec", str(p)), source=f"{p} [spec]")
    try:
        solutions = {k: SheetSolution(k, str(v.get("label", k)),
                                      {str(n): float(x) for n, x in v["parts_uL"].items()},
                                      {str(n): float(x) for n, x in
                                       (v.get("expect") or {}).items()})
                     for k, v in sols.items()}
        sheet_wells = tuple(SheetWell(
            electrode=int(w["electrode"]), solution=str(w["solution"]),
            volume_uL=float(w["volume_uL"]),
            target_thickness_um=float(w["target_thickness_um"]),
            role=str(w.get("role", ROLE_SAMPLE)), note=str(w.get("note", "")))
            for w in wells)
        board_id = int(head["board_id"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SheetLoadError(f"{p}: malformed [solutions] / [[wells]] / board_id: "
                             f"{type(exc).__name__}: {exc}") from exc
    return HandcastSheet(
        path=p, sha256=hashlib.sha256(payload).hexdigest(), raw=data, board_id=board_id,
        board_label=str(head.get("board_label", "")), operator=str(head.get("operator", "")),
        cast_started_at=_text(head.get("cast_started_at")),
        cast_ended_at=_text(head.get("cast_ended_at")),
        tolerance_pct=float(head.get("target_tolerance_pct", 2.0)),
        anneal=_anneal(head.get("anneal")), solutions=solutions, wells=sheet_wells,
        spec=spec, cure_campaign=_cure(head.get("cure")), reread=reread, roles=roles)


# ── validation ───────────────────────────────────────────────────────────────

def placeholders(data: Any, prefix: str = "") -> list[str]:
    """Dotted keys whose value still begins with :data:`PLACEHOLDER`."""
    if isinstance(data, dict):
        return [k for key, v in data.items()
                for k in placeholders(v, f"{prefix}.{key}" if prefix else str(key))]
    if isinstance(data, list):
        return [k for i, v in enumerate(data) for k in placeholders(v, f"{prefix}[{i}]")]
    return [prefix] if isinstance(data, str) and data.startswith(PLACEHOLDER) else []


def _time(value: str, name: str, now: datetime, out: list[str]) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        out.append(f"{name} {value!r} is not an ISO time")
        return None
    if parsed.tzinfo is None:
        out.append(f"{name} {value!r} has no UTC offset; write e.g. "
                   f"{value}-05:00 or {value}Z")
        return None
    if parsed > now:
        out.append(f"{name} {value} is in the future")
    return parsed


def _validate_anneal(a: AnnealReport, cast_start: datetime | None, limits: Any,
                     now: datetime, out: list[str]) -> None:
    try:
        sp = float(a.setpoint_C)
    except (TypeError, ValueError):
        sp = math.nan
    if not math.isfinite(sp) or (limits is not None
                                 and not limits.min_C <= sp <= limits.max_C):
        bounds = ("" if limits is None else
                  f" ({limits.min_C:g}-{limits.max_C:g} C, {limits.source})")
        out.append(f"[handcast.anneal] setpoint_C {a.setpoint_C!r} is outside the "
                   f"rig's setpoint limits{bounds}")
    if a.hold_ended_at in ("", "at-launch", "unknown"):
        out.append("[handcast.anneal] hold_ended_at must be the stated ISO time the hold "
                   f"ended (ruling Q15), not {a.hold_ended_at or 'absent'!r}")
        end = None
    else:
        end = _time(a.hold_ended_at, "[handcast.anneal] hold_ended_at", now, out)
    start = (None if a.hold_started_at == "unknown" else
             _time(a.hold_started_at, "[handcast.anneal] hold_started_at", now, out))
    if start and end and start > end:
        out.append("[handcast.anneal] hold_started_at is after hold_ended_at")
    if start and cast_start and start < cast_start:
        out.append("[handcast.anneal] hold_started_at is before cast_started_at")


def validate_sheet(sheet: HandcastSheet, *, now: datetime | None = None,
                   setpoint_limits: Any = None) -> list[str]:
    """Placeholders, times, the anneal block, the wells' structure, spec agreement."""
    now = now or datetime.now(timezone.utc)
    holes = placeholders(sheet.raw)
    if holes:
        named = [f"[{k.rpartition('.')[0]}] {k.rpartition('.')[2]}" if "." in k else k
                 for k in holes]
        return [f"the sheet still carries {PLACEHOLDER} placeholders; fill in: "
                + ", ".join(named)]
    out: list[str] = []
    start = _time(sheet.cast_started_at, "[handcast] cast_started_at", now, out)
    end = _time(sheet.cast_ended_at, "[handcast] cast_ended_at", now, out)
    if start and end and start > end:
        out.append("[handcast] cast_started_at is after cast_ended_at")
    if sheet.anneal is not None:
        _validate_anneal(sheet.anneal, start, setpoint_limits, now, out)
    if sheet.cure_campaign is not None and sheet.anneal is not None:
        out.append("[handcast.cure] and [handcast.anneal] are both present: the board is "
                   "cured once, by the campaign or by hand — keep one")
    if sheet.cure_campaign == "":
        out.append("[handcast.cure] names no campaign (campaign = \"<campaign name>\")")
    if sheet.reread is not None and sheet.cure_campaign is None:
        out.append("[handcast.reread] needs [handcast.cure]: a re-read is read beside its "
                   "campaign cure, in the same settle and read")
    out += reread_refusals(sheet, now=now)
    out += roles_refusals(sheet)
    out += _validate_wells(sheet)
    return out


def _cadence_refusal(every: Any, where: str) -> list[str]:
    if isinstance(every, bool) or not isinstance(every, int) or every < 0:
        return [f"[{where}] spectate_every must be an integer >= 0 (0: spectated wells "
                "measured at the start of settle and at the production read only; N: also "
                f"on settle rounds N, 2N, ...), got {every!r}"]
    return []


def roles_refusals(sheet: HandcastSheet) -> list[str]:
    """``[handcast.roles]``'s own values, store-free (``read`` applies them too).

    Which wells the groups may name is the resolver's question, asked against the
    read's wells (:func:`~softae.core.settle_roles.resolve_roles`). ``[]`` without the
    section — except a cadence stated in both sections, which is checked here.
    """
    out: list[str] = []
    r = sheet.roles
    if r is not None:
        for group, values in r.groups.items():
            if not isinstance(values, list) or any(
                    isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
                out.append(f"[handcast.roles] {group} must be a list of electrode numbers, "
                           f"got {values!r}")
        if not isinstance(r.allow_no_gating, bool):
            out.append("[handcast.roles] allow_no_gating must be true or false, got "
                       f"{r.allow_no_gating!r}")
        if r.spectate_every is not None:
            out += _cadence_refusal(r.spectate_every, "handcast.roles")
    stated = [s.spectate_every for s in (sheet.reread, r) if s is not None]
    if len(stated) == 2 and None not in stated and stated[0] != stated[1]:
        out.append(f"spectate_every is given in both [handcast.reread] ({stated[0]!r}) and "
                   f"[handcast.roles] ({stated[1]!r}); state it once, or the same in both")
    return out


def reread_refusals(sheet: HandcastSheet, *, now: datetime | None = None) -> list[str]:
    """``[handcast.reread]``'s own values: the cadence and each altered statement.

    Store-free, so ``read`` (which plans from the store, not from the sheet's
    validation) applies them too. ``[]`` without the block.
    """
    r = sheet.reread
    if r is None:
        return []
    now = now or datetime.now(timezone.utc)
    out: list[str] = []
    if r.spectate_every is not None:
        out += _cadence_refusal(r.spectate_every, "handcast.reread")
    seen: set[int] = set()
    for a in r.altered:
        tag = f"[handcast.reread] altered well {a.electrode}"
        if a.electrode in seen:
            out.append(f"{tag}: stated twice; state each well once")
        seen.add(a.electrode)
        if a.at:
            _time(a.at, f"{tag}: at", now, out)
        else:
            out.append(f"{tag}: at (when the film was altered, ISO with offset) is required")
        if not a.note.strip():
            out.append(f"{tag}: note (what was done to the film) is required")
        ids = a.evidence_measurement_ids
        if not isinstance(ids, list) or any(isinstance(i, bool) or not isinstance(i, int)
                                            for i in ids):
            out.append(f"{tag}: evidence_measurement_ids must be a list of measurement ids "
                       f"(integers), got {ids!r}")
    return out


def altered_refusals(sheet: HandcastSheet, reread_channels: Any, *,
                     read: Any = None) -> list[str]:
    """Altered wells must be re-read wells (ruling 2026-12-17).

    An alteration is stated against an earlier read, so only a well read before can
    carry one; that is also what keeps it out of the settle gate (spec §3.4).
    *reread_channels* comes from the store (the named reads' wells). *read*, when
    given, limits the check to wells the plan reads: one it does not read at all is
    refused by the adoption plan itself.
    """
    if sheet.reread is None:
        return []
    stray = set(sheet.reread.altered_channels) - {int(c) for c in reread_channels}
    if read is not None:
        stray &= {int(c) for c in read}
    if not stray:
        return []
    return [f"[handcast.reread] altered well(s) {sorted(stray)} are not re-read wells "
            f"({sorted(int(c) for c in reread_channels)}): an alteration is stated against "
            "an earlier read, so only a well read before can carry one"]


def _validate_wells(sheet: HandcastSheet) -> list[str]:
    spec, out = sheet.spec, []
    capacity = int(getattr(spec, "electrode_capacity", 0) or 0)
    seen: set[int] = set()
    for w in sheet.wells:
        tag = f"well {w.electrode}"
        if not 1 <= w.electrode <= capacity:
            out.append(f"{tag}: electrode outside 1..{capacity}")
        if w.electrode in seen:
            out.append(f"{tag}: duplicate electrode")
        seen.add(w.electrode)
        if w.solution not in sheet.solutions:
            out.append(f"{tag}: unknown solution {w.solution!r}")
        if not w.volume_uL > 0 or not w.target_thickness_um > 0:
            out.append(f"{tag}: volume_uL and target_thickness_um must be > 0")
        if w.role not in (ROLE_SAMPLE, ROLE_REFERENCE):
            out.append(f"{tag}: role {w.role!r} is not '{ROLE_SAMPLE}' or '{ROLE_REFERENCE}'")
    if sorted(int(c) for c in spec.channels) != sheet.electrodes:
        out.append(f"[spec] channels {sorted(spec.channels)} differ from the sheet's "
                   f"electrodes {sheet.electrodes}")
    return out


# ── resolution ───────────────────────────────────────────────────────────────

def resolve_wells(sheet: HandcastSheet, *, chem: Any, sols: Any,
                  pcb_name: str | None) -> Resolution:
    """Every well through the twin (``simulate_cast``) and into parameters."""
    from softae.core.autonomous_wiring import resolve_pcb, simulate_cast
    from softae.core.geometry import FILL_OVER_PERMITTED, classify_fill

    refusals: list[str] = []
    names = sorted({n for s in sheet.solutions.values() for n in s.parts_uL})
    missing = [n for n in names if _try_get(sols, n) is None]
    if missing:
        return Resolution((), tuple(f"stock {n!r} is not in the solutions catalog"
                                    for n in missing), {})
    stocks = {n: sols.get(n) for n in names}
    space = universe(stocks, chem)
    keys = list(sheet.spec.parameter_space or {})
    known = {TARGET_KEY} | {f"driedfrac_{a}" for a in space} | {
        f"ratio_{a}_{b}" for a in space for b in space if a != b}
    if set(keys) - known:
        refusals.append(f"[spec] parameter(s) {sorted(set(keys) - known)} cannot be derived "
                        f"from the sheet's stocks (derivable: {sorted(known)})")
        keys = [k for k in keys if k in known]
    for sol in sheet.solutions.values():
        refusals += expect_refusals(sol, known, stocks, chem, space)
    _name, pcb = resolve_pcb(pcb_name)
    wells = []
    for w in sheet.wells:
        sol = sheet.solutions.get(w.solution)
        if sol is None:
            continue
        parts = sum(sol.parts_uL.values())
        per_stock = {n: w.volume_uL * v / parts for n, v in sol.parts_uL.items()}
        twin = simulate_cast(per_stock, stocks, chem, pcb_name=pcb_name)
        fill = classify_fill(w.volume_uL, pcb).band
        params = composition_params(per_stock, stocks, chem, keys, w.target_thickness_um,
                                    space)
        well = HandcastWell(
            electrode=w.electrode, solution=w.solution, role=w.role,
            volume_uL=w.volume_uL, target_um=w.target_thickness_um, per_stock_uL=per_stock,
            predicted_um=None if twin is None else float(twin.final_thickness_um),
            dep_uL=None if twin is None else float(twin.dep_uL), fill_band=fill,
            params=params)
        refusals += _well_refusals(well, sheet.tolerance_pct, fill == FILL_OVER_PERMITTED)
        wells.append(well)
    return Resolution(tuple(wells), tuple(refusals), {k: param_label(k) for k in keys})


def _try_get(sols: Any, name: str) -> Any:
    try:
        return sols.get(name)
    except KeyError:
        return None


def _well_refusals(well: HandcastWell, tol_pct: float, over: bool) -> list[str]:
    tag, out = f"well {well.electrode}", []
    if over:
        out.append(f"{tag}: {well.volume_uL:g} uL is over the well's permitted fill")
    if well.predicted_um is None:
        out.append(f"{tag}: the twin cannot predict a thickness (board declares no area)")
    elif abs(well.predicted_um - well.target_um) > well.target_um * tol_pct / 100.0:
        out.append(f"{tag}: predicted {well.predicted_um:.2f} um vs target "
                   f"{well.target_um:g} um is beyond {tol_pct:g} %")
    return out
