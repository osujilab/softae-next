"""The read-only half of ``softae-campaign-handcast``: what ``measure`` would do.

``docs/SubAgent docs/handcast_adopt_spec.md`` §3 H1-H4 (rulings 2026-12-14).
:func:`plan_handcast` opens no instrument and writes nothing; both ``plan`` and
``measure`` call it before anything is asked or touched. The run half is
:mod:`softae.core.campaign_handcast`.
"""

from __future__ import annotations

from dataclasses import dataclass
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
ROUTE_MEASURE = "measure"
ROUTE_RUN = "run"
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
        return rows

    def _sequence_lines(self) -> list[str]:
        s, lines = self.sheet, []
        lines.append("Run A (registration): occupancy, formulations (no pump volumes), "
                     "suggestion + well_cast events; NO anneal, NO motion, NO dispense")
        lines.append(f"   anneal (operator-reported, NOT performed): "
                     f"{s.anneal.describe() if s.anneal else 'not stated'}")
        c, st = self.conditions, self.settle
        lines.append("Run B (adopt read of run A): conditions "
                     + (c.label() if c is not None else "none driven")
                     + (f" (temperature wait <= {c.approach_timeout_s:g} s)" if c else ""))
        if st is not None:
            lines.append(f"   settle on '{self.spec.measurement.preset}': min_hold "
                         f"{st.min_hold_s:g} s, round {st.round_period_s:g} s, max_hold "
                         f"{st.max_hold_s:g} s, tol {st.settle_tol_rel:g}")
        if self.settle_exclude:
            lines.append(f"   reference wells {sorted(self.settle_exclude)}: measured every "
                         "round and in the production read, EXCLUDED from the settle "
                         "criterion (Q11)")
        preset = getattr(self.production_measurement, "preset", None)
        lines.append(f"   production read on '{preset}'; objective {self.objective}")
        return lines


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
        return [], ([] if sheet.anneal else [_NO_ANNEAL])
    out = ["the `run` route (anneal on the rig) is not built yet (build step 2)"]
    if sheet.anneal is not None:
        out.append("the file declares a manual anneal ([handcast.anneal]); `run` would "
                   "cure the board a second time — use `measure` (ruling Q13)")
    return out, []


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


def handcast_final_check(spec: Any, data_store: Any, source: str | None = None) -> Any:
    """``build_final_check`` narrowed to the sections that fit a hand cast (BLOCKs kept)."""
    from softae.config import loader
    from softae.core.final_check import FinalCheck, build_final_check
    from softae.core.task_catalog import TaskCatalog

    try:                       # as `softae-campaign`: an unreadable catalog costs a row
        tasks = TaskCatalog.load_toml(loader.tasks_toml_path())
    except Exception:  # noqa: BLE001
        tasks = None
    full = build_final_check(spec, data_store=data_store, source=source, task_catalog=tasks)
    return FinalCheck(title=full.title, sections=tuple(
        s for s in full.sections if s.title in FINAL_CHECK_SECTIONS))


def plan_handcast(sheet: HandcastSheet, data_store: Any, *, route: str = ROUTE_MEASURE,
                  now: datetime | None = None, chem: Any = None,
                  sols: Any = None) -> HandcastPlan:
    """H1-H4: everything ``measure`` would do, decided from the sheet and the store.

    **Writes nothing, opens nothing.** Every problem is a refusal on one page.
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
    refusals += _board_refusals(sheet, data_store, sheet.electrodes)
    settle, production, read_refusals = _read_settings(spec)
    refusals += read_refusals
    objective, objective_refusals = _objective(spec)
    refusals += objective_refusals
    confound = _confounding(res.wells)
    if confound is not None and confound.verdict == "confounded":
        warnings.append(f"thickness is confounded with channel (r = "
                        f"{confound.correlation:+.3f})")
    if sheet.reference_channels and sheet.reference_channels == set(sheet.electrodes):
        warnings.append("every well is a reference: the settle gate has no participant "
                        "and runs to its ceiling")
    return HandcastPlan(
        route=route, sheet=sheet, wells=res.wells, labels=res.labels,
        board_id=sheet.board_id, settle=settle, production_measurement=production,
        conditions=measure_conditions(spec), confound=confound,
        final_check=handcast_final_check(spec, data_store, str(sheet.path)),
        refusals=tuple(refusals), warnings=tuple(warnings), objective=objective)
