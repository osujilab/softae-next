"""Text formatting for the run summary (spec ``docs/SubAgent docs/run_summary.md``).

Pure functions over the :class:`~softae.core.run_summary.RunSummary` the collector
builds: nothing here reads a store or a file, so the golden test exercises exactly
the strings the finish hook and the CLI write.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from softae.analysis.equilibration import EXCLUDED_SPECTATED
from softae.analysis.settle_spectate import cadence_words
from softae.core.composition_axes import _slug  # the key's own slug rule
from softae.core.settle_roles import describe_record

if TYPE_CHECKING:  # pragma: no cover
    from softae.core.formulation import ChemicalCatalog
    from softae.core.run_summary import RunSummary, WellSummary

DASH = "—"
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_KIND_LABEL = {"value": "Value", "upper_bound": "Upper bound", "lower_bound": "Lower bound"}
_PREFIX = {"upper_bound": "≤ ", "lower_bound": "≥ "}
_FRACTION_BASIS = {"volume": "dried vol. fraction", "mass": "dried mass fraction"}

CSV_HEAD = ("well", "iteration", "sample_uuid")
CSV_TAIL = (
    "kind", "reported_S_per_cm", "lower_S_per_cm", "admitted", "regime", "regime_reason",
    "basis", "R_film_ohm", "measurement_id", "spectrum_path", "n_points", "n_nonfinite",
    "n_above_z_max", "max_abs_Z_ohm", "z_max_ohm", "stage_temp_sp_C", "stage_temp_pv_C",
    "rh_sp_pct", "rh_pv_pct", "read_at_utc", "certification", "well_verdict",
    "settle_excluded", "calibration_state", "calibration_hash", "notes")


def scientific(value: float, sig_figs: int) -> str:
    """``4.95 ×10⁻⁶``: the mantissa rounds first, so a carry renormalises the exponent."""
    mantissa, exponent = f"{value:.{sig_figs - 1}e}".split("e")
    return f"{mantissa} ×10{str(int(exponent)).translate(_SUPERSCRIPT)}"


def format_sigma(value: float | None, kind: str | None) -> str:
    """One conductivity cell: 3 significant figures for a value, 2 for a bound (Q7)."""
    if value is None or kind is None:
        return DASH
    return _PREFIX.get(kind, "") + scientific(value, 3 if kind == "value" else 2)


def kind_label(kind: str | None) -> str:
    return _KIND_LABEL.get(kind or "", "Not measured")


def format_composition(key: str, value: Any) -> str:
    """Exact zero bare; a dried fraction padded to two decimals; anything else ``:g``."""
    if value is None:
        return DASH
    value = float(value)
    if value == 0.0:
        return "0"
    text = f"{value:g}"
    if not key.startswith("driedfrac_") or "e" in text:
        return text
    decimals = len(text.split(".")[1]) if "." in text else 0
    return f"{value:.2f}" if decimals < 2 else text


def _label(catalog: "ChemicalCatalog | None", name: str) -> str:
    """The catalog row's label for an exact name; any other name is kept as given."""
    if catalog is not None and name in catalog.list_names():
        return catalog.get(name).display_name
    return name


def _decode(catalog: "ChemicalCatalog | None", fragment: str) -> str | None:
    """A key fragment back to a catalog name by slug, else ``None`` (lossy, §3.8)."""
    for name in (catalog.list_names() if catalog is not None else []):
        if _slug(name) == fragment:
            return name
    return None


def composition_header(key: str, axis: dict[str, Any] | None,
                       catalog: "ChemicalCatalog | None") -> str:
    """Column header for one composition parameter, labelled through the catalog."""
    if axis is not None:
        kind, a, b = axis.get("kind"), str(axis.get("a", "")), str(axis.get("b", ""))
        if kind == "dried_fraction":
            basis = _FRACTION_BASIS.get(str(axis.get("basis", "volume")), "dried fraction")
            return f"{_label(catalog, a)} ({basis})"
        if kind == "molar_ratio":
            return f"{_label(catalog, a)}:{_label(catalog, b)} (molar ratio)"
        if kind == "concentration":
            return f"{_label(catalog, a)} (concentration)"
        return key
    prefix, _, rest = key.partition("_")
    if prefix in ("driedfrac", "conc"):
        name = _decode(catalog, rest) or rest.replace("_", " ")
        suffix = "dried fraction" if prefix == "driedfrac" else "concentration"
        return f"{_label(catalog, name)} ({suffix})"
    if prefix == "ratio":
        parts = rest.split("_")
        splits = [(_decode(catalog, "_".join(parts[:i])), _decode(catalog, "_".join(parts[i:])))
                  for i in range(1, len(parts))]
        found = [(a, b) for a, b in splits if a and b]
        if len(found) == 1:
            a, b = found[0]
            return f"{_label(catalog, a)}:{_label(catalog, b)} (molar ratio)"
    return key


def _span(values: list[float], fmt: str) -> str:
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f"{lo}–{hi}"


def _utc(text: str) -> datetime:
    stamp = datetime.fromisoformat(text)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def conditions_line(reads: list[dict[str, Any]]) -> str:
    """The range over the production reads' ``conditions`` rows (Q1), as in §1."""
    reads = [r for r in reads if r and r.get("timestamp")]
    if not reads:
        return "Conditions at the reads: not recorded."
    times = sorted(_utc(r["timestamp"]) for r in reads)
    first, last = times[0], times[-1]
    when = first.strftime("%Y-%m-%d %H:%M")
    if last.date() != first.date():
        when += "–" + last.strftime("%Y-%m-%d %H:%M")
    elif last.strftime("%H:%M") != first.strftime("%H:%M"):
        when += "–" + last.strftime("%H:%M")
    n = len(reads)

    def part(pv_key: str, sp_key: str, unit: str) -> str:
        pv = [float(r[pv_key]) for r in reads if r.get(pv_key) is not None]
        sp = [float(r[sp_key]) for r in reads if r.get(sp_key) is not None]
        text = f"{_span(pv, '.1f')}{unit}" if pv else f"{DASH}{unit}"
        return text + (f" (setpoint {_span(sp, 'g')})" if sp else "")

    return (f"Conditions at the reads ({when} UTC, {n} read{'s' if n != 1 else ''}): "
            f"stage {part('stage_temp_pv_C', 'stage_temp_sp_C', ' °C')}, "
            f"{part('rh_pv_pct', 'rh_sp_pct', ' %RH')}.")


def ceiling_cell(well: "WellSummary") -> str:
    if well.channel == 0 or (well.measurement_id is None and well.observation is None):
        return DASH
    if well.n_above is None:
        return "Unknown"
    return "No" if well.n_above == 0 else f"Yes ({well.n_above} of {well.n_points} points)"


def _row(cells: list[str]) -> str:
    """One Markdown table row; a ``|`` inside a cell (a catalog label, say) is escaped."""
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def param_value(summary: "RunSummary", well: "WellSummary", key: str) -> Any:
    """*well*'s value for a rendered *key*: its own key, or the first alias it carries."""
    for name in summary.aliases.get(key, (key,)):
        if name in well.params:
            return well.params[name]
    return None


#: Columns that render only when some well fills them: (header, CSV name, attribute).
#: Method is a multi-source read's; Read and Pool a re-read's (spec sec. 3.6).
_OPTIONAL = (("Method", "method", "method"), ("Read", "read", "read"),
             ("Pool", "pool", "pool"))


def optional_columns(summary: "RunSummary") -> list[tuple[str, str, str]]:
    return [c for c in _OPTIONAL if any(getattr(w, c[2]) for w in summary.wells)]


def table_lines(summary: "RunSummary") -> list[str]:
    extra = optional_columns(summary)
    heads = ["Well", *(head for head, _csv, _attr in extra),
             *(summary.headers[k] for k in summary.param_keys), "Conductivity (S/cm)",
             "Kind", "Above instrument ceiling?"]
    lines = [_row(heads), "|" + "---|" * len(heads)]
    for w in summary.wells:
        lines.append(_row([w.well, *(getattr(w, attr) or DASH for _h, _c, attr in extra),
                           *(format_composition(k, param_value(summary, w, k))
                             for k in summary.param_keys),
                           format_sigma(w.reported, w.kind), kind_label(w.kind),
                           ceiling_cell(w)]))
    return lines


def _ceiling_line(summary: "RunSummary") -> str:
    if summary.z_max_ohm is None:
        return (f"Instrument |Z| ceiling: unknown ({summary.z_max_reason}); "
                "the ceiling column reads Unknown.")
    return (f"Instrument |Z| ceiling: {scientific(summary.z_max_ohm, 4)} Ω "
            "(`[eis.instrument] z_max_ohm` in this run's `config_snapshot.toml`).")


def render_markdown(summary: "RunSummary", *, origin: str, version: str,
                    generated_at: datetime | None = None) -> str:
    stamp = (generated_at or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    finished = (f"finished {_utc(summary.finished_at).strftime('%Y-%m-%d %H:%M')} UTC"
                if summary.finished_at else "not finished")
    board = summary.board or "unknown"
    pcb = f" ({summary.pcb_name})" if summary.pcb_name else ""
    header = (f"Mode `{summary.mode}` · status {summary.status} · {finished} · board "
              f"{board}{pcb} · {summary.n_closed} of {summary.n_cast} wells closed")
    reads = [w.conditions for w in summary.wells if w.channel != 0 and w.conditions]
    out = [f"# Run summary — {summary.run_id}", "", header, "", *table_lines(summary), "",
           conditions_line(reads), "", _ceiling_line(summary), "", "## Notes", ""]
    out += [f"{i}. {note}" for i, note in enumerate(summary.notes, 1)] or ["None."]
    out += ["", "## Sources", "", *(f"- {s}" for s in summary.sources), "",
            f"generated {stamp} by softae {version} ({origin})", ""]
    return "\n".join(out)


def _wells(wells: list["WellSummary"]) -> str:
    return ("well " if len(wells) == 1 else "wells ") + ", ".join(w.well for w in wells)


def _calibrations(obs: dict[str, Any]) -> list[Any]:
    """``observation_json.calibration`` as a list: one record, several (per fit), or none."""
    cal = obs.get("calibration")
    return cal if isinstance(cal, list) else ([cal] if cal else [])


def _calibration_note(observed: list["WellSummary"]) -> str | None:
    groups: dict[tuple[str, str], list] = {}
    for w in observed:
        for c in _calibrations(w.observation):
            if c:
                key = (str(c.get("calibration_state")), str(c.get("calibration_hash")))
                groups.setdefault(key, []).append(w)
    if not groups:
        return None
    every = len(groups) == 1 and len(next(iter(groups.values()))) == len(observed)
    parts = [f"{state}, hash {h} ({'all wells' if every else _wells(ws)})"
             for (state, h), ws in groups.items()]
    return "Calibration " + "; ".join(parts) + "."


def run_notes(wells: list["WellSummary"], settle: list[dict], adoption: dict | None) -> list[str]:
    """The numbered notes (§3.7): qualifiers the five-column table does not carry."""
    notes: list[str] = []
    observed = [w for w in wells if w.observation is not None and w.kind is not None]
    unadmitted = [w for w in observed if not w.observation.get("admitted")]
    if observed and len(unadmitted) == len(observed):
        notes.append(f"No well admitted to the optimizer (admitted = false on all "
                     f"{len(observed)}).")
    elif unadmitted:
        notes.append(f"Not admitted to the optimizer: {_wells(unadmitted)}.")
    values = [w for w in unadmitted if w.kind == "value"]
    if values:
        regimes = ", ".join(sorted({str(w.observation.get("regime") or "?") for w in values}))
        notes.append(f"{_wells(values).capitalize()}: values not admitted (regime {regimes}).")
    for s in settle:
        rh = "; RH-limited" if s.get("rh_limited") else ""
        notes.append(f"Settle: {s.get('settle_outcome')}, {s.get('n_rounds')} rounds, "
                     f"{float(s.get('held_s') or 0):.0f} s held{rh}.")
        if s.get("spectated_by_channel"):
            notes.append(spectated_note(s))
    if adoption and adoption.get("settle_roles"):
        notes.append("Settle roles, as declared for this run: "
                     f"{describe_record(adoption['settle_roles'])}.")
    for w in wells:
        if w.settle_excluded and w.settle_excluded != EXCLUDED_SPECTATED:
            cert = f", yet its production read is certified `{w.certification}`" \
                if w.certification else ""
            notes.append(f"Well {w.well} excluded from settle ({w.settle_excluded}){cert}.")
    anneal = (adoption or {}).get("anneal") or {}
    actual, spec = anneal.get("actual_hold_s"), anneal.get("spec_hold_s")
    if actual is not None and spec is not None and round(actual) != round(spec):
        notes.append(f"Anneal deviation: {actual:.0f} s actual hold vs {spec:.0f} s spec "
                     f"({anneal.get('source', 'unstated source')}).")
    if adoption and adoption.get("sources"):
        notes += source_notes(wells, adoption)
    elif adoption and adoption.get("adopted_from"):
        notes.append(f"Adopted from `{adoption['adopted_from']}`.")
    if adoption and adoption.get("reread"):
        notes += reread_notes(adoption)
    cal = _calibration_note(observed)
    notes += [cal] if cal else []
    notes += [f"{f'Well {w.well}' if w.channel else w.well.capitalize()}: {n}."
              for w in wells for n in w.notes]
    return notes


def source_notes(wells: list["WellSummary"], adoption: dict) -> list[str]:
    """A multi-source read: who cast what, and the one cure every well shared."""
    counts: dict[str, int] = {}
    for w in wells:
        counts[w.method] = counts.get(w.method, 0) + 1
    parts = [f"`{s.get('run_id')}` ({s.get('method') or '?'}, "
             f"{counts.get(s.get('method') or '', 0)})" for s in adoption["sources"]]
    notes = ["Adopted from " + " and ".join(parts) + "."]
    anneal = adoption.get("anneal") or {}
    if not anneal:
        return notes
    held = anneal.get("actual_hold_s")
    hold = "unknown" if held is None else f"{float(held):.0f} s"
    target = anneal.get("target_C")
    at = "" if target is None else f" at {float(target):g} °C"
    text = (f"Anneal: campaign `{adoption.get('anneal_run_id')}`, hold {hold}{at} "
            f"({anneal.get('source', 'unstated source')}), applies to all {len(wells)} wells")
    hand = [w for w in adoption.get("wells") or [] if w.get("method") == "hand"]
    starts = [t for t in (_utc_or_none(w.get("cast_started_at")) for w in hand) if t]
    ends = [t for t in (_utc_or_none(w.get("cast_ended_at")) for w in hand) if t]
    ramp = next((_utc_or_none(s.get("anneal_started_at")) for s in adoption["sources"]
                 if s.get("anneal_started_at")), None)
    if starts and ends:
        text += (f"; hand wells cast {min(starts).strftime('%H:%M')}–"
                 f"{max(ends).strftime('%H:%M')} UTC")
        if ramp is not None:
            lead = (ramp - max(ends)).total_seconds() / 60.0
            text += f", {lead:.0f} min before the ramp"
    return notes + [text + "."]


def well_ranges(channels: list[int]) -> str:
    """``1-16`` / ``1-3, 5``: consecutive wells collapsed."""
    runs: list[list[int]] = []
    for ch in sorted(set(channels)):
        if runs and ch == runs[-1][-1] + 1:
            runs[-1].append(ch)
        else:
            runs.append([ch])
    return ", ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs)


def _well_word(channels: list[int]) -> str:
    return ("Well " if len(channels) == 1 else "Wells ") + well_ranges(channels)


def spectated_note(settle: dict) -> str:
    """One note for every spectated well of a settle phase (spec sec. 3.4)."""
    records = {int(ch): rec for ch, rec in settle["spectated_by_channel"].items()}
    every = int(settle.get("spectate_every", 1))
    head = f"{_well_word(list(records))} spectated {cadence_words(every)}"
    if every == 0:
        return (f"{head} (round 0), not in the settle gate; one settle point by design, "
                f"no spectator word.")
    planned = [i for i in range(int(settle.get("n_rounds") or 0)) if i % every == 0]
    by_word: dict[str, list[int]] = {}
    for ch, rec in records.items():
        by_word.setdefault(rec.get("spectator_word") or "no word", []).append(ch)
    words = "; ".join(f"{word} {well_ranges(chs)}" for word, chs in sorted(by_word.items()))
    return (f"{head} (rounds {', '.join(map(str, planned))}), not in the settle gate; "
            f"spectator words: {words}.")


def read_label(record: dict) -> str:
    """The Read cell: ``first``, or ``re-read (anneal N)`` with N the well's anneal count."""
    if not record.get("reread_of"):
        return "first"
    return f"re-read (anneal {len(record.get('anneals') or [])})"


def altered_note(altered: dict) -> str:
    """An altered well's note: not poolable, and why (spec sec. 3.5)."""
    ids = ", ".join(str(i) for i in altered.get("evidence_measurement_ids") or [])
    evidence = f"; evidence measurement(s) {ids}" if ids else ""
    return (f"altered {altered.get('at', 'at an unstated time')} "
            f"({altered.get('note', 'no note')}); not poolable, σ printed with the cell "
            f"constant unknown{evidence}")


def reread_notes(adoption: dict) -> list[str]:
    """A re-read: which wells, their first read, their recorded anneals; and the caveat."""
    groups: dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]] = {}
    for w in adoption.get("wells") or []:
        if w.get("reread_of"):
            key = (tuple(w["reread_of"]), tuple(str(a.get("run")) for a in w.get("anneals") or []))
            groups.setdefault(key, []).append(int(w["channel"]))
    notes = []
    for (reads, anneals), channels in groups.items():
        notes.append(f"{_well_word(channels)} re-read; first read "
                     f"{', '.join(f'`{r}`' for r in reads)}; anneals recorded by runs: "
                     f"{' then '.join(f'`{a}`' for a in anneals) or 'none'}.")
    return notes + ["By-sample queries must split on run: this run re-reads sample ids "
                    "that an earlier run also read."]


def _utc_or_none(text: Any) -> datetime | None:
    try:
        return _utc(str(text)) if text else None
    except ValueError:
        return None


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def csv_fields(well: "WellSummary", z_max_ohm: float | None) -> dict[str, Any]:
    """The :data:`CSV_TAIL` values for one well, at full precision."""
    obs, cond = well.observation or {}, well.conditions or {}
    cals = _calibrations(obs)

    def joined(key: str) -> str | None:
        return "|".join(str((c or {}).get(key) or "") for c in cals) if cals else None

    return {**{k: obs.get(k) for k in ("kind", "admitted", "regime", "regime_reason",
                                       "basis", "R_film_ohm")},
            "reported_S_per_cm": obs.get("reported"), "lower_S_per_cm": obs.get("lower"),
            "measurement_id": well.measurement_id, "spectrum_path": well.spectrum_path,
            "n_points": well.n_points, "n_nonfinite": well.n_nonfinite,
            "n_above_z_max": well.n_above, "max_abs_Z_ohm": well.max_abs_z,
            "z_max_ohm": z_max_ohm, "read_at_utc": cond.get("timestamp"),
            **{k: cond.get(k) for k in ("stage_temp_sp_C", "stage_temp_pv_C",
                                        "rh_sp_pct", "rh_pv_pct")},
            "certification": well.certification, "well_verdict": well.well_verdict,
            "settle_excluded": well.settle_excluded,
            "calibration_state": joined("calibration_state"),
            "calibration_hash": joined("calibration_hash"), "notes": "; ".join(well.notes)}


def render_csv(summary: "RunSummary") -> str:
    """One row per well at full precision (``repr`` floats)."""
    keys = list(summary.param_keys)
    extra = optional_columns(summary)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([*CSV_HEAD, *(name for _h, name, _a in extra), *keys,
                     *(f"{k}_label" for k in keys), *CSV_TAIL])
    for w in summary.wells:
        row = csv_fields(w, summary.z_max_ohm)
        writer.writerow([_cell(w.well), _cell(w.iteration), _cell(w.sample_uuid),
                         *(_cell(getattr(w, attr)) for _h, _n, attr in extra),
                         *(_cell(param_value(summary, w, k)) for k in keys),
                         *(summary.headers[k] for k in keys),
                         *(_cell(row.get(name)) for name in CSV_TAIL)])
    return buf.getvalue()
