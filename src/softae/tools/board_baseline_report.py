"""What ``softae-board`` prints: the pre-cast report, and what a baseline left out.

Split from :mod:`softae.tools.board_baseline` to keep that CLI inside its size budget.
Report only — nothing here gates a cast, and nothing here writes.

Three things this module refuses to let read as ``ok``:

* a channel that was requested (or expected) and has **no** baseline row — printed by
  name as ``NOT RECORDED`` and counted on the verdict line;
* a baseline row whose measurement row is **gone** — unverifiable, excluded;
* a fixture calibration that cannot be read — ``no_reference`` with the reason named.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from softae.analysis.eis import board_baseline as bb
from softae.core import board_registry as reg
from softae.core.channel_spec import format_channel_spec


def _pf(value: float | None) -> str:
    return "     —" if value is None else f"{value * 1e12:+6.2f}"


def fixture_reference(fixture_id: str) -> bb.FixtureReference:
    """The fixture stray as it applies now, or why there is none.

    ``load_calibration`` reads a TOML that does not parse as *absent* (``None``), and one
    that parses but does not build a set raises. Neither may crash a report or read as a
    reference, so both come back unavailable, naming the file — never as "missing" when
    the file is there. Late-bound through the hub so tests can patch the loader.
    """
    from softae.analysis.eis import calibration

    try:
        cal = calibration.load_calibration(fixture_id)
        if cal is None:
            path = calibration.calibration_path(fixture_id)
            if path.exists():
                return bb.FixtureReference(fixture_id, {}, unavailable=(
                    f"fixture calibration '{fixture_id}' unreadable: {path} exists "
                    f"but did not load"))
        return bb.reference_from_calibration(fixture_id, cal, calibration.hardware_hash())
    except Exception as exc:  # noqa: BLE001 - any failure here is "no reference", never ok
        return bb.FixtureReference(fixture_id, {}, unavailable=(
            f"fixture calibration '{fixture_id}' unreadable ({type(exc).__name__}: {exc})"))


def fixture_now_line(rows: list[dict]) -> str:
    """Stored snapshots stand; this says whether the fixture has moved since."""
    parts = []
    for fixture in sorted({r["fixture_id"] for r in rows}):
        now = fixture_reference(fixture)
        took = {r["fixture_created_at"] for r in rows if r["fixture_id"] == fixture}
        if now.unavailable:
            parts.append(f"{fixture} now: {now.unavailable}")
        elif took == {None}:
            parts.append(f"{fixture} now: available ({now.created_at}) but there was no "
                         f"reference at acquisition; re-run to compare")
        elif took == {now.created_at}:
            parts.append(f"{fixture} now: unchanged since acquisition ({now.created_at})")
        else:
            moved = [abs(r["fixture_stray_F"] - now.stray_F[r["channel"]])
                     for r in rows if r["fixture_id"] == fixture
                     and r["fixture_stray_F"] is not None and r["channel"] in now.stray_F]
            biggest = f"; stray moved up to {max(moved) * 1e12:.2f} pF" if moved else ""
            parts.append(f"{fixture} now: re-derived since acquisition (now "
                         f"{now.created_at}){biggest}. Verdicts use the stray at acquisition.")
    return "; ".join(parts)


def _print_conditions(rows: list[dict]) -> None:
    temps = [r["temperature_C"] for r in rows if r["temperature_C"] is not None]
    rhs = [r["rh_pv_pct"] for r in rows if r["rh_pv_pct"] is not None]
    t = f"{min(temps):.1f}–{max(temps):.1f} °C" if temps else "unrecorded"
    h = f"{min(rhs):.1f}–{max(rhs):.1f} %" if rhs else "unrecorded"
    print(f"  conditions: stage T {t}; RH {h} "
          f"({len(temps)}/{len(rows)} and {len(rhs)}/{len(rows)} rows recorded)")


def requested_set(conn: Any, label: str, rows: list[dict]) -> tuple[dict[int, str] | None,
                                                                        str]:
    """``(channel -> where it was asked for, note)``; ``None`` when no request is on record.

    The note names runs whose rows are current but which carry no request record (rows
    written before requests were recorded): their requested set is unknown, not empty.
    """
    requests = reg.baseline_requests(conn, label)
    if requests == reg.NO_TABLE or not requests:
        return None, "requested set unknown (no request is recorded for this board)"
    asked: dict[int, str] = {}
    for req in requests:                       # oldest first, so the latest basis wins
        for ch in req["channels"]:
            asked[ch] = f"{req['basis']}, run {req['run_id']}"
    known = {req["run_id"] for req in requests}
    unknown = sorted({r["run_id"] for r in rows if r["run_id"] and r["run_id"] not in known})
    note = f"requested set unknown for run(s) {', '.join(unknown)}" if unknown else ""
    return asked, note


def _verdict_line(counts: dict[str, int], extras: list[str], asked: dict | None,
                  missing: list[int]) -> str:
    parts = [f"{k} {n}" for k, n in counts.items() if n] + extras
    if asked is None:
        tail = "; not recorded: unknown (requested set unknown)"
    else:
        parts.append(f"not recorded {len(missing)}")
        tail = f" (of {len(asked)} requested)"
    return f"  verdicts: {', '.join(parts) or 'none'}{tail}"


def print_report(conn: Any, board: reg.Board, *, history: bool = False,
                 not_recorded: Mapping[int, str] | None = None) -> int:
    """Print the report; returns how many requested channels have no baseline row.

    *not_recorded* is a caller's sharper reason per channel (a run knows "requested, no
    measurement"); a channel in it that still has an earlier current row is printed too,
    so a hole in today's sweep is not hidden by yesterday's.
    """
    rows = reg.baseline_rows(conn, board.label)
    rows = [] if rows == reg.NO_TABLE else rows
    asked, note = requested_set(conn, board.label, rows)
    present = {r["channel"] for r in rows}
    missing = sorted(set(asked or ()) - present)
    detail = dict(not_recorded or {})
    if not rows and asked is None:
        print(f"No baseline recorded for {board.label!r}.")
        return 0
    gone = [r for r in rows if r["measurement_missing"]]
    invalid = [r for r in rows if not r["measurement_missing"]
               and r["invalid_reason"] is not None]
    valid = [r for r in rows if not r["measurement_missing"] and r["invalid_reason"] is None]
    result = bb.assess(bb.BaselineInput(r["channel"], r["c_bare_F"], bool(r["usable"]),
                                        r["fixture_stray_F"], r["reference_note"])
                       for r in valid)
    by_ch = {r["channel"]: r for r in valid}
    print(f"Board {board.label!r} ({board.pcb_name}): bare-board open baseline, "
          f"method {bb.METHOD}, departs when |d| > {bb.DEPARTURE_THRESHOLD_F * 1e12:g} pF "
          f"(provisional). Report only — nothing is gated.")
    print("   ch  #meas   C_bare  C_stray        r        d  verdict   (pF)")
    for v in result.channels:
        mid = by_ch[v.channel]["measurement_id"]
        c = "     —" if v.c_bare_F is None else f"{v.c_bare_F * 1e12:6.2f}"
        s = "     —" if v.stray_F is None else f"{v.stray_F * 1e12:6.2f}"
        tail = f"  {v.detail}" if v.detail else ""
        print(f"  {v.channel:>3}  #{mid:<5} {c}   {s}   {_pf(v.r_F)}   {_pf(v.d_F)}  "
              f"{v.verdict}{tail}")
    for r in invalid:
        print(f"  {r['channel']:>3}  #{r['measurement_id']:<5} marked invalid "
              f"({r['invalid_reason']!r}) — excluded")
    for r in gone:
        print(f"  {r['channel']:>3}  #{r['measurement_id']:<5} measurement row missing — "
              f"baseline unverifiable, excluded")
    for ch in sorted(set(missing) | set(detail)):
        why = detail.get(ch) or f"{(asked or {}).get(ch, 'requested')}; no baseline row"
        earlier = ("; an earlier sweep's row is still current" if ch in present else "")
        print(f"  NOT RECORDED: ch{ch} ({why}){earlier}")
    offset = ("not taken (too few referenced channels)" if result.offset_F is None
              else f"{result.offset_F * 1e12:+.2f} pF")
    print(f"  board offset m: {offset}")
    extras = ([f"invalid {len(invalid)}"] if invalid else []) + (
        [f"measurement missing {len(gone)}"] if gone else [])
    print(_verdict_line({k: n for k, n in result.counts().items() if n}, extras, asked,
                        missing))
    if note:
        print(f"  {note}")
    for verdict in (bb.DEPARTS, bb.UNUSABLE_OPEN, bb.NO_REFERENCE, bb.UNCENTRED):
        if result.named(verdict):
            print(f"  {verdict}: ch{format_channel_spec(result.named(verdict))}")
    if missing:
        print(f"  not recorded: ch{format_channel_spec(missing)}")
    if valid:
        _print_conditions(valid)
        print(f"  {fixture_now_line(valid)}")
    _print_superseded(conn, board, history)
    return len(missing)


def run_not_recorded(channels: Iterable[int], rows: list[dict], baselines: list,
                     unreadable: list[int]) -> dict[int, str]:
    """Requested channels that produced no baseline row in this run, with the reason."""
    done = {b.channel for b in baselines}
    by_ch: dict[int, list[dict]] = {}
    for r in rows:
        by_ch.setdefault(int(r["channel"]), []).append(r)
    out: dict[int, str] = {}
    for ch in sorted(set(channels) - done):
        measured = by_ch.get(ch, [])
        ids = ", ".join(f"#{r['measurement_id']}" for r in measured)
        if not measured:
            out[ch] = "requested, no measurement"
        elif any(r["measurement_id"] in unreadable for r in measured):
            out[ch] = f"measured {ids}, spectrum unreadable"
        else:
            out[ch] = f"measured {ids}, marked invalid"
    return out


def adopt_coverage(run: Any, rows: list[dict], expected: set[int] | None,
                   basis: str) -> dict[int, str]:
    """Say what an adopted run covers; the expected channels it does not, by reason."""
    status = run["status"]
    print(f"  run {run['run_id']}: status '{status}'"
          f"{'' if status == 'done' else ' (not done: the run may be partial)'}")
    present = sorted({int(r["channel"]) for r in rows})
    print(f"  channels in run: {len(present)} (ch{format_channel_spec(present)})")
    if expected is None:
        print(f"  expected set unknown ({basis}): a hole cannot be named; only the "
              f"channels above are recorded")
        return {}
    return {ch: f"{basis}; not in run {run['run_id']}"
            for ch in sorted(expected - set(present))}


def _print_superseded(conn: Any, board: reg.Board, history: bool) -> None:
    all_rows = reg.baseline_rows(conn, board.label, include_superseded=True)
    if all_rows == reg.NO_TABLE:
        return
    superseded = [r for r in all_rows if r["superseded_at"] is not None]
    if superseded:
        print(f"  superseded rows kept as drift record: {len(superseded)}"
              f"{'' if history else ' (--history lists them)'}")
    for r in superseded if history else ():
        print(f"    ch{r['channel']} #{r['measurement_id']} C_bare {_pf(r['c_bare_F'])} pF, "
              f"recorded {r['created_at']}, superseded {r['superseded_at']}")


__all__ = ["adopt_coverage", "fixture_now_line", "fixture_reference", "print_report",
           "requested_set", "run_not_recorded"]
