"""``softae-board`` — register physical boards and record their bare-board open baselines.

A baseline is a reference for **one plate** once it is filled, never a fixture
calibration (``board_baseline_spec.md``). Report only: nothing here gates a cast::

    softae-board register --board B7 [--pcb SoftAE_EIS_4Stripe] [--note "..."]
    softae-board list
    softae-board run --board B7 --channels 1-32          # interlock + jumper question
    softae-board report --board B7 [--history]
    softae-board adopt --run <run_id> --board B7 --reason "..."
    softae-board retire --board B7 [--reason "..."]
    softae-board assign --board B7 --board-id 3         # name a board id already reached

A bad sweep is marked with ``softae-commission invalidate --ids ...`` (the one
invalidation column); ``report`` names it and leaves it out. A channel requested but
never recorded is named ``NOT RECORDED`` and counted, and ``run``/``adopt`` then exit
non-zero. ``adopt`` also rescues a finished ``run`` whose baseline write failed (rows
already ``board_open`` under the configured fixture, none backing a baseline). Also
runnable as ``python -m softae.tools.board_baseline``; printing is in
:mod:`softae.tools.board_baseline_report`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections import Counter
from typing import Any

import structlog

from softae.core import board_registry as reg
from softae.core.channel_spec import format_channel_spec
from softae.core.hardware_safety import ARM_ENV_VAR, HardwareNotArmedError
from softae.errors import AbortedError
from softae.tools import add_verbosity_flag, configure_logging, run_finalizer, use_utf8_console
from softae.tools import board_baseline_report as rpt
from softae.tools.commission import (
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    _default_fixture,
    _describe_sweep,
    _open_store,
    _parse_or_refuse,
    _read_spectrum,
    _resolve_preset,
    _write_sweep_scripts,
)
from softae.workflows.board_baseline import (
    BOARD_OPEN_ROLE,
    DEFAULT_PRESET,
    MIN_BAND_POINTS,
    band_points,
    baseline_rows_for,
    build_board_baseline_workflow,
)

logger = structlog.get_logger(__name__)

#: Another live process holds the rig; same code as ``softae-campaign`` / ``env-hold``.
EXIT_BUSY = 4

#: ``<kind>:<name>`` of this tool's rig claim (rig_session's ``what`` grammar).
CLAIM_KIND = "board_baseline"


def _board_or_refusal(conn: Any, label: str) -> tuple[reg.Board | None, str]:
    """The in-service board for *label*, or the reason it cannot be used."""
    if not reg.has_tables(conn):
        return None, ("this store has no board registry yet (unknown). Register the "
                      f"plate first: softae-board register --board {label!r}")
    board = reg.lookup_board(conn, label)
    if board is None:
        return None, (f"no board registered as {label!r}. Registering is a separate "
                      f"step so a typo cannot mint a board.")
    if not board.in_service:
        return None, f"{board.label!r} was retired at {board.retired_at}"
    return board, ""


def _store(args: Any) -> Any:
    store, _project = _open_store(args)
    # First, on every path: --project defaults to the production store.
    print(f"store: {store.project_dir}", flush=True)
    return store


# ── register / list / retire ─────────────────────────────────────────────────

def _cmd_register(args) -> int:
    try:
        pcb = reg.resolve_pcb(args.pcb)     # before the store: a typo opens no project
    except reg.BoardRegistryError as exc:
        print(f"--pcb {exc}", file=sys.stderr)
        return EXIT_FAILED
    store = _store(args)
    try:
        board = reg.register_plate(store._conn, args.board, pcb, args.note or "")
    except reg.BoardRegistryError as exc:
        print(f"Refused: {exc}. Nothing was changed.", file=sys.stderr)
        return EXIT_FAILED
    finally:
        store.close()
    print(f"Registered {board.label!r} ({board.pcb_name}) at {board.registered_at}.")
    return EXIT_OK


def _cmd_list(args) -> int:
    store = _store(args)
    try:
        boards = reg.list_boards(store._conn)
        if boards == reg.NO_TABLE:
            print("No board registry in this store: board identity is unknown here.")
            return EXIT_OK
        if not boards:
            print("Board registry exists; no board is registered.")
            return EXIT_OK
        for b in boards:
            rows = reg.baseline_rows(store._conn, b.label)
            state = "in service" if b.in_service else f"retired {b.retired_at}"
            base = (f"baseline: {len(rows)} channel(s), latest {max(r['created_at'] for r in rows)}"
                    if rows else "no baseline recorded")
            print(f"  {b.label:<16} {b.pcb_name:<22} {state:<24} {base}"
                  f"{'  — ' + b.note if b.note else ''}")
    finally:
        store.close()
    return EXIT_OK


def _cmd_retire(args) -> int:
    store = _store(args)
    try:
        board = reg.retire_board(store._conn, args.board, args.reason or "")
    except reg.BoardRegistryError as exc:
        print(f"Refused: {exc}. Nothing was changed.", file=sys.stderr)
        return EXIT_FAILED
    finally:
        store.close()
    print(f"Retired {board.label!r} at {board.retired_at}; its baselines are kept.")
    return EXIT_OK


def _cmd_assign(args) -> int:
    store = _store(args)
    try:
        board = reg.assign_label(store, args.board, args.board_id)
    except reg.BoardRegistryError as exc:
        print(f"Refused: {exc}. Nothing was changed.", file=sys.stderr)
        return EXIT_FAILED
    finally:
        store.close()
    print(f"Board {args.board_id} is now named {board.label!r}.")
    return EXIT_OK


# ── report ───────────────────────────────────────────────────────────────────

def _cmd_report(args) -> int:
    store = _store(args)
    try:
        if not reg.has_tables(store._conn):
            print("Unknown: this store has no board registry.", file=sys.stderr)
            return EXIT_FAILED
        board = reg.lookup_board(store._conn, args.board)
        if board is None:
            print(f"No board registered as {args.board!r}.", file=sys.stderr)
            return EXIT_FAILED
        # A read: exit 0 even with holes; the verdict line carries "not recorded N".
        rpt.print_report(store._conn, board, history=args.history)
        return EXIT_OK
    finally:
        store.close()


# ── shared write: spectra -> baseline rows ───────────────────────────────────

def _run_rows(store: Any, run_id: str) -> list[dict]:
    """Every ``board_open`` row of *run_id*, valid or not."""
    return [dict(r) for r in store._conn.execute(
        "SELECT measurement_id, channel, invalid_reason, eis_file_path FROM measurements "
        "WHERE run_id = ? AND role = ? ORDER BY measurement_id", (run_id, BOARD_OPEN_ROLE))]


def _record_run_baselines(store: Any, run_id: str, board: reg.Board, fixture: str,
                          rows: list[dict]) -> tuple[list, list[int]] | None:
    """Write the run's baseline rows; ``None`` when that failed, after saying what exists.

    The sweep's measurement rows are already committed by then, so a failure here would
    otherwise leave ``board_open`` rows no command reads. ``adopt`` rescues them.
    """
    valid = [r for r in rows if r["invalid_reason"] is None]
    try:
        baselines, unreadable = baseline_rows_for(
            store, valid, board.label, rpt.fixture_reference(fixture),
            read_spectrum=_read_spectrum)
        reg.ensure_tables(store._conn)
        with store._conn:
            reg.insert_baselines(store._conn, baselines)
    except Exception as exc:  # noqa: BLE001 - every failure leaves the same state to name
        ids = [r["measurement_id"] for r in rows]
        print(f"\n  ! Writing the baseline rows failed: {type(exc).__name__}: {exc}\n"
              f"    Run {run_id} (finished) holds {len(ids)} '{BOARD_OPEN_ROLE}' measurement "
              f"row(s){f' #{format_channel_spec(ids)}' if ids else ''}; NO baseline rows "
              f"were written for them.\n    Rescue, once the cause is fixed:\n"
              f"      softae-board adopt --run {run_id} --board \"{board.label}\" "
              f"--reason \"baseline write failed after the sweep\"", file=sys.stderr)
        return None
    if unreadable:
        print(f"  ! spectra unreadable, no baseline row: #{format_channel_spec(unreadable)}",
              file=sys.stderr)
    return baselines, unreadable


# ── run ──────────────────────────────────────────────────────────────────────

def _jumper_and_hardware(args) -> int | None:
    """The commission ``run`` prompt rules; ``None`` to proceed, else the exit code."""
    if args.yes and args.electrode_mode is None:
        print("--yes cannot answer the jumper question. Skipping the prompt is not\n"
              "  confirming the jumper: pass --electrode-mode two to assert it, or drop\n"
              "  --yes and answer at the prompt.", file=sys.stderr)
        return EXIT_FAILED
    if args.yes:
        return None
    try:
        reply = input("Is the bare board in place? [y/N] ").strip().lower()
    except EOFError:
        reply = ""
    if reply not in ("y", "yes"):
        print("Declined — nothing measured.")
        return EXIT_DECLINED
    if args.electrode_mode is None:
        try:
            jumper = input("Is RE tied to CE (two-electrode)? [y/N] ").strip().lower()
        except EOFError:
            jumper = ""
        if jumper not in ("y", "yes"):
            print("Declined — an open read floats RE unless it is tied to CE, and the\n"
                  "  store refuses a board_open row that is not two-electrode.",
                  file=sys.stderr)
            return EXIT_DECLINED
        args.electrode_mode = "two"
    return None


def _cmd_run(args) -> int:
    from softae.workflows.workflow_executor import WorkflowExecutor

    channels = _parse_or_refuse("--channels", args.channels)
    if channels is None:
        return EXIT_FAILED
    resolved = _resolve_preset(args.preset)
    if resolved is None:
        return EXIT_FAILED
    preset, sweep = resolved
    n_band = band_points(sweep.f_hi, sweep.f_lo_mHz / 1000.0, sweep.npts)
    if n_band < MIN_BAND_POINTS:
        print(f"--preset {preset} puts {n_band} point(s) in 100 Hz–10 kHz; a baseline "
              f"needs {MIN_BAND_POINTS}.", file=sys.stderr)
        return EXIT_FAILED

    store = _store(args)
    try:
        board, why = _board_or_refusal(store._conn, args.board)
        if board is None:
            print(f"Refused: {why}. Nothing measured.", file=sys.stderr)
            return EXIT_FAILED
        print(f"Board baseline: {board.label!r} on ch{format_channel_spec(channels)}")
        print(f"  fixture: {args.fixture}   sweep: {_describe_sweep(preset, sweep)} "
              f"({n_band} points read)")
        print("  JUMPER: tie RE to CE at the connector (two-electrode sensing).")
        declined = _jumper_and_hardware(args)
        if declined is not None:
            return declined
        return _acquire(args, store, board, channels, preset, sweep, WorkflowExecutor)
    finally:
        store.close()


def _acquire(args, store, board, channels, preset, sweep, executor_cls) -> int:
    from softae.core.hardware_safety import assert_hardware_armed
    from softae.core.rig_session import held_rig_session
    from softae.core.run_lock import RunLockHeld, busy_rig_message, foreign_run_lock
    from softae.drivers.factory import create_manager

    try:
        # mock=False forces real drivers and raises when absent: a silently simulated
        # sweep would be recorded as this plate's baseline.
        manager = create_manager(mock=True if args.mock else False)
    except Exception as exc:
        print(f"Could not open the instruments: {exc}. Use --mock without hardware.",
              file=sys.stderr)
        return EXIT_FAILED
    try:
        assert_hardware_armed(manager, action="run the board_open sweep")
    except HardwareNotArmedError as exc:
        print(f"\nHardware is not armed: {exc}\n  Set {ARM_ENV_VAR}=1 in this shell and "
              f"re-run; a headless command must not arm the rig itself.", file=sys.stderr)
        return EXIT_DECLINED
    # The rig is claimed BEFORE any side effect: the sweep scripts (which a live sweep
    # elsewhere reads from the same %TEMP% paths), the run row, the port-open. The
    # executor's own lock comes too late for that: it is taken after connect_all and
    # after start_run. `--mock` claims nothing and is refused over nothing, gated on
    # the tool's own flag as in env_hold and eis_validate. The peek only makes the
    # refusal clean; the claim's exclusive create is what makes it safe.
    if not args.mock and (holder := foreign_run_lock()) is not None:
        return _busy(busy_rig_message(holder, action="This baseline"))
    claim = (contextlib.nullcontext() if args.mock
             else held_rig_session(manager, what=f"{CLAIM_KIND}:{board.label}"))
    try:
        with claim:
            if not _write_sweep_scripts(channels, sweep):
                return EXIT_FAILED
            return _acquire_claimed(args, store, board, channels, preset, manager,
                                    executor_cls)
    except RunLockHeld as held:
        return _busy(busy_rig_message(held.lock, action="This baseline"))


def _busy(message: str) -> int:
    print(f"\n!! NOT STARTING THIS BASELINE — nothing was written.\n\n{message}", flush=True)
    return EXIT_BUSY


def _acquire_claimed(args, store, board, channels, preset, manager, executor_cls) -> int:
    """Start the run, sweep, record. The rig claim is held by the caller."""
    if args.mock:
        print("  ⚠ MOCK — synthetic spectra, recorded to the mock store.")
    wf = build_board_baseline_workflow(board.label, channels, fixture_id=args.fixture)
    run_id = store.start_run(wf.name, mode="board_baseline", eis_preset=preset,
                             annotation=f"{BOARD_OPEN_ROLE} / {board.label}")
    finalize = run_finalizer(store, run_id)
    try:
        # Recorded before the sweep, so a crash mid-sweep still leaves the request on
        # record and `report` names every channel that never arrived.
        reg.ensure_tables(store._conn)
        with store._conn:
            reg.record_request(store._conn, board.label, run_id, channels,
                               f"requested (--channels {format_channel_spec(channels)})")
        try:
            status = _sweep(manager, store, run_id, wf, executor_cls)
        except HardwareNotArmedError as exc:
            finalize("aborted")
            print(f"\nHardware is not armed: {exc}", file=sys.stderr)
            return EXIT_DECLINED
        rows = _run_rows(store, run_id)
        unmeasured = set(channels) - {int(r["channel"]) for r in rows}
        # Finished BEFORE the baseline write: a failed write is rescued by `adopt`,
        # which accepts only a finished run.
        finalize("partial" if status == "done" and unmeasured else status)
    finally:
        finalize("error")
    recorded = _record_run_baselines(store, run_id, board, args.fixture, rows)
    if recorded is None:
        return EXIT_FAILED
    missing = rpt.run_not_recorded(channels, rows, *recorded)
    print(f"\nRecorded run {run_id} ({status}) as role '{BOARD_OPEN_ROLE}': "
          f"{len(channels)} channel(s) requested, {len(channels) - len(missing)} recorded"
          f"{f', {len(missing)} NOT RECORDED' if missing else ''}.\n")
    rpt.print_report(store._conn, board, not_recorded=missing)
    return EXIT_OK if status == "done" and not missing else EXIT_FAILED


def _sweep(manager, store, run_id, wf, executor_cls) -> str:
    """Run the sweep; its outcome as a ``finish_run`` status. Re-raises the interlock.

    ``WorkflowExecutor.run`` returns ``None`` and raises on an unrecoverable step, so a
    failure is an exception here, never a return value. A step can also *succeed* with
    no row (the EIS router logs and swallows its own failures); that hole is caught by
    the caller comparing requested channels with recorded rows, not here.
    """
    async def _go():
        await manager.connect_all()
        try:
            await executor_cls(manager, data_store=store, run_id=run_id).run(wf)
        finally:
            await manager.disconnect_all()

    try:
        asyncio.run(_go())
    except HardwareNotArmedError:
        raise
    except KeyboardInterrupt:
        print("\nInterrupted — recording baselines for the channels already measured.")
        return "interrupted"
    except Exception as exc:  # noqa: BLE001 - recorded, named, and the exit is non-zero
        print(f"\nSweep failed: {type(exc).__name__}: {exc}\n  Recording baselines for "
              f"the channels already measured.", file=sys.stderr)
        return "aborted" if isinstance(exc, AbortedError) else "error"
    return "done"


# ── adopt ────────────────────────────────────────────────────────────────────

class _RowsMoved(Exception):
    """The UPDATE matched fewer rows than the check approved; rolls the call back."""


#: The only rows adoption may re-tag, as SQL: the check and the UPDATE share it.
_ADOPTABLE = ("role = 'blank_open' AND invalid_reason IS NULL AND electrode_mode = 'two' "
              "AND fixture_id IS NOT NULL AND fixture_id != ?")

#: Rescue (B-2): rows a `run` already tagged, whose baseline write failed. Not re-tagged;
#: the no-op UPDATE takes the write lock and counts them, as the re-tag does.
_RESCUABLE = ("role = 'board_open' AND invalid_reason IS NULL AND electrode_mode = 'two' "
              "AND fixture_id = ?")


def _baselined(conn: Any, ids: list[int]) -> dict[int, str]:
    """``measurement_id -> label`` for rows that already back a baseline."""
    if not ids or not reg.has_tables(conn):
        return {}
    return {int(m): str(lab) for m, lab in conn.execute(
        f"SELECT measurement_id, label FROM board_baselines WHERE measurement_id IN "
        f"({', '.join('?' * len(ids))})", ids)}


def _row_refusal(r: dict, fixture: str, rescue: bool, baselined: dict[int, str]) -> list[str]:
    why = []
    if not rescue and r["role"] != "blank_open":
        why.append(f"role '{r['role']}', not blank_open")
    if r["invalid_reason"] is not None:
        why.append(f"marked invalid ({r['invalid_reason']!r})")
    if r["electrode_mode"] != "two":
        why.append(f"electrode_mode '{r['electrode_mode']}', not 'two'")
    if rescue:
        if r["fixture_id"] != fixture:
            why.append(f"board_open under fixture '{r['fixture_id']}', not the "
                       f"configured '{fixture}'")
        if r["measurement_id"] in baselined:
            why.append(f"already the baseline of {baselined[r['measurement_id']]!r}")
    elif r["fixture_id"] is None:
        why.append("no fixture label: derive already reads it for every fixture")
    elif r["fixture_id"] == fixture:
        why.append(f"fixture is the configured '{fixture}': derive reads it as a "
                   f"fixture open")
    return why


def _adoption_refusals(run: Any, rows: list[dict], fixture: str, rescue: bool = False,
                       baselined: dict[int, str] | None = None) -> list[str]:
    if run is None:
        return ["no such run"]
    if run["finished_at"] is None:
        return [f"run is still '{run['status']}' (unfinished): rows may still be arriving"]
    if not rows:
        return ["run has no measurement rows"]
    out = []
    for r in rows:
        why = _row_refusal(r, fixture, rescue, baselined or {})
        if why:
            out.append(f"#{r['measurement_id']} ch{r['channel']}: {'; '.join(why)}")
    return out


def _expected_channels(conn: Any, board: reg.Board, run_id: str) -> tuple[set[int] | None,
                                                                          str]:
    """What an adopted run should cover: its own request if a `run` recorded one, else the
    board type's ``[pcb.*] channels`` (an adoption has no request), else unknown."""
    requests = reg.baseline_requests(conn, board.label)
    for req in [] if requests == reg.NO_TABLE else requests:
        if req["run_id"] == run_id:
            return set(req["channels"]), req["basis"]
    from softae.config import loader

    n = loader.pcb_configs().get(board.pcb_name, {}).get("channels")
    if isinstance(n, int) and n > 0:
        return set(range(1, n + 1)), f"expected by [pcb.{board.pcb_name}] channels = {n}"
    return None, f"[pcb.{board.pcb_name}] declares no channel count"


def _cmd_adopt(args) -> int:
    reason = str(args.reason).strip()
    if not reason:
        print("--reason must say why these rows are this board's baseline.", file=sys.stderr)
        return EXIT_FAILED
    fixture = args.fixture
    store = _store(args)
    try:
        conn = store._conn
        board, why = _board_or_refusal(conn, args.board)
        run = conn.execute("SELECT run_id, status, finished_at FROM experiments "
                           "WHERE run_id = ?", (args.run,)).fetchone()
        rows = [dict(r) for r in conn.execute(
            "SELECT measurement_id, channel, role, fixture_id, electrode_mode, re_connection, "
            "invalid_reason, eis_file_path FROM measurements WHERE run_id = ? "
            "ORDER BY measurement_id", (args.run,))]
        rescue = bool(rows) and all(r["role"] == BOARD_OPEN_ROLE for r in rows)
        baselined = _baselined(conn, [r["measurement_id"] for r in rows])
        refusals = ([why] if board is None else []) + _adoption_refusals(
            run, rows, fixture, rescue, baselined)
        baselines: list = []
        if not refusals:
            baselines, unreadable = baseline_rows_for(
                store, rows, board.label, rpt.fixture_reference(fixture),
                read_spectrum=_read_spectrum)
            refusals = [f"#{m}: spectrum unreadable" for m in unreadable]
        if refusals:
            for line in refusals:
                print(f"  ! {line}", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        return _adopt(store, board, run, rows, baselines, fixture, reason, rescue)
    finally:
        store.close()


def _adopt(store, board, run, rows, baselines, fixture, reason, rescue=False) -> int:
    run_id = run["run_id"]
    ids = [r["measurement_id"] for r in rows]
    spec = format_channel_spec(ids)
    labels = ", ".join(sorted({r["fixture_id"] for r in rows}))
    states = Counter(str(r["re_connection"]) for r in rows)
    print(f"  re_connection: {', '.join(f'{s} ×{n}' for s, n in sorted(states.items()))}")
    if set(states) != {"tied_to_ce"}:
        print("  ! R19: an open read means something only with RE tied to CE (warn only).")
    reg.ensure_tables(store._conn)
    expected, basis = _expected_channels(store._conn, board, run_id)
    missing = rpt.adopt_coverage(run, rows, expected, basis)
    what = (f"already {BOARD_OPEN_ROLE}/{fixture}, no re-tag (rescue of a failed baseline "
            f"write)" if rescue else f"blank_open/{labels} -> {BOARD_OPEN_ROLE}/{fixture}")
    audit = store.start_run(
        "adopt_board_open", mode="commissioning",
        annotation=(f"board_open adopted for {board.label!r} from run {run_id}: "
                    f"{len(ids)} row(s) #{spec}, {what}; reason: {reason}"))
    finalize = run_finalizer(store, audit)
    guard = _RESCUABLE if rescue else _ADOPTABLE
    try:
        with store._conn:      # re-tag, baseline rows and the audit's 'done': all or none
            cur = store._conn.execute(
                f"UPDATE measurements SET role = ?, fixture_id = ? WHERE {guard} "
                f"AND run_id = ? AND measurement_id IN ({', '.join('?' * len(ids))})",
                (BOARD_OPEN_ROLE, fixture, fixture, run_id, *ids))
            if cur.rowcount != len(ids):
                raise _RowsMoved(cur.rowcount)
            reg.insert_baselines(store._conn, baselines)
            if expected is not None:
                reg.record_request(store._conn, board.label, run_id, expected, basis)
            store.finish_run(audit, "done")
    except _RowsMoved as moved:
        finalize("error")
        print(f"  ! {moved.args[0]} of {len(ids)} row(s) still qualified at write time; "
              f"another writer changed the rest.\nNothing was changed.", file=sys.stderr)
        return EXIT_FAILED
    except BaseException:
        finalize("error")
        raise
    logger.warning("board_open_adopted", run_id=run_id, audit_run=audit, label=board.label,
                   measurement_ids=ids, from_fixture=labels, to_fixture=fixture,
                   reason=reason, rescue=rescue)
    done = "recorded (already tagged)" if rescue else "re-tagged"
    print(f"{len(ids)} row(s) {done} {BOARD_OPEN_ROLE}/{fixture} for {board.label!r}; "
          f"recorded as run {audit}.\n")
    rpt.print_report(store._conn, board, not_recorded=missing)
    return EXIT_FAILED if missing else EXIT_OK


# ── entry point ──────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    fixture = _default_fixture()
    p = argparse.ArgumentParser(prog="softae-board", description=(
        "Register physical boards and record their bare-board open baselines "
        "(report only; never a fixture calibration)."))
    add_verbosity_flag(p)
    sub = p.add_subparsers(dest="cmd", required=True)

    def _cmd(name: str, func, help_: str, *, board: bool = True) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=help_)
        if board:
            s.add_argument("--board", required=True,
                           help="the label written on the plate (case-insensitive)")
        s.add_argument("--project", help="project directory (default: [data] project_dir)")
        add_verbosity_flag(s)
        s.set_defaults(func=func)
        return s

    r = _cmd("register", _cmd_register, "register a plate's label")
    r.add_argument("--pcb", help="[pcb.*] board type (default: default_pcb)")
    r.add_argument("--note", default="")
    _cmd("list", _cmd_list, "registered boards and their baselines", board=False)
    rt = _cmd("retire", _cmd_retire, "mark a plate out of service (rows kept)")
    rt.add_argument("--reason", default="")
    asg = _cmd("assign", _cmd_assign,
               "name a board id the store has already reached (backfill)")
    asg.add_argument("--board-id", dest="board_id", type=int, required=True,
                     help="the occupancy board id this plate is")
    rp = _cmd("report", _cmd_report, "the pre-cast report for a board")
    rp.add_argument("--history", action="store_true", help="also list superseded rows")

    run = _cmd("run", _cmd_run, "sweep a bare board (RE tied to CE)")
    run.add_argument("--channels", default="1-32", help='e.g. "1-32" or "1, 3-6"')
    run.add_argument("--fixture", default=fixture, help=f"fixture id (default: {fixture})")
    run.add_argument("--preset", default=DEFAULT_PRESET,
                     help=f"[eis_presets] sweep (default: {DEFAULT_PRESET}); needs "
                          f">= {MIN_BAND_POINTS} points in 100 Hz-10 kHz")
    run.add_argument("--electrode-mode", choices=("two",), dest="electrode_mode",
                     default=None, help="assert RE is tied to CE; MANDATORY with --yes")
    run.add_argument("--yes", "-y", action="store_true",
                     help="skip the hardware prompt; does NOT answer the jumper question")
    run.add_argument("--mock", action="store_true")

    ad = _cmd("adopt", _cmd_adopt, "re-tag a finished blank_open run as this board's baseline")
    ad.add_argument("--run", required=True, help="run_id of the blank_open run")
    ad.add_argument("--reason", required=True, help="recorded on the audit run")
    ad.add_argument("--fixture", default=fixture,
                    help=f"configured fixture the rows are re-tagged to (default: {fixture})")
    return p


def main(argv: list[str] | None = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return EXIT_FAILED


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
