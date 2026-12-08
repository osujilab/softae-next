"""``history``, ``invalidate``, ``declare-re-connection`` and ``import``.

The subcommands that read or change the commissioning record without touching the rig:
list successive calibrations, mark rows unusable, declare how stored open blanks' RE was
connected, and register an existing spectrum file. Imports only
:mod:`softae.tools.commission_common`, never the hub.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from softae.analysis.eis.calibration import DRIFT_REPEAT_ROLE
from softae.core.channel_spec import format_channel_spec
from softae.tools import run_finalizer
from softae.tools.commission_common import (
    EXIT_FAILED,
    EXIT_OK,
    _open_store,
    _parse_or_refuse,
    _r19_warning,
    _reference_value_text,
    _refuse_nominal_uncertainty,
    logger,
)

# ── history ──────────────────────────────────────────────────────────────────

def _cmd_history(args) -> int:
    store, _project = _open_store(args)
    try:
        rows = store.calibration_history(args.fixture)
        if not rows:
            print(f"No calibration history for '{args.fixture}'.")
            return EXIT_OK

        print(f"{len(rows)} calibration(s) for '{args.fixture}', oldest first.")
        print("Successive sets on the same hardware ARE a drift measurement.")
        print()
        for row in rows:
            cal = row["calibration"]
            live = "" if row["superseded_at"] else "  ← current"
            shorts = cal.get("R_short_ohm") or {}
            summary = (", ".join(f"ch{k}={float(v):.4g}Ω"
                                 for k, v in sorted(shorts.items())[:4])
                       or "no short blank")
            print(f"  [{row['created_at']}] @{row['hardware_hash'][:8] or '?':8s} "
                  f"{summary}{live}")
    finally:
        store.close()
    return EXIT_OK


# ── invalidate ───────────────────────────────────────────────────────────────

#: Roles ``invalidate`` refuses: these rows are data, not commissioning artifacts.
_DATA_ROLES = frozenset({"sample", DRIFT_REPEAT_ROLE})


def _invalidation_targets(store: Any, ids: list[int]) -> tuple[list[dict], list[str]]:
    """The rows *ids* name, and one refusal per id that may not be touched."""
    rows: list[dict] = []
    refusals: list[str] = []
    for mid in ids:
        row = store._conn.execute(
            "SELECT measurement_id, role, channel, timestamp, invalid_reason "
            "FROM measurements WHERE measurement_id = ?", (mid,)).fetchone()
        if row is None:
            refusals.append(f"#{mid}: no such measurement")
        elif row["role"] in _DATA_ROLES:
            refusals.append(f"#{mid}: role '{row['role']}' is data, not a "
                            f"commissioning artifact")
        else:
            rows.append(dict(row))
    return rows, refusals


def _state(reason: str | None) -> str:
    return "valid" if reason is None else f"invalid ({reason!r})"


def _cmd_invalidate(args) -> int:
    """Mark commissioning rows unusable (or restore them), all or nothing per call."""
    ids = _parse_or_refuse("--ids", args.ids, ids=True)
    if ids is None:
        return EXIT_FAILED
    reason = None if args.undo else str(args.reason).strip()
    if not args.undo and not reason:
        print("--reason must say why the row is unusable.", file=sys.stderr)
        return EXIT_FAILED

    store, _project = _open_store(args)
    try:
        rows, refusals = _invalidation_targets(store, ids)
        if refusals:
            # Checked for every id before any write, so a refusal never leaves the
            # call half-applied.
            for line in refusals:
                print(f"  ! {line}", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        for row in rows:
            mid = row["measurement_id"]
            old = (store.clear_measurement_invalid(mid) if args.undo
                   else store.set_measurement_invalid(mid, reason))
            print(f"  #{mid} {row['role']} ch{row['channel']} {row['timestamp']}: "
                  f"{_state(old)} -> {_state(reason)}")
    finally:
        store.close()
    print("derive skips invalid rows; status lists them.")
    return EXIT_OK


# ── declare-re-connection ────────────────────────────────────────────────────

#: The only rows the declaration may change, as SQL. The check and the UPDATE both use
#: it, so a row that stops qualifying in between is left alone rather than swept in.
_DECLARABLE = ("role = 'blank_open' AND re_connection = 'unverified' "
               "AND invalid_reason IS NULL")


class _RowsMoved(Exception):
    """The UPDATE matched fewer rows than the check approved; rolls the call back."""


def _re_declaration_targets(store: Any, ids: list[int]) -> tuple[list[dict], list[str]]:
    """The rows *ids* name, and every reason each refused id may not be declared."""
    rows: list[dict] = []
    refusals: list[str] = []
    for mid in ids:
        row = store._conn.execute(
            "SELECT measurement_id, role, channel, timestamp, re_connection, "
            "invalid_reason FROM measurements WHERE measurement_id = ?",
            (mid,)).fetchone()
        if row is None:
            refusals.append(f"#{mid}: no such measurement")
            continue
        why = []
        if row["role"] != "blank_open":
            why.append(f"role '{row['role']}', not blank_open")
        if row["re_connection"] != "unverified":
            why.append(f"re_connection is '{row['re_connection']}', not 'unverified'")
        if row["invalid_reason"] is not None:
            why.append(f"marked invalid ({row['invalid_reason']!r})")
        if why:
            refusals.append(f"#{mid}: {'; '.join(why)}")
        else:
            rows.append(dict(row))
    return rows, refusals


def _cmd_declare_re_connection(args) -> int:
    """Correct the RE state of stored open blanks, all or nothing, with a recorded reason.

    For opens whose jumper answer was given but never copied into ``re_connection``
    (``run`` before 2026-12-02). An operator assertion, like ``--declare-electrode-mode``,
    so it moves rows only out of ``unverified``: a recorded state is never overwritten.
    The record is a ``commissioning`` run whose annotation names the ids, the states and
    the reason; it is opened first and finished ``done`` in the same commit as the rows.
    Nothing is re-derived.
    """
    ids = _parse_or_refuse("--ids", args.ids, ids=True)
    if ids is None:
        return EXIT_FAILED
    reason = str(args.reason).strip()
    if not reason:
        print("--reason must say how the RE connection is known.", file=sys.stderr)
        return EXIT_FAILED
    to_state = args.re_connection

    store, _project = _open_store(args)
    # First, on every path past here: --project defaults to the production store, so
    # the operator sees which one a correction lands in before reading what it did.
    print(f"store: {store.project_dir}", flush=True)
    try:
        rows, refusals = _re_declaration_targets(store, ids)
        if refusals:
            for line in refusals:
                print(f"  ! {line}", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        spec = format_channel_spec(ids)
        run_id = store.start_run(
            "declare_re_connection", mode="commissioning",
            annotation=(f"re_connection declared on {len(ids)} row(s), blank_open "
                        f"#{spec}: unverified -> {to_state}; reason: {reason}"))
        finalize = run_finalizer(store, run_id)
        try:
            with store._conn:       # the rows and the run's 'done': both or neither
                cur = store._conn.execute(
                    f"UPDATE measurements SET re_connection = ? WHERE {_DECLARABLE} "
                    f"AND measurement_id IN ({', '.join('?' * len(ids))})",
                    (to_state, *ids))
                if cur.rowcount != len(ids):
                    raise _RowsMoved(cur.rowcount)
                store.finish_run(run_id, "done")
        except _RowsMoved as moved:
            finalize("error")
            print(f"  ! {moved.args[0]} of {len(ids)} row(s) still qualified at write "
                  f"time; another writer changed the rest.", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        except BaseException:
            finalize("error")
            raise
        for row in rows:
            print(f"  #{row['measurement_id']} blank_open ch{row['channel']} "
                  f"{row['timestamp']}: unverified -> {to_state}")
        logger.warning("commissioning_re_connection_declared", run_id=run_id,
                       measurement_ids=ids, from_state="unverified", to_state=to_state,
                       reason=reason, msg="operator assertion, not a measured fact")
    finally:
        store.close()
    print(f"{len(ids)} row(s) declared {to_state}; recorded as run {run_id}.")
    return EXIT_OK


# ── import ───────────────────────────────────────────────────────────────────

def _cmd_import(args) -> int:
    """Register an existing spectrum file as a commissioning artifact.

    Re-commissioning does not always mean re-measuring. A spectrum already on disk —
    from an earlier session, another rig, or a bench instrument's own export — is just
    as valid an artifact provided its **electrode mode is declared honestly**, which is
    why ``--electrode-mode`` is required here rather than defaulted.

    This is also the only route back for a spectrum that was measured before the mode
    was recorded: if you know the jumper was fitted, re-import it saying so, and the
    derivation will accept it. If you do not know, it stays refused, which is correct.
    """
    from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS as _UNITS
    from softae.analysis.eis.calibration import electrode_mode_ok
    from softae.analysis.eis_data import EISResult

    src = Path(args.file).expanduser()
    if not src.exists():
        print(f"No such file: {src}", file=sys.stderr)
        return EXIT_FAILED

    unit = _UNITS.get(args.role)
    if unit and args.nominal is None:
        print(f"'{args.role}' needs --nominal (its marked value, in {unit}).",
              file=sys.stderr)
        return EXIT_FAILED
    if _refuse_nominal_uncertainty(args):
        return EXIT_FAILED

    ok, why = electrode_mode_ok(args.role, args.electrode_mode)
    if not ok:
        # Refused here rather than at derive time: importing a spectrum that can never
        # be used, and only discovering it later, wastes the operator's attention twice.
        print(why, file=sys.stderr)
        return EXIT_FAILED

    # R19: an open-cell blank requires RE tied to CE, and the fact must be recorded.
    # Warned rather than refused, because the state is an operator assertion about the
    # past and refusing would only push it to be asserted untruthfully. The measured
    # difference is not subtle: floating, seven nominally identical channels gave
    # capacitances uncorrelated with their true values (Spearman +0.11) and α spanning
    # 6.1–22.9, while the same channel repeated across sessions moved 56%.
    if args.role == "blank_open" and args.re_connection != "tied_to_ce":
        print(_r19_warning(args.re_connection), file=sys.stderr)

    try:
        eis = EISResult.load(src)
    except Exception as exc:
        print(f"Could not read {src}: {exc}", file=sys.stderr)
        return EXIT_FAILED

    store, _project = _open_store(args)
    try:
        channel = args.channel if args.channel is not None else int(
            getattr(eis, "channel", 0) or 0)
        eis.channel = channel

        run_id = store.start_run(f"import_{args.role}", mode="commissioning",
                                 annotation=f"imported {src.name}")
        # One of this module's three `start_run` sites (`run`, `declare-re-connection`,
        # `import`). They are alternatives, not nested — `import` opens its own store
        # and never runs a workflow — so it needs its own finalizer rather than sharing one.
        finalize = run_finalizer(store, run_id)
        try:
            # The row must name the store's own copy, not the source: `load` points
            # `raw_file_path` at the source, and a relative or outside source either
            # does not resolve from the project (derive drops the row) or resolves to
            # a file that can move or change. Named by run id, so a second import of
            # the same role and channel does not overwrite the first one's copy.
            dest = Path(store.project_dir) / "eis" / f"{run_id}_ch{channel}.csv"
            if src.resolve() != dest.resolve():
                eis.save(dest)
            eis.raw_file_path = str(dest)

            mid = store.record_measurement(
                run_id, eis, role=args.role, fixture_id=args.fixture,
                nominal_value=args.nominal,
                nominal_uncertainty_pct=args.nominal_uncertainty_pct,
                electrode_mode=args.electrode_mode, re_connection=args.re_connection,
            )
            finalize("done")
            stored = store._conn.execute(
                "SELECT eis_file_path FROM measurements WHERE measurement_id = ?",
                (mid,)).fetchone()[0]
            ref = _reference_value_text(
                args.role, args.nominal, args.nominal_uncertainty_pct)
            print(f"Imported {src.name} as {args.role} on ch{channel} "
                  f"({args.electrode_mode}-electrode), measurement #{mid}"
                  f"{f'; {ref}' if ref else ''}")
            print(f"  stored: {stored}")
            print(f"  then:  softae-commission derive --fixture {args.fixture}")
        finally:
            # Idempotent; a no-op once "done" is recorded. A failed `eis.save` or
            # `record_measurement` would otherwise leave the row open forever.
            finalize("error")
    finally:
        store.close()
    return EXIT_OK
