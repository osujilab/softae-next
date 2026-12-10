"""Physical board identity and its bare-board open baselines (board_baseline_spec §2).

A **board label** is what the operator writes on a plate. It is the only durable name a
physical board has: ``board_id`` is an occupancy counter, not a plate. Labels are free
text, stored exactly as typed and unique **case-insensitively** (``casefold``), so ``B7``
and ``b7`` cannot become two boards. The format is not yet ruled, so none is imposed.

The tables live here rather than in ``data_store.py`` (spec §2.2) and are created on
first *write* through the store's own connection. A reader never creates them: a missing
table means **unknown** (:data:`NO_TABLE`), which must not read like "no baseline".

Nothing here reaches ``derive``, ``C_cell`` or a fixture calibration. The baselines'
spectra are ``measurements`` rows with ``role = 'board_open'``, which is outside
``COMMISSIONING_ROLES`` by construction.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass, fields
from datetime import datetime, timezone

#: What a reader returns when the store has never had a board registered. Distinct from
#: an empty list ("registry exists, nothing in it") and from ``None`` ("not registered").
NO_TABLE = "no_table"

_BOARDS_DDL = """
CREATE TABLE IF NOT EXISTS physical_boards (
    label           TEXT PRIMARY KEY,
    -- casefold(label): uniqueness is case-insensitive, the label itself is kept as typed
    label_key       TEXT NOT NULL UNIQUE,
    pcb_name        TEXT NOT NULL,
    registered_at   TEXT NOT NULL,
    retired_at      TEXT,
    note            TEXT NOT NULL DEFAULT ''
)"""

# No foreign key to `measurements`: a baseline row is a record of what was derived, and
# it must not make an ordinary measurement undeletable. `measurement_id` is UNIQUE so one
# spectrum can be one board's baseline at most.
_BASELINES_DDL = """
CREATE TABLE IF NOT EXISTS board_baselines (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    label               TEXT    NOT NULL REFERENCES physical_boards(label),
    channel             INTEGER NOT NULL,
    well                INTEGER NOT NULL,
    measurement_id      INTEGER NOT NULL UNIQUE,
    fixture_id          TEXT    NOT NULL,
    c_bare_F            REAL,
    usable              INTEGER NOT NULL,
    over_frac           REAL,
    flip_frac           REAL,
    fixture_stray_F     REAL,
    fixture_hash        TEXT,
    fixture_created_at  TEXT,
    reference_note      TEXT    NOT NULL DEFAULT '',
    temperature_C       REAL,
    rh_pv_pct           REAL,
    method              TEXT    NOT NULL,
    created_at          TEXT    NOT NULL,
    superseded_at       TEXT
)"""

# What a baseline was ASKED to cover, so a channel that produced no row stays visible.
# One row per (label, run_id): the run whose measurements are, or were to be, recorded.
# `basis` says where the set came from: a `run`'s --channels, or the board type's
# `[pcb.*] channels` when an adoption had no request of its own.
_REQUESTS_DDL = """
CREATE TABLE IF NOT EXISTS board_baseline_requests (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL REFERENCES physical_boards(label),
    run_id      TEXT NOT NULL,
    channels    TEXT NOT NULL,
    basis       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE (label, run_id)
)"""

# Which plate is which occupancy board (board_swap_name_spec N4): one label per board id
# (the key) and one board id per label (UNIQUE). Written with the pointer advance in one
# transaction (`advance_and_assign`), or by the operator's backfill (`assign_label`).
_ASSIGNMENTS_DDL = """
CREATE TABLE IF NOT EXISTS board_assignments (
    board_id     INTEGER PRIMARY KEY,
    label        TEXT    NOT NULL UNIQUE REFERENCES physical_boards(label),
    assigned_at  TEXT    NOT NULL
)"""


class BoardRegistryError(ValueError):
    """A registry request that must be refused; the message is for the operator."""


@dataclass(frozen=True)
class Board:
    label: str
    pcb_name: str
    registered_at: str
    retired_at: str | None
    note: str

    @property
    def in_service(self) -> bool:
        return self.retired_at is None


@dataclass(frozen=True)
class BaselineRow:
    """One channel's bare-board record, as written. Derived numbers are a record, not a
    view: a later re-derive of the fixture does not move a stored residual."""

    label: str
    channel: int
    well: int
    measurement_id: int
    fixture_id: str
    c_bare_F: float | None
    usable: bool
    over_frac: float | None
    flip_frac: float | None
    fixture_stray_F: float | None
    fixture_hash: str | None
    fixture_created_at: str | None
    reference_note: str
    temperature_C: float | None
    rh_pv_pct: float | None
    method: str


_BASELINE_COLUMNS = tuple(f.name for f in fields(BaselineRow))


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def has_tables(conn: sqlite3.Connection) -> bool:
    """Whether this store has a board registry at all (``False`` = unknown).

    Deliberately the two original tables only: a registry written before
    ``board_assignments`` existed is still a registry (its assignments read unknown).
    """
    names = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('physical_boards', 'board_baselines')")}
    return names == {"physical_boards", "board_baselines"}


def ensure_tables(conn: sqlite3.Connection) -> None:
    """Create the tables if absent. Call **outside** a transaction a caller holds."""
    conn.execute(_BOARDS_DDL)
    conn.execute(_BASELINES_DDL)
    conn.execute(_REQUESTS_DDL)
    conn.execute(_ASSIGNMENTS_DDL)
    conn.commit()


def canonical_label(text: str | None) -> str:
    """The label as the operator typed it, trimmed; refuses an empty one."""
    label = str(text or "").strip()
    if not label:
        raise BoardRegistryError("a board label cannot be empty")
    return label


def _board(row: Sequence) -> Board:
    return Board(str(row[0]), str(row[1]), str(row[2]),
                 None if row[3] is None else str(row[3]), str(row[4] or ""))


_BOARD_SELECT = "SELECT label, pcb_name, registered_at, retired_at, note FROM physical_boards"


def lookup_board(conn: sqlite3.Connection, label: str) -> Board | None:
    """The registered board whose label case-folds to *label*'s, or ``None``.

    Raises nothing for a missing registry: the caller asks :func:`has_tables` first
    when it must tell "unknown" from "not registered".
    """
    if not has_tables(conn):
        return None
    row = conn.execute(f"{_BOARD_SELECT} WHERE label_key = ?",
                       (canonical_label(label).casefold(),)).fetchone()
    return None if row is None else _board(row)


def list_boards(conn: sqlite3.Connection) -> list[Board] | str:
    """Every registered board, oldest first, or :data:`NO_TABLE`."""
    if not has_tables(conn):
        return NO_TABLE
    return [_board(r) for r in conn.execute(f"{_BOARD_SELECT} ORDER BY registered_at, label")]


def register_board(conn: sqlite3.Connection, label: str, pcb_name: str,
                   note: str = "") -> Board:
    """Register a plate. Refuses a label that case-folds to an existing one."""
    label = canonical_label(label)
    pcb = str(pcb_name or "").strip()
    if not pcb:
        raise BoardRegistryError("a board needs its PCB type ([pcb.*] key)")
    ensure_tables(conn)
    clash = lookup_board(conn, label)
    if clash is not None:
        raise BoardRegistryError(
            f"label {label!r} is already registered as {clash.label!r} "
            f"(labels are compared case-insensitively)")
    try:
        with conn:
            conn.execute(
                "INSERT INTO physical_boards (label, label_key, pcb_name, registered_at, note) "
                "VALUES (?, ?, ?, ?, ?)",
                (label, label.casefold(), pcb, _now(), str(note or "")))
    except sqlite3.IntegrityError as exc:
        # Another writer registered the same case-folded label between the check above
        # and this INSERT; the schema's UNIQUE caught it, and the refusal is the same.
        winner = lookup_board(conn, label)
        held = f" as {winner.label!r}" if winner is not None else ""
        raise BoardRegistryError(
            f"label {label!r} was registered{held} by another writer at the same time "
            f"(labels are compared case-insensitively)") from exc
    return lookup_board(conn, label)  # type: ignore[return-value]


def resolve_pcb(pcb_name: str | None = None) -> str:
    """The ``[pcb.*]`` type a plate is registered under: *pcb_name*, else the configured
    default. Refuses a type that is not configured."""
    from softae.config import loader

    pcbs = loader.pcb_configs()
    pcb = pcb_name or loader.default_pcb_name()
    if pcb not in pcbs:
        raise BoardRegistryError(f"{pcb!r} is not a [pcb.*] board type. Configured: "
                                 f"{', '.join(sorted(pcbs)) or '(none)'}.")
    return pcb


def register_plate(conn: sqlite3.Connection, label: str, pcb_name: str | None = None,
                   note: str = "") -> Board:
    """Register a plate the one way every surface does (``softae-board register`` and
    the GUI swap dialog): the PCB type resolved and checked, then
    :func:`register_board`'s own refusals."""
    return register_board(conn, label, resolve_pcb(pcb_name), note)


def retire_board(conn: sqlite3.Connection, label: str, reason: str = "") -> Board:
    """Mark a plate out of service. Its baselines are kept."""
    board = lookup_board(conn, label)
    if board is None:
        raise BoardRegistryError(f"no board registered as {label!r}")
    if not board.in_service:
        raise BoardRegistryError(f"{board.label!r} was already retired at {board.retired_at}")
    note = board.note
    if str(reason or "").strip():
        note = f"{note}; retired: {reason.strip()}" if note else f"retired: {reason.strip()}"
    with conn:
        conn.execute("UPDATE physical_boards SET retired_at = ?, note = ? WHERE label = ?",
                     (_now(), note, board.label))
    return lookup_board(conn, board.label)  # type: ignore[return-value]


def insert_baselines(conn: sqlite3.Connection, rows: Iterable[BaselineRow]) -> int:
    """Write *rows*, superseding the label's current row on each channel. **No commit.**

    The caller owns the transaction, so an adoption's re-tag, these rows and its audit
    run commit together or not at all. Tables must already exist (:func:`ensure_tables`).
    """
    stamp = _now()
    n = 0
    placeholders = ", ".join("?" * (len(_BASELINE_COLUMNS) + 1))
    for row in rows:
        conn.execute(
            "UPDATE board_baselines SET superseded_at = ? "
            "WHERE label = ? AND channel = ? AND superseded_at IS NULL",
            (stamp, row.label, int(row.channel)))
        conn.execute(
            f"INSERT INTO board_baselines ({', '.join(_BASELINE_COLUMNS)}, created_at) "
            f"VALUES ({placeholders})", (*astuple(row), stamp))
        n += 1
    return n


def baseline_rows(conn: sqlite3.Connection, label: str, *,
                  include_superseded: bool = False) -> list[dict] | str:
    """The label's baseline rows with their measurement's validity, or :data:`NO_TABLE`.

    ``invalid_reason`` comes from ``measurements`` (the one invalidation column), so a
    sweep marked by ``softae-commission invalidate`` is visible here without a second flag.
    ``measurement_missing`` is 1 when the joined measurement row no longer exists: its
    ``invalid_reason`` is then NULL by the join, not by a check, so it must not be read
    as valid.
    """
    if not has_tables(conn):
        return NO_TABLE
    current = "" if include_superseded else "AND b.superseded_at IS NULL"
    cur = conn.execute(
        f"SELECT b.*, m.invalid_reason, m.timestamp AS measured_at, m.run_id, "
        f"(m.measurement_id IS NULL) AS measurement_missing "
        f"FROM board_baselines b LEFT JOIN measurements m "
        f"ON m.measurement_id = b.measurement_id "
        f"WHERE b.label = ? {current} ORDER BY b.channel, b.id", (label,))
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _has_requests_table(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'board_baseline_requests'").fetchone() is not None


def record_request(conn: sqlite3.Connection, label: str, run_id: str,
                   channels: Iterable[int], basis: str) -> bool:
    """Record the channels a baseline of *run_id* is expected to cover. **No commit.**

    First record per ``(label, run_id)`` wins; returns whether one was written. Tables
    must already exist (:func:`ensure_tables`).
    """
    cur = conn.execute(
        "INSERT OR IGNORE INTO board_baseline_requests "
        "(label, run_id, channels, basis, created_at) VALUES (?, ?, ?, ?, ?)",
        (label, run_id, json.dumps(sorted({int(c) for c in channels})), str(basis), _now()))
    return cur.rowcount == 1


def baseline_requests(conn: sqlite3.Connection, label: str) -> list[dict] | str:
    """The label's request records (``channels`` decoded), oldest first, or
    :data:`NO_TABLE` when this store predates them: the requested set is then unknown."""
    if not _has_requests_table(conn):
        return NO_TABLE
    cur = conn.execute("SELECT run_id, channels, basis, created_at FROM "
                       "board_baseline_requests WHERE label = ? ORDER BY id", (label,))
    return [{"run_id": r[0], "channels": [int(c) for c in json.loads(r[1])],
             "basis": str(r[2]), "created_at": r[3]} for r in cur.fetchall()]


# ── board id <-> plate (board_swap_name_spec N4-N8) ──────────────────────────

def _has_assignments_table(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'board_assignments'").fetchone() is not None


def label_for_board(conn: sqlite3.Connection, board_id: int) -> str | None:
    """The label naming *board_id*; ``None`` = unnamed; :data:`NO_TABLE` = unknown (a
    store with no registry, or one written before assignments existed)."""
    if not _has_assignments_table(conn):
        return NO_TABLE
    row = conn.execute("SELECT label FROM board_assignments WHERE board_id = ?",
                       (int(board_id),)).fetchone()
    return None if row is None else str(row[0])


def board_id_for_label(conn: sqlite3.Connection, label: str) -> int | str | None:
    """The board id *label* names (registered spelling); ``None`` or :data:`NO_TABLE`."""
    if not _has_assignments_table(conn):
        return NO_TABLE
    row = conn.execute("SELECT board_id FROM board_assignments WHERE label = ?",
                       (label,)).fetchone()
    return None if row is None else int(row[0])


def board_name(data_store: object, board_id: int | None) -> str:
    """For display (N7): the label quoted, ``unnamed``, or ``unknown`` when the store
    cannot say. Quoted so a plate literally labelled "unnamed" stays distinguishable."""
    conn = getattr(data_store, "_conn", None)
    if not isinstance(conn, sqlite3.Connection) or board_id is None:
        return "unknown"
    label = label_for_board(conn, int(board_id))
    if label == NO_TABLE:
        return "unknown"
    return "unnamed" if label is None else repr(label)


def _refuse_unassignable(conn: sqlite3.Connection, board: Board) -> None:
    """N5: a retired plate, or one already naming a board id, cannot name another."""
    if not board.in_service:
        raise BoardRegistryError(f"{board.label!r} was retired at {board.retired_at}; a "
                                 f"retired plate cannot name a board")
    held = board_id_for_label(conn, board.label)
    if held not in (None, NO_TABLE):
        raise BoardRegistryError(f"{board.label!r} is already the name of board {held}; "
                                 f"one plate names one board id")


def claim_label(conn: sqlite3.Connection, label: str, pcb_name: str | None = None,
                note: str = "") -> tuple[Board, bool]:
    """The plate a swap will name, and whether it was *adopted* rather than registered.

    An unknown label is registered through :func:`register_plate`. A registered label
    is adopted when it is in service and names no board yet (the operator registered it
    ahead of the swap, or a previous swap registered it and then failed to advance); its
    stored PCB type and note stand. Otherwise refused (N5).
    """
    existing = lookup_board(conn, label)
    if existing is None:
        return register_plate(conn, label, pcb_name, note), False
    _refuse_unassignable(conn, existing)
    return existing, True


def _insert_assignment(conn: sqlite3.Connection, board_id: int, label: str) -> None:
    conn.execute("INSERT INTO board_assignments (board_id, label, assigned_at) "
                 "VALUES (?, ?, ?)", (int(board_id), label, _now()))


def advance_and_assign(store: object, label: str, board_id: int | None = None) -> int:
    """Move the store's board pointer to *board_id* (default: the next one) and name it
    *label*, both in **one** transaction on the store's connection. Returns the new id.

    *label* must already be registered (:func:`claim_label`). The tables are ensured
    first, because :func:`ensure_tables` commits and must not end the transaction.
    """
    conn = store._conn  # type: ignore[attr-defined]
    ensure_tables(conn)
    board = lookup_board(conn, label)
    if board is None:
        raise BoardRegistryError(f"no board registered as {label!r}")
    _refuse_unassignable(conn, board)
    current = int(store.current_board_id())  # type: ignore[attr-defined]
    target = current + 1 if board_id is None else int(board_id)
    if target <= current:
        raise BoardRegistryError(f"board {target} is not ahead of the store's current "
                                 f"board {current}; the board counter cannot move back")
    try:
        with conn:
            new_id = store.set_active_board(target, commit=False)  # type: ignore[attr-defined]
            _insert_assignment(conn, new_id, board.label)
    except sqlite3.IntegrityError as exc:
        raise BoardRegistryError(f"{board.label!r} or board {target} was named by another "
                                 f"writer at the same time") from exc
    return new_id


@dataclass(frozen=True)
class NamedSwap:
    board: Board
    board_id: int
    adopted: bool


def name_and_advance(store: object, label: str, pcb_name: str | None = None,
                     note: str = "", *, board_id: int | None = None) -> NamedSwap:
    """A board swap that names its plate (N3): register or adopt **first**, then advance
    and assign. A refused name advances nothing. An advance that fails after a fresh
    registration leaves the label registered and unassigned, so a retry adopts it."""
    board, adopted = claim_label(store._conn, label, pcb_name, note)  # type: ignore[attr-defined]
    return NamedSwap(board, advance_and_assign(store, board.label, board_id), adopted)


def assign_label(store: object, label: str, board_id: int) -> Board:
    """Name a board id the store has already reached (the N8 backfill). Moves no pointer.

    Refuses an unregistered or retired label, one already naming a board, a board id
    already named, and a board id beyond the store's current one.
    """
    conn = store._conn  # type: ignore[attr-defined]
    if not has_tables(conn):
        raise BoardRegistryError("this store has no board registry (unknown); register "
                                 "the plate first")
    board = lookup_board(conn, label)
    if board is None:
        raise BoardRegistryError(f"no board registered as {label!r}")
    _refuse_unassignable(conn, board)
    board_id = int(board_id)
    current = int(store.current_board_id())  # type: ignore[attr-defined]
    if board_id < 0 or board_id > current:
        raise BoardRegistryError(f"board {board_id} is not one this store has reached "
                                 f"(current board: {current})")
    held = label_for_board(conn, board_id)
    if held not in (None, NO_TABLE):
        raise BoardRegistryError(f"board {board_id} is already named {held!r}")
    ensure_tables(conn)
    try:
        with conn:
            _insert_assignment(conn, board_id, board.label)
    except sqlite3.IntegrityError as exc:
        raise BoardRegistryError(f"{board.label!r} or board {board_id} was named by "
                                 f"another writer at the same time") from exc
    return board


def warn_if_unnamed(data_store: object, board_id: int, *, source: str) -> bool:
    """After an advance nobody was there to name (N6): a WARN ``board_unnamed`` alert
    naming *board_id* and the backfill command. Returns whether it warned; never raises.
    """
    from softae.core.alerts import WARNING, Alert, raise_alert

    try:
        name = board_name(data_store, board_id)
    except Exception:  # noqa: BLE001 - an unreadable name is warned about, not fatal
        name = "unknown"
    if name not in ("unnamed", "unknown"):
        return False
    raise_alert(Alert(
        kind="board_unnamed", severity=WARNING,
        message=(f"Board {board_id} has no name: {source} advanced to it with nobody "
                 f"there to name the plate. Once you know which plate it is: "
                 f"softae-board assign --board <label> --board-id {board_id}"),
        details={"board_id": int(board_id), "source": source, "name": name}),
        data_store=data_store)  # type: ignore[arg-type]
    return True


__all__ = [
    "NO_TABLE", "BaselineRow", "Board", "BoardRegistryError", "NamedSwap",
    "advance_and_assign", "assign_label", "baseline_requests", "baseline_rows",
    "board_id_for_label", "board_name", "canonical_label", "claim_label", "ensure_tables",
    "has_tables", "insert_baselines", "label_for_board", "list_boards", "lookup_board",
    "name_and_advance", "record_request", "register_board", "register_plate",
    "resolve_pcb", "retire_board", "warn_if_unnamed",
]
