"""Board id <-> plate name (board_swap_name_spec N1, N4, N5, N7, N8; N6's unattended alert).

Every store is a temp ``DataStore``; nothing touches the production project. The
configured PCB types are pinned per test so the default-type rule is deterministic.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3

import pytest

from softae.core import board_registry as reg
from softae.core.data_store import DataStore

PCB = "SoftAE_EIS_4Stripe"


@pytest.fixture(autouse=True)
def _pcbs(monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "pcb_configs", lambda: {PCB: {}, "Other_PCB": {}})
    monkeypatch.setattr(loader, "default_pcb_name", lambda: PCB)


@pytest.fixture()
def store(tmp_path):
    ds = DataStore(tmp_path / "proj")
    try:
        yield ds
    finally:
        ds.close()


def _at_board(store: DataStore, n: int) -> DataStore:
    for _ in range(n):
        store.advance_board()
    assert store.current_board_id() == n
    return store


def _alerts(store: DataStore, kind: str) -> list[dict]:
    return [a for a in store.query_alerts() if a["kind"] == kind]


def _table_exists(conn, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        (name,)).fetchone() is not None


# ── N1: one registration path ────────────────────────────────────────────────

def test_register_plate_no_pcb_given_uses_configured_default(store):
    board = reg.register_plate(store._conn, "B7")
    assert board.pcb_name == PCB


def test_register_plate_named_pcb_kept(store):
    assert reg.register_plate(store._conn, "B7", "Other_PCB").pcb_name == "Other_PCB"


def test_register_plate_unconfigured_pcb_refused_and_writes_nothing(store):
    with pytest.raises(reg.BoardRegistryError, match=r"'Nope' is not a \[pcb\.\*\] board type"):
        reg.register_plate(store._conn, "B7", "Nope")
    assert reg.has_tables(store._conn) is False


def test_register_plate_case_clash_refused_with_register_board_message(store):
    reg.register_plate(store._conn, "B7")
    with pytest.raises(reg.BoardRegistryError, match="already registered as 'B7'"):
        reg.register_plate(store._conn, "b7")


# ── N4: the table, and readers on a store that predates it ───────────────────

def test_ensure_tables_creates_board_assignments(store):
    reg.ensure_tables(store._conn)
    assert _table_exists(store._conn, "board_assignments")


def test_assignment_readers_fresh_store_unknown_and_create_nothing(store):
    conn = store._conn
    assert reg.label_for_board(conn, 1) == reg.NO_TABLE
    assert reg.board_id_for_label(conn, "B7") == reg.NO_TABLE
    assert reg.board_name(store, 1) == "unknown"
    assert not _table_exists(conn, "board_assignments")
    assert reg.has_tables(conn) is False


def test_assignment_readers_old_registry_without_table_unknown_and_still_lists(store):
    """A registry written before assignments existed is still a registry."""
    conn = store._conn
    reg.register_plate(conn, "B7")
    conn.execute("DROP TABLE board_assignments")
    conn.commit()
    assert not _table_exists(conn, "board_assignments")       # premise: the old shape

    assert reg.has_tables(conn) is True
    assert [b.label for b in reg.list_boards(conn)] == ["B7"]
    assert reg.label_for_board(conn, 0) == reg.NO_TABLE
    assert reg.board_id_for_label(conn, "B7") == reg.NO_TABLE
    assert reg.board_name(store, 0) == "unknown"
    assert not _table_exists(conn, "board_assignments")       # readers created nothing


def test_board_name_registry_without_assignment_reads_unnamed(store):
    reg.register_plate(store._conn, "B7")
    assert reg.board_name(store, 0) == "unnamed"


def test_board_name_assigned_label_quoted(store):
    swap = reg.name_and_advance(store, "NewBoard1")
    assert reg.board_name(store, swap.board_id) == "'NewBoard1'"


def test_board_name_object_without_connection_unknown():
    assert reg.board_name(object(), 3) == "unknown"
    assert reg.board_name(None, None) == "unknown"


# ── advance + assign: one transaction ────────────────────────────────────────

def test_name_and_advance_new_label_registers_advances_assigns(store):
    _at_board(store, 2)
    swap = reg.name_and_advance(store, "NewBoard1", note="fresh")
    assert (swap.board_id, swap.adopted, swap.board.label) == (3, False, "NewBoard1")
    assert store.current_board_id() == 3
    assert reg.label_for_board(store._conn, 3) == "NewBoard1"
    assert reg.lookup_board(store._conn, "NewBoard1").note == "fresh"


def test_name_and_advance_refused_name_advances_nothing(store):
    """N3: register first. A refusal (here an unconfigured type) leaves the counter."""
    _at_board(store, 2)
    with pytest.raises(reg.BoardRegistryError, match="not a \\[pcb"):
        reg.name_and_advance(store, "NewBoard1", "Nope")
    assert store.current_board_id() == 2
    assert reg.lookup_board(store._conn, "NewBoard1") is None


def test_name_and_advance_blank_name_refused_advances_nothing(store):
    _at_board(store, 1)
    with pytest.raises(reg.BoardRegistryError, match="empty"):
        reg.name_and_advance(store, "   ")
    assert store.current_board_id() == 1


def test_name_and_advance_advance_fails_after_register_retry_adopts(store, monkeypatch):
    """Spec §4: the label is left registered and unassigned; the retry adopts it."""
    _at_board(store, 2)
    real = store.set_active_board
    calls = []

    def _locked_once(board_id, *, commit=True):
        calls.append(board_id)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(board_id, commit=commit)

    monkeypatch.setattr(store, "set_active_board", _locked_once)
    with pytest.raises(sqlite3.OperationalError):
        reg.name_and_advance(store, "NewBoard1")
    assert calls == [3]                                        # the advance was reached
    assert store.current_board_id() == 2
    assert reg.lookup_board(store._conn, "NewBoard1") is not None
    assert reg.board_id_for_label(store._conn, "NewBoard1") is None

    swap = reg.name_and_advance(store, "newboard1")
    assert (swap.adopted, swap.board_id, swap.board.label) == (True, 3, "NewBoard1")
    assert reg.label_for_board(store._conn, 3) == "NewBoard1"


def test_advance_and_assign_board_id_already_named_rolls_back_pointer(store):
    """Two labels cannot share a board id, and the pointer write goes back with it."""
    _at_board(store, 1)
    reg.register_plate(store._conn, "A")
    reg.register_plate(store._conn, "B")
    with store._conn:
        store._conn.execute("INSERT INTO board_assignments VALUES (2, 'A', 'now')")
    with pytest.raises(reg.BoardRegistryError, match="by another writer"):
        reg.advance_and_assign(store, "B")
    assert store.current_board_id() == 1
    assert reg.board_id_for_label(store._conn, "B") is None


def test_board_assignments_label_twice_refused_by_schema(store):
    reg.register_plate(store._conn, "A")
    with store._conn:
        store._conn.execute("INSERT INTO board_assignments VALUES (1, 'A', 'now')")
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute("INSERT INTO board_assignments VALUES (2, 'A', 'now')")


def test_advance_and_assign_target_not_ahead_refused(store):
    _at_board(store, 2)
    reg.register_plate(store._conn, "A")
    with pytest.raises(reg.BoardRegistryError, match="cannot move back"):
        reg.advance_and_assign(store, "A", board_id=2)
    assert store.current_board_id() == 2


def test_advance_and_assign_explicit_board_id_used(store):
    _at_board(store, 1)
    reg.register_plate(store._conn, "A")
    assert reg.advance_and_assign(store, "A", board_id=2) == 2
    assert store.current_board_id() == 2


# ── N5: adopt an unpaired in-service name, refuse a paired or retired one ────

def test_claim_label_in_service_unassigned_adopted_keeps_stored_type(store):
    reg.register_plate(store._conn, "NewBoard1", "Other_PCB", note="pre-registered")
    board, adopted = reg.claim_label(store._conn, "newboard1", PCB, "ignored")
    assert adopted is True
    assert (board.label, board.pcb_name, board.note) == (
        "NewBoard1", "Other_PCB", "pre-registered")


def test_claim_label_already_assigned_refused_naming_board(store):
    _at_board(store, 2)
    reg.name_and_advance(store, "NewBoard1")
    with pytest.raises(reg.BoardRegistryError, match="already the name of board 3"):
        reg.claim_label(store._conn, "NewBoard1")
    with pytest.raises(reg.BoardRegistryError, match="already the name of board 3"):
        reg.name_and_advance(store, "NewBoard1")
    assert store.current_board_id() == 3


def test_claim_label_retired_refused(store):
    reg.register_plate(store._conn, "Old")
    reg.retire_board(store._conn, "Old")
    with pytest.raises(reg.BoardRegistryError, match="'Old' was retired at"):
        reg.claim_label(store._conn, "Old")
    _at_board(store, 1)
    with pytest.raises(reg.BoardRegistryError, match="retired"):
        reg.name_and_advance(store, "Old")
    assert store.current_board_id() == 1


# ── N8: the backfill ─────────────────────────────────────────────────────────

def test_assign_label_reached_board_named_pointer_unmoved(store):
    _at_board(store, 3)
    reg.register_plate(store._conn, "NewBoard1")
    assert reg.assign_label(store, "NewBoard1", 3).label == "NewBoard1"
    assert reg.label_for_board(store._conn, 3) == "NewBoard1"
    assert store.current_board_id() == 3


@pytest.mark.parametrize("setup, label, board_id, why", [
    ("none", "NewBoard1", 3, "no board registered"),
    ("retired", "NewBoard1", 3, "retired"),
    ("label_assigned", "NewBoard1", 2, "already the name of board 3"),
    ("board_assigned", "NewBoard1", 3, "board 3 is already named 'Other'"),
    ("none_ok", "NewBoard1", 4, "not one this store has reached"),
    ("none_ok", "NewBoard1", -1, "not one this store has reached"),
])
def test_assign_label_refusals_write_nothing(store, setup, label, board_id, why):
    _at_board(store, 3)
    conn = store._conn
    if setup != "none":
        reg.register_plate(conn, "NewBoard1")
    if setup == "none":
        reg.register_plate(conn, "Unrelated")
    if setup == "retired":
        reg.retire_board(conn, "NewBoard1")
    if setup == "label_assigned":
        reg.assign_label(store, "NewBoard1", 3)
    if setup == "board_assigned":
        reg.register_plate(conn, "Other")
        reg.assign_label(store, "Other", 3)
    before = conn.execute("SELECT * FROM board_assignments ORDER BY board_id").fetchall()
    with pytest.raises(reg.BoardRegistryError, match=why):
        reg.assign_label(store, label, board_id)
    after = conn.execute("SELECT * FROM board_assignments ORDER BY board_id").fetchall()
    assert [tuple(r) for r in after] == [tuple(r) for r in before]
    assert store.current_board_id() == 3


def test_assign_label_no_registry_refused_and_creates_nothing(store):
    _at_board(store, 3)
    with pytest.raises(reg.BoardRegistryError, match="no board registry"):
        reg.assign_label(store, "NewBoard1", 3)
    assert reg.has_tables(store._conn) is False


# ── softae-board register / assign (the CLI wrapper) ─────────────────────────

def _cli(*argv: str) -> int:
    from softae.tools import board_baseline as cli

    args = cli.build_parser().parse_args(list(argv))
    return args.func(args)


def test_register_cli_unconfigured_pcb_message_unchanged(tmp_path, capsys):
    from softae.tools.commission import EXIT_FAILED

    project = tmp_path / "proj"
    assert _cli("register", "--board", "B7", "--pcb", "Nope", "--project",
                str(project)) == EXIT_FAILED
    assert capsys.readouterr().err == (
        "--pcb 'Nope' is not a [pcb.*] board type. Configured: Other_PCB, "
        f"{PCB}.\n")
    assert not (project / "db").exists()


def test_assign_cli_backfill_prints_store_first_and_names_board(tmp_path, capsys):
    from softae.tools.commission import EXIT_OK

    project = tmp_path / "proj"
    with DataStore(project) as ds:
        _at_board(ds, 3)
    assert _cli("register", "--board", "NewBoard1", "--project", str(project)) == EXIT_OK
    capsys.readouterr()

    assert _cli("assign", "--board", "NewBoard1", "--board-id", "3", "--project",
                str(project)) == EXIT_OK
    # structlog's timestamped lines share stdout; the tool's own prints are the rest.
    out = [line for line in capsys.readouterr().out.splitlines()
           if not re.match(r"\d{4}-\d\d-\d\d ", line)]
    assert out[0].startswith("store: ")
    assert out[-1] == "Board 3 is now named 'NewBoard1'."
    with DataStore(project) as ds:
        assert reg.label_for_board(ds._conn, 3) == "NewBoard1"


def test_assign_cli_refusal_exit_failed_says_nothing_changed(tmp_path, capsys):
    from softae.tools.commission import EXIT_FAILED

    project = tmp_path / "proj"
    with DataStore(project) as ds:
        _at_board(ds, 2)
        reg.register_plate(ds._conn, "NewBoard1")
    assert _cli("assign", "--board", "NewBoard1", "--board-id", "3", "--project",
                str(project)) == EXIT_FAILED
    err = capsys.readouterr().err
    assert "not one this store has reached (current board: 2)" in err
    assert "Nothing was changed." in err


# ── N6: unattended advances warn; N7: check shows the name ───────────────────

def test_warn_if_unnamed_unnamed_board_raises_warning_alert(store):
    _at_board(store, 4)
    assert reg.warn_if_unnamed(store, 4, source="campaign start") is True
    (alert,) = _alerts(store, "board_unnamed")
    assert alert["severity"] == "warning"
    assert "Board 4 has no name" in alert["message"]
    assert "softae-board assign --board <label> --board-id 4" in alert["message"]


def test_warn_if_unnamed_named_board_silent(store):
    swap = reg.name_and_advance(store, "NewBoard1")
    assert reg.warn_if_unnamed(store, swap.board_id, source="x") is False
    assert _alerts(store, "board_unnamed") == []


def _exchange_loop(store, on_exchange):
    from softae.core.autonomous_loop import AutonomousLoop
    from softae.core.electrode_allocator import ElectrodeAllocator
    from softae.drivers.mock_factory import create_mock_manager
    from softae.optimizers import GridSearchOptimizer
    from softae.workflows.workflow_model import Workflow

    return AutonomousLoop(
        optimizer=GridSearchOptimizer({"x": {"type": "float", "low": 0.0, "high": 1.0}},
                                      n_points=2),
        workflow_template=Workflow(name="empty"), manager=create_mock_manager(config={}),
        data_store=store, run_id=store.start_run("t", "{}"),
        objective_extractor=lambda r: 1.0, auto_approve=True,
        electrode_allocator=ElectrodeAllocator(capacity=2),
        placement_workflow_builder=lambda batch, chs: Workflow(name="cast"),
        placement_objective_extractor=lambda result, k, params: 1.0,
        on_board_exchange=on_exchange, track_occupancy=True)


def test_exchange_board_proceed_without_name_raises_board_unnamed(store):
    from softae.core.autonomous_loop import BoardDecision

    loop = _exchange_loop(store, lambda b: BoardDecision.PROCEED)
    assert asyncio.run(loop._exchange_board()) is True
    assert store.current_board_id() == 1                       # premise: it advanced
    (alert,) = _alerts(store, "board_unnamed")
    assert "Board 1 has no name" in alert["message"]
    assert "board exchange" in alert["message"]


def test_exchange_board_cancel_raises_nothing(store):
    from softae.core.autonomous_loop import BoardDecision

    loop = _exchange_loop(store, lambda b: BoardDecision.CANCEL)
    assert asyncio.run(loop._exchange_board()) is False
    assert store.current_board_id() == 0
    assert _alerts(store, "board_unnamed") == []


def _board_rows(store) -> dict:
    from types import SimpleNamespace

    from softae.core.final_check import _board_section

    spec = SimpleNamespace(channels=[1, 2], electrode_capacity=None, electrode_start=1)
    return dict(_board_section(spec, store).rows)


def test_final_check_board_name_row_states(store):
    assert _board_rows(store)["board name"] == "unknown"       # no registry
    reg.register_plate(store._conn, "Spare")
    assert _board_rows(store)["board name"] == "unnamed"
    reg.name_and_advance(store, "NewBoard1")
    rows = _board_rows(store)
    assert (rows["board id"], rows["board name"]) == ("1", "'NewBoard1'")
