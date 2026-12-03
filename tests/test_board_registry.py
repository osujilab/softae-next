"""``core/board_registry``: plate identity fails closed, and a missing table is unknown.

Every store here is a temp ``DataStore``; nothing touches the production project.
"""

from __future__ import annotations

import pytest

from softae.core import board_registry as reg


@pytest.fixture()
def store(tmp_path):
    from softae.core.data_store import DataStore

    ds = DataStore(tmp_path / "proj")
    try:
        yield ds
    finally:
        ds.close()


def _row(label: str, channel: int, mid: int, c_bare: float = 12e-12) -> reg.BaselineRow:
    return reg.BaselineRow(
        label=label, channel=channel, well=channel, measurement_id=mid, fixture_id="mux16",
        c_bare_F=c_bare, usable=True, over_frac=0.0, flip_frac=0.0, fixture_stray_F=12e-12,
        fixture_hash="h", fixture_created_at="2026-12-02T15:05:49", reference_note="",
        temperature_C=27.2, rh_pv_pct=26.9, method="board_open_dC_v1")


# ── unknown is not "none" ────────────────────────────────────────────────────

def test_registry_readers_fresh_store_report_unknown_and_create_nothing(store):
    conn = store._conn
    assert reg.has_tables(conn) is False
    assert reg.list_boards(conn) == reg.NO_TABLE
    assert reg.baseline_rows(conn, "B7") == reg.NO_TABLE
    assert reg.lookup_board(conn, "B7") is None
    # Readers must not mint the registry: a later reader would then see "no boards".
    assert reg.has_tables(conn) is False


def test_list_boards_empty_registry_returns_empty_list_not_unknown(store):
    reg.ensure_tables(store._conn)
    assert reg.list_boards(store._conn) == []


# ── labels ───────────────────────────────────────────────────────────────────

def test_register_board_label_stored_as_typed(store):
    board = reg.register_board(store._conn, "  Plate-7b ", "SoftAE_EIS_4Stripe", "fresh")
    assert board.label == "Plate-7b"
    assert board.in_service and board.note == "fresh"


def test_register_board_label_differing_only_by_case_refused(store):
    reg.register_board(store._conn, "B7", "SoftAE_EIS_4Stripe")
    with pytest.raises(reg.BoardRegistryError, match="already registered as 'B7'"):
        reg.register_board(store._conn, "b7", "SoftAE_EIS_4Stripe")
    assert [b.label for b in reg.list_boards(store._conn)] == ["B7"]


def test_register_board_case_clash_refused_by_schema_too(store):
    """The UNIQUE label_key holds even for a writer that skips the Python check."""
    import sqlite3

    reg.register_board(store._conn, "B7", "SoftAE_EIS_4Stripe")
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute(
            "INSERT INTO physical_boards (label, label_key, pcb_name, registered_at) "
            "VALUES ('b7', 'b7', 'x', 'now')")


@pytest.mark.parametrize("label", ["", "   ", None])
def test_register_board_empty_label_refused(store, label):
    with pytest.raises(reg.BoardRegistryError, match="empty"):
        reg.register_board(store._conn, label, "SoftAE_EIS_4Stripe")


def test_register_board_empty_pcb_refused(store):
    with pytest.raises(reg.BoardRegistryError, match="PCB"):
        reg.register_board(store._conn, "B7", " ")


def test_lookup_board_other_case_finds_registered_spelling(store):
    reg.register_board(store._conn, "B7", "SoftAE_EIS_4Stripe")
    assert reg.lookup_board(store._conn, "b7").label == "B7"
    assert reg.lookup_board(store._conn, "B8") is None


# ── retire ───────────────────────────────────────────────────────────────────

def test_retire_board_marks_retired_and_keeps_baselines(store):
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with conn:
        reg.insert_baselines(conn, [_row("B7", 1, 101)])
    board = reg.retire_board(conn, "b7", "cracked")
    assert not board.in_service and "retired: cracked" in board.note
    assert len(reg.baseline_rows(conn, "B7")) == 1


def test_retire_board_twice_refused(store):
    reg.register_board(store._conn, "B7", "SoftAE_EIS_4Stripe")
    reg.retire_board(store._conn, "B7")
    with pytest.raises(reg.BoardRegistryError, match="already retired"):
        reg.retire_board(store._conn, "B7")


def test_retire_board_unregistered_refused(store):
    with pytest.raises(reg.BoardRegistryError, match="no board registered"):
        reg.retire_board(store._conn, "B9")


# ── baseline rows ────────────────────────────────────────────────────────────

def test_insert_baselines_rerun_same_channel_supersedes_and_keeps_old(store):
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with conn:
        reg.insert_baselines(conn, [_row("B7", 1, 101, 12e-12), _row("B7", 2, 102)])
    with conn:
        reg.insert_baselines(conn, [_row("B7", 1, 201, 13e-12)])

    current = reg.baseline_rows(conn, "B7")
    assert [(r["channel"], r["measurement_id"]) for r in current] == [(1, 201), (2, 102)]
    history = reg.baseline_rows(conn, "B7", include_superseded=True)
    old = [r for r in history if r["measurement_id"] == 101]
    assert len(history) == 3 and old[0]["superseded_at"] is not None


def test_insert_baselines_uncommitted_rolls_back_with_caller(store):
    """No commit inside: the caller's transaction decides, as adoption requires."""
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with pytest.raises(RuntimeError):
        with conn:
            reg.insert_baselines(conn, [_row("B7", 1, 101)])
            raise RuntimeError("later step failed")
    assert reg.baseline_rows(conn, "B7") == []


def test_insert_baselines_same_measurement_twice_refused(store):
    import sqlite3

    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with conn:
        reg.insert_baselines(conn, [_row("B7", 1, 101)])
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            reg.insert_baselines(conn, [_row("B7", 1, 101)])


def test_baseline_rows_unknown_conditions_stay_null(store):
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    from dataclasses import replace

    with conn:
        reg.insert_baselines(conn, [replace(_row("B7", 1, 101), temperature_C=None,
                                            rh_pv_pct=None)])
    (stored,) = reg.baseline_rows(conn, "B7")
    assert stored["temperature_C"] is None and stored["rh_pv_pct"] is None


# ── a concurrent writer and a vanished measurement ───────────────────────────

def test_register_board_concurrent_writer_unique_violation_refused_as_registry_error(
        store, monkeypatch):
    """The other writer lands between the Python check and the INSERT; the schema's
    UNIQUE fires, and the operator sees the module's refusal, not an IntegrityError."""
    import sqlite3

    conn = store._conn
    reg.ensure_tables(conn)
    other = sqlite3.connect(conn.execute("PRAGMA database_list").fetchone()[2])
    real = reg.lookup_board
    raced = []

    def _late_check(c, label):
        if not raced:
            raced.append(True)
            with other:
                other.execute("INSERT INTO physical_boards (label, label_key, pcb_name, "
                              "registered_at) VALUES ('b7', 'b7', 'x', 'now')")
            return None
        return real(c, label)
    monkeypatch.setattr(reg, "lookup_board", _late_check)
    try:
        with pytest.raises(reg.BoardRegistryError, match="by another writer"):
            reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    finally:
        other.close()
    assert [b.label for b in reg.list_boards(conn)] == ["b7"]


def test_baseline_rows_measurement_row_absent_flagged_missing(store):
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with conn:
        reg.insert_baselines(conn, [_row("B7", 1, 101)])
    (row,) = reg.baseline_rows(conn, "B7")
    assert row["measurement_missing"] == 1 and row["invalid_reason"] is None


def test_record_request_same_run_twice_first_wins(store):
    conn = store._conn
    reg.register_board(conn, "B7", "SoftAE_EIS_4Stripe")
    with conn:
        assert reg.record_request(conn, "B7", "r1", [3, 1, 2], "requested") is True
        assert reg.record_request(conn, "B7", "r1", [9], "other") is False
    assert reg.baseline_requests(conn, "B7") == [
        {"run_id": "r1", "channels": [1, 2, 3], "basis": "requested",
         "created_at": reg.baseline_requests(conn, "B7")[0]["created_at"]}]


def test_baseline_requests_store_predating_table_unknown(store):
    reg.register_board(store._conn, "B7", "SoftAE_EIS_4Stripe")
    store._conn.execute("DROP TABLE board_baseline_requests")
    assert reg.baseline_requests(store._conn, "B7") == reg.NO_TABLE
