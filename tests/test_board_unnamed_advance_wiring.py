"""The campaign start guard's unattended board advances warn when the new board has no name.

Operator ruling (board_swap_name_spec N6): an advance with nobody there to name the plate
proceeds nameless, with a WARN ``board_unnamed`` alert naming the board id. These tests
drive ``_prepare_electrode_allocator`` directly on a temp ``DataStore``; nothing touches
the production project and nothing actuates.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from softae.core import board_registry as reg
from softae.core.autonomous_loop import BoardCheck
from softae.core.autonomous_wiring import _prepare_electrode_allocator
from softae.core.data_store import DataStore

PCB = "SoftAE_EIS_4Stripe"
CAPACITY = 4


@pytest.fixture(autouse=True)
def _pcbs(monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "pcb_configs", lambda: {PCB: {}})
    monkeypatch.setattr(loader, "default_pcb_name", lambda: PCB)


@pytest.fixture()
def store(tmp_path):
    ds = DataStore(tmp_path / "proj")
    try:
        yield ds
    finally:
        ds.close()


def _spec() -> SimpleNamespace:
    # The guard reads only these two fields of the campaign spec.
    return SimpleNamespace(electrode_capacity=CAPACITY, electrode_start=1)


def _fill_board(store: DataStore, board_id: int = 0) -> None:
    for well in range(1, CAPACITY + 1):
        store.record_electrode_cast(board_id, well)
    assert store.occupied_electrodes(board_id) == set(range(1, CAPACITY + 1))


def _cast_one(store: DataStore, board_id: int = 0) -> None:
    store.record_electrode_cast(board_id, 1)
    assert store.occupied_electrodes(board_id) == {1}


def _prepare(store: DataStore, decision: BoardCheck):
    return asyncio.run(_prepare_electrode_allocator(
        _spec(), store, lambda bid, occ: decision, lambda *a, **k: None))


def _unnamed_alerts(store: DataStore) -> list[dict]:
    return [a for a in store.query_alerts() if a["kind"] == "board_unnamed"]


@pytest.mark.parametrize("registry", [False, True], ids=["no_registry", "registry"])
def test_prepare_allocator_full_board_auto_advance_warns_once_naming_board(store, registry):
    if registry:
        reg.register_plate(store._conn, "Spare")              # a registry, board 1 unnamed
    _fill_board(store)
    assert store.current_board_id() == 0

    alloc = _prepare(store, BoardCheck.RESUME)

    assert alloc is not None and alloc.board_index == 1
    assert store.current_board_id() == 1                       # premise: it advanced
    (alert,) = _unnamed_alerts(store)
    assert alert["severity"] == "warning"
    assert "Board 1 has no name" in alert["message"]
    assert "campaign start (board full)" in alert["message"]
    assert alert["details"]["board_id"] == 1


def test_prepare_allocator_full_board_auto_advance_named_board_no_alert(store):
    # No production path names a board id ahead of the pointer (assign_label refuses
    # one), so the name is written straight into the registry's assignment table.
    reg.register_plate(store._conn, "NewBoard1")
    with store._conn:
        store._conn.execute(
            "INSERT INTO board_assignments (board_id, label, assigned_at) "
            "VALUES (1, 'NewBoard1', 'now')")
    assert reg.board_name(store, 1) == "'NewBoard1'"           # premise: board 1 is named
    _fill_board(store)

    alloc = _prepare(store, BoardCheck.RESUME)

    assert alloc is not None and store.current_board_id() == 1  # premise: it advanced
    assert _unnamed_alerts(store) == []


def test_prepare_allocator_fresh_answer_advance_warns_once_naming_board(store):
    _cast_one(store)

    alloc = _prepare(store, BoardCheck.FRESH)

    assert alloc is not None and alloc.board_index == 1
    assert store.current_board_id() == 1                       # premise: it advanced
    (alert,) = _unnamed_alerts(store)
    assert "Board 1 has no name" in alert["message"]
    assert "campaign start (fresh board answer)" in alert["message"]


def test_prepare_allocator_resume_with_free_wells_no_advance_no_alert(store):
    _cast_one(store)

    alloc = _prepare(store, BoardCheck.RESUME)

    assert alloc is not None and alloc.board_index == 0
    assert store.current_board_id() == 0
    assert _unnamed_alerts(store) == []
