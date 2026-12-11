"""The campaign start guard's board advances warn when the new board has no name.

Operator ruling (board_swap_name_spec N6): an advance with nobody there to name the plate
proceeds nameless, with a WARN ``board_unnamed`` alert naming the board id. Since the
2026-12-09 ruling the only advance at campaign start is the FRESH answer; a full board
under RESUME is refused (``BoardFullAtLaunch``) and warns about nothing. These tests
drive ``_prepare_electrode_allocator`` directly on a temp ``DataStore``; nothing touches
the production project and nothing actuates.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from softae.core import board_registry as reg
from softae.core.autonomous_loop import BoardCheck
from softae.core.autonomous_wiring import BoardFullAtLaunch, _prepare_electrode_allocator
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
def test_prepare_allocator_full_board_resume_refused_no_unnamed_alert(store, registry):
    # Operator ruling 2026-12-09: a launch onto a full board is refused, so there is
    # no unattended advance at campaign start left to warn about. The refusal itself
    # and the unmoved pointer are asserted in test_launch_full_board.py and
    # test_autonomous_wiring.py; this file owns only the alert half.
    if registry:
        reg.register_plate(store._conn, "Spare")              # a registry, board 1 unnamed
    _fill_board(store)

    with pytest.raises(BoardFullAtLaunch):
        _prepare(store, BoardCheck.RESUME)

    assert _unnamed_alerts(store) == []


def test_prepare_allocator_full_named_board_refusal_names_the_board(store):
    # Board 0 is the one reached, so the operator's backfill can name it directly.
    reg.register_plate(store._conn, "B7")
    reg.assign_label(store, "B7", 0)
    assert reg.board_name(store, 0) == "'B7'"                  # premise: board 0 is named
    _fill_board(store)

    with pytest.raises(BoardFullAtLaunch) as refused:
        _prepare(store, BoardCheck.RESUME)

    assert str(refused.value).startswith("Board 0 ('B7') is full")
    assert store.current_board_id() == 0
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
