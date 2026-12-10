"""Operator-initiated board swap — log a fresh plate and reset the positions."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from softae.core import board_registry as reg
from softae.core.data_store import DataStore
from softae.gui.widgets import occupancy_guard as og
from softae.gui.widgets.occupancy_guard import (
    occupied_conflicts,
    prompt_log_board_swap,
)


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def store(tmp_path: Path, monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "pcb_configs", lambda: {"SoftAE_EIS_4Stripe": {}})
    monkeypatch.setattr(loader, "default_pcb_name", lambda: "SoftAE_EIS_4Stripe")
    ds = DataStore(tmp_path / "proj")
    yield ds
    ds.close()


def _answer(monkeypatch, name: str | None):
    """Drive the name dialog without a modal loop: type *name* and confirm, or cancel."""
    def fake_exec(self):
        if name is not None:
            self.name_edit.setText(name)
            self.confirm_button.click()
        if not self.committed:
            self.reject()
        return int(self.committed)

    monkeypatch.setattr(og.BoardNameDialog, "exec", fake_exec)


# ── The store operation ──────────────────────────────────────────────────────

class TestAdvanceBoard:
    def test_advance_moves_to_a_fresh_empty_board(self, store):
        store.record_electrode_cast(1, 5)
        store.record_electrode_cast(1, 6)
        assert store.occupied_electrodes(1) == {5, 6}

        new_id = store.advance_board()

        assert new_id == 2
        assert store.current_board_id() == 2
        assert store.occupied_electrodes(2) == set()

    def test_history_is_preserved_not_erased(self, store):
        """The reset is a new namespace — past runs must stay interpretable."""
        store.record_electrode_cast(1, 5)
        store.advance_board()
        assert store.occupied_electrodes(1) == {5}

    def test_advance_from_a_pristine_project(self, store):
        assert store.current_board_id() == 0
        assert store.advance_board() == 1

    def test_repeated_swaps_keep_climbing(self, store):
        assert [store.advance_board() for _ in range(3)] == [1, 2, 3]

    def test_conflicts_clear_after_a_swap(self, store):
        """The point of the feature: previously-cast wells become available."""
        store.record_electrode_cast(1, 5)
        assert occupied_conflicts(store, store.current_board_id(), [5]) == {5}

        new_id = store.advance_board()
        assert occupied_conflicts(store, new_id, [5]) == set()


# ── The operator prompt ──────────────────────────────────────────────────────

class TestPrompt:
    def test_prompt_log_board_swap_named_confirm_advances_and_assigns(
            self, qapp, store, monkeypatch):
        store.record_electrode_cast(1, 5)
        _answer(monkeypatch, "NewBoard1")

        assert prompt_log_board_swap(None, store) == 2
        assert store.current_board_id() == 2
        assert reg.label_for_board(store._conn, 2) == "NewBoard1"

    def test_prompt_log_board_swap_cancel_changes_nothing(self, qapp, store, monkeypatch):
        store.record_electrode_cast(1, 5)
        _answer(monkeypatch, None)

        assert prompt_log_board_swap(None, store) is None
        assert store.current_board_id() == 1
        assert store.occupied_electrodes(1) == {5}
        assert reg.has_tables(store._conn) is False     # nothing registered either

    def test_prompt_log_board_swap_no_store_returns_none(self, qapp):
        assert prompt_log_board_swap(None, None) is None

    def test_prompt_log_board_swap_alert_records_ids_and_name(self, qapp, store, monkeypatch):
        """Provenance: which physical plate a sample landed on must outlive the session."""
        store.record_electrode_cast(1, 5)
        _answer(monkeypatch, "NewBoard1")

        prompt_log_board_swap(None, store)

        swaps = [a for a in store.query_alerts() if a["kind"] == "board_swap"]
        assert len(swaps) == 1
        assert "board 1 → 2 'NewBoard1'" in swaps[0]["message"]
        assert swaps[0]["details"]["label"] == "NewBoard1"
        assert swaps[0]["details"]["adopted"] is False
