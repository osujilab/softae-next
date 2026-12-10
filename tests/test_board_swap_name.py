"""A GUI-logged board swap requires the plate's name (board_swap_name_spec N2, N3, N5, N6).

The dialog is driven without a modal loop: ``BoardNameDialog.exec`` is replaced by a
function that types into the real widgets and clicks the real confirm button, so the
enable rule and the commit path are the production ones. Temp stores only.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QComboBox, QMessageBox

from softae.core import board_registry as reg
from softae.core.data_store import DataStore
from softae.gui.widgets.occupancy_guard import (
    BoardNameDialog,
    BoardReplacedDecision,
    prompt_board_replaced,
    prompt_log_board_swap,
)


@pytest.fixture
def store(tmp_path: Path):
    ds = DataStore(tmp_path / "proj")
    yield ds
    ds.close()


@pytest.fixture
def one_pcb(monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "pcb_configs", lambda: {"SoftAE_EIS_4Stripe": {}})
    monkeypatch.setattr(loader, "default_pcb_name", lambda: "SoftAE_EIS_4Stripe")


def _dialog(commit=None, pcbs=("SoftAE_EIS_4Stripe",), default="SoftAE_EIS_4Stripe"):
    return BoardNameDialog(None, title="t", intro="i", confirm_text="Log swap",
                           commit=commit or (lambda *a: None), pcb_names=list(pcbs),
                           default_pcb=default)


def _drive(monkeypatch, *names: str, errors: list[str] | None = None):
    """Type each name in turn and confirm; cancel if none was accepted."""
    def fake_exec(self):
        for name in names:
            self.name_edit.setText(name)
            self.confirm_button.click()
            if errors is not None:
                errors.append(self.error_label.text() if not self.committed else "")
            if self.committed:
                return 1
        self.reject()
        return 0

    monkeypatch.setattr(BoardNameDialog, "exec", fake_exec)


def _no_name_dialog(monkeypatch):
    def fail(self):
        raise AssertionError("the name dialog was opened")
    monkeypatch.setattr(BoardNameDialog, "exec", fail)


def _click_board_replaced(monkeypatch):
    def fake_exec(self):
        self._picked = next(b for b in self.buttons()
                            if self.buttonRole(b) == QMessageBox.ButtonRole.YesRole)
        return 0
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton",
                        lambda self: getattr(self, "_picked", None))


# ── the dialog ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["", "   ", "\t"])
def test_board_name_dialog_blank_name_confirm_disabled(qapp, text):
    dlg = _dialog()
    dlg.name_edit.setText("x")
    assert dlg.confirm_button.isEnabled()                      # premise: it can enable
    dlg.name_edit.setText(text)
    assert not dlg.confirm_button.isEnabled()


def test_board_name_dialog_blank_name_never_reaches_commit(qapp):
    commit = MagicMock(return_value=None)
    dlg = _dialog(commit)
    dlg.name_edit.setText("  ")
    dlg.confirm_button.click()
    dlg._on_confirm()                                          # the guard behind the button
    commit.assert_not_called()
    assert dlg.committed is False


def test_board_name_dialog_refusal_shown_and_stays_open(qapp):
    commit = MagicMock(side_effect=["Refused: no.", None])
    dlg = _dialog(commit)
    dlg.name_edit.setText("B7")
    dlg.confirm_button.click()
    assert dlg.committed is False
    assert dlg.result() == 0                                   # not accepted
    assert dlg.error_label.text() == "Refused: no."
    assert not dlg.error_label.isHidden()

    dlg.confirm_button.click()
    assert dlg.committed is True
    assert commit.call_args_list[-1].args == ("B7", "SoftAE_EIS_4Stripe", "")


def test_board_name_dialog_trims_name_and_note(qapp):
    commit = MagicMock(return_value=None)
    dlg = _dialog(commit)
    dlg.name_edit.setText("  NewBoard1 ")
    dlg.note_edit.setText(" spare ")
    dlg.confirm_button.click()
    assert commit.call_args.args == ("NewBoard1", "SoftAE_EIS_4Stripe", "spare")


def test_board_name_dialog_one_type_no_choice_offered(qapp):
    assert _dialog().findChildren(QComboBox) == []


def test_board_name_dialog_several_types_choice_defaults_to_config(qapp):
    dlg = _dialog(pcbs=("A_PCB", "SoftAE_EIS_4Stripe"), default="SoftAE_EIS_4Stripe")
    assert dlg.findChildren(QComboBox) == [dlg.pcb_combo]
    assert dlg.pcb_name() == "SoftAE_EIS_4Stripe"


# ── Log Board Swap (path A, and B through it) ────────────────────────────────

def test_prompt_log_board_swap_refused_name_then_cancel_board_unchanged(
        qapp, store, one_pcb, monkeypatch):
    reg.register_plate(store._conn, "Old")
    reg.retire_board(store._conn, "Old")
    store.advance_board()
    before = store.current_board_id()
    assert before == 1
    errors: list[str] = []
    _drive(monkeypatch, "Old", errors=errors)

    assert prompt_log_board_swap(None, store) is None
    assert store.current_board_id() == before
    assert "retired" in errors[0] and "was not advanced" in errors[0]
    assert [a for a in store.query_alerts() if a["kind"] == "board_swap"] == []


def test_prompt_log_board_swap_refused_then_new_name_accepted(
        qapp, store, one_pcb, monkeypatch):
    reg.register_plate(store._conn, "Old")
    reg.retire_board(store._conn, "Old")
    _drive(monkeypatch, "Old", "NewBoard1")

    assert prompt_log_board_swap(None, store) == 1
    assert reg.label_for_board(store._conn, 1) == "NewBoard1"


def test_prompt_log_board_swap_preregistered_name_adopted(qapp, store, one_pcb, monkeypatch):
    """The operator's case: registered with softae-board first, then the swap logged."""
    reg.register_plate(store._conn, "NewBoard1")
    store.advance_board()
    store.advance_board()
    _drive(monkeypatch, "newboard1")

    assert prompt_log_board_swap(None, store) == 3
    assert reg.label_for_board(store._conn, 3) == "NewBoard1"
    (alert,) = [a for a in store.query_alerts() if a["kind"] == "board_swap"]
    assert "(registered earlier, adopted)" in alert["message"]
    assert alert["details"]["adopted"] is True


def test_prompt_log_board_swap_assigned_name_refused(qapp, store, one_pcb, monkeypatch):
    _drive(monkeypatch, "NewBoard1")
    assert prompt_log_board_swap(None, store) == 1
    errors: list[str] = []
    _drive(monkeypatch, "NewBoard1", errors=errors)

    assert prompt_log_board_swap(None, store) is None
    assert "already the name of board 1" in errors[0]
    assert store.current_board_id() == 1


def test_prompt_log_board_swap_advance_fails_retry_in_dialog_adopts(
        qapp, store, one_pcb, monkeypatch):
    real = store.set_active_board
    calls: list[int] = []

    def locked_once(board_id, *, commit=True):
        calls.append(board_id)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(board_id, commit=commit)

    monkeypatch.setattr(store, "set_active_board", locked_once)
    errors: list[str] = []
    _drive(monkeypatch, "NewBoard1", "NewBoard1", errors=errors)

    assert prompt_log_board_swap(None, store) == 1
    assert "OperationalError" in errors[0] and "was not advanced" in errors[0]
    assert calls == [1, 1]
    assert reg.label_for_board(store._conn, 1) == "NewBoard1"


def test_prompt_log_board_swap_unconfigured_pcb_refused(qapp, store, monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "pcb_configs", lambda: {})
    monkeypatch.setattr(loader, "default_pcb_name", lambda: None)
    errors: list[str] = []
    _drive(monkeypatch, "NewBoard1", errors=errors)

    assert prompt_log_board_swap(None, store) is None
    assert "is not a [pcb.*] board type" in errors[0]
    assert store.current_board_id() == 0
    assert reg.has_tables(store._conn) is False


# ── "Board replaced" (paths E and F) ─────────────────────────────────────────

def test_prompt_board_replaced_with_store_name_given_advances_and_assigns(
        qapp, store, one_pcb, monkeypatch):
    _click_board_replaced(monkeypatch)
    _drive(monkeypatch, "NewBoard1")
    assert prompt_board_replaced(None, 0, {3}, store) is BoardReplacedDecision.FRESH
    assert store.current_board_id() == 1
    assert reg.label_for_board(store._conn, 1) == "NewBoard1"


def test_prompt_board_replaced_with_store_name_cancelled_cancels_cast(
        qapp, store, one_pcb, monkeypatch):
    _click_board_replaced(monkeypatch)
    _drive(monkeypatch)
    assert prompt_board_replaced(None, 0, {3}, store) is BoardReplacedDecision.CANCEL
    assert store.current_board_id() == 0


def test_prompt_board_replaced_without_store_asks_no_name(qapp, monkeypatch):
    _click_board_replaced(monkeypatch)
    _no_name_dialog(monkeypatch)
    assert prompt_board_replaced(None, 0, {3}) is BoardReplacedDecision.FRESH


class TestExperimentTabBoardReplaced:
    """Path E through the real prompt: the tab's gate, not a stubbed decision."""

    @pytest.fixture
    def tab(self, qapp, tmp_path):
        from softae.drivers.mock_factory import create_mock_manager
        from softae.gui.tabs.tab_experiment import ExperimentBuilderTab

        widget = ExperimentBuilderTab(create_mock_manager(config={}))
        ds = DataStore(tmp_path / "exp")
        ds.record_electrode_cast(0, 2)
        widget._data_store = ds
        yield widget, ds
        widget.close()
        ds.close()

    def _gate(self, widget) -> bool:
        wf = MagicMock()
        wf.metadata = {"mode": "deposition"}
        with patch.object(widget, "_selected_channels", return_value=[0, 1]):
            return widget._occupancy_gate(wf)

    def test_occupancy_gate_board_replaced_no_name_cancels_run(self, tab, monkeypatch):
        widget, ds = tab
        _click_board_replaced(monkeypatch)
        _drive(monkeypatch)
        assert self._gate(widget) is False
        assert ds.current_board_id() == 0

    def test_occupancy_gate_board_replaced_named_advances(self, tab, monkeypatch):
        widget, ds = tab
        _click_board_replaced(monkeypatch)
        _drive(monkeypatch, "NewBoard1")
        assert self._gate(widget) is True
        assert widget._active_board_id == 1 == ds.current_board_id()
        assert reg.label_for_board(ds._conn, 1) == "NewBoard1"


class TestManualTabBoardReplaced:
    """Path F: an occupied well under a head-down pump, through the real prompt."""

    @pytest.fixture
    def env(self, qapp, tmp_path, monkeypatch):
        from softae.core.deposition_steps import deposition_positions
        from softae.drivers.mock_factory import create_mock_manager
        from softae.gui.tabs.tab_manual import ManualControlTab
        from softae.gui.widgets import rig_owner

        monkeypatch.setattr(rig_owner, "foreign_rig_lock", lambda: None)
        manager = create_mock_manager(config={})
        ds = DataStore(tmp_path / "man")
        tab = ManualControlTab(manager, data_store=ds)
        manager.get("syringe").set_head_state(False)           # head DOWN: a cast
        ox, oy = deposition_positions().origin
        manager.get("stage").live_position = lambda: (ox, oy, 0.0)
        ds.record_electrode_cast(0, 1)
        assert tab._pending_cast_target() == (0, 1)            # premise: E1 is targeted
        yield tab, manager, ds
        pos_map = getattr(tab, "_pos_map", None)      # as tests/test_manual_occupancy.py
        worker = getattr(pos_map, "_pos_worker", None)
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait(2000)
        tab.close()
        ds.close()

    def test_infuse_board_replaced_no_name_does_not_pump_or_advance(
            self, env, monkeypatch, settle_qt):
        tab, manager, ds = env
        spy = MagicMock()
        manager.get("syringe").single_pump = spy
        _click_board_replaced(monkeypatch)
        _drive(monkeypatch)
        tab._on_infuse(0)
        settle_qt(tab)
        spy.assert_not_called()
        assert ds.current_board_id() == 0
        assert ds.occupied_electrodes(1) == set()

    def test_infuse_board_replaced_named_casts_on_new_board(
            self, env, monkeypatch, settle_qt):
        tab, manager, ds = env
        _click_board_replaced(monkeypatch)
        _drive(monkeypatch, "NewBoard1")
        tab._on_infuse(0)
        settle_qt(tab)
        assert ds.current_board_id() == 1
        assert ds.occupied_electrodes(1) == {1}
        assert reg.label_for_board(ds._conn, 1) == "NewBoard1"
