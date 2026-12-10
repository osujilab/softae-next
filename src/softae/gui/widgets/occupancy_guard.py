"""Warn-before-recast guard for single-use electrode wells.

Drop-cast wells are single use: casting twice into one wastes the sample and
corrupts the measurement.  When a manual pump or an HT run is about to cast into
a well the :class:`~softae.core.data_store.DataStore` already records as
occupied, this asks the operator whether the board has been physically replaced
(a fresh plate resets occupancy), the cast should proceed anyway on the same
board (a deliberate re-cast/touch-up), or be cancelled.

The check runs against a ``board_id`` (the project's monotonic board counter);
answering *replaced* advances to a fresh, empty board id so subsequent casts do
not collide with the retired plate's record. Answering *cast anyway* keeps the
same board id — the well's occupancy record is simply re-affirmed.

Every swap logged here names its plate (``board_swap_name_spec``): a
:class:`BoardNameDialog` registers or adopts the label through the same registry
code as ``softae-board register``, then advances and assigns in one transaction.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Callable

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from softae.core import board_registry as reg

if TYPE_CHECKING:
    from softae.core.data_store import DataStore

#: ``commit(label, pcb, note)`` -> an error message to show, or ``None`` on success.
CommitFn = Callable[[str, str, str], "str | None"]


class BoardNameDialog(QDialog):
    """Name the plate going in: a required label, its board type, an optional note.

    The confirm button stays disabled while the name is blank. ``commit`` does the
    store work; a refusal is shown here and the dialog stays open, so nothing
    advances until a name is accepted or the operator cancels. ``committed`` is the
    answer, read after ``exec()`` (tests click :attr:`confirm_button` directly).
    """

    def __init__(self, parent: QWidget | None, *, title: str, intro: str,
                 confirm_text: str, commit: CommitFn, pcb_names: list[str],
                 default_pcb: str | None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._commit = commit
        self.committed = False

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("the label written on the plate")
        self.pcb_combo = QComboBox()
        self.pcb_combo.addItems(pcb_names)
        if default_pcb in pcb_names:
            self.pcb_combo.setCurrentText(default_pcb)
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("optional")
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b00020;")
        self.error_label.hide()

        form = QFormLayout()
        form.addRow("Board name", self.name_edit)
        # A choice only when there is one to make; otherwise the type is stated.
        form.addRow("Board type", self.pcb_combo if len(pcb_names) > 1
                    else QLabel(default_pcb or "(no [pcb.*] type configured)"))
        form.addRow("Note", self.note_edit)

        buttons = QDialogButtonBox()
        self.confirm_button = buttons.addButton(confirm_text,
                                                QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        # Not `buttons.accepted`: accepting is decided by the commit, not the click.
        self.confirm_button.clicked.connect(self._on_confirm)
        self.confirm_button.setEnabled(False)
        self.confirm_button.setDefault(True)
        self.name_edit.textChanged.connect(
            lambda text: self.confirm_button.setEnabled(bool(text.strip())))

        intro_label = QLabel(intro)
        intro_label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(intro_label)
        layout.addLayout(form)
        layout.addWidget(self.error_label)
        layout.addWidget(buttons)

    def pcb_name(self) -> str:
        return self.pcb_combo.currentText()

    def _on_confirm(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            return
        error = self._commit(name, self.pcb_name(), self.note_edit.text().strip())
        if error:
            self.error_label.setText(error)
            self.error_label.show()
            return
        self.committed = True
        self.accept()


def _named_swap(parent: QWidget | None, data_store: "DataStore", *, board_id: int,
                title: str, intro: str, confirm_text: str) -> reg.NamedSwap | None:
    """Ask for the plate's name, then register/adopt it and advance to *board_id*.

    ``None`` when the operator cancels; nothing is advanced then.
    """
    from softae.config import loader

    done: list[reg.NamedSwap] = []

    def commit(label: str, pcb: str, note: str) -> str | None:
        try:
            done.append(reg.name_and_advance(data_store, label, pcb, note,
                                             board_id=board_id))
        except Exception as exc:  # noqa: BLE001 - shown in the dialog, which stays open
            kind = "Refused" if isinstance(exc, reg.BoardRegistryError) else (
                f"Failed ({type(exc).__name__})")
            return f"{kind}: {exc}. The board was not advanced."
        return None

    dialog = BoardNameDialog(
        parent, title=title, intro=intro, confirm_text=confirm_text, commit=commit,
        pcb_names=sorted(loader.pcb_configs()), default_pcb=loader.default_pcb_name())
    dialog.exec()
    return done[0] if dialog.committed and done else None


class BoardReplacedDecision(Enum):
    """Operator's answer to the occupied-well prompt."""

    FRESH = "fresh"        # board physically replaced → cast on a fresh board id
    CAST_ANYWAY = "cast_anyway"  # same board, deliberate re-cast into the well
    CANCEL = "cancel"      # do not cast (occupancy record stands)


def occupied_conflicts(
    data_store: "DataStore | None", board_id: int, electrodes: "set[int] | list[int]"
) -> set[int]:
    """Electrodes among ``electrodes`` already recorded occupied on ``board_id``."""
    if data_store is None:
        return set()
    try:
        occupied = set(data_store.occupied_electrodes(board_id))
    except Exception:
        return set()
    return {int(e) for e in electrodes} & occupied


def prompt_board_replaced(
    parent: QWidget | None, board_id: int, conflicts: "set[int]",
    data_store: "DataStore | None" = None,
) -> BoardReplacedDecision:
    """Modal: some wells are recorded occupied — how should this cast proceed?

    Returns :attr:`BoardReplacedDecision.FRESH` (replaced → proceed on a fresh
    board), :attr:`BoardReplacedDecision.CAST_ANYWAY` (same board, deliberate
    re-cast), or :attr:`BoardReplacedDecision.CANCEL` (dismissed or declined).

    With a *data_store*, *Board replaced* then asks for the plate's name and, once
    it is accepted, has already advanced the store to ``board_id + 1`` and named
    it; cancelling the name step cancels the cast.
    """
    wells = ", ".join(f"E{e}" for e in sorted(conflicts))
    box = QMessageBox(parent)
    box.setWindowTitle("Occupied Well")
    box.setIcon(QMessageBox.Icon.Warning)
    box.setText(
        f"This cast targets {'a well' if len(conflicts) == 1 else 'wells'} already "
        f"recorded as occupied on board {board_id}: {wells}."
    )
    box.setInformativeText(
        "Drop-cast wells are single use. Has the electrode board been replaced "
        "with a fresh plate?\n\n"
        "• Board replaced — occupancy resets; cast on a fresh board.\n"
        "• Same board, cast anyway — deliberate re-cast into the existing well.\n"
        "• Cancel — do not cast (the existing record stands)."
    )
    fresh_btn = box.addButton("Board replaced", QMessageBox.ButtonRole.YesRole)
    anyway_btn = box.addButton("Same board, cast anyway", QMessageBox.ButtonRole.NoRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(box.button(QMessageBox.StandardButton.Cancel))
    box.exec()
    clicked = box.clickedButton()
    if clicked is fresh_btn:
        if data_store is None:
            return BoardReplacedDecision.FRESH
        named = _named_swap(
            parent, data_store, board_id=board_id + 1, title="Name the fresh board",
            intro=(f"Board {board_id} is being replaced. Name the plate going in; "
                   f"it becomes board {board_id + 1}. Cancel cancels this cast."),
            confirm_text="Cast on this board")
        return BoardReplacedDecision.CANCEL if named is None else BoardReplacedDecision.FRESH
    if clicked is anyway_btn:
        return BoardReplacedDecision.CAST_ANYWAY
    return BoardReplacedDecision.CANCEL


def prompt_log_board_swap(
    parent: QWidget | None, data_store: "DataStore | None"
) -> int | None:
    """Operator-initiated board swap: confirm, advance the board, reset positions.

    The counterpart to :func:`prompt_board_replaced`, which only fires *reactively*
    when a cast happens to collide with an occupied well. An operator who swaps a
    plate between runs has no such collision to trigger on, so without this the
    stale occupancy sits there until the next conflict — and the electrode map
    keeps showing the retired plate's wells as occupied.

    Returns the new board id, or ``None`` if there is no store or the operator
    declined. Confirmation is required because the pointer is **monotonic**: an
    accidental swap cannot be undone by swapping back, it just burns a board id
    and orphans the real plate's occupancy record. The plate's name is required
    and is registered (or adopted) before anything advances.
    """
    if data_store is None:
        return None
    try:
        board_id = data_store.current_board_id()
        occupied = data_store.occupied_electrodes(board_id)
    except Exception:
        return None

    swap = _named_swap(
        parent, data_store, board_id=board_id + 1, title="Log Board Swap",
        intro=(f"Log a fresh electrode board? Board {board_id} currently has "
               f"{len(occupied)} well(s) recorded as cast.\n\n"
               f"This advances to board {board_id + 1} and clears the occupancy "
               "display, so every well is available again. "
               f"Board {board_id}'s records are kept — past runs stay interpretable. "
               "Only do this once the plate is physically replaced; the board "
               "counter cannot be moved back.\n\n"
               "Name the plate going in (the label written on it). A name already "
               "registered with softae-board and not yet used is adopted."),
        confirm_text="Log swap")
    if swap is None:
        return None

    from softae.core.alerts import INFO, Alert, raise_alert

    # Durable provenance: an unattended campaign's data is only interpretable if
    # you can tell which physical plate a sample landed on.
    label = swap.board.label
    raise_alert(
        Alert(
            kind="board_swap",
            severity=INFO,
            message=(
                f"Board swap logged by operator: board {board_id} → {swap.board_id} "
                f"{label!r}{' (registered earlier, adopted)' if swap.adopted else ''} "
                f"({len(occupied)} well(s) had been cast)."
            ),
            details={"previous_board": board_id, "new_board": swap.board_id,
                     "label": label, "adopted": swap.adopted,
                     "previous_occupied": sorted(occupied)},
        ),
        data_store=data_store,
    )
    return swap.board_id
