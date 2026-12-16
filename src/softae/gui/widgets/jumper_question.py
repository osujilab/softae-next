"""The CLI's jumper questions, asked by the GUI before a child gets ``--yes``.

:class:`JumperQuestion` is the commissioning one, split out of
:mod:`softae.gui.widgets.calibration_launcher`, which looks the class up through its
own module global so a test can substitute it there. :class:`LaunchJumperQuestion`
is the campaign launch's (``launch_jumper``), asked by the campaign handover.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
)

from softae.analysis.eis.policy import RE_STATES

#: ``softae-commission run --electrode-mode`` choices. They are a literal in
#: ``commission.build_parser`` rather than an importable name, so this copy is pinned to
#: the parser by a test instead of being trusted to stay in step.
ELECTRODE_MODES = ("two", "three")

#: The CLI's own jumper question (``commission._cmd_run``), word for word.
JUMPER_QUESTION = "Is RE tied to CE (two-electrode)?"


class JumperQuestion(QDialog):
    """The CLI's jumper question, asked before a commissioning run gets ``--yes``.

    ``--yes`` skips the CLI's prompts, and the CLI refuses it for a two-terminal role
    unless ``--electrode-mode`` answers the jumper question explicitly. So the question
    is asked here instead — and **nothing is pre-selected**: a default would let a
    click-through record a bench connection nobody looked at, which is the fabricated
    provenance the CLI guard exists to stop. Confirm stays disabled until both are
    answered.
    """

    def __init__(self, role: str, install: str, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Jumper — {role}")
        layout = QVBoxLayout(self)
        note = QLabel(
            f"<b>Install:</b> {install}<br><br>"
            "<b>JUMPER:</b> tie RE to CE at the connector (two-electrode sensing). "
            "A two-terminal load gives the reference no ionic path, so in "
            "three-electrode mode RE floats and the value is uncalibratable — "
            "it will be REFUSED.")
        note.setWordWrap(True)
        layout.addWidget(note)

        self._mode = self._unanswered(ELECTRODE_MODES)
        self._re = self._unanswered(RE_STATES)
        form = QFormLayout()
        form.addRow(JUMPER_QUESTION + " (--electrode-mode)", self._mode)
        form.addRow("What closes the RE loop? (--re-connection)", self._re)
        layout.addLayout(form)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Hardware is in place — record these answers")
        self._ok.setEnabled(False)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

    def _unanswered(self, items: tuple[str, ...]) -> QComboBox:
        box = QComboBox()
        box.addItems(list(items))
        box.setPlaceholderText("— answer —")
        box.setCurrentIndex(-1)
        box.currentIndexChanged.connect(
            lambda _i: self._ok.setEnabled(self.answers() is not None))
        return box

    def answers(self) -> tuple[str, str] | None:
        """``(electrode_mode, re_connection)``, or None until both are chosen."""
        if self._mode.currentIndex() < 0 or self._re.currentIndex() < 0:
            return None
        return self._mode.currentText(), self._re.currentText()


class LaunchJumperQuestion(QDialog):
    """``softae-campaign run``'s RE-jumper question, asked before the handover.

    The child is started with no terminal, so it cannot ask; the answer travels as
    ``--re-tied`` / ``--re-untied``. **Nothing is pre-selected**, for
    :class:`JumperQuestion`'s reason: the answer is stamped on every spectrum, and
    a default would let a click-through record a connector nobody looked at.
    """

    def __init__(self, parent: Any = None) -> None:
        from softae.core.launch_jumper import QUESTION

        super().__init__(parent)
        self.setWindowTitle("RE-to-CE jumper")
        layout = QVBoxLayout(self)
        note = QLabel(
            f"<b>{QUESTION}</b><br><br>Look at the connector. The answer is recorded "
            "on every spectrum this campaign takes (tied: a two-electrode read).")
        note.setWordWrap(True)
        layout.addWidget(note)

        self._tied = QRadioButton("Yes: RE is tied to CE (jumper on)")
        self._untied = QRadioButton("No: RE is not tied (jumper off)")
        self._group = QButtonGroup(self)
        for button in (self._tied, self._untied):
            self._group.addButton(button)
            layout.addWidget(button)
        self._group.buttonToggled.connect(
            lambda *_a: self._ok.setEnabled(self.answer() is not None))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText("Record this answer")
        self._ok.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def answer(self) -> bool | None:
        """``True`` tied, ``False`` not tied, ``None`` until one is chosen."""
        if self._tied.isChecked():
            return True
        return False if self._untied.isChecked() else None


def ask_launch_jumper(parent: Any = None) -> bool | None:
    """The operator's answer, or ``None`` when the dialog was cancelled."""
    dialog = LaunchJumperQuestion(parent)
    if dialog.exec() != int(QDialog.DialogCode.Accepted):
        return None
    return dialog.answer()
