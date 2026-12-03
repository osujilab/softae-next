"""The CLI's jumper question, asked by the calibration launcher before ``--yes``.

Split out of :mod:`softae.gui.widgets.calibration_launcher`, which looks the class up
through its own module global so a test can substitute it there.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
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
