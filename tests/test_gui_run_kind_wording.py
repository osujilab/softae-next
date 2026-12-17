"""Every GUI surface names the run by its kind, not as "campaign" (fix wave item 4).

An adoption read, a hand-cast read and the hand-cast chain hold the rig under
their own kinds (``campaign_discovery.CONTROLLABLE_KINDS``), and the operator's
word for each is :data:`~softae.core.campaign_discovery.KIND_NOUNS`. Each test
here is one surface, parametrised over every controllable kind, so a new kind
is covered the day it is added and a surface that hard-codes "campaign" fails
for three of the four.

The Manual Control head line (``tab_manual.py``) is not covered here: it is
deferred while that file carries other work.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from softae.core.campaign_discovery import (
    CONTROLLABLE_KINDS,
    KIND_CAMPAIGN,
    KIND_NOUNS,
    find_running_campaign,
)
from softae.core.campaign_events import events_path
from softae.gui.launch_mode import LaunchMode
from softae.gui.main_window import MainWindow
from softae.gui.widgets.campaign_control import (
    CampaignControlBar,
    CampaignControlRequester,
)

KINDS = pytest.mark.parametrize("kind", CONTROLLABLE_KINDS)


@dataclass(frozen=True)
class _Lock:
    what: str
    log_path: str
    pid: int = 4242
    started_at: str = "2026-12-16T09:00:00"
    host: str = "rig-pc"

    def describe(self) -> str:
        return f"PID {self.pid} — {self.what}"


def _lock(kind: str, run_dir: str = "/runs/r1") -> _Lock:
    return _Lock(what=f"{kind}:batch1_sheet:r1", log_path=run_dir)


def _wrong_word(kind: str) -> str | None:
    """The word a kind's surface must not say, or ``None`` for a campaign."""
    return None if kind == KIND_CAMPAIGN else "campaign"


def _bar(kind: str, run_dir: str, **kwargs) -> CampaignControlBar:
    lock = _lock(kind, run_dir)
    return CampaignControlBar(
        discover=lambda: find_running_campaign(lock_reader=lambda: lock),
        confirm=lambda *_a: True, **kwargs)


def _attached_mode(kind: str) -> LaunchMode:
    lock = _lock(kind)
    return LaunchMode(attached=True, campaign=("batch1_sheet", "r1"),
                      run_dir=lock.log_path, holder=lock, reason="attached for a test")


# ── Pause/Abort bar (campaign_control.py) ───────────────────────────────────


@KINDS
def test_control_bar_kind_target_buttons_and_title_say_kind_noun(qapp, tmp_path, kind):
    gui_bar = _bar(kind, str(tmp_path))
    noun = KIND_NOUNS[kind]
    texts = [gui_bar.title(), gui_bar._btn_pause.text(), gui_bar._btn_abort.text()]
    assert noun in gui_bar.title()
    assert noun.title() in gui_bar._btn_pause.text()
    assert noun.title() in gui_bar._btn_abort.text()
    if _wrong_word(kind):
        assert not any("campaign" in text.lower() for text in texts), texts


@KINDS
def test_control_bar_kind_pending_and_ack_name_kind_noun(qapp, tmp_path, kind):
    gui_bar = _bar(kind, str(tmp_path))
    noun = KIND_NOUNS[kind]
    gui_bar._btn_pause.click()
    gui_bar.refresh()
    assert f"waiting for the {noun} to acknowledge" in gui_bar._lbl_status.text()

    with events_path(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "control_ack", "seq": 1, "action": "pause",
                             "outcome": "applied"}) + "\n")
    gui_bar.refresh()
    text = gui_bar._lbl_status.text()
    assert f"the {noun} accepted it." in text
    if _wrong_word(kind):
        assert "campaign" not in text.lower()
    assert noun.title() in gui_bar._btn_pause.text()       # now "Resume <Noun>"


@KINDS
def test_control_bar_kind_write_failure_names_kind_noun(qapp, tmp_path, kind):
    def explode(*_a, **_k):
        raise PermissionError("read-only run directory")

    gui_bar = _bar(kind, str(tmp_path), requester_factory=lambda run_dir:
                   CampaignControlRequester(run_dir, writer=explode))
    gui_bar._btn_abort.click()
    assert f"The {KIND_NOUNS[kind]} has not been asked to stop." in (
        gui_bar._lbl_status.text())


# ── Main window, attach mode (main_window.py) ───────────────────────────────


@KINDS
def test_attach_notice_kind_holder_names_kind_noun(qapp, kind):
    label = MainWindow._build_attach_notice(SimpleNamespace(_launch_mode=_attached_mode(kind)))
    text = label.text()
    assert f"{KIND_NOUNS[kind]} 'batch1_sheet' (run r1) owns the rig" in text
    if _wrong_word(kind):
        assert "campaign 'batch1_sheet'" not in text


@KINDS
def test_attached_holder_badge_kind_holder_names_kind_noun(kind):
    phrase = MainWindow._attached_holder(SimpleNamespace(_launch_mode=_attached_mode(kind)))
    assert phrase == f"{KIND_NOUNS[kind]} 'batch1_sheet'"


# ── Init tab, Connect refused in an attached window (tab_init.py) ───────────


@KINDS
def test_connect_refusal_kind_holder_names_kind_noun(qapp, monkeypatch, kind):
    from softae.gui.tabs import tab_init

    shown: list[str] = []
    monkeypatch.setattr(tab_init.QMessageBox, "warning",
                        lambda _parent, _title, text: shown.append(text))
    stub = SimpleNamespace(_launch_mode=_attached_mode(kind))
    assert tab_init.InitCalibrationTab._refuse_if_attached(stub, "Connect All") is True
    [text] = shown
    assert f"while {KIND_NOUNS[kind]} 'batch1_sheet' (run r1) held the rig" in text
    if _wrong_word(kind):
        assert "campaign 'batch1_sheet'" not in text
