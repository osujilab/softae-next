"""Pause and Abort on a GUI surface — the request, and the answer to it.

Three things are pinned here, and each of them is a way the feature could look
finished while being useless:

**One discovery implementation.** The CLI and the buttons must not come to
disagree about "no campaign to control" — a terminal that refuses while a button
is live (or the reverse) leaves an operator with no way to tell which is right
about a rig mid-anneal. Every refusal branch is asserted through *both* surfaces
in the same test.

**Every ack outcome surfaces.** ``ignored_stale``, ``unreadable`` and
``handler_failed`` all mean the run is unchanged. A button that greys out on
press and comes back on a timer renders them identically to success, which is
the failure this widget exists to avoid.

**The GUI parks nothing.** Abort writes a file; the park happens in the process
that owns the sessions. A park issued from here would command instruments this
process never opened.

No rig, no lock file, no subprocess: discovery is driven by an injected reader
and the stream is fabricated on ``tmp_path``.
"""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import dataclass

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

from softae.core.campaign_discovery import (
    ABORT_LATENCY_NOTE,
    PAUSE_LATENCY_NOTE,
    RESUME_LATENCY_NOTE,
    find_running_campaign,
)
from softae.core.campaign_events import (
    CampaignNarrator,
    ControlWatcher,
    control_path,
    events_path,
    read_control_request,
    read_events,
    write_control_request,
)
from softae.gui.widgets import campaign_control
from softae.gui.widgets.campaign_control import (
    CampaignControlBar,
    CampaignControlRequester,
    outcome_note,
)
from softae.tools import campaign as campaign_cli

# ── Fixtures and helpers ────────────────────────────────────────────────────


@dataclass(frozen=True)
class _FakeLock:
    """Only the three fields discovery reads, plus the line it renders."""

    what: str = "campaign:demo:run-7"
    log_path: str = "/runs/run-7"
    pid: int = 4321

    def describe(self) -> str:
        return f"PID {self.pid} — {self.what}"


def _reader(lock):
    return lambda: lock


def _append_ack(run_dir, **fields) -> None:
    """Append one ``control_ack`` as the narrator would have written it."""
    with events_path(run_dir).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "control_ack", **fields}) + "\n")


def _yes(*_args) -> bool:
    return True


def _no(*_args) -> bool:
    return False


@pytest.fixture
def bar(qapp, tmp_path):
    """A bar aimed at ``tmp_path``, with Abort pre-confirmed."""
    return CampaignControlBar(run_dir=str(tmp_path), confirm=_yes)


# ── The shared discovery helper: one implementation, two surfaces ───────────


class TestSharedDiscovery:
    """Both surfaces must answer identically on all four branches."""

    @pytest.mark.parametrize(
        "lock, detail",
        [
            (None, "no process holds the rig."),
            (
                _FakeLock(what="workflow 'ht_sweep'", log_path=""),
                "the rig is held by something that is not a campaign — "
                "PID 4321 — workflow 'ht_sweep'",
            ),
            (
                _FakeLock(log_path=""),
                "the campaign did not publish a run directory — "
                "PID 4321 — campaign:demo:run-7",
            ),
        ],
    )
    def test_discovery_refusal_branch_reads_the_same_on_cli_and_gui(
        self, qapp, monkeypatch, lock, detail
    ):
        monkeypatch.setattr(
            "softae.core.campaign_discovery.read_run_lock", _reader(lock))

        target = find_running_campaign(lock_reader=_reader(lock))
        assert target.run_dir is None
        assert target.detail == detail

        # CLI path — the tuple `_cmd_control` reads.
        assert campaign_cli._running_campaign_run_dir() == (None, detail)

        # GUI path — the same clause, rendered on the widget.
        gui_bar = CampaignControlBar(
            discover=lambda: find_running_campaign(lock_reader=_reader(lock)))
        assert gui_bar.target.detail == detail
        assert gui_bar._lbl_target.text() == f"No campaign to control: {detail}"

    def test_discovery_live_campaign_names_the_same_run_dir_on_both_surfaces(
        self, qapp, monkeypatch
    ):
        lock = _FakeLock()
        monkeypatch.setattr(
            "softae.core.campaign_discovery.read_run_lock", _reader(lock))

        assert campaign_cli._running_campaign_run_dir() == (
            "/runs/run-7", "campaign:demo:run-7")

        gui_bar = CampaignControlBar(
            discover=lambda: find_running_campaign(lock_reader=_reader(lock)))
        assert gui_bar.target.run_dir == "/runs/run-7"
        assert gui_bar._btn_pause.isEnabled()
        assert gui_bar._btn_abort.isEnabled()

    def test_discovery_unreadable_lock_disables_the_buttons_rather_than_raising(
        self, qapp
    ):
        def explode():
            raise OSError("lock volume offline")

        gui_bar = CampaignControlBar(discover=explode)
        assert gui_bar.target.controllable is False
        assert not gui_bar._btn_abort.isEnabled()
        assert "could not be read" in gui_bar._lbl_target.text()


# ── The tooltips are the CLI's sentences, not a paraphrase ──────────────────


class TestLatencyTooltips:

    def test_tooltips_are_the_shared_latency_sentences_verbatim(self, bar):
        assert bar._btn_abort.toolTip() == ABORT_LATENCY_NOTE
        assert bar._btn_pause.toolTip() == PAUSE_LATENCY_NOTE

    @pytest.mark.parametrize(
        "action, note",
        [("abort", ABORT_LATENCY_NOTE),
         ("pause", PAUSE_LATENCY_NOTE),
         ("resume", RESUME_LATENCY_NOTE)],
    )
    def test_cli_control_prints_the_same_sentence_the_button_shows(
        self, tmp_path, capsys, action, note
    ):
        campaign_cli._cmd_control(
            Namespace(run_dir=str(tmp_path), action=action, reason=""))
        assert note in capsys.readouterr().out

    def test_abort_confirmation_quotes_the_latency_sentence_unsoftened(
        self, qapp, tmp_path
    ):
        seen: list[str] = []

        def capture(title, text):
            seen.append(text)
            return False

        gui_bar = CampaignControlBar(run_dir=str(tmp_path), confirm=capture)
        gui_bar._btn_abort.click()
        assert ABORT_LATENCY_NOTE in seen[0]


# ── Writing the request ─────────────────────────────────────────────────────


class TestControlWrite:

    def test_pause_press_writes_a_pause_request_at_seq_one(self, bar, tmp_path):
        bar._btn_pause.click()
        request = read_control_request(tmp_path)
        assert request.action == "pause"
        assert request.seq == 1
        assert request.reason == ""
        assert "softae GUI" in request.requested_by
        assert bar.pending.seq == 1

    def test_pause_press_after_an_existing_request_takes_the_next_seq(
        self, bar, tmp_path
    ):
        write_control_request(tmp_path, "abort", requested_by="someone else")
        bar._btn_pause.click()
        assert read_control_request(tmp_path).seq == 2
        assert bar.pending.seq == 2

    def test_abort_press_writes_an_abort_request_naming_the_operator(
        self, bar, tmp_path
    ):
        bar._btn_abort.click()
        request = read_control_request(tmp_path)
        assert request.action == "abort"
        assert "operator abort" in request.reason

    def test_abort_press_declined_at_the_prompt_writes_nothing(self, qapp, tmp_path):
        gui_bar = CampaignControlBar(run_dir=str(tmp_path), confirm=_no)
        gui_bar._btn_abort.click()
        assert read_control_request(tmp_path) is None
        assert gui_bar.pending is None

    def test_abort_press_declined_in_the_default_dialog_writes_nothing(
        self, qapp, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a, **k: QMessageBox.StandardButton.No)
        gui_bar = CampaignControlBar(run_dir=str(tmp_path))
        gui_bar._btn_abort.click()
        assert read_control_request(tmp_path) is None

    def test_press_while_pending_is_refused_until_the_ack_arrives(self, bar, tmp_path):
        bar._btn_pause.click()
        assert not bar._btn_pause.isEnabled()
        assert not bar._btn_abort.isEnabled()
        assert read_control_request(tmp_path).seq == 1

    def test_press_after_the_campaign_vanished_writes_nothing_and_says_why(
        self, qapp, tmp_path
    ):
        """Discovery is re-run at press time, not trusted from the last refresh.

        The buttons are driven by a 2 s poll, so a campaign that ended in the
        interval leaves a live-looking Abort behind. ``_on_abort`` is called
        directly here because a disabled button swallows the click.
        """
        found = [find_running_campaign(lock_reader=_reader(_FakeLock(
            log_path=str(tmp_path))))]

        gui_bar = CampaignControlBar(discover=lambda: found[0], confirm=_yes)
        assert gui_bar._btn_abort.isEnabled()

        found[0] = find_running_campaign(lock_reader=_reader(None))
        gui_bar._on_abort()

        assert read_control_request(tmp_path) is None
        assert "no process holds the rig." in gui_bar._lbl_status.text()

    def test_a_write_that_fails_says_the_campaign_was_not_asked(self, qapp, tmp_path):
        def explode(*_a, **_k):
            raise PermissionError("read-only run directory")

        gui_bar = CampaignControlBar(
            run_dir=str(tmp_path),
            confirm=_yes,
            requester_factory=lambda run_dir: CampaignControlRequester(
                run_dir, writer=explode),
        )
        gui_bar._btn_abort.click()
        assert gui_bar.pending is None
        assert "has not been asked to stop" in gui_bar._lbl_status.text()


# ── Resolving the request: every outcome, including the three refusals ──────


class TestAckResolution:

    def test_matching_ack_resolves_the_pending_request(self, bar, tmp_path):
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=1, action="pause", outcome="applied")
        bar.refresh()
        assert bar.pending is None
        assert "applied" in bar._lbl_status.text()
        assert bar._btn_abort.isEnabled()

    @pytest.mark.parametrize(
        "outcome, expected",
        [
            ("ignored_stale", "IGNORED"),
            ("handler_failed", "FAILED"),
            ("unreadable", "REFUSED"),
        ],
    )
    def test_failure_ack_is_surfaced_rather_than_swallowed(
        self, bar, tmp_path, outcome, expected
    ):
        bar._btn_abort.click()
        _append_ack(tmp_path, seq=1, action="abort", outcome=outcome)
        bar.refresh()
        assert bar.pending is None
        text = bar._lbl_status.text()
        assert outcome in text
        assert expected in text
        assert "The run is unchanged" in text

    def test_file_level_unreadable_ack_resolves_the_pending_request(self, bar, tmp_path):
        """The run could not parse the file: its ack quotes no request, and the seq it
        carries on disk is the narrator's stream counter, not the request's.

        Written by the real watcher through the real narrator, because that is the
        shape the bar meets: a hand-written seqless ack is one production cannot
        write. Matching on seq would leave this press pending forever, the one outcome
        where the operator most needs an answer.
        """
        narrator = CampaignNarrator(tmp_path, heartbeat_s=0)
        watcher = ControlWatcher(tmp_path, handlers={"abort": lambda _req: "applied"},
                                 on_ack=lambda ack: narrator.record("control_ack", ack))
        bar._btn_abort.click()
        control_path(tmp_path).write_text('{"seq": 1, "act', encoding="utf-8")
        watcher.poll_once()
        narrator.close()
        [ack] = [e for e in read_events(tmp_path)[0] if e["type"] == "control_ack"]
        assert "action" not in ack and ack["seq"] != 1
        bar.refresh()
        assert bar.pending is None
        assert "REFUSED" in bar._lbl_status.text()

    def test_ack_for_another_seq_leaves_the_request_pending(self, bar, tmp_path):
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=99, action="abort", outcome="applied")
        bar.refresh()
        assert bar.pending is not None
        assert bar.pending.seq == 1

    def test_ack_written_before_the_press_does_not_resolve_it(self, bar, tmp_path):
        _append_ack(tmp_path, seq=1, action="pause", outcome="applied")
        bar._btn_pause.click()
        bar.refresh()
        assert bar.pending is not None

    def test_pending_request_reports_how_long_it_has_gone_unanswered(
        self, bar, tmp_path
    ):
        bar._btn_pause.click()
        bar.refresh()
        assert "waiting for the campaign to acknowledge" in bar._lbl_status.text()

    def test_resolved_ack_is_emitted_for_the_surfacing_tab_to_log(self, bar, tmp_path):
        seen: list[dict] = []
        bar.acknowledged.connect(seen.append)
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=1, action="pause", outcome="applied")
        bar.refresh()
        assert seen and seen[0]["outcome"] == "applied"

    def test_unknown_outcome_is_reported_as_unrecognised_not_as_success(self):
        note = outcome_note("teleported")
        assert "does not recognise" in note

    def test_a_vanished_run_directory_leaves_the_request_pending(self, bar, tmp_path):
        bar._btn_pause.click()

        def explode(*_a, **_k):
            raise OSError("gone")

        bar._requester._reader = explode
        bar.refresh()
        assert bar.pending is not None


# ── Pause is leavable ───────────────────────────────────────────────────────


class TestPauseToggle:

    def test_acknowledged_pause_turns_the_button_into_resume(self, bar, tmp_path):
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=1, action="pause", outcome="applied")
        bar.refresh()
        assert "Resume" in bar._btn_pause.text()
        assert bar._btn_pause.toolTip() == RESUME_LATENCY_NOTE

    def test_resume_press_after_a_pause_requests_resume(self, bar, tmp_path):
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=1, action="pause", outcome="applied")
        bar.refresh()
        bar._btn_pause.click()
        assert read_control_request(tmp_path).action == "resume"

    def test_refused_pause_leaves_the_button_offering_pause(self, bar, tmp_path):
        bar._btn_pause.click()
        _append_ack(tmp_path, seq=1, action="pause", outcome="handler_failed")
        bar.refresh()
        assert "Pause" in bar._btn_pause.text()


# ── The GUI's job ends at the file ──────────────────────────────────────────


class TestNoParkFromTheGui:

    def test_abort_press_issues_no_park_from_the_gui(self, qapp, tmp_path, monkeypatch):
        """``loop.abort()`` parks in the owning process, where the sessions are."""
        import softae.core.safe_park as safe_park_module

        monkeypatch.setattr(
            safe_park_module, "safe_park",
            lambda *a, **k: pytest.fail("the GUI parked a rig it does not own"))

        gui_bar = CampaignControlBar(run_dir=str(tmp_path), confirm=_yes)
        gui_bar._btn_abort.click()
        _append_ack(tmp_path, seq=1, action="abort", outcome="applied")
        gui_bar.refresh()

        assert read_control_request(tmp_path).action == "abort"

    def test_the_control_widget_has_no_park_symbol_at_all(self):
        """Introspective, and deliberately so — it stops a later 'helpful' park."""
        assert not hasattr(campaign_control, "safe_park")
        assert not hasattr(campaign_control, "SafeParkResult")


# ── The tab that surfaces the campaign ──────────────────────────────────────


class TestLiveBoTabSurface:

    def test_live_bo_tab_carries_the_campaign_control_bar(self, qapp):
        from softae.drivers.mock_factory import create_mock_manager
        from softae.gui.tabs.tab_bo_live import LiveBOCampaignTab

        tab = LiveBOCampaignTab(create_mock_manager(config={}))
        assert isinstance(tab._campaign_controls, CampaignControlBar)
        assert tab._campaign_controls._btn_abort.toolTip() == ABORT_LATENCY_NOTE

    def test_live_bo_tab_logs_the_ack_outcome(self, qapp):
        from softae.drivers.mock_factory import create_mock_manager
        from softae.gui.tabs.tab_bo_live import LiveBOCampaignTab

        tab = LiveBOCampaignTab(create_mock_manager(config={}))
        tab._on_control_ack({"action": "abort", "outcome": "handler_failed"})
        assert "handler_failed" in tab._log.toPlainText()


# ── The sentences follow the target's kind (spec §2.5a, Q16) ────────────────


class TestKindAwareNotes:
    """An adoption read has no checkpoint; its buttons must not promise one."""

    ADOPT = "campaign_adopt:batch1_sheet:20261215T090000Z_batch1_adopt"

    def _adopt_bar(self, tmp_path, confirm=_yes):
        lock = _FakeLock(what=self.ADOPT, log_path=str(tmp_path))
        return CampaignControlBar(
            discover=lambda: find_running_campaign(lock_reader=_reader(lock)),
            confirm=confirm)

    def test_control_bar_adopt_target_tooltips_are_the_read_sentences(
        self, qapp, tmp_path
    ):
        from softae.core.campaign_discovery import READ_LATENCY_NOTES

        gui_bar = self._adopt_bar(tmp_path)
        assert gui_bar.target.kind == "campaign_adopt"
        assert gui_bar._btn_abort.toolTip() == READ_LATENCY_NOTES["abort"]
        assert gui_bar._btn_pause.toolTip() == READ_LATENCY_NOTES["pause"]
        assert "checkpoint is kept" not in gui_bar._btn_abort.toolTip()

    def test_control_bar_adopt_abort_confirm_names_the_read_without_checkpoint(
        self, qapp, tmp_path
    ):
        seen: list[tuple[str, str]] = []

        def capture(title, text):
            seen.append((title, text))
            return False

        gui_bar = self._adopt_bar(tmp_path, confirm=capture)
        gui_bar._btn_abort.click()
        title, text = seen[0]
        assert title == "Abort this adoption read?"
        assert ABORT_LATENCY_NOTE not in text
        assert "no checkpoint" in text.lower()

    def test_control_bar_adopt_pause_writes_into_the_read_run_dir(self, qapp, tmp_path):
        gui_bar = self._adopt_bar(tmp_path)
        gui_bar._btn_pause.click()
        assert read_control_request(tmp_path).action == "pause"


# ── An ``ended`` is provisional until the holder leaves (fix wave item 3) ────


@dataclass
class _Holder:
    """A rig claim the test can move, retitle or release between polls."""

    lock: object = None

    def __call__(self):
        return self.lock


class TestEndedIsProvisional:
    """The campaign stage of a chain answers ``ended``; the chain then carries.

    The bar used to resolve on the first ack for its seq, so it showed "nothing
    to stop" while the chain went on to obey the request at its boundary. An
    ``ended`` without ``carried_by`` now resolves only when a later ack for the
    same seq arrives, or once the holder no longer holds the rig at this run
    directory.
    """

    @pytest.fixture
    def holder(self, monkeypatch, tmp_path):
        held = _Holder(_FakeLock(log_path=str(tmp_path)))
        monkeypatch.setattr("softae.core.campaign_discovery.read_run_lock", held)
        return held

    def _requester_with_ended(self, tmp_path, action="abort"):
        requester = CampaignControlRequester(str(tmp_path))
        requester.request(action)
        _append_ack(tmp_path, seq=1, action=action, outcome="ended")
        return requester

    def test_requester_ended_then_carried_ack_resolves_carried(self, holder, tmp_path):
        requester = self._requester_with_ended(tmp_path)
        assert requester.poll() is None
        assert requester.poll() is None
        _append_ack(tmp_path, seq=1, action="abort", outcome="applied",
                    carried_by="chain-7")
        ack = requester.poll()
        assert ack is not None
        assert (ack["outcome"], ack["carried_by"]) == ("applied", "chain-7")
        assert requester.pending is None

    def test_requester_ended_holder_gone_resolves_ended(self, holder, tmp_path):
        requester = self._requester_with_ended(tmp_path)
        assert requester.poll() is None
        holder.lock = None
        ack = requester.poll()
        assert ack is not None and ack["outcome"] == "ended"
        assert requester.pending is None

    def test_requester_ended_holder_still_present_stays_pending(self, holder, tmp_path):
        requester = self._requester_with_ended(tmp_path)
        for _ in range(3):
            assert requester.poll() is None
        assert requester.pending is not None
        assert requester.provisional["outcome"] == "ended"

    def test_requester_ended_holder_moved_to_another_dir_resolves_ended(
        self, holder, tmp_path
    ):
        requester = self._requester_with_ended(tmp_path)
        assert requester.poll() is None
        holder.lock = _FakeLock(log_path=str(tmp_path / "run_b"))
        assert requester.poll()["outcome"] == "ended"

    def test_requester_ended_other_process_at_same_dir_resolves_ended(
        self, holder, tmp_path
    ):
        """A resume at the same run directory is a new holder, not the carry."""
        requester = self._requester_with_ended(tmp_path)
        assert requester.poll() is None
        holder.lock = _FakeLock(log_path=str(tmp_path), pid=9999)
        assert requester.poll()["outcome"] == "ended"

    def test_requester_ended_lock_unreadable_stays_pending(
        self, monkeypatch, tmp_path
    ):
        def explode():
            raise OSError("lock volume offline")

        monkeypatch.setattr("softae.core.campaign_discovery.read_run_lock", explode)
        requester = self._requester_with_ended(tmp_path)
        assert requester.poll() is None
        assert requester.poll() is None
        assert requester.pending is not None

    def test_requester_ended_carried_by_chain_resolves_immediately(
        self, holder, tmp_path
    ):
        """The chain's own ``ended`` (it has itself finished) is the true end."""
        requester = CampaignControlRequester(str(tmp_path))
        requester.request("abort")
        _append_ack(tmp_path, seq=1, action="abort", outcome="ended",
                    carried_by="chain-7")
        assert requester.poll()["outcome"] == "ended"

    def test_control_bar_ended_then_carried_shows_the_carry(
        self, holder, bar, tmp_path
    ):
        bar._btn_abort.click()
        _append_ack(tmp_path, seq=1, action="abort", outcome="ended")
        bar.refresh()
        bar.refresh()
        assert bar.pending is not None
        text = bar._lbl_status.text()
        assert "nothing to stop" not in text
        assert "carries" in text
        _append_ack(tmp_path, seq=1, action="abort", outcome="applied",
                    carried_by="chain-7")
        bar.refresh()
        assert bar.pending is None
        text = bar._lbl_status.text()
        assert "applied" in text and "chain-7" in text
