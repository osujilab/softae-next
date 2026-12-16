"""Which lock kinds a Pause/Abort can reach, and how each is named.

``docs/SubAgent docs/handcast_single_read_spec.md`` §2.5a. Discovery used to
accept only a lock ``what`` starting ``campaign:``, so adoption and hand-cast
reads — which stamp ``campaign_adopt:`` / ``campaign_handcast:`` — could only
be stopped with Ctrl-C. The kinds are now a **declared** tuple:

* every declared kind is a control target, and names itself (ruled Q16);
* everything else — a bench sequence, an HT workflow, a desktop window, a
  ``tool:`` claim, a kind invented later — is refused exactly as before;
* each kind's latency sentences are its own: a read has no checkpoint, so the
  campaign's Abort sentence would promise one.

Plus :func:`~softae.core.campaign_events.unanswered_request`, the drain the
chain uses at a stage boundary, written against acks from the real narrator
and watcher rather than hand-written JSON: on disk every record carries the
narrator's stream ``seq``, which a fabricated ack would not.

No rig, no lock file: discovery is driven by an injected reader.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from softae.core import campaign_discovery as cd
from softae.core.campaign_discovery import (
    CONTROL_LATENCY_NOTES,
    CONTROLLABLE_KINDS,
    KIND_NOUNS,
    find_running_campaign,
    latency_notes,
    parse_run_claim,
)
from softae.core.campaign_events import (
    CONTROL_ACTIONS,
    CampaignNarrator,
    ControlWatcher,
    unanswered_request,
    write_control_request,
)
from softae.gui.widgets.rig_owner import (
    attached_owner_line,
    attached_refusal_line,
    campaign_identity,
    owner_status_line,
)


@dataclass(frozen=True)
class _Lock:
    what: str
    log_path: str = "/runs/r1"
    pid: int = 4321
    started_at: str = "2026-12-15T09:00:00+00:00"

    def describe(self) -> str:
        return f"PID {self.pid} — {self.what}"


ADOPT = "campaign_adopt:batch1_sheet:20261215T090000Z_batch1_adopt"
HANDCAST = "campaign_handcast:batch1_sheet:20261215T090000Z_batch1_handcast"
CHAIN = "campaign_handcast_chain:batch1_sheet:chain-7"

#: Every non-controllable holder this rig actually stamps, plus near misses.
NOT_CONTROLLABLE = [
    "workflow 'ht_sequence'",
    "gui:desktop",
    "tool:eis-validate:run-3",
    "tool:equilibration:run-3",
    "commission:run-3",
    "board_baseline:run-3",
    "Arrhenius sweep (run-3)",
    "campaign_adopt",                    # a kind with no separator
    "Campaign:demo:run-7",               # kinds are exact, case included
    "campaign_adoptx:demo:run-7",        # a prefix of a kind is not the kind
    "campaign_future:demo:run-7",        # a kind invented after this tuple
    "",
]


# ── parse_run_claim ──────────────────────────────────────────────────────────


class TestParseRunClaim:
    @pytest.mark.parametrize("what, expected", [
        ("campaign:demo:run-7", ("campaign", "demo", "run-7")),
        (ADOPT, ("campaign_adopt", "batch1_sheet", "20261215T090000Z_batch1_adopt")),
        (HANDCAST, ("campaign_handcast", "batch1_sheet",
                    "20261215T090000Z_batch1_handcast")),
        (CHAIN, ("campaign_handcast_chain", "batch1_sheet", "chain-7")),
        ("campaign_adopt:batch1_sheet", ("campaign_adopt", "batch1_sheet", "")),
    ])
    def test_parse_run_claim_controllable_kind_splits_kind_name_run(self, what, expected):
        assert parse_run_claim(what) == expected

    @pytest.mark.parametrize("what", NOT_CONTROLLABLE)
    def test_parse_run_claim_other_holder_returns_none(self, what):
        assert parse_run_claim(what) is None

    def test_parse_run_claim_every_kind_has_a_noun_and_notes(self):
        """A kind added to the tuple without its word or its sentences is a
        KeyError at the operator's screen; caught here instead."""
        assert set(KIND_NOUNS) == set(CONTROLLABLE_KINDS)
        for kind in CONTROLLABLE_KINDS:
            assert set(latency_notes(kind)) == set(CONTROL_ACTIONS)


# ── find_running_campaign ────────────────────────────────────────────────────


def _find(what: str, log_path: str = "/runs/r1"):
    return find_running_campaign(lock_reader=lambda: _Lock(what, log_path))


class TestDiscoveryKinds:
    def test_discovery_adopt_lock_controllable_kind_campaign_adopt(self):
        target = _find(ADOPT)
        assert target.controllable
        assert target.run_dir == "/runs/r1"
        assert target.kind == "campaign_adopt"
        assert target.detail == ADOPT

    def test_discovery_handcast_lock_controllable_kind_campaign_handcast(self):
        target = _find(HANDCAST)
        assert target.controllable
        assert target.kind == "campaign_handcast"

    def test_discovery_chain_lock_controllable_kind_campaign_handcast_chain(self):
        target = _find(CHAIN)
        assert target.controllable
        assert target.kind == "campaign_handcast_chain"
        assert target.noun == "chain"

    def test_discovery_campaign_lock_kind_campaign_notes_unchanged(self):
        target = _find("campaign:demo:run-7")
        assert target.kind == "campaign"
        assert target.latency_notes is CONTROL_LATENCY_NOTES

    @pytest.mark.parametrize("what", NOT_CONTROLLABLE)
    def test_discovery_unknown_kind_not_controllable(self, what):
        target = _find(what)
        assert not target.controllable
        assert target.kind == ""
        assert target.refusal.startswith(
            "No campaign to control: the rig is held by something that is not a campaign")

    def test_discovery_chain_without_run_dir_refusal_names_the_chain(self):
        """P0-P4: the chain holds the rig and has published no directory yet."""
        target = _find(CHAIN, log_path="")
        assert not target.controllable
        assert target.detail.startswith("the chain did not publish a run directory")


# ── Latency sentences by kind ────────────────────────────────────────────────


class TestLatencyNotesByKind:
    @pytest.mark.parametrize("kind", ["campaign_adopt", "campaign_handcast"])
    def test_latency_notes_read_kind_abort_has_no_checkpoint_promise(self, kind):
        abort = latency_notes(kind)["abort"]
        assert "checkpoint is kept" not in abort
        assert "no checkpoint" in abort.lower()
        assert "parked" in abort

    @pytest.mark.parametrize("kind", ["campaign_adopt", "campaign_handcast"])
    def test_latency_notes_read_kind_pause_excludes_paused_time(self, kind):
        assert "paused time does not count" in latency_notes(kind)["pause"]

    def test_latency_notes_chain_abort_says_no_read_is_taken(self):
        assert "no read is taken" in latency_notes("campaign_handcast_chain")["abort"]

    def test_latency_notes_unknown_kind_raises(self):
        with pytest.raises(KeyError):
            latency_notes("workflow")


# ── Owner lines name the kind (Q16) ──────────────────────────────────────────


class TestOwnerLinesNameTheKind:
    def test_campaign_identity_parses_adopt_and_handcast_claims(self):
        assert campaign_identity(_Lock(ADOPT)) == (
            "batch1_sheet", "20261215T090000Z_batch1_adopt")
        assert campaign_identity(_Lock(HANDCAST)) == (
            "batch1_sheet", "20261215T090000Z_batch1_handcast")
        assert campaign_identity(_Lock(CHAIN)) == ("batch1_sheet", "chain-7")

    @pytest.mark.parametrize("what", NOT_CONTROLLABLE)
    def test_campaign_identity_other_holder_none(self, what):
        assert campaign_identity(_Lock(what)) is None

    def test_owner_status_line_adopt_lock_names_the_read(self):
        line = owner_status_line(_Lock(ADOPT), phase="settle", phase_age_s=12)
        assert line == "batch1_sheet (adoption read) · settle · 12s — See Monitoring tab"

    def test_owner_status_line_campaign_lock_unchanged(self):
        line = owner_status_line(_Lock("campaign:demo:run-7"), phase="anneal",
                                 phase_age_s=3)
        assert line == "demo · anneal · 3s — See Monitoring tab"

    def test_attached_owner_line_handcast_lock_names_hand_cast_read(self):
        lock = _Lock(HANDCAST)
        line = attached_owner_line(campaign_identity(lock), lock)
        assert "hand-cast read 'batch1_sheet' (run 20261215T090000Z_batch1_handcast)" in line
        assert "campaign '" not in line

    def test_attached_refusal_line_chain_lock_names_chain(self):
        lock = _Lock(CHAIN)
        assert "chain 'batch1_sheet' (run chain-7) owns the rig" in attached_refusal_line(
            campaign_identity(lock), lock)

    def test_attached_owner_line_no_lock_still_says_campaign(self):
        """Callers that pass only the launch decision's tuple have no kind to read."""
        assert "campaign 'demo' (run r)" in attached_owner_line(("demo", "r"))


# ── unanswered_request: the drain at a stage boundary ────────────────────────


def _narrated_watcher(run_dir):
    """A real narrator and watcher, wired as the campaign wires them."""
    narrator = CampaignNarrator(run_dir, heartbeat_s=0)
    watcher = ControlWatcher(
        run_dir,
        handlers={a: (lambda _req: "applied") for a in CONTROL_ACTIONS},
        on_ack=lambda ack: narrator.record("control_ack", ack),
        poll_s=0,
    )
    return narrator, watcher


class TestUnansweredRequest:
    def test_unanswered_request_no_control_file_none(self, tmp_path):
        assert unanswered_request(tmp_path) is None

    def test_unanswered_request_written_after_last_ack_returned(self, tmp_path):
        narrator, watcher = _narrated_watcher(tmp_path)
        try:
            write_control_request(tmp_path, "pause")
            assert watcher.poll_once() is not None          # seq 1 answered
            request = write_control_request(tmp_path, "abort")  # seq 2, not yet
            found = unanswered_request(tmp_path)
            assert found is not None
            assert (found.seq, found.action) == (request.seq, "abort")
        finally:
            narrator.close()

    def test_unanswered_request_acked_request_none(self, tmp_path):
        narrator, watcher = _narrated_watcher(tmp_path)
        try:
            write_control_request(tmp_path, "pause")
            watcher.poll_once()
            assert unanswered_request(tmp_path) is None
        finally:
            narrator.close()

    def test_unanswered_request_pre_existing_ack_counts_as_answered(self, tmp_path):
        """Yesterday's request, acknowledged as left over, is not re-obeyed."""
        write_control_request(tmp_path, "abort")
        narrator, _watcher = _narrated_watcher(tmp_path)    # acks pre-existing
        try:
            assert unanswered_request(tmp_path) is None
        finally:
            narrator.close()

    def test_unanswered_request_unreadable_ack_stream_seq_answers_nothing(self, tmp_path):
        """The seqless ``unreadable`` ack lands on disk with the narrator's
        stream ``seq``; pad the stream so that counter exceeds the request's."""
        narrator, watcher = _narrated_watcher(tmp_path)
        try:
            for _ in range(5):
                narrator.record("settle_round", {})
            (tmp_path / "control.json").write_text("{torn", encoding="utf-8")
            watcher.poll_once()                              # acks 'unreadable'
            request = write_control_request(tmp_path, "pause")   # seq 1
            found = unanswered_request(tmp_path)
            assert found is not None and found.seq == request.seq
        finally:
            narrator.close()


def test_discovery_module_exports_controllable_kinds_tuple():
    """The declaration is a tuple, so it cannot be widened by a stray append."""
    assert isinstance(cd.CONTROLLABLE_KINDS, tuple)
    assert cd.CONTROLLABLE_KINDS == (
        "campaign", "campaign_adopt", "campaign_handcast", "campaign_handcast_chain")
