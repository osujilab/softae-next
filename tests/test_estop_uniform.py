"""The E-Stop treats every controllable run kind the way it treats a campaign.

``docs/SubAgent docs/estop_uniform_spec.md`` lane A (operator ruling 2026-12-16).
Widening eligibility was safe only together with four fixes, and each has tests
here: the target is read at the press (P4), the holder is followed across run
directories by identity (P3), an ack's outcome decides the next state (P1), and
a holder that has gone ends the ladder without an offer (P2).

**Nothing here terminates a process.** Every ladder gets recorders for the
breaker, terminator, claimer, connector and parker, and a :class:`_LockBox` in
place of the machine's rig lock; acks are appended by hand, in the shape
``ControlWatcher._ack`` and ``ChainControl._ack`` write them.
"""

from __future__ import annotations

import asyncio
import json
import socket
from datetime import datetime, timedelta, timezone

import pytest

from softae.core.campaign_discovery import CONTROLLABLE_KINDS
from softae.core.run_lock import RunLock
from softae.core.safe_park import SafeParkResult
from softae.gui import estop_ladder as ladder_mod
from softae.gui import estop_target
from softae.gui.estop_kinds import LADDER_KINDS
from softae.gui.estop_ladder import (
    OFFERED_STATES,
    STATE_AWAITING_ACK,
    STATE_AWAITING_END,
    STATE_AWAITING_PARK,
    STATE_HOLDER_GONE,
    STATE_IDLE,
    STATE_NOTES,
    STATE_OFFERED_TAKEOVER,
    STATE_OFFERED_WAIT,
    STATE_PARKED,
    STATE_TAKEN_OVER,
    T2_PARK_S,
    TERMINAL_STATES,
    EstopLadder,
    holder_kind,
    reachable_rungs,
)

THIS_HOST = socket.gethostname()
PRESS = datetime(2026, 12, 16, 20, 0, 0, tzinfo=timezone.utc)
AFTER = (PRESS + timedelta(minutes=1)).isoformat()
BEFORE = (PRESS - timedelta(minutes=1)).isoformat()
KINDS = list(CONTROLLABLE_KINDS)


# ── Doubles ──────────────────────────────────────────────────────────────────

class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class _Recorder:
    def __init__(self, result=None) -> None:
        self.calls: list[tuple] = []
        self._result = result

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return self._result


class _AsyncRecorder(_Recorder):
    async def __call__(self, *args, **kwargs):          # type: ignore[override]
        self.calls.append(args)
        return self._result


class _LockBox:
    """Stands in for ``read_run_lock``: whatever the test puts in ``lock``."""

    def __init__(self, lock) -> None:
        self.lock = lock

    def __call__(self):
        return self.lock


def _lock(kind: str = "campaign", *, pid: int = 4242, log_path="",
          started: str = "2026-12-16T19:00:00+00:00", host: str | None = None,
          name: str = "sheet1", run: str = "run-7") -> RunLock:
    return RunLock(pid=pid, what=f"{kind}:{name}:{run}", started_at=started,
                   host=THIS_HOST if host is None else host, log_path=str(log_path))


def _append(run_dir, **record) -> None:
    record.setdefault("ts", AFTER)
    with open(run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _ack(run_dir, request, outcome: str, **extra) -> None:
    _append(run_dir, type="control_ack", seq=request.seq, action="abort",
            outcome=outcome, **extra)


def _parked(run_dir, ts: str = AFTER) -> None:
    _append(run_dir, type="park", reason="operator E-Stop", ts=ts)
    _append(run_dir, type="safe_park", ok=True, ts=ts)


def _control_seq(run_dir) -> int | None:
    path = run_dir / "control.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["seq"]


def _consequences() -> dict:
    return {"breaker": _Recorder(result=object()), "terminator": _Recorder(result=True),
            "claimer": _Recorder(result=object()),
            "connector": _Recorder(result={"temp": True}),
            "parker": _AsyncRecorder(result=SafeParkResult(commanded=["lamp off"]))}


def _ladder(run_dir, lock, *, clock=None, box=None, **kwargs) -> EstopLadder:
    for name, double in _consequences().items():
        kwargs.setdefault(name, double)
    return EstopLadder(
        str(run_dir) if run_dir is not None else None, lock=lock,
        clock=clock or _Clock(), lock_reader=box if box is not None else _LockBox(lock),
        utc_now=lambda: PRESS, **kwargs)


def _untouched(ladder: EstopLadder) -> bool:
    return not any((ladder._breaker.calls, ladder._terminator.calls,
                    ladder._claimer.calls, ladder._connector.calls,
                    ladder._parker.calls))


# ── Eligibility: a declared table, never inference ──────────────────────────

@pytest.mark.parametrize("kind", KINDS)
def test_reachable_rungs_controllable_kind_local_full_ladder(kind):
    assert reachable_rungs(run_dir="C:/runs/x", cross_host=False, kind=kind) == (1, 2, 3, 4)


@pytest.mark.parametrize("kind", KINDS)
def test_reachable_rungs_controllable_kind_cross_host_request_only(kind):
    assert reachable_rungs(run_dir="C:/runs/x", cross_host=True, kind=kind) == (1, 2)


@pytest.mark.parametrize("kind", KINDS)
def test_reachable_rungs_controllable_kind_no_run_dir_takeover_only(kind):
    assert reachable_rungs(run_dir=None, cross_host=False, kind=kind) == (4,)


@pytest.mark.parametrize("kind", ["", "workflow", "tool", "gui", "campaign_adoptx",
                                  "campaign_handcast_chain2"])
@pytest.mark.parametrize("run_dir", [None, "C:/runs/x"])
def test_reachable_rungs_unknown_kind_no_rungs(kind, run_dir):
    """Positive control: fails if the gate is widened by prefix or opened to
    kinds the table does not hold."""
    assert reachable_rungs(run_dir=run_dir, cross_host=False, kind=kind) == ()


def test_reachable_rungs_kindless_lock_with_run_dir_no_rungs(tmp_path):
    """A run directory alone would yield 1-4 if the kind gate were removed."""
    lock = RunLock(pid=99, what="workflow 'ht_sweep'", host=THIS_HOST,
                   log_path=str(tmp_path))
    ladder = _ladder(tmp_path, lock)

    assert holder_kind(lock) == ""
    assert ladder.reachable_rungs == ()
    assert ladder.may_take_over is False


@pytest.mark.parametrize("what", ["Campaign:phase_map:run-7",
                                  "CAMPAIGN_ADOPT:spec:run-2", " campaign:x:y"])
def test_reachable_rungs_case_variant_kind_not_eligible(tmp_path, what):
    """D5: discovery matches exactly, so must the ladder — a case variant would
    otherwise be eligible but undiscoverable (kill-only)."""
    lock = RunLock(pid=99, what=what, host=THIS_HOST, log_path=str(tmp_path))

    assert holder_kind(lock) not in LADDER_KINDS
    assert _ladder(tmp_path, lock).reachable_rungs == ()
    assert _ladder(None, lock).reachable_rungs == ()


def test_ladder_kinds_keys_equal_controllable_kinds():
    """A new controllable kind fails here until someone classifies it."""
    assert set(LADDER_KINDS) == set(CONTROLLABLE_KINDS)


def test_ladder_outcomes_match_the_runs_vocabulary():
    """The seam: the ladder routes on strings it does not import."""
    from softae.core.autonomous_loop import CONTROL_APPLIED, CONTROL_ENDED

    assert (ladder_mod.OUTCOME_APPLIED, ladder_mod.OUTCOME_ENDED) == (
        CONTROL_APPLIED, CONTROL_ENDED)


def test_chain_sidecar_name_matches_the_chain():
    from softae.core.handcast_chain import CHAIN_SIDECAR

    assert estop_target.CHAIN_SIDECAR == CHAIN_SIDECAR


def test_default_collaborators_follow_the_lock():
    """Following is production wiring, not an optional extra a caller forgets."""
    from softae.core.run_lock import read_run_lock

    assert ladder_mod.default_ladder_collaborators()["lock_reader"] is read_run_lock


# ── No timer path reaches the kill, whatever the answer ─────────────────────

@pytest.mark.parametrize("scenario", ["no_ack", "applied", "ended", "unreadable"])
@pytest.mark.parametrize("kind", KINDS)
def test_poll_injected_clock_past_both_budgets_never_kills(tmp_path, kind, scenario):
    clock = _Clock()
    ladder = _ladder(tmp_path, _lock(kind, log_path=tmp_path), clock=clock)
    request = ladder.start()
    if scenario != "no_ack":
        _ack(tmp_path, request, scenario)

    for _ in range(60):
        clock.advance(10.0)
        ladder.poll()

    assert ladder.state in OFFERED_STATES + TERMINAL_STATES
    assert ladder.state != STATE_TAKEN_OVER
    assert _untouched(ladder)


# ── The ack's outcome decides the next state ────────────────────────────────

@pytest.mark.parametrize("kind", KINDS)
def test_poll_ended_ack_awaits_end_not_park(tmp_path, kind):
    ladder = _ladder(tmp_path, _lock(kind, log_path=tmp_path))
    _ack(tmp_path, ladder.start(), "ended")

    assert ladder.poll() == STATE_AWAITING_END
    assert "already ended" in ladder.note


def test_poll_ended_ack_then_holder_moves_reissues_abort_in_new_dir(tmp_path):
    """`ended` is not progress: when the same holder opens its next stage the
    abort goes there too. Treating `ended` as `applied` would skip that write."""
    camp, run_a = tmp_path / "campaign", tmp_path / "run_a"
    camp.mkdir(), run_a.mkdir()
    lock = _lock("campaign", log_path=camp)
    box = _LockBox(lock)
    ladder = _ladder(camp, lock, box=box)
    _ack(camp, ladder.start(), "ended")
    ladder.poll()

    box.lock = _lock("campaign_handcast", log_path=run_a)
    assert ladder.poll() == STATE_AWAITING_ACK
    assert _control_seq(run_a) == 1


def test_poll_ended_ack_superseded_by_carried_applied_ack_awaits_park(tmp_path):
    """Known gap 2: the chain answers `ended` from its campaign stage, then
    carries the request and answers `applied` with the same seq."""
    lock = _lock("campaign", log_path=tmp_path)
    ladder = _ladder(tmp_path, lock)
    request = ladder.start()
    _ack(tmp_path, request, "ended")
    assert ladder.poll() == STATE_AWAITING_END

    _ack(tmp_path, request, "applied", carried_by="chain-1")
    assert ladder.poll() == STATE_AWAITING_PARK
    assert ladder.ack["carried_by"] == "chain-1"


def test_poll_ignored_pre_existing_ack_reissues_higher_seq(tmp_path):
    lock = _lock("campaign_adopt", log_path=tmp_path)
    clock = _Clock()
    ladder = _ladder(tmp_path, lock, clock=clock)
    first = ladder.start()
    _ack(tmp_path, first, "ignored_pre_existing")
    clock.advance(10.0)

    assert ladder.poll() == STATE_AWAITING_ACK
    assert _control_seq(tmp_path) == first.seq + 1
    assert ladder.elapsed_s == 0.0                  # T1 restarts for the new request

    _ack(tmp_path, ladder.request, "applied")
    assert ladder.poll() == STATE_AWAITING_PARK


def test_poll_ignored_twice_offers_wait_and_names_outcome(tmp_path):
    ladder = _ladder(tmp_path, _lock("campaign", log_path=tmp_path))
    _ack(tmp_path, ladder.start(), "ignored_stale")
    ladder.poll()
    _ack(tmp_path, ladder.request, "ignored_stale")

    assert ladder.poll() == STATE_OFFERED_WAIT
    assert _control_seq(tmp_path) == 2              # re-sent once, not twice
    assert "'ignored_stale'" in ladder.note


@pytest.mark.parametrize("outcome", ["unreadable", "handler_failed", "something_new"])
def test_poll_refusing_ack_offers_wait_named(tmp_path, outcome):
    ladder = _ladder(tmp_path, _lock("campaign_handcast_chain", log_path=tmp_path))
    _ack(tmp_path, ladder.start(), outcome)

    assert ladder.poll() == STATE_OFFERED_WAIT
    assert f"'{outcome}'" in ladder.note
    assert ladder.may_take_over is False


# ── Following the holder ────────────────────────────────────────────────────

@pytest.mark.parametrize("ack", [None, "applied", "ended"])
@pytest.mark.parametrize("kind", KINDS)
def test_poll_holder_lock_released_holder_gone_no_takeover_offer(tmp_path, kind, ack):
    clock = _Clock()
    lock = _lock(kind, log_path=tmp_path)
    box = _LockBox(lock)
    ladder = _ladder(tmp_path, lock, clock=clock, box=box)
    request = ladder.start()
    if ack:
        _ack(tmp_path, request, ack)
    ladder.poll()

    box.lock = None
    assert ladder.poll() == STATE_HOLDER_GONE
    for _ in range(30):
        clock.advance(10.0)
        assert ladder.poll() == STATE_HOLDER_GONE
    assert ladder.may_take_over is False
    assert "NO PARK RECORD" in ladder.note
    assert asyncio.run(ladder.take_over(confirmed=True)).performed is False
    assert _untouched(ladder)


def test_poll_holder_gone_after_parking_reports_parked(tmp_path):
    lock = _lock("campaign_adopt", log_path=tmp_path)
    box = _LockBox(lock)
    ladder = _ladder(tmp_path, lock, box=box)
    _ack(tmp_path, ladder.start(), "applied")
    _parked(tmp_path)
    box.lock = None

    assert ladder.poll() == STATE_PARKED


def test_poll_holder_retitles_same_identity_reissues_abort_once_into_new_dir(tmp_path):
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"
    run_a.mkdir(), run_b.mkdir()
    lock = _lock("campaign_handcast", log_path=run_a)
    box = _LockBox(lock)
    ladder = _ladder(run_a, lock, box=box)
    ladder.start()

    box.lock = _lock("campaign_adopt", log_path=run_b, run="run-b")
    for _ in range(5):
        ladder.poll()

    assert _control_seq(run_b) == 1
    assert ladder.state == STATE_AWAITING_ACK
    assert ladder.noun == "adoption read"           # the noun follows the lock
    _ack(run_b, ladder.request, "applied")
    assert ladder.poll() == STATE_AWAITING_PARK


def test_poll_holder_retitles_after_applied_writes_nothing(tmp_path):
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"
    run_a.mkdir(), run_b.mkdir()
    lock = _lock("campaign_adopt", log_path=run_a)
    box = _LockBox(lock)
    ladder = _ladder(run_a, lock, box=box)
    _ack(run_a, ladder.start(), "applied")
    ladder.poll()

    box.lock = _lock("campaign_adopt", log_path=run_b)
    assert ladder.poll() == STATE_AWAITING_PARK
    assert _control_seq(run_b) is None


def test_poll_holder_retitles_other_identity_writes_nothing(tmp_path):
    """Positive control against writing into another process's directory."""
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    mine.mkdir(), theirs.mkdir()
    lock = _lock("campaign", log_path=mine)
    box = _LockBox(lock)
    ladder = _ladder(mine, lock, box=box)
    ladder.start()

    box.lock = _lock("campaign", pid=5151, log_path=theirs)
    assert ladder.poll() == STATE_HOLDER_GONE
    assert _control_seq(theirs) is None


def test_poll_same_pid_new_start_time_is_another_holder(tmp_path):
    """PID reuse: same number, different claim. Not the process we asked."""
    lock = _lock("campaign", log_path=tmp_path)
    box = _LockBox(lock)
    ladder = _ladder(tmp_path, lock, box=box)
    ladder.start()

    box.lock = _lock("campaign", started="2026-12-16T21:00:00+00:00", log_path=tmp_path)
    assert ladder.poll() == STATE_HOLDER_GONE


def test_poll_ack_in_left_dir_park_in_followed_dir_parked(tmp_path):
    """Chain run B: the carried ack lands where the request was written, the
    park lands in run B's directory."""
    camp, run_b = tmp_path / "campaign", tmp_path / "run_b"
    camp.mkdir(), run_b.mkdir()
    lock = _lock("campaign_handcast_chain", log_path=camp)
    box = _LockBox(lock)
    ladder = _ladder(camp, lock, box=box)
    request = ladder.start()

    box.lock = _lock("campaign_adopt", log_path=run_b)
    ladder.poll()
    _ack(camp, request, "applied", carried_by="chain-1")
    assert ladder.poll() == STATE_AWAITING_PARK

    _parked(run_b)
    assert ladder.poll() == STATE_PARKED


@pytest.mark.parametrize("ts, expected", [(AFTER, STATE_PARKED),
                                          (BEFORE, STATE_AWAITING_ACK)])
def test_poll_park_record_in_followed_dir_before_follow_still_counted(
        tmp_path, ts, expected):
    """A park written after the press but before we followed is the run's answer;
    one from before the press is history (the control case)."""
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"
    run_a.mkdir(), run_b.mkdir()
    lock = _lock("campaign_handcast", log_path=run_a)
    box = _LockBox(lock)
    ladder = _ladder(run_a, lock, box=box)
    ladder.start()
    _parked(run_b, ts=ts)

    box.lock = _lock("campaign_adopt", log_path=run_b)
    assert ladder.poll() == expected


# ── Rung 4: identity checked, records written, recovery named ───────────────

def _offered(run_dir, lock, *, box=None, **kwargs) -> EstopLadder:
    clock = _Clock()
    ladder = _ladder(run_dir, lock, clock=clock, box=box, **kwargs)
    _ack(run_dir, ladder.start(), "applied")
    ladder.poll()
    clock.advance(T2_PARK_S)
    assert ladder.poll() == STATE_OFFERED_TAKEOVER
    return ladder


def test_take_over_lock_identity_changed_refuses_and_breaks_nothing(tmp_path):
    """D3: ``break_run_lock`` breaks whoever holds it, so the identity is checked
    immediately before."""
    lock = _lock("campaign_adopt", log_path=tmp_path)
    box = _LockBox(lock)
    ladder = _offered(tmp_path, lock, box=box)

    box.lock = _lock("campaign_adopt", pid=7777, log_path=tmp_path)
    result = asyncio.run(ladder.take_over(confirmed=True))

    assert result.performed is False
    assert "no longer holds the rig" in result.refused
    assert ladder.state == STATE_HOLDER_GONE
    assert _untouched(ladder)


def test_take_over_lock_unreadable_refuses(tmp_path):
    lock = _lock("campaign", log_path=tmp_path)

    def _raising():
        raise OSError("share is offline")

    box = _LockBox(lock)
    ladder = _offered(tmp_path, lock, box=box)
    ladder._follower._reader = _raising

    result = asyncio.run(ladder.take_over(confirmed=True))
    assert result.performed is False
    assert "could not be re-read" in result.refused
    assert _untouched(ladder)


def test_no_channel_offer_withdrawn_when_holder_gone(tmp_path):
    lock = _lock("campaign_handcast_chain", log_path="")
    box = _LockBox(lock)
    ladder = _ladder(None, lock, box=box)
    assert ladder.may_take_over is True

    box.lock = None
    assert ladder.poll() == STATE_HOLDER_GONE
    assert ladder.may_take_over is False


def test_take_over_writes_park_records_to_followed_dirs_and_names_recovery(tmp_path):
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"
    run_a.mkdir(), run_b.mkdir()
    lock = _lock("campaign_handcast", log_path=run_a)
    box = _LockBox(lock)
    clock = _Clock()
    ladder = _ladder(run_a, lock, clock=clock, box=box)
    ladder.start()
    box.lock = _lock("campaign_adopt", log_path=run_b, name="sheet1", run="run-b")
    ladder.poll()
    _ack(run_b, ladder.request, "applied")
    ladder.poll()
    clock.advance(T2_PARK_S)
    assert ladder.poll() == STATE_OFFERED_TAKEOVER

    result = asyncio.run(ladder.take_over(confirmed=True))

    assert result.performed is True
    assert ladder._terminator.calls == [(4242,)]
    assert result.records == (str(run_a), str(run_b))
    for run_dir in (run_a, run_b):
        records = [json.loads(line) for line in
                   (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        mine = [r for r in records if r.get("by") == "gui_takeover"]
        assert [r["type"] for r in mine] == ["park", "safe_park"]
    assert "campaign_adopt run" in result.recovery
    assert "adoption read process terminated: yes" in result.describe()
    assert "to finish the job:" in result.describe()


def test_take_over_park_commanded_nothing_writes_no_record(tmp_path):
    lock = _lock("campaign", log_path=tmp_path)
    ladder = _offered(tmp_path, lock,
                      parker=_AsyncRecorder(result=SafeParkResult(skipped=["temp"])))

    result = asyncio.run(ladder.take_over(confirmed=True))

    assert result.records == ()
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert "gui_takeover" not in events


@pytest.mark.parametrize("runs, expected", [
    ({"campaign": "C1"}, "measure sheet.csv --project <project> --with-run C1 "
                         "--anneal-ended-utc "),
    ({"campaign": "C1", "register": "A1"}, "check the board's occupancy"),
    ({"campaign": "C1", "register": "A1", "read": "B1"}, "read sheet.csv --project "
                                                         "<project> --run A1"),
])
def test_recovery_line_chain_sidecar_names_the_stage_command(tmp_path, runs, expected):
    (tmp_path / estop_target.CHAIN_SIDECAR).write_text(
        json.dumps({"sheet": "sheet.csv", "runs": runs}), encoding="utf-8")
    lock = _lock("campaign", log_path=tmp_path)

    line = estop_target.recovery_line(lock, [str(tmp_path)], "2026-12-16T20:05:00+00:00")
    assert expected in line
    if "--anneal-ended-utc" in expected:
        assert line.endswith("2026-12-16T20:05:00+00:00")


# ── Wording names the run kind ──────────────────────────────────────────────

@pytest.mark.parametrize("kind", [k for k in KINDS if k != "campaign"])
def test_state_notes_adopt_kind_never_say_campaign(tmp_path, kind):
    ladder = _ladder(tmp_path, _lock(kind, log_path=tmp_path))
    ladder._ack = {"outcome": "unreadable"}
    for state in list(STATE_NOTES) + [STATE_IDLE]:
        ladder._state = state
        assert "campaign" not in ladder.note.lower(), state
    assert "campaign" not in _ladder(None, _lock(kind)).note.lower()
    assert "campaign" not in _ladder(None, _lock(kind, host="OTHER"),
                                     cross_host=True).note.lower()
    assert LADDER_KINDS[kind].noun in STATE_NOTES[STATE_AWAITING_PARK].format(
        noun=ladder.noun)


def test_offered_takeover_note_states_the_eis_in_flight_bound(tmp_path):
    ladder = _offered(tmp_path, _lock("campaign", log_path=tmp_path))
    assert "up to 517 s per channel on the Longest preset" in ladder.note


def test_no_holder_at_press_says_nothing_holds_the_rig():
    ladder = EstopLadder(None, lock=None, terminator=_Recorder())
    assert ladder.reachable_rungs == ()
    assert "No process holds the rig" in ladder.note


# ── The button: eligible, and aimed at the press-time holder ────────────────

pytest.importorskip("PySide6.QtWidgets")

from softae.gui.launch_mode import LaunchMode  # noqa: E402
from softae.gui.widgets import emergency_stop as estop  # noqa: E402
from softae.gui.widgets import estop_ladder_dialog as dlg  # noqa: E402


class _StubDialog:
    class _Sig:
        def connect(self, slot):
            pass

    def __init__(self, ladder, parent=None):
        self.ladder = ladder
        self.takeover_started = self._Sig()
        self.takeover_done = self._Sig()

    def begin(self) -> bool:
        return False


@pytest.mark.parametrize("kind", KINDS)
def test_estop_button_controllable_kind_local_label_is_stop(qtbot, kind):
    lock = _lock(kind, log_path="C:/runs/run-7")
    mode = LaunchMode(attached=True, campaign=("sheet1", "run-7"),
                      run_dir="C:/runs/run-7", holder=lock, reason="")
    btn = estop.EmergencyStopButton(object(), launch_mode=mode,
                                    ladder_factory=lambda: None,
                                    dialog_factory=_StubDialog)
    qtbot.addWidget(btn)

    assert btn.text() == estop.LABEL_STOP
    assert btn.reachable_rungs == (1, 2, 3, 4)
    assert "reads no control file" not in btn.toolTip()
    if kind != "campaign":
        assert "campaign" not in btn.toolTip().lower()


def test_estop_button_press_builds_ladder_from_press_time_lock(qtbot, tmp_path,
                                                                monkeypatch):
    """P4: launched during the CLI's prompts (no run directory), pressed after
    the run published one."""
    launch_lock = _lock("campaign_adopt", log_path="")
    mode = LaunchMode(attached=True, campaign=None, run_dir=None,
                      holder=launch_lock, reason="")
    press_lock = _lock("campaign_adopt", log_path=tmp_path)
    monkeypatch.setattr(estop_target, "foreign_run_lock", lambda: press_lock)
    doubles = _consequences()
    doubles["lock_reader"] = _LockBox(press_lock)
    monkeypatch.setattr(ladder_mod, "default_ladder_collaborators", lambda: doubles)
    btn = estop.EmergencyStopButton(object(), launch_mode=mode,
                                    dialog_factory=_StubDialog)
    qtbot.addWidget(btn)
    assert btn.reachable_rungs == (4,)              # the label is the launch promise

    ladder = btn._build_ladder()

    assert ladder.run_dir == str(tmp_path)
    assert ladder.reachable_rungs == (1, 2, 3, 4)
    assert ladder.campaign == ("sheet1", "run-7")
    assert ladder._terminator is doubles["terminator"]


def test_estop_button_press_with_no_holder_builds_an_empty_ladder(qtbot, monkeypatch):
    monkeypatch.setattr(estop_target, "foreign_run_lock", lambda: None)
    monkeypatch.setattr(ladder_mod, "default_ladder_collaborators", _consequences)
    mode = LaunchMode(attached=True, campaign=("x", "y"), run_dir="C:/runs/y",
                      holder=_lock("campaign", log_path="C:/runs/y"), reason="")
    btn = estop.EmergencyStopButton(object(), launch_mode=mode,
                                    dialog_factory=_StubDialog)
    qtbot.addWidget(btn)

    ladder = btn._build_ladder()

    assert ladder.reachable_rungs == ()
    assert ladder.may_take_over is False


def test_dialog_names_the_chain_not_the_campaign(qtbot, tmp_path):
    ladder = _offered(tmp_path, _lock("campaign_handcast_chain", log_path=tmp_path))
    widget = dlg.EstopLadderDialog(ladder, confirm=lambda pid, ev: False,
                                   schedule=lambda coro: coro.close())
    qtbot.addWidget(widget)
    widget._render()

    assert widget.windowTitle() == "Emergency Stop — the chain owns the rig"
    assert widget._btn_act.text().endswith("terminate the chain")
    assert "campaign" not in widget._lbl_note.text().lower()
