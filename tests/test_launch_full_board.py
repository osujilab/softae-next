"""A launch onto a fully occupied board is refused (operator ruling 2026-12-09).

``launch_identity_followups_spec.md`` Part A. Two layers say the same thing with one
predicate (``final_check.board_is_full``) and one sentence (``board_full_text``):

* Final Check's Board section BLOCKs, so ``softae-campaign check`` and ``run`` exit 3
  before anything connects (A1, A5);
* ``run_autonomous_campaign`` refuses with ``BoardFullAtLaunch`` for a caller that
  skipped the page (A2): before the run row when no handler can answer FRESH (A6),
  otherwise at the board check, after it.

A FRESH answer still advances (A3). Every store here is a temp project.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from softae.core import board_registry as reg
from softae.core import final_check
from softae.core.autonomous_loop import BoardCheck
from softae.core.autonomous_wiring import (
    BoardFullAtLaunch,
    _prepare_electrode_allocator,
    run_autonomous_campaign,
)
from softae.core.data_store import DataStore
from softae.core.final_check import BLOCK, board_is_full
from softae.drivers.mock_factory import create_mock_manager
from softae.tools import campaign as cli
from tests.test_autonomous_wiring import _spec as _campaign_spec
from tests.test_campaign_cli import DEMO, _write

CAPACITY = 4
FULL = "is full"


@pytest.fixture()
def store(tmp_path):
    ds = DataStore(tmp_path / "proj")
    try:
        yield ds
    finally:
        ds.close()


def _cast(store: DataStore, *wells: int) -> None:
    for well in wells:
        store.record_electrode_cast(store.current_board_id(), well)


def _board_spec(capacity=CAPACITY, channels=(1, 2)) -> SimpleNamespace:
    return SimpleNamespace(channels=channels, electrode_capacity=capacity,
                           electrode_start=1)


def _board_findings(spec, store):
    return final_check._board_section(spec, store).findings


# ── The predicate both layers ask ────────────────────────────────────────────

@pytest.mark.parametrize("occupied,expected", [
    (set(), False),                 # an empty board is never full
    ({1, 2, 3}, False),             # one free well
    ({1, 2, 3, 4}, True),
    ({1, 2, 3, 4, 9}, True),        # a well outside the range does not free one
    ({2, 3, 4, 9}, False),          # ... nor does it fill one
])
def test_board_is_full_range_cases_match_allocator(occupied, expected):
    assert board_is_full(occupied, 1, CAPACITY) is expected


def test_board_is_full_empty_well_range_not_full():
    # start > capacity loads (no spec validation refuses it); every well of an empty
    # range is vacuously cast, but that is a misconfigured spec, not a full board.
    assert board_is_full({1, 2, 3, 4}, CAPACITY + 1, CAPACITY) is False


def test_prepare_allocator_empty_well_range_resume_allocator_refuses(store):
    # The launch half of the case above: not a full-board refusal (and not an
    # IndexError on the empty free list), but the allocator's own range check.
    _cast(store, 1)
    spec = SimpleNamespace(electrode_capacity=CAPACITY, electrode_start=CAPACITY + 1)

    with pytest.raises(ValueError, match="start electrode must be in"):
        asyncio.run(_prepare_electrode_allocator(
            spec, store, lambda bid, occ: BoardCheck.RESUME, lambda *a, **k: None))


# ── A1: the Final-Check BLOCK ────────────────────────────────────────────────

def test_final_check_full_board_with_capacity_blocks_naming_board(store):
    _cast(store, 1, 2, 3, 4)

    findings = _board_findings(_board_spec(), store)

    # One finding, the block: the overlap advisory promising a resume past the
    # used wells would contradict it, so it is not also printed.
    assert [f.severity for f in findings] == [BLOCK]
    text = findings[0].text
    assert text.startswith("Board 0 is full")      # unnamed: no label quoted
    assert "1..4" in text
    assert "Log the board swap" in text and "launch again" in text


def test_final_check_full_named_board_block_names_label(store):
    reg.register_plate(store._conn, "B7")
    reg.assign_label(store, "B7", 0)
    _cast(store, 1, 2, 3, 4)

    (finding,) = _board_findings(_board_spec(), store)

    assert finding.severity == BLOCK
    assert finding.text.startswith("Board 0 ('B7') is full")


def test_final_check_one_free_well_no_block(store):
    _cast(store, 1, 2, 3)

    findings = _board_findings(_board_spec(), store)

    assert BLOCK not in [f.severity for f in findings]
    assert not any(FULL in f.text for f in findings)
    # Unchanged: the overlap advisory still fires when the allocator can resume.
    assert any("resumes past them" in f.text for f in findings)


def test_final_check_capacity_unset_no_full_board_block(store):
    _cast(store, 1, 2, 3, 4)

    # Channels clear of the used wells, so the (unchanged) overlap BLOCK is quiet.
    findings = _board_findings(_board_spec(capacity=None, channels=(5, 6)), store)

    assert BLOCK not in [f.severity for f in findings]
    assert not any(FULL in f.text for f in findings)


def test_final_check_empty_board_no_block(store):
    findings = _board_findings(_board_spec(), store)

    assert BLOCK not in [f.severity for f in findings]


# ── A2/A3: the allocator's backstop ──────────────────────────────────────────

def _spy_pointer(store, monkeypatch) -> list[int]:
    moves: list[int] = []
    real = store.set_active_board

    def _spy(board_id, **kw):
        moves.append(board_id)
        return real(board_id, **kw)

    monkeypatch.setattr(store, "set_active_board", _spy)
    return moves


def test_prepare_allocator_full_board_resume_raises_one_event_pointer_unmoved(
        store, monkeypatch):
    _cast(store, 1, 2, 3, 4)
    moves = _spy_pointer(store, monkeypatch)
    events: list[tuple[str, dict]] = []

    with pytest.raises(BoardFullAtLaunch) as refused:
        asyncio.run(_prepare_electrode_allocator(
            _board_spec(), store, lambda bid, occ: BoardCheck.RESUME,
            lambda t, **p: events.append((t, p))))

    assert moves == []                                  # no set_active_board at all
    assert store.current_board_id() == 0
    full = [p for t, p in events if t == "board_full_at_launch"]
    assert len(full) == 1
    assert full[0]["board_id"] == 0 and full[0]["occupied"] == [1, 2, 3, 4]
    assert full[0]["detail"] == str(refused.value)
    # The page and the refusal are the one sentence.
    assert str(refused.value) == final_check.board_full_text(0, "unnamed", 1, CAPACITY)


def test_prepare_allocator_full_board_fresh_answer_still_advances(store, monkeypatch):
    _cast(store, 1, 2, 3, 4)
    moves = _spy_pointer(store, monkeypatch)

    alloc = asyncio.run(_prepare_electrode_allocator(
        _board_spec(), store, lambda bid, occ: BoardCheck.FRESH, lambda *a, **k: None))

    assert alloc is not None and alloc.board_index == 1
    assert moves == [1] and store.current_board_id() == 1


# ── A6: where the refusal lands relative to the run row ──────────────────────

@pytest.fixture
async def connected():
    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


async def test_run_campaign_headless_full_board_refused_before_run_row(
        connected, store):
    _cast(store, 1, 2, 3, 4)
    events: list[dict] = []

    with pytest.raises(BoardFullAtLaunch):
        await run_autonomous_campaign(
            _campaign_spec(budget=2, electrode_capacity=CAPACITY, equilibration_s=0.0),
            manager=connected, data_store=store, on_event=events.append)

    assert store.query_runs() == []                     # no run row was written
    types = [e["type"] for e in events]
    assert types == ["board_full_at_launch"]            # one event, and no run_started
    assert store.current_board_id() == 0


async def test_run_campaign_handler_resume_full_board_closes_run_as_error(
        connected, store):
    """With a handler the question waits for its answer, which is after the run row."""
    _cast(store, 1, 2, 3, 4)
    events: list[dict] = []

    with pytest.raises(BoardFullAtLaunch):
        await run_autonomous_campaign(
            _campaign_spec(budget=2, electrode_capacity=CAPACITY, equilibration_s=0.0),
            manager=connected, data_store=store, on_event=events.append,
            on_board_check=lambda bid, occ: BoardCheck.RESUME)

    (run,) = store.query_runs()
    assert run["status"] == "error"
    assert run["finished_at"] is not None
    types = [e["type"] for e in events]
    assert types.count("board_full_at_launch") == 1
    # The closing reason names the full board: the abort park carries it.
    (park,) = [e for e in events if e["type"] == "park"]
    assert "BoardFullAtLaunch" in park["reason"] and FULL in park["reason"]
    assert store.occupied_electrodes(0) == {1, 2, 3, 4}  # nothing cast
    assert store.current_board_id() == 0


# ── A5: the CLI, check and run ───────────────────────────────────────────────

FULL_SPEC = DEMO.replace("channels = [21, 22]",
                         f"channels = [1, 2]\nelectrode_capacity = {CAPACITY}")


def _project_with(tmp_path, *wells):
    project = tmp_path / "proj"
    ds = DataStore(project)
    try:
        _cast(ds, *wells)
    finally:
        ds.close()
    return project


def test_campaign_check_full_board_exits_declined(tmp_path, capsys):
    assert "electrode_capacity = 4" in FULL_SPEC                # premise: the edit landed
    project = _project_with(tmp_path, 1, 2, 3, 4)

    rc = cli.main(["check", str(_write(tmp_path, FULL_SPEC)), "--project", str(project)])
    captured = capsys.readouterr()

    assert rc == cli.EXIT_DECLINED
    assert "[BLOCK] Board 0 is full" in captured.out
    assert "check: BLOCKED" in captured.err


def _spy_launch(monkeypatch) -> list:
    started: list = []
    monkeypatch.setattr("softae.core.autonomous_wiring.run_autonomous_campaign",
                        lambda *a, **k: started.append(1))
    return started


def test_campaign_run_full_board_exits_declined_nothing_launched(
        tmp_path, capsys, monkeypatch):
    project = _project_with(tmp_path, 1, 2, 3, 4)
    started = _spy_launch(monkeypatch)

    rc = cli.main(["run", str(_write(tmp_path, FULL_SPEC)), "--mock", "--yes",
                   "--head-up", "--re-untied", "--project", str(project)])
    out = capsys.readouterr().out

    assert rc == cli.EXIT_DECLINED
    assert "[BLOCK] Board 0 is full" in out
    assert not started, "a full board must not reach the campaign"
    with DataStore(project) as ds:
        assert ds.current_board_id() == 0 and ds.query_runs() == []


def test_campaign_run_one_free_well_reaches_launch(tmp_path, capsys, monkeypatch):
    """Positive control for the test above: the same spec with a free well launches."""
    project = _project_with(tmp_path, 1, 2, 3)
    started = _spy_launch(monkeypatch)

    cli.main(["run", str(_write(tmp_path, FULL_SPEC)), "--mock", "--yes",
              "--head-up", "--re-untied", "--project", str(project)])

    assert started == [1]


def test_campaign_run_page_bypassed_full_board_backstop_exits_failed(
        tmp_path, capsys, monkeypatch):
    """If the page ever passes a full board, the campaign still refuses it.

    Documents the backstop's CLI surface: no run row, and exit 1 with the refusal
    as the one-line message (``main``'s boundary), not a traceback.
    """
    project = _project_with(tmp_path, 1, 2, 3, 4)
    monkeypatch.setattr(final_check, "confirm_final_check", lambda *a, **k: True)

    rc = cli.main(["run", str(_write(tmp_path, FULL_SPEC)), "--mock", "--yes",
                   "--head-up", "--re-untied", "--project", str(project)])
    err = capsys.readouterr().err

    assert rc == cli.EXIT_FAILED
    assert "Campaign failed: Board 0 is full" in err
    with DataStore(project) as ds:
        assert ds.query_runs() == [] and ds.current_board_id() == 0
