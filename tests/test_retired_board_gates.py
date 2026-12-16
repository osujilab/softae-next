"""The GUI board prompts are retired (operator ruling 2026-12-09).

``AutonomousRunMixin`` used to carry a board-exchange gate and a board-freshness
gate: worker-thread callbacks that blocked on a ``QMessageBox`` raised on the GUI
thread. Nothing passed them to a campaign. The GUI hands every campaign to a
detached ``softae-campaign`` child, and that child calls
``run_autonomous_campaign(..., on_board_exchange=None, on_board_check=None)``:
there is nobody to prompt, so a full board stops the run.

These tests pin both halves: the retired names stay gone, and the path that
replaced them — no handler, so CANCEL, with the plate pointer left where it was —
is the one the GUI's launch actually reaches.
"""

# Fixtures are imported from test_autonomous_loop and requested by parameter
# name, which ruff reads as redefining the import.
# ruff: noqa: F811

from __future__ import annotations

import pytest

from softae.core.autonomous_loop import AutonomousLoop, BoardDecision, LoopState
from softae.core.electrode_allocator import ElectrodeAllocator
from softae.optimizers import GridSearchOptimizer
from softae.workflows.workflow_model import Workflow
from tests.test_autonomous_loop import (  # noqa: F401 — fixtures are used by name
    SIMPLE_SPACE,
    mock_manager,
    store,
    store_with_run,
)

#: Every member the retirement removed: the two gates, their GUI-thread slots,
#: their signals, their abort release, the wiring call, and the state it set.
RETIRED = (
    "_board_exchange_gate", "_board_check_gate",
    "_on_board_prompt", "_on_board_check_prompt",
    "_sig_board_prompt", "_sig_board_check",
    "_release_board_gates", "_init_autonomous_run",
    "_board_decision", "_board_event",
    "_board_check_decision", "_board_check_event",
)


# ── (a) the retired names are gone ───────────────────────────────────────────


def _hosts():
    pytest.importorskip("PySide6")
    from softae.gui.tabs._autonomous_run import AutonomousRunMixin
    from softae.gui.tabs.tab_bo_live import LiveBOCampaignTab

    return AutonomousRunMixin, LiveBOCampaignTab


@pytest.mark.parametrize("which", [0, 1], ids=["mixin", "live_bo_tab"])
def test_retired_board_gates_class_exposes_no_retired_name(which):
    host = _hosts()[which]
    # Premise: the class is the real harness, still carrying its live members —
    # so this cannot pass on a stub or a half-imported module.
    assert callable(getattr(host, "_verify_head_position"))
    assert callable(getattr(host, "_hand_over_to_a_detached_campaign"))
    for name in RETIRED:
        assert not hasattr(host, name), name


def test_retired_board_gates_constructed_tab_carries_no_gate_state(qapp):
    """Instance state was set in ``__init__``, so a class check alone misses it."""
    _, tab_cls = _hosts()
    from softae.drivers.mock_factory import create_mock_manager

    tab = tab_cls(create_mock_manager(config={}))
    try:
        assert tab._manager is not None            # premise: a constructed tab
        for name in RETIRED:
            assert not hasattr(tab, name), name
    finally:
        tab.deleteLater()


# ── (b) the child the GUI launches carries no board handler ──────────────────


def test_retired_board_gates_gui_child_invocation_passes_no_board_handler(
    tmp_path, monkeypatch
):
    """Drive the exact argv the GUI builds into the CLI and read what reaches the
    campaign — behaviour, where ``test_campaign_cli`` pins the source text."""
    from softae.core.autonomous_wiring import CampaignResult, CampaignSpec
    from softae.gui.campaign_launch import campaign_run_argv, write_launch_spec
    from softae.tools import campaign as cli

    spec = CampaignSpec(
        name="retired_gates", channels=(1,),
        parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
        vol_params=("vol_p0",), pump_ids=(0,), budget=2)
    argv = campaign_run_argv(write_launch_spec(spec, tmp_path), tmp_path,
                             mock=True, head_up=True, re_tied=False)
    assert argv[:3] == ["-m", "softae.tools.campaign", "run"]

    seen: dict = {}

    async def _capture(spec, **kwargs):
        seen.update(kwargs)
        return CampaignResult(run_id="r1", best_params=None, best_objective=None,
                              n_trials=0, final_state="STOPPED", converged=False,
                              history=[], park_reason=None)

    monkeypatch.setattr(
        "softae.core.autonomous_wiring.run_autonomous_campaign", _capture)

    assert cli.main(argv[2:]) == cli.EXIT_OK
    assert seen, "the child never reached the campaign"     # premise
    assert seen.get("on_board_exchange") is None
    assert seen.get("on_board_check") is None


def _board_full_loop(store, run_id, manager, on_board_exchange):
    """Two-well plate, four-trial budget: the board fills after one round."""
    return AutonomousLoop(
        optimizer=GridSearchOptimizer(SIMPLE_SPACE, n_points=4),
        workflow_template=Workflow(name="empty_trial"),
        manager=manager, data_store=store, run_id=run_id,
        objective_extractor=lambda r: 1.0,
        auto_approve=True,
        batch_size=2,
        electrode_allocator=ElectrodeAllocator(capacity=2),
        placement_workflow_builder=lambda batch, chs: Workflow(name="empty_trial"),
        placement_objective_extractor=lambda res, ch, p: 1.0,
        on_board_exchange=on_board_exchange,
        track_occupancy=True,
        max_iterations=4,
        convergence_fn=lambda h: False,
    )


@pytest.mark.asyncio
async def test_retired_board_gates_board_full_without_handler_cancels_in_place(
    store_with_run, mock_manager
):
    store, run_id = store_with_run
    loop = _board_full_loop(store, run_id, mock_manager, on_board_exchange=None)
    board_before = store.current_board_id()

    assert await loop._request_board_exchange(board_before + 1, 0) is BoardDecision.CANCEL
    await loop.run()

    assert loop.iteration == 2                       # the round that fit, no more
    assert loop.state is LoopState.STOPPED
    assert store.current_board_id() == board_before  # no plate was installed
    assert store.occupied_electrodes(board_before) == {1, 2}


@pytest.mark.asyncio
async def test_retired_board_gates_board_full_with_handler_advances_control(
    store_with_run, mock_manager
):
    """Control: the same harness DOES advance the pointer when a handler says
    PROCEED, so the in-place assertion above is not vacuous."""
    store, run_id = store_with_run
    loop = _board_full_loop(store, run_id, mock_manager,
                            on_board_exchange=lambda b: BoardDecision.PROCEED)
    board_before = store.current_board_id()

    await loop.run()

    assert loop.iteration == 4
    assert store.current_board_id() == board_before + 1
