"""A refusal raised inside a workflow step parks the campaign on the first trial.

``WorkflowExecutor._run_step`` wraps every step exception in ``WorkflowError``
(``raise ... from last_error``), so ``AutonomousLoop._is_hard_fault`` has to read
``__cause__``. Before it did, a step-raised ``SafetyError`` was a *soft* trial
failure: the next trial cast and annealed again, up to the consecutive-failure
ceiling (trust_wave_spec.md §1).

The end-to-end test drives the REAL executor on the mock rig, because the shape
that matters (refusal wrapped by the executor) is one a test patching
``_run_workflow`` cannot produce — see ``test_autonomous_loop.py``'s
``test_hard_fault_parks_immediately_without_retries``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from softae.core.autonomous_loop import AutonomousLoop, LoopState
from softae.core.data_store import DataStore
from softae.core.deposition_recipe import PlanCompileError
from softae.core.hardware_safety import HardwareNotArmedError
from softae.errors import CommunicationError, SafetyError, WorkflowError
from softae.optimizers import GridSearchOptimizer
from softae.workflows.workflow_model import Workflow, WorkflowStep


def _wrapped(inner: BaseException) -> WorkflowError:
    """The exception the executor raises: a WorkflowError chained ``from`` *inner*."""
    try:
        try:
            raise inner
        except BaseException as e:
            raise WorkflowError(f"Step 'x' failed after 1 attempt(s): {e}") from e
    except WorkflowError as outer:
        return outer


def _is_hard_fault(exc: BaseException) -> bool:
    # The method reads nothing from ``self`` (same call shape as test_reservoir.py).
    return AutonomousLoop._is_hard_fault(None, exc)


# ── Unit: classification ────────────────────────────────────────────────────

_REFUSALS = [
    SafetyError("Anneal hold aborted", instrument="temp_controller"),
    HardwareNotArmedError("not armed"),
    PlanCompileError("no such task"),
]


@pytest.mark.parametrize("refusal", _REFUSALS, ids=lambda e: type(e).__name__)
def test_is_hard_fault_safety_error_wrapped_in_workflow_error_true(refusal):
    assert _is_hard_fault(_wrapped(refusal)) is True


@pytest.mark.parametrize("refusal", _REFUSALS, ids=lambda e: type(e).__name__)
def test_is_hard_fault_unwrapped_refusal_true(refusal):
    assert _is_hard_fault(refusal) is True


@pytest.mark.parametrize("inner", [
    CommunicationError("VI_ERROR_TMO", instrument="stage"),
    RuntimeError("ordinary glitch"),
], ids=lambda e: type(e).__name__)
def test_is_hard_fault_ordinary_error_wrapped_in_workflow_error_false(inner):
    assert _is_hard_fault(_wrapped(inner)) is False


def test_is_hard_fault_safety_error_only_in_context_false():
    """``__context__`` (an error merely being handled) is deliberately not followed."""
    try:
        try:
            raise SafetyError("handled on purpose")
        except SafetyError:
            raise WorkflowError("unrelated failure in the handler")
    except WorkflowError as exc:
        assert exc.__cause__ is None
        assert isinstance(exc.__context__, SafetyError)
        assert _is_hard_fault(exc) is False


# ── End to end: real executor, mock rig ─────────────────────────────────────

@pytest.fixture()
def store_with_run(tmp_path: Path):
    with DataStore(tmp_path / "proj") as ds:
        yield ds, ds.start_run("hard_fault_cause", "{}")


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", [{}, {"channel": "3"}], ids=["campaign_level", "channel_tagged"])
async def test_loop_step_safety_error_through_real_executor_parks_first_trial(
    store_with_run, tags,
):
    """The anneal watchdog's SafetyError, raised inside a step, parks on trial one.

    ``channel_tagged`` takes the executor's graceful-recovery path
    (``continue_on_error`` is the loop default), which must also refuse to
    replay a refusal and re-raise the wrapper.
    """
    from softae.drivers.factory import create_manager

    store, run_id = store_with_run
    manager = create_manager(mock=True)
    await manager.connect_all()
    try:
        calls = {"n": 0}

        async def anneal_refused(**_kwargs):
            calls["n"] += 1
            raise SafetyError("Anneal hold aborted: PV 100 vs target 110",
                              instrument="temp_controller")

        manager.get("temp_controller").anneal = anneal_refused
        workflow = Workflow(name="trial", loop_steps=[WorkflowStep(
            name="anneal_all", instrument="temp_controller", method="anneal",
            params={"target_temp_C": 110, "hold_time_s": 1}, tags=dict(tags))])

        def extractor(_results):
            raise AssertionError("a refused trial must not reach analyze")

        parked: list[str] = []
        loop = AutonomousLoop(
            optimizer=GridSearchOptimizer(
                {"x": {"type": "float", "low": 0.0, "high": 1.0}}, n_points=5),
            workflow_template=workflow, manager=manager, data_store=store,
            run_id=run_id, objective_extractor=extractor, auto_approve=True,
            park_after_failed_trials=3,
        )
        loop.on_park = parked.append
        await loop.run()

        assert calls["n"] == 1                  # the anneal ran once, never retried
        assert loop.state is LoopState.STOPPED
        assert parked == [loop.park_reason]     # parked exactly once
        assert loop.consecutive_failures == 0   # not booked as a soft failure
        assert loop.iteration == 0              # no budget consumed
        assert loop._optimizer.n_trials == 0    # nothing told
        reason = loop.park_reason or ""
        # The operator reads the refusal, not its wrapper — and still sees the step.
        assert reason.startswith("hard fault: SafetyError: ")
        assert "PV 100 vs target 110" in reason
        assert "anneal_all" in reason
        assert "consecutive" not in reason
    finally:
        await manager.disconnect_all()


# ── The executor: a hard fault is neither retried nor replayed ──────────────
#
# EIS steps carry ``retry = 1``, so before this a refusal raised inside one was
# attempted twice before the loop could park. The ordinary-error rows are the
# controls: retry and replay must still happen for what they exist to absorb.

def _counting_anneal(manager, raise_exc):
    calls = {"n": 0}

    async def anneal(**_kwargs):
        calls["n"] += 1
        raise raise_exc

    manager.get("temp_controller").anneal = anneal
    return calls


def _anneal_step(*, retry: int = 0, tags: dict | None = None) -> WorkflowStep:
    return WorkflowStep(name="anneal_all", instrument="temp_controller", method="anneal",
                        params={"target_temp_C": 110, "hold_time_s": 1}, retry=retry,
                        tags=dict(tags or {}))


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_exc, expected_calls", [
    (SafetyError("anneal approach timed out", instrument="temp_controller"), 1),
    (HardwareNotArmedError("not armed"), 1),
    (PlanCompileError("no such task"), 1),
    (CommunicationError("VI_ERROR_TMO", instrument="temp_controller"), 2),
    (RuntimeError("ordinary glitch"), 2),
], ids=lambda v: type(v).__name__ if isinstance(v, BaseException) else str(v))
async def test_executor_run_step_hard_fault_with_retry_not_retried(
        raise_exc, expected_calls):
    from softae.drivers.mock_factory import create_mock_manager
    from softae.workflows.workflow_executor import WorkflowExecutor

    manager = create_mock_manager(config={})
    await manager.connect_all()
    try:
        calls = _counting_anneal(manager, raise_exc)
        executor = WorkflowExecutor(manager, routers=[])
        with pytest.raises(WorkflowError) as info:
            await executor.run(Workflow(name="t", setup=[_anneal_step(retry=1)]))
        assert calls["n"] == expected_calls
        assert info.value.__cause__ is raise_exc
        assert f"after {expected_calls} attempt(s)" in str(info.value)
    finally:
        await manager.disconnect_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_exc, replayed", [
    # The message quotes a timeout, which `_recoverable_cause`'s text match would
    # otherwise read as a wedged stage and replay.
    (SafetyError("controller said: Timeout expired", instrument="temp_controller"), False),
    (CommunicationError("Timeout expired", instrument="temp_controller"), True),
], ids=["SafetyError", "CommunicationError"])
async def test_executor_channel_recovery_hard_fault_not_replayed(raise_exc, replayed):
    from softae.drivers.mock_factory import create_mock_manager
    from softae.workflows.workflow_executor import WorkflowExecutor

    manager = create_mock_manager(config={})
    await manager.connect_all()
    try:
        calls = _counting_anneal(manager, raise_exc)
        executor = WorkflowExecutor(manager, routers=[], continue_on_error=True,
                                    max_channel_retries=1)
        wf = Workflow(name="t", setup=[_anneal_step(tags={"channel": "3"})])
        if replayed:
            await executor.run(wf)                 # replayed once, then skipped
            assert calls["n"] == 2
            assert executor.skipped_channels == ["3"]
        else:
            with pytest.raises(WorkflowError) as info:
                await executor.run(wf)
            assert calls["n"] == 1
            assert info.value.__cause__ is raise_exc
            assert executor.skipped_channels == []
    finally:
        await manager.disconnect_all()
