"""The refusals that retrying cannot help: one definition, read by the loop and the executor.

A *hard fault* is a refusal whose cause will still be there on the next attempt, or whose
next attempt is itself the hazard: a :class:`~softae.errors.SafetyError` (a limit, a
reservoir hard stop, an anneal that never reached its band), a
:class:`~softae.core.hardware_safety.HardwareNotArmedError` (the rig was never armed),
or a :class:`~softae.core.deposition_recipe.PlanCompileError` (every rebuild refuses
identically). ``AutonomousLoop`` parks on one immediately; ``WorkflowExecutor`` neither
retries the step nor replays the channel that raised one.

A separate module because both sides need it and neither should import the other: the
loop imports the executor, so the executor reading the loop's copy would be a cycle,
and two copies of the list are two lists to keep in step.
"""

from __future__ import annotations

from softae.core.hardware_safety import HardwareNotArmedError
from softae.errors import SafetyError


def _hard_fault_classes() -> tuple[type[BaseException], ...]:
    # Late: ``deposition_recipe`` pulls in the workflow model and the task catalog,
    # which this module must not drag into the executor's import.
    from softae.core.deposition_recipe import PlanCompileError

    return (SafetyError, HardwareNotArmedError, PlanCompileError)


def hard_fault_cause(exc: BaseException) -> BaseException | None:
    """The hard-fault refusal *exc* is, or directly wraps; else ``None``.

    A refusal raised inside a workflow step reaches the loop as the ``WorkflowError``
    that ``WorkflowExecutor._run_step`` raises ``from`` it, so ``__cause__`` is read as
    well: one level, which is what the executor produces (it wraps once, and every
    layer above re-raises that wrapper unchanged). ``__context__`` is deliberately not
    followed: it records an exception that was merely being handled, which may have
    been handled on purpose.
    """
    hard = _hard_fault_classes()
    for e in (exc, exc.__cause__):
        if isinstance(e, hard):
            return e
    return None


def is_hard_fault(exc: BaseException) -> bool:
    """``True`` when *exc* is, or directly wraps, a hard-fault refusal."""
    return hard_fault_cause(exc) is not None
