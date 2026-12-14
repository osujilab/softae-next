"""Drive the dispenser-head line low before anyone is asked where the head is.

The pneumatic head toggles on a pulse and has no sensor. If the DAQ line idles
high (suspected after a power-up), the opening 0 of the first flip is itself an
edge, the head moves twice, and the software's belief is inverted for the rest
of the run. Priming the line low *before* the head question moves any such stray
edge to a moment the operator's answer comes after.

The prime can move the head, so on a real rig it is governed like other motion:
skipped when hardware is not armed, and skipped when another process holds the
rig. A simulated rig always primes.

Spec: ``docs/SubAgent docs/head_line_prime_spec.md``.
"""

from __future__ import annotations

import logging
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

#: Log event for a prime. The driver imports this name rather than repeating it;
#: the CLI carries the outcome in its ``head_registered`` record instead of
#: writing a second event.
PRIME_EVENT = "head_line_primed"

#: Outcome when the manager has no syringe, or the syringe cannot prime.
UNSUPPORTED = "unsupported"

#: Outcome when a real rig is not armed. Not a failure: the executor's own
#: interlock refuses the run later, as it always has.
SKIPPED_NOT_ARMED = "skipped_not_armed"

#: Outcome when another live process holds the rig claim: its head line is not
#: ours to drive.
SKIPPED_FOREIGN_HOLDER = "skipped_foreign_holder"

#: Recorded (by the caller, not returned here) when the head answer came from a
#: flag given before this process could prime: a prime then would land after
#: the answer.
SKIPPED_ANSWER_PRECEDES_PRIME = "skipped_answer_precedes_prime"

_FAILED_PREFIX = "failed:"
_PRIMED = frozenset({"driven_low", "mock"})


def prime_head_line(manager: Any) -> dict[str, Any]:
    """Prime the head line through the manager's syringe. Never raises.

    Returns ``{"outcome": <str>}``: the driver's own outcome; ``unsupported``,
    ``skipped_not_armed`` or ``skipped_foreign_holder`` (each with a
    ``detail``) when the driver is not called; or ``failed:<reason>`` when the
    driver call raised.
    """
    try:
        syringe = manager.get("syringe")
    except Exception as exc:
        return _skipped(UNSUPPORTED, f"no syringe: {exc}")
    prime = getattr(syringe, "prime_head_line", None)
    if not callable(prime):
        return _skipped(UNSUPPORTED, f"{type(syringe).__name__} cannot prime the head line")
    refusal = _real_rig_refusal(manager)
    if refusal is not None:
        return refusal
    try:
        return {"outcome": str(prime())}
    except Exception as exc:
        # The real driver reports failure as an outcome; this catches a driver
        # that does not, so the caller's decline path still sees it.
        logger.warning(PRIME_EVENT, outcome="failed", error=str(exc))
        return {"outcome": f"{_FAILED_PREFIX}{type(exc).__name__}: {exc}"[:160]}


def prime_failed(outcome: str) -> bool:
    """Whether *outcome* says the line could not be driven."""
    return str(outcome).startswith(_FAILED_PREFIX)


def prime_log_level(outcome: str) -> int:
    """Stdlib logging level for reporting *outcome*: WARNING unless it primed.

    Anything other than a real or simulated prime means the head question that
    follows may describe a head whose line was never driven low.
    """
    return logging.INFO if outcome in _PRIMED else logging.WARNING


def _real_rig_refusal(manager: Any) -> dict[str, Any] | None:
    """The skip record when a real rig must not be primed; ``None`` to prime.

    Every probe fails closed: one that raises cannot show the rig is simulated,
    armed, or free.
    """
    from softae.core.hardware_safety import hardware_is_armed
    from softae.core.run_lock import foreign_run_lock, rig_is_simulated

    try:
        if rig_is_simulated(manager):
            return None
        if not hardware_is_armed():
            return _skipped(SKIPPED_NOT_ARMED, "real rig, hardware not armed")
    except Exception as exc:
        return _skipped(SKIPPED_NOT_ARMED, f"arming probe raised: {exc}")
    try:
        holder = foreign_run_lock()
    except Exception as exc:
        return _skipped(SKIPPED_FOREIGN_HOLDER, f"rig-lock probe raised: {exc}")
    if holder is None:
        return None
    return _skipped(SKIPPED_FOREIGN_HOLDER,
                    f"rig held by PID {holder.pid}: {holder.what or 'unnamed run'}")


def _skipped(outcome: str, detail: str) -> dict[str, Any]:
    log = logger.info if outcome == UNSUPPORTED else logger.warning
    log(PRIME_EVENT, outcome=outcome, detail=detail)
    return {"outcome": outcome, "detail": detail}
