"""The effective cure of an ANNEAL phase: one calculation, read by every reporter.

A run may override three of its catalogued anneal task's params — the cure
temperature, the hold and the ramp (``RunPhase.cure_temp_C`` / ``hold_s`` /
``ramp_C_per_min``; ``docs/SubAgent docs/anneal_override_spec.md``). The
deposition engine writes those over the task's params and only then derives the
step ceiling. Everything that *reports* the cure — the Final-Check "Sequence"
row and ``provenance.json``'s ``anneal`` block — reads it from
:func:`effective_cure`, which performs the same three operations on the same
objects (``Task.to_step`` → ``with_params(**phase.cure_overrides())`` →
``anneal_timeout_s``), so the page the operator approves and the record the run
leaves cannot come to name a cure the compiled step does not carry.

**It never invents a value.** With no catalog, or a catalog that does not hold
the task, the values the run itself states are reported and every other value is
*unknown* — spelled ``UNKNOWN``, never the same token as a value the task states
(``SUBAGENT_RULES.md`` §3.1(a)).

:func:`cure_limit_problems` is the load-time half: a ``cure_temp_C`` outside the
rig's setpoint limits is refused when the file is read, rather than by the heater
after the board is cast. The limits are read from config by
:func:`cure_setpoint_limits` — the same ``temp_setpoint_limits`` call the driver
makes — and no instrument is touched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

from softae.core.run_plan import CURE_OVERRIDE_PARAMS, PhaseKind, RunPhase, _minutes

__all__ = [
    "RUN", "TASK", "UNKNOWN",
    "CureValue", "EffectiveCure", "SetpointLimits",
    "effective_cure", "cure_setpoint_limits", "cure_limit_problems", "anneal_record",
]

#: Where an effective value came from.
RUN = "run"
TASK = "task"
UNKNOWN = "unknown"

#: Driver key → file key: the inverse of :data:`CURE_OVERRIDE_PARAMS`, so the
#: record names an override in the spelling the operator wrote.
_FILE_KEY = {param: key for key, param in CURE_OVERRIDE_PARAMS.items()}


@dataclass(frozen=True)
class CureValue:
    """One quantity of the cure: what the step carries, and whose value it is.

    ``value`` is ``None`` when nobody states one: ``source == TASK`` means the
    task was read and is silent on it; ``source == UNKNOWN`` means the task could
    not be read at all. ``task_value`` is the task's own value, kept beside an
    override so the operator sees what was replaced.
    """

    param: str
    value: float | None
    source: str
    task_value: Any = None


@dataclass(frozen=True)
class EffectiveCure:
    """The cure an ANNEAL phase will run, as the emitter compiles it."""

    phase: int                     # 1-based position in the run plan; 0 if not given
    task: str
    task_resolved: bool
    why_unresolved: str | None
    temperature: CureValue
    hold: CureValue
    ramp: CureValue
    #: The compiled step's ceiling, or ``None`` when the task's own is unknown.
    timeout_s: float | None

    @property
    def values(self) -> tuple[CureValue, CureValue, CureValue]:
        return (self.temperature, self.hold, self.ramp)

    @property
    def overridden(self) -> tuple[str, ...]:
        """File keys of the values the run supplied, in temperature/hold/ramp order."""
        return tuple(_FILE_KEY[v.param] for v in self.values if v.source == RUN)

    def describe(self) -> str:
        """``'cure 95 °C (run; task 110 °C) · hold 2h (task) · … · ceiling 5.75h'``."""
        pieces = [
            _piece("cure", self.temperature, self, _degrees, _degrees),
            _piece("hold", self.hold, self, _minutes, _minutes),
            _piece("ramp", self.ramp, self, lambda v: f"{v:g} °C/min",
                   lambda v: f"{v:g}"),
            "ceiling " + ("unknown" if self.timeout_s is None
                          else _minutes(self.timeout_s)),
        ]
        text = " · ".join(pieces)
        return text if self.task_resolved else f"{text} — {self.why_unresolved}"

    def record(self) -> dict[str, Any]:
        """The ``provenance.json`` entry for this phase."""
        return {
            "phase": self.phase,
            "task": self.task,
            "task_resolved": self.task_resolved,
            "effective": {v.param: v.value for v in self.values},
            "overridden": list(self.overridden),
            "timeout_s": self.timeout_s,
        }


def _degrees(value: float) -> str:
    return f"{value:g} °C"


def _shown(value: Any, fmt: Callable[[float], str]) -> str:
    """*value* through *fmt* when it is a number, otherwise as written."""
    try:
        return fmt(float(value))
    except (TypeError, ValueError):
        return str(value)


def _piece(name: str, cv: CureValue, cure: EffectiveCure,
           fmt: Callable[[float], str], task_fmt: Callable[[float], str]) -> str:
    if cv.source == UNKNOWN:
        return f"{name} unknown"
    if cv.source == TASK:
        if cv.value is None:
            return f"{name} not stated (task)"
        return f"{name} {_shown(cv.value, fmt)} (task)"
    if not cure.task_resolved:
        task_says = "unknown"
    elif cv.task_value is None:
        task_says = "none"
    else:
        task_says = _shown(cv.task_value, task_fmt)
    return f"{name} {_shown(cv.value, fmt)} (run; task {task_says})"


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve(catalog: Any, name: str) -> tuple[Any, str | None]:
    """``(task, None)``, or ``(None, why)`` — never a substitute task."""
    if catalog is None:
        return None, "no task catalog supplied"
    try:
        if name in catalog:
            return catalog.get(name), None
    except Exception:  # a catalog-like object that cannot answer is not a catalog
        return None, "the task catalog could not be read"
    return None, f"task '{name}' is not in the task catalog"


def effective_cure(phase: RunPhase, catalog: Any, *, index: int = 0) -> EffectiveCure:
    """The cure *phase* will run, against *catalog*, exactly as the emitter builds it.

    The three steps are the emitter's own (``deposition_recipe._anneal_steps``):
    the task's step, then ``with_params(**phase.cure_overrides())``, then
    ``anneal_timeout_s`` on the result — so the ceiling covers an overridden hold
    the way the compiled step's does. *index* is the phase's 1-based position,
    carried into the record.
    """
    if phase.kind is not PhaseKind.ANNEAL:
        raise ValueError(f"{phase.kind.name} is not an ANNEAL phase; it has no cure")
    from softae.core.deposition_recipe import anneal_timeout_s

    over = phase.cure_overrides()
    task, why = _resolve(catalog, phase.anneal_task)
    if task is None:
        task_params: dict[str, Any] = {}
        timeout = None
    else:
        task_params = dict(task.params)
        step = task.to_step().with_params(**over)
        timeout = anneal_timeout_s(step.params, step.timeout_s)

    def value(param: str) -> CureValue:
        task_value = task_params.get(param)
        if param in over:
            return CureValue(param, _number(over[param]), RUN, task_value)
        if task is None:
            return CureValue(param, None, UNKNOWN)
        return CureValue(param, _number(task_value), TASK, task_value)

    return EffectiveCure(
        phase=int(index), task=phase.anneal_task, task_resolved=task is not None,
        why_unresolved=why,
        temperature=value(CURE_OVERRIDE_PARAMS["cure_temp_C"]),
        hold=value(CURE_OVERRIDE_PARAMS["hold_s"]),
        ramp=value(CURE_OVERRIDE_PARAMS["ramp_C_per_min"]),
        timeout_s=None if timeout is None else float(timeout),
    )


def anneal_record(run_plan: Any, catalog: Any) -> list[dict[str, Any]] | None:
    """``provenance.json``'s ``anneal`` block: one entry per ANNEAL phase.

    ``None`` when the plan has no ANNEAL phase (or there is no plan), so the
    caller writes no key at all rather than an empty list that would read as
    "checked, and nothing was cured".
    """
    if run_plan is None:
        return None
    entries = [effective_cure(p, catalog, index=i).record()
               for i, p in enumerate(run_plan.phases, start=1)
               if p.kind is PhaseKind.ANNEAL]
    return entries or None


# ── Load-time limits ─────────────────────────────────────────────────────────

class SetpointLimits(NamedTuple):
    """The rig's temperature-setpoint window, and which config said so."""

    min_C: float
    max_C: float
    source: str


_SAFETY_KEYS = ("temp_min_C", "temp_max_C")
_INSTRUMENT_KEYS = ("min_temp", "max_temp")
_DEFAULTS = "the driver's 5–200 °C defaults"


def cure_setpoint_limits() -> SetpointLimits:
    """The setpoint window the heater will enforce, read from config alone.

    ``temp_setpoint_limits(loader.instruments().get("temp_controller", {}))``:
    the driver's own call, over plain config reads, so no instrument session is
    opened. If ``[instruments]`` cannot be read, ``[safety]`` alone is used, and
    if that is silent too, the defaults an empty-config driver applies. Never
    raises; *source* names which of those answered.
    """
    from softae.config import loader
    from softae.drivers.contracts import temp_setpoint_limits

    try:
        safety = dict(loader.safety() or {})
    except Exception:
        safety = {}
    try:
        instrument = dict(loader.instruments().get("temp_controller", {}) or {})
        unreadable = None
    except Exception as exc:
        instrument, unreadable = {}, type(exc).__name__

    low, high = temp_setpoint_limits(instrument, safety)
    named = [name for name, table, keys in (
        ("[safety]", safety, _SAFETY_KEYS),
        ("[instruments.temp_controller]", instrument, _INSTRUMENT_KEYS))
        if any(k in table for k in keys)]
    covered = all(s in safety or i in instrument
                  for s, i in zip(_SAFETY_KEYS, _INSTRUMENT_KEYS))
    if not named:
        source = _DEFAULTS
    else:
        source = " and ".join(named) + (", narrower wins" if len(named) > 1 else "")
        if not covered:
            source += f"; {_DEFAULTS} for the bound neither sets"
    if unreadable is not None:
        source += f"; [instruments] could not be read ({unreadable})"
    return SetpointLimits(float(low), float(high), source)


def cure_limit_problems(run_plan: Any,
                        limits: SetpointLimits | None = None) -> list[str]:
    """One sentence per ANNEAL phase whose ``cure_temp_C`` the heater would refuse.

    Acts only on a typed ``cure_temp_C``: a phase that overrides no temperature
    returns nothing, and the limits are not even read, so no spec without an
    override can be affected. *limits* defaults to :func:`cure_setpoint_limits`.
    """
    if run_plan is None:
        return []
    overridden = [(i, float(p.cure_temp_C))
                  for i, p in enumerate(run_plan.phases, start=1)
                  if p.kind is PhaseKind.ANNEAL and p.cure_temp_C is not None]
    if not overridden:
        return []
    low, high, source = limits if limits is not None else cure_setpoint_limits()
    return [
        f"phase #{i}: cure_temp_C = {temp:g} °C is outside this rig's setpoint "
        f"limits [{low:g}, {high:g}] °C ({source}); the heater would refuse it "
        f"after the board is cast"
        for i, temp in overridden if not low <= temp <= high
    ]
