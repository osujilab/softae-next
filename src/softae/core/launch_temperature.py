"""Ask, at launch, which temperature the measurement holds its wait band around.

The spec's ``temp_setpoint_C`` is a per-campaign constant, but the room is not:
ambient drifts, and a heater-only stage can only cool passively. So the launch
shows the stage reading and the controller's setpoint beside the file's value and
lets the operator choose the one number the measurement is held at (operator,
2026-12-14). Spec: ``docs/SubAgent docs/temp_wait_commanded_band_spec.md`` §6,
amended by §6a.

Four parts, each usable alone:

* :func:`read_stage` — a read-only look at the temperature controller, on the
  manager passed in. Connects that one instrument, reads, disconnects in a
  ``finally``. Writes nothing; never raises. On a real rig it is skipped when
  hardware is not armed or another process holds the rig claim; see its own
  docstring for what that guard cannot see.
* :func:`file_setpoint` / :func:`substitute_measure_temp` — pure. One value
  replaces every non-None ``temp_setpoint_C`` in the baseline and in each phase,
  so projection, Final Check, compile and run all see it. The cure (the anneal
  task or its typed override) lives outside ``conditions`` and is never touched.
* :func:`refusal` — non-finite, outside the config limits, or equal to the cure.
* :func:`resolve` — the prompt, or the no-terminal default, and the pin
  (:data:`PIN_EVENT`) the CLI appends to the run's ``events.jsonl``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

import structlog

logger = structlog.get_logger(__name__)

#: Event type of the pin, appended to the run's ``events.jsonl`` at ``run_started``.
PIN_EVENT = "measurement_temp_pinned"

SOURCE_PROMPT = "prompt"
SOURCE_FLAG = "flag"
SOURCE_FILE = "file"
SOURCE_PIN = "resumed-pin"

#: :class:`StageReading` outcomes.
READ = "read"
UNAVAILABLE = "unavailable"
NOT_READ = "not_read"
SKIPPED_NOT_ARMED = "skipped_not_armed"
SKIPPED_FOREIGN_HOLDER = "skipped_foreign_holder"

INSTRUMENT = "temp_controller"

#: Two setpoints closer than this are the same setpoint: the controller stores 0.1 C.
_SAME_C = 0.05
#: Refused answers before the prompt gives up and declines: a scripted stdin of
#: junk must end, not loop.
MAX_ATTEMPTS = 5


class LaunchTemperatureRefused(Exception):
    """The launch cannot proceed with the measurement temperature it was given.

    ``usage`` separates a bad flag (exit 2) from an unanswered prompt (exit 3).
    """

    def __init__(self, message: str, *, usage: bool) -> None:
        super().__init__(message)
        self.usage = usage


@dataclass(frozen=True)
class StageReading:
    outcome: str
    reading_C: float | None = None
    setpoint_C: float | None = None
    detail: str = ""

    def describe(self) -> str:
        if self.outcome != READ:
            why = f"{self.outcome}: {self.detail}" if self.detail else self.outcome
            return f"stage reading unavailable ({why})"
        return (f"stage reading {_c(self.reading_C)}, controller setpoint "
                f"{_c(self.setpoint_C)}")


@dataclass(frozen=True)
class LaunchTemperature:
    """The value the run measures at, where it came from, and the stage at launch."""

    file_C: float
    value_C: float
    source: str
    stage: StageReading

    def pin(self) -> dict[str, Any]:
        return {"file_value_C": self.file_C, "value_used_C": self.value_C,
                "stage_reading_C": self.stage.reading_C,
                "controller_setpoint_C": self.stage.setpoint_C,
                "stage_read": self.stage.outcome, "source": self.source}


# ── the read ─────────────────────────────────────────────────────────────────

def read_stage(manager: Any, *, out: Callable[[str], Any] | None = None) -> StageReading:
    """The stage reading and the controller setpoint, read-only. Never raises.

    Connects only :data:`INSTRUMENT` on *manager* (never builds a manager), and
    disconnects it in a ``finally`` on every exit, unless it was already
    connected when called — then it is read and left as it was found.

    **What the guard covers, and what it does not.** On a real rig it skips the
    read when hardware is not armed, and when *another* live process holds the
    softae rig claim (``run_lock``). That is all it can see. On the three launch
    routes this process already holds the claim, and a second claimant was
    refused before this point, so there the holder check never fires. A port held
    by anything outside the claim protocol — another program, a session that
    opened the controller without claiming the rig — is invisible to it, and is
    handled only by the read failing soft: the driver's own retries run to their
    deadline (``get_pv``: 10 s, 3 tries), then this returns ``unavailable``. The
    driver's public reads take no timeout, so that wait is not shortened here.
    *out*, when given, is told before a real-rig read starts, so that wait is
    not a silent terminal.
    """
    refused = _real_rig_refusal(manager)
    if refused is not None:
        return refused
    if out is not None and not _simulated(manager):
        out("   reading the stage temperature (read-only; up to ~10 s if the "
            "controller does not answer)...")
    try:
        reading, setpoint = asyncio.run(_read(manager))
    except Exception as exc:
        logger.warning("launch_stage_read_failed", error=str(exc))
        return StageReading(UNAVAILABLE, detail=f"{type(exc).__name__}: {exc}"[:160])
    return StageReading(READ if reading is not None else UNAVAILABLE,
                        reading, setpoint,
                        "" if reading is not None else "reading not finite")


async def _read(manager: Any) -> tuple[float | None, float | None]:
    controller = manager.get(INSTRUMENT)
    owned = not getattr(controller, "is_connected", False)
    try:
        if owned:
            await manager.connect(INSTRUMENT)
        return _finite(controller.get_pv()), _finite(controller.get_sp())
    finally:
        if owned:
            with contextlib.suppress(Exception):
                await manager.disconnect(INSTRUMENT)


def _simulated(manager: Any) -> bool:
    from softae.core.run_lock import rig_is_simulated

    try:
        return bool(rig_is_simulated(manager))
    except Exception:
        return False


def _real_rig_refusal(manager: Any) -> StageReading | None:
    """``head_line``'s guard, spelled for a read. Every probe fails closed."""
    from softae.core.hardware_safety import hardware_is_armed
    from softae.core.run_lock import foreign_run_lock, rig_is_simulated

    try:
        if rig_is_simulated(manager):
            return None
        if not hardware_is_armed():
            return StageReading(SKIPPED_NOT_ARMED, detail="real rig, hardware not armed")
    except Exception as exc:
        return StageReading(SKIPPED_NOT_ARMED, detail=f"arming probe raised: {exc}")
    try:
        holder = foreign_run_lock()
    except Exception as exc:
        return StageReading(SKIPPED_FOREIGN_HOLDER, detail=f"rig-lock probe raised: {exc}")
    if holder is None:
        return None
    return StageReading(SKIPPED_FOREIGN_HOLDER,
                        detail=f"rig held by PID {holder.pid}: {holder.what or 'unnamed run'}")


# ── the spec ─────────────────────────────────────────────────────────────────

def _phases(spec: Any) -> tuple[Any, ...]:
    return tuple(getattr(getattr(spec, "run_plan", None), "phases", ()) or ())


def _all_conditions(spec: Any) -> list[Any]:
    return [c for c in [getattr(spec, "conditions", None), *(p.conditions for p in _phases(spec))]
            if c is not None]


def spec_setpoints(spec: Any) -> list[float]:
    """Every non-None ``temp_setpoint_C`` in the baseline and the phases, in order."""
    return [float(c.temp_setpoint_C) for c in _all_conditions(spec)
            if c.temp_setpoint_C is not None]


def file_setpoint(spec: Any) -> tuple[bool, float | None]:
    """``(agree, value)``: whether the non-None setpoints all agree, and the one value.

    ``(True, None)`` when the spec drives no temperature; ``(False, None)`` when it
    names more than one.
    """
    values = spec_setpoints(spec)
    if not values:
        return True, None
    if any(not _same(v, values[0]) for v in values):
        return False, None
    return True, values[0]


def substitute_measure_temp(spec: Any, value: float) -> Any:
    """*spec* with every non-None ``temp_setpoint_C`` set to *value*. Pure.

    The identity when *value* is already the file's value. Refuses (``ValueError``)
    a spec whose setpoints differ: one number cannot stand for several.
    """
    agree, current = file_setpoint(spec)
    if not agree:
        raise ValueError(f"the spec's temperature setpoints differ ({spec_setpoints(spec)}); "
                         "one measurement temperature cannot replace them")
    if current is None or all(v == float(value) for v in spec_setpoints(spec)):
        return spec

    def _swap(cond: Any) -> Any:
        if cond is None or cond.temp_setpoint_C is None:
            return cond
        return replace(cond, temp_setpoint_C=float(value))

    plan = spec.run_plan
    if plan is not None:
        plan = replace(plan, phases=tuple(
            p if p.conditions is None else replace(p, conditions=_swap(p.conditions))
            for p in plan.phases))
    return replace(spec, conditions=_swap(spec.conditions), run_plan=plan)


def cure_temperatures(spec: Any, catalog: Any = None) -> list[float | None]:
    """One entry per ANNEAL phase: its cure temperature, or ``None`` when nobody says.

    Typed/``anneal_params`` override first, then the catalogued task — the
    emitter's precedence. *catalog* defaults to the bench task catalog, loaded
    softly: an unreadable one makes the cure unknown, never a launch failure.
    """
    from softae.core.run_plan import PhaseKind, _task_cure_temp_C

    phases = [p for p in _phases(spec) if p.kind is PhaseKind.ANNEAL]
    if phases and catalog is None:
        catalog = _catalog_or_none()
    out: list[float | None] = []
    for phase in phases:
        temp = phase.cure_overrides().get("target_temp_C")
        if temp is None:
            temp = _task_cure_temp_C(catalog, phase.anneal_task)
        out.append(_finite(temp))
    return out


def _catalog_or_none() -> Any:
    try:
        from softae.config import loader
        from softae.core.task_catalog import TaskCatalog

        return TaskCatalog.load_toml(loader.tasks_toml_path())
    except Exception:
        return None


# ── validation ───────────────────────────────────────────────────────────────

def setpoint_limits() -> Any:
    """The config's setpoint window (``anneal_override.cure_setpoint_limits``): no instrument."""
    from softae.core.anneal_override import cure_setpoint_limits

    return cure_setpoint_limits()


def refusal(value: Any, *, limits: Any, cure: Iterable[float | None]) -> str | None:
    """Why *value* cannot be the measurement temperature, or ``None``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f"{value!r} is not a number"
    if not math.isfinite(v):
        return f"{value!r} is not a finite temperature"
    if not limits.min_C <= v <= limits.max_C:
        return (f"{v:g} C is outside the rig's setpoint limits "
                f"({limits.min_C:g}-{limits.max_C:g} C, {limits.source})")
    if any(c is not None and _same(v, c) for c in cure):
        return (f"{v:g} C equals the cure temperature: the board would be measured at "
                "the cure, not at a rest temperature")
    return None


# ── the choice ───────────────────────────────────────────────────────────────

def resolve(spec: Any, manager: Any = None, *, flag: float | None = None,
            pinned: float | None = None, ask: bool = False, read: bool = True,
            extra_cure: Iterable[Any] = (), out: Callable[[str], Any] = print,
            ask_fn: Callable[[str], str] | None = None,
            ) -> tuple[Any, LaunchTemperature | None]:
    """``(spec to run, choice)``. ``choice`` is ``None`` when nothing was offered.

    Default precedence: *flag*, then *pinned* (an earlier run's pin), then the
    file. ``ask`` prompts on the terminal with that default; otherwise the default
    is used and printed. ``read=False`` opens nothing (``check``). *extra_cure* is
    any further cure temperature, raw (the hand-cast sheet's report). Raises
    :class:`LaunchTemperatureRefused` for a flag that cannot apply or is refused,
    and for a prompt that is not answered.
    """
    agree, file_C = file_setpoint(spec)
    if file_C is None:
        why = ("its temperature setpoints differ "
               f"({', '.join(f'{v:g}' for v in spec_setpoints(spec))} C)" if not agree
               else "it drives no stage temperature")
        if flag is not None:
            raise LaunchTemperatureRefused(
                f"--measure-temp-c {flag:g} cannot apply: the spec {why}", usage=True)
        out(f"   measurement temperature: not offered — the spec {why}; it runs as written")
        return spec, None

    cure = [*cure_temperatures(spec), *(_finite(c) for c in extra_cure)]
    limits = setpoint_limits()
    if flag is not None and (why := refusal(flag, limits=limits, cure=cure)):
        raise LaunchTemperatureRefused(f"--measure-temp-c refused: {why}", usage=True)
    if flag is None and pinned is not None and (why := refusal(pinned, limits=limits,
                                                                cure=cure)):
        out(f"   note: the earlier run's pinned {pinned:g} C is not used: {why}")
        pinned = None
    default, source = ((float(flag), SOURCE_FLAG) if flag is not None else
                       (float(pinned), SOURCE_PIN) if pinned is not None else
                       (file_C, SOURCE_FILE))

    stage = (read_stage(manager, out=out) if read
             else StageReading(NOT_READ, detail="nothing opened"))
    out("Measurement temperature (the temperature wait is judged around it):")
    out(f"   {stage.describe()}")
    out(f"   file value {file_C:g} C; {_cure_line(cure)}; limits "
        f"{limits.min_C:g}-{limits.max_C:g} C")
    if ask:
        # `input` resolved here, not bound as a default: the head question reads it
        # at call time too, so one patched terminal answers both.
        value, source = _ask(ask_fn or input, out, default, source, limits, cure)
    else:
        value = default
        out(f"   using {value:g} C ({source}; nothing asked)")
    if stage.reading_C is not None and value < stage.reading_C:
        out(f"   note: {value:g} C is below the current reading {stage.reading_C:g} C; the "
            "stage is heater-only and cools passively, so the approach is slow")
    choice = LaunchTemperature(file_C, value, source, stage)
    return substitute_measure_temp(spec, value), choice


def _ask(ask_fn: Callable[[str], str], out: Callable[[str], Any], default: float,
         source: str, limits: Any, cure: list[float | None]) -> tuple[float, str]:
    for _ in range(MAX_ATTEMPTS):
        try:
            answer = ask_fn(f"Measurement temperature in C [{default:g}, {source}]: ").strip()
        except EOFError:
            raise LaunchTemperatureRefused("no answer on the terminal", usage=False) from None
        if not answer:
            return default, source
        why = refusal(answer, limits=limits, cure=cure)
        if why is None:
            return float(answer), SOURCE_PROMPT
        out(f"   refused: {why}")
    raise LaunchTemperatureRefused(f"{MAX_ATTEMPTS} answers refused; not starting",
                                   usage=False)


def _cure_line(cure: list[float | None]) -> str:
    if not cure:
        return "no cure in this spec"
    return "cure " + ", ".join("unknown" if c is None else f"{c:g} C" for c in cure)


# ── the pin ──────────────────────────────────────────────────────────────────

def record_pin(run_dir: Any, choice: LaunchTemperature | None) -> None:
    """Append the pin to *run_dir*'s ``events.jsonl``. Never raises; ``None`` writes nothing.

    No ``seq``: that is the narrator's counter (see ``tools.campaign._record_head_registration``).
    """
    if choice is None:
        return
    from softae.core.campaign_events import events_path

    record = {"ts": datetime.now(tz=timezone.utc).isoformat(), "type": PIN_EVENT,
              **choice.pin()}
    try:
        with open(events_path(run_dir), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:
        print(f"   note: could not record the measurement temperature ({exc})", flush=True)


def pinned_value(run_dir: Any) -> float | None:
    """The value the run in *run_dir* was pinned at, or ``None``. Never raises."""
    from softae.core.campaign_events import read_events

    try:
        events = read_events(run_dir)[0]
    except Exception:
        return None
    pins = [e for e in events if e.get("type") == PIN_EVENT]
    return _finite(pins[-1].get("value_used_C")) if pins else None


def checkpoint_run_id(store: Any, campaign: str) -> str | None:
    """The run id the campaign's checkpoint row names, or ``None``."""
    try:
        row = store.campaign_checkpoint(campaign)
    except Exception:
        return None
    return (row or {}).get("run_id") or None


# ── helpers ──────────────────────────────────────────────────────────────────

def _finite(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < _SAME_C


def _c(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:g} C"
