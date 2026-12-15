"""Recipe-driven deposition — a slot-annotated engine for per-channel casting.

The foundation of the recipe-driven HT deposition path (replacing the role-map
mechanism over time).  A **deposition recipe** is a catalogued deposit *method*
(e.g. ``single_drop_simul``) plus a declaration of its **typed injection slots**
— the param keys that receive per-channel runtime values:

* ``electrode`` → the deposit step's ``x``/``y`` (from PCB geometry per channel);
* ``volumes``   → the per-pump dispense volumes (per-channel formulation);
* ``eis_channel`` → the EIS step's channel (pico routing per channel).

:func:`build_slotted_deposition_workflow` iterates the selected channels and
injects each slot's value, producing the per-channel Workflow — the same shape
the HT tab's ``_generate_workflow`` builds by hand, but driven by a recipe's
declared slots rather than a fixed role vocabulary.

Scope: electrode + per-channel volumes + optional EIS.  Piezo events and
liquid-handling correction remain in the legacy path until this engine is
hardware-validated and the HT tab cuts over.
"""

from __future__ import annotations

import difflib
import math
import numbers
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

import structlog

from softae.config.loader import pico_for_channel
from softae.core.deposition_steps import (
    DEFAULT_DISP_RATE_UL_MIN,
    DEFAULT_FLUSH_RATE_UL_MIN,
    DEFAULT_FLUSH_VOL_UL,
    deposition_positions,
)
from softae.core.dropcast_plan import build_dropcast_plan
from softae.core.geometry import electrode_xy_for_channel
from softae.core.liquid_handling import DeadVolumeCorrection
from softae.core.run_plan import PhaseKind, PhaseScope, RunPhase, RunPlan
from softae.core.task_catalog import Task, TaskCatalog
from softae.workflows.workflow_model import Workflow, WorkflowStep

if TYPE_CHECKING:  # annotation-only, mirroring `run_plan`'s own import of it
    from softae.core.phase_setpoints import PhaseSetpoints

logger = structlog.get_logger(__name__)


class PlanCompileError(ValueError):
    """A recipe or run plan names a task the catalog does not hold.

    A refusal rather than a skip, because every skip this replaced was silent
    at the bench: a typo'd or un-catalogued flush task dropped the flush from
    the compiled workflow and the rig cast through unflushed lines with nothing
    in the log to say so.

    A ``ValueError`` rather than the :mod:`softae.errors` family: this is a
    compile-time refusal of a name, and ``ValidationError_`` descends from
    ``WorkflowError``, which the executor catches to classify *step* failures —
    a different stage of a run's life and a misleading association here.
    """


def _require_task(catalog: TaskCatalog, name: str, *, phase: str) -> Task:
    """The catalogued task *name*, or refuse naming *phase* and the near misses.

    Reached only once a name has been declared: a plan that names no task for a
    role is asking for nothing, which stays a legitimate no-op. The distinction
    is the whole point — "nothing was asked for" and "what was asked for does
    not exist" had the same outcome before, and only one of them is correct.
    """
    if name in catalog:
        return catalog.get(name)
    near = difflib.get_close_matches(name, catalog.list_names(), n=3)
    hint = (f"nearest names: {', '.join(near)}" if near
            else f"the catalog holds {len(catalog)} task(s)")
    raise PlanCompileError(
        f"the plan names task '{name}' for the {phase}, and the task catalog "
        f"does not hold it — refusing to compile a workflow that would run "
        f"without that step ({hint})"
    )


#: Slack added on top of an anneal's hold time to cover the ramp to target, the
#: ``wait(within=tolerance)`` settle, and the setpoint restore on the way out.
ANNEAL_RAMP_ALLOWANCE_S = 900.0
#: Proportional margin on the hold itself (slow ramps stretch long holds).
ANNEAL_TIMEOUT_MARGIN = 1.25


def anneal_timeout_s(params: dict[str, Any], declared: float | None) -> float | None:
    """Ceiling for an anneal step, derived from the hold it was actually asked for.

    A catalogued anneal task carries a hand-set ``timeout_s`` (600 s for the
    built-in 5-minute anneal), but a campaign may override ``hold_time_s`` via
    :attr:`RunPlan.anneal_params` **without touching that constant**. Soft-material
    anneals run for hours, so the declared ceiling silently becomes far shorter
    than the hold — the executor would abort the step partway through.

    That failure is especially insidious now that campaigns run with graceful
    recovery enabled: the aborted anneal is absorbed as a channel replay/skip and
    the campaign continues, so the samples are *wrongly annealed* rather than
    obviously missing. Deriving the ceiling from the parameters removes the
    chance for the two to disagree.

    Returns the larger of the declared ceiling and the derived floor, so an
    explicitly generous task timeout is never reduced.

    The floor also carries the driver's **approach ceiling**
    (:func:`anneal_approach_allowance_s`). The driver now bounds its own approach and
    refuses with a ``SafetyError`` when it runs out; a step ceiling shorter than that
    would fire first, as a ``StepTimeoutError``, which is *recoverable*, so the
    channel would be replayed and re-annealed while the cancelled call's thread was
    still waiting on the heater.
    """
    try:
        hold = float(params.get("hold_time_s") or 0.0)
    except (TypeError, ValueError):
        return declared
    if hold <= 0:
        return declared
    floor = (hold * ANNEAL_TIMEOUT_MARGIN + ANNEAL_RAMP_ALLOWANCE_S
             + anneal_approach_allowance_s(params))
    return max(float(declared or 0.0), floor)


def anneal_approach_allowance_s(params: dict[str, Any]) -> float:
    """The longest approach wait the anneal driver may make for these params.

    The larger of ``approach_timeout_s`` and ``descent_timeout_s``, each the
    declared value or the driver's default. Both, not the one the run will use:
    which applies is read from PV when the anneal starts, and nothing at compile
    time knows that PV. An unparseable value counts as its default — never as zero,
    which would shrink the ceiling below the wait it exists to cover.
    """
    from softae.drivers.async_temp_controller import (
        ANNEAL_APPROACH_TIMEOUT_S,
        ANNEAL_DESCENT_TIMEOUT_S,
    )

    ceilings = []
    for key, default in (("approach_timeout_s", ANNEAL_APPROACH_TIMEOUT_S),
                         ("descent_timeout_s", ANNEAL_DESCENT_TIMEOUT_S)):
        try:
            value = float(params.get(key, default))
        except (TypeError, ValueError):
            value = default
        ceilings.append(value if value >= 0 else default)
    return max(ceilings)


def warn_if_resting_at_the_cure_temperature(
    rp: RunPhase, step: WorkflowStep, channel: int | None,
) -> None:
    """Warn when an ANNEAL phase's ``conditions`` restores the *cure* temperature.

    ``conditions`` on an ANNEAL phase is the temperature the chamber returns to
    when the hold ends, not a second spelling of the cure:
    :meth:`~softae.drivers.async_temp_controller.AsyncTempController.anneal`
    reads the standing setpoint *after* the conditions block has written it and
    writes it back in a ``finally``. Equality is therefore the one combination
    that is certainly a mis-read of the field — it commands a pre-ramp to the
    cure temperature and then "restores" to it, so the chamber stays hot and a
    following phase with no conditions of its own reads a hot film.

    **A warning, not a refusal** (operator ruling D2 in
    ``docs/SubAgent docs/anneal_phase_duration.md``): a merely redundant plan is
    still a runnable plan, and refusing would break every plan that names the
    cure environment twice on purpose. Saying nothing is how the silent case
    stays silent.
    """
    if rp.conditions is None or rp.conditions.temp_setpoint_C is None:
        return
    try:
        cure = float(step.params["target_temp_C"])
        rest = float(rp.conditions.temp_setpoint_C)
    except (KeyError, TypeError, ValueError):
        return
    if cure != rest:
        return
    logger.warning(
        "anneal_rests_at_cure_temperature",
        temp_C=cure, task=rp.anneal_task,
        channel=channel if channel is not None else "all",
        detail=(f"the chamber will rest at {cure:g} °C when the hold ends — the "
                f"cure temperature itself, because this phase's conditions are "
                f"the restore target — so the following phase reads a hot film"),
    )


@dataclass
class DepositionSlots:
    """Names the deposit method's param keys that receive per-channel injection."""

    electrode_x: str = "x"
    electrode_y: str = "y"
    volumes: str = "vols"       # a list param (per-pump)
    eis_channel: str = "chan"   # on the EIS step


def build_slotted_deposition_workflow(
    deposit_task: Task,
    channels: Sequence[int],
    formulation_by_channel: dict[int, Sequence[float]],
    *,
    pcb: dict,
    origin_xy: tuple[float, float] | None = None,
    slots: DepositionSlots | None = None,
    measure_eis: bool = True,
    startup_task: Task | None = None,
    final_flush_task: Task | None = None,
    name: str = "deposition",
) -> Workflow:
    """Build a per-channel deposition Workflow by injecting slot values.

    Parameters
    ----------
    deposit_task : Task
        The catalogued deposit **method** (its fixed params supply everything the
        slots don't override).
    channels : sequence of int
        1-based electrodes to deposit on, in order (one sample per channel).
    formulation_by_channel : dict
        ``{channel: [per-pump volumes]}`` — the injected ``volumes`` slot value.
    pcb, origin_xy :
        PCB layout and the electrode-1 origin (defaults to the calibrated
        ``dep1`` position) used to resolve each channel's electrode ``(x, y)``.
    slots :
        Which param keys receive injection (see :class:`DepositionSlots`).
    measure_eis :
        Append a per-channel EIS step (routed to the correct pico).
    startup_task, final_flush_task :
        Optional catalogued setup/teardown methods; literals used when omitted.
    """
    slots = slots or DepositionSlots()
    channels = list(channels)
    if origin_xy is None:
        origin_xy = deposition_positions().origin

    setup: list[WorkflowStep] = []
    if startup_task is not None:
        setup.append(startup_task.to_step("startup_flush"))

    electrode_xy: dict[str, list[float]] = {}
    for ch in channels:
        ex, ey = electrode_xy_for_channel(pcb, ch, origin_x=origin_xy[0], origin_y=origin_xy[1])
        electrode_xy[str(ch)] = [ex, ey]
        vols = list(formulation_by_channel.get(ch, []))
        step = deposit_task.to_step(f"deposit_ch{ch}").with_params(**{
            slots.electrode_x: ex,
            slots.electrode_y: ey,
            slots.volumes: vols,
        }).with_tags(slot="electrode+volumes", channel=str(ch))
        setup.append(step)

        if measure_eis:
            setup.append(
                WorkflowStep(
                    name=f"measure_eis_ch{ch}",
                    instrument=pico_for_channel(ch),
                    method="sendscript_getdata",
                    params={slots.eis_channel: ch},
                    timeout_s=600,
                    retry=1,
                    tags={"slot": "eis_channel", "channel": str(ch)},
                )
            )

    teardown: list[WorkflowStep] = []
    if final_flush_task is not None:
        teardown.append(final_flush_task.to_step("final_flush"))

    logger.info("slotted_deposition_built", channels=channels, measure_eis=measure_eis)
    return Workflow(
        name=name,
        description=f"Recipe-driven deposition on channels {','.join(map(str, channels))}",
        setup=setup,
        teardown=teardown,
        iterations=1,
        metadata={"source": "deposition_recipe", "channels": list(channels),
                  "electrode_xy": electrode_xy},
    )


# ── Deposition recipes — one engine, many per-channel phase sequences ─────────
#
# A *deposition recipe* is the unit the HT/AE deposition engine runs: an ordered
# list of per-channel **phases** (each a catalogued method + how it receives the
# per-channel runtime values), plus the campaign-level startup/teardown flushes.
# ``single_drop`` is one phase; ``two_phase`` adds a precondition-flush phase.
# The engine (:func:`build_recipe_deposition_workflow`) is recipe-agnostic — the
# recipe declares the structure, the engine injects the values.
#
# Code-defined for now (hybrid: TOML authoring is a planned follow-up); see
# ``docs/TWO_PHASE_CUTOVER.md``.


@dataclass(frozen=True)
class DepositionPhase:
    """One per-channel step in a deposition recipe.

    ``rate`` selects how the pump rate is set for this phase:
    ``"flat_dispense"`` (the scalar dispense rate on every pump),
    ``"split_dispense"`` / ``"split_flush"`` (per-pump rates split proportionally
    to volume from the total dispense / flush rate — see
    :func:`softae.core.dropcast_plan.split_rate`), or ``"none"``.
    """

    key: str                                 # semantic: "deposit" | "precondition"
    method: str                              # catalogued task / driver method name
    name_prefix: str                         # step name → f"{prefix}_ch{ch}"
    inject_electrode: bool = False           # inject x/y from PCB geometry
    inject_volumes_as: str | None = None     # param that receives per-pump volumes
    rate: str = "none"                       # none|flat_dispense|split_dispense|split_flush
    rate_param: str | None = None            # param that receives the rate(s)
    pass_flush_factor: bool = False          # inject flush_factor
    pass_precondition_timing: bool = False   # inject preload_wait_scale + wick_dwell_s
    derive_settle: bool = False              # set elution_wait_s from the plan
    zero_deadvols: bool = False              # deadvols = [0]*n (correction already folded in)
    is_deposit: bool = False                 # the electrode-deposit phase (EIS follows it)


@dataclass(frozen=True)
class DepositionRecipe:
    """An ordered per-channel phase sequence plus startup/teardown flushes."""

    name: str
    label: str
    phases: tuple[DepositionPhase, ...]
    startup_method: str = "startup_flush_full"
    final_method: str = "final_flush"
    description: str = ""

    def method_deps(self) -> list[str]:
        """Catalogued methods this recipe runs (for maturity roll-up), sorted."""
        deps = {self.startup_method, self.final_method}
        deps.update(p.method for p in self.phases)
        return sorted(deps)

    def deposit_phase(self) -> DepositionPhase | None:
        return next((p for p in self.phases if p.is_deposit), None)


@dataclass(frozen=True)
class PiezoPlan:
    """Optional piezo actuation around elution events.

    When :attr:`enabled`, the engine applies an optional setup event-profile step
    and returns the piezo to standby in teardown.  :attr:`elution_scope` selects
    *which* events the piezo channel is enabled around:

    * ``"deposit"`` (default): only each channel's deposit phase — the piezo is
      enabled before the deposit and disabled after it (and after that channel's
      EIS).  Step names ``piezo_on_ch{n}`` / ``piezo_off_ch{n}``.
    * ``"all_elution"``: **every** elution event — the startup flush, each
      channel's precondition and deposit phases, and the final flush — is
      individually bracketed with the piezo on/off (off before the non-elution
      EIS/measurement).  Step names ``piezo_on_{step}`` / ``piezo_off_{step}``.

    The step methods come from the named catalog tasks.  While :attr:`enabled`,
    a name the catalog cannot resolve raises :class:`PlanCompileError` — an
    enabled piezo that quietly actuates nothing is the failure this plan exists
    to avoid.  Disabled, no name is resolved at all.  A cross-cutting option
    (both ``single_drop`` and ``two_phase`` support it), driven by ``[piezo]``
    config in the HT tab.
    """

    enabled: bool = False
    on_task: str = "piezo_channel_a_on"
    off_task: str = "piezo_channel_a_off"
    standby_task: str = "piezo_standby"
    event_task: str | None = None          # setup event-profile step (None = skip)
    event_params: dict[str, Any] | None = None
    elution_scope: str = "deposit"         # "deposit" | "all_elution"


_SINGLE_DROP = DepositionRecipe(
    name="single_drop",
    label="Single-drop",
    description="One simultaneous drop-cast per channel at a flat dispense rate.",
    phases=(
        DepositionPhase(
            key="deposit", method="single_drop_simul", name_prefix="deposit",
            inject_electrode=True, inject_volumes_as="vols",
            rate="flat_dispense", rate_param="disp_rate",
            zero_deadvols=True, is_deposit=True,
        ),
    ),
)

_TWO_PHASE = DepositionRecipe(
    name="two_phase",
    label="Two-phase (precondition + cast)",
    description=(
        "Per channel: precondition flush (preload the next formulation) then a "
        "drop-cast, with per-pump rates split so all components extrude for the "
        "same duration."
    ),
    phases=(
        DepositionPhase(
            key="precondition", method="precondition_flush", name_prefix="precondition",
            inject_volumes_as="vol_list", rate="split_flush", rate_param="rate_list",
            pass_flush_factor=True, pass_precondition_timing=True,
        ),
        DepositionPhase(
            key="deposit", method="single_drop_simul", name_prefix="deposit",
            inject_electrode=True, inject_volumes_as="vols",
            rate="split_dispense", rate_param="disp_rates",
            derive_settle=True, zero_deadvols=True, is_deposit=True,
        ),
    ),
)

#: Built-in deposition recipes, keyed by name.
BUILTIN_DEPOSITION_RECIPES: dict[str, DepositionRecipe] = {
    r.name: r for r in (_SINGLE_DROP, _TWO_PHASE)
}


def deposition_recipe_names() -> list[str]:
    """Names of the available deposition recipes (built-ins for now)."""
    return list(BUILTIN_DEPOSITION_RECIPES.keys())


def get_deposition_recipe(name: str) -> DepositionRecipe:
    """Look up a deposition recipe by name (raises ``KeyError`` if unknown)."""
    return BUILTIN_DEPOSITION_RECIPES[name]


# ── The single marshalling contract (P2.1) ───────────────────────────────────

#: Precondition flush timing defaults — ``precondition_flush``'s own, so a
#: settings object or engine call that does not state them casts as before.
DEFAULT_PRELOAD_WAIT_SCALE = 1.0
DEFAULT_PRECONDITION_WICK_DWELL_S = 5.0
PRECONDITION_TIMING_KEYS = ("preload_wait_scale", "precondition_wick_dwell_s")


def check_precondition_timing(name: str, value: Any) -> float:
    """*value* as a float, or refuse it naming *name*.

    The one check every entry point of the two precondition timings calls. A
    negative or NaN dwell sleeps zero and an infinite one sleeps forever, so both
    are refused rather than run; ``bool`` is an int to Python, not a timing.
    """
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


def precondition_dwell_s(params: dict[str, Any]) -> float:
    """Seconds ``precondition_flush`` will sleep for *params*, time_scale applied.

    Both wicks, the plug dwells and settle when a plug is pushed, and the scaled
    post-preload wait — the compiler must judge a step before any driver runs, and
    the Final Check estimate prices the same sleep. The wait is the driver's own
    :func:`~softae.drivers.async_liquid_handler.preload_wait_s`; unstated params
    take the driver's defaults, read from its signature so the two cannot drift.
    """
    import inspect

    from softae.drivers.async_liquid_handler import AsyncLiquidHandler, preload_wait_s

    sig = inspect.signature(AsyncLiquidHandler.precondition_flush)
    p = {k: v.default for k, v in sig.parameters.items()
         if v.default is not inspect.Parameter.empty}
    p.update(params)
    plug_ids = list(p["plug_ids"] or [])
    plug = (len(plug_ids) * float(p["plug_dwell_s"]) + float(p["plug_settle_s"])
            if plug_ids else 0.0)
    rates = list(p["rate_list"] or [])
    total_r = sum(rates) if rates else float(p["rate_total"] or 0.0)
    preload_uL = sum(float(v) for v in p["vol_list"] or []) * float(p["flush_factor"])
    wait = preload_wait_s(preload_uL, total_r, p["preload_wait_scale"])
    return float(p["time_scale"]) * (2 * float(p["wick_dwell_s"]) + plug + wait)


def _refuse_precondition_over_timeout(step: WorkflowStep) -> None:
    """Refuse a precondition step whose own dwell cannot finish inside its timeout."""
    if step.timeout_s is None:
        return
    dwell = precondition_dwell_s(step.params)
    if dwell >= float(step.timeout_s):
        raise PlanCompileError(
            f"step '{step.name}': precondition dwell {dwell:.0f} s is not below its "
            f"{float(step.timeout_s):g} s step timeout (preload_wait_scale="
            f"{step.params.get('preload_wait_scale')}, wick_dwell_s="
            f"{step.params.get('wick_dwell_s')}); lower them or raise timeout_s")

@dataclass(frozen=True)
class DepositionSettings:
    """Everything the engine needs that is **not** per-run data.

    One engine has always sat under the HT tab, the autonomous campaign, and the
    Process Studio preview — but each marshalled its kwargs independently, and
    the three had already drifted: the campaign path silently dropped
    ``deposit_method`` and ``piezo`` (so an unattended run ignored the
    deposit-method selection and never actuated the piezo), HT could not scale
    dwells, and the two read ``settle_factor`` from different sources. This type
    is the shared contract that makes such a divergence impossible to express:
    every surface builds one of these, and
    :func:`build_deposition_workflow` is the only caller of
    :func:`build_recipe_deposition_workflow`.

    Per-run data — channels, formulation, catalog, EIS steps, workflow name —
    stays an explicit argument, because it changes every trial while these
    settings hold for a whole run.
    """

    pump_ids: tuple[int, ...] = (0, 1, 2)
    dispense_rate: float = DEFAULT_DISP_RATE_UL_MIN
    flush_rate: float = DEFAULT_FLUSH_RATE_UL_MIN
    flush_factor: float = 3.0
    settle_factor: float = 2.0
    settle_base_s: float = 0.0
    #: Precondition flush timings (``[dropcast]``). The defaults are the driver's
    #: own, so a settings object built without them casts as before they existed.
    #: In-well time (``settle_*``) and the deposit's own wick are separate.
    preload_wait_scale: float = DEFAULT_PRELOAD_WAIT_SCALE
    precondition_wick_dwell_s: float = DEFAULT_PRECONDITION_WICK_DWELL_S
    #: Per-pump start flush; empty → the engine's own default.
    start_flush_uL: tuple[float, ...] = ()
    #: Overrides the deposit phase's method (the HT deposit-method selector).
    deposit_method: str | None = None
    piezo: PiezoPlan | None = None
    pcb: dict[str, Any] = field(default_factory=dict)
    origin_xy: tuple[float, float] | None = None
    slots: DepositionSlots | None = None
    #: Scales driver dwells (``0.0`` for instant mock runs). ``None`` → real time.
    time_scale: float | None = None
    run_plan: RunPlan | None = None
    #: Dead-volume correction applied at the hardware boundary (P2.2). ``None``
    #: or a disabled instance → volumes pass through untouched, which is the
    #: live default. Formulations reaching the marshaller are always *desired
    #: delivered* volumes; this is the one place they become *commanded* ones.
    correction: "DeadVolumeCorrection | None" = None

    def __post_init__(self) -> None:
        for key in PRECONDITION_TIMING_KEYS:
            check_precondition_timing(key, getattr(self, key))

    @classmethod
    def from_config(
        cls,
        pcb: dict[str, Any] | None = None,
        *,
        pump_ids: Sequence[int] = (0, 1, 2),
        **overrides: Any,
    ) -> "DepositionSettings":
        """Build settings from the ``[dropcast]`` config section.

        The documented default source, shared by the Process Studio preview and
        any surface that wants "what the rig is configured to do" without
        threading widgets through. *overrides* wins over config, so a caller can
        take the configured baseline and adjust a field or two.
        """
        from softae.config.loader import dropcast_config

        dc = dropcast_config()
        base: dict[str, Any] = {
            "pump_ids": tuple(int(p) for p in pump_ids),
            "dispense_rate": float(dc["dispense_rate_uL_min"]),
            "flush_rate": float(dc["line_flush_rate_uL_min"]),
            "flush_factor": float(dc["flush_factor"]),
            "settle_factor": float(dc["settle_factor"]),
            "settle_base_s": float(dc.get("settle_base_s", 0.0)),
            "start_flush_uL": tuple(float(v) for v in dc["start_flush_uL"]),
            "pcb": pcb or {},
        }
        for key in PRECONDITION_TIMING_KEYS:
            base[key] = check_precondition_timing(f"[dropcast] {key}", dc[key])
        base.update(overrides)
        return cls(**base)


def build_deposition_workflow(
    recipe: DepositionRecipe,
    channels: Sequence[int],
    formulation_by_channel: dict[int, Sequence[float]],
    *,
    settings: DepositionSettings,
    catalog: TaskCatalog,
    eis_step_by_channel: dict[int, WorkflowStep] | None = None,
    baseline: "PhaseSetpoints | None" = None,
    name: str = "deposition",
) -> Workflow:
    """Build a deposition Workflow from a :class:`DepositionSettings`.

    The **sole** marshaller onto :func:`build_recipe_deposition_workflow`. Kept
    as a thin wrapper rather than folded into the engine so that the engine's
    explicit-kwarg signature — which the recipe tests exercise directly — stays
    untouched; this adds a contract without disturbing the machinery under it.

    ``formulation_by_channel`` arrives as *desired delivered* volumes. This is
    the hardware boundary, so it is also the one place dead-volume correction is
    applied (P2.2) — see :class:`DeadVolumeCorrection` for why the conversion
    belongs this late rather than inside the solver.

    ``baseline`` is the campaign-level ``[conditions]`` floor (T11.28). It rides
    as its own keyword rather than inside :class:`DepositionSettings` because it
    belongs to the *campaign*, not to a cast: the HT tab has no baseline and the
    settings object is shared with it.
    """
    if settings.correction is not None and settings.correction.enabled:
        formulation_by_channel = dict(
            settings.correction.apply_by_channel(formulation_by_channel, channels)
        )
    return build_recipe_deposition_workflow(
        recipe,
        channels,
        formulation_by_channel,
        catalog=catalog,
        pump_ids=list(settings.pump_ids),
        dispense_rate=settings.dispense_rate,
        flush_rate=settings.flush_rate,
        flush_factor=settings.flush_factor,
        settle_factor=settings.settle_factor,
        settle_base_s=settings.settle_base_s,
        preload_wait_scale=settings.preload_wait_scale,
        precondition_wick_dwell_s=settings.precondition_wick_dwell_s,
        start_flush_uL=list(settings.start_flush_uL) or None,
        deposit_method=settings.deposit_method,
        eis_step_by_channel=eis_step_by_channel,
        baseline=baseline,
        piezo=settings.piezo,
        pcb=settings.pcb,
        origin_xy=settings.origin_xy,
        slots=settings.slots,
        time_scale=settings.time_scale,
        run_plan=settings.run_plan,
        name=name,
    )


def build_recipe_deposition_workflow(
    recipe: DepositionRecipe,
    channels: Sequence[int],
    formulation_by_channel: dict[int, Sequence[float]],
    *,
    catalog: TaskCatalog,
    pump_ids: Sequence[int],
    dispense_rate: float,
    flush_rate: float,
    flush_factor: float,
    settle_factor: float,
    settle_base_s: float = 0.0,
    preload_wait_scale: float = DEFAULT_PRELOAD_WAIT_SCALE,
    precondition_wick_dwell_s: float = DEFAULT_PRECONDITION_WICK_DWELL_S,
    start_flush_uL: Sequence[float] | None = None,
    deposit_method: str | None = None,
    eis_step_by_channel: dict[int, WorkflowStep] | None = None,
    baseline: "PhaseSetpoints | None" = None,
    piezo: PiezoPlan | None = None,
    pcb: dict,
    origin_xy: tuple[float, float] | None = None,
    slots: DepositionSlots | None = None,
    time_scale: float | None = None,
    run_plan: RunPlan | None = None,
    name: str = "deposition",
) -> Workflow:
    """Build a per-channel deposition Workflow from a :class:`DepositionRecipe`.

    The single engine behind both the single-drop and two-phase HT paths: it
    emits the campaign startup flush, then the ordered phases of a
    :class:`~softae.core.run_plan.RunPlan`, then the teardown flush.  Per-pump
    rate splits and the settle wait come from
    :func:`softae.core.dropcast_plan.build_dropcast_plan` (the single split impl).

    ``run_plan`` controls the phase ordering.  When omitted it defaults to
    :meth:`RunPlan.pointwise` with measurement enabled iff ``eis_step_by_channel``
    is given — reproducing the legacy layout (startup flush → per channel
    [precondition + deposit + EIS] → teardown).  A **per-batch** plan
    (:meth:`RunPlan.batch`) instead casts every channel, then anneals the whole
    plate once, then measures every channel — "formulate-all → anneal-all →
    measure-all".  An inserted ANNEAL phase runs the plan's catalogued anneal task
    on the temperature controller.

    A phase carrying ``conditions`` has its commanded temperature/humidity
    established at the phase boundary, **once per change**: the chamber holds its
    last setpoint, so a phase repeating the standing condition emits nothing. The
    steps are tagged ``phase="conditions"`` with the condition's ``name``.

    ``baseline`` is the campaign-level floor (T11.28): its setpoints are
    **commanded at the very top of ``setup``**, ahead of the piezo event step and
    the startup flush, and **waited for by nothing** — the ask is that the axes be
    driven while the pumps run, not that casting be gated. It also seeds the
    standing-condition tracker, so a first phase whose ``conditions`` equal the
    baseline emits nothing and one that differs emits its own full
    ``establish_steps``, waits included. **A floor, not a policy**: the first
    phase that speaks overrides it and it never returns. ``None`` leaves every
    existing caller's workflow byte-identical.

    **Every task this names must be in the catalog.**  A name the catalog cannot
    resolve raises :class:`PlanCompileError` rather than dropping the step (see
    :func:`_require_task`); a role for which the recipe or plan names *no* task
    stays a no-op.

    ``deposit_method`` overrides the deposit phase's method (the HT deposit-method
    selector).  ``eis_step_by_channel`` omitted (and no MEASURE phase) → no EIS
    (formulate-only).  ``time_scale`` (when given) is injected into every
    ``liquid_handler`` step so the driver scales its dwells — the autonomous path
    passes ``0.0`` for instant mock runs; the HT path leaves it ``None``.

    ``preload_wait_scale`` / ``precondition_wick_dwell_s`` are injected into a
    phase marked ``pass_precondition_timing`` (as ``preload_wait_scale`` /
    ``wick_dwell_s``), always: the defaults equal the driver's own, so the step
    states the timing it casts with rather than leaving it to the catalog.
    """
    slots = slots or DepositionSlots()
    channels = list(channels)
    ids = [int(p) for p in pump_ids]
    if run_plan is None:
        run_plan = RunPlan.pointwise(measure=eis_step_by_channel is not None)
    if origin_xy is None:
        origin_xy = deposition_positions().origin

    setup: list[WorkflowStep] = []

    # FIRST, ahead of the piezo event step and the startup flush. Both
    # observations behind T11.28 are about the stretch before the first phase
    # speaks: the pumps run, the chamber drifts, and after a `safe_park` it
    # drifts from 10 °C and a zeroed humidity setpoint.
    if baseline is not None:
        setup.extend(baseline.command_steps("baseline"))

    piezo_on = piezo is not None and piezo.enabled
    piezo_all = piezo is not None and piezo.enabled and piezo.elution_scope == "all_elution"

    def _wrap_elution(step: WorkflowStep, ch: int | None) -> list[WorkflowStep]:
        """Bracket an elution step with piezo on/off in ``all_elution`` scope.

        In any other scope this is a passthrough (``[step]``), so the deposit-only
        behaviour is unchanged. The on/off steps borrow the elution step's name so
        every wrapped event gets a unique, traceable pair.
        """
        if not piezo_all:
            return [step]
        assert piezo is not None  # piezo_all implies an enabled plan
        tags = {"phase": "piezo"}
        if ch is not None:
            tags["channel"] = str(ch)
        out: list[WorkflowStep] = []
        if piezo.on_task:
            out.append(_require_task(
                catalog, piezo.on_task, phase=f"piezo-on before '{step.name}'",
            ).to_step(f"piezo_on_{step.name}").with_tags(**tags))
        out.append(step)
        if piezo.off_task:
            out.append(_require_task(
                catalog, piezo.off_task, phase=f"piezo-off after '{step.name}'",
            ).to_step(f"piezo_off_{step.name}").with_tags(**tags))
        return out

    # Optional one-shot event-profile step FIRST, so the sweep profile is set
    # before any piezo actuation (including the startup flush in all-elution mode).
    if piezo is not None and piezo.enabled and piezo.event_task:
        ev = _require_task(catalog, piezo.event_task,
                           phase="piezo event profile").to_step("piezo_event")
        if piezo.event_params:
            ev = ev.with_params(**piezo.event_params)
        setup.append(ev)

    # Campaign-start general flush: per-pump start volumes at the (broadcast) line rate.
    if recipe.startup_method:
        startup_task = _require_task(catalog, recipe.startup_method,
                                     phase="campaign-start flush")
        start_vols = (
            list(start_flush_uL) if start_flush_uL is not None
            else [DEFAULT_FLUSH_VOL_UL] * len(ids)
        )
        start_vols = (start_vols + [0.0] * len(ids))[: len(ids)]
        startup_params: dict = {
            "ids": list(ids), "disp_vols": start_vols, "disp_rate": float(flush_rate),
        }
        if time_scale is not None and startup_task.instrument == "liquid_handler":
            startup_params["time_scale"] = float(time_scale)
        startup_step = startup_task.to_step("startup_flush").with_params(**startup_params)
        setup.extend(_wrap_elution(startup_step, None))

    # Per-channel context (volumes, rate plan, electrode xy) computed once.
    electrode_xy: dict[str, list[float]] = {}
    ch_ctx: dict[int, tuple[list[float], Any, float, float]] = {}
    for ch in channels:
        volumes = [float(v) for v in formulation_by_channel.get(ch, [])]
        plan = build_dropcast_plan(
            volumes, dispense_rate_total=dispense_rate, flush_rate_total=flush_rate,
            flush_factor=flush_factor, settle_factor=settle_factor,
            settle_base_s=settle_base_s,
        )
        ex, ey = electrode_xy_for_channel(pcb, ch, origin_x=origin_xy[0], origin_y=origin_xy[1])
        electrode_xy[str(ch)] = [ex, ey]
        ch_ctx[ch] = (volumes, plan, ex, ey)

    def _formulate_steps(ch: int) -> list[WorkflowStep]:
        """Recipe precondition/deposit steps for one channel (piezo-on before deposit)."""
        volumes, plan, ex, ey = ch_ctx[ch]
        steps: list[WorkflowStep] = []
        for phase in recipe.phases:
            # Deposit-scope piezo: enable just before the deposit phase.  All-elution
            # scope instead brackets every phase individually (via _wrap_elution below).
            if (phase.is_deposit and not piezo_all and piezo is not None
                    and piezo.enabled and piezo.on_task):
                steps.append(_require_task(
                    catalog, piezo.on_task,
                    phase=f"piezo-on before the deposit on channel {ch}",
                ).to_step(f"piezo_on_ch{ch}").with_tags(
                    channel=str(ch), phase="piezo"))
            override = deposit_method if phase.is_deposit else None
            method = override or phase.method
            params: dict = {}
            if phase.inject_electrode:
                params[slots.electrode_x] = ex
                params[slots.electrode_y] = ey
            if phase.inject_volumes_as is not None:
                params[phase.inject_volumes_as] = list(volumes)
                params["ids"] = list(ids)
            if phase.rate == "flat_dispense":
                params[phase.rate_param] = float(dispense_rate)
            elif phase.rate == "split_dispense":
                params[phase.rate_param] = list(plan.deposition.rates_uL_min)
            elif phase.rate == "split_flush":
                params[phase.rate_param] = list(plan.flush_rates_uL_min)
            if phase.pass_flush_factor:
                params["flush_factor"] = float(flush_factor)
            if phase.pass_precondition_timing:
                # One wick parameter on the driver, so both wick visits of the
                # precondition flush take this dwell; the deposit's wick does not.
                params["preload_wait_scale"] = float(preload_wait_scale)
                params["wick_dwell_s"] = float(precondition_wick_dwell_s)
            if phase.derive_settle:
                params["elution_wait_s"] = float(plan.settle_wait_s)
            if phase.zero_deadvols:
                params["deadvols"] = [0.0] * len(ids)
            role = (f"deposit-method override on channel {ch}" if override
                    else f"{phase.key} phase on channel {ch}")
            task = _require_task(catalog, method, phase=role)
            if time_scale is not None and task.instrument == "liquid_handler":
                params["time_scale"] = float(time_scale)
            phase_step = task.to_step(f"{phase.name_prefix}_ch{ch}").with_params(
                **params).with_tags(channel=str(ch), phase=phase.key)
            if phase.pass_precondition_timing:
                _refuse_precondition_over_timeout(phase_step)
            # In all-elution scope each phase (precondition, deposit) is bracketed
            # with the piezo; otherwise this is a plain append.
            steps.extend(_wrap_elution(phase_step, ch))
        return steps

    def _measure_steps(ch: int) -> list[WorkflowStep]:
        """The per-channel EIS step, if one was supplied for this channel.

        Tagged as a **purge window**: an EIS sweep is a single opaque blocking
        read with no interior yield point, so unlike an anneal it cannot offer
        repeated opportunities through a poll loop — the only way to use its dead
        time is to run the purge concurrently on disjoint instruments. Operator
        confirmed 2026-08-03 that dispensing does not perturb the measurement.
        """
        if eis_step_by_channel and ch in eis_step_by_channel:
            return [eis_step_by_channel[ch].with_tags(
                channel=str(ch), purge_window="concurrent")]
        return []

    def _anneal_steps(rp: RunPhase, ch: int | None) -> list[WorkflowStep]:
        """Anneal step for one channel (``ch``) or the whole plate (``ch is None``).

        Bracketed so the hold happens with the tip resting in the flush basin.
        Two things follow from that, and both matter:

        * the dispenser tip is protected for the whole hold, which for a
          soft-material anneal can be hours — the longest stretch of a run where
          it would otherwise sit in open air;
        * an anti-clog purge during the hold costs **no motion and no extra
          time**, because the rig is already where it purges. That is the only
          point in a run where that is true, and it is also the only stretch
          where no pump moves — so it is exactly where the particulate line is
          most at risk. See ``monitored_hold``'s ``on_poll`` hook.

        The trailing retract is not optional: the head guard refuses stage motion
        while lowered, so leaving it down would block the next phase.

        ``[purge] rest_head = "up"`` drops the bracket: only the anneal step is
        emitted, the head stays raised where casting left it and the stage does
        not travel. The tip then sits in air for the hold, and a purge during it
        costs a stage move and two head flips.
        """
        where = f"channel {ch}" if ch is not None else "the whole plate"
        # Every other `_require_task` site lets an undeclared name mean "nothing
        # was asked for" and emits no step. This one does not, on purpose: a cure
        # nobody performed leaves samples *wrongly* annealed rather than
        # obviously missing, which is the failure that reads as a healthy run.
        if not rp.anneal_task:
            raise PlanCompileError(
                f"the ANNEAL phase over {where} names no task, so nothing would "
                f"hold the plate at temperature — refusing to compile a cure "
                f"that would silently not happen"
            )
        step = _require_task(
            catalog, rp.anneal_task, phase=f"anneal phase over {where}",
        ).to_step(f"anneal_ch{ch}" if ch is not None else "anneal_all")
        # The run's overrides (anneal_params, hold_s, cure_temp_C,
        # ramp_C_per_min), BEFORE the ceiling is derived, and the order is the
        # safety claim: `anneal_timeout_s` reads the *emitted step's* params,
        # so a hold written after it would run under the task's hand-set
        # ceiling and be aborted partway through.
        step = step.with_params(**rp.cure_overrides())
        # Derive the ceiling from the hold actually requested, so a long anneal
        # cannot be aborted partway by a task's short hand-set timeout.
        step = step.with_timeout(anneal_timeout_s(step.params, step.timeout_s))
        warn_if_resting_at_the_cure_temperature(rp, step, ch)
        tags = {"phase": "anneal"}
        if ch is not None:
            tags["channel"] = str(ch)
        suffix = f"ch{ch}" if ch is not None else "all"
        if _rest_head() == "up":
            return [step.with_tags(**tags, purge_window="concurrent")]
        return [
            *_rest_at_flush_steps(suffix, tags),
            # A purge window like any other. The executor re-offers on a cadence
            # for as long as the step runs, so a five-hour hold gets repeated
            # opportunities without the temperature driver knowing purging
            # exists. Bracketed above, so each one costs no motion.
            step.with_tags(**tags, purge_window="concurrent"),
            WorkflowStep(name=f"anneal_leave_rest_{suffix}", instrument="syringe",
                         method="head_retract", params={}).with_tags(**tags),
        ]

    resolved_rest_head: str | None = None

    def _rest_head() -> str:
        """``[purge] rest_head``, read once per compile; an invalid value refuses.

        Memoised so a config edit mid-compile cannot give one plan two poses.
        Read lazily, so a plan with no anneal phase never consults it.
        """
        nonlocal resolved_rest_head
        if resolved_rest_head is not None:
            return resolved_rest_head
        from softae.core.purge import purge_settings

        try:
            resolved_rest_head = purge_settings().rest_head
        except ValueError as exc:
            raise PlanCompileError(
                f"cannot decide where the head rests during the anneal: {exc}"
            ) from exc
        return resolved_rest_head

    def _rest_at_flush_steps(suffix: str, tags: dict) -> list[WorkflowStep]:
        """Travel to the flush basin and lower the head, in that order."""
        flush = deposition_positions().flush
        return [
            WorkflowStep(
                name=f"anneal_to_flush_{suffix}", instrument="stage",
                method="move_to", params={"x": flush[0], "y": flush[1]},
            ).with_tags(**tags),
            WorkflowStep(
                name=f"anneal_rest_{suffix}", instrument="syringe",
                method="head_descend", params={},
            ).with_tags(**tags),
        ]

    # ── Commanded conditions at phase boundaries ─────────────────────────────
    #
    # `RunPhase.conditions` is a SETPOINT pair, and the chamber goes on holding
    # whatever it was last told to hold. So the steps that establish one are
    # emitted only when the commanded environment actually **changes**: a repeat
    # setpoint is already established, and re-emitting it would re-wait for an
    # approach the chamber has already completed. That is not merely idle time —
    # `PhaseSetpoints.establish_steps` gives the RH wait `raise_on_timeout=True`,
    # so a needless second wait is a fresh way for a correct run to abort.
    #
    # A plan whose phases carry no conditions emits nothing here, which is what
    # keeps every existing caller's workflow byte-identical.
    established: "PhaseSetpoints | None" = baseline
    condition_keys: set[str] = set()
    if baseline is not None:
        condition_keys.add(f"{baseline.name}/baseline")

    def _condition_suffix(name: str, base: str) -> str:
        """A step-name suffix unique within this workflow, for condition *name*.

        ``establish_steps`` builds its names from the condition name and the
        suffix, and says in as many words that the caller owns uniqueness: two
        phases carrying the same condition *name* with different setpoints would
        otherwise emit two sets of identically-named steps, and ``depends_on``
        resolves by name.
        """
        suffix, n = base, 1
        while f"{name}/{suffix}" in condition_keys:
            n += 1
            suffix = f"{base}_{n}"
        condition_keys.add(f"{name}/{suffix}")
        return suffix

    def _condition_steps(rp: RunPhase, base: str) -> list[WorkflowStep]:
        """Establish *rp*'s conditions — only if they differ from the standing ones."""
        nonlocal established
        wanted = rp.conditions
        if wanted is None or wanted == established:
            return []
        established = wanted
        return wanted.establish_steps(_condition_suffix(wanted.name, base))

    def _emit_per_sample(rp: RunPhase, ch: int) -> list[WorkflowStep]:
        if rp.kind is PhaseKind.FORMULATE:
            return _formulate_steps(ch)
        if rp.kind is PhaseKind.ANNEAL:
            return _anneal_steps(rp, ch)
        if rp.kind is PhaseKind.MEASURE:
            return _measure_steps(ch)
        if rp.kind is PhaseKind.EQUILIBRATE:
            # An arm, not a fall-through. The phase's conditions have already
            # been emitted by the caller; the hold itself has no steps because
            # it terminates on **evidence** — measure, judge, decide — which is a
            # loop `drive_settle_phase` drives on the campaign path, not a
            # sequence this engine can lay out. `run_plan`'s module warning says
            # the consequence out loud: handed straight to the engine (the HT
            # tab's path) an EQUILIBRATE phase is a no-op. Stating it here means
            # "no steps" is a decision on the record rather than the silent
            # default that swallowed every unhandled kind.
            return []
        logger.warning("run_phase_not_emitted", kind=rp.kind.value, channel=str(ch))
        return []

    # Emit the run plan.  A per-sample segment loops channels so each channel's
    # phases stay contiguous (the executor's dispense-recovery relies on this);
    # a per-batch segment is a boundary block across all channels (cast-all →
    # anneal-all → measure-all).
    for scope, seg_phases in run_plan.segments():
        if scope is PhaseScope.PER_SAMPLE:
            seg_has_formulate = any(p.kind is PhaseKind.FORMULATE for p in seg_phases)
            for ch in channels:
                for rp in seg_phases:
                    setup.extend(_condition_steps(rp, f"ch{ch}"))
                    setup.extend(_emit_per_sample(rp, ch))
                # Deposit-scope: disable the piezo after this channel's per-sample
                # phases (deposit + any adjacent per-sample EIS), mirroring the
                # legacy order.  All-elution scope disables per event instead.
                if (seg_has_formulate and not piezo_all and piezo is not None
                        and piezo.enabled and piezo.off_task):
                    setup.append(_require_task(
                        catalog, piezo.off_task,
                        phase=f"piezo-off after the deposit on channel {ch}",
                    ).to_step(f"piezo_off_ch{ch}").with_tags(
                        channel=str(ch), phase="piezo"))
        else:  # PER_BATCH — whole-plate boundary
            for rp in seg_phases:
                setup.extend(_condition_steps(rp, "all"))
                if rp.kind is PhaseKind.ANNEAL:
                    setup.extend(_anneal_steps(rp, None))
                elif rp.kind is PhaseKind.MEASURE:
                    for ch in channels:
                        setup.extend(_measure_steps(ch))
                elif rp.kind is PhaseKind.EQUILIBRATE:
                    pass  # conditions and nothing else — see `_emit_per_sample`
                else:
                    logger.warning("run_phase_not_emitted", kind=rp.kind.value,
                                   channel="all")

    teardown: list[WorkflowStep] = []
    if recipe.final_method:
        final_step = _require_task(catalog, recipe.final_method,
                                   phase="teardown flush").to_step("final_flush")
        teardown.extend(_wrap_elution(final_step, None))
    # Return the piezo to standby last.
    if piezo is not None and piezo.enabled and piezo.standby_task:
        teardown.append(_require_task(
            catalog, piezo.standby_task,
            phase="piezo standby").to_step("piezo_standby"))

    logger.info("recipe_deposition_built", recipe=recipe.name, channels=channels,
                piezo=piezo_on)
    return Workflow(
        name=name,
        description=f"{recipe.label} deposition on channels {','.join(map(str, channels))}",
        setup=setup,
        teardown=teardown,
        iterations=1,
        metadata={
            "source": "deposition_engine",
            "recipe": recipe.name,
            "channels": list(channels),
            "electrode_xy": electrode_xy,
            "piezo": "applied" if piezo_on else "not_applied",
            "run_plan": run_plan.describe(),
            "deferred_measurement": run_plan.defers_measurement,
        },
    )
