"""``[purge] rest_head`` — rest the dispenser head up or down.

Spec: ``docs/SubAgent docs/rest_head_flag_spec.md`` (R1-R7). ``"down"`` is today's
behaviour and must compile byte-identical plans; ``"up"`` drops the anneal's
flush-basin bracket and the GUI's lowered idle rest, while a purge that had to
position itself still lowers to dispense and leaves the head raised afterwards.

The head is a blind toggle on a software belief, so the rig here is
:class:`MockSyringe` (belief AND simulated physical head) plus a stage that
refuses to move while the head is down, as the real head guard does.
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from softae.config import loader
from softae.core.deposition_recipe import (
    PlanCompileError,
    build_recipe_deposition_workflow,
    get_deposition_recipe,
)
from softae.core.purge import (
    PurgeScheduler,
    PurgeSettings,
    load_purge_settings,
    purge_settings,
)
from softae.core.purge_runner import IdleRestState, PurgeRunner, enter_idle_rest
from softae.core.run_plan import RunPlan
from softae.core.task_catalog import Task, TaskCatalog
from softae.drivers.mock_syringe import MockSyringe

FLUSH = (-50.0, 50.0)
WELL = (43.5, 50.0)


# ── Config overlay: never edit the real file, overlay the loaded dict ─────────

@pytest.fixture
def rest_head_config(monkeypatch):
    """Return a setter that makes ``loader.load()`` report a ``[purge] rest_head``.

    ``_ABSENT`` removes the key, which is the pre-flag file shape. Imported by
    name into the compile tests (deposition recipe, plan structure) so they pin
    the pose they assert rather than inheriting the shipped one.
    """
    base = copy.deepcopy(loader.load())

    def _set(value):
        cfg = copy.deepcopy(base)
        purge = cfg.setdefault("purge", {})
        if value is _ABSENT:
            purge.pop("rest_head", None)
        else:
            purge["rest_head"] = value
        monkeypatch.setattr(loader, "load", lambda *a, **k: cfg)
        return cfg

    return _set


_ABSENT = object()


# ── A mock rig ───────────────────────────────────────────────────────────────

class _Syringe(MockSyringe):
    """MockSyringe whose flips and dispenses are recorded, in order, on a log."""

    def __init__(self, log: list, *, head_up: bool) -> None:
        super().__init__()
        self._log = log
        self._is_up = self._physical_head_up = bool(head_up)

    def head_flip(self) -> None:
        self._log.append("flip_to_up" if not self._is_up else "flip_to_down")
        super().head_flip()

    def single_pump(self, res_vol, ID, rate, dispense_vol) -> None:
        self._log.append(("pump", int(ID), float(dispense_vol)))


class _Stage:
    def __init__(self, log: list, syringe: _Syringe, pos=WELL) -> None:
        self._log, self._syringe, self._pos = log, syringe, tuple(pos)

    def live_position(self):
        return self._pos

    def move_to(self, x, y, *, head_may_be_down: bool = False) -> None:
        if not self._syringe.is_head_up():
            raise RuntimeError("head guard: stage refuses to move with the head down")
        self._log.append(("move_to", float(x), float(y)))
        self._pos = (float(x), float(y))


class _Manager:
    def __init__(self, *, head_up: bool, pos=WELL) -> None:
        self.log: list = []
        self.syringe = _Syringe(self.log, head_up=head_up)
        self.stage = _Stage(self.log, self.syringe, pos)

    def get(self, name):
        return {"syringe": self.syringe, "stage": self.stage}[name]


class _Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


def _due_runner(manager, *, rest_head=None, at_rest=False):
    clock = _Clock()
    settings = PurgeSettings(enabled=True, actuate=True, interval_s=900.0,
                             particulate_uL=20.0, other_uL=10.0,
                             particulate_pumps=(1,), pumps=(0, 1, 2))
    sched = PurgeScheduler(settings, now=clock)
    clock.t = 1000.0                                   # past the interval → due
    runner = PurgeRunner(manager, sched, idle_rest=IdleRestState(at_rest),
                         flush_xy=FLUSH, rest_head=rest_head)
    return runner


_PUMPS = [("pump", 0, 10.0), ("pump", 1, 20.0), ("pump", 2, 10.0)]


# ── R1: one parse point, refused loudly, never an override ───────────────────

def test_purge_settings_absent_key_defaults_down():
    assert purge_settings({}).rest_head == "down"
    assert PurgeSettings().rest_head == "down"


def test_purge_settings_case_insensitive_normalised():
    assert purge_settings({"rest_head": " UP "}).rest_head == "up"
    assert purge_settings({"rest_head": "Down"}).rest_head == "down"


@pytest.mark.parametrize("bad", ["sideways", "", "raised", True, 1, None, ["up"]])
def test_purge_settings_invalid_rest_head_refused(bad):
    with pytest.raises(ValueError, match="rest_head"):
        purge_settings({"rest_head": bad})


@pytest.mark.parametrize("enabled", [True, False])
def test_purge_settings_validated_invalid_rest_head_refused(enabled):
    """Refused whether or not purging is enabled: the rest is a pose, not a purge."""
    with pytest.raises(ValueError, match="rest_head"):
        PurgeSettings(enabled=enabled, rest_head="sideways").validated()


def test_load_purge_settings_rest_head_not_a_rig_state_override(rest_head_config):
    rest_head_config("down")

    class _Store:
        def _kv_get(self, key):
            return "up" if "rest_head" in key else None

    assert load_purge_settings(_Store()).rest_head == "down"


def test_shipped_config_rest_head_is_up():
    """The one test that pins the SHIPPED pose (operator ruling 2026-12-14, after
    5de26a6). Every behavioural test pins the pose it is about instead, so a
    future flip of this value fails here and nowhere else.
    """
    shipped = Path(loader.__file__).resolve().parents[3] / "softae_config.toml"
    doc = tomllib.loads(shipped.read_text(encoding="utf-8"))
    assert doc["purge"]["rest_head"] == "up"


# ── R2/R3: the compiled anneal ───────────────────────────────────────────────

def _catalog() -> TaskCatalog:
    cat = TaskCatalog()
    cat.add(Task(name="startup_flush_full", instrument="liquid_handler",
                 method="startup_flush",
                 params={"flush_x": -50, "flush_y": 50, "wick_x": -50, "wick_y": -25,
                         "disp_rate": 1500, "disp_vol": 150, "ids": [0, 1, 2]}))
    cat.add(Task(name="single_drop_simul", instrument="liquid_handler",
                 method="single_drop_simul",
                 params={"x": 0, "y": 0, "wick_x": -50, "wick_y": -25, "ids": [0, 1, 2],
                         "disp_rate": 75, "vols": [21, 21, 21],
                         "deadvols": [20, 20, 20]}))
    cat.add(Task(name="final_flush", instrument="syringe", method="single_pump",
                 params={"res_vol": 1000, "ID": 0, "rate": 200, "dispense_vol": 80}))
    cat.add(Task(name="anneal_150C_5min", instrument="temp_controller", method="anneal",
                 params={"target_temp_C": 150, "hold_time_s": 300,
                         "ramp_rate_C_per_min": 300, "tolerance": 1.0},
                 timeout_s=600.0))
    return cat


_FOUR_HOURS = 4 * 3600


def _compile(run_plan):
    return build_recipe_deposition_workflow(
        get_deposition_recipe("single_drop"), [21, 22],
        {21: [10.0, 30.0, 0.0], 22: [5.0, 5.0, 5.0]},
        catalog=_catalog(), pump_ids=[0, 1, 2], dispense_rate=100.0,
        flush_rate=500.0, flush_factor=3.0, settle_factor=2.0, settle_base_s=0.0,
        start_flush_uL=[80, 80, 80], pcb={"grid": [8, 4], "spacing_mm": [10, 10]},
        origin_xy=(43.5, 50.0), run_plan=run_plan,
    )


_PLANS = {
    "batch": lambda: RunPlan.batch(
        anneal=True, anneal_params={"hold_time_s": _FOUR_HOURS, "target_temp_C": 120}),
    "pointwise": lambda: RunPlan.pointwise(
        anneal=True, anneal_params={"hold_time_s": _FOUR_HOURS, "target_temp_C": 120}),
}


def _anneal_phase(wf):
    return [s for s in wf.setup if s.tags.get("phase") == "anneal"]


@pytest.mark.parametrize("plan", sorted(_PLANS))
def test_compile_down_and_absent_key_byte_identical_bracketed(rest_head_config, plan):
    rest_head_config(_ABSENT)
    absent = _compile(_PLANS[plan]())
    rest_head_config("down")
    down = _compile(_PLANS[plan]())

    assert absent.setup == down.setup and absent.teardown == down.teardown
    methods = [(s.instrument, s.method) for s in _anneal_phase(down)]
    per_anneal = [("stage", "move_to"), ("syringe", "head_descend"),
                  ("temp_controller", "anneal"), ("syringe", "head_retract")]
    assert methods == per_anneal * (1 if plan == "batch" else 2)


@pytest.mark.parametrize("plan", sorted(_PLANS))
def test_compile_up_anneal_phase_only_the_anneal_step(rest_head_config, plan):
    rest_head_config("down")
    down = _compile(_PLANS[plan]())
    rest_head_config("up")
    up = _compile(_PLANS[plan]())

    anneals_up = _anneal_phase(up)
    assert [(s.instrument, s.method) for s in anneals_up] == \
        [("temp_controller", "anneal")] * (1 if plan == "batch" else 2)
    assert not any(n.startswith(("anneal_to_flush", "anneal_rest", "anneal_leave_rest"))
                   for n in (s.name for s in up.setup))
    # The anneal step itself is the very same step: purge-window tag, derived
    # timeout and overrides all kept.
    anneals_down = [s for s in _anneal_phase(down) if s.method == "anneal"]
    assert anneals_up == anneals_down
    for step in anneals_up:
        assert step.tags["purge_window"] == "concurrent"
        assert step.params["hold_time_s"] == _FOUR_HOURS
        assert step.params["target_temp_C"] == 120
        assert step.timeout_s > _FOUR_HOURS
    # Nothing else in the plan moves.
    strip = [s for s in down.setup if s.tags.get("phase") != "anneal" or s.method == "anneal"]
    assert up.setup == strip and up.teardown == down.teardown


def test_compile_invalid_rest_head_plan_compile_error(rest_head_config):
    rest_head_config("sideways")
    with pytest.raises(PlanCompileError, match="rest_head"):
        _compile(_PLANS["batch"]())


# ── R4: the idle rest ────────────────────────────────────────────────────────

def test_enter_idle_rest_up_from_head_down_retracts_once_only():
    rig = _Manager(head_up=False, pos=WELL)
    state = IdleRestState(at_rest=True)          # a stale "at rest" belief

    with capture_logs() as logs:
        result = enter_idle_rest(rig, state=state, flush_xy=FLUSH, rest_head="up")

    assert rig.log == ["flip_to_up"]             # one retract, no move, no descend
    assert rig.syringe.is_head_up() and rig.syringe._physical_head_up
    assert rig.stage.live_position() == WELL
    assert not state.at_rest                     # never entered; stale belief cleared
    assert result.entered is False and result.head_raised is True
    assert "idle_rest_entered_raised" in [e["event"] for e in logs]


def test_enter_idle_rest_up_from_head_up_issues_nothing():
    rig = _Manager(head_up=True, pos=WELL)
    state = IdleRestState()

    result = enter_idle_rest(rig, state=state, flush_xy=FLUSH, rest_head="up")

    assert rig.log == []
    assert not state.at_rest
    assert result.head_raised is True and result.entered is False


def test_enter_idle_rest_reads_config_when_not_passed(rest_head_config):
    """R6: no argument → ``[purge] rest_head`` as of this call."""
    rig = _Manager(head_up=False, pos=WELL)
    rest_head_config("up")
    assert enter_idle_rest(rig, flush_xy=FLUSH).head_raised is True
    assert rig.log == ["flip_to_up"]

    rest_head_config("down")
    assert enter_idle_rest(rig, flush_xy=FLUSH).entered is True
    assert rig.log == ["flip_to_up", ("move_to", *FLUSH), "flip_to_down"]


def test_enter_idle_rest_down_travels_and_lowers_as_today():
    rig = _Manager(head_up=False, pos=WELL)
    state = IdleRestState()

    result = enter_idle_rest(rig, state=state, flush_xy=FLUSH, rest_head="down")

    assert rig.log == ["flip_to_up", ("move_to", *FLUSH), "flip_to_down"]
    assert result.entered is True and result.head_raised is False
    assert state.at_rest


def test_enter_idle_rest_invalid_config_refused_without_motion(rest_head_config):
    rig = _Manager(head_up=False, pos=WELL)
    rest_head_config("sideways")

    result = enter_idle_rest(rig, flush_xy=FLUSH)

    assert result.entered is False and result.head_raised is False
    assert "rest_head" in result.reason
    assert rig.log == []


# ── R5: purging unchanged, but a positioning purge ends with the head up ─────

def test_purge_idle_timer_up_from_head_up_ends_head_up():
    rig = _Manager(head_up=True, pos=WELL)
    runner = _due_runner(rig, rest_head="up")

    outcome = runner.maybe_purge(context="idle")     # end_at_idle_rest=True

    assert outcome.performed and not outcome.errors
    assert rig.log == [("move_to", *FLUSH), "flip_to_down", *_PUMPS, "flip_to_up"]
    assert rig.syringe.is_head_up() and rig.syringe._physical_head_up
    assert not runner.idle_rest.at_rest


def test_purge_idle_timer_up_read_from_config_ends_head_up(rest_head_config):
    """R6: an unpinned runner reads the setting at the purge, not at construction."""
    rest_head_config("down")
    rig = _Manager(head_up=True, pos=WELL)
    runner = _due_runner(rig)
    rest_head_config("up")

    assert runner.maybe_purge(context="idle").performed
    assert rig.log[-1] == "flip_to_up" and rig.syringe.is_head_up()


def test_purge_idle_timer_down_from_head_up_ends_at_rest_head_down():
    """Control: today's behaviour — the idle timer leaves the rig at rest."""
    rig = _Manager(head_up=True, pos=WELL)
    runner = _due_runner(rig, rest_head="down")

    assert runner.maybe_purge(context="idle").performed
    assert rig.log == [("move_to", *FLUSH), "flip_to_down", *_PUMPS]
    assert not rig.syringe.is_head_up()
    assert runner.idle_rest.at_rest


def test_purge_in_run_up_from_head_up_ends_head_up():
    rig = _Manager(head_up=True, pos=WELL)
    runner = _due_runner(rig, rest_head="up")

    assert runner.maybe_purge(context="anneal", owns_rig=True,
                              end_at_idle_rest=False).performed
    assert rig.log == [("move_to", *FLUSH), "flip_to_down", *_PUMPS, "flip_to_up"]


def test_purge_up_at_flush_purges_in_place_without_motion():
    """A purge that did not have to position leaves the pose it found."""
    rig = _Manager(head_up=False, pos=FLUSH)
    runner = _due_runner(rig, rest_head="up", at_rest=True)

    assert runner.maybe_purge(context="idle").performed
    assert rig.log == _PUMPS


def test_purge_invalid_rest_head_skips_before_any_motion(rest_head_config):
    rig = _Manager(head_up=True, pos=WELL)
    runner = _due_runner(rig)
    rest_head_config("sideways")

    outcome = runner.maybe_purge(context="idle")

    assert not outcome.performed and "rest_head" in outcome.skipped_reason
    assert rig.log == []
    assert runner._scheduler.due() is not None       # still owed, not forgotten


def test_purge_runner_invalid_pinned_rest_head_refused():
    with pytest.raises(ValueError, match="rest_head"):
        _due_runner(_Manager(head_up=True), rest_head="sideways")
