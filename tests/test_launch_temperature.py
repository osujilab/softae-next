"""``softae.core.launch_temperature``: the read, the substitution, the refusals, the pin.

Spec: ``docs/SubAgent docs/temp_wait_commanded_band_spec.md`` §6 / §6a. Mock rig and
``tmp_path`` only; nothing opens a real instrument.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from softae.core import hardware_safety, run_lock
from softae.core import launch_temperature as lt
from softae.core.campaign_spec_io import load_campaign_spec
from softae.drivers.mock_factory import create_mock_manager
from softae.drivers.mock_temp_controller import MockTempController

SPEC = """
name = "lt_test"
channels = [1, 2]
pcb_name = "SoftAE_EIS_4Stripe"
budget = 2
batch = true
vol_params = ["vol_p0"]
pump_ids = [0]
optimizer = "grid"
time_scale = 0.0

[parameter_space.vol_p0]
type = "categorical"
choices = [10.0, 20.0]

[conditions]
name = "baseline"
temp_setpoint_C = 25.0
rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind = "formulate"
scope = "per_sample"

[[run_plan.phases]]
kind = "anneal"
scope = "per_batch"
anneal_task = "anneal_95C_2h"
hold_s = 7200.0
cure_temp_C = 95.0
  [run_plan.phases.conditions]
  name = "anneal"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind = "equilibrate"
scope = "per_batch"
  [run_plan.phases.settle]
  round_period_s = 240.0
  min_hold_s = 1500.0
  max_hold_s = 3000.0
  settle_tol_rel = 0.2
  [run_plan.phases.conditions]
  name = "equilibrate"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind = "measure"
scope = "per_batch"
"""

#: The equilibrate phase at 30 C: the setpoints no longer agree.
DIFFERING = SPEC.replace('name = "equilibrate"\n  temp_setpoint_C = 25.0',
                         'name = "equilibrate"\n  temp_setpoint_C = 30.0')
LIMITS = SimpleNamespace(min_C=5.0, max_C=200.0, source="test")


def _spec(tmp_path, text=SPEC):
    path = tmp_path / "spec.toml"
    path.write_text(text, encoding="utf-8")
    return load_campaign_spec(path)


@pytest.fixture
def spec(tmp_path):
    return _spec(tmp_path)


@pytest.fixture
def mock_manager():
    return create_mock_manager(config={})


@pytest.fixture
def writes(monkeypatch):
    """Every ``write_sp`` the mock controller receives."""
    seen: list[float] = []
    original = MockTempController.write_sp

    def _spy(self, T_SP, print_flag=1):
        seen.append(T_SP)
        return original(self, T_SP, print_flag)

    monkeypatch.setattr(MockTempController, "write_sp", _spy)
    return seen


def _never(*_a, **_k):
    raise AssertionError("must not be called")


def _lines():
    out: list[str] = []
    return out, out.append


def _answers(*replies):
    asked: list[str] = []
    it = iter(replies)

    def _ask(prompt):
        asked.append(prompt)
        return next(it)
    return asked, _ask


# ── read_stage: the guards ───────────────────────────────────────────────────

def _real_looking_manager(**kw):
    # No ``names``: probe_motion cannot enumerate it, so it reads as NOT simulated.
    return SimpleNamespace(get=kw.get("get", _never), connect=_never, disconnect=_never)


def test_read_stage_simulated_rig_reads_mock_and_disconnects(mock_manager, writes):
    controller = mock_manager.get(lt.INSTRUMENT)
    controller._pv, controller._sp = 31.2, 40.0
    reading = lt.read_stage(mock_manager)
    assert reading.outcome == lt.READ
    assert reading.reading_C == pytest.approx(31.2, abs=0.5)
    assert reading.setpoint_C == 40.0
    assert not controller.is_connected
    assert writes == [] and controller.get_sp() == 40.0


def test_read_stage_unarmed_real_rig_skipped_without_connecting(monkeypatch):
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: False)
    reading = lt.read_stage(_real_looking_manager())
    assert reading.outcome == lt.SKIPPED_NOT_ARMED
    assert reading.reading_C is None and "unavailable" in reading.describe()


def test_read_stage_foreign_holder_skipped_without_connecting(monkeypatch):
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: True)
    monkeypatch.setattr(run_lock, "foreign_run_lock",
                        lambda: SimpleNamespace(pid=4242, what="campaign:other"))
    reading = lt.read_stage(_real_looking_manager())
    assert reading.outcome == lt.SKIPPED_FOREIGN_HOLDER
    assert "4242" in reading.detail


def test_read_stage_armed_free_real_rig_connects(monkeypatch):
    """The control for the two skips: armed and free, the read is attempted."""
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: True)
    monkeypatch.setattr(run_lock, "foreign_run_lock", lambda: None)
    calls: list[str] = []
    controller = SimpleNamespace(is_connected=False, get_pv=lambda: 24.0, get_sp=lambda: 25.0)

    async def _connect(name):
        calls.append(f"connect {name}")

    async def _disconnect(name):
        calls.append(f"disconnect {name}")

    manager = SimpleNamespace(get=lambda _n: controller, connect=_connect,
                              disconnect=_disconnect)
    reading = lt.read_stage(manager)
    assert reading.outcome == lt.READ and reading.reading_C == 24.0
    assert calls == ["connect temp_controller", "disconnect temp_controller"]


def test_read_stage_real_rig_says_so_before_connecting(monkeypatch):
    """R1: a real-rig read can sit in the driver's retries, so it is announced first."""
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: True)
    monkeypatch.setattr(run_lock, "foreign_run_lock", lambda: None)
    calls: list[str] = []
    controller = SimpleNamespace(is_connected=False, get_pv=lambda: 24.0, get_sp=lambda: 25.0)

    async def _connect(name):
        calls.append("connect")

    async def _disconnect(name):
        calls.append("disconnect")

    manager = SimpleNamespace(get=lambda _n: controller, connect=_connect,
                              disconnect=_disconnect)
    lt.read_stage(manager, out=lambda text: calls.append(f"out {text}"))
    assert calls[0].startswith("out ") and "reading the stage temperature" in calls[0]
    assert calls[1:] == ["connect", "disconnect"]


def test_read_stage_simulated_or_skipped_prints_nothing(mock_manager, monkeypatch):
    """The control: the mock answers at once, and a skipped read reads nothing."""
    lines, out = _lines()
    assert lt.read_stage(mock_manager, out=out).outcome == lt.READ
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: False)
    assert lt.read_stage(_real_looking_manager(), out=out).outcome == lt.SKIPPED_NOT_ARMED
    assert lines == []


def test_read_stage_unreadable_stage_unavailable_and_port_closed(mock_manager,
                                                                 monkeypatch):
    controller = mock_manager.get(lt.INSTRUMENT)

    def _broken(*_a, **_k):
        raise OSError("serial timeout")

    monkeypatch.setattr(controller, "get_pv", _broken)
    reading = lt.read_stage(mock_manager)
    assert reading.outcome == lt.UNAVAILABLE and "serial timeout" in reading.detail
    assert not controller.is_connected          # closed on the exception path


def test_read_stage_connect_failure_still_disconnects(mock_manager, monkeypatch):
    controller = mock_manager.get(lt.INSTRUMENT)
    closed: list[bool] = []

    async def _fail():
        raise OSError("port busy")

    async def _close():
        closed.append(True)

    monkeypatch.setattr(controller, "connect", _fail)
    monkeypatch.setattr(controller, "disconnect", _close)
    assert lt.read_stage(mock_manager).outcome == lt.UNAVAILABLE
    assert closed == [True]


def test_read_stage_already_connected_left_connected(mock_manager):
    import asyncio

    asyncio.run(mock_manager.connect(lt.INSTRUMENT))
    controller = mock_manager.get(lt.INSTRUMENT)
    assert lt.read_stage(mock_manager).outcome == lt.READ
    assert controller.is_connected


# ── the spec: agreement and substitution ─────────────────────────────────────

def test_file_setpoint_agreeing_spec_returns_value(spec):
    assert lt.file_setpoint(spec) == (True, 25.0)
    assert lt.spec_setpoints(spec) == [25.0, 25.0, 25.0]


def test_file_setpoint_differing_spec_no_value(tmp_path):
    assert lt.file_setpoint(_spec(tmp_path, DIFFERING)) == (False, None)


def test_file_setpoint_undriven_spec_agrees_without_value(tmp_path):
    bare = (SPEC.split("[conditions]")[0]
            + '[[run_plan.phases]]\nkind = "formulate"\nscope = "per_sample"\n')
    assert lt.file_setpoint(_spec(tmp_path, bare)) == (True, None)


def test_substitute_replaces_baseline_and_every_phase_and_leaves_cure(spec):
    cure_before = lt.cure_temperatures(spec)
    out = lt.substitute_measure_temp(spec, 30.0)
    assert lt.spec_setpoints(out) == [30.0, 30.0, 30.0]
    anneal = next(p for p in out.run_plan.phases if p.kind.name == "ANNEAL")
    assert anneal.cure_temp_C == 95.0 and anneal.anneal_task == "anneal_95C_2h"
    assert lt.cure_temperatures(out) == cure_before == [95.0]
    assert out.conditions.rh_setpoint_pct == 22.0                # only the temperature
    assert lt.spec_setpoints(spec) == [25.0, 25.0, 25.0]         # pure: input untouched


def test_substitute_file_value_is_identity(spec):
    assert lt.substitute_measure_temp(spec, 25.0) is spec


def test_substitute_differing_setpoints_raises(tmp_path):
    with pytest.raises(ValueError, match="differ"):
        lt.substitute_measure_temp(_spec(tmp_path, DIFFERING), 30.0)


# ── refusal ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,needle", [
    (math.nan, "not a finite"), (math.inf, "not a finite"), ("abc", "not a number"),
    (2.0, "outside"), (250.0, "outside"), (95.0, "equals the cure"),
    (95.04, "equals the cure")])
def test_refusal_bad_value_refused_with_reason(value, needle):
    assert needle in lt.refusal(value, limits=LIMITS, cure=[95.0])


@pytest.mark.parametrize("value", [5.0, 25.0, 94.0, 200.0])
def test_refusal_good_value_none(value):
    assert lt.refusal(value, limits=LIMITS, cure=[95.0, None]) is None


def test_resolve_limits_come_from_config_wrapper(spec, monkeypatch):
    from softae.core import anneal_override

    monkeypatch.setattr(anneal_override, "cure_setpoint_limits",
                        lambda: SimpleNamespace(min_C=10.0, max_C=40.0, source="cfg"))
    with pytest.raises(lt.LaunchTemperatureRefused, match="10-40 C, cfg") as exc:
        lt.resolve(spec, None, flag=50.0, read=False, out=lambda _s: None)
    assert exc.value.usage


# ── resolve: offered or not ──────────────────────────────────────────────────

def test_resolve_differing_setpoints_not_prompted_says_so(tmp_path):
    differing = _spec(tmp_path, DIFFERING)
    out, emit = _lines()
    spec_out, choice = lt.resolve(differing, None, ask=True, read=False, out=emit,
                                  ask_fn=_never)
    assert spec_out is differing and choice is None
    assert "not offered" in out[0] and "25, 25, 30" in out[0]


def test_resolve_differing_setpoints_with_flag_refused(tmp_path):
    with pytest.raises(lt.LaunchTemperatureRefused, match="cannot apply") as exc:
        lt.resolve(_spec(tmp_path, DIFFERING), None, flag=30.0, read=False,
                   out=lambda _s: None)
    assert exc.value.usage


def test_resolve_flag_equal_to_cure_refused(spec):
    with pytest.raises(lt.LaunchTemperatureRefused, match="equals the cure"):
        lt.resolve(spec, None, flag=95.0, read=False, out=lambda _s: None)


def test_resolve_extra_cure_from_sheet_refused(spec):
    with pytest.raises(lt.LaunchTemperatureRefused, match="equals the cure"):
        lt.resolve(spec, None, flag=60.0, read=False, extra_cure=["60.0"],
                   out=lambda _s: None)


# ── resolve: the prompt ──────────────────────────────────────────────────────

def test_resolve_enter_keeps_file_default(spec, mock_manager):
    asked, ask = _answers("")
    out, emit = _lines()
    spec_out, choice = lt.resolve(spec, mock_manager, ask=True, out=emit, ask_fn=ask)
    assert spec_out is spec
    assert (choice.value_C, choice.source, choice.file_C) == (25.0, lt.SOURCE_FILE, 25.0)
    assert "[25, file]" in asked[0]
    page = "\n".join(out)
    assert "stage reading" in page and "controller setpoint 25 C" in page
    assert "file value 25 C" in page and "cure 95 C" in page


def test_resolve_bad_answers_refused_and_asked_again(spec):
    asked, ask = _answers("nan", "95", "300", "30")
    out, emit = _lines()
    spec_out, choice = lt.resolve(spec, None, ask=True, read=False, out=emit, ask_fn=ask)
    assert len(asked) == 4
    assert sum("refused:" in line for line in out) == 3
    assert (choice.value_C, choice.source) == (30.0, lt.SOURCE_PROMPT)
    assert lt.spec_setpoints(spec_out) == [30.0, 30.0, 30.0]


def test_resolve_endless_bad_answers_declines(spec):
    with pytest.raises(lt.LaunchTemperatureRefused) as exc:
        lt.resolve(spec, None, ask=True, read=False, out=lambda _s: None,
                   ask_fn=lambda _p: "junk")
    assert not exc.value.usage


def test_resolve_eof_declines(spec):
    def _eof(_p):
        raise EOFError

    with pytest.raises(lt.LaunchTemperatureRefused) as exc:
        lt.resolve(spec, None, ask=True, read=False, out=lambda _s: None, ask_fn=_eof)
    assert not exc.value.usage


def test_resolve_unreadable_stage_prompt_still_appears(spec, mock_manager, monkeypatch):
    monkeypatch.setattr(mock_manager.get(lt.INSTRUMENT), "get_pv",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no reply")))
    asked, ask = _answers("")
    out, emit = _lines()
    _spec_out, choice = lt.resolve(spec, mock_manager, ask=True, out=emit, ask_fn=ask)
    assert asked and choice.stage.outcome == lt.UNAVAILABLE
    assert any("stage reading unavailable" in line for line in out)


def test_resolve_value_below_reading_notes_passive_cooling(spec, mock_manager):
    mock_manager.get(lt.INSTRUMENT)._pv = 60.0
    out, emit = _lines()
    lt.resolve(spec, mock_manager, ask=True, out=emit, ask_fn=lambda _p: "30")
    assert any("cools passively" in line for line in out)


def test_resolve_value_above_reading_no_note(spec, mock_manager):
    """The control for the note: above the reading, nothing is said."""
    mock_manager.get(lt.INSTRUMENT)._pv = 20.0
    out, emit = _lines()
    lt.resolve(spec, mock_manager, ask=True, out=emit, ask_fn=lambda _p: "30")
    assert not any("cools passively" in line for line in out)


def test_resolve_helper_writes_no_setpoint(spec, mock_manager, writes):
    lt.resolve(spec, mock_manager, ask=True, out=lambda _s: None, ask_fn=lambda _p: "30")
    assert writes == []


# ── resolve: no terminal, flag, pin ──────────────────────────────────────────

def test_resolve_no_terminal_uses_file_value_and_asks_nothing(spec, mock_manager):
    out, emit = _lines()
    spec_out, choice = lt.resolve(spec, mock_manager, ask=False, out=emit, ask_fn=_never)
    assert spec_out is spec and choice.source == lt.SOURCE_FILE
    assert any("using 25 C (file; nothing asked)" in line for line in out)


def test_resolve_no_terminal_flag_used(spec, mock_manager):
    spec_out, choice = lt.resolve(spec, mock_manager, flag=30.0, ask=False,
                                  out=lambda _s: None, ask_fn=_never)
    assert (choice.value_C, choice.source) == (30.0, lt.SOURCE_FLAG)
    assert lt.spec_setpoints(spec_out) == [30.0, 30.0, 30.0]


def test_resolve_terminal_flag_is_the_default(spec):
    asked, ask = _answers("")
    _s, choice = lt.resolve(spec, None, flag=30.0, ask=True, read=False,
                            out=lambda _s: None, ask_fn=ask)
    assert "[30, flag]" in asked[0] and choice.source == lt.SOURCE_FLAG


def test_resolve_pinned_is_the_default_and_flag_beats_it(spec):
    asked, ask = _answers("")
    _s, choice = lt.resolve(spec, None, pinned=28.0, ask=True, read=False,
                            out=lambda _s: None, ask_fn=ask)
    assert "[28, resumed-pin]" in asked[0]
    assert (choice.value_C, choice.source) == (28.0, lt.SOURCE_PIN)
    _s, choice = lt.resolve(spec, None, flag=30.0, pinned=28.0, read=False,
                            out=lambda _s: None)
    assert choice.source == lt.SOURCE_FLAG


def test_resolve_refused_pin_falls_back_to_file(spec):
    out, emit = _lines()
    _s, choice = lt.resolve(spec, None, pinned=95.0, read=False, out=emit)
    assert choice.source == lt.SOURCE_FILE and choice.value_C == 25.0
    assert any("not used" in line for line in out)


def test_resolve_read_false_opens_nothing(spec):
    manager = SimpleNamespace(get=_never, connect=_never)
    _s, choice = lt.resolve(spec, manager, flag=30.0, read=False, out=lambda _s: None)
    assert choice.stage.outcome == lt.NOT_READ


# ── the pin ──────────────────────────────────────────────────────────────────

def _choice(value=30.0, source=lt.SOURCE_PROMPT):
    return lt.LaunchTemperature(25.0, value, source,
                                lt.StageReading(lt.READ, 23.5, 25.0))


def test_record_pin_written_and_read_back(tmp_path):
    lt.record_pin(tmp_path, _choice(28.0))
    lt.record_pin(tmp_path, _choice(30.0))
    rec = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8")
                     .splitlines()[-1])
    assert rec["type"] == lt.PIN_EVENT and "seq" not in rec
    assert rec == {**rec, "file_value_C": 25.0, "value_used_C": 30.0,
                   "stage_reading_C": 23.5, "controller_setpoint_C": 25.0,
                   "source": lt.SOURCE_PROMPT}
    assert lt.pinned_value(tmp_path) == 30.0                    # the last pin wins


def test_pinned_value_absent_none(tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"type": "run_started"}) + "\n",
                                           encoding="utf-8")
    assert lt.pinned_value(tmp_path) is None
    assert lt.pinned_value(tmp_path / "missing") is None


def test_record_pin_none_writes_nothing(tmp_path):
    lt.record_pin(tmp_path, None)
    assert not (tmp_path / "events.jsonl").exists()


def test_record_pin_unwritable_does_not_raise(tmp_path, capsys):
    lt.record_pin(tmp_path / "no" / "such", _choice())
    assert "could not record the measurement temperature" in capsys.readouterr().out


def test_checkpoint_run_id_from_store_row():
    store = SimpleNamespace(campaign_checkpoint=lambda name: {"run_id": f"run-{name}"})
    assert lt.checkpoint_run_id(store, "c") == "run-c"
    assert lt.checkpoint_run_id(SimpleNamespace(campaign_checkpoint=lambda _n: None),
                                "c") is None
