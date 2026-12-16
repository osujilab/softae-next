"""The launch temperature prompt on its three routes: campaign, adopt, hand-cast.

Spec: ``docs/SubAgent docs/temp_wait_commanded_band_spec.md`` §6 / §6a. Every run
is on the mock rig against a ``tmp_path`` store.
"""

from __future__ import annotations

import json

import pytest

from softae.core import campaign_adopt as adopt_core
from softae.core import launch_temperature as lt
from softae.core.campaign_handcast_plan import HANDCAST_MODE
from softae.core.data_store import DataStore
from softae.drivers.mock_temp_controller import MockTempController
from softae.tools import campaign as cli
from softae.tools import campaign_adopt as adopt_cli
from softae.tools import campaign_handcast as handcast_cli
from tests.support.handcast_fixtures import (
    PLAIN_WELLS,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_campaign_adopt import SPEC as ADOPT_SPEC
from tests.test_campaign_adopt import make_interrupted_run

CAMPAIGN = """
name = "lt_cli"
channels = [21, 22]
pcb_name = "SoftAE_EIS_4Stripe"
budget = 2
two_phase = true
vol_params = ["vol_p0", "vol_p1"]
pump_ids = [0, 1]
time_scale = 0.0

[parameter_space.vol_p0]
type = "float"
low = 5.0
high = 30.0

[parameter_space.vol_p1]
type = "float"
low = 5.0
high = 30.0

[conditions]
name = "baseline"
temp_setpoint_C = 25.0
"""


class _Tty:
    def isatty(self):
        return True


# The adopt fixtures, as `tests/test_campaign_adopt.py` builds them.
@pytest.fixture
def spec_path(tmp_path):
    path = tmp_path / "adopt_test.toml"
    path.write_text(ADOPT_SPEC, encoding="utf-8")
    return path


@pytest.fixture
def spec(spec_path):
    from softae.core.campaign_spec_io import load_campaign_spec

    return load_campaign_spec(spec_path)


@pytest.fixture
def project(tmp_path):
    return tmp_path / "proj"


@pytest.fixture
def sigma_kind(monkeypatch):
    monkeypatch.setattr(adopt_core, "resolve_direction", lambda _spec: ("maximize", "sigma"))


@pytest.fixture
def fake_settle(monkeypatch, fake_clock):
    monkeypatch.setattr(adopt_core, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    return fake_clock


@pytest.fixture
def campaign_spec(tmp_path):
    path = tmp_path / "lt_cli.toml"
    path.write_text(CAMPAIGN, encoding="utf-8")
    return path


@pytest.fixture
def writes(monkeypatch):
    seen: list[float] = []
    original = MockTempController.write_sp

    def _spy(self, T_SP, print_flag=1):
        seen.append(float(T_SP))
        return original(self, T_SP, print_flag)

    monkeypatch.setattr(MockTempController, "write_sp", _spy)
    return seen


@pytest.fixture
def session(monkeypatch, capsys):
    """A terminal whose prompts are answered by kind; the transcript in order.

    ``log`` interleaves ``("out", text printed since the last prompt)`` with
    ``("ask", kind)``. The Final Check y/N is ``confirm_final_check``'s, whose
    ``ask`` default was bound at import, so it is replaced by a recorder that
    declines.
    """
    log: list[tuple[str, str]] = []
    replies = {"head": "y", "jumper": "n", "temp": "", "confirm": "n", "stock": "y"}

    def _kind(prompt: str) -> str:
        if "dispenser head" in prompt:
            return "head"
        if "Is RE tied to CE" in prompt:
            return "jumper"
        if "Measurement temperature" in prompt:
            return "temp"
        if "Start anyway" in prompt:
            return "stock"
        return "confirm"

    def _input(prompt=""):
        kind = _kind(prompt)
        log.append(("out", capsys.readouterr().out))
        log.append(("ask", kind))
        log.append(("prompt", prompt))
        return replies[kind]

    def _final(fc, *, assume_yes, ask=None):
        log.append(("out", capsys.readouterr().out))
        log.append(("ask", "final"))
        return False

    monkeypatch.setattr("sys.stdin", _Tty())
    monkeypatch.setattr("builtins.input", _input)
    monkeypatch.setattr("softae.core.final_check.confirm_final_check", _final)
    return log, replies


def _asks(log):
    return [v for k, v in log if k == "ask"]


def _out_before(log, kind):
    """Everything printed before the first prompt of *kind*."""
    text = ""
    for k, v in log:
        if k == "ask" and v == kind:
            return text
        if k == "out":
            text += v
    raise AssertionError(f"never asked {kind}: {_asks(log)}")


def _events(store, run_id):
    path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _never(*_a, **_k):
    raise AssertionError("must not be called")


# ── softae-campaign run ──────────────────────────────────────────────────────

def test_campaign_run_flag_no_terminal_value_reaches_page_run_and_pin(
        tmp_path, campaign_spec, writes, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", None)
    monkeypatch.setattr("builtins.input", _never)
    project_dir = tmp_path / "proj"
    rc = cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--measure-temp-c", "30", "--project", str(project_dir)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert "using 30 C (flag; nothing asked)" in out
    assert "baseline: T 30 °C" in out and "T 25 °C" not in out      # the Final Check
    assert 30.0 in writes and 25.0 not in writes                     # the run itself
    streams = list(project_dir.rglob("events.jsonl"))
    assert len(streams) == 1
    records = [json.loads(x) for x in streams[0].read_text(encoding="utf-8").splitlines()]
    types = [r["type"] for r in records]
    assert types.index(lt.PIN_EVENT) == types.index(cli.HEAD_REGISTERED) + 1
    pin = records[types.index(lt.PIN_EVENT)]
    assert (pin["file_value_C"], pin["value_used_C"], pin["source"]) == (25.0, 30.0, "flag")
    assert pin["stage_read"] == lt.READ and pin["controller_setpoint_C"] is not None


def test_campaign_run_no_flag_no_terminal_file_value_runs(
        tmp_path, campaign_spec, writes, monkeypatch, capsys):
    """The control for the flag: with nothing given, the file's 25 C runs."""
    monkeypatch.setattr("sys.stdin", None)
    rc = cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--project", str(tmp_path / "proj")])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert "using 25 C (file; nothing asked)" in out and "baseline: T 25 °C" in out
    assert 25.0 in writes and 30.0 not in writes


def test_campaign_run_terminal_prompt_after_head_before_page_and_confirm(
        tmp_path, campaign_spec, session):
    log, replies = session
    replies["temp"] = "30"
    rc = cli.main(["run", str(campaign_spec), "--mock", "--project", str(tmp_path / "p")])
    assert rc == cli.EXIT_DECLINED
    asks = [a for a in _asks(log) if a != "stock"]
    assert asks == ["head", "jumper", "temp", "final"]
    assert "Measurement temperature" not in _out_before(log, "head")
    before_temp = _out_before(log, "temp")
    assert "stage reading" in before_temp and "FINAL CHECK" not in before_temp
    page = _out_before(log, "final")
    assert "baseline: T 30 °C" in page


def test_campaign_run_yes_at_terminal_still_asks_temperature(
        tmp_path, campaign_spec, session):
    log, _replies = session
    cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up",
              "--project", str(tmp_path / "p")])
    assert "temp" in _asks(log)


def test_campaign_run_flag_refused_exit_usage_nothing_started(
        tmp_path, campaign_spec, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", None)
    project_dir = tmp_path / "proj"
    rc = cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--measure-temp-c", "500", "--project", str(project_dir)])
    assert rc == cli.EXIT_USAGE
    assert "outside the rig's setpoint limits" in capsys.readouterr().out
    assert not list(project_dir.rglob("events.jsonl"))


def _checkpoint(project_dir, run_id, pinned=None):
    with DataStore(project_dir) as store:
        store.save_campaign_checkpoint("lt_cli", iteration=1, run_id=run_id)
        run_dir = store.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    if pinned is not None:
        lt.record_pin(run_dir, lt.LaunchTemperature(25.0, pinned, lt.SOURCE_PROMPT,
                                                    lt.StageReading(lt.READ, 24.0, 25.0)))


def test_campaign_resume_default_is_checkpointed_runs_pin(tmp_path, campaign_spec, session):
    log, _replies = session
    project_dir = tmp_path / "proj"
    _checkpoint(project_dir, "20261214T000000Z_prev", pinned=28.0)
    cli.main(["resume", str(campaign_spec), "--mock", "--project", str(project_dir)])
    prompt = next(v for k, v in log if k == "prompt" and "Measurement" in v)
    assert "[28, resumed-pin]" in prompt
    assert "baseline: T 28 °C" in _out_before(log, "final")


def test_campaign_resume_without_pin_says_so_defaults_file(tmp_path, campaign_spec,
                                                           session):
    log, _replies = session
    project_dir = tmp_path / "proj"
    _checkpoint(project_dir, "20261214T000000Z_prev")
    cli.main(["resume", str(campaign_spec), "--mock", "--project", str(project_dir)])
    prompt = next(v for k, v in log if k == "prompt" and "Measurement" in v)
    assert "[25, file]" in prompt
    assert "no `measurement_temp_pinned` found" in _out_before(log, "temp")


#: CAMPAIGN with a run plan whose MEASURE phase carries the temperature, so the
#: checkpoint's run-plan digest covers it (the baseline ``[conditions]`` is not in
#: the digest: a baseline-only change resumes with no warning at all).
PLANNED = CAMPAIGN + """
[[run_plan.phases]]
kind = "formulate"
scope = "per_sample"

[[run_plan.phases]]
kind = "measure"
scope = "per_batch"
  [run_plan.phases.conditions]
  name = "measure"
  temp_setpoint_C = 25.0
"""
_PLAN_WARNING = "plan differs from this spec's"
_EARLIER = "20261214T000000Z_prev"


def _real_checkpoint(project_dir, spec_file, *, ran_at, pinned):
    """A checkpoint the resume path can load, written as the earlier run ran:
    its spec at *ran_at*, and its events carrying *pinned* (or no pin)."""
    from softae.core.autonomous_wiring import build_optimizer, serialize_campaign_spec
    from softae.core.campaign_spec_io import load_campaign_spec

    ran = lt.substitute_measure_temp(load_campaign_spec(spec_file), ran_at)
    with DataStore(project_dir) as store:
        store.save_campaign_checkpoint(
            ran.name, iteration=0, run_id=_EARLIER, loop_state="EXECUTING",
            spec_json=serialize_campaign_spec(ran),
            optimizer_json=json.dumps(build_optimizer(ran).to_dict()))
        run_dir = store.run_dir(_EARLIER)
    run_dir.mkdir(parents=True, exist_ok=True)
    if pinned is not None:
        lt.record_pin(run_dir, lt.LaunchTemperature(25.0, pinned, lt.SOURCE_PROMPT,
                                                    lt.StageReading(lt.READ, 24.0, 25.0)))


def _resume_pin(project_dir):
    """The ``measurement_temp_pinned`` record of the run the resume started."""
    streams = [p for p in project_dir.rglob("events.jsonl") if p.parent.name != _EARLIER]
    assert len(streams) == 1, streams
    records = [json.loads(x) for x in streams[0].read_text(encoding="utf-8").splitlines()]
    pins = [r for r in records if r["type"] == lt.PIN_EVENT]
    assert len(pins) == 1, [r["type"] for r in records]
    return pins[0]


@pytest.fixture
def planned_spec(tmp_path):
    path = tmp_path / "lt_planned.toml"
    path.write_text(PLANNED, encoding="utf-8")
    return path


def test_campaign_resume_changed_temperature_proceeds_warns_and_pins_flag(
        tmp_path, planned_spec, writes, monkeypatch, capsys):
    """R3: pinned 28, resumed at 30. ``campaign_resume`` only warns on the
    plan digest, so the run goes ahead at 30 and pins it as the flag's."""
    monkeypatch.setattr("sys.stdin", None)
    project_dir = tmp_path / "proj"
    _real_checkpoint(project_dir, planned_spec, ran_at=28.0, pinned=28.0)
    rc = cli.main(["resume", str(planned_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--measure-temp-c", "30", "--project", str(project_dir)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert _PLAN_WARNING in out
    assert 30.0 in writes and 28.0 not in writes
    pin = _resume_pin(project_dir)
    assert (pin["file_value_C"], pin["value_used_C"], pin["source"]) == (25.0, 30.0, "flag")


def test_campaign_resume_at_pinned_temperature_no_warning_pins_resumed_pin(
        tmp_path, planned_spec, writes, monkeypatch, capsys):
    """The control for the warning: resumed at the pin, the digests agree."""
    monkeypatch.setattr("sys.stdin", None)
    project_dir = tmp_path / "proj"
    _real_checkpoint(project_dir, planned_spec, ran_at=28.0, pinned=28.0)
    rc = cli.main(["resume", str(planned_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--project", str(project_dir)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert "using 28 C (resumed-pin; nothing asked)" in out and _PLAN_WARNING not in out
    assert _resume_pin(project_dir)["source"] == lt.SOURCE_PIN


def test_campaign_resume_earlier_run_unpinned_file_value_no_warning(
        tmp_path, planned_spec, writes, monkeypatch, capsys):
    """R3: an earlier run with no pin (it predates the prompt) ran at the file's
    25 C; the resume says so, uses 25 C, and the digest matches — no warning."""
    monkeypatch.setattr("sys.stdin", None)
    project_dir = tmp_path / "proj"
    _real_checkpoint(project_dir, planned_spec, ran_at=25.0, pinned=None)
    rc = cli.main(["resume", str(planned_spec), "--mock", "--yes", "--head-up",
                   "--re-untied", "--project", str(project_dir)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert "no `measurement_temp_pinned` found" in out
    assert "using 25 C (file; nothing asked)" in out and _PLAN_WARNING not in out
    pin = _resume_pin(project_dir)
    assert (pin["value_used_C"], pin["source"]) == (25.0, "file")


def test_campaign_check_flag_substitutes_never_reads_or_prompts(
        campaign_spec, monkeypatch, capsys):
    monkeypatch.setattr(lt, "read_stage", _never)
    monkeypatch.setattr("builtins.input", _never)
    rc = cli.main(["check", str(campaign_spec), "--measure-temp-c", "30"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert "baseline: T 30 °C" in out and "not_read" in out


def test_campaign_check_bad_flag_exit_usage(campaign_spec, capsys):
    assert cli.main(["check", str(campaign_spec), "--measure-temp-c", "nan"]) == \
        cli.EXIT_USAGE
    assert "not a finite" in capsys.readouterr().out


# ── softae-campaign-adopt run ────────────────────────────────────────────────

def _pin(store, run_id, value):
    lt.record_pin(store.run_dir(run_id),
                  lt.LaunchTemperature(25.0, value, lt.SOURCE_PROMPT,
                                       lt.StageReading(lt.READ, 24.0, 25.0)))


def _adopt(spec_path, project, run_id, *extra):
    return adopt_cli.main(["run", str(spec_path), "--project", str(project), "--run",
                           run_id, "--mock", "--yes", *extra])


def _adopt_run(store):
    rows = [r for r in store.query_runs() if r["workflow_mode"] == adopt_core.ADOPT_MODE]
    assert len(rows) == 1
    return rows[0]["run_id"]


def test_adopt_default_is_interrupted_runs_pin_and_plan_carries_it(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", None)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        _pin(store, dead, 30.0)
    rc = _adopt(spec_path, project, dead)
    out = capsys.readouterr().out
    assert rc == adopt_cli.EXIT_OK, out
    assert "using 30 C (resumed-pin; nothing asked)" in out
    assert out.index("Measurement temperature") < out.index("Adopt run ")
    assert "Conditions: equilibrate (30 °C" in out
    with DataStore(project) as store:
        events = _events(store, _adopt_run(store))
    started = next(e for e in events if e["type"] == "conditions_approach_started")
    assert started["temp_setpoint_C"] == 30.0
    pin = next(e for e in events if e["type"] == lt.PIN_EVENT)
    assert (pin["value_used_C"], pin["source"]) == (30.0, lt.SOURCE_PIN)


def test_adopt_without_pin_flag_used_and_absence_said(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", None)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    rc = _adopt(spec_path, project, dead, "--measure-temp-c", "28")
    out = capsys.readouterr().out
    assert rc == adopt_cli.EXIT_OK, out
    assert "no `measurement_temp_pinned` found" in out
    with DataStore(project) as store:
        events = _events(store, _adopt_run(store))
    started = next(e for e in events if e["type"] == "conditions_approach_started")
    assert started["temp_setpoint_C"] == 28.0


def test_adopt_terminal_prompt_precedes_plan_head_and_confirm(
        spec, spec_path, project, session, monkeypatch):
    from softae.drivers import factory
    from softae.drivers.mock_factory import create_mock_manager

    log, replies = session
    replies["temp"] = "31"
    # Not --mock, so the terminal is asked (as its head is); the manager is a mock.
    monkeypatch.setattr(factory, "create_manager",
                        lambda mock=False: create_mock_manager(config={}))
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    rc = adopt_cli.main(["run", str(spec_path), "--project", str(project), "--run", dead])
    assert rc == adopt_cli.EXIT_DECLINED
    assert _asks(log) == ["temp", "head", "jumper", "confirm"]
    assert "Adopt run " not in _out_before(log, "temp")
    assert "Conditions: equilibrate (31 °C" in _out_before(log, "head")


def test_adopt_refused_plan_asks_nothing(spec, spec_path, project, session, monkeypatch):
    from softae.drivers import factory
    from softae.drivers.mock_factory import create_mock_manager

    log, _replies = session
    monkeypatch.setattr(factory, "create_manager",
                        lambda mock=False: create_mock_manager(config={}))
    monkeypatch.setattr(lt, "read_stage", _never)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec, skip=("uuid",))
    rc = adopt_cli.main(["run", str(spec_path), "--project", str(project), "--run", dead])
    assert rc == adopt_cli.EXIT_DECLINED and _asks(log) == []


# ── softae-campaign-handcast measure / read ──────────────────────────────────

@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def hc_project(tmp_path):
    path = tmp_path / "hc_proj"
    with DataStore(path) as store:
        make_board(store)
    return path


def _sheet(tmp_path):
    return write_sheet(tmp_path / "s.toml", sheet_text(wells=PLAIN_WELLS))


def _hc_runs(project):
    with DataStore(project) as store:
        rows = store.query_runs()
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["workflow_mode"], []).append(r)
    return out


def test_handcast_measure_flag_page_and_both_runs_pinned(
        tmp_path, chemistry, hc_project, fake_settle, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", None)
    rc = handcast_cli.main(["measure", str(_sheet(tmp_path)), "--project", str(hc_project),
                            "--mock", "--yes", "--head-up", "--re-untied",
                            "--measure-temp-c", "30"])
    out = capsys.readouterr().out
    assert rc == handcast_cli.EXIT_OK, out
    assert out.index("Measurement temperature") < out.index("Hand cast ")
    assert "conditions equilibrate (30 °C" in out and "T 27 °C" not in out
    runs = _hc_runs(hc_project)
    run_a = runs[HANDCAST_MODE][0]["run_id"]
    run_b = runs[adopt_core.ADOPT_MODE][0]["run_id"]
    with DataStore(hc_project) as store:
        events_a, events_b = _events(store, run_a), _events(store, run_b)
    started = next(e for e in events_b if e["type"] == "conditions_approach_started")
    assert started["temp_setpoint_C"] == 30.0
    for events in (events_a, events_b):
        pin = next(e for e in events if e["type"] == lt.PIN_EVENT)
        assert (pin["value_used_C"], pin["file_value_C"]) == (30.0, 27.0)


def test_handcast_measure_equal_to_sheet_cure_refused(
        tmp_path, chemistry, hc_project, monkeypatch, capsys):
    # The spec's own cure is taken out, so only the sheet's report can refuse 95.
    monkeypatch.setattr(lt, "cure_temperatures", lambda _spec, catalog=None: [])
    # Past the refusal, fail at once rather than run a whole measure on real sleeps.
    monkeypatch.setattr(handcast_cli, "_unfinished_runs", _never)
    monkeypatch.setattr("sys.stdin", None)
    rc = handcast_cli.main(["measure", str(_sheet(tmp_path)), "--project", str(hc_project),
                            "--mock", "--yes", "--head-up", "--measure-temp-c", "95"])
    assert rc == handcast_cli.EXIT_USAGE
    assert "equals the cure" in capsys.readouterr().out
    assert _hc_runs(hc_project) == {}


def test_handcast_read_default_is_run_as_pin(
        tmp_path, chemistry, hc_project, fake_settle, monkeypatch, capsys):
    original = MockTempController.connect

    async def _stuck(self):
        await original(self)
        self.never_arrives = True

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    monkeypatch.setattr("sys.stdin", None)
    sheet = _sheet(tmp_path)
    assert handcast_cli.main(["measure", str(sheet), "--project", str(hc_project), "--mock",
                              "--yes", "--head-up", "--re-untied",
                              "--measure-temp-c", "30"]) == \
        handcast_cli.EXIT_FAILED
    run_a = _hc_runs(hc_project)[HANDCAST_MODE][0]["run_id"]
    monkeypatch.setattr(MockTempController, "connect", original)
    capsys.readouterr()
    rc = handcast_cli.main(["read", str(sheet), "--project", str(hc_project), "--run", run_a,
                            "--mock", "--yes", "--head-up", "--re-untied"])
    out = capsys.readouterr().out
    assert rc == handcast_cli.EXIT_OK, out
    assert "using 30 C (resumed-pin; nothing asked)" in out
    done = next(r for r in _hc_runs(hc_project)[adopt_core.ADOPT_MODE]
                if r["status"] == "done")
    with DataStore(hc_project) as store:
        events = _events(store, done["run_id"])
    started = next(e for e in events if e["type"] == "conditions_approach_started")
    assert started["temp_setpoint_C"] == 30.0


def test_handcast_terminal_prompt_precedes_page_head_and_confirm(
        tmp_path, chemistry, hc_project, session):
    log, replies = session
    replies["temp"] = "30"
    rc = handcast_cli.main(["measure", str(_sheet(tmp_path)), "--project", str(hc_project),
                            "--mock"])
    assert rc == handcast_cli.EXIT_DECLINED
    assert _asks(log) == ["temp", "head", "jumper", "final"]
    assert "Hand cast " not in _out_before(log, "temp")
    assert "conditions equilibrate (30 °C" in _out_before(log, "head")
    assert _hc_runs(hc_project) == {}
