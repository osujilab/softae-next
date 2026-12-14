"""Head line prime before the head question (F7).

Spec: ``docs/SubAgent docs/head_line_prime_spec.md``. No hardware: the real
driver runs against a fake ``nidaqmx`` module injected into ``sys.modules``, and
everything else runs on ``MockSyringe`` or a recording stand-in.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from softae.core import hardware_safety, head_line, run_lock
from softae.core.head_line import (
    PRIME_EVENT,
    SKIPPED_ANSWER_PRECEDES_PRIME,
    SKIPPED_FOREIGN_HOLDER,
    SKIPPED_NOT_ARMED,
    UNSUPPORTED,
    prime_failed,
    prime_head_line,
    prime_log_level,
)
from softae.drivers import async_syringe
from softae.drivers.async_syringe import HEAD_PRIME_SETTLE_S, AsyncSyringe
from softae.drivers.mock_factory import create_mock_manager
from softae.drivers.mock_syringe import MockSyringe
from softae.errors import CommunicationError
from softae.tools import campaign as cli
from softae.tools import campaign_adopt as adopt_cli

CHANNEL = "Dev1/port0/line0:7"


# ── fakes ────────────────────────────────────────────────────────────────────


class _FakeTask:
    """Records every DAQ call into a shared log, in order."""

    def __init__(self, log: list, fail_on: str | None):
        self._log = log
        self._fail_on = fail_on
        self.do_channels = self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._log.append(("close",))
        return False

    def add_do_chan(self, channel):
        self._log.append(("chan", channel))

    def write(self, value):
        if self._fail_on == "write":
            raise RuntimeError("DAQmx -200220: device not found")
        self._log.append(("write", value))


class _DaqLog(list):
    """The ordered DAQ call log; ``fail_on`` makes the fake raise at that call."""

    fail_on: str | None = None


@pytest.fixture
def daq(monkeypatch):
    """A fake ``nidaqmx`` plus a non-sleeping ``time``; yields the shared call log."""
    log = _DaqLog()

    def _task():
        if log.fail_on == "open":
            raise RuntimeError("DAQmx -50103: resource reserved")
        return _FakeTask(log, log.fail_on)

    monkeypatch.setitem(sys.modules, "nidaqmx", SimpleNamespace(Task=_task))
    monkeypatch.setattr(async_syringe, "time",
                        SimpleNamespace(sleep=lambda s: log.append(("sleep", s))))
    return log


@pytest.fixture(autouse=True)
def lock_scope(tmp_path, monkeypatch):
    """A private rig-lock scope per test, so nothing here sees the operator's lock."""
    scope = tmp_path / "lockscope"
    scope.mkdir()
    monkeypatch.setattr(run_lock, "DEFAULT_SCOPE", scope)
    return scope


def _set_armed(monkeypatch, armed: bool) -> None:
    # Patched rather than read from the environment, so an operator's shell that
    # exported the arming variable cannot flip what these tests prove.
    monkeypatch.setattr(hardware_safety, "hardware_is_armed", lambda: armed)


@pytest.fixture
def armed(monkeypatch):
    _set_armed(monkeypatch, True)


@pytest.fixture
def unarmed(monkeypatch):
    _set_armed(monkeypatch, False)


def _writes(log) -> list:
    return [entry[1] for entry in log if entry[0] == "write"]


class _Tty:
    def isatty(self):
        return True


class _RecordingSyringe:
    """Stand-in syringe that records prime and registration into a shared order."""

    def __init__(self, order: list, outcome: str = "driven_low"):
        self.order = order
        self.outcome = outcome
        self.is_up = None

    def prime_head_line(self):
        self.order.append("prime")
        return self.outcome

    def set_head_state(self, is_up):
        self.order.append("register")
        self.is_up = is_up


def _manager_for(syringe):
    # No ``names``: probe_motion cannot enumerate it, so it reads as NOT simulated.
    return SimpleNamespace(get=lambda _name: syringe)


def _asking(monkeypatch, order: list, reply: str) -> None:
    def _input(prompt):
        order.append("ask")
        order.append(prompt)
        return reply
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr("builtins.input", _input)


def _never_ask(monkeypatch) -> None:
    def _input(_prompt):
        raise AssertionError("asked the head question")
    monkeypatch.setattr("builtins.input", _input)


# ── the real driver, against a fake DAQ ──────────────────────────────────────


class TestAsyncSyringePrime:
    def test_prime_drives_one_low_on_the_configured_channel_and_keeps_belief(self, daq):
        syr = AsyncSyringe(config={"head_channel": CHANNEL})
        syr.set_head_state(False)

        assert syr.prime_head_line() == "driven_low"

        assert daq == [("chan", CHANNEL), ("write", 0),
                       ("sleep", HEAD_PRIME_SETTLE_S), ("close",)]
        assert syr.is_head_up() is False

    def test_prime_without_a_channel_drives_nothing(self, daq):
        syr = AsyncSyringe(config={})
        assert syr.prime_head_line() == "no_channel"
        assert daq == []
        assert syr.is_head_up() is True

    def test_prime_without_nidaqmx_reports_it(self, daq, monkeypatch):
        monkeypatch.setitem(sys.modules, "nidaqmx", None)  # import raises ImportError
        syr = AsyncSyringe(config={"head_channel": CHANNEL})
        assert syr.prime_head_line() == "no_nidaqmx"
        assert syr.is_head_up() is True

    @pytest.mark.parametrize("fail_on", ["open", "write"])
    def test_prime_on_a_failing_daq_returns_failed_and_does_not_raise(self, daq, fail_on):
        daq.fail_on = fail_on
        syr = AsyncSyringe(config={"head_channel": CHANNEL})

        outcome = syr.prime_head_line()

        assert prime_failed(outcome), outcome
        assert "DAQmx" in outcome
        assert syr.is_head_up() is True

    def test_head_flip_still_writes_zero_one_zero_and_toggles_belief(self, daq):
        syr = AsyncSyringe(config={"head_channel": CHANNEL})
        syr.head_flip()
        assert _writes(daq) == [0, 1, 0]
        assert syr.is_head_up() is False

    def test_head_flip_on_a_failing_daq_still_raises(self, daq):
        daq.fail_on = "write"
        syr = AsyncSyringe(config={"head_channel": CHANNEL})
        with pytest.raises(CommunicationError):
            syr.head_flip()
        assert syr.is_head_up() is True


# ── the mock's simulated line ────────────────────────────────────────────────


def _mock(line_high: bool) -> MockSyringe:
    return MockSyringe(config={"head_line_high": line_high})


class TestMockHeadLine:
    def test_unprimed_first_flip_on_a_high_line_moves_twice_and_belief_diverges(self):
        """The control: the defect this build exists for, reproduced."""
        syr = _mock(line_high=True)
        syr.head_flip()
        assert syr._physical_head_up is True       # two edges: back where it was
        assert syr.is_head_up() is False           # belief says it moved
        assert syr._physical_head_up != syr.is_head_up()

    def test_primed_high_line_moves_once_then_every_flip_is_single(self):
        syr = _mock(line_high=True)

        assert syr.prime_head_line() == "mock"
        assert syr._physical_head_up is False      # the prime's own edge
        assert syr.is_head_up() is True            # belief untouched by the prime

        syr.set_head_state(syr._physical_head_up)  # the operator registers what they see
        for _ in range(3):
            before = syr._physical_head_up
            syr.head_flip()
            assert syr._physical_head_up is (not before)
            assert syr.is_head_up() is syr._physical_head_up

    def test_low_line_default_prime_moves_nothing(self):
        syr = MockSyringe()
        syr.prime_head_line()
        assert syr._physical_head_up is True
        syr.head_flip()
        assert syr._physical_head_up is False and syr.is_head_up() is False


# ── core.head_line ───────────────────────────────────────────────────────────


def _foreign_lock(what: str = "campaign:phase_map:run_042") -> None:
    """A live lock held by another machine (a foreign host always reads as alive)."""
    data = dict(pid=os.getpid() + 1, what=what, started_at="2026-12-11T09:00:00+00:00",
                host="some-other-machine", log_path="")
    path = run_lock.lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class TestCorePrime:
    def test_mock_manager_outcome_passes_through(self):
        assert prime_head_line(create_mock_manager(config={})) == {"outcome": "mock"}

    def test_syringe_without_the_method_is_unsupported(self):
        result = prime_head_line(_manager_for(SimpleNamespace()))
        assert result["outcome"] == UNSUPPORTED

    def test_manager_without_a_syringe_is_unsupported(self):
        def _missing(_name):
            raise KeyError("syringe")
        result = prime_head_line(SimpleNamespace(get=_missing))
        assert result["outcome"] == UNSUPPORTED

    def test_a_raising_prime_becomes_failed_not_an_exception(self, armed):
        def _boom():
            raise RuntimeError("line stuck")
        result = prime_head_line(_manager_for(SimpleNamespace(prime_head_line=_boom)))
        assert prime_failed(result["outcome"])
        assert "line stuck" in result["outcome"]

    def test_unarmed_real_rig_skips_and_never_calls_the_driver(self, unarmed):
        order: list = []
        result = prime_head_line(_manager_for(_RecordingSyringe(order)))
        assert result["outcome"] == SKIPPED_NOT_ARMED
        assert order == []
        assert not prime_failed(result["outcome"])   # the CLI must not decline on it

    def test_armed_real_rig_calls_the_driver(self, armed):
        order: list = []
        result = prime_head_line(_manager_for(_RecordingSyringe(order)))
        assert result == {"outcome": "driven_low"}
        assert order == ["prime"]

    def test_simulated_rig_primes_even_unarmed(self, unarmed):
        assert prime_head_line(create_mock_manager(config={})) == {"outcome": "mock"}

    def test_a_raising_arming_probe_fails_closed(self, monkeypatch):
        def _probe_raises(_manager):
            raise RuntimeError("probe exploded")
        monkeypatch.setattr(run_lock, "rig_is_simulated", _probe_raises)
        order: list = []

        result = prime_head_line(_manager_for(_RecordingSyringe(order)))

        assert result["outcome"] == SKIPPED_NOT_ARMED
        assert "probe exploded" in result["detail"]
        assert order == []

    def test_foreign_holder_skips_and_never_calls_the_driver(self, armed):
        _foreign_lock(what="campaign:phase_map:run_042")
        order: list = []

        result = prime_head_line(_manager_for(_RecordingSyringe(order)))

        assert result["outcome"] == SKIPPED_FOREIGN_HOLDER
        assert "campaign:phase_map:run_042" in result["detail"]
        assert order == []
        assert not prime_failed(result["outcome"])

    def test_own_lock_is_not_foreign_and_primes(self, armed):
        """The CLI and the owner GUI prime while holding their own claim."""
        order: list = []
        with run_lock.held_run_lock(what="campaign:own"):
            result = prime_head_line(_manager_for(_RecordingSyringe(order)))
        assert result == {"outcome": "driven_low"}
        assert order == ["prime"]

    def test_simulated_rig_primes_despite_a_foreign_holder(self, unarmed):
        _foreign_lock()
        assert prime_head_line(create_mock_manager(config={})) == {"outcome": "mock"}

    def test_a_raising_lock_probe_fails_closed(self, armed, monkeypatch):
        def _probe_raises(*_a, **_k):
            raise OSError("the lock file is on a share that went away")
        monkeypatch.setattr(run_lock, "foreign_run_lock", _probe_raises)
        order: list = []

        result = prime_head_line(_manager_for(_RecordingSyringe(order)))

        assert result["outcome"] == SKIPPED_FOREIGN_HOLDER
        assert "share that went away" in result["detail"]
        assert order == []

    def test_the_real_driver_logs_the_shared_event(self, daq):
        syr = AsyncSyringe(config={"head_channel": CHANNEL})
        with capture_logs() as logs:
            syr.prime_head_line()
        primed = [e for e in logs if e.get("event") == PRIME_EVENT]
        assert len(primed) == 1 and primed[0]["outcome"] == "driven_low"
        assert primed[0]["channel"] == CHANNEL

    def test_prime_failed_only_matches_the_failed_prefix(self):
        assert prime_failed("failed:x")
        assert not any(prime_failed(o) for o in
                       ("driven_low", "no_channel", "no_nidaqmx", "mock", UNSUPPORTED,
                        SKIPPED_NOT_ARMED, SKIPPED_FOREIGN_HOLDER,
                        SKIPPED_ANSWER_PRECEDES_PRIME))

    def test_only_a_real_or_simulated_prime_logs_below_warning(self):
        assert prime_log_level("driven_low") == logging.INFO
        assert prime_log_level("mock") == logging.INFO
        for outcome in ("no_channel", "failed:x", SKIPPED_NOT_ARMED, UNSUPPORTED):
            assert prime_log_level(outcome) == logging.WARNING


# ── the CLI head question ────────────────────────────────────────────────────


def _args(flag: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(head_up=flag == "--head-up", head_down=flag == "--head-down")


def _recorded_mock_manager(order: list):
    """A simulated manager (primes regardless of arming) whose prime is recorded."""
    manager = create_mock_manager(config={})
    syringe = manager.get("syringe")
    real_prime = syringe.prime_head_line
    syringe.prime_head_line = lambda: (order.append("prime"), real_prime())[1]
    return manager


@pytest.mark.usefixtures("armed")
class TestCliRegisterHeadState:
    def test_prime_precedes_the_prompt_and_is_printed(self, monkeypatch, capsys):
        order: list = []
        syringe = _RecordingSyringe(order)
        _asking(monkeypatch, order, "y")

        head = cli._register_head_state(_manager_for(syringe), _args())

        assert order[0] == "prime" and order[1] == "ask"
        assert "head line primed: driven_low" in capsys.readouterr().out
        assert head["line_prime"] == "driven_low"
        assert head["source"] == "prompt" and syringe.is_up is True

    def test_tty_with_a_flag_still_asks_and_the_flag_is_the_default(self, monkeypatch):
        order: list = []
        syringe = _RecordingSyringe(order)
        _asking(monkeypatch, order, "")

        head = cli._register_head_state(_manager_for(syringe), _args("--head-up"))

        assert order[:2] == ["prime", "ask"]
        assert "--head-up" in order[2] and "[Y/n]" in order[2]
        assert head["is_up"] is True
        assert head["source"] == "prompt (confirmed --head-up)"

    def test_tty_answer_different_from_the_flag_wins_and_is_recorded(self, monkeypatch):
        order: list = []
        syringe = _RecordingSyringe(order)
        _asking(monkeypatch, order, "n")

        head = cli._register_head_state(_manager_for(syringe), _args("--head-up"))

        assert head["is_up"] is False and syringe.is_up is False
        assert head["source"] == "prompt (overrode --head-up)"

    def test_failed_prime_on_a_real_rig_declines_before_asking(self, monkeypatch, capsys):
        order: list = []
        syringe = _RecordingSyringe(order, outcome="failed:RuntimeError: no device")
        monkeypatch.setattr(cli.sys, "stdin", _Tty())
        _never_ask(monkeypatch)

        assert cli._register_head_state(_manager_for(syringe), _args()) is None

        assert order == ["prime"]                  # never asked, never registered
        out = capsys.readouterr().out
        assert "failed:RuntimeError: no device" in out and "not starting" in out

    def test_failed_prime_on_a_simulated_rig_proceeds(self, monkeypatch):
        """The control for the decline: the same outcome, a mock rig, no refusal."""
        manager = create_mock_manager(config={})
        monkeypatch.setattr(manager.get("syringe"), "prime_head_line",
                            lambda: "failed:simulated")
        _asking(monkeypatch, [], "y")

        head = cli._register_head_state(manager, _args())

        assert head is not None and head["line_prime"] == "failed:simulated"


@pytest.mark.usefixtures("armed")
class TestCliNeverPrimesAfterTheAnswer:
    """A flag without a terminal is an answer that pre-dates this process (R1)."""

    def test_non_tty_flag_registers_from_the_flag_without_priming(self, monkeypatch,
                                                                   capsys):
        order: list = []
        manager = _recorded_mock_manager(order)   # a prime here would really run
        monkeypatch.setattr(cli.sys, "stdin", None)
        _never_ask(monkeypatch)

        head = cli._register_head_state(manager, _args("--head-down"))

        assert order == []
        assert head == {"head": "down", "is_up": False, "source": "--head-down",
                        "applied": True, "line_prime": SKIPPED_ANSWER_PRECEDES_PRIME}
        assert manager.get("syringe").is_head_up() is False
        assert ("head line primed: skipped_answer_precedes_prime (flag given without "
                "a terminal; the launcher is responsible for the line)"
                in capsys.readouterr().out)

    def test_no_flag_and_no_terminal_declines_without_priming(self, monkeypatch, capsys):
        """An invocation that will decline anyway must not move the head."""
        order: list = []
        monkeypatch.setattr(cli.sys, "stdin", None)
        _never_ask(monkeypatch)

        assert cli._register_head_state(_recorded_mock_manager(order), _args()) is None

        assert order == []
        out = capsys.readouterr().out
        assert "Head position unknown" in out and "head line primed" not in out


@pytest.mark.usefixtures("unarmed")
def test_cli_unarmed_real_rig_records_the_skip_and_still_asks(monkeypatch):
    order: list = []
    syringe = _RecordingSyringe(order)
    _asking(monkeypatch, order, "y")

    head = cli._register_head_state(_manager_for(syringe), _args())

    assert "prime" not in order and order[0] == "ask"
    assert head["line_prime"] == SKIPPED_NOT_ARMED and head["is_up"] is True


@pytest.mark.usefixtures("armed")
class TestAdoptPrimes:
    def test_adopt_terminal_path_primes_before_it_asks(self, monkeypatch):
        order: list = []
        syringe = _RecordingSyringe(order)
        _asking(monkeypatch, order, "y")

        head = adopt_cli._ask_head(_manager_for(syringe), mock=False)

        assert order[:2] == ["prime", "ask"]
        assert head["line_prime"] == "driven_low"

    def test_adopt_mock_path_is_not_asked_and_not_primed(self, monkeypatch):
        order: list = []
        monkeypatch.setattr(cli.sys, "stdin", _Tty())
        _never_ask(monkeypatch)

        head = adopt_cli._ask_head(_recorded_mock_manager(order), mock=True)

        assert order == []
        assert head["source"] == "mock (not asked)"
        assert head["line_prime"] == SKIPPED_ANSWER_PRECEDES_PRIME


# ── the GUI: E-Stop does not prime (D3) ──────────────────────────────────────


def test_emergency_stop_head_question_never_primes(qtbot, monkeypatch):
    """It asks after an emergency park; a prime there could move the head.

    Driven through the real ``_ask_head_state`` with a syringe that records any
    prime, and with the core entry point replaced by a recorder, so a prime by
    either route is caught. The retract it offers is accepted, so the path that
    does move the head is exercised too.
    """
    pytest.importorskip("PySide6.QtWidgets")
    from softae.gui.widgets import emergency_stop

    order: list = []
    syringe = _RecordingSyringe(order)
    syringe.is_connected = True
    syringe.is_head_up = lambda: syringe.is_up
    syringe.head_retract = lambda: order.append("retract")
    monkeypatch.setattr(head_line, "prime_head_line",
                        lambda _m: order.append("core-prime") or {"outcome": "mock"})
    btn = emergency_stop.EmergencyStopButton(_manager_for(syringe))
    qtbot.addWidget(btn)
    monkeypatch.setattr(btn, "_ask_head_choice", lambda: False)
    monkeypatch.setattr(btn, "_confirm_retract", lambda _is_up: True)

    btn._ask_head_state()

    assert order == ["register", "retract"]
