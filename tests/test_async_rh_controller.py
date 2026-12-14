"""PID reset on loop start — :class:`AsyncRHController` (2026-12-14 finding).

One ``simple_pid.PID`` is built at ``connect()`` and outlives every loop. It
integrates ``Ki*error*dt`` with ``dt`` measured from its previous call, so a
loop started long after connect, or restarted after an idle gap, would
integrate the whole gap and open the valve on a rail. These tests drive the
real ``simple_pid`` on an injected clock; the serial module is a fake, so no
port is opened.
"""

from __future__ import annotations

import asyncio
import functools
import time
import types
from unittest.mock import MagicMock, patch

import pytest
import simple_pid

from softae.drivers.async_rh_controller import AsyncRHController

GAINS = {"kp": 0.008, "ki": 0.0015, "kd": 0.05, "out_min": 0.01, "out_max": 1.0}
TWO_HOURS = 7200.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def rig(monkeypatch):
    """A connected controller over a fake serial port and a clocked real PID.

    ``poll_period`` is an hour so each ``start()`` produces exactly one PID
    tick before the loop parks in ``_stop_event.wait`` — the first output of a
    loop is then a deterministic function of the PID state at start.
    """
    clock = FakeClock()
    monkeypatch.setattr(simple_pid, "PID",
                        functools.partial(simple_pid.PID, time_fn=clock))

    fake_serial_mod = types.ModuleType("serial")
    port = MagicMock()
    port.is_open = True
    fake_serial_mod.Serial = MagicMock(return_value=port)

    reading = {"rh": 45.0}
    ctrl = AsyncRHController(
        name="rh_test",
        config={**GAINS, "port": "COM_FAKE", "max_rh": 90.0,
                "poll_period": 3600.0},
        rh_reader=lambda: reading["rh"],
    )
    with patch.dict("sys.modules", {"serial": fake_serial_mod}):
        asyncio.run(ctrl.connect())
    yield ctrl, port, clock, reading
    ctrl._stop_pid_loop()


def _duties(port) -> list[float]:
    return [float(c[0][0].decode()) for c in port.write.call_args_list]


def _start_and_first_duty(ctrl, port) -> float:
    """Start the loop and return the first duty it writes."""
    before = port.write.call_count
    ctrl.start()
    deadline = time.monotonic() + 5.0
    while port.write.call_count <= before:
        assert time.monotonic() < deadline, "PID loop wrote nothing"
        time.sleep(0.005)
    return _duties(port)[before]


def _fresh_output(setpoint: float, rh: float) -> float:
    """What a never-used PID with the same gains outputs for this error."""
    pid = simple_pid.PID(Kp=GAINS["kp"], Ki=GAINS["ki"], Kd=GAINS["kd"],
                         setpoint=setpoint,
                         output_limits=(GAINS["out_min"], GAINS["out_max"]))
    return pid(rh)


def test_rh_pid_first_start_long_after_connect_matches_fresh_pid(rig):
    ctrl, port, clock, reading = rig
    clock.now += TWO_HOURS              # GUI connected at launch, run starts later
    ctrl.set_setpoint(50.0)
    reading["rh"] = 45.0

    duty = _start_and_first_duty(ctrl, port)

    expected = _fresh_output(50.0, 45.0)
    assert expected < 0.1               # a small error is nowhere near a rail
    assert duty == pytest.approx(expected, abs=1e-4)


def test_rh_pid_restart_after_idle_gap_starts_fresh(rig):
    ctrl, port, clock, reading = rig
    ctrl.set_setpoint(50.0)
    _start_and_first_duty(ctrl, port)
    ctrl.stop()

    clock.now += TWO_HOURS
    ctrl.set_setpoint(40.0)
    reading["rh"] = 38.0
    duty = _start_and_first_duty(ctrl, port)

    assert duty == pytest.approx(_fresh_output(40.0, 38.0), abs=1e-4)
    assert duty < 0.1


def test_rh_pid_start_while_running_does_not_reset(rig):
    ctrl, port, clock, reading = rig
    ctrl.set_setpoint(50.0)
    _start_and_first_duty(ctrl, port)
    thread = ctrl._thread
    state = (ctrl._pid._integral, ctrl._pid._last_input,
             ctrl._pid._last_output, ctrl._pid._last_time)
    assert ctrl._pid._last_output is not None

    ctrl.start()                        # already running: must be a no-op

    assert ctrl._thread is thread
    assert (ctrl._pid._integral, ctrl._pid._last_input,
            ctrl._pid._last_output, ctrl._pid._last_time) == state


def test_rh_pid_start_after_safe_off_starts_fresh(rig):
    ctrl, port, clock, reading = rig
    ctrl.set_setpoint(50.0)
    _start_and_first_duty(ctrl, port)
    ctrl.safe_off()

    clock.now += TWO_HOURS
    ctrl.set_setpoint(40.0)
    reading["rh"] = 38.0
    duty = _start_and_first_duty(ctrl, port)

    assert duty == pytest.approx(_fresh_output(40.0, 38.0), abs=1e-4)
    assert duty < 0.1
