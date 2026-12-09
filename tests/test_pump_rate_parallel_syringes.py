"""The pump rate on a parallel-syringe channel is the channel rate, divided on send.

Spec: ``docs/SubAgent docs/pump_rate_parallel_syringes_spec.md`` (operator ruling
2026-12-09). The pump runs one program for all of a channel's syringes, so it is
sent the per-syringe share of the rate exactly as it is sent the per-syringe
share of the volume. ``max_rate`` / ``min_rate`` limit the value sent. Halt bytes
do not move at any count.

No hardware: the real driver runs against a mocked ``pyvisa`` module, as in
``tests/test_halt_pump.py``.
"""

from __future__ import annotations

import asyncio
import logging
import re
import types
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import structlog
import structlog.testing

from softae.core.dropcast_plan import split_rate
from softae.drivers.mock_syringe import MockSyringe
from softae.errors import SafetyError

#: Shipped channel layout: pumps 0 and 2 carry two syringes, pump 1 one.
COUNTS_2_1_2 = {
    "parallel_syringes": 1,
    "parallel_syringes_pump0": 2,
    "parallel_syringes_pump2": 2,
}
CONFIG = {"diameter": 14.4, "max_rate": 1000.0, "min_rate": 0.05, **COUNTS_2_1_2}


@pytest.fixture()
def real_syringe():
    """An :class:`AsyncSyringe` (counts 2 / 1 / 2) on a mocked VISA resource."""
    pv = types.ModuleType("pyvisa")
    mock_inst = MagicMock()
    mock_rm = MagicMock()
    mock_rm.open_resource.return_value = mock_inst
    pv.ResourceManager = MagicMock(return_value=mock_rm)

    with patch.dict("sys.modules", {"pyvisa": pv}):
        from softae.drivers.async_syringe import AsyncSyringe

        syr = AsyncSyringe(config=dict(CONFIG))
        asyncio.run(syr.connect())
    return syr, mock_inst


@pytest.fixture()
def mock_syringe():
    syr = MockSyringe(config=dict(CONFIG))
    asyncio.run(syr.connect())
    return syr


def _writes(mock_inst) -> list[str]:
    return [call.args[0] for call in mock_inst.write.call_args_list]


def _wire_value(writes: list[str], pump_id: int, field: str) -> float:
    """The number written in ``{pump_id}{field} <value> ul...`` (last such write)."""
    pattern = re.compile(rf"^{pump_id}{field} ([0-9.eE+-]+) ul")
    values = [float(m.group(1)) for w in writes if (m := pattern.match(w))]
    assert values, f"no {field} write for pump {pump_id} in {writes}"
    return values[-1]


def _assert_counts_2_1_2(syr) -> None:
    assert [syr._parallel_count(p) for p in (0, 1, 2)] == [2, 1, 2]


@contextmanager
def _capture_logs_every_level():
    """``capture_logs`` with the level filter pinned open, then restored.

    ``capture_logs`` swaps the processors but not ``wrapper_class``, and every
    tool ``main()`` leaves ``configure_logging``'s INFO filter in place. The
    mock logs ``mock_pump`` at ``debug``, so after any such test the event is
    dropped before it reaches the capture and the list comes back empty.
    """
    saved = structlog.get_config()
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG))
    try:
        with structlog.testing.capture_logs() as logs:
            yield logs
    finally:
        structlog.configure(**saved)


# ── Wire bytes ───────────────────────────────────────────────────────────────

def test_single_pump_two_syringes_sends_half_rate_and_half_volume(real_syringe):
    syr, inst = real_syringe
    assert syr._parallel_count(0) == 2

    syr.single_pump(1000, 0, 200.0, 10.0)

    writes = _writes(inst)
    assert "0irate 100.0 ul/min" in writes
    assert "0tvolume 5.0 ul" in writes


def test_single_pump_one_syringe_writes_head_bytes(real_syringe):
    """At n = 1 the program is exactly what HEAD wrote: no factor anywhere."""
    syr, inst = real_syringe
    assert syr._parallel_count(1) == 1

    syr.single_pump(1000, 1, 200.0, 10.0)

    assert _writes(inst) == [
        "1 svolume 1000 ml",
        "1diameter 14.4",
        "1irate 200.0 ul/min",
        "1tvolume 10.0 ul",
        "1irun",
    ]


def test_single_pump_per_pump_counts_each_pump_uses_own_count(real_syringe):
    syr, inst = real_syringe
    _assert_counts_2_1_2(syr)

    for pump_id in (0, 1, 2):
        syr.single_pump(1000, pump_id, 300.0, 12.0)

    writes = _writes(inst)
    assert [_wire_value(writes, p, "irate") for p in (0, 1, 2)] == [150.0, 300.0, 150.0]
    assert [_wire_value(writes, p, "tvolume") for p in (0, 1, 2)] == [6.0, 12.0, 6.0]


def test_effective_rate_and_volume_share_one_count(mock_syringe):
    """One count lookup serves both helpers: a runtime change moves both."""
    syr = mock_syringe
    assert syr._parallel_count(1) == 1
    syr.set_parallel_syringes(4, pump_id=1)

    assert syr.effective_per_syringe_rate(100.0, 1) == pytest.approx(25.0)
    assert syr.effective_per_syringe_volume(100.0, 1) == pytest.approx(25.0)


# ── Validation is on the sent rate ───────────────────────────────────────────

def test_validate_rate_between_max_and_twice_max_passes_at_two_refuses_at_one(
    real_syringe,
):
    syr, inst = real_syringe
    _assert_counts_2_1_2(syr)
    channel_rate = 1500.0
    assert syr._max_rate < channel_rate < 2 * syr._max_rate

    syr.single_pump(1000, 0, channel_rate, 10.0)          # sent 750: passes
    assert _wire_value(_writes(inst), 0, "irate") == 750.0

    with pytest.raises(SafetyError, match="exceeds max"):
        syr.single_pump(1000, 1, channel_rate, 10.0)      # sent 1500: refused


def test_validate_rate_between_min_and_twice_min_refuses_at_two_passes_at_one(
    real_syringe,
):
    syr, inst = real_syringe
    _assert_counts_2_1_2(syr)
    channel_rate = 0.08
    assert syr._min_rate < channel_rate < 2 * syr._min_rate

    with pytest.raises(SafetyError, match="below min"):
        syr.single_pump(1000, 0, channel_rate, 10.0)      # sent 0.04: refused
    assert _writes(inst) == []                             # nothing reached the pump

    syr.single_pump(1000, 1, channel_rate, 10.0)          # sent 0.08: passes
    assert _wire_value(_writes(inst), 1, "irate") == 0.08


def test_validate_refusal_at_two_names_commanded_sent_and_count(real_syringe):
    syr, _ = real_syringe
    assert syr._parallel_count(2) == 2

    with pytest.raises(SafetyError) as exc_info:
        syr.single_pump(1000, 2, 3000.0, 10.0)

    message = str(exc_info.value)
    assert "3000.0 µL/min commanded" in message
    assert "1500.0 µL/min sent" in message
    assert "2 parallel syringes" in message


def test_validate_single_pump_without_sent_rate_checks_commanded_rate(mock_syringe):
    """Direct callers that pass no ``sent_rate`` keep HEAD's meaning (n = 1)."""
    syr = mock_syringe
    assert syr._parallel_count(0) == 2
    channel_rate = 1500.0
    assert syr._max_rate < channel_rate

    with pytest.raises(SafetyError, match="exceeds max"):
        syr._validate_single_pump(1000, channel_rate, 10.0, 0)
    syr._validate_single_pump(1000, channel_rate, 10.0, 0, sent_rate=750.0)


# ── Equal duration across pumps with different counts ───────────────────────

def test_split_rate_cast_counts_2_1_2_every_pump_runs_equal_duration(real_syringe):
    """A proportional cast co-flows: every pump's program runs ``V_i / R_i``."""
    syr, inst = real_syringe
    _assert_counts_2_1_2(syr)
    volumes = [30.0, 10.0, 20.0]
    rates = split_rate(120.0, volumes)

    for pump_id, (vol, rate) in enumerate(zip(volumes, rates)):
        syr.single_pump(1000, pump_id, rate, vol)

    writes = _writes(inst)
    durations = [
        _wire_value(writes, p, "tvolume") / _wire_value(writes, p, "irate")
        for p in (0, 1, 2)
    ]
    assert durations == pytest.approx([sum(volumes) / 120.0] * 3)


# ── Mock parity ──────────────────────────────────────────────────────────────

def test_mock_single_pump_records_same_sent_rate_as_real_wire(
    real_syringe, mock_syringe
):
    syr, inst = real_syringe
    _assert_counts_2_1_2(syr)
    _assert_counts_2_1_2(mock_syringe)

    with _capture_logs_every_level() as logs:
        for pump_id in (0, 1, 2):
            mock_syringe.single_pump(1000, pump_id, 300.0, 12.0)
    for pump_id in (0, 1, 2):
        syr.single_pump(1000, pump_id, 300.0, 12.0)

    mock_sent = {e["ID"]: e["rate_sent"] for e in logs if e["event"] == "mock_pump"}
    writes = _writes(inst)
    assert mock_sent == {p: _wire_value(writes, p, "irate") for p in (0, 1, 2)}


def test_mock_single_pump_two_syringes_delay_uses_sent_rate(mock_syringe):
    """Simulated run time is ``V / R``, not ``V / (n R)``."""
    assert mock_syringe._parallel_count(0) == 2
    slept: list[float] = []
    with patch("time.sleep", side_effect=slept.append):
        mock_syringe.single_pump(1000, 0, 1200.0, 1.0)   # 1 µL at 1200 µL/min

    assert slept == [pytest.approx(1.0 / 1200.0 * 60)]   # 0.05 s, under the cap


def test_mock_single_pump_two_syringes_dispensed_accounting_unchanged(mock_syringe):
    assert mock_syringe._parallel_count(0) == 2
    mock_syringe.single_pump(1000, 0, 200.0, 10.0)
    assert mock_syringe._dispensed[0] == pytest.approx(5.0)


# ── Halt is untouched ───────────────────────────────────────────────────────

def test_halt_pump_two_syringes_rate_is_not_divided(real_syringe):
    syr, inst = real_syringe
    assert syr._parallel_count(0) == 2

    syr.halt_pump(0)

    assert _writes(inst) == [
        "0 svolume 1000 ml",
        "0diameter 14.4",
        "0irate 0.1 ul/min",
        "0tvolume 0.0005 ul",
        "0irun",
    ]


# ── Log events ──────────────────────────────────────────────────────────────

def test_syringe_pump_log_two_syringes_carries_both_rates_and_count(real_syringe):
    syr, _ = real_syringe
    assert syr._parallel_count(0) == 2

    with _capture_logs_every_level() as logs:
        syr.single_pump(1000, 0, 200.0, 10.0)

    (event,) = [e for e in logs if e["event"] == "syringe_pump"]
    assert event["rate"] == 200.0
    assert event["rate_sent"] == 100.0
    assert event["vol"] == 10.0
    assert event["vol_sent"] == 5.0
    assert event["parallel_syringes"] == 2


def test_syringe_pump_log_one_syringe_keeps_head_fields(real_syringe):
    syr, _ = real_syringe
    assert syr._parallel_count(1) == 1

    with _capture_logs_every_level() as logs:
        syr.single_pump(1000, 1, 200.0, 10.0)

    (event,) = [e for e in logs if e["event"] == "syringe_pump"]
    assert (event["rate"], event["vol"], event["diameter"]) == (200.0, 10.0, 14.4)
    assert (event["rate_sent"], event["vol_sent"]) == (200.0, 10.0)


def test_mock_pump_log_two_syringes_carries_both_rates_and_count(mock_syringe):
    assert mock_syringe._parallel_count(0) == 2

    with _capture_logs_every_level() as logs:
        mock_syringe.single_pump(1000, 0, 200.0, 10.0)

    (event,) = [e for e in logs if e["event"] == "mock_pump"]
    assert event["rate"] == 200.0
    assert event["rate_sent"] == 100.0
    assert event["vol"] == 5.0                # per-syringe, as at HEAD
    assert event["vol_sent"] == 5.0
    assert event["requested_vol"] == 10.0
    assert event["parallel_syringes"] == 2
