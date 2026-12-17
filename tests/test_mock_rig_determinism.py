"""The mock humidity drivers draw their noise from a private, seeded generator.

Fix wave 2026-12, item 14: ``MockRHController`` and ``MockHTSensor`` used to draw
from the module-global ``random``. That noise reaches the settle's RH-stability
gate through the conditions rows, so a settle's round count — and the verdict of
``test_adopt_settle_paused_seconds_do_not_count_toward_min_hold`` — depended on
whatever global RNG state earlier tests left behind. These tests pin the three
properties the fix has to keep together: a seed fixes the trace, the global
generator cannot move it, and the noise is still there at its old magnitude.

The RH mock relaxes toward its setpoint on the wall clock, so every RH trace here
runs on a frozen clock: with ``dt == 0`` its readings are pure noise, which both
makes the trace a function of the generator alone and lets the noise magnitude
be read off the increments exactly.
"""

from __future__ import annotations

import random
import statistics
from types import SimpleNamespace

import pytest

from softae.drivers import mock_rh_controller as rh_mod
from softae.drivers.mock_ht_sensor import MockHTSensor
from softae.drivers.mock_rh_controller import MockRHController


@pytest.fixture(autouse=True)
def _restore_global_random():
    """These tests re-seed the global generator; hand later tests back the state they had."""
    state = random.getstate()
    yield
    random.setstate(state)


@pytest.fixture
def frozen_clock(monkeypatch):
    """Freeze the RH mock's wall clock so its relaxation term is exactly zero."""
    monkeypatch.setattr(rh_mod, "_time", SimpleNamespace(time=lambda: 1_000.0))


def _rh_trace(ctrl: MockRHController, n: int = 200) -> list:
    ctrl.set_setpoint(22.0)
    ctrl.start()
    ctrl.wait(tol=2.0)
    readings = [ctrl.get_TH() for _ in range(n)]
    return readings + [sample[1] for sample in ctrl.get_data()]


def _ht_trace(sensor: MockHTSensor, n: int = 200) -> list:
    return [sensor.get_TH() for _ in range(n)] + [sensor._temp, sensor._humidity]


def _increments(values: list[float]) -> list[float]:
    return [b - a for a, b in zip(values, values[1:])]


# ── same seed, same trace ────────────────────────────────────────────────────

def test_mock_rh_same_seed_same_trace(frozen_clock):
    assert _rh_trace(MockRHController(seed=7)) == _rh_trace(MockRHController(seed=7))


def test_mock_rh_different_seeds_different_trace(frozen_clock):
    assert _rh_trace(MockRHController(seed=7)) != _rh_trace(MockRHController(seed=8))


def test_mock_rh_config_sim_seed_same_trace_as_constructor_seed(frozen_clock):
    by_config = MockRHController(config={"sim_seed": 11})
    assert by_config.sim_seed == 11
    assert _rh_trace(by_config) == _rh_trace(MockRHController(seed=11))


def test_mock_ht_same_seed_same_trace():
    assert _ht_trace(MockHTSensor(seed=7)) == _ht_trace(MockHTSensor(seed=7))


def test_mock_ht_config_sim_seed_same_trace_as_constructor_seed():
    assert (_ht_trace(MockHTSensor(config={"sim_seed": 11}))
            == _ht_trace(MockHTSensor(seed=11)))


# ── the global generator cannot move a trace ─────────────────────────────────

def test_mock_rh_default_construction_global_seed_irrelevant(frozen_clock):
    """The case the flaky settle test hit: default-constructed, global state varied."""
    traces = []
    for global_seed in (1, 4, 8):
        random.seed(global_seed)
        traces.append(_rh_trace(MockRHController()))
    assert traces[0] == traces[1] == traces[2]


def test_mock_ht_default_construction_global_seed_irrelevant():
    traces = []
    for global_seed in (1, 4, 8):
        random.seed(global_seed)
        traces.append(_ht_trace(MockHTSensor()))
    assert traces[0] == traces[1] == traces[2]


def test_mock_rh_and_ht_global_random_never_drawn(frozen_clock, monkeypatch):
    """Stronger than the seed sweep: the module-level functions are not called at all."""
    def _forbidden(*_a, **_k):
        raise AssertionError("a mock drew from the global random generator")

    for name in ("gauss", "random", "uniform", "normalvariate"):
        monkeypatch.setattr(random, name, _forbidden)
    _rh_trace(MockRHController())
    _ht_trace(MockHTSensor())


def test_mock_manager_rh_and_ht_global_seed_irrelevant(frozen_clock):
    """The default reaches the instances the shared mock factory builds."""
    from softae.drivers.mock_factory import create_mock_manager

    traces = []
    for global_seed in (1, 4):
        random.seed(global_seed)
        manager = create_mock_manager(config={})
        traces.append((_rh_trace(manager.get("rh_controller")),
                       _ht_trace(manager.get("ht_sensor"))))
    assert traces[0] == traces[1]


# ── the noise is still there, at its old magnitude ───────────────────────────

def test_mock_rh_running_noise_present_magnitude_unchanged(frozen_clock):
    ctrl = MockRHController()
    rh = _rh_trace(ctrl, n=4_000)[4_000:]
    steps = _increments(rh)
    assert statistics.pstdev(steps) == pytest.approx(0.2, rel=0.1)
    assert abs(statistics.fmean(steps)) < 0.02


def test_mock_rh_wait_noise_present_and_inside_band():
    ctrl = MockRHController()
    landed = []
    for _ in range(500):
        ctrl.wait(target=22.0, tol=2.0)
        landed.append(ctrl._rh)
    assert statistics.pstdev(landed) == pytest.approx(0.6, rel=0.15)
    assert all(abs(v - 22.0) <= 2.0 for v in landed)


def test_mock_ht_noise_present_magnitude_unchanged():
    sensor = MockHTSensor()
    temps, hums = [], []
    for _ in range(1_000):
        sensor.get_TH()
        temps.append(sensor._temp)
        hums.append(sensor._humidity)
    assert statistics.pstdev(_increments(temps)) == pytest.approx(0.1, rel=0.1)
    assert statistics.pstdev(_increments(hums)) == pytest.approx(0.3, rel=0.1)
