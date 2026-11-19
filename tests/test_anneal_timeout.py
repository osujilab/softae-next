"""Long anneals must not be aborted by a task's short hand-set timeout (P1.6)."""

from __future__ import annotations

import pytest

from softae.core.deposition_recipe import (
    ANNEAL_RAMP_ALLOWANCE_S,
    ANNEAL_TIMEOUT_MARGIN,
    anneal_approach_allowance_s,
    anneal_timeout_s,
)
from softae.drivers.async_temp_controller import (
    ANNEAL_APPROACH_TIMEOUT_S,
    ANNEAL_DESCENT_TIMEOUT_S,
)
from softae.workflows.workflow_model import WorkflowStep

#: The approach allowance a step with no declared ceilings carries: the driver's
#: longer default, since which one applies is only known once PV is read.
DEFAULT_APPROACH = max(ANNEAL_APPROACH_TIMEOUT_S, ANNEAL_DESCENT_TIMEOUT_S)


def _floor(hold: float, approach: float = DEFAULT_APPROACH) -> float:
    return hold * ANNEAL_TIMEOUT_MARGIN + ANNEAL_RAMP_ALLOWANCE_S + approach


class TestDerivedTimeout:
    def test_long_hold_raises_a_short_declared_ceiling(self):
        """The real scenario: a 4 h soft-material anneal on a 600 s task."""
        four_hours = 4 * 3600.0
        out = anneal_timeout_s({"hold_time_s": four_hours}, 600.0)
        assert out > four_hours                      # would have died at 600 s
        assert out == _floor(four_hours)

    def test_generous_declared_ceiling_is_never_reduced(self):
        assert anneal_timeout_s({"hold_time_s": 60.0}, 99_999.0) == 99_999.0

    def test_builtin_five_minute_anneal_still_fits(self):
        """The shipped 300 s hold / 600 s task must stay valid."""
        assert anneal_timeout_s({"hold_time_s": 300.0}, 600.0) >= 300.0

    @pytest.mark.parametrize("params", [{}, {"hold_time_s": 0}, {"hold_time_s": None},
                                        {"hold_time_s": "abc"}])
    def test_no_usable_hold_leaves_the_declared_value(self, params):
        assert anneal_timeout_s(params, 600.0) == 600.0

    def test_none_declared_still_derives_a_floor(self):
        assert anneal_timeout_s({"hold_time_s": 100.0}, None) == _floor(100.0)


class TestApproachAllowance:
    """The step ceiling must outlast the driver's own approach wait.

    A ceiling that fires first raises ``StepTimeoutError``, which the executor
    treats as recoverable: the channel is replayed and re-annealed while the
    cancelled call's thread is still waiting on the heater.
    """

    def test_anneal_timeout_s_floor_includes_descent_allowance(self):
        three_hours = 3 * 3600.0
        out = anneal_timeout_s({"hold_time_s": 600.0, "descent_timeout_s": three_hours},
                               600.0)
        assert out == _floor(600.0, three_hours)
        # Longer than hold + slack + the whole descent: it cannot cut the descent short.
        assert out > 600.0 + ANNEAL_RAMP_ALLOWANCE_S + three_hours

    def test_anneal_timeout_s_default_floor_covers_driver_default_descent(self):
        """Undeclared, the driver still waits up to its default descent ceiling."""
        out = anneal_timeout_s({"hold_time_s": 600.0}, 600.0)
        assert out >= 600.0 + ANNEAL_DESCENT_TIMEOUT_S

    def test_anneal_timeout_s_declared_long_approach_wins_over_descent(self):
        params = {"hold_time_s": 60.0, "approach_timeout_s": 20_000.0,
                  "descent_timeout_s": 100.0}
        assert anneal_timeout_s(params, None) == _floor(60.0, 20_000.0)

    @pytest.mark.parametrize("bad", ["abc", None, -5.0, float("nan")])
    def test_anneal_approach_allowance_unparseable_value_counts_as_default(self, bad):
        """Never zero: a shrunken allowance re-opens the replay-while-waiting hazard."""
        assert anneal_approach_allowance_s({"descent_timeout_s": bad}) == DEFAULT_APPROACH


class TestWithTimeout:
    def test_with_timeout_preserves_everything_else(self):
        s = WorkflowStep(
            name="anneal_all", instrument="temp_controller", method="anneal",
            params={"hold_time_s": 10}, timeout_s=600.0, retry=2,
        ).with_tags(phase="anneal")
        out = s.with_timeout(1234.0)
        assert out.timeout_s == 1234.0
        assert out.name == s.name and out.params == s.params
        assert out.retry == s.retry and out.tags == s.tags
        assert s.timeout_s == 600.0          # original untouched (immutable-friendly)
