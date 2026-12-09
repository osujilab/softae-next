from __future__ import annotations

from unittest.mock import patch

import pytest
import structlog
import structlog.testing

from softae.core.liquid_handling import (
    CorrectionInput,
    LinePhysicsConfig,
    LiquidHandlingCorrector,
    SystemPhysicsConfig,
)
from softae.drivers import contracts


def _line(viscosity: float = 1.0, alpha_base: float = 0.2) -> LinePhysicsConfig:
    return LinePhysicsConfig(
        line_id=0,
        cracking_kpa_per_valve=8.0,
        compliance_uL_per_kpa=0.55,
        alpha_base=alpha_base,
        viscosity_mpas=viscosity,
    )


def test_effective_cracking_scales_with_viscosity():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig(beta=0.30, eta_ref_mpas=1.0)
    low_eta = corrector.corrected_command(CorrectionInput(10.0, 0, 1), _line(viscosity=1.0), sys_cfg)
    high_eta = corrector.corrected_command(CorrectionInput(10.0, 0, 1), _line(viscosity=4.0), sys_cfg)
    assert high_eta.dead_uL > low_eta.dead_uL


def test_dead_volume_decreases_with_run_index_when_alpha_growth_positive():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig(alpha_growth_per_run=0.05)
    first = corrector.corrected_command(CorrectionInput(10.0, 0, 1), _line(), sys_cfg)
    later = corrector.corrected_command(CorrectionInput(10.0, 0, 5), _line(), sys_cfg)
    assert later.dead_uL < first.dead_uL


def test_commanded_equals_target_plus_dead():
    corrector = LiquidHandlingCorrector()
    out = corrector.corrected_command(CorrectionInput(12.0, 0, 1), _line(), SystemPhysicsConfig())
    assert out.commanded_uL == pytest.approx(out.target_uL + out.dead_uL)


def test_commanded_clamped_non_negative():
    corrector = LiquidHandlingCorrector()
    out = corrector.corrected_command(CorrectionInput(-3.0, 0, 1), _line(), SystemPhysicsConfig())
    assert out.target_uL == 0.0
    assert out.dead_uL == 0.0
    assert out.commanded_uL == 0.0


def test_corrected_pair_sums_to_total():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig()
    line_map = {0: _line(), 1: LinePhysicsConfig(1, 8.0, 0.55, 0.2, 1.0)}
    p0, p1, total = corrector.corrected_pair(8.0, 13.0, 2, line_map, sys_cfg)
    assert total == pytest.approx(p0 + p1)


def test_corrected_multi_three_pumps_sums_to_total():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig()
    line_map = {
        0: _line(),
        1: LinePhysicsConfig(1, 8.0, 0.55, 0.2, 1.0),
        2: LinePhysicsConfig(2, 8.0, 0.55, 0.2, 1.0),
    }
    commanded, total = corrector.corrected_multi([8.0, 13.0, 5.0], 2, line_map, sys_cfg)
    assert len(commanded) == 3
    assert total == pytest.approx(sum(commanded))
    # Each pump gets its target plus a positive dead volume.
    assert all(c > t for c, t in zip(commanded, [8.0, 13.0, 5.0]))


def test_corrected_multi_matches_corrected_pair():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig()
    line_map = {0: _line(), 1: LinePhysicsConfig(1, 8.0, 0.55, 0.2, 1.0)}
    (m0, m1), m_total = corrector.corrected_multi([8.0, 13.0], 2, line_map, sys_cfg)
    p0, p1, total = corrector.corrected_pair(8.0, 13.0, 2, line_map, sys_cfg)
    assert (m0, m1, m_total) == pytest.approx((p0, p1, total))


def test_prime_volume_is_positive_and_scales_with_margin():
    corrector = LiquidHandlingCorrector()
    sys_cfg = SystemPhysicsConfig()
    base = corrector.prime_volume(_line(), sys_cfg)
    larger = corrector.prime_volume(_line(), sys_cfg, margin=1.5)
    assert base > 0.0
    assert larger == pytest.approx(base * 1.5 / 1.2)


# ── A sub-floor target earns no dead volume (solver_true_zero_spec §3.2) ─────

#: The PEO-only anchor's pump-1 lstsq residue, fed in directly so these tests do
#: not depend on the solver-side snap having landed.
RESIDUE_UL = 8.881784197001252e-15


def _correct(target: float, line_id: int = 0):
    return LiquidHandlingCorrector().corrected_command(
        CorrectionInput(target, line_id, 1), _line(), SystemPhysicsConfig()
    )


def test_corrected_command_residue_target_commands_zero():
    out = _correct(RESIDUE_UL)
    assert out.commanded_uL == 0.0
    assert out.dead_uL == 0.0
    # The true target is kept, so a validation table can show "residue -> 0".
    assert out.target_uL == RESIDUE_UL


def test_corrected_command_target_at_floor_commands_zero():
    out = _correct(contracts.PUMP_NOOP_VOLUME_UL)
    assert out.commanded_uL == 0.0
    assert out.dead_uL == 0.0
    assert out.target_uL == contracts.PUMP_NOOP_VOLUME_UL


@pytest.mark.parametrize("target", [0.0100001, 4.232])
def test_corrected_command_target_above_floor_unchanged(target):
    out = _correct(target)
    assert out.dead_uL > 0.0
    assert out.target_uL == target
    assert out.commanded_uL == target + out.dead_uL


def test_corrected_command_sub_floor_target_logged():
    with structlog.testing.capture_logs() as logs:
        _correct(RESIDUE_UL, line_id=1)
        _correct(0.0)       # exact zero stays silent, as before
        _correct(4.232)     # a meterable target is not a below-floor event
    events = [e for e in logs if e["event"] == "correction_target_below_floor"]
    assert len(events) == 1
    assert events[0]["log_level"] == "info"
    assert events[0]["target_uL"] == RESIDUE_UL
    assert events[0]["floor_uL"] == contracts.PUMP_NOOP_VOLUME_UL
    assert events[0]["line_id"] == 1


def test_corrected_command_floor_follows_contracts_constant():
    # Control: unpatched, 0.5 µL is meterable and earns its dead volume.
    assert _correct(0.5).commanded_uL > 0.5
    with patch("softae.drivers.contracts.PUMP_NOOP_VOLUME_UL", 1.0):
        out = _correct(0.5)
    assert out.commanded_uL == 0.0
    assert out.dead_uL == 0.0
