"""The fifth EIS preset, ``Long`` (200 kHz to 0.5 Hz, 37 points).

Spec: ``docs/SubAgent docs/eis_long_preset_spec.md`` (rulings L1-L5, 2026-12-09).
Every test reads the shipped ``softae_config.toml`` and none writes it. ``Long`` is
deliberately NOT timed yet (spec row 3), so it must report as extrapolated until
``softae-eis-timing --presets Long`` has run on the rig and an anchor is added.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from softae.config.loader import eis_presets
from softae.core.eis_scripts import (
    DEFAULT_F_HI_HZ,
    DEFAULT_F_LO_MHZ,
    DEFAULT_NPTS,
    EISParams,
    build_eis_scripts,
    mscr_path_for_channel,
)
from softae.core.preflight import (
    EIS_ANCHOR_GRIDS,
    EIS_MEASURED_S_PER_CHANNEL,
    eis_duration_basis,
    estimate_eis_duration,
    measured_s_for_preset,
)

LONG = {"npts": 37, "f_hi": 200_000, "f_lo_mHz": 500, "mv_ac": 10}
TIMED_PRESETS = ("Quick", "Standard", "Extended", "Longest")


@pytest.fixture
def script_dir(monkeypatch, tmp_path) -> Path:
    """Keep every ``softae_ch{N}.mscr`` out of the real ``%TEMP%`` a live GUI reads."""
    import tempfile

    redirected = tmp_path / "mscr"
    redirected.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(redirected))
    assert Path(mscr_path_for_channel(1)).parent == redirected
    return redirected


def _long_grid_hz() -> np.ndarray:
    """The instrument's one log-spaced grid, both ends inclusive."""
    p = EISParams.from_preset("Long")
    return np.geomspace(float(p.f_hi), p.f_lo_mHz / 1000.0, p.npts)


class TestConfig:
    def test_eis_presets_long_configured_has_the_ruled_grid(self):
        assert eis_presets()["Long"] == LONG

    def test_eis_presets_existing_four_unchanged_values(self):
        presets = eis_presets()
        assert {n: (presets[n]["npts"], presets[n]["f_lo_mHz"]) for n in TIMED_PRESETS} == {
            "Quick": (27, 6_475), "Standard": (34, 3_912),
            "Extended": (53, 1_351), "Longest": (39, 228)}


class TestResolution:
    def test_from_preset_unknown_name_premise_differs_from_long(self):
        """Premise: the fallback grid is not Long's, so the tests below cannot pass
        by resolving to the default."""
        fallback = EISParams.from_preset("NoSuchPreset")
        assert (fallback.npts, fallback.f_hi, fallback.f_lo_mHz) == (
            DEFAULT_NPTS, DEFAULT_F_HI_HZ, DEFAULT_F_LO_MHZ)
        assert (fallback.npts, fallback.f_hi, fallback.f_lo_mHz) != (
            LONG["npts"], LONG["f_hi"], LONG["f_lo_mHz"])

    def test_from_preset_long_exact_case_resolves_to_ruled_grid(self):
        p = EISParams.from_preset("Long")
        assert (p.npts, p.f_hi, p.f_lo_mHz, p.mv_ac) == (37, 200_000, 500, 10)

    @pytest.mark.parametrize("spelling", ["long", "LONG", "lOnG"])
    def test_from_preset_long_other_case_resolves_to_ruled_grid(self, spelling):
        # "long" is a prefix of "longest": the lookup must be exact after folding.
        assert EISParams.from_preset(spelling) == EISParams.from_preset("Long")
        assert EISParams.from_preset(spelling) != EISParams.from_preset("Longest")


class TestScript:
    def test_build_eis_scripts_long_one_loop_with_ruled_ends_and_count(self, script_dir):
        written = build_eis_scripts([3], EISParams.from_preset("Long"))
        assert written == [mscr_path_for_channel(3)]
        lines = Path(written[0]).read_text().splitlines()
        loops = [line for line in lines if line.startswith("meas_loop_eis")]
        assert loops == ["meas_loop_eis f r j 10m 200000 500m 37 0m"]


class TestDuration:
    def test_preflight_long_has_no_timing_anchor(self):
        assert "Long" not in EIS_ANCHOR_GRIDS
        assert "Long" not in EIS_MEASURED_S_PER_CHANNEL
        assert measured_s_for_preset("Long") is None

    def test_eis_duration_basis_long_reports_extrapolated(self):
        # Premise: the same function does answer "measured" for a timed preset.
        assert eis_duration_basis("Extended") == "measured"
        assert eis_duration_basis("Long") == "extrapolated"

    def test_estimate_eis_duration_long_modelled_near_231_s(self):
        assert estimate_eis_duration(EISParams.from_preset("Long")) == pytest.approx(
            231.0, rel=0.10)

    @pytest.mark.parametrize("name", TIMED_PRESETS)
    def test_measured_s_for_preset_timed_four_still_resolve_to_anchor(self, name):
        assert measured_s_for_preset(name) == EIS_MEASURED_S_PER_CHANNEL[name]
        assert eis_duration_basis(name) == "measured"


class TestMainsClearance:
    @pytest.mark.parametrize("harmonic", [1, 2, 3, 4, 5])
    def test_long_grid_60hz_harmonic_nearest_point_at_least_3pct_away(self, harmonic):
        # The 2026-08-17 retune's own numeric criterion is not recorded anywhere
        # (spec section 1); 3 % over harmonics 1-5 is this test's floor, not the
        # retune's. The spec's arithmetic gives 5.4 % over harmonics 1-10.
        grid = _long_grid_hz()
        assert grid[0] == pytest.approx(200_000.0) and grid[-1] == pytest.approx(0.5)
        f = 60.0 * harmonic
        nearest = grid[np.argmin(np.abs(grid - f))]
        assert abs(nearest - f) / f >= 0.03


class TestLadder:
    def test_next_rung_extended_baseline_steps_to_long(self):
        from softae.tools.eis_validate_hold import ValidationPlan, _next_rung

        plan = ValidationPlan(
            validation_name="t", channels=(1,), rh_setpoint_pct=20.0,
            temp_setpoint_c=25.0, baseline_preset="Extended",
            baseline_source="test", reference_preset="Extended")
        assert _next_rung(plan) == "Long"

    def test_next_rung_long_baseline_steps_to_longest(self):
        from softae.tools.eis_validate_hold import ValidationPlan, _next_rung

        plan = ValidationPlan(
            validation_name="t", channels=(1,), rh_setpoint_pct=20.0,
            temp_setpoint_c=25.0, baseline_preset="Long",
            baseline_source="test", reference_preset="Extended")
        assert _next_rung(plan) == "Longest"

    def test_scout_next_wider_preset_extended_floor_steps_to_long(self):
        from softae.core.eis_scout_scripts import ScoutPlanner

        step = ScoutPlanner()._next_wider_preset({"f_lo_mHz": 1_351})
        assert step is not None and step[0] == "Long"


class TestManualTab:
    def test_manual_preset_names_long_appended_after_existing_four(self):
        from softae.gui.tabs.tab_manual import _manual_eis_preset_names

        names = _manual_eis_preset_names()
        assert names[:4] == ["Standard", "Quick", "Extended", "Longest"]
        assert "Long" in names[4:]
        assert sorted(names) == sorted(eis_presets())

    def test_manual_preset_names_config_unreadable_keeps_historic_four(
            self, monkeypatch):
        from softae.config import loader
        from softae.gui.tabs.tab_manual import _manual_eis_preset_names

        monkeypatch.setattr(loader, "eis_presets", lambda: {})
        assert _manual_eis_preset_names() == [
            "Standard", "Quick", "Extended", "Longest"]

    def test_manual_tab_combo_lists_long_defaults_to_standard(self, qapp):
        from softae.drivers.mock_factory import create_mock_manager
        from softae.gui.tabs.tab_manual import ManualControlTab

        widget = ManualControlTab(create_mock_manager(config={}))
        try:
            combo = widget._combo_eis_preset
            items = [combo.itemText(i) for i in range(combo.count())]
            assert "Long" in items
            assert combo.currentText() == "Standard"
            assert widget._spin_eis_npts.value() == 34
            combo.setCurrentText("Long")
            assert (widget._spin_eis_npts.value(), widget._spin_eis_f_lo.value()) == (
                37, 500)
        finally:
            pos_map = getattr(widget, "_pos_map", None)
            worker = getattr(pos_map, "_pos_worker", None) if pos_map else None
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                worker.wait(2000)
            pv_worker = getattr(widget, "_pv_worker", None)
            if pv_worker is not None and pv_worker.isRunning():
                pv_worker.stop_worker()
            widget.close()
