"""Formatting of the run summary (spec ``docs/SubAgent docs/run_summary.md`` §3.2-§3.8)."""

from __future__ import annotations

from softae.core.formulation import Chemical, ChemicalCatalog
from softae.core.run_summary_render import (
    composition_header,
    conditions_line,
    format_composition,
    format_sigma,
)
from tests.support import run_summary_reference as ref

PAA_AXIS = {"kind": "dried_fraction", "a": "Acrylic acid", "b": "", "basis": "volume",
            "low": 0.0, "high": 0.2}


def test_format_sigma_value_three_sig_figs_superscript_exponent():
    assert format_sigma(4.945975585343769e-06, "value") == "4.95 ×10⁻⁶"


def test_format_sigma_upper_bound_two_sig_figs_le_prefix():
    assert format_sigma(2.5573387183789847e-06, "upper_bound") == "≤ 2.6 ×10⁻⁶"


def test_format_sigma_lower_bound_ge_prefix():
    assert format_sigma(3.04e-06, "lower_bound") == "≥ 3.0 ×10⁻⁶"


def test_format_sigma_rounding_carry_renormalises_exponent():
    assert format_sigma(9.96e-6, "upper_bound") == "≤ 1.0 ×10⁻⁵"


def test_format_sigma_missing_renders_dash_not_zero():
    assert format_sigma(None, None) == "—"
    assert format_sigma(None, "value") == "—"
    assert format_sigma(1e-6, None) == "—"


def test_format_composition_zero_bare_others_two_decimals_min():
    key = "driedfrac_Acrylic_acid"
    assert [format_composition(key, v) for v in (0.0, 0.2, 0.017, 0.08, 1.0)] == [
        "0", "0.20", "0.017", "0.08", "1.00"]
    assert format_composition("ratio_EO_Li", 18.0) == "18"


def _catalog(label: str = "PAA") -> ChemicalCatalog:
    cat = ChemicalCatalog()
    cat.add(Chemical("Acrylic acid", label=label))
    cat.add(Chemical("Ethylene oxide"))
    cat.add(Chemical("Lithium chloride"))
    return cat


def test_composition_header_uses_catalog_label():
    assert composition_header("driedfrac_Acrylic_acid", PAA_AXIS, _catalog()) == \
        "PAA (dried vol. fraction)"


def test_composition_header_blank_label_falls_back_to_name():
    assert composition_header("driedfrac_Acrylic_acid", PAA_AXIS, _catalog(label="  ")) == \
        "Acrylic acid (dried vol. fraction)"


def test_composition_header_species_without_catalog_row_keeps_species_name():
    axis = {"kind": "molar_ratio", "a": "Li", "b": "EO", "basis": "volume"}
    assert composition_header("ratio_Li_EO", axis, _catalog()) == "Li:EO (molar ratio)"


def test_composition_header_no_spec_axis_decodes_key_then_catalog():
    cat = _catalog()
    assert composition_header("driedfrac_Acrylic_acid", None, cat) == "PAA (dried fraction)"
    assert composition_header("ratio_Ethylene_oxide_Lithium_chloride", None, cat) == \
        "Ethylene oxide:Lithium chloride (molar ratio)"
    assert composition_header("ratio_Li_EO", None, cat) == "ratio_Li_EO"   # raw key, last
    assert composition_header("vol_p0", None, cat) == "vol_p0"


def test_conditions_line_range_over_production_reads():
    assert conditions_line(ref.CONDITIONS) == ref.EXPECTED_CONDITIONS


def test_conditions_line_single_value_when_min_equals_max():
    read = {"timestamp": "2026-12-10T21:18:56+00:00", "stage_temp_sp_C": 25.0,
            "stage_temp_pv_C": 26.44, "rh_sp_pct": 22.0, "rh_pv_pct": 22.01}
    assert conditions_line([read, {**read, "timestamp": "2026-12-10T21:18:59+00:00"}]) == (
        "Conditions at the reads (2026-12-10 21:18 UTC, 2 reads): stage 26.4 °C "
        "(setpoint 25), 22.0 %RH (setpoint 22).")
