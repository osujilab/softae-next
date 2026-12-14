"""The hand-cast sheet: loading, validation, and the twin's reading of each well.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §4 (rulings 2026-12-14).
Chemistry comes from :mod:`tests.support.handcast_fixtures`, never ``data/``.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from softae.core.campaign_spec_io import SpecLoadError, load_campaign_spec
from softae.core.handcast_sheet import (
    PLACEHOLDER,
    SheetLoadError,
    load_sheet,
    resolve_wells,
    validate_sheet,
)
from tests.support.handcast_fixtures import (
    OPERATOR_WELLS,
    handcast_chemistry,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

NOW = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)

#: Spec §1's predicted column (um), from the system's own chemistry at 1500 + ~80 uL.
SPEC_TABLE_UM = {80: 79.93, 120: 119.90, 160: 159.86, 240: 239.79}


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


def _sheet(tmp_path, **kw):
    return load_sheet(write_sheet(tmp_path / "s.toml", sheet_text(**kw)))


def _resolve(sheet, chemistry):
    chem, sols = chemistry
    return resolve_wells(sheet, chem=chem, sols=sols, pcb_name=sheet.spec.pcb_name)


def test_sheet_operator_example_sixteen_wells_resolved(tmp_path, chemistry):
    # The spec's table was computed at LiCl 80 uL (EO:Li 18.26); this checks it there.
    sheet = _sheet(tmp_path, wells=OPERATOR_WELLS, licl_uL=80.0)
    res = _resolve(sheet, chemistry)
    by_ch = {w.electrode: w for w in res.wells}
    assert len(res.wells) == 16
    for w in res.wells:
        want = 160.09 if w.solution == "A" else SPEC_TABLE_UM[int(w.target_um)]
        assert w.predicted_um == pytest.approx(want, abs=0.01), w.electrode
    assert by_ch[17].params["ratio_Ethylene_oxide_Lithium_chloride"] == pytest.approx(18.26)
    assert by_ch[20].params["driedfrac_Acrylic_acid"] == pytest.approx(0.994, abs=1e-3)
    assert by_ch[20].params["ratio_Acrylic_acid_Lithium_chloride"] == pytest.approx(61.19)
    assert sheet.reference_channels == {20, 29}


def test_sheet_paa_well_eo_ratio_null_not_zero(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path), chemistry)
    paa = next(w for w in res.wells if w.solution == "A")
    peo = next(w for w in res.wells if w.solution == "P")
    assert paa.params["ratio_Ethylene_oxide_Lithium_chloride"] is None
    assert peo.params["ratio_Acrylic_acid_Lithium_chloride"] is None
    assert peo.params["driedfrac_Acrylic_acid"] == 0.0


def test_sheet_file_refused_by_campaign_loader(tmp_path, chemistry):
    path = write_sheet(tmp_path / "s.toml", sheet_text())
    with pytest.raises(SpecLoadError, match="unknown field"):
        load_campaign_spec(path)


def test_sheet_unparseable_raises_load_error(tmp_path):
    path = write_sheet(tmp_path / "s.toml", "[handcast\nboard_id = 3")
    with pytest.raises(SheetLoadError):
        load_sheet(path)


def test_sheet_placeholders_refused_naming_each_key(tmp_path, chemistry):
    sheet = _sheet(tmp_path, hold_end=f"{PLACEHOLDER}: when", cast_end=f"{PLACEHOLDER}")
    refusals = validate_sheet(sheet, now=NOW)
    assert len(refusals) == 1
    assert "[handcast.anneal] hold_ended_at" in refusals[0]
    assert "[handcast] cast_ended_at" in refusals[0]


def test_sheet_unknown_stock_refused(tmp_path, chemistry):
    text = sheet_text().replace('"LiCl 1M" = 81.4', '"LiCl 7M" = 81.4')
    sheet = load_sheet(write_sheet(tmp_path / "s.toml", text))
    assert any("'LiCl 7M' is not in the solutions catalog" in r
               for r in _resolve(sheet, chemistry).refusals)


@pytest.mark.parametrize("wells,needle", [
    ([(1, "P", 33.2, 80), (1, "P", 66.4, 160)], "duplicate electrode"),
    ([(1, "P", 200.0, 480)], "over the well's permitted fill"),
    ([(1, "P", 33.2, 120)], "is beyond 2 %"),
])
def test_sheet_bad_well_refused(tmp_path, chemistry, wells, needle):
    sheet = _sheet(tmp_path, wells=wells)
    refusals = validate_sheet(sheet, now=NOW) + list(_resolve(sheet, chemistry).refusals)
    assert any(needle in r for r in refusals), refusals


def test_sheet_expect_ratio_disagrees_refused(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path, licl_uL=40.0), chemistry)
    assert any("solution P" in r and "expected 18" in r for r in res.refusals), res.refusals


def test_sheet_cast_time_without_offset_refused(tmp_path, chemistry):
    refusals = validate_sheet(_sheet(tmp_path, cast_start="2026-12-13T14:05:00"), now=NOW)
    assert any("cast_started_at" in r and "no UTC offset" in r for r in refusals)


def test_sheet_reserved_thickness_key_refused(tmp_path, chemistry):
    # F5: the spec loader itself refuses the reserved key, so the sheet never loads.
    with pytest.raises(SpecLoadError, match="thickness_um"):
        _sheet(tmp_path, extra_param="thickness_um")


def test_sheet_param_keys_mismatch_spec_refused(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path, extra_param="conc_Water"), chemistry)
    assert any("conc_Water" in r and "cannot be derived" in r for r in res.refusals)


@pytest.mark.parametrize("kw,needle", [
    ({"hold_start": "2026-12-13T20:10:00"}, "hold_started_at"),
    ({"hold_end": "2026-12-13T20:00:00Z"}, "after hold_ended_at"),
    ({"hold_end": "at-launch"}, "ruling Q15"),
    ({"hold_end": "2026-12-15T15:00:00Z"}, "in the future"),
    ({"hold_start": "2026-12-13T10:00:00Z"}, "before cast_started_at"),
])
def test_sheet_anneal_block_bad_time_refused(tmp_path, chemistry, kw, needle):
    refusals = validate_sheet(_sheet(tmp_path, **kw), now=NOW)
    assert any(needle in r for r in refusals), refusals


def test_sheet_anneal_setpoint_beyond_limits_refused(tmp_path, chemistry):
    from softae.core.anneal_override import SetpointLimits

    text = sheet_text().replace("setpoint_C = 95.0", "setpoint_C = 250.0")
    sheet = load_sheet(write_sheet(tmp_path / "s.toml", text))
    refusals = validate_sheet(sheet, now=NOW,
                              setpoint_limits=SetpointLimits(5.0, 200.0, "test"))
    assert any("setpoint_C 250.0" in r for r in refusals), refusals


def test_sheet_complete_example_no_refusals(tmp_path, chemistry):
    sheet = _sheet(tmp_path, wells=OPERATOR_WELLS)
    assert validate_sheet(sheet, now=NOW) == []
    assert _resolve(sheet, chemistry).refusals == ()


def test_handcast_chemistry_holds_the_three_stocks(tmp_path):
    _chem, sols = handcast_chemistry(tmp_path)
    assert len(sols.list_names()) == 3
