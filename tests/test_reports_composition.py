"""Per-axis composition with its source, including pinned axes (spec §2.2, H6, H7)."""

from __future__ import annotations

import math

import pytest

from softae.reports import composition as comp
from softae.reports import loader, sources
from softae.reports.contract import NA, Selection
from tests.support import reports_store as rs

EO = rs.EO_LI


def test_resolve_doe_first_then_adoption_then_pinned():
    got = comp.resolve({EO: 6.0}, {EO: 7.0, rs.PAA: 0.1}, {EO: 18.0, "conc_X": 2.0})
    assert got == {EO: (6.0, "doe"), rs.PAA: (0.1, "adoption"), "conc_X": (2.0, "pinned")}


def test_resolve_null_falls_through_and_stays_na_never_zero():
    got = comp.resolve({"ratio_Acrylic_acid_Lithium_chloride": None}, None, {})
    assert got == {"ratio_Acrylic_acid_Lithium_chloride": (NA, "unresolved")}


def test_resolve_thickness_keys_are_not_composition():
    assert comp.resolve({"target_thickness_um": 200.0, "thickness_um": 200.0}, None, {}) == {}


def test_pinned_values_only_fixed_axes():
    axes = [{"name": EO, "low": 10.0, "high": 10.0}, {"name": rs.PAA, "low": 0.0, "high": 0.08}]
    assert comp.pinned_values(axes) == {EO: 10.0}


@pytest.mark.parametrize("values, expected", [
    ({EO: 18.0}, "std_peo_licl_18"), ({EO: 18.0, rs.PAA: 0.0}, "std_peo_licl_18"),
    ({EO: 18.0, rs.PAA: 0.08}, "unclassified"), ({rs.PAA: 1.0}, "ref_paa_salt_free"),
    ({EO: 10.0}, "unclassified"), ({}, "unclassified")])
def test_material_class_ruled_standards_else_unclassified(values, expected):
    assert comp.material_class(values) == expected


@pytest.fixture
def frame(tmp_path):
    root = rs.build_reports_project(tmp_path / "proj")
    conn = sources.connect_ro(rs.store_file(root))
    try:
        yield loader.load(conn, root, Selection(runs=(rs.READ, rs.PINNED)),
                          db_path=rs.store_file(root))[0]
    finally:
        conn.close()


def _prod(frame, run, well):
    rows = frame[(frame.read_run_id == run) & (frame.well == well) & ~frame.flag_settle_round]
    assert len(rows) == 1
    return rows.iloc[0]


def test_loader_rig_well_resolves_pin_from_its_own_cast_run(frame):
    row = _prod(frame, rs.READ, 3)
    assert row[f"comp.{EO}"] == 18.0 and row[f"comp_source.{EO}"] == "pinned"


def test_loader_hand_reference_never_takes_rig_sources_pin(frame):
    # the union of an adoption's sources would hand well 6 the rig run's EO:Li 18
    row = _prod(frame, rs.READ, 6)
    assert math.isnan(row[f"comp.{EO}"]) and row[f"comp_source.{EO}"] == "unresolved"
    assert row[f"comp.{rs.PAA}"] == 1.0 and row["material_class"] == "ref_paa_salt_free"


def test_loader_autonomous_b_run_resolves_pinned_eo_li_10(frame):
    for well in (11, 12):
        row = _prod(frame, rs.PINNED, well)
        assert row[f"comp.{EO}"] == 10.0 and row[f"comp_source.{EO}"] == "pinned"
        assert row[f"comp_source.{rs.PAA}"] == "doe"


@rs.needs_live_store()
def test_live_board3_12b_wells_resolve_eo_li_10_pinned():
    """Acceptance 4: the ``…_2026-12b`` wells are EO:Li 10, not 18."""
    conn = sources.connect_ro(rs.live_store_file())
    try:
        frame, _ = loader.load(conn, rs.LIVE_PROJECT, Selection(runs=("20261211T164741Z",),
                                                                read_spectra=False))
    finally:
        conn.close()
    stated = frame[frame.sigma_source == "stored_observation"]
    assert len(stated) == 8
    assert set(stated[f"comp.{EO}"]) == {10.0}
    assert set(stated[f"comp_source.{EO}"]) == {"pinned"}
    zero_paa = stated[stated[f"comp.{rs.PAA}"] == 0.0]
    assert sorted(zero_paa["well"]) == [11, 15]
