"""Flag columns and the pool guard (spec §2.4), with the §9 positive controls."""

from __future__ import annotations

import pandas as pd
import pytest

from softae.reports import loader, sources
from softae.reports.contract import Selection
from softae.reports.flags import PoolRefused, pool, record_flags, set_aside
from tests.support import reports_store as rs


def _row(**over) -> dict:
    base = {"record_id": "m1", "sample_uuid": "SAM-1", "realness": "real",
            "sigma_source": "stored_observation", "scale_class": "relative_unqualified_geometry",
            "cal_class": "applied", "kind_class": "exact", "basis_class": "series_included",
            "role": "sample", "kind": "value", "invalid_reason": "NA", "altered": None,
            "well_verdict": "settled", "certification": "settled", "n_above_zmax": 0,
            "re_connection": "bridged_by_sample", "read_at_utc": "2026-12-02T14:00:00+00:00"}
    base.update(over)
    return {**base, **record_flags(base)}


def _frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)


def test_record_flags_na_text_is_not_an_invalid_reason():
    assert not _row()["flag_invalid"]


def test_record_flags_not_poolable_from_invalid_reason_prefix():
    flags = _row(invalid_reason="not_poolable: altered")
    assert flags["flag_not_poolable"] and flags["flag_invalid"]


def test_record_flags_not_poolable_from_adoption_altered_alone():
    flags = _row(altered={"note": "strip removed"})
    assert flags["flag_not_poolable"] and not flags["flag_invalid"]


@pytest.mark.parametrize("field, value", [("n_above_zmax", "NA"), ("re_connection", "NA")])
def test_record_flags_unknown_input_is_na_never_clean(field, value):
    flags = _row(**{field: value})
    name = "flag_above_zmax" if field == "n_above_zmax" else "flag_re_open"
    assert flags[name] is pd.NA


@pytest.mark.parametrize("verdict, flag", [("spectated", "flag_spectated"),
                                           ("drifting", "flag_verdict"),
                                           ("fit_failed", "flag_verdict")])
def test_record_flags_verdict_words_mark_their_own_flag(verdict, flag):
    assert _row(well_verdict=verdict)[flag]


def test_pool_seeded_simulated_row_refused_positive_control():
    frame = _frame(_row(), _row(record_id="d9", sample_uuid="unknown", realness="simulated"))
    with pytest.raises(PoolRefused) as err:
        pool(frame)
    assert "realness" in err.value.fields


def test_pool_realness_facet_has_no_override():
    frame = _frame(_row(), _row(record_id="d9", sample_uuid="unknown", realness="simulated"))
    with pytest.raises(PoolRefused, match="no facet override"):
        pool(frame, facets=("realness",))


def test_pool_mixed_basis_refused_names_field():
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2", basis_class="film_only"))
    with pytest.raises(PoolRefused) as err:
        pool(frame)
    assert list(err.value.fields) == ["basis_class"]


def test_pool_named_facet_allows_mix_and_reports_both_keys():
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2", basis_class="film_only"))
    got = pool(frame, facets=("basis_class",))
    assert got.n == 2 and len(got.keys) == 2


def test_pool_always_sets_aside_not_poolable_even_unasked():
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2",
                                invalid_reason="not_poolable: altered"))
    got = pool(frame)
    assert list(got.frame.record_id) == ["m1"] and got.set_aside["flag_not_poolable"] == 1


def test_pool_repeated_sample_refused_reread_is_not_replicate():
    frame = _frame(_row(), _row(record_id="m2"))
    with pytest.raises(PoolRefused, match="re-read"):
        pool(frame)


@pytest.mark.parametrize("kind", ["upper_bound", "lower_bound", "none"])
def test_pool_non_value_kind_refused_names_the_kind(kind):
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2", kind=kind))
    with pytest.raises(PoolRefused, match="values only") as err:
        pool(frame, facets=("kind_class",))
    assert err.value.fields == {"kind": [kind]}


def test_pool_set_aside_bound_does_not_trip_values_only():
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2", kind="upper_bound",
                                well_verdict="drifting"))
    assert pool(frame, exclude=("flag_verdict",)).n == 1


def test_set_aside_na_in_excluded_flag_refused_names_column_and_count():
    frame = _frame(_row(), _row(record_id="m2", sample_uuid="SAM-2", n_above_zmax="NA"))
    with pytest.raises(ValueError, match=r"flag_above_zmax is NA .* on 1 of 2 rows"):
        set_aside(frame, ("flag_above_zmax",))
    assert len(set_aside(frame)[0]) == 2          # NA in a flag nobody excludes is fine


def test_set_aside_counts_each_row_once_under_first_flag():
    frame = _frame(_row(invalid_reason="not_poolable: x", well_verdict="drifting"),
                   _row(record_id="m2", well_verdict="drifting"))
    kept, counts = set_aside(frame, ("flag_verdict",))
    assert kept.empty and counts == {"flag_not_poolable": 1, "flag_invalid": 0,
                                     "flag_verdict": 1}


@pytest.fixture
def loaded(tmp_path):
    root = rs.build_reports_project(tmp_path / "proj")
    conn = sources.connect_ro(rs.store_file(root))
    try:
        yield loader.load(conn, root, Selection(runs=(rs.READ, rs.SIM)),
                          db_path=rs.store_file(root))[0]
    finally:
        conn.close()


def test_loader_altered_well_not_poolable_on_settle_and_production_rows(loaded):
    """Both sources feed the flag: the settle row has no invalid_reason, only ``altered``."""
    well4 = loaded[(loaded.read_run_id == rs.READ) & (loaded.well == 4)]
    assert len(well4) == 2 and well4.flag_not_poolable.all()
    assert well4.flag_invalid.tolist() == [False, True]


def test_loader_simulated_and_real_rows_refuse_to_pool(loaded):
    values = loaded[(loaded.kind != "none") | (loaded.realness == "simulated")]
    with pytest.raises(PoolRefused) as err:
        pool(values, facets=("basis_class", "sigma_source", "kind_class", "cal_class"),
             allow_repeat_samples=True)
    assert "realness" in err.value.fields
