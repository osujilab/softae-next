"""Pipeline C, Wave 1: C2 composition map, C4 table, and the CLI (spec §6, §7, §9)."""

from __future__ import annotations

import json
import sqlite3

import pytest

from softae.reports import loader, sources
from softae.reports.contract import Selection
from softae.reports.flags import PoolRefused, pool
from softae.reports.pipelines import outcomes as oc
from softae.reports.pipelines import outcomes_figs as figs
from softae.tools import analyze
from tests.support import reports_store as rs

EO = rs.EO_LI


@pytest.fixture
def root(tmp_path):
    return rs.build_reports_project(tmp_path / "proj")


def _frame(root, *runs):
    conn = sources.connect_ro(rs.store_file(root))
    try:
        return loader.load(conn, root, Selection(runs=runs), db_path=rs.store_file(root))[0]
    finally:
        conn.close()


def _group(result, basis):
    return next(g for g in result.groups if g.basis == basis)


def test_compute_c2_default_splits_basis_classes_r8(root):
    result = oc.compute_c2(_frame(root, rs.READ), oc.C2Options())
    assert {g.basis: g.pool.n for g in result.groups} == {"series_included": 2,
                                                          "film_only": 2}


def test_compute_c2_mix_basis_pools_once_and_labels_facet(root):
    result = oc.compute_c2(_frame(root, rs.READ), oc.C2Options(mix=("basis_class",)))
    (group,) = result.groups
    assert group.basis == "mixed" and group.pool.n == 4 and group.pool.facets == ("basis_class",)
    assert group.trend is not None and group.trend.n == 4


def test_compute_c2_altered_well_drawn_grey_never_pooled(root):
    result = oc.compute_c2(_frame(root, rs.READ), oc.C2Options(mix=("basis_class",)))
    well4 = result.points[result.points.well == 4]
    assert well4.status.tolist() == ["set_aside:flag_not_poolable"]
    assert well4.record_id.iloc[0] not in result.pooled_ids


def test_compute_c2_flagged_row_changes_set_aside_count_positive_control(root):
    before = oc.compute_c2(_frame(root, rs.READ), oc.C2Options())
    conn = sqlite3.connect(rs.store_file(root))
    conn.execute("UPDATE measurements SET well_verdict = 'drifting' WHERE measurement_id = 152")
    conn.commit()
    conn.close()
    after = oc.compute_c2(_frame(root, rs.READ), oc.C2Options())
    assert after.flagged["flag_verdict"] == before.flagged["flag_verdict"] + 1
    assert _group(after, "series_included").pool.n == _group(before, "series_included").pool.n - 1


def test_compute_c2_reference_and_bound_never_in_values_line(root):
    result = oc.compute_c2(_frame(root, rs.READ), oc.C2Options(mix=("basis_class",)))
    pooled = result.groups[0].pool.frame
    assert set(pooled.kind) == {"value"} and 6 not in set(pooled.well)
    bound = result.points[result.points.well == 5]
    assert bound.status.tolist() == ["bound"]


def test_compute_c2_keep_clause_selects_out_by_method_and_counts_it(root):
    opts = oc.C2Options(keep=(oc.parse_keep("cast_method=hand"),), mix=("basis_class",))
    result = oc.compute_c2(_frame(root, rs.READ), opts)
    assert dict(result.steps)["outside --keep"] == 4        # rig wells 3, 4: settle + prod
    assert set(result.points.cast_method) == {"hand"}


def test_compute_c2_read_all_repeated_sample_refused_by_pool(root):
    frame = _frame(root, rs.READ)
    twice = frame[frame.well == 1].assign(record_id="m999")
    import pandas as pd

    doubled = pd.concat([frame, twice], ignore_index=True)
    with pytest.raises(PoolRefused, match="re-read"):
        oc.compute_c2(doubled, oc.C2Options(read="all", mix=("basis_class",)))
    latest = oc.compute_c2(doubled, oc.C2Options(read="latest", mix=("basis_class",)))
    assert dict(latest.steps)["other read of the same sample (--read latest)"] == 1


@pytest.mark.parametrize("kwargs, match", [({"mix": ("sigma_source",)}, "only mix ruled"),
                                           ({"include_flags": ("flag_not_poolable",)},
                                            "cannot re-include"),
                                           ({"read": "newest"}, "--read")])
def test_c2options_refuse_overrides_the_contract_forbids(kwargs, match):
    with pytest.raises(ValueError, match=match):
        oc.C2Options(**kwargs)


def test_cli_outcomes_unruled_mix_refused_as_usage(root, tmp_path, capsys):
    argv = ["outcomes", "--project", str(root), "--run", rs.READ[:16], "--out",
            str(tmp_path / "r"), "--mix", "cal_class"]
    assert analyze.main(argv) == 2 and not (tmp_path / "r").exists()
    assert "only mix ruled" in capsys.readouterr().err


@pytest.mark.parametrize("content, catalog_none, word", [
    (None, True, "No chemical catalog"),
    ("formula\nLiCl\n", True, "unreadable (KeyError"),
    ("name,formula\nLithium chloride,LiCl\n", False, "Axis labels from")])
def test_catalog_states_where_labels_came_from_or_why_they_degraded(
        tmp_path, monkeypatch, content, catalog_none, word):
    if content is not None:
        (tmp_path / "chemicals.csv").write_text(content, encoding="utf-8")
    monkeypatch.setattr(oc.config_loader, "data_root", lambda: tmp_path)
    catalog, note = oc._catalog()
    assert (catalog is None) is catalog_none and word in note


# ── label placement (pure, pixels) ───────────────────────────────────────────

_WIDE = (0.0, 0.0, 1000.0, 1000.0)


def test_place_labels_close_neighbour_pushes_labels_to_far_sides():
    spots = figs.place_labels([(500, 500), (522, 500)], [(20, 15)] * 2, [10, 10], [], _WIDE)
    assert [s.side for s in spots] == ["left", "right"]


@pytest.mark.parametrize("arrow, side", [((500, 490, 440), "above"),     # upper bound
                                         ((500, 510, 560), "below")])    # lower bound
def test_place_labels_hemmed_in_label_goes_away_from_own_arrow(arrow, side):
    points = [(478, 500), (500, 500), (522, 500)]
    spots = figs.place_labels(points, [(20, 15)] * 3, [10] * 3, [arrow], _WIDE)
    assert [s.side for s in spots] == ["left", side, "right"]


def test_place_labels_axes_edge_keeps_label_inside():
    spots = figs.place_labels([(995, 500)], [(20, 15)], [10], [], _WIDE)
    assert spots[0].side == "left" and spots[0].dx < 0


def test_place_labels_neighbour_arrow_is_an_obstacle_positive_control():
    """Without the arrow the label goes right; the neighbour's arrow pushes it left."""
    clear = figs.place_labels([(500, 500)], [(20, 15)], [10], [], _WIDE)
    blocked = figs.place_labels([(500, 500)], [(20, 15)], [10], [(525, 520, 480)], _WIDE)
    assert clear[0].side == "right" and blocked[0].side == "left"


def test_c4_tables_count_regime_kind_admitted_and_withheld(root):
    mix, withheld = oc.c4_tables(_frame(root, rs.READ))
    assert int(mix.n.sum()) == 7
    reasons = dict(zip(withheld.withheld_reason, withheld.n))
    assert reasons == {"not_recorded": 6, "withheld_regime": 1}


def test_cli_outcomes_writes_report_dir_and_refuses_reuse(root, tmp_path, capsys):
    out = tmp_path / "report"
    argv = ["outcomes", "--project", str(root), "--run", rs.READ[:16], "--out", str(out),
            "--mix", "basis_class"]
    assert analyze.main(argv) == 0
    for name in ("report.md", "manifest.json", "observations.csv", "tables/c2_groups.csv",
                 "tables/c2_set_aside.csv", "tables/c4_withheld.csv",
                 "figures/c2_composition_map.png"):
        assert (out / name).is_file(), name
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    pooled = {r["record_id"] for r in manifest["records"] if r["pooled"]}
    assert "m154" not in pooled and manifest["overrides"]["mix"] == ["basis_class"]
    assert "reads high" in (out / "report.md").read_text(encoding="utf-8")
    assert analyze.main(argv) == 3
    assert "already exists" in capsys.readouterr().err


def test_cli_live_run_refused_exit_declined(root, tmp_path):
    argv = ["load", "--project", str(root), "--run", rs.LIVE[:16], "--out", str(tmp_path / "x")]
    assert analyze.main(argv) == 3 and not (tmp_path / "x").exists()


def test_cli_load_writes_table_and_manifest(root, tmp_path):
    out = tmp_path / "table"
    assert analyze.main(["load", "--project", str(root), "--run", rs.SIM[:16],
                         "--out", str(out)]) == 0
    assert (out / "observations.csv").read_text(encoding="utf-8").count("simulated") == 3


# ── the live store, read-only ────────────────────────────────────────────────

GOLDEN_RUN = "20261218T023632Z"
GOLDEN_KEEP = (oc.parse_keep("cast_batch=batch2"), oc.parse_keep("cast_batch=batch1,"
                                                                "cast_method=hand"))


@pytest.fixture(scope="module")
def golden_frame():
    conn = sources.connect_ro(rs.live_store_file())
    try:
        return loader.load(conn, rs.LIVE_PROJECT, Selection(runs=(GOLDEN_RUN,),
                                                            read_spectra=False))[0]
    finally:
        conn.close()


@rs.needs_live_store()
def test_live_golden_c2_reproduces_seed_numbers_under_basis_mix(golden_frame):
    """Acceptance 2: the seed pooled sum with split_bulk / regime_a_fit_rb (``--mix``)."""
    result = oc.compute_c2(golden_frame, oc.C2Options(keep=GOLDEN_KEEP, mix=("basis_class",)))
    groups = {g.series: g for g in result.groups}
    b2, b1 = groups["batch2"], groups["batch1"]
    assert b2.pool.n == 12 and b1.pool.n == 7
    t = b2.trend
    assert (round(t.slope, 2), round(t.slope_se, 2), round(t.resid_dec, 2),
            round(t.spearman, 2)) == (1.01, 0.23, 0.31, 0.80)
    gms = {lv.level: float(f"{lv.gm:.2e}") for lv in b2.levels if lv.gm is not None}
    assert gms == {4.0: 6.87e-5, 6.0: 2.74e-5, 10.0: 5.55e-6, 18.0: 4.57e-6, 40.0: 6.90e-6}
    assert float(f"{b1.levels[0].gm:.2e}") == 4.27e-5


@rs.needs_live_store()
def test_live_golden_rig_wells_resolved_then_selected_out_by_method(golden_frame):
    rig = golden_frame[(golden_frame.cast_batch == "batch1") & (golden_frame.cast_method == "rig")
                       & (golden_frame.sigma_source == "stored_observation")]
    assert sorted(rig.well) == list(range(5, 13))
    assert set(rig[f"comp.{EO}"]) == {18.0} and set(rig[f"comp_source.{EO}"]) == {"pinned"}
    opts = oc.C2Options(keep=GOLDEN_KEEP, mix=("basis_class",))
    result = oc.compute_c2(golden_frame, opts)
    assert dict(result.steps)["outside --keep"] == len(golden_frame[
        (golden_frame.cast_batch == "batch1") & (golden_frame.cast_method == "rig")])
    # Only the flagged reference wells lack an x; they are counted, never silently lost.
    rows, _ = oc.candidates(golden_frame, opts)
    no_x = rows[rows[f"comp.{EO}"].isna()]
    assert set(no_x.role) == {"reference"} and no_x.flag_reference.all()
    assert dict(result.steps)[f"no value on the x axis ({EO})"] == len(no_x) > 0


@rs.needs_live_store()
def test_live_golden_default_refuses_one_statistic_across_bases(golden_frame):
    values = golden_frame[(golden_frame.cast_batch == "batch2") & (golden_frame.kind == "value")]
    with pytest.raises(PoolRefused) as err:
        pool(values)
    assert list(err.value.fields) == ["basis_class"]
    result = oc.compute_c2(golden_frame, oc.C2Options(keep=GOLDEN_KEEP))
    split = {(g.series, g.basis): g.pool.n for g in result.groups}
    assert split[("batch2", "series_included")] == 11 and split[("batch2", "film_only")] == 1


@rs.needs_live_store()
def test_live_well8_not_poolable_in_no_pooled_statistic(golden_frame):
    """Acceptance 3, with batch-1 rig wells kept in so the flag (not --keep) does it."""
    well8 = golden_frame[(golden_frame.well == 8)]
    assert well8.flag_not_poolable.all()
    result = oc.compute_c2(golden_frame, oc.C2Options(mix=("basis_class",)))
    assert not set(well8.record_id) & result.pooled_ids
    drawn = result.points[result.points.well == 8]
    assert drawn.status.str.startswith("set_aside").all() and len(drawn) == 1
