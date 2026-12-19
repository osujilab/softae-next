"""The loader: one record per read, nothing dropped, the store untouched (spec §2, §9)."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from softae.core import run_summary
from softae.reports import loader, sources, timeaxis
from softae.reports.contract import LiveRunRefused, Selection, SelectionError
from tests.support import reports_store as rs

NEW_YORK = ZoneInfo("America/New_York")


@pytest.fixture
def root(tmp_path):
    return rs.build_reports_project(tmp_path / "proj")


def _load(root, selection: Selection, **kw):
    conn = sources.connect_ro(rs.store_file(root))
    try:
        return loader.load(conn, root, selection, db_path=rs.store_file(root), **kw)
    finally:
        conn.close()


def test_load_never_drops_a_row_one_record_per_measurement_and_orphan_doe(root):
    frame, _ = _load(root, Selection(runs=(rs.READ, rs.PINNED, rs.SIM)))
    # READ: 7 settle + 7 production; PINNED: 2; SIM: 3 DOE rows with no spectrum
    assert len(frame) == 19
    assert sorted(frame[frame.read_run_id == rs.SIM].record_id) == ["d700", "d701", "d702"]


def test_load_settle_rounds_flagged_production_rows_carry_the_claim(root):
    frame, _ = _load(root, Selection(runs=(rs.READ,)))
    settle = frame[frame.flag_settle_round]
    assert len(settle) == 7 and set(settle.kind) == {"none"}
    assert set(frame[~frame.flag_settle_round].doe_id) == {501, 502, 503, 504, 505, 506, 507}


def test_load_production_row_choice_matches_run_summary(root):
    frame, _ = _load(root, Selection(runs=(rs.READ,)))
    conn = sources.connect_ro(rs.store_file(root))
    try:
        summary = run_summary.collect_run_summary(conn, root, rs.READ, catalog_source="none",
                                                  catalog=_empty_catalog())
    finally:
        conn.close()
    mine = {int(r.well): int(r.measurement_id) for r in frame[frame.doe_id != "NA"]
            .itertuples()}
    assert mine == {w.channel: w.measurement_id for w in summary.wells}


def _empty_catalog():
    from softae.core.formulation import ChemicalCatalog

    return ChemicalCatalog()


def test_load_unknowns_spelled_unknown_or_na_never_zero(root):
    frame, _ = _load(root, Selection(runs=(rs.SIM,)))
    assert set(frame.n_anneals) == {"unknown"}
    assert set(frame.board_id) == {"unknown"} and set(frame.well) == {"NA"}
    assert set(frame.read_at_utc) == {"NA"} and frame.flag_cond_missing.all()


def test_load_live_run_refused_without_allow_live(root):
    with pytest.raises(LiveRunRefused) as err:
        _load(root, Selection(runs=(rs.LIVE,)))
    assert err.value.run_ids == [rs.LIVE]


def test_load_live_run_read_under_allow_live_recorded_in_manifest(root):
    frame, manifest = _load(root, Selection(runs=(rs.LIVE,), allow_live=True))
    assert frame.flag_run_live.all() and manifest.overrides["allow_live"] == [rs.LIVE]


def test_select_runs_ambiguous_prefix_refused(root):
    with pytest.raises(SelectionError, match="matches 2 runs"):
        _load(root, Selection(runs=("20261201T1",)))


def test_load_store_bytes_unchanged_read_only(root):
    before = rs.store_file(root).read_bytes()
    _load(root, Selection(runs=(rs.READ, rs.PINNED, rs.SIM)))
    assert rs.store_file(root).read_bytes() == before


def test_load_payload_hashed_and_ceiling_counted(root):
    frame, manifest = _load(root, Selection(runs=(rs.READ,)))
    prod = frame[~frame.flag_settle_round].set_index("well")
    assert prod.loc[6, "n_above_zmax"] == 1 and bool(prod.loc[6, "flag_above_zmax"])
    assert prod.loc[1, "payload_sha256"] in manifest.inputs.values()
    assert f"runs/{rs.READ}/adoption.json" in manifest.inputs


def test_load_withheld_reason_from_event_else_not_recorded(root):
    frame, _ = _load(root, Selection(runs=(rs.READ,)))
    prod = frame[~frame.flag_settle_round].set_index("well")
    assert prod.loc[2, "withheld_reason"] == "withheld_regime"
    assert prod.loc[1, "withheld_reason"] == "not_recorded"


def test_timeaxis_naive_local_across_dst_boundary_to_utc():
    summer = timeaxis.to_utc("2026-11-01T00:30:00", naive_is="local", tz=NEW_YORK)
    winter = timeaxis.to_utc("2026-11-02T00:30:00", naive_is="local", tz=NEW_YORK)
    assert summer == datetime(2026, 11, 1, 4, 30, tzinfo=timezone.utc)     # EDT, UTC-4
    assert winter == datetime(2026, 11, 2, 5, 30, tzinfo=timezone.utc)     # EST, UTC-5


def test_timeaxis_fall_back_repeated_hour_reads_first_occurrence_daylight():
    """2026-11-01 01:30 New York happens twice; fold=0 takes the EDT pass (docstring)."""
    got = timeaxis.to_utc("2026-11-01 01:30:00", naive_is="local", tz=NEW_YORK)
    assert got == datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc)       # EDT, UTC-4
    after = timeaxis.to_utc("2026-11-01 02:30:00", naive_is="local", tz=NEW_YORK)
    assert after - got == timedelta(hours=2)                                # 1 h + the repeat


def test_timeaxis_spring_gap_stamp_reads_pre_transition_offset():
    """2026-03-08 02:30 New York never happened on the wall clock; read as EST (fold=0)."""
    got = timeaxis.to_utc("2026-03-08 02:30:00", naive_is="local", tz=NEW_YORK)
    assert got == datetime(2026, 3, 8, 7, 30, tzinfo=timezone.utc)


def test_timeaxis_epoch_for_uses_interval_and_unknown_outside():
    epochs = timeaxis.calibration_epochs([
        {"calibration_id": 1, "hardware_hash": "a", "created_at": "2026-11-01T09:00:00",
         "superseded_at": "2026-11-05T09:00:00"},
        {"calibration_id": 2, "hardware_hash": "b", "created_at": "2026-11-06T09:00:00",
         "superseded_at": None}], tz=NEW_YORK)
    at = datetime(2026, 11, 3, tzinfo=timezone.utc)
    gap = datetime(2026, 11, 5, 18, tzinfo=timezone.utc)
    assert timeaxis.epoch_for(at, epochs) == "a"
    assert timeaxis.epoch_for(gap, epochs) == "unknown"
    assert timeaxis.epoch_for(datetime(2027, 1, 1, tzinfo=timezone.utc), epochs) == "b"


# ── the live store, read-only ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def december():
    conn = sources.connect_ro(rs.live_store_file())
    try:
        frame, _ = loader.load(conn, rs.LIVE_PROJECT, Selection(runs=rs.DECEMBER_RUNS,
                                                                read_spectra=False))
    finally:
        conn.close()
    return frame


_CSV = {"kind": "kind", "reported": "reported_S_per_cm", "basis": "basis",
        "admitted": "admitted", "cal_hash": "calibration_hash"}


def _as_csv(value) -> str:
    if value in ("NA", "none"):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


@rs.needs_live_store()
def test_live_december_80_records_equal_run_summary_csv_cell_for_cell(december):
    """Acceptance 1."""
    stated = december[december.sigma_source == "stored_observation"]
    assert len(stated) == 80
    compared = 0
    for run in stated.read_run_id.unique():
        path = rs.LIVE_PROJECT / "runs" / run / "run_summary.csv"
        if not path.is_file():
            continue
        cells = {r["well"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
        for rec in stated[stated.read_run_id == run].itertuples():
            row = cells[str(rec.well)]
            assert {k: _as_csv(getattr(rec, k)) for k in _CSV} == \
                {k: row[v] for k, v in _CSV.items()}, (run, rec.well)
            compared += 1
    assert compared == 80


@rs.needs_live_store()
def test_live_corpus_visits_every_branch_the_design_exists_for(december):
    """Acceptance 7 (SUBAGENT_RULES §3.2): each branch is entered by real data."""
    conn = sources.connect_ro(rs.live_store_file())
    try:
        sim, _ = loader.load(conn, rs.LIVE_PROJECT, Selection(modes=("simulation",),
                                                              read_spectra=False))
    finally:
        conn.close()
    sources_ = december.filter(like="comp_source.")
    counts = {"comp_source = pinned": int((sources_ == "pinned").to_numpy().sum()),
              "flag_not_poolable": int(december.flag_not_poolable.sum()),
              "flag_spectated": int(december.flag_spectated.sum()),
              "kind = upper_bound": int((december.kind == "upper_bound").sum()),
              "realness = simulated": int((sim.realness == "simulated").sum())}
    assert all(n > 0 for n in counts.values()), counts
    assert counts["realness = simulated"] == len(sim) >= 831
