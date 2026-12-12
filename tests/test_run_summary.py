"""The run-summary collector and writer against the reference adopt run (spec §3, §4, §7, §9).

Every test rebuilds the reference run from ``tests/support/run_summary_reference.py``
into ``tmp_path`` through the real DataStore schema; the live store is never read.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path

import pytest

from softae.core import run_summary as rs
from softae.core.run_summary_render import table_lines
from tests.support import run_summary_reference as ref


def _collect(root: Path) -> rs.RunSummary:
    conn = rs.connect_ro(root / "db" / "softae.db")
    try:
        return rs.collect_run_summary(conn, root, ref.RUN_ID, catalog=ref.reference_catalog(),
                                      catalog_source="reference catalog")
    finally:
        conn.close()


def _sql(root: Path, *statements: tuple[str, tuple]) -> None:
    conn = sqlite3.connect(root / "db" / "softae.db")
    try:
        for sql, args in statements:
            conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def _settle_row(mid: int, channel: int) -> tuple[str, tuple]:
    prod = next(m for m in ref.MEASUREMENTS if m["channel"] == channel)
    return ("INSERT INTO measurements (measurement_id, run_id, channel, timestamp, "
            "payload_path, sample_uuid, certification) VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (mid, ref.RUN_ID, channel, prod["timestamp"], "runs/missing.nc",
             prod["sample_uuid"]))


def _well(summary: rs.RunSummary, well: str) -> rs.WellSummary:
    return next(w for w in summary.wells if w.well == well)


def _ceilings(summary: rs.RunSummary) -> list[int | None]:
    return [w.n_above for w in summary.wells]


@pytest.fixture
def root(tmp_path) -> Path:
    return ref.build_reference_project(tmp_path / "proj")


def _markdown(summary: rs.RunSummary) -> str:
    return rs.render_pair(summary, "regenerated")[0]


# ── golden ───────────────────────────────────────────────────────────────────

def test_run_summary_reference_adopt_run_reproduces_target_table(root):
    md = _markdown(_collect(root))
    lines = md.splitlines()
    assert "\n".join(line for line in lines if line.startswith("|")) + "\n" == ref.EXPECTED_TABLE
    assert ref.EXPECTED_CONDITIONS in lines


def test_run_summary_reference_csv_full_precision_round_trips(root):
    summary = _collect(root)
    rows = list(csv.DictReader(io.StringIO(rs.render_pair(summary, "hook")[1])))
    stored = {ch: json.loads(obs) for _id, ch, _it, _p, obs in ref.DOE_ROWS}
    assert [r["well"] for r in rows] == [str(ch) for ch in range(1, 9)]
    for row in rows:
        obs = stored[int(row["well"])]
        assert float(row["reported_S_per_cm"]) == obs["reported"]
        r_film = obs["R_film_ohm"]                          # null on the regime-C wells
        assert row["R_film_ohm"] == ("" if r_film is None else repr(r_film))
        assert r_film is None or float(row["R_film_ohm"]) == r_film
        assert float(row["max_abs_Z_ohm"]) == max(ref.Z_MAG[int(row["well"])])
        assert float(row["z_max_ohm"]) == ref.Z_MAX_OHM
        assert row["driedfrac_Acrylic_acid_label"] == "PAA (dried vol. fraction)"
        assert row["calibration_hash"] == "374cf84eea4cca72"
    assert rows[4]["settle_excluded"] == "absent"


# ── ceiling (§3.5) ───────────────────────────────────────────────────────────

def test_run_summary_ceiling_count_strictly_above_threshold(tmp_path):
    third_largest = sorted(ref.Z_MAG[4])[-3]
    root = ref.build_reference_project(tmp_path / "p", z_max_ohm=third_largest)
    assert _well(_collect(root), "4").n_above == 2          # the equal point is not above


def test_run_summary_ceiling_unknown_when_spectrum_unreadable_never_no(root):
    (root / Path(ref.MEASUREMENTS[0]["payload_path"])).write_bytes(b"not a netcdf file")
    summary = _collect(root)
    assert _well(summary, "1").n_above is None
    assert table_lines(summary)[2].endswith("| Unknown |")
    assert any("spectrum unreadable" in n for n in _well(summary, "1").notes)


def test_run_summary_ceiling_unknown_when_snapshot_lacks_threshold_never_no(root):
    (root / "runs" / ref.RUN_ID / "config_snapshot.toml").write_text(
        "[eis]\nobjective = 'auto'\n", encoding="utf-8")
    summary = _collect(root)
    assert summary.z_max_ohm is None and _ceilings(summary) == [None] * 8
    assert all(line.endswith("| Unknown |") for line in table_lines(summary)[2:])


def test_run_summary_ceiling_uses_run_snapshot_not_current_config(tmp_path):
    root = ref.build_reference_project(tmp_path / "p", z_max_ohm=ref.OLD_Z_MAX_OHM)
    assert _ceilings(_collect(root)) == [0, 0, 0, 5, 6, 0, 0, 11]


# ── spectrum choice (§3.4) and row shapes ────────────────────────────────────

def test_collect_production_row_preferred_over_settle_rounds(root):
    _sql(root, _settle_row(4766, 1), _settle_row(4799, 1))    # one before, one after
    assert _well(_collect(root), "1").measurement_id == 4774


def test_collect_incomplete_production_read_uses_last_settle_row_with_note(root):
    _sql(root, _settle_row(4767, 2),
         ("DELETE FROM conditions WHERE measurement_id = ?", (4775,)),
         ("DELETE FROM measurements WHERE measurement_id = ?", (4775,)))
    with open(root / "runs" / ref.RUN_ID / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "production_read_incomplete", "channel": 2,
                             "fell_back_to": "last_settle_round"}) + "\n")
    well = _well(_collect(root), "2")
    assert well.measurement_id == 4767
    assert any("production read incomplete" in n for n in well.notes)


def test_collect_channel_zero_trial_not_assigned_to_a_channel(tmp_path):
    _id, _ch, _it, params, obs = ref.DOE_ROWS[2]
    root = ref.build_reference_project(tmp_path / "p",
                                       doe_rows=[*ref.DOE_ROWS, (900, 0, 8, params, obs)])
    summary = _collect(root)
    trial = summary.wells[-1]
    assert (trial.well, trial.channel, trial.measurement_id) == ("trial 8", 0, None)
    assert table_lines(summary)[-1] == "| trial 8 | 0 | 4.95 ×10⁻⁶ | Value | — |"


def test_collect_forward_row_null_observation_not_measured_with_note(tmp_path):
    first = (*ref.DOE_ROWS[0][:4], None)
    root = ref.build_reference_project(tmp_path / "p", doe_rows=[first, *ref.DOE_ROWS[1:]])
    summary = _collect(root)
    assert table_lines(summary)[2] == "| 1 | 0.08 | — | Not measured | No |"
    assert any("doe_parameters 864" in n for n in _well(summary, "1").notes)


def test_collect_multi_axis_one_column_per_param(tmp_path):
    rows = [(i, ch, it, json.dumps({**json.loads(p), "ratio_Ethylene_oxide_Lithium_chloride":
                                    18.0}), obs) for i, ch, it, p, obs in ref.DOE_ROWS]
    summary = _collect(ref.build_reference_project(tmp_path / "p", doe_rows=rows))
    assert summary.param_keys == ["ratio_Ethylene_oxide_Lithium_chloride",
                                  "driedfrac_Acrylic_acid"]
    assert table_lines(summary)[0].startswith(
        "| Well | Ethylene oxide:Lithium chloride (molar ratio) | PAA (dried vol. fraction) |")


def test_collect_malformed_observation_names_the_row(tmp_path):
    rows = [(*ref.DOE_ROWS[0][:4], "{not json"), *ref.DOE_ROWS[1:]]
    with pytest.raises(rs.SummaryReadError, match="doe_parameters 864"):
        _collect(ref.build_reference_project(tmp_path / "p", doe_rows=rows))


@pytest.mark.parametrize(("params", "why"), [("{not json", "parameters_json is not JSON"),
                                             ("[0.08]", "parameters_json is not an object")])
def test_collect_malformed_parameters_json_read_error_names_the_row(tmp_path, params, why):
    _id, ch, it, _p, obs = ref.DOE_ROWS[0]
    rows = [(_id, ch, it, params, obs), *ref.DOE_ROWS[1:]]
    with pytest.raises(rs.SummaryReadError, match=f"doe_parameters 864: {why}"):
        _collect(ref.build_reference_project(tmp_path / "p", doe_rows=rows))


@pytest.mark.parametrize("channel", ["three", None, "absent"])
def test_collect_unreadable_adoption_well_channel_read_error_names_the_record(root, channel):
    adoption = json.loads(json.dumps(ref.ADOPTION_JSON))
    if channel == "absent":
        del adoption["wells"][2]["channel"]
    else:
        adoption["wells"][2]["channel"] = channel
    (root / "runs" / ref.RUN_ID / "adoption.json").write_text(json.dumps(adoption),
                                                             encoding="utf-8")
    with pytest.raises(rs.SummaryReadError, match=r"adoption\.json wells\[2\]: channel"):
        _collect(root)


def test_collect_unreadable_well_cast_event_channel_read_error_names_the_event(root):
    with open(root / "runs" / ref.RUN_ID / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"seq": 99, "type": "well_cast", "channel": "x"}) + "\n")
    with pytest.raises(rs.SummaryReadError, match=r"well_cast event \(seq 99\): channel"):
        _collect(root)


def test_collect_label_with_pipe_escaped_in_markdown_raw_in_csv(root):
    from softae.core.formulation import Chemical, ChemicalCatalog

    catalog = ChemicalCatalog()
    catalog.add(Chemical("Acrylic acid", label="PAA|x"))
    conn = rs.connect_ro(root / "db" / "softae.db")
    try:
        summary = rs.collect_run_summary(conn, root, ref.RUN_ID, catalog=catalog)
    finally:
        conn.close()
    assert table_lines(summary)[0] == ("| Well | PAA\\|x (dried vol. fraction) | Conductivity "
                                       "(S/cm) | Kind | Above instrument ceiling? |")
    rows = list(csv.DictReader(io.StringIO(rs.render_pair(summary, "hook")[1])))
    assert rows[0]["driedfrac_Acrylic_acid_label"] == "PAA|x (dried vol. fraction)"


# ── notes (§3.7) ─────────────────────────────────────────────────────────────

def test_run_summary_notes_settle_excluded_well_named(root):
    notes = _collect(root).notes
    assert any(n.startswith("Well 5 excluded from settle (absent)") for n in notes)


def test_run_summary_notes_unadmitted_values_named(root):
    assert "Wells 3, 7: values not admitted (regime B)." in _collect(root).notes


# ── classification (§7) ──────────────────────────────────────────────────────

def test_classify_run_pre_inception_refused(tmp_path):
    rows = [(*r[:4], None) for r in ref.DOE_ROWS]
    assert rs.classify_run("autonomous", 8, 0, 0) == "pre_inception"
    with pytest.raises(rs.SummaryRefused, match="predates per-well observation records"):
        _collect(ref.build_reference_project(tmp_path / "p", doe_rows=rows))


@pytest.mark.parametrize("doe_rows", [None, [(*r[:4], None) for r in ref.DOE_ROWS]],
                         ids=["forward", "no_observation_records"])
def test_classify_run_non_sigma_objective_refused_accurate_message(tmp_path, doe_rows):
    root = ref.build_reference_project(tmp_path / "p", doe_rows=doe_rows)
    ref.set_objective(root, "mean_abs_z")
    with pytest.raises(rs.SummaryRefused) as exc:
        _collect(root)
    assert exc.value.run_class == "not_conductivity"
    assert str(exc.value) == ("run objective is mean_abs_z, not conductivity; the run summary "
                              "covers conductivity runs only")


def test_classify_run_unnamed_objective_refused_as_unknown(root):
    ref.set_objective(root, None)
    with pytest.raises(rs.SummaryRefused, match="run objective is unknown, not conductivity"):
        _collect(root)


def test_classify_run_objective_rule_precedes_pre_inception_after_mode():
    assert rs.classify_run("autonomous", 8, 0, 0, "mean_abs_z") == "not_conductivity"
    assert rs.classify_run("autonomous", 0, 0, 8, "mean_abs_z") == "not_conductivity"
    assert rs.classify_run("simulation", 8, 0, 0, "mean_abs_z") == "not_campaign"
    assert rs.classify_run("autonomous", 8, 0, 0, "sigma") == "pre_inception"


def test_resolved_objective_no_event_is_sigma_first_non_sigma_wins():
    resolved = [{"type": "objective_resolved", "objective": o} for o in ("sigma", "mean_abs_z")]
    assert rs.resolved_objective([]) == "sigma"
    assert rs.resolved_objective(resolved) == "mean_abs_z"


def test_classify_run_cast_only_forward_rows_not_measured(tmp_path):
    assert rs.classify_run("autonomous", 0, 0, 8) == "cast_only"
    summary = _collect(ref.build_reference_project(tmp_path / "p", doe_rows=[]))
    assert (summary.n_closed, summary.n_cast) == (0, 8)
    assert {w.kind for w in summary.wells} == {None}
    assert all("| Not measured |" in line for line in table_lines(summary)[2:])


def test_classify_run_nothing_cast_refused():
    assert rs.classify_run("campaign_adopt", 0, 0, 0) == "nothing_cast"


def test_classify_run_non_campaign_mode_refused():
    assert rs.classify_run("simulation", 8, 8, 8) == "not_campaign"
    assert rs.classify_run("autonomous", 8, 8, 8) == "forward"


# ── write semantics (§4) ─────────────────────────────────────────────────────

def test_run_summary_write_refuses_when_either_file_exists_writes_neither(tmp_path):
    (tmp_path / rs.CSV_NAME).write_text("operator's", encoding="utf-8")
    with pytest.raises(rs.SummaryExists):
        rs.write_run_summary(tmp_path, "md", "csv")
    assert not (tmp_path / rs.MD_NAME).exists()
    assert (tmp_path / rs.CSV_NAME).read_text(encoding="utf-8") == "operator's"
    assert sorted(p.name for p in tmp_path.iterdir()) == [rs.CSV_NAME]


def test_run_summary_write_failure_leaves_no_tmp_files(tmp_path, monkeypatch):
    original, calls = Path.rename, []

    def _second_fails(self, target):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", _second_fails)
    with pytest.raises(OSError, match="disk full"):
        rs.write_run_summary(tmp_path, "md", "csv")
    assert list(tmp_path.iterdir()) == []            # neither file, no .tmp


def test_run_summary_write_foreign_tmp_file_left_untouched(tmp_path):
    stale = tmp_path / (rs.CSV_NAME + ".tmp")
    stale.write_text("not ours", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rs.write_run_summary(tmp_path, "md", "csv")
    assert stale.read_text(encoding="utf-8") == "not ours"
    assert sorted(p.name for p in tmp_path.iterdir()) == [stale.name]


def test_run_summary_write_stale_tmp_files_refused_names_each_writes_nothing(tmp_path):
    stale = [tmp_path / (name + ".tmp") for name in (rs.MD_NAME, rs.CSV_NAME)]
    for path in stale:
        path.write_text("crash leftover", encoding="utf-8")
    with pytest.raises(rs.SummaryExists, match="stale temporary file") as exc:
        rs.write_run_summary(tmp_path, "md", "csv")
    assert all(str(path) in str(exc.value) for path in stale)
    assert all(path.read_text(encoding="utf-8") == "crash leftover" for path in stale)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in stale)
