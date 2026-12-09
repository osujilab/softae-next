"""The value-admission wave's ten ``fit_results`` columns, and the not-judged σ clearing.

``docs/SubAgent docs/eis_value_admission_wave_spec.md`` §5.3, §3.3 and §12 (Lane C). The
report fields these columns read are Lane A's (§12 names them); this lane reads each by
``getattr`` with a default, so reports here are real ``SpectrumReport`` /
``SigmaReport`` objects constructed with the §12 fields, or ``SimpleNamespace`` stand-ins
where an attribute must be absent. Temp-dir stores only.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from softae.analysis.eis.observation import (
    ADMISSION_FIELDS,
    ADMISSION_PROVENANCE_FIELDS,
    BOUND_PROVENANCE_FIELDS,
    CEILING_PROVENANCE_FIELDS,
    FLOOR_PROVENANCE_FIELDS,
    bound_provenance,
)
from softae.analysis.eis.report import HeadroomDecision, SigmaReport, SpectrumReport
from softae.core.data_store import (
    _DDL,
    ADMISSION_COLUMN_TYPES,
    ADMISSION_COLUMNS,
    SCHEMA_EPOCHS,
    DataStore,
)
from tests.test_data_store import _build_legacy_fit_results_db, _make_eis_result

GEOMETRY = {"L_cm": 0.2, "t_cm": 0.015, "w_cm": 0.2}
#: One distinct, non-default value per column, so a column swapped in the INSERT shows.
FILLED = {
    "conductance_check": "would_refuse", "conductance_reason": "",
    "conductance_ratio": 8.76, "conductance_g_lo_S": 3.1e-9, "conductance_f_hz": 0.65,
    "judgement": "judged", "judgement_reason": "",
    "floor_z_lookup_basis": "numerator", "phase_floor_statistic": "stray_corrected",
    "floor_class_state": "provisional",
}
SIGMA_FIELDS = ("conductance_check", "conductance_reason", "conductance_ratio",
                "conductance_g_lo_S", "conductance_f_hz", "judgement", "judgement_reason")


def _fit(R1: float = 1.0e5):
    return SimpleNamespace(model_name="R-RC", R0=10.0, R1=R1, success=True, error_msg="",
                           parameters=[10.0, R1, 1e-9])


def _carrying(values: dict, *, mode: str = "value", **sigma) -> SpectrumReport:
    """A real report whose sigma, decision and envelope carry *values* under §12's names."""
    s = SigmaReport(mode=mode, value=1e-4, R_reported_ohm=1e5, **sigma,
                    **{k: values[k] for k in SIGMA_FIELDS if k in values})
    h = HeadroomDecision(mode=mode, provisional=False, headroom=4.0, floor_tand=2e-3,
                         z_lookup_ohm=3e6, floor_z_anchor_ohm=1e7, floor_row_ids=(11, 12),
                         **{k: values[src] for k, src in (
                             ("z_lookup_basis", "floor_z_lookup_basis"),
                             ("floor_class_state", "floor_class_state")) if src in values})
    env = SimpleNamespace(phase_floor_statistic=values.get("phase_floor_statistic"))
    return SpectrumReport(engine="gated", sigma=s, headroom=h, headroom_source="sweep",
                          envelope=env)


@pytest.fixture
def store(tmp_path: Path):
    with DataStore(tmp_path / "admission") as ds:
        yield ds, ds.start_run("admission_wave", "{}")


def _row(store, *, fit=None, **kwargs) -> dict:
    ds, run_id = store
    mid = ds.record_measurement(run_id, _make_eis_result())
    ds.record_fit(mid, fit or _fit(), **GEOMETRY, **kwargs)
    return ds.query_fits(measurement_id=mid)[0]


def _admission(row: dict) -> dict:
    return {c: row[c] for c in ADMISSION_COLUMNS}


# ── Schema ──────────────────────────────────────────────────────────────────────


def test_data_store_admission_migration_adds_nullable_columns_old_rows_null(tmp_path):
    project = tmp_path / "pre_wave"
    _build_legacy_fit_results_db(project)
    conn = sqlite3.connect(str(project / "db" / "softae.db"))
    before = {r[1] for r in conn.execute("PRAGMA table_info(fit_results)")}
    conn.close()
    # POSITIVE CONTROL: the old store lacks every column, so "added" below is real.
    assert not before & set(ADMISSION_COLUMNS)

    seen = []
    for _ in range(2):                                   # the second open is a no-op
        with DataStore(project) as ds:
            decls = {r[1]: (r[2].upper(), r[3], r[4]) for r in ds._conn.execute(
                "PRAGMA table_info(fit_results)")}
            old = ds._conn.execute(
                "SELECT " + ", ".join(f"{c} IS NULL" for c in ADMISSION_COLUMNS)
                + " FROM fit_results WHERE run_id = 'old_run'").fetchone()
            n_rows = ds._conn.execute("SELECT COUNT(*) FROM fit_results").fetchone()[0]
        seen.append({c: decls[c] for c in ADMISSION_COLUMNS})
        assert tuple(old) == (1,) * len(ADMISSION_COLUMNS) and n_rows == 1
    assert seen[0] == seen[1] == {c: (t, 0, None) for c, t in ADMISSION_COLUMN_TYPES}
    assert not any(c in note for _, _, note in SCHEMA_EPOCHS for c in ADMISSION_COLUMNS)


def test_data_store_admission_columns_fresh_and_migrated_declarations_match(tmp_path, store):
    """The DDL declares each column (the PRAGMA alone cannot tell, since the migration
    also runs on a fresh store), with the observation's names, in §5.3's order."""
    assert ADMISSION_COLUMNS == ADMISSION_PROVENANCE_FIELDS
    assert len(ADMISSION_COLUMNS) == 10
    for name, sql in ADMISSION_COLUMN_TYPES:
        assert f"\n    {name} " in _DDL, f"{name} missing from _DDL"
        line = next(ln for ln in _DDL.splitlines() if ln.strip().startswith(name + " "))
        assert line.split()[1].rstrip(",") == sql, name
    project = tmp_path / "pre_wave_parity"
    _build_legacy_fit_results_db(project)
    with DataStore(project) as migrated:
        upgraded = {r[1]: r[2].upper() for r in migrated._conn.execute(
            "PRAGMA table_info(fit_results)")}
    ds, _ = store
    fresh = {r[1]: r[2].upper() for r in ds._conn.execute("PRAGMA table_info(fit_results)")}
    assert {c: upgraded[c] for c in ADMISSION_COLUMNS} == {c: fresh[c] for c in ADMISSION_COLUMNS}


# ── Round trip, by both routes ──────────────────────────────────────────────────


@pytest.mark.parametrize("route", ["report", "provenance"])
def test_record_fit_admission_columns_each_round_trips(store, route):
    """Every column lands under its own name, by ``report=`` and by ``provenance=`` (the
    router's and the Manual tab's route, §1 "provenance group") alike."""
    row = _row(store, **{route: _carrying(FILLED)})
    assert _admission(row) == FILLED
    # The reasons are '' (checked, nothing to say), not NULL: SQL tells them apart.
    ds, _ = store
    assert tuple(ds._conn.execute(
        "SELECT conductance_reason IS NULL, judgement_reason IS NULL FROM fit_results "
        "WHERE fit_id = ?", (row["fit_id"],)).fetchone()) == (0, 0)


def test_record_fit_report_without_admission_fields_persists_null(store):
    """A report built before Lane A lands carries none of the fields: all ten NULL — and
    so does a report-less row and a bare namespace with no sigma, headroom or envelope."""
    real = SpectrumReport(engine="gated", sigma=SigmaReport(mode="value", value=1e-4,
                                                            R_reported_ohm=1e5))
    for kwargs in ({"report": real}, {"provenance": real}, {},
                   {"provenance": SimpleNamespace()}):
        assert _admission(_row(store, **kwargs)) == dict.fromkeys(ADMISSION_COLUMNS), kwargs
    # POSITIVE CONTROL: the same reader fills them once the fields are there.
    assert _admission(_row(store, report=_carrying(FILLED))) == FILLED


def test_record_fit_empty_string_fields_persist_null(store):
    """§12: an empty string is *not recorded* — the field defaults Lane A ships."""
    empty = {k: ("" if isinstance(v, str) else None) for k, v in FILLED.items()}
    assert _admission(_row(store, report=_carrying(empty))) == dict.fromkeys(
        ADMISSION_COLUMNS)


# ── The reason rule (§12) ──────────────────────────────────────────────────────


REASON_CASES = {
    # check, reason on the report -> (check, reason) in the row
    "ran_nothing_to_say": ("passed", "", ("passed", "")),
    "ran_with_reason": ("unchecked", "route_a_unvalidated",
                        ("unchecked", "route_a_unvalidated")),
    "check_empty_reason_dropped": ("", "orphan", (None, None)),
    "check_absent_reason_absent": (None, None, (None, None)),
    "check_ran_reason_absent": ("not_applicable", None, ("not_applicable", "")),
}


@pytest.mark.parametrize("case", sorted(REASON_CASES))
def test_record_fit_reason_columns_empty_beside_check_null_beside_null_check(store, case):
    check, reason, expected = REASON_CASES[case]
    values = {}
    for pair in (("conductance_check", "conductance_reason"),
                 ("judgement", "judgement_reason")):
        if check is not None:
            values[pair[0]] = check
        if reason is not None:
            values[pair[1]] = reason
    row = _row(store, report=_carrying(values))
    assert (row["conductance_check"], row["conductance_reason"]) == expected
    assert (row["judgement"], row["judgement_reason"]) == expected
    # POSITIVE CONTROL: the column can hold both '' and NULL, so the equality above
    # is not '' and None compared equal somewhere on the way.
    ds, _ = store
    is_null = ds._conn.execute("SELECT conductance_reason IS NULL FROM fit_results "
                               "WHERE fit_id = ?", (row["fit_id"],)).fetchone()[0]
    assert is_null == (expected[1] is None)


# ── §5.2: no comparison made, no provisional flag ──────────────────────────────


@pytest.mark.parametrize("state, expected", [
    ("unresolved", None), ("no_coverage", None),
    # Controls: a comparison was made, or the report predates the field — unchanged.
    ("ok", 0), ("provisional", 0), ("", 0), (None, 0),
])
def test_record_fit_unchecked_class_state_floor_class_provisional_null(store, state,
                                                                        expected):
    values = {} if state is None else {"floor_class_state": state}
    row = _row(store, provenance=_carrying(values))
    assert row["floor_class_provisional"] == expected
    assert row["floor_class_state"] == (state or None)


# ── §3.3: not judged ───────────────────────────────────────────────────────────


def _not_judged(mode: str = "not_judged") -> SpectrumReport:
    s = SigmaReport(mode=mode, R_reported_ohm=1e5, fit_implied_sigma=2e-5,
                    regime="U", regime_reason="incoherent", regime_aware=True,
                    judgement="not_judged", judgement_reason="incoherent")
    return SpectrumReport(engine="gated", sigma=s)


def test_data_store_not_judged_sigma_s_per_cm_null(store):
    row = _row(store, report=_not_judged())
    assert row["report_mode"] == "not_judged" and row["sigma_is_bound"] == 0
    assert row["sigma_S_per_cm"] is None
    assert (row["judgement"], row["judgement_reason"]) == ("not_judged", "incoherent")
    # POSITIVE CONTROL: the same report stating a value keeps K/R1 in the column.
    assert _row(store, report=_not_judged(mode="value"))["sigma_S_per_cm"] is not None


def test_data_store_not_judged_provenance_path_records_judgement(store):
    """The router's route: the judgement reaches the row though the gate columns do not
    move (P.18 — what ``sigma_S_per_cm`` holds there is out of this wave's scope)."""
    row = _row(store, provenance=_not_judged())
    assert (row["judgement"], row["judgement_reason"]) == ("not_judged", "incoherent")
    assert row["report_mode"] == "split"                  # P.18: gate columns unmoved


# ── The reader itself ──────────────────────────────────────────────────────────


class _Raises:
    def __getattr__(self, name):
        raise RuntimeError(name)


@pytest.mark.parametrize("broken_part, lost", [
    ("sigma", CEILING_PROVENANCE_FIELDS + ADMISSION_FIELDS),
    ("headroom", (*FLOOR_PROVENANCE_FIELDS, "floor_z_lookup_basis", "floor_class_state")),
    ("envelope", ("phase_floor_statistic",)),
])
def test_bound_provenance_unreadable_part_costs_its_own_fields_only(broken_part, lost):
    """One object that cannot be read costs the fields that come off it, once logged;
    every other field still reads (positive control: the same report, unbroken)."""
    from structlog.testing import capture_logs

    report = _carrying(FILLED, mode="bound", upper_bound=3e-7, upper_bound_f_hz=1e3,
                       upper_bound_eps_deg=0.14, upper_bound_basis="loss_at_numerator")
    parts = {"sigma": report.sigma, "headroom": report.headroom,
             "envelope": report.envelope, "headroom_source": "sweep"}
    whole = bound_provenance(SimpleNamespace(**parts))
    assert all(whole[k] is not None for k in lost), "control: each lost field reads"
    with capture_logs() as logs:
        p = bound_provenance(SimpleNamespace(**{**parts, broken_part: _Raises()}))
    assert all(p[k] is None for k in lost)
    assert {k: p[k] for k in p if k not in lost} == {k: whole[k] for k in whole
                                                     if k not in lost}
    assert [e["event"] for e in logs] == ["bound_provenance_unreadable"]
    assert bound_provenance(None) is None


def test_bound_provenance_parts_partition_the_fields():
    """The three independently-read parts supply every field exactly once."""
    from softae.analysis.eis import observation as ob

    fields = [f for _, part in ob._PARTS for f in part]
    assert sorted(fields) == sorted(BOUND_PROVENANCE_FIELDS)
    assert len(fields) == len(set(fields))
    report = _carrying(FILLED)
    for read, part in ob._PARTS:
        assert set(read(report)) == set(part), read.__name__   # order: bound_provenance's
