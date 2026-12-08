"""``measurements.nominal_uncertainty_pct`` — the ± on an entered reference value.

Lane 1 of ``docs/SubAgent docs/nominal_uncertainty_spec.md``: the column, its
store guard, the workflow tag that carries it, the router hop that reads the tag,
and ``resolve_nominal`` (``derive_calibration``'s nominal order, moved to module
level so a printed figure cannot use a different nominal from derive's).

NULL is the assertion wherever no value was stated: unknown must never be spelled
``0.0``, which would read as an exact reference (``SUBAGENT_RULES.md`` §3.1a).
"""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.router import EISResultRouter, RouterContext
from softae.analysis.eis_data import EISResult
from softae.core.data_store import SCHEMA_EPOCHS, DataStore
from softae.workflows.commissioning import (
    AcquiredSpectrum,
    build_commissioning_workflow,
    resolve_nominal,
)

_COLUMN = "nominal_uncertainty_pct"

# [f, |Z|, phase, Z', -Z''] — the layout `EISResult.from_raw` takes. No fit is
# requested, so it only has to be a well-formed spectrum.
_F = np.logspace(5, 0, 12)
_ZREAL = np.full(12, 4000.0)
_ZIMG = np.linspace(-50.0, -900.0, 12)
_RAW = np.column_stack([_F, np.abs(_ZREAL + 1j * _ZIMG),
                        np.degrees(np.arctan2(_ZIMG, _ZREAL)), _ZREAL, -_ZIMG])

#: `measurements` before any migration added a column — the shape an old store has.
_LEGACY_MEASUREMENTS_DDL = """\
CREATE TABLE measurements (
    measurement_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL,
    channel             INTEGER NOT NULL,
    electrode_x_mm      REAL,
    electrode_y_mm      REAL,
    timestamp           TEXT    NOT NULL,
    npts                INTEGER,
    f_min_hz            REAL,
    f_max_hz            REAL,
    measurement_time_s  REAL,
    eis_file_path       TEXT,
    eis_params_json     TEXT    NOT NULL DEFAULT '{}'
)"""


@pytest.fixture
def store(tmp_path: Path):
    ds = DataStore(tmp_path / "project")
    yield ds
    ds.close()


@pytest.fixture
def run_id(store: DataStore) -> str:
    return store.start_run("nominal_uncertainty")


def _eis(channel: int = 3) -> EISResult:
    n = 10
    return EISResult(
        channel=channel,
        frequency=np.logspace(2, 5, n),
        z_magnitude=np.full(n, 1000.0),
        phase=np.full(n, -10.0),
        z_real=np.full(n, 980.0),
        z_imag_neg=np.full(n, 170.0),
        timestamp=datetime(2026, 12, 8, 12, 0, 0),
        measurement_time_s=5.0,
    )


def _column_info(store: DataStore) -> tuple | None:
    return next((tuple(r) for r in store._conn.execute(
        "PRAGMA table_info(measurements)").fetchall() if r[1] == _COLUMN), None)


def _stored(store: DataStore, mid: int):
    return store._conn.execute(
        f"SELECT {_COLUMN} FROM measurements WHERE measurement_id = ?",
        (mid,)).fetchone()[0]


def _row_count(store: DataStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]


# ── Migration ────────────────────────────────────────────────────────────────


def test_migrate_nominal_uncertainty_adds_nullable_real_no_default(store):
    info = _column_info(store)
    assert info is not None, "column missing after open"
    _, _, declared, notnull, default, _ = info
    assert (declared.upper(), notnull, default) == ("REAL", 0, None)


def test_migrate_nominal_uncertainty_existing_rows_read_null(tmp_path: Path):
    project = tmp_path / "legacy"
    (project / "db").mkdir(parents=True)
    conn = sqlite3.connect(str(project / "db" / "softae.db"))
    conn.execute(_LEGACY_MEASUREMENTS_DDL)
    conn.execute("INSERT INTO measurements (run_id, channel, timestamp, npts) "
                 "VALUES ('old_run', 3, '2026-01-01T00:00:00Z', 25)")
    conn.commit()
    conn.close()

    with DataStore(project) as ds:
        assert _column_info(ds) is not None
        rows = ds._conn.execute(
            f"SELECT channel, npts, {_COLUMN} FROM measurements").fetchall()
    # No backfill: the historical row reads unknown, not a value.
    assert [tuple(r) for r in rows] == [(3, 25, None)]


def test_migrate_nominal_uncertainty_adds_no_schema_epoch():
    assert not any(_COLUMN in note for _, _, note in SCHEMA_EPOCHS)


# ── record_measurement ───────────────────────────────────────────────────────


def test_record_measurement_uncertainty_roundtrips_value(store, run_id):
    mid = store.record_measurement(run_id, _eis(), nominal_value=1e8,
                                   nominal_uncertainty_pct=5)
    assert _stored(store, mid) == 5.0
    (row,) = store.query_measurements(run_id=run_id)
    assert (row["nominal_value"], row[_COLUMN]) == (1e8, 5.0)


def test_record_measurement_uncertainty_absent_stores_null_not_zero(store, run_id):
    mid = store.record_measurement(run_id, _eis(), nominal_value=1e8)
    # `is None`, not falsy: 0.0 would pass a falsy check and claim an exact value.
    assert _stored(store, mid) is None


def test_record_measurement_uncertainty_without_nominal_raises_no_row(store, run_id):
    with pytest.raises(ValueError, match="without a nominal_value"):
        store.record_measurement(run_id, _eis(), nominal_uncertainty_pct=5.0)
    assert _row_count(store) == 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0, 100.0])
def test_record_measurement_uncertainty_out_of_range_raises_no_row(store, run_id, bad):
    with pytest.raises(ValueError, match="0 < u < 100"):
        store.record_measurement(run_id, _eis(), nominal_value=1e8,
                                 nominal_uncertainty_pct=bad)
    assert _row_count(store) == 0


def test_record_measurement_insert_naming_old_columns_leaves_null(store, run_id):
    """A process still on pre-migration code names its columns and omits this one."""
    store._conn.execute(
        "INSERT INTO measurements (run_id, channel, timestamp, npts, nominal_value) "
        "VALUES (?, 4, '2026-12-08T00:00:00', 10, 1e6)", (run_id,))
    store._conn.commit()
    (mid,) = store._conn.execute(
        "SELECT measurement_id FROM measurements WHERE channel = 4").fetchone()
    assert _stored(store, mid) is None


# ── Router hop: workflow tag → column ────────────────────────────────────────


def _commissioning_step(**kwargs):
    wf = build_commissioning_workflow(
        "reference_r", [11], fixture_id="mux16", nominal=1e8,
        electrode_mode="two", re_connection="tied_to_ce", **kwargs)
    (step,) = wf.setup
    return step


async def _route(store: DataStore, run_id: str, step) -> dict:
    ctx = RouterContext(data_store=store, run_id=run_id, manager=None,
                        auto_fit=False)
    # `handle` swallows every exception, so the row itself is the evidence.
    assert await EISResultRouter().handle(step, _RAW, ctx) is not None
    (row,) = store.query_measurements(run_id=run_id)
    return row


@pytest.mark.asyncio
async def test_router_uncertainty_tag_reaches_column(store, run_id):
    row = await _route(store, run_id, _commissioning_step(nominal_uncertainty_pct=5.0))
    assert (row["role"], row["nominal_value"], row[_COLUMN]) == ("reference_r", 1e8, 5.0)


@pytest.mark.asyncio
async def test_router_uncertainty_tag_absent_stores_null(store, run_id):
    row = await _route(store, run_id, _commissioning_step())
    assert row["nominal_value"] == 1e8
    assert row[_COLUMN] is None


# ── Workflow tag ─────────────────────────────────────────────────────────────


def test_build_commissioning_workflow_uncertainty_tag_present_only():
    given = build_commissioning_workflow("reference_r", [3, 4], nominal=1e8,
                                         electrode_mode="two",
                                         nominal_uncertainty_pct=5)
    assert [s.tags[_COLUMN] for s in given.setup] == ["5.0", "5.0"]
    assert given.metadata[_COLUMN] == 5

    omitted = build_commissioning_workflow("reference_r", [3], nominal=1e8,
                                           electrode_mode="two")
    assert _COLUMN not in omitted.setup[0].tags
    assert omitted.metadata[_COLUMN] is None


# ── resolve_nominal ──────────────────────────────────────────────────────────


def test_resolve_nominal_order_override_recorded_fallback_none():
    own = AcquiredSpectrum(3, None, None, nominal=1e6)
    unrecorded = AcquiredSpectrum(4, None, None, nominal=None)
    nan_recorded = AcquiredSpectrum(5, None, None, nominal=math.nan)
    fallback = {"reference_r": 2e6}
    override = {"reference_r": 5e6}

    # Override wins over the row's own value, for every acquisition of the role.
    assert resolve_nominal("reference_r", own, fallback, override) == (5e6, "override")
    # An override for another role does not apply.
    assert resolve_nominal("reference_r", own, fallback,
                           {"blank_load": 9e9}) == (1e6, "recorded")
    # The row's own value wins over the role fallback.
    assert resolve_nominal("reference_r", own, fallback, {}) == (1e6, "recorded")
    # None and NaN both mean "recorded none of its own".
    assert resolve_nominal("reference_r", unrecorded, fallback, {}) == (
        2e6, "role_fallback")
    assert resolve_nominal("reference_r", nan_recorded, fallback, {}) == (
        2e6, "role_fallback")
    assert resolve_nominal("reference_r", unrecorded, {}, {}) == (None, "none")
    assert resolve_nominal("reference_r", unrecorded, None, None) == (None, "none")
