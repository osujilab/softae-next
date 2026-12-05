"""Which calibration a fit was analysed under, engine → ``record_fit`` → row.

``fit_results.calibration_hash`` / ``calibration_stale_reason`` existed from T11.43 and
were NULL on every stored row: the engine half never put the values on the report
(``floor_provenance_persist_spec.md`` Q1, "slice 1b"). ``calibration_state`` is the
discriminator that lets the pair say *none on file* without spelling it like a fresh
calibration. Every test here runs the real resolution — ``resolve_calibration`` through
the shared ``_CAL_CACHE`` — with only the file read replaced, and reads the row back.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis import calibration as calibration_hub
from softae.analysis.eis import fixture as fixture_mod
from softae.analysis.eis.calibration import hardware_hash, load_calibration
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.fixture import FixtureCorrection
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.report import CALIBRATION_STATES
from softae.analysis.eis.settings import EISSettings, FixtureSettings, GateSettings
from softae.core.data_store import DataStore
from tests.eis_synthetic import as_eis_result

REPO_ROOT = Path(__file__).resolve().parents[1]
CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
GEOMETRY = {"L_cm": 0.2, "t_cm": 0.015, "w_cm": 0.2}
SETTINGS = EISSettings(engine="gated", gates=GateSettings(enabled=False),
                       fixture=FixtureSettings(fixture_id="mux16"))
CAL_COLUMNS = ("calibration_state", "calibration_hash", "calibration_stale_reason")
#: A hash no rig computes: the recorded side of a stale set.
MOVED_HASH = "0000deadbeef0000"


@pytest.fixture(scope="module")
def mux16():
    cal = load_calibration("mux16", root=REPO_ROOT / "calibration" / "eis")
    assert cal is not None, "the committed mux16 calibration must travel with the code"
    return cal


@pytest.fixture()
def on_file(monkeypatch):
    """Make *cal* the fixture's file for this test, behind an empty cache.

    Only ``load_calibration`` is replaced: ``resolve_calibration``'s staleness check,
    the cache and both consumers run as in production. Returns a setter."""
    monkeypatch.setattr(fixture_mod, "_CAL_CACHE", {})

    def _set(cal):
        fixture_mod._CAL_CACHE.clear()      # a second file in one test is a new lookup
        monkeypatch.setattr(calibration_hub, "load_calibration",
                            lambda *a, **k: cal)
    return _set


@pytest.fixture()
def store(tmp_path: Path):
    with DataStore(tmp_path / "cal_identity") as ds:
        yield ds, ds.start_run("cal_identity")


def _spectrum():
    freq = np.logspace(-1.0, 4.0, 41)
    C = 1.0 / (2.0 * np.pi * 1.0e3 * 1.0e5)
    return as_eis_result(freq, 1.0 / (1.0 / 1.0e5 + 1j * 2.0 * np.pi * freq * C),
                         channel=3)


def _row(store, analysed, **kwargs) -> dict:
    """``record_fit`` of *analysed*'s fit with *kwargs* as a caller passes them."""
    ds, run_id = store
    mid = ds.record_measurement(run_id, _spectrum())
    ds.record_fit(mid, analysed.fit, **GEOMETRY, **kwargs)
    return ds.query_fits(measurement_id=mid)[0]


def _stored(row) -> tuple:
    return tuple(row[c] for c in CAL_COLUMNS)


# ── The three states a resolved calibration can be in ────────────────────────────


def test_record_fit_applied_calibration_stores_its_hash_end_to_end(store, mux16, on_file):
    current = hardware_hash()
    assert current, "premise: the rig computes a hardware hash"
    on_file(replace(mux16, hardware_hash=current))

    report = analyze_spectrum(_spectrum(), cell=CELL, settings=SETTINGS)

    # The state names what the engine actually did with the set, not only a label.
    assert report.correction.mode == "series" and report.envelope.phase_rows
    assert (report.calibration_state, report.calibration_hash,
            report.calibration_stale_reason) == ("applied", current, "")
    for kwargs in ({"provenance": report}, {"report": report}):
        assert _stored(_row(store, report, **kwargs)) == ("applied", current, ""), kwargs


def test_record_fit_stale_calibration_stores_dropped_hash_and_reason_end_to_end(
    store, mux16, on_file
):
    on_file(replace(mux16, hardware_hash=MOVED_HASH))

    report = analyze_spectrum(_spectrum(), cell=CELL, settings=SETTINGS)

    # Dropped, not applied: no subtraction, and no commissioned floor rows.
    assert report.correction.mode == "none" and report.envelope.phase_rows == ()
    row = _row(store, report, provenance=report)
    assert row["calibration_state"] == "stale"
    assert row["calibration_hash"] == MOVED_HASH
    assert row["calibration_stale_reason"].startswith(
        f"hardware_hash moved: recorded {MOVED_HASH}, current ")


def test_record_fit_no_calibration_on_file_stores_none_not_null_end_to_end(
    store, on_file
):
    on_file(None)

    report = analyze_spectrum(_spectrum(), cell=CELL, settings=SETTINGS)

    assert "no calibration" in report.correction.declined
    # 'none' is an answer; NULL would say nobody recorded one.
    assert _stored(_row(store, report, provenance=report)) == ("none", "", "")


def test_record_fit_stale_and_applied_same_spectrum_sigma_matches_explicit_calibration(
    mux16, on_file
):
    """Resolving once and handing the set to both consumers changes no number: each
    report equals the one built from the same set passed in explicitly."""
    for recorded in (hardware_hash(), MOVED_HASH):
        on_file(replace(mux16, hardware_hash=recorded))
        resolved = analyze_spectrum(_spectrum(), cell=CELL, settings=SETTINGS)
        explicit = analyze_spectrum(
            _spectrum(), cell=CELL, settings=SETTINGS,
            calibration=calibration_hub.resolve_calibration("mux16"))
        assert (resolved.sigma.mode, resolved.sigma.value, resolved.sigma.upper_bound,
                resolved.fit.R1) == (explicit.sigma.mode, explicit.sigma.value,
                                     explicit.sigma.upper_bound, explicit.fit.R1)
        assert resolved.calibration_state == explicit.calibration_state


# ── Nothing consulted ────────────────────────────────────────────────────────────


def test_analyze_spectrum_envelope_and_correction_supplied_not_consulted(
    on_file, monkeypatch
):
    """Both consumers supplied: no calibration is read, so none is named — a lookup
    here would record a set that decided nothing."""
    def _refuse(*_a, **_k):
        raise AssertionError("a calibration was looked up")

    on_file(None)
    monkeypatch.setattr(calibration_hub, "load_calibration", _refuse)
    report = analyze_spectrum(_spectrum(), cell=CELL, settings=SETTINGS,
                              envelope=InstrumentEnvelope(),
                              correction=FixtureCorrection())
    assert (report.calibration_state, report.calibration_hash,
            report.calibration_stale_reason) == ("not_consulted", "", "")


def test_record_fit_legacy_engine_report_not_consulted(store):
    report = analyze_spectrum(_spectrum(), cell=CELL, engine="legacy")
    assert _stored(_row(store, report, report=report)) == ("not_consulted", "", "")


def test_calibration_states_closed_set_every_engine_value_listed():
    """The four values the engine writes are the closed set the reader admits."""
    assert CALIBRATION_STATES == ("applied", "stale", "none", "not_consulted")


def test_record_fit_no_report_calibration_columns_null(store):
    report = analyze_spectrum(_spectrum(), cell=CELL, engine="legacy")
    assert _stored(_row(store, report)) == (None, None, None)
