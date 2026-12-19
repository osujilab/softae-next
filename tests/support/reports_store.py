"""A small project for the analysis-suite tests, built through the real DataStore schema.

Six runs, each standing for one shape the loader must handle (spec §1, §2):

* ``CAST_RIG``   autonomous rig cast whose spec PINS EO:Li 18 (never in its params);
* ``CAST_HAND``  the hand cast the adoption names first;
* ``READ``       a two-source campaign_adopt read of board 7: values of two bases, a bound,
                 an unmeasured reference, settle rounds, an altered (not-poolable) well;
* ``PINNED``     an autonomous fixedcast ``…b`` run whose spec pins EO:Li 10 (the 12b shape);
* ``SIM``        a simulation run with synthetic objective values and no spectra;
* ``LIVE``       a campaign run still writing rows (no ``finished_at``).

The live store is never touched; every test builds this into ``tmp_path``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

CAST_RIG = "20261201T100000Z_fixedcast_peo-licl_TestBoard_2026-12-batch1"
CAST_HAND = "20261201T110000Z_batch1hand_peo-licl_TestBoard_2026-12_handcast"
READ = "20261202T100000Z_batch1hand_peo-licl_TestBoard_2026-12_adopt"
PINNED = "20261203T100000Z_fixedcast_peo-paa_TestBoard3_2026-12b"
SIM = "20261204T100000Z_bo_campaign"
LIVE = "20261205T100000Z_batch2hand_peo-licl_TestBoard_2026-12_adopt"

EO_LI = "ratio_Ethylene_oxide_Lithium_chloride"
PAA = "driedfrac_Acrylic_acid"
CAL_HASH = "cafe0001cafe0001"
FREQ = [1e5, 1e4, 1e3, 1e2, 10.0]


def observation(kind: str | None, reported: float | None, basis: str, *, regime: str = "B",
                admitted: bool = False, lower: float | None = None, floor: str = "ok",
                cal_hash: str = CAL_HASH) -> str:
    return json.dumps({
        "kind": kind, "reported": reported, "lower": lower, "regime": regime,
        "regime_reason": "valley_then_rise" if kind else "too_many_nonphysical",
        "basis": basis, "admitted": admitted, "classified": kind is not None,
        "regime_aware": True, "R_film_ohm": 1e6 if kind else None, "R_film_basis": basis,
        "calibration": {"calibration_state": "applied", "calibration_hash": cal_hash,
                        "calibration_stale_reason": ""},
        "bound_provenance": {"floor_class_state": floor, "phase_floor_statistic": "raw"}})


#: READ wells: channel → (method, adoption params, observation, extras).
READ_WELLS = {
    1: ("hand", {EO_LI: 18.0, "target_thickness_um": 200.0},
        observation("value", 2e-5, "sum"), {}),
    2: ("hand", {EO_LI: 6.0, "target_thickness_um": 200.0},
        observation("value", 4e-5, "sum"), {"untold": "withheld_regime"}),
    3: ("rig", {"thickness_um": 200.0},
        observation("value", 9e-5, "regime_a_fit_rb", regime="A", admitted=True),
        {"verdict": "spectated"}),
    4: ("rig", {"thickness_um": 200.0},
        observation("value", 2e-4, "regime_a_fit_rb", regime="A", admitted=True),
        {"altered": True}),
    5: ("hand", {EO_LI: 4.0, "target_thickness_um": 200.0},
        observation("upper_bound", 7e-5, "loss_at_numerator", floor="provisional"), {}),
    6: ("hand", {PAA: 1.0, "target_thickness_um": 200.0},
        observation(None, None, ""), {"reference": True}),
    7: ("hand", {EO_LI: 6.0, "target_thickness_um": 200.0},
        observation("value", 3e-5, "split_bulk", regime="U"), {}),
}


def _insert(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = ", ".join(row)
    conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})",
                 list(row.values()))


def _experiment(conn, run_id: str, mode: str, campaign: str, *, status: str = "done",
                finished: bool = True) -> None:
    stamp = f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}T{run_id[9:11]}:00:00+00:00"
    _insert(conn, "experiments", {"run_id": run_id, "workflow_name": run_id,
                                  "workflow_mode": mode, "campaign": campaign,
                                  "started_at": stamp, "status": status,
                                  "finished_at": stamp if finished else None})


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value, indent=1)
    path.write_text(text, encoding="utf-8")


def _payload(root: Path, run_id: str, channel: int, z_top: float) -> str:
    import xarray as xr

    rel = f"runs/{run_id}/data/eis/production_ch{channel}.nc"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    z = [z_top / 10 ** i for i in range(len(FREQ))]
    xr.Dataset({"z_mag": ("frequency_hz", z)}, coords={"frequency_hz": FREQ}).to_netcdf(
        path, engine="h5netcdf")
    return rel


def _provenance(root: Path, run_id: str, axes: list[dict]) -> None:
    _write(root / "runs" / run_id / "provenance.json",
           {"spec": {"general_formulation": {"axes": axes}}})


def _read_run(conn, root: Path) -> None:
    run_dir = root / "runs" / READ
    wells, events, mid = [], [], 100
    for ch, (method, params, obs, extra) in READ_WELLS.items():
        uuid = f"SAM-read-{ch}"
        source = CAST_HAND if method == "hand" else CAST_RIG
        wells.append({"channel": ch, "iteration": ch - 1, "sample_uuid": uuid,
                      "params": params, "method": method, "source_run_id": source,
                      "predicted_thickness_um": 200.0,
                      "altered": ({"at": "2026-12-02T09:00:00-05:00", "note": "strip removed"}
                                  if extra.get("altered") else None)})
        _insert(conn, "doe_parameters", {"doe_id": 500 + ch, "run_id": READ, "channel": ch,
                                         "iteration": ch - 1,
                                         "parameters_json": json.dumps(params),
                                         "observation_json": obs})
        for cert, offset in ((None, 0), ("settled", 50)):
            _insert(conn, "measurements", {
                "measurement_id": mid + offset + ch, "run_id": READ, "channel": ch,
                "timestamp": f"2026-12-02T{8 + offset // 50:02d}:{ch:02d}:00", "role": "sample",
                "sample_uuid": uuid, "certification": cert,
                "well_verdict": extra.get("verdict", "settled") if cert else None,
                "invalid_reason": ("not_poolable: altered 2026-12-02" if extra.get("altered")
                                   and cert else None),
                "re_connection": "bridged_by_sample",
                "payload_path": _payload(root, READ, ch, 1e6 * ch) if cert else None})
        _insert(conn, "conditions", {"measurement_id": mid + 50 + ch, "run_id": READ,
                                     "stage": "measurement",
                                     "timestamp": f"2026-12-02T{14}:{ch:02d}:00+00:00",
                                     "stage_temp_sp_C": 27.0, "stage_temp_pv_C": 27.1,
                                     "chamber_air_C": 24.0, "rh_sp_pct": 22.0,
                                     "rh_pv_pct": 22.4})
        if extra.get("untold"):
            events.append({"type": "result_untold", "iteration": ch - 1, "channel": ch,
                           "withheld": extra["untold"]})
    _write(run_dir / "adoption.json", {
        "adopted_from": CAST_HAND, "board_id": 7, "wells": wells,
        "sources": [{"run_id": CAST_HAND, "method": "hand"},
                    {"run_id": CAST_RIG, "method": "rig"}],
        "anneal": {"actual_hold_s": 7200.0, "target_C": 95}})
    _write(run_dir / "settle.json", [{"settle_outcome": "settled", "n_rounds": 2,
                                     "excluded": {"6": "reference", "3": "spectated"},
                                     "set_aside": [], "settle_excluded_references": [6]}])
    _write(run_dir / "events.jsonl", "".join(json.dumps(e) + "\n" for e in events))
    _write(run_dir / "config_snapshot.toml", "[eis.instrument]\nz_max_ohm = 5000000.0\n")


def _pinned_run(conn, root: Path) -> None:
    _provenance(root, PINNED, [
        {"kind": "molar_ratio", "a": "Ethylene oxide", "b": "Lithium chloride",
         "low": 10.0, "high": 10.0},
        {"kind": "dried_fraction", "a": "Acrylic acid", "low": 0.0, "high": 0.08}])
    events = []
    for i, (ch, paa) in enumerate(((11, 0.0), (12, 0.08))):
        uuid = f"SAM-pin-{ch}"
        events.append({"type": "well_cast", "board": 3, "channel": ch, "iteration": i,
                       "sample_uuid": uuid, "params": {PAA: paa}})
        _insert(conn, "doe_parameters", {"doe_id": 600 + i, "run_id": PINNED, "channel": ch,
                                         "iteration": i,
                                         "parameters_json": json.dumps({PAA: paa}),
                                         "observation_json": observation("value", 5e-6, "sum")})
        _insert(conn, "measurements", {"measurement_id": 300 + i, "run_id": PINNED,
                                       "channel": ch, "timestamp": "2026-12-03T09:00:00",
                                       "role": "sample", "sample_uuid": uuid,
                                       "certification": "settled", "well_verdict": "settled"})
    events.append({"type": "anneal_hold_ended", "target_C": 95, "held_s": 7200.0})
    _write(root / "runs" / PINNED / "events.jsonl",
           "".join(json.dumps(e) + "\n" for e in events))


def build_reports_project(root: Path) -> Path:
    """The six-run project under *root*; returns *root*."""
    from softae.core.data_store import DataStore

    DataStore(root).close()
    conn = sqlite3.connect(root / "db" / "softae.db")
    try:
        _experiment(conn, CAST_RIG, "autonomous", "fixedcast_peo-licl_TestBoard_2026-12-batch1")
        _experiment(conn, CAST_HAND, "campaign_handcast", "batch1hand_peo-licl_TestBoard_2026-12")
        _experiment(conn, READ, "campaign_adopt", "batch1hand_peo-licl_TestBoard_2026-12")
        _experiment(conn, PINNED, "autonomous", "fixedcast_peo-paa_TestBoard3_2026-12b",
                    status="stopped")
        _experiment(conn, SIM, "simulation", "bo_campaign")
        _experiment(conn, LIVE, "campaign_adopt", "batch2hand_peo-licl_TestBoard_2026-12",
                    status="running", finished=False)
        _provenance(root, CAST_RIG, [{"kind": "molar_ratio", "a": "Ethylene oxide",
                                      "b": "Lithium chloride", "low": 18.0, "high": 18.0}])
        _read_run(conn, root)
        _pinned_run(conn, root)
        for i in range(3):
            _insert(conn, "doe_parameters", {"doe_id": 700 + i, "run_id": SIM, "channel": 0,
                                             "iteration": i, "objective_value": 1e-4 * (i + 1),
                                             "parameters_json": json.dumps({EO_LI: 5.0 + i})})
        _insert(conn, "measurements", {"measurement_id": 400, "run_id": LIVE, "channel": 1,
                                       "timestamp": "2026-12-05T09:00:00", "role": "sample"})
        for cid, created, superseded, hw in ((1, "2026-11-01T09:00:00", "2026-12-01T12:00:00",
                                              "oldhash0oldhash0"),
                                             (2, "2026-12-01T12:00:00", None, CAL_HASH)):
            _insert(conn, "eis_calibrations", {"calibration_id": cid, "fixture_id": "mux16",
                                               "hardware_hash": hw, "created_at": created,
                                               "superseded_at": superseded, "json": "{}"})
        conn.commit()
    finally:
        conn.close()
    return root


def store_file(root: Path) -> Path:
    return root / "db" / "softae.db"


# ── the live store, read-only, for the real-corpus checks (§9) ──────────────────

LIVE_PROJECT = Path.home() / "softae_data"
#: The five December runs that carry ``observation_json``, selected by name so a live
#: run elsewhere (the T/RH cross) is never in scope.
DECEMBER_RUNS = ("20261210T161908Z", "20261211T164741Z", "20261214T191805Z",
                 "20261216T150556Z", "20261218T023632Z")


def live_store_file() -> Path:
    return LIVE_PROJECT / "db" / "softae.db"


def needs_live_store():
    import pytest

    return pytest.mark.skipif(not live_store_file().is_file(),
                              reason="live DataStore not present on this machine")
