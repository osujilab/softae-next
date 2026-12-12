# ruff: noqa: E501  -- verbatim stored paths and JSON, not reflowed
"""Reference run ``20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt`` as literals.

The golden fixture for ``docs/SubAgent docs/run_summary.md`` (§1, §9). Every value below
was read on 2026-12-11 from the production DataStore (``mode=ro``), the run's netCDF
payloads, ``settle.json``, ``adoption.json``, ``config_snapshot.toml`` and the
adopted-from run's ``provenance.json``. Tests rebuild a throwaway project from them with
:func:`build_reference_project`, so the golden test never touches the live store.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

#: §1's target, byte for byte (the header assumes ``Acrylic acid`` carries ``label = PAA``).
EXPECTED_TABLE = """\
| Well | PAA (dried vol. fraction) | Conductivity (S/cm) | Kind | Above instrument ceiling? |
|---|---|---|---|---|
| 1 | 0.08 | ≤ 8.1 ×10⁻⁶ | Upper bound | No |
| 2 | 0.017 | ≤ 2.6 ×10⁻⁶ | Upper bound | No |
| 3 | 0 | 4.95 ×10⁻⁶ | Value | No |
| 4 | 0.20 | ≤ 2.6 ×10⁻⁶ | Upper bound | Yes (3 of 53 points) |
| 5 | 0.08 | ≤ 3.8 ×10⁻⁶ | Upper bound | Yes (3 of 53 points) |
| 6 | 0.017 | ≤ 2.2 ×10⁻⁵ | Upper bound | No |
| 7 | 0 | 4.18 ×10⁻⁶ | Value | No |
| 8 | 0.20 | ≤ 1.7 ×10⁻⁵ | Upper bound | Yes (8 of 53 points) |
"""

EXPECTED_CONDITIONS = ("Conditions at the reads (2026-12-10 21:18–21:32 UTC, 8 reads): stage "
                       "26.4–26.5 °C (setpoint 25), 20.6–23.2 %RH (setpoint 22).")

#: The ``z_max_ohm`` in force before ``405f786``; under it wells 4/5/8 count 5/6/11 (§3.5).
OLD_Z_MAX_OHM = 1.4456e8

#: ``data/chemicals.csv`` rows the axes name, with the label ruling Q2 assumes.
CATALOG_ROWS = [
    {"name": "Acrylic acid", "formula": "C=CC(=O)O", "density_g_per_mL": 1.25,
     "molar_mass_g_per_mol": 72.02, "label": "PAA"},
    {"name": "Ethylene oxide", "formula": "[H]OCCO", "density_g_per_mL": 1.1,
     "molar_mass_g_per_mol": 44.05},
    {"name": "Lithium chloride", "formula": "[Li]Cl", "density_g_per_mL": 2.068,
     "molar_mass_g_per_mol": 42.394},
]


def reference_catalog():
    from softae.core.formulation import Chemical, ChemicalCatalog

    catalog = ChemicalCatalog()
    for row in CATALOG_ROWS:
        catalog.add(Chemical(**row))
    return catalog


def _insert(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = ", ".join(row)
    conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})",
                 list(row.values()))


def build_reference_project(root: Path, *, z_max_ohm: float | None = None,
                            doe_rows: list | None = None) -> Path:
    """A project directory holding the reference run, through the real DataStore schema.

    *z_max_ohm* replaces the snapshot's threshold (the golden positive control);
    *doe_rows* replaces :data:`DOE_ROWS` (classification tests).
    """
    import xarray as xr

    from softae.core.data_store import DataStore

    DataStore(root).close()                     # the real DDL, migrations included
    conn = sqlite3.connect(root / "db" / "softae.db")
    try:
        _insert(conn, "experiments", EXPERIMENT)
        for doe_id, ch, it, params, obs in DOE_ROWS if doe_rows is None else doe_rows:
            _insert(conn, "doe_parameters", {"doe_id": doe_id, "run_id": RUN_ID, "channel": ch,
                                             "iteration": it, "parameters_json": params,
                                             "observation_json": obs})
        for m in MEASUREMENTS:
            _insert(conn, "measurements", {**m, "run_id": RUN_ID, "role": "sample"})
        for c in CONDITIONS:
            _insert(conn, "conditions", {**c, "run_id": RUN_ID, "stage": "measurement"})
        conn.commit()
    finally:
        conn.close()
    run_dir = root / "runs" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("settle.json", SETTLE_JSON), ("adoption.json", ADOPTION_JSON)):
        (run_dir / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    (run_dir / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in EVENTS), encoding="utf-8")
    threshold = Z_MAX_OHM if z_max_ohm is None else z_max_ohm
    (run_dir / "config_snapshot.toml").write_text(
        f"[eis.instrument]\nz_max_ohm = {threshold!r}\n", encoding="utf-8")
    for m in MEASUREMENTS:
        path = root / Path(m["payload_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset({"z_mag": ("frequency_hz", Z_MAG[m["channel"]])},
                   coords={"frequency_hz": FREQUENCY_HZ}).to_netcdf(path, engine="h5netcdf")
    source = root / "runs" / ADOPTED_FROM
    source.mkdir(parents=True, exist_ok=True)
    (source / "provenance.json").write_text(json.dumps(
        {"spec": {"general_formulation": {"axes": AXES}}}), encoding="utf-8")
    return root


def set_objective(root: Path, objective: str | None) -> None:
    """Rewrite the reference run's ``objective_resolved`` event (``None``: no name in it)."""
    events = [{**e, "objective": objective} if e["type"] == "objective_resolved" else e
              for e in EVENTS]
    (root / "runs" / RUN_ID / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


# ── literals (generated read-only from the reference run, 2026-12-11) ─────────────

RUN_ID = '20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt'

ADOPTED_FROM = '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'

EXPERIMENT = {'run_id': '20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt',
 'started_at': '2026-12-10T16:19:08.861657+00:00',
 'finished_at': '2026-12-10T21:33:07.138680+00:00',
 'workflow_name': 'fixedcast_peo-paa_NewBoard1_2026-12_adopt',
 'workflow_mode': 'campaign_adopt',
 'campaign': 'fixedcast_peo-paa_NewBoard1_2026-12',
 'pcb_name': 'SoftAE_EIS_4Stripe',
 'status': 'done'}

#: (doe_id, channel, iteration, parameters_json, observation_json), verbatim.
DOE_ROWS = [(864,
  1,
  0,
  '{"driedfrac_Acrylic_acid": 0.08}',
  '{"kind": "upper_bound", "reported": 8.093471729394866e-06, "lower": null, "regime": "U", '
  '"regime_reason": "floor_phase_ambiguous", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": 3446044.5402131877, "R_film_basis": '
  '"sum", "calibration": {"calibration_state": "applied", "calibration_hash": '
  '"374cf84eea4cca72", "calibration_stale_reason": ""}, "bound_provenance": {"floor_source": '
  '"sweep", "floor_z_lookup_ohm": 1987751.1184378744, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": false, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '1298.864, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "ok"}}'),
 (865,
  2,
  1,
  '{"driedfrac_Acrylic_acid": 0.017}',
  '{"kind": "upper_bound", "reported": 2.5573387183789847e-06, "lower": null, "regime": "B", '
  '"regime_reason": "valley_then_rise", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": 19670164.68876388, "R_film_basis": '
  '"sum", "calibration": {"calibration_state": "applied", "calibration_hash": '
  '"374cf84eea4cca72", "calibration_stale_reason": ""}, "bound_provenance": {"floor_source": '
  '"sweep", "floor_z_lookup_ohm": 4538402.325985865, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": true, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '328.838, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "provisional"}}'),
 (866,
  3,
  2,
  '{"driedfrac_Acrylic_acid": 0.0}',
  '{"kind": "value", "reported": 4.945975585343769e-06, "lower": null, "regime": "B", '
  '"regime_reason": "valley_then_rise", "basis": "sum", "admitted": false, "classified": true, '
  '"regime_aware": true, "R_film_ohm": 12605390.449719993, "R_film_basis": "sum", '
  '"calibration": {"calibration_state": "applied", "calibration_hash": "374cf84eea4cca72", '
  '"calibration_stale_reason": ""}, "bound_provenance": {"floor_source": "sweep", '
  '"floor_z_lookup_ohm": 9223726.387013244, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": true, "ceiling_basis": "", "ceiling_f_hz": null, '
  '"ceiling_eps_deg": null, "ceiling_reason": "", "conductance_check": "passed", '
  '"conductance_reason": "", "conductance_ratio": 1.4603446489233338, "conductance_g_lo_S": '
  '5.432357388587137e-08, "conductance_f_hz": 1.6985789999999998, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "provisional"}}'),
 (867,
  4,
  3,
  '{"driedfrac_Acrylic_acid": 0.2}',
  '{"kind": "upper_bound", "reported": 2.5723963044830462e-06, "lower": null, "regime": "C", '
  '"regime_reason": "no_plateau", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": null, "R_film_basis": "split_bulk", '
  '"calibration": {"calibration_state": "applied", "calibration_hash": "374cf84eea4cca72", '
  '"calibration_stale_reason": ""}, "bound_provenance": {"floor_source": "sweep", '
  '"floor_z_lookup_ohm": 2835841.1314839157, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": false, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '165.459, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "ok"}}'),
 (868,
  5,
  4,
  '{"driedfrac_Acrylic_acid": 0.08}',
  '{"kind": "upper_bound", "reported": 3.7894392251593624e-06, "lower": null, "regime": "C", '
  '"regime_reason": "no_plateau", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": null, "R_film_basis": "split_bulk", '
  '"calibration": {"calibration_state": "applied", "calibration_hash": "374cf84eea4cca72", '
  '"calibration_stale_reason": ""}, "bound_provenance": {"floor_source": "sweep", '
  '"floor_z_lookup_ohm": 2569442.3840144933, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": false, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '413.44, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "ok"}}'),
 (869,
  6,
  5,
  '{"driedfrac_Acrylic_acid": 0.017}',
  '{"kind": "upper_bound", "reported": 2.2005008355958195e-05, "lower": null, "regime": "B", '
  '"regime_reason": "valley_then_rise", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": 44702011.33668985, "R_film_basis": '
  '"sum", "calibration": {"calibration_state": "applied", "calibration_hash": '
  '"374cf84eea4cca72", "calibration_stale_reason": ""}, "bound_provenance": {"floor_source": '
  '"sweep", "floor_z_lookup_ohm": 408436.7197971841, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": false, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '2581.396, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "ok"}}'),
 (870,
  7,
  6,
  '{"driedfrac_Acrylic_acid": 0.0}',
  '{"kind": "value", "reported": 4.182684942911042e-06, "lower": null, "regime": "B", '
  '"regime_reason": "valley_then_rise", "basis": "sum", "admitted": false, "classified": true, '
  '"regime_aware": true, "R_film_ohm": 14905725.451233579, "R_film_basis": "sum", '
  '"calibration": {"calibration_state": "applied", "calibration_hash": "374cf84eea4cca72", '
  '"calibration_stale_reason": ""}, "bound_provenance": {"floor_source": "sweep", '
  '"floor_z_lookup_ohm": 150105.03785128662, "tand_floor": 0.011824618148313698, '
  '"phase_noise_at_ohm": 99514.88044478526, "floor_row_ids": [4593, 3896], '
  '"floor_class_provisional": true, "ceiling_basis": "", "ceiling_f_hz": null, '
  '"ceiling_eps_deg": null, "ceiling_reason": "", "conductance_check": "passed", '
  '"conductance_reason": "", "conductance_ratio": 1.19025454185522, "conductance_g_lo_S": '
  '5.636467860215934e-08, "conductance_f_hz": 1.6985789999999998, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "provisional"}}'),
 (871,
  8,
  7,
  '{"driedfrac_Acrylic_acid": 0.2}',
  '{"kind": "upper_bound", "reported": 1.7046851597084448e-05, "lower": null, "regime": "B", '
  '"regime_reason": "valley_then_rise", "basis": "loss_at_numerator", "admitted": false, '
  '"classified": true, "regime_aware": true, "R_film_ohm": 11265806.545520004, "R_film_basis": '
  '"sum_unqualified", "calibration": {"calibration_state": "applied", "calibration_hash": '
  '"374cf84eea4cca72", "calibration_stale_reason": ""}, "bound_provenance": {"floor_source": '
  '"sweep", "floor_z_lookup_ohm": 653049.1460103963, "tand_floor": 0.06641575898124998, '
  '"phase_noise_at_ohm": 9754010.25751178, "floor_row_ids": [3896, 3897], '
  '"floor_class_provisional": false, "ceiling_basis": "loss_at_numerator", "ceiling_f_hz": '
  '1633.03, "ceiling_eps_deg": 3.7997622552210637, "ceiling_reason": "", "conductance_check": '
  '"not_applicable", "conductance_reason": "", "conductance_ratio": null, '
  '"conductance_g_lo_S": null, "conductance_f_hz": null, "judgement": "judged", '
  '"judgement_reason": "", "floor_z_lookup_basis": "numerator", "phase_floor_statistic": '
  '"raw", "floor_class_state": "ok"}}')]

#: The eight production rows (certification IS NOT NULL), verbatim.
MEASUREMENTS = [{'measurement_id': 4774,
  'channel': 1,
  'timestamp': '2026-12-10T16:18:56.534897',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch1_ch1.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch1_ch1.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-06405b6e-0656-49db-a9d2-c0c3a3a1cc7f',
  'certification': 'settled'},
 {'measurement_id': 4775,
  'channel': 2,
  'timestamp': '2026-12-10T16:20:56.991944',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch2_ch2.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch2_ch2.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-f079a7af-351d-4bef-9c4a-ce3332620507',
  'certification': 'settled'},
 {'measurement_id': 4776,
  'channel': 3,
  'timestamp': '2026-12-10T16:22:57.454582',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch3_ch3.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch3_ch3.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-039345e6-18b5-4729-8557-d42809cc8c90',
  'certification': 'settled'},
 {'measurement_id': 4777,
  'channel': 4,
  'timestamp': '2026-12-10T16:24:57.917036',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch4_ch4.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch4_ch4.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-f35231ae-2f9b-444c-b4a8-545acf07430e',
  'certification': 'settled'},
 {'measurement_id': 4778,
  'channel': 5,
  'timestamp': '2026-12-10T16:26:58.371029',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch5_ch5.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch5_ch5.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-dbc2c696-83b8-455d-9190-b8ba0698ecdf',
  'certification': 'settled'},
 {'measurement_id': 4779,
  'channel': 6,
  'timestamp': '2026-12-10T16:28:58.840967',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch6_ch6.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch6_ch6.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-3e5f2124-a1e2-45a4-bed8-46d6bbb8b4a3',
  'certification': 'settled'},
 {'measurement_id': 4780,
  'channel': 7,
  'timestamp': '2026-12-10T16:30:59.288470',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch7_ch7.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch7_ch7.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-76c8899b-c392-480e-96d2-d913107da6e8',
  'certification': 'settled'},
 {'measurement_id': 4781,
  'channel': 8,
  'timestamp': '2026-12-10T16:32:59.756806',
  'npts': 53,
  'eis_file_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\eis\\production_measure_eis_ch8_ch8.txt',
  'payload_path': 'runs\\20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt\\data\\eis\\production_measure_eis_ch8_ch8.nc',
  'payload_format': 'netcdf4',
  'sample_uuid': 'SAM-ddf1df5a-db7b-45bf-8411-bce5b4fd9206',
  'certification': 'settled'}]

#: ``conditions`` rows (stage='measurement') joined on the production measurement ids.
CONDITIONS = [{'measurement_id': 4774,
  'timestamp': '2026-12-10T21:18:56.598094+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.4,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 22.25833524071107},
 {'measurement_id': 4775,
  'timestamp': '2026-12-10T21:20:57.054040+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.4,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 23.2318608377203},
 {'measurement_id': 4776,
  'timestamp': '2026-12-10T21:22:57.511590+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.4,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 22.975509269855802},
 {'measurement_id': 4777,
  'timestamp': '2026-12-10T21:24:57.977988+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.4,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 21.828030823224232},
 {'measurement_id': 4778,
  'timestamp': '2026-12-10T21:26:58.437029+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.4,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 20.825513084611277},
 {'measurement_id': 4779,
  'timestamp': '2026-12-10T21:28:58.901050+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.5,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 20.605783169298846},
 {'measurement_id': 4780,
  'timestamp': '2026-12-10T21:30:59.351339+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.5,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 22.848859388113222},
 {'measurement_id': 4781,
  'timestamp': '2026-12-10T21:32:59.822549+00:00',
  'stage_temp_sp_C': 25.0,
  'stage_temp_pv_C': 26.5,
  'rh_sp_pct': 22.0,
  'rh_pv_pct': 22.00656137941558}]

#: The shared 53-point frequency grid of the production payloads (Hz).
FREQUENCY_HZ = [200000.0,
 159074.0,
 126522.984,
 100632.704,
 80040.32800000001,
 63661.752,
 50634.708,
 40273.376000000004,
 32032.272,
 25477.538,
 20264.092,
 16117.470000000001,
 12819.367,
 10196.152,
 8109.723,
 6450.2390000000005,
 5130.332,
 4080.5170000000003,
 3245.525,
 2581.396,
 2053.167,
 1633.03,
 1298.864,
 1033.079,
 821.681,
 653.541,
 519.808,
 413.44,
 328.838,
 261.548,
 208.028,
 165.459,
 131.601544,
 104.67204,
 83.253096,
 66.217096,
 52.667151999999994,
 41.889924,
 33.318028,
 26.50019,
 21.077482,
 16.764418,
 13.333931,
 10.605421,
 8.435243999999999,
 6.709148,
 5.3362609999999995,
 4.244307,
 3.3757979999999996,
 2.685012,
 2.13558,
 1.6985789999999998,
 1.351]

#: |Z| (ohm) per channel, from each production payload's ``z_mag``.
Z_MAG = {1: [100175.23607435227,
     102357.10310128485,
     102429.70484640606,
     103617.93536077082,
     104364.80044773151,
     98710.93210435037,
     98848.69865086608,
     99191.37719957814,
     99831.92790232488,
     101649.76960541485,
     105029.15914348754,
     110905.07837139173,
     120492.27266746908,
     136206.9993807475,
     160463.84204589395,
     197657.39096439574,
     254494.07438820103,
     359614.3350200933,
     475076.16384423425,
     714549.5954542567,
     987283.0805986946,
     1490268.3933286334,
     1987752.506635069,
     2536104.443638905,
     2843530.919825561,
     3007736.368527169,
     3028059.1477091396,
     3049602.4231222332,
     3062912.939974788,
     3091874.6298349486,
     3134495.057663355,
     3177010.4826325327,
     3235754.449727297,
     3325602.8760116566,
     3384949.0100828703,
     3490101.9260750823,
     3568087.6027806555,
     3672476.741854331,
     3782547.5050975895,
     3898826.952883649,
     4038078.0608534548,
     4153164.31358356,
     4287176.054150914,
     4437823.408312008,
     4589851.114139215,
     4747439.26176681,
     4939123.551190434,
     5106283.052164265,
     5333412.785995943,
     5577552.705992566,
     5862256.437331961,
     6196840.48334383,
     6547203.796419049],
 2: [94113.90681222946,
     96000.26580996142,
     99748.5615680637,
     103666.59284807883,
     103634.8827529539,
     97735.49270854842,
     97911.40156312526,
     97997.68453931474,
     98036.77373085282,
     98825.82274601562,
     100587.27454126654,
     103637.52613226984,
     109369.11351909887,
     118371.21730510457,
     132635.40048906955,
     154155.36117214218,
     185786.12916655003,
     231257.61797349245,
     311186.6630638937,
     386649.84380492783,
     512266.3062638408,
     722563.1894269328,
     969618.2017579199,
     1241604.0505410733,
     1653507.760403924,
     2226060.976734007,
     2790294.4436112368,
     3569238.1113131135,
     4538403.219926586,
     5720424.50761777,
     7198680.314433542,
     8886690.444124293,
     11003645.500423757,
     12799740.297569517,
     14091572.326141039,
     14794497.24062484,
     15773404.208396679,
     16548457.3447722,
     17030682.075343076,
     17399888.334493443,
     18182888.821949966,
     18349372.264543656,
     18759194.69270704,
     19182112.346664876,
     19624875.12337472,
     20044525.79494212,
     20855126.190963123,
     20761082.00789169,
     21413981.44238397,
     21869962.898174383,
     22342460.471639197,
     22841445.80330932,
     23362843.77712037],
 3: [88421.55393502695,
     92485.19501399621,
     92268.26162648236,
     91956.23821389428,
     93826.18139621067,
     89693.97665905912,
     89320.55291107688,
     88665.22817469119,
     88076.30168907503,
     87488.37750542439,
     86980.09661038526,
     86752.47321843168,
     87433.27728648603,
     89397.96648826022,
     94386.59408259585,
     104881.99422251277,
     124775.76188329836,
     160275.6266715947,
     219902.5771165638,
     329965.1430228248,
     462551.24023398745,
     720142.3490706543,
     1037204.2690666098,
     1640782.1341680316,
     2394908.143832243,
     3701862.9911649893,
     5319427.754016497,
     7474078.3659729585,
     9223728.7778315,
     10468382.374426816,
     10984420.735809878,
     11106122.190485435,
     11002003.947453799,
     11340952.710010435,
     11416243.951823121,
     11686771.288187556,
     11642138.96925303,
     11844853.694650728,
     11985066.292531595,
     12200743.977245403,
     12576609.65055217,
     12731954.094844397,
     13057315.80067117,
     13379376.034295844,
     13718999.726310989,
     14090958.793006139,
     14642144.842527,
     14984230.372076707,
     15512942.443537429,
     16075701.523233412,
     16677676.216068054,
     17457332.82836579,
     18150054.338994276],
 4: [64918.643440358486,
     67626.38351500456,
     69101.94356649023,
     70197.17270552159,
     68348.5638660797,
     68807.38002259632,
     68704.07383951773,
     68595.82123903447,
     68759.3662535773,
     68736.29284122026,
     69008.14359423459,
     69571.02633373407,
     70482.07948742775,
     72080.49742477419,
     75021.34995204893,
     79624.6399790923,
     87091.65646384531,
     98785.39878980149,
     115688.15575464987,
     144752.5492215211,
     173318.64706918044,
     219218.20279909472,
     293189.87622900703,
     371025.1305884833,
     507660.77004077705,
     651016.9313540716,
     864250.9999771,
     1167997.3207185029,
     1460765.2148530441,
     1901026.7642917593,
     2303337.0028494485,
     2835841.5157672334,
     3467525.3431125777,
     4240512.932659562,
     5223739.843803288,
     6423412.225026897,
     7953627.358352478,
     9915512.8702509,
     12379245.337346295,
     15539373.042688243,
     19593557.37665807,
     24874172.368400864,
     31871037.25583234,
     40816876.52089557,
     53653920.32459362,
     70563639.06097938,
     88612682.79546049,
     122521011.63315871,
     163353366.9842103,
     245021981.9685083,
     332195742.12421316,
     490053309.32821345,
     505156435.8581445],
 5: [83168.44152879385,
     85242.47083629128,
     87593.71787656967,
     89071.79904968498,
     90050.937752935,
     87170.99859463796,
     87956.85836059989,
     89095.61864581278,
     91208.31037728999,
     94356.89426585834,
     99487.50462650716,
     107122.90174067482,
     118439.05688820891,
     134364.38731133842,
     156891.3227081599,
     186419.4206922892,
     225490.00000041636,
     276487.6637534955,
     357670.78250526875,
     424188.1445012174,
     529540.9155028511,
     693513.381632976,
     832991.8036406385,
     1090536.8260943405,
     1308440.5209574588,
     1651458.6159771006,
     2144653.4751782166,
     2569443.058837654,
     3221786.22942631,
     4015223.9442753377,
     4984952.580327821,
     6173479.616052199,
     7549698.628024896,
     9456187.587298436,
     11477659.069802735,
     14011287.955030723,
     17369905.023045465,
     20865965.989546828,
     25612675.05276948,
     30932025.453694835,
     38402326.18392747,
     46373947.30602597,
     57149098.07950375,
     71436690.51378326,
     87110334.0600859,
     111570778.01537219,
     134698585.0836798,
     167807474.9908645,
     223145033.621059,
     250649559.54435477,
     336761092.1858812,
     404128492.59551436,
     505181562.64822257],
 6: [83138.77234087499,
     82713.37144148746,
     84490.60678516967,
     84972.36709139275,
     86103.16319942314,
     83828.19913047914,
     84358.67845403249,
     85234.3920520911,
     86774.3366342078,
     89347.1307613714,
     93524.62192653157,
     100091.17086635444,
     110058.19411738224,
     124412.08894343732,
     145112.43786635145,
     172992.57844874452,
     210712.1458847587,
     260006.7203718741,
     339200.19722421956,
     408437.29116610344,
     517815.16693146667,
     689750.973595398,
     850054.9605376842,
     1144978.7857759637,
     1435124.055966243,
     1967367.6837973122,
     2529660.205379766,
     3436633.5044458844,
     4716282.752547073,
     6522195.313845792,
     9097202.69563573,
     12615401.315282604,
     16763658.08525481,
     24471506.71202899,
     30650332.40635548,
     36082995.97682043,
     41341419.006749004,
     41317240.73952839,
     41787191.797486655,
     42294311.687590815,
     42868901.252284795,
     42717882.50394558,
     42054781.93009715,
     43104959.52771244,
     44030349.162117995,
     44207473.676454134,
     46197592.3829419,
     46379243.07081611,
     46377035.017687984,
     47454972.858145185,
     49757859.050428644,
     50998846.35040947,
     50759078.915486254],
 7: [83138.74931815888,
     87378.62418517612,
     91163.16139617976,
     91873.93453656872,
     93936.01221463043,
     89635.68120195407,
     89506.64828215505,
     89477.11118602006,
     89648.01591142105,
     89977.1654106343,
     90808.8006874457,
     92684.35990279967,
     95914.51219263996,
     101544.029099104,
     111110.3186414324,
     126387.2722677434,
     150107.30167390103,
     186056.2880478455,
     239666.90197780562,
     334030.02605171606,
     435916.2265279897,
     638703.2376949409,
     875470.1968228273,
     1335357.1855387606,
     1899679.5986010376,
     2993679.5613325085,
     4396896.046979165,
     6791543.148971816,
     9817829.539080825,
     12917578.551084565,
     14625529.07347929,
     14907479.080212189,
     14386572.989977462,
     14537718.973302795,
     14329245.557265602,
     14798310.504777936,
     14493043.489731237,
     14393931.875062142,
     14511580.046302782,
     14737908.313969458,
     15080665.876779214,
     15082322.963167079,
     15196413.806608748,
     15439982.897897685,
     15800396.44031519,
     15799776.71543003,
     16291772.197860645,
     16453095.442845305,
     16707924.832330346,
     16986120.653506644,
     17252634.73907406,
     17530108.736938998,
     17657161.529653177],
 8: [115517.41439610603,
     129598.01478014578,
     132424.64437700296,
     133719.32012352886,
     133999.34426101713,
     127383.44922076796,
     127452.28037167307,
     128215.2872304793,
     128790.02971786908,
     129996.74834246437,
     132614.36848643224,
     136375.86091510855,
     142314.90022956431,
     152115.0515178981,
     166314.90198579975,
     187335.7146211618,
     216549.71850948595,
     257129.3757863936,
     333842.8070552835,
     386031.49899292097,
     483415.814943748,
     653049.9763205036,
     779056.7480668231,
     1065585.119959638,
     1289084.2879027568,
     1660205.2201479713,
     2266991.306187045,
     2762510.544636413,
     3508342.177708738,
     4403320.493835427,
     5448005.513550581,
     6669446.973933667,
     8159731.843774893,
     9943571.949238865,
     12752517.879544923,
     17116339.95937522,
     22310698.776499942,
     29939080.04583342,
     40933400.11707407,
     57534703.9560157,
     77704221.72978559,
     114019492.53545146,
     151437414.40656447,
     223130392.02364883,
     288687339.05765474,
     336789383.8084781,
     404136933.2615287,
     490034563.56805104,
     638927858.9950513,
     903642470.0737566,
     714413225.1365453,
     1428738370.0314064,
     903607740.1173588]}

Z_MAX_OHM = 316990645.7663885

SETTLE_JSON = [{'channels': [1, 2, 3, 4, 5, 6, 7, 8],
  'settle_outcome': 'settled',
  'n_rounds': 11,
  'held_s': 14507.875,
  'participating': [1, 2, 3, 4, 6, 7, 8],
  'excluded': {'5': 'absent'},
  'max_deviation_rel': 0.19226301159621165,
  'noise_floor_rel': 0.05903394276788054,
  'tolerance_achievable': True,
  'endorsement': 'tol_rel 20.00% is above the 5.90% noise floor and is achievable',
  'rh_spread_pct': 1.4305333028152916,
  'rh_stability_pct': 1.5,
  'rh_limited': True,
  'rh_unreadable': False,
  'by_channel': {}}]

ADOPTION_JSON = {'adopted_from': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12',
 'board_id': 3,
 'wells': [{'channel': 1,
            'sample_uuid': 'SAM-06405b6e-0656-49db-a9d2-c0c3a3a1cc7f',
            'iteration': 0,
            'params': {'driedfrac_Acrylic_acid': 0.08},
            'predicted_thickness_um': 160.39533367229436,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 2,
            'sample_uuid': 'SAM-f079a7af-351d-4bef-9c4a-ce3332620507',
            'iteration': 1,
            'params': {'driedfrac_Acrylic_acid': 0.017},
            'predicted_thickness_um': 160.39533367229453,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 3,
            'sample_uuid': 'SAM-039345e6-18b5-4729-8557-d42809cc8c90',
            'iteration': 2,
            'params': {'driedfrac_Acrylic_acid': 0.0},
            'predicted_thickness_um': 160.39533367229453,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 4,
            'sample_uuid': 'SAM-f35231ae-2f9b-444c-b4a8-545acf07430e',
            'iteration': 3,
            'params': {'driedfrac_Acrylic_acid': 0.2},
            'predicted_thickness_um': 160.39533367229419,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 5,
            'sample_uuid': 'SAM-dbc2c696-83b8-455d-9190-b8ba0698ecdf',
            'iteration': 4,
            'params': {'driedfrac_Acrylic_acid': 0.08},
            'predicted_thickness_um': 160.39533367229436,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 6,
            'sample_uuid': 'SAM-3e5f2124-a1e2-45a4-bed8-46d6bbb8b4a3',
            'iteration': 5,
            'params': {'driedfrac_Acrylic_acid': 0.017},
            'predicted_thickness_um': 160.39533367229453,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 7,
            'sample_uuid': 'SAM-76c8899b-c392-480e-96d2-d913107da6e8',
            'iteration': 6,
            'params': {'driedfrac_Acrylic_acid': 0.0},
            'predicted_thickness_um': 160.39533367229453,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
           {'channel': 8,
            'sample_uuid': 'SAM-ddf1df5a-db7b-45bf-8411-bce5b4fd9206',
            'iteration': 7,
            'params': {'driedfrac_Acrylic_acid': 0.2},
            'predicted_thickness_um': 160.39533367229419,
            'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'}],
 'anneal': {'adopted_from': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12',
            'spec_hold_s': 7200.0,
            'target_C': 95,
            'hold_started_at': '2026-12-10T05:18:06.759676+00:00',
            'last_conditions_at': '2026-12-10T07:00:04.087968+00:00',
            'last_stage_pv_C': 95.1,
            'lower_bound_hold_s': 6117.328292,
            'operator_ended_at': '2026-12-10T15:10:00+00:00',
            'actual_hold_s': 35513.240324,
            'source': 'operator-reported',
            'note': 'heater held 95 C after Windows Update restart; SP set to 15 C by hand at '
                    '10:10 local',
            'anneal_performed_by_adopt': False}}

#: ``provenance.json['spec']['general_formulation']['axes']`` of the adopted-from run.
AXES = [{'a': 'Ethylene oxide',
  'b': 'Lithium chloride',
  'basis': 'volume',
  'high': 18.0,
  'kind': 'molar_ratio',
  'low': 18.0,
  'scale': 'linear'},
 {'a': 'Acrylic acid',
  'b': '',
  'basis': 'volume',
  'high': 0.2,
  'kind': 'dried_fraction',
  'low': 0.0,
  'scale': 'linear'}]

#: The events the summary reads (others omitted: heartbeats, settle rounds).
EVENTS = [{'ts': '2026-12-10T16:19:08.892559+00:00',
  'seq': 0,
  'type': 'run_started',
  'run_id': '20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt',
  'spec': 'fixedcast_peo-paa_NewBoard1_2026-12',
  'mode': 'campaign_adopt'},
 {'ts': '2026-12-10T16:19:08.893559+00:00',
  'seq': 1,
  'type': 'adopted_from',
  'adopted_from': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12',
  'board_id': 3,
  'wells': [{'channel': 1,
             'sample_uuid': 'SAM-06405b6e-0656-49db-a9d2-c0c3a3a1cc7f',
             'iteration': 0,
             'params': {'driedfrac_Acrylic_acid': 0.08},
             'predicted_thickness_um': 160.39533367229436,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 2,
             'sample_uuid': 'SAM-f079a7af-351d-4bef-9c4a-ce3332620507',
             'iteration': 1,
             'params': {'driedfrac_Acrylic_acid': 0.017},
             'predicted_thickness_um': 160.39533367229453,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 3,
             'sample_uuid': 'SAM-039345e6-18b5-4729-8557-d42809cc8c90',
             'iteration': 2,
             'params': {'driedfrac_Acrylic_acid': 0.0},
             'predicted_thickness_um': 160.39533367229453,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 4,
             'sample_uuid': 'SAM-f35231ae-2f9b-444c-b4a8-545acf07430e',
             'iteration': 3,
             'params': {'driedfrac_Acrylic_acid': 0.2},
             'predicted_thickness_um': 160.39533367229419,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 5,
             'sample_uuid': 'SAM-dbc2c696-83b8-455d-9190-b8ba0698ecdf',
             'iteration': 4,
             'params': {'driedfrac_Acrylic_acid': 0.08},
             'predicted_thickness_um': 160.39533367229436,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 6,
             'sample_uuid': 'SAM-3e5f2124-a1e2-45a4-bed8-46d6bbb8b4a3',
             'iteration': 5,
             'params': {'driedfrac_Acrylic_acid': 0.017},
             'predicted_thickness_um': 160.39533367229453,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 7,
             'sample_uuid': 'SAM-76c8899b-c392-480e-96d2-d913107da6e8',
             'iteration': 6,
             'params': {'driedfrac_Acrylic_acid': 0.0},
             'predicted_thickness_um': 160.39533367229453,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
            {'channel': 8,
             'sample_uuid': 'SAM-ddf1df5a-db7b-45bf-8411-bce5b4fd9206',
             'iteration': 7,
             'params': {'driedfrac_Acrylic_acid': 0.2},
             'predicted_thickness_um': 160.39533367229419,
             'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'}]},
 {'ts': '2026-12-10T16:19:08.910496+00:00',
  'seq': 6,
  'type': 'objective_resolved',
  'objective': 'sigma',
  'direction': 'maximize',
  'thickness_run_id': '20261210T041717Z_fixedcast_peo-paa_NewBoard1_2026-12'},
 {'ts': '2026-12-10T21:32:59.865536+00:00',
  'seq': 648,
  'type': 'settle_verdict',
  'channels': [1, 2, 3, 4, 5, 6, 7, 8],
  'settle_outcome': 'settled',
  'n_rounds': 11,
  'held_s': 14507.875,
  'participating': [1, 2, 3, 4, 6, 7, 8],
  'excluded': {'5': 'absent'},
  'max_deviation_rel': 0.19226301159621165,
  'noise_floor_rel': 0.05903394276788054,
  'tolerance_achievable': True,
  'endorsement': 'tol_rel 20.00% is above the 5.90% noise floor and is achievable',
  'rh_spread_pct': 1.4305333028152916,
  'rh_stability_pct': 1.5,
  'rh_limited': True,
  'rh_unreadable': False,
  'by_channel': {}},
 {'ts': '2026-12-10T21:33:07.148232+00:00',
  'seq': 657,
  'type': 'run_finished',
  'run_id': '20261210T161908Z_fixedcast_peo-paa_NewBoard1_2026-12_adopt',
  'status': 'done',
  'n_wells': 8,
  'n_measured': 8}]

