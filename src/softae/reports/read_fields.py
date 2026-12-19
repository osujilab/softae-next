"""Field groups of one record (spec §2.2): σ claim, conditions, thermal history, spectrum.

Each function takes the stored rows of one read and returns plain fields, spelling
every absence as ``NA`` / ``unknown``. The σ cells come from the run summary's own
``csv_fields``, so a loaded record and ``run_summary.csv`` agree cell for cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from softae.analysis.conditions import resolve_temperature_C
from softae.core import run_summary as rs
from softae.core.run_summary_render import _calibrations, csv_fields
from softae.reports import sources, timeaxis
from softae.reports.contract import (
    NA,
    RH_BASIS,
    SCALE_FILM,
    SCALE_R_ONLY,
    SIGMA_NONE,
    SIGMA_STORED,
    T_BASIS,
    UNKNOWN,
    basis_class,
    bound_validated,
    cal_class,
    kind_class,
)

_CSV_SIGMA = {"kind": "kind", "reported": "reported_S_per_cm", "lower": "lower_S_per_cm",
              "admitted": "admitted", "regime": "regime", "regime_reason": "regime_reason",
              "basis": "basis", "R_film_ohm": "R_film_ohm", "cal_state": "calibration_state",
              "cal_hash": "calibration_hash"}


def _na(value: Any) -> Any:
    return NA if value is None or value == "" else value


def _withheld(doe: dict, untold: dict) -> str:
    if doe["objective_value"] is not None:
        return "not_withheld"
    key = (doe["iteration"], doe["channel"])
    return untold.get(key) or untold.get((doe["iteration"], None)) or "not_recorded"


def sigma_fields(doe: dict | None, untold: dict, role: str) -> dict[str, Any]:
    """The σ claim of a DOE row, or ``kind = none`` when the read carries none."""
    obs = rs._observation(doe["observation_json"], doe["doe_id"]) if doe else None
    well = rs.WellSummary(well="", channel=0, iteration=0, sample_uuid=None, params={},
                          observation=obs)
    cells = csv_fields(well, None)
    out = {name: _na(cells[csv]) for name, csv in _CSV_SIGMA.items()}
    kind = obs.get("kind") if obs else None
    out["kind"] = kind or "none"
    provenance = (obs or {}).get("bound_provenance") or {}
    states = {str((c or {}).get("calibration_state") or "") for c in _calibrations(obs or {})}
    state = states.pop() if len(states) == 1 else ("mixed" if states else None)
    out.update({
        "sigma_source": SIGMA_STORED if obs else SIGMA_NONE,
        "classified": obs.get("classified", NA) if obs else NA,
        "cal_stale_reason": _na("|".join(str((c or {}).get("calibration_stale_reason") or "")
                                         for c in _calibrations(obs or {})).strip("|")),
        "floor_class_state": _na(provenance.get("floor_class_state")),
        "phase_floor_statistic": _na(provenance.get("phase_floor_statistic")),
        "rel_uncertainty": _na(((obs or {}).get("unrouted") or {}).get("rel_uncertainty")),
        "objective_value": _na(doe["objective_value"]) if doe else NA,
        "told": doe["objective_value"] is not None if doe else NA,
        "withheld_reason": _withheld(doe, untold) if doe else NA,
        "kind_class": kind_class(kind, (obs or {}).get("lower")),
        "basis_class": basis_class((obs or {}).get("basis"), kind),
        "bound_validated": bound_validated((obs or {}).get("basis"), kind),
        "cal_class": cal_class(state, provenance.get("floor_class_state"), kind),
        "scale_class": SCALE_FILM if role in ("sample", "reference") else SCALE_R_ONLY,
    })
    return out


def condition_fields(cond: dict | None) -> dict[str, Any]:
    """The measurement-stage conditions row; no row is ``NA`` (H17), never nominal."""
    out: dict[str, Any] = {"T_basis": T_BASIS, "RH_basis": RH_BASIS}
    if cond is None:
        return {**out, **dict.fromkeys(("T_stage_read_C", "T_source", "T_stage_sp_C",
                                        "T_air_C", "RH_pv_pct", "RH_sp_pct",
                                        "read_at_utc"), NA)}
    t_read, t_source = resolve_temperature_C(stage_pv_C=cond.get("stage_temp_pv_C"),
                                             stage_sp_C=cond.get("stage_temp_sp_C"),
                                             chamber_air_C=cond.get("chamber_air_C"))
    stamp = timeaxis.to_utc(cond.get("timestamp"), naive_is="utc")
    return {**out, "T_stage_read_C": t_read if np.isfinite(t_read) else NA,
            "T_source": t_source, "T_stage_sp_C": _na(cond.get("stage_temp_sp_C")),
            "T_air_C": _na(cond.get("chamber_air_C")), "RH_pv_pct": _na(cond.get("rh_pv_pct")),
            "RH_sp_pct": _na(cond.get("rh_sp_pct")), "read_at_utc": timeaxis.iso(stamp) or NA}


def _anneal_lists(anneals: list[dict]) -> tuple[str, str]:
    def joined(key: str) -> str:
        values = [a.get(key) for a in anneals]
        return ";".join(f"{float(v):g}" if v is not None else NA for v in values) or NA
    return joined("target_C"), joined("held_s")


def thermal_fields(m: dict | None, adoption_well: dict | None, adoption: dict | None,
                   events: list[dict], read_run_cast: bool) -> dict[str, Any]:
    """Anneal history: the measurement's own, the adoption's, the run's events, else
    ``unknown`` — never 0 (H16)."""
    anneals, source = sources.thermal_from_text((m or {}).get("thermal_history")), "measurement"
    if anneals is None and isinstance((adoption_well or {}).get("anneals"), list):
        anneals, source = adoption_well["anneals"], "adoption_well"
    block = (adoption or {}).get("anneal") or {}
    if anneals is None and block.get("actual_hold_s") is not None:
        anneals = [{"target_C": block.get("target_C"), "held_s": block["actual_hold_s"]}]
        source = "adoption_anneal"
    ended = [e for e in events if e.get("type") == "anneal_hold_ended"]
    if anneals is None and read_run_cast and ended:   # no event is unknown, not "none"
        anneals, source = ([{"target_C": e.get("target_C"), "held_s": e.get("held_s")}
                            for e in ended], "run_events")
    if anneals is None:
        return {"n_anneals": UNKNOWN, "anneal_targets_C": NA, "anneal_held_s": NA,
                "thermal_source": UNKNOWN}
    targets, held = _anneal_lists(anneals)
    return {"n_anneals": len(anneals), "anneal_targets_C": targets, "anneal_held_s": held,
            "thermal_source": source}


def spectrum_fields(project_dir: Path, m: dict | None, z_max: float | None, read: bool,
                    inputs: dict[str, str]) -> dict[str, Any]:
    """Payload provenance and |Z| counts; ``NA`` where the spectrum was not read."""
    raw = {k: _na((m or {}).get(k)) for k in ("certification", "well_verdict",
                                             "invalid_reason", "re_connection")}
    counts = dict.fromkeys(("payload_sha256", "n_points", "n_nonfinite", "n_above_zmax",
                            "max_abs_z_ohm"), NA)
    path = (m or {}).get("payload_path") or (m or {}).get("eis_file_path")
    out = {**raw, "spectrum_path": path or NA, "z_max_ohm": _na(z_max), **counts}
    if not (read and path):
        return out
    full = Path(path) if Path(path).is_absolute() else Path(project_dir) / path
    digest = sources.sha256_file(full)
    if digest:
        inputs[str(path).replace("\\", "/")] = digest
        out["payload_sha256"] = digest
    z = sources.read_abs_z(Path(project_dir), m)
    if z is None:
        return out
    finite = np.isfinite(z)
    out.update(n_points=int(z.size), n_nonfinite=int((~finite).sum()),
               max_abs_z_ohm=float(z[finite].max()) if finite.any() else NA)
    if z_max is not None:
        out["n_above_zmax"] = int((z[finite] > z_max).sum())
    return out
