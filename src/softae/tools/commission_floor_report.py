"""``derive``'s phase-floor report: raw beside stray-corrected, and per capacitor read.

``stray_corrected_phase_floor_spec.md`` §7 (lane L3) and §7.1 (ruling R9). Two blocks:

- **Rows.** Every phase row, raw → corrected, with the fitted C, steps, points and
  status, then the capacitor bins under ruling 3a's thresholds, named.
- **Per read.** For each probe ``|Z|`` and each capacitor read, that read alone against
  the resistive floor, under **both** ``[eis] phase_floor_statistic`` settings, then the
  pooled result as consumers see it.

**Read-only by construction.** It takes the in-memory calibration and nothing that can
write: no store, no path. Each per-read verdict comes from
``dataclasses.replace(env, phase_rows=...)`` and the envelope's own
``class_consistency`` / ``class_consistency_state``; the pooled line is the unmodified
envelope's own answer. No stored number, flag or verdict moves, and no read is retired
— that is the operator's decision (R9).

Ruling reminders, so the printout cannot be read past them: under ``raw`` the 3a rule
does not apply and ``unresolved`` cannot appear (R8); the §3.3 stray-loss removal is
preview only and is not computed here.

**It can never fail ``derive``**: :func:`print_floor_report` prints and logs one
"unavailable" line on any error, and every printed line is logged verbatim.

Imports only :mod:`softae.tools.commission_common`, never the hub.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from softae.analysis.eis.envelope import (
    CAPACITIVE_RESOLVED_MIN_POINTS,
    CAPACITIVE_RESOLVED_MIN_STEPS,
    PHASE_FLOOR_STATISTIC_CORRECTED,
    PHASE_FLOOR_STATISTIC_RAW,
)
from softae.tools.commission_common import logger

RAW = PHASE_FLOOR_STATISTIC_RAW
CORRECTED = PHASE_FLOOR_STATISTIC_CORRECTED
#: The half-decade probe grid, 1e4 … 3e8 Ω, clipped to the asset's [z_min, z_max].
PROBE_GRID_OHM = tuple(m * 10.0 ** d for d in range(4, 9) for m in (1.0, 3.0))
#: Per-read wording of ``class_consistency_state``; ``unresolved``/``no_coverage`` pass.
_STATE_WORD = {"ok": "agree", "provisional": "flagged"}
_NA = "n/a"


def _num(x: float, fmt: str) -> str:
    return format(x, fmt) if x == x else _NA


def _is_cap(row: Any) -> bool:
    return str(row.load_kind).strip().lower() == "capacitive"


def _bin_resolved(steps: float, points: int) -> bool:
    return steps >= CAPACITIVE_RESOLVED_MIN_STEPS and points >= CAPACITIVE_RESOLVED_MIN_POINTS


def probes(z_min: float, z_max: float) -> list[float]:
    """The probe grid inside the asset's measured window; empty when it has none."""
    return [p for p in PROBE_GRID_OHM if z_min <= p <= z_max]


def _row_lines(acc: Any) -> list[str]:
    """Block 1: each asset row, raw → corrected, and the bins under 3a's thresholds."""
    if not acc.has_corrected:
        return ["Phase floor rows: no stray-corrected column on this calibration "
                "(raw only)."]
    lines = ["Phase floor rows, raw -> stray-corrected (spec §3; informational — "
             "eps_deg stays raw):",
             f"  {'class':<11}{'|Z| ohm':>10}{'raw deg':>9}{'corr deg':>9}"
             f"{'C pF':>8}{'steps':>10}{'pts':>5}  {'status':<22} read"]
    below: list[str] = []
    for z, raw, kind, mid, corr, status, c_F, steps, pts in zip(
            acc.z_ohm, acc.eps_deg, acc.load_kind, acc.source_measurement_id,
            acc.eps_corrected_deg, acc.correction_status, acc.c_parallel_F,
            acc.current_steps, acc.n_points):
        lines.append(f"  {kind:<11}{z:>10.3e}{raw:>9.3f}{corr:>9.3f}"
                     f"{_num(c_F * 1e12, '.2f'):>8}{_num(steps, '.3g'):>10}{pts:>5}"
                     f"  {status:<22} #{mid}")
        if kind == "capacitive" and not _bin_resolved(steps, pts):
            below.append(f"#{mid} @ {z:.3g} ({_num(steps, '.0f')} steps, {pts} pts)")
    if below:
        lines.append(f"  Capacitor bins under the 3a thresholds "
                     f"({CAPACITIVE_RESOLVED_MIN_STEPS:g} steps, "
                     f"{CAPACITIVE_RESOLVED_MIN_POINTS} points) — unresolved under "
                     f"stray_corrected only (R8): " + "; ".join(below))
    return lines


def _only_read(env: Any, mid: int) -> Any:
    """*env* with every resistive row and only read *mid*'s capacitive rows."""
    rows = tuple(r for r in env.phase_rows
                 if not _is_cap(r) or int(r.source_measurement_id) == mid)
    return dataclasses.replace(env, phase_rows=rows)


def _deciding_bin(env: Any, z: float, state: str, cap_eps: float) -> str:
    """``@<anchor> <steps>st/<pts>pt`` of the capacitive row that decided *cap_eps*.

    Located through ``floor_at`` itself — over the resolved rows when the 3a rule
    selected them — and shown only when it reproduces *cap_eps*, so a bin is never
    named for a verdict it did not decide.
    """
    if state == "no_coverage" or cap_eps != cap_eps:
        return ""
    if env.phase_floor_statistic == CORRECTED and state != "unresolved":
        env = dataclasses.replace(env, phase_rows=tuple(
            r for r in env.phase_rows if not _is_cap(r) or r.resolved))
    at = env.floor_at(z, load_kind="capacitive")
    row = next((r for r in env.phase_rows if _is_cap(r) and r.z_ohm == at.z_anchor_ohm
                and r.eps_deg == cap_eps), None)
    if at.eps_deg != cap_eps or row is None:
        return "@?"
    if row.n_points < 0:                    # an asset predating the counts
        return f"@{row.z_ohm:.2g}"
    return f"@{row.z_ohm:.2g} {_num(row.current_steps, '.3g')}st/{row.n_points}pt"


def _cell(env: Any, z: float) -> tuple[str, float, str]:
    """``(text, cap_eps, state)`` of one envelope's comparison at *z*; text is
    ``gap state bin``. A NaN gap prints ``n/a``, never a gap of zero."""
    _prov, gap, cap_eps, _rows = env.class_consistency(z)
    state = env.class_consistency_state(z)
    word = _STATE_WORD.get(state, state)
    text = f"{_num(gap, '+.3f'):>7} {word:<11}{_deciding_bin(env, z, state, cap_eps)}"
    return text, cap_eps, state


def _probe_lines(envs: dict[str, Any], z: float, reads: list[int],
                 channel: dict[int, int], configured: str) -> list[str]:
    raw_env, corr_env = envs[RAW], envs.get(CORRECTED)
    res_raw = raw_env.floor_at(z, load_kind="resistive").eps_deg
    res_corr = (corr_env.floor_at(z, load_kind="resistive").eps_deg
                if corr_env is not None else float("nan"))
    lines = [f"  probe {z:.0e} ohm — resistive floor: raw {_num(res_raw, '.3f')}, "
             f"stray_corrected {_num(res_corr, '.3f')} deg"]
    for mid in [*reads, None]:
        name = ("POOLED" if mid is None
                else f"#{mid}" + (f" ch{channel[mid]}" if mid in channel else ""))
        pick = (lambda e: e) if mid is None else (lambda e, m=mid: _only_read(e, m))
        raw_text, cap_raw, _s = _cell(pick(raw_env), z)
        corr_text, cap_corr = f"{_NA:>7}", float("nan")
        if corr_env is not None:
            corr_text, cap_corr, _s = _cell(pick(corr_env), z)
        lines.append(f"    {name:<13}{_num(cap_raw, '.3f'):>8}{_num(cap_corr, '.3f'):>9}"
                     f"   {raw_text:<44}{corr_text}".rstrip())
    used = envs.get(configured)
    if used is not None:
        prov, gap, cap_eps, _rows = used.class_consistency(z)
        lines.append(f"    as used ({configured}): provisional={prov}, gap "
                     f"{_num(gap, '+.3f')}, cap {_num(cap_eps, '.3f')}; state "
                     f"{used.class_consistency_state(z)}")
    return lines


def _configured_statistic() -> str:
    """``[eis] phase_floor_statistic`` as consumers will read it; the refusal's text
    when the configured value is unknown (it is never defaulted)."""
    from softae.analysis.eis.settings import phase_floor_statistic

    try:
        return phase_floor_statistic()
    except ValueError as exc:
        return f"refused ({exc})"


def _per_read_lines(cal: Any, channel: dict[int, int]) -> list[str]:
    """Block 2, §7.1: per probe, each capacitor read alone, then the pooled result."""
    envs = {RAW: cal.envelope(statistic=RAW)}
    if cal.phase_acc.has_corrected:
        envs[CORRECTED] = cal.envelope(statistic=CORRECTED)
    configured = _configured_statistic()
    head = ("Per-read capacitor vs resistor comparison (R9; informational — changes no "
            "stored number, flag or verdict; retiring a read is the operator's "
            f"decision). Configured: {configured}.")
    rows = envs[RAW].phase_rows
    reads = sorted({int(r.source_measurement_id) for r in rows if _is_cap(r)})
    if not reads:
        return [head, "  no capacitor rows with a load class on this calibration — "
                      "nothing to compare."]
    grid = probes(float(cal.z_min_ohm), float(cal.z_max_ohm))
    if not grid:
        return [head, "  no probe of the 1e4-3e8 ohm grid lies inside the window."]
    lines = [head,
             "  raw: the 3a rule does not apply and 'unresolved' cannot occur (R8). "
             "Stray-loss removal (§3.3) is preview only and not shown.",
             "  cap raw / cap ser: the capacitor eps each setting's comparison used "
             "(stray_corrected: series-corrected, resolved bins where any cover).",
             f"    {'read':<13}{'cap raw':>8}{'cap ser':>9}   {'raw: gap state bin':<44}"
             "stray_corrected: gap state bin"]
    for z in grid:
        lines.extend(_probe_lines(envs, z, reads, channel, configured))
    return lines


def floor_report_lines(cal: Any, artifacts: dict[str, list] | None = None) -> list[str]:
    """Both blocks' lines; empty when the calibration has no phase table. May raise."""
    acc = cal.phase_acc
    if acc.is_empty:
        return []
    channel = {int(a.measurement_id): int(a.channel)
               for a in (artifacts or {}).get("reference_cap", [])
               if getattr(a, "measurement_id", None) is not None}
    return ["", *_row_lines(acc), "", *_per_read_lines(cal, channel)]


def print_floor_report(cal: Any, artifacts: dict[str, list] | None = None) -> None:
    """Print the report and log the printed lines verbatim. Never raises an
    ``Exception``: a failure prints and logs one "unavailable" line instead."""
    try:
        lines = floor_report_lines(cal, artifacts)
    except Exception as exc:  # noqa: BLE001 — informational block; see module docstring
        logger.warning("commissioning_floor_report_failed",
                       error=f"{type(exc).__name__}: {exc}")
        print(f"Phase floor report unavailable ({type(exc).__name__}: {exc}); the "
              f"derive itself is unaffected.")
        return
    if not lines:
        return
    for line in lines:
        print(line)
    # One record carrying the block verbatim: per-line records would interleave with
    # the printed block on a console logging at INFO and double it.
    logger.info("commissioning_floor_report", lines=lines)
