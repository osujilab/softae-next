"""``derive``'s phase-floor report: rows raw -> corrected, and the per-read table (R9).

``stray_corrected_phase_floor_spec.md`` §7 (L3) and the seven tests of §7.1. The per-read
fixture is the live asset's 29 rows as a re-derive with the corrected columns gives them
(printed values; the realism run reproduced the asset's raw columns exactly), held in
memory: nothing here reads the production store or the repo's calibration file.
"""

from __future__ import annotations

import inspect
import math
import re

import numpy as np
import pytest

from softae.analysis.eis.calibration import CalibrationSet, PhaseAccuracyTable
from softae.tools import commission_floor_report as report
from tests import test_commission_nominal_uncertainty as nu

# The derive-through-the-CLI harness: a temp store, no path out of tmp_path, the asset
# saved under tmp_path (``_isolated`` is autouse there and here).
_isolated, store, saved = nu._isolated, nu.store, nu.saved
_FixedClock, _derive, _grid, _resistor, _short = (
    nu._FixedClock, nu._derive, nu._grid, nu._resistor, nu._short)

#: (|Z|, raw, class, read, corrected, status, C_F, steps, points) — the live asset,
#: re-derived with the corrected columns (realism run, 2026-12-08).
LIVE_ROWS = [
    (1.096e2, 0.269, "resistive", 4291, 0.269, "not_applied:window<3", math.nan, 1.85e7, 27),
    (9.963e2, 0.174, "resistive", 4292, 0.174, "not_applied:window<3", math.nan, 2.03e6, 35),
    (7.273e3, 3.853, "capacitive", 3491, 3.772, "series_corrected", math.nan, 2.78e5, 3),
    (7.324e3, 3.853, "capacitive", 3492, 3.772, "series_corrected", math.nan, 2.76e5, 3),
    (8.172e3, 2.517, "capacitive", 4634, 2.464, "series_corrected", math.nan, 2.51e5, 2),
    (9.917e3, 0.211, "resistive", 3898, 0.211, "not_applied:window<3", math.nan, 2.04e5, 45),
    (3.200e4, 1.943, "capacitive", 4634, 1.929, "series_corrected", math.nan, 6.41e4, 10),
    (3.242e4, 2.201, "capacitive", 3491, 2.187, "series_corrected", math.nan, 6.35e4, 8),
    (3.254e4, 2.210, "capacitive", 3492, 2.198, "series_corrected", math.nan, 6.33e4, 8),
    (9.938e4, 0.564, "resistive", 4293, 0.165, "corrected", 50.30e-12, 2.03e4, 40),
    (9.951e4, 0.677, "resistive", 4593, 0.102, "corrected", 27.68e-12, 2.03e4, 44),
    (9.963e4, 0.167, "resistive", 4599, 0.167, "not_applied:window<3", math.nan, 2.03e4, 39),
    (9.964e4, 0.388, "resistive", 4595, 0.081, "corrected", 24.56e-12, 2.03e4, 48),
    (2.168e5, 0.602, "resistive", 3896, 0.234, "corrected", 74.70e-12, 9.34e3, 40),
    (3.147e5, 0.446, "capacitive", 4634, 0.445, "series_corrected", math.nan, 6.52e3, 10),
    (3.213e5, 1.027, "capacitive", 3491, 1.025, "series_corrected", math.nan, 6.30e3, 9),
    (3.233e5, 0.907, "capacitive", 3492, 0.906, "series_corrected", math.nan, 6.26e3, 9),
    (2.125e6, 1.710, "capacitive", 3492, 1.710, "series_corrected", math.nan, 953.0, 5),
    (2.444e6, 1.119, "capacitive", 3491, 1.119, "series_corrected", math.nan, 837.0, 6),
    (3.540e6, 0.475, "capacitive", 4634, 0.475, "series_corrected", math.nan, 572.0, 9),
    (9.754e6, 3.800, "resistive", 3897, 0.452, "corrected", 80.21e-12, 207.0, 21),
    (2.196e7, 2.983, "resistive", 4670, 0.515, "corrected", 12.01e-12, 91.2, 26),
    (3.015e7, 4.536, "capacitive", 3492, 4.536, "series_corrected", math.nan, 67.1, 7),
    (3.664e7, 1.344, "capacitive", 3491, 1.344, "series_corrected", math.nan, 56.2, 6),
    (4.217e7, 0.660, "capacitive", 4634, 0.660, "series_corrected", math.nan, 48.0, 5),
    (4.698e7, 2.490, "resistive", 4673, 0.627, "corrected", 12.53e-12, 43.1, 20),
    (9.122e7, 10.481, "resistive", 4685, 1.050, "corrected", 12.60e-12, 21.8, 16),
    (1.872e8, 8.226, "capacitive", 4634, 8.226, "series_corrected", math.nan, 11.2, 4),
    (3.170e8, 19.604, "resistive", 4684, 5.048, "corrected", 13.67e-12, 6.03, 12),
]
CHANNELS = {3491: 25, 3492: 25, 4634: 27}
_PAIR = re.compile(r"([+-]\d+\.\d+|n/a) (agree|flagged|unresolved|no_coverage)")


class _Acq:
    def __init__(self, mid: int):
        self.measurement_id, self.channel = mid, CHANNELS[mid]


def _cal(rows, *, corrected: bool = True) -> CalibrationSet:
    cols = list(zip(*rows))
    extra = {} if not corrected else dict(
        eps_corrected_deg=cols[4], correction_status=cols[5], c_parallel_F=cols[6],
        current_steps=cols[7], n_points=cols[8])
    acc = PhaseAccuracyTable(z_ohm=cols[0], eps_deg=cols[1], load_kind=cols[2],
                             source_measurement_id=cols[3], **extra)
    return CalibrationSet(fixture_id="fx", phase_acc=acc, z_min_ohm=min(cols[0]),
                          z_max_ohm=max(cols[0]))


def _artifacts(rows) -> dict:
    mids = sorted({r[3] for r in rows if r[2] == "capacitive" and r[3] in CHANNELS})
    return {"reference_cap": [_Acq(m) for m in mids]}


@pytest.fixture()
def configured(monkeypatch):
    """Set the configured ``[eis] phase_floor_statistic`` the report names as used."""
    from softae.analysis.eis import settings

    def _set(stat: str) -> None:
        monkeypatch.setattr(settings, "phase_floor_statistic", lambda: stat)
    _set("raw")
    return _set


def _probe_block(lines: list[str], probe: str) -> list[str]:
    (start,) = [i for i, ln in enumerate(lines) if ln.startswith(f"  probe {probe} ohm")]
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("  probe ")), len(lines))
    return lines[start:end]


def _cells(lines: list[str], probe: str, read: str) -> list[tuple[str, str]]:
    """``[(gap, state) raw, (gap, state) stray_corrected]`` of one read at one probe."""
    (line,) = [ln for ln in _probe_block(lines, probe) if ln.split()[0] == read]
    return _PAIR.findall(line)


def _same(a, b) -> bool:
    """Tuple equality with NaN equal to NaN."""
    return repr(a) == repr(b)


# ── §7.1 test 1: the pooled flag is unchanged, and is what the report prints ──

@pytest.mark.parametrize("stat", ["raw", "stray_corrected"])
def test_floor_report_pooled_equals_class_consistency_unchanged(stat, configured):
    configured(stat)
    cal = _cal(LIVE_ROWS)
    env = cal.envelope(statistic=stat)
    grid = report.probes(cal.z_min_ohm, cal.z_max_ohm)
    before = [(env.class_consistency(z), env.class_consistency_state(z)) for z in grid]
    lines = report.floor_report_lines(cal, _artifacts(LIVE_ROWS))
    after = [(env.class_consistency(z), env.class_consistency_state(z)) for z in grid]
    assert _same(before, after)
    for z, ((prov, gap, cap, _rows), state) in zip(grid, before):
        (used,) = [ln for ln in _probe_block(lines, f"{z:.0e}") if "as used" in ln]
        assert used == (f"    as used ({stat}): provisional={prov}, gap "
                        f"{report._num(gap, '+.3f')}, cap {report._num(cap, '.3f')}; "
                        f"state {state}")
    # Control: the per-read lines really are filtered — at 1 MΩ under the corrected
    # floor one read agrees while the pooled verdict is flagged.
    assert _cells(lines, "1e+06", "#4634")[1] == ("+0.023", "agree")
    assert _cells(lines, "1e+06", "POOLED")[1] == ("+1.258", "flagged")


# ── §7.1 test 2: no writes ───────────────────────────────────────────────────

def _lossy_cap(C: float = 100e-12, loss_deg: float = 0.5) -> np.ndarray:
    w = 2.0 * math.pi * _grid()
    return 1.0 / (w * C * math.tan(math.radians(loss_deg)) + 1j * w * C)


def _fill(store) -> None:
    store.add("blank_short", 3, _short())
    store.add("reference_r", 3, _resistor(1e7, 12e-12), nominal=1e7)
    store.add("reference_r", 3, _resistor(1e3), nominal=1e3)
    store.add("reference_cap", 3, _lossy_cap(), nominal=1e-10)


def test_floor_report_derive_asset_and_store_identical_with_report_off(
        monkeypatch, store, saved, capsys):
    import softae.tools.commission as commission
    from softae.tools import commission_marking

    monkeypatch.setattr(commission, "datetime", _FixedClock)
    _fill(store)
    on = _derive(store.project, capsys)
    monkeypatch.setattr(commission_marking, "print_floor_report", lambda *a, **k: None)
    off = _derive(store.project, capsys)
    # Control: the report did run in one derive and not in the other.
    assert "Per-read capacitor vs resistor" in on and "Per-read" not in off
    assert saved[0][1] == saved[1][1]
    stored = [row[0] for row in store.store._conn.execute(
        "SELECT json FROM eis_calibrations ORDER BY calibration_id").fetchall()]
    assert len(stored) == 2 and stored[0] == stored[1]
    # Its inputs are the calibration and the artifacts: no store, path or handle.
    assert list(inspect.signature(report.print_floor_report).parameters) == [
        "cal", "artifacts"]


# ── §7.1 test 3: one read gives the pooled answer ────────────────────────────

def test_floor_report_single_read_row_equals_pooled_row(configured):
    rows = [r for r in LIVE_ROWS if r[2] == "resistive" or r[3] == 4634]
    lines = report.floor_report_lines(_cal(rows), _artifacts(rows))
    grid = report.probes(min(r[0] for r in rows), max(r[0] for r in rows))
    for z in grid:
        block = _probe_block(lines, f"{z:.0e}")
        (one,) = [ln for ln in block if ln.split()[0] == "#4634"]
        (pooled,) = [ln for ln in block if ln.split()[0] == "POOLED"]
        assert one.split()[2:] == pooled.split()[1:], z
    # Control: with all three reads the pooled row is not any single read's at 1 MΩ.
    full = report.floor_report_lines(_cal(LIVE_ROWS), _artifacts(LIVE_ROWS))
    assert _cells(full, "1e+06", "#4634") != _cells(full, "1e+06", "POOLED")


# ── §7.1 test 4: three reads give the 1 MΩ illustration ──────────────────────

def test_floor_report_three_reads_reproduce_1mohm_illustration(configured):
    lines = report.floor_report_lines(_cal(LIVE_ROWS), _artifacts(LIVE_ROWS))
    # Spec §7.1's table, from this fixture's 3-decimal values.
    expect = {"#3491": [("-2.681", "agree"), ("+0.667", "flagged")],
              "#3492": [("-2.090", "agree"), ("+1.258", "flagged")],
              "#4634": [("-3.325", "agree"), ("+0.023", "agree")],
              "POOLED": [("-2.090", "agree"), ("+1.258", "flagged")]}
    for read, cells in expect.items():
        assert _cells(lines, "1e+06", read) == cells, read
    header = _probe_block(lines, "1e+06")[0]
    assert "raw 3.800" in header and "stray_corrected 0.452" in header
    assert any(ln.startswith("    #3491 ch25 ") for ln in lines)


# ── §7.1 test 5: R8 inside the report ────────────────────────────────────────

def test_floor_report_unresolved_only_under_stray_corrected(configured):
    lines = report.floor_report_lines(_cal(LIVE_ROWS), _artifacts(LIVE_ROWS))
    # #3491's only bin near 3e7 rests on 56 steps: below 100.
    assert _cells(lines, "3e+07", "#3491") == [("-1.639", "agree"), ("n/a", "unresolved")]
    raw_states = [cells[0][1] for ln in lines if len(cells := _PAIR.findall(ln)) == 2]
    assert raw_states and "unresolved" not in raw_states
    # Control: an old asset (no corrected column) prints no corrected verdict at all.
    old = report.floor_report_lines(_cal(LIVE_ROWS, corrected=False),
                                    _artifacts(LIVE_ROWS))
    old_cells = [cell for ln in old for cell in _PAIR.findall(ln)]
    assert old_cells and all(state != "unresolved" for _gap, state in old_cells)
    assert "no stray-corrected column" in old[1]
    assert all(len(_PAIR.findall(ln)) <= 1 for ln in old)
    assert " n/ast" not in "\n".join(old)            # no counts to print, none invented


# ── §7.1 test 6: no_coverage, never a gap of zero ────────────────────────────

def test_floor_report_far_read_prints_no_coverage(configured):
    rows = [(1e4, 0.2, "resistive", 1, 0.2, "not_applied:window<3", math.nan, 2e5, 40),
            (1e8, 3.0, "resistive", 2, 0.5, "corrected", 12e-12, 20.0, 20),
            (1.2e4, 1.0, "capacitive", 3491, 1.0, "series_corrected", math.nan, 2e5, 9),
            (1e6, 0.4, "capacitive", 3492, 0.4, "series_corrected", math.nan, 2e3, 9)]
    lines = report.floor_report_lines(_cal(rows), _artifacts(rows))
    assert _cells(lines, "3e+06", "#3491") == [("n/a", "no_coverage")] * 2
    assert "+0.000" not in "\n".join(lines)
    # Control: the near read at the same probe is compared.
    assert _cells(lines, "3e+06", "#3492")[0] == ("-2.600", "agree")


# ── §7.1 test 7: log parity, and the guard ───────────────────────────────────

def test_floor_report_logged_lines_equal_printed_lines(monkeypatch, capsys, configured):
    logged: list[list[str]] = []

    def _spy(event, **kw):          # recorded, not rendered: stdout holds only the print
        if event == "commissioning_floor_report":
            logged.append(kw["lines"])

    monkeypatch.setattr(report.logger, "info", _spy)
    report.print_floor_report(_cal(LIVE_ROWS), _artifacts(LIVE_ROWS))
    printed = capsys.readouterr().out.splitlines()
    assert len(logged) == 1 and printed == logged[0] and len(printed) > 40


def test_floor_report_failure_prints_and_logs_never_raises(monkeypatch, capsys):
    warned: list[dict] = []
    monkeypatch.setattr(report.logger, "warning", lambda ev, **kw: warned.append(
        {"event": ev, **kw}))
    monkeypatch.setattr(report, "_row_lines", lambda acc: 1 / 0)
    report.print_floor_report(_cal(LIVE_ROWS))
    assert capsys.readouterr().out.startswith(
        "Phase floor report unavailable (ZeroDivisionError")
    assert warned[0]["event"] == "commissioning_floor_report_failed"
    # Control: the unguarded body raises the same fault.
    with pytest.raises(ZeroDivisionError):
        report.floor_report_lines(_cal(LIVE_ROWS))


def test_floor_report_derive_failure_still_writes_asset(monkeypatch, store, saved, capsys):
    monkeypatch.setattr(report, "_per_read_lines", lambda *a: 1 / 0)
    _fill(store)
    out = _derive(store.project, capsys)
    assert "Phase floor report unavailable (ZeroDivisionError" in out
    assert len(saved) == 1 and "Wrote " in out


# ── the rows block, through a real derive ────────────────────────────────────

def test_floor_report_derive_prints_rows_raw_to_corrected(store, saved, capsys):
    _fill(store)
    out = _derive(store.project, capsys)
    acc = saved[0][0].phase_acc
    rows = out.splitlines()
    (head,) = [i for i, ln in enumerate(rows) if ln.startswith("Phase floor rows, raw")]
    body = rows[head + 2: head + 2 + len(acc.z_ohm)]
    for line, raw, corr, status in zip(body, acc.eps_deg, acc.eps_corrected_deg,
                                       acc.correction_status):
        assert f"{raw:.3f}" in line and f"{corr:.3f}" in line and status in line
    statuses = {s.split(":")[0] for s in acc.correction_status}
    assert {"corrected", "not_applied", "series_corrected"} <= statuses
    # The 10 MΩ part is read #2 (after the short); its fitted 12 pF stray, in pF.
    (r10m,) = [ln for ln in body if ln.split()[-2:] == ["corrected", "#2"]]
    assert "12.00" in r10m


def test_floor_report_empty_phase_table_prints_nothing(capsys):
    report.print_floor_report(CalibrationSet(fixture_id="fx"))
    assert capsys.readouterr().out == ""
