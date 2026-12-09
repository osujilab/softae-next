"""``--nominal-uncertainty-pct`` on ``run``/``import``, and ``derive``'s marking check.

``nominal_uncertainty_spec.md`` Lane 2 (§4, §6, §9). Every store here is a temp store
written through the real ``record_measurement``; nothing opens the default project,
the real ``%TEMP%`` scripts, or an instrument (``run`` is ``--mock`` or refused first).
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from softae.analysis.eis.calibration import TWO_TERMINAL_ROLES
from softae.tools.commission import EXIT_FAILED, EXIT_OK, build_parser

FIXTURE = "mux16"


def _grid() -> np.ndarray:
    """The grid ``run`` measures on: its default preset, swept high to low."""
    from softae.core.eis_scripts import EISParams
    from softae.tools.commission_run import DEFAULT_PRESET

    p = EISParams.from_preset(DEFAULT_PRESET)
    return np.geomspace(float(p.f_hi), p.f_lo_mHz / 1000.0, int(p.npts))


def _resistor(R: float, C: float = 0.0) -> np.ndarray:
    return R / (1.0 + 1j * 2.0 * math.pi * _grid() * R * C)


def _capacitor(C: float) -> np.ndarray:
    return 1.0 / (1j * 2.0 * math.pi * _grid() * C)


def _short() -> np.ndarray:
    return 0.5 + 1j * 2.0 * math.pi * _grid() * 4e-6


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path) -> None:
    """No path out of *tmp_path*: not the default store, not the operator's scripts."""
    import tempfile

    from softae.config import loader
    from softae.core.eis_scripts import mscr_path_for_channel

    scripts = tmp_path / "mscr"
    scripts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scripts))
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))
    # The control: if the redirect did not take, stop before anything is written.
    assert Path(mscr_path_for_channel(1)).parent == scripts


class _Store:
    """Rows written through the real ``record_measurement``, with real spectrum files."""

    def __init__(self, project: Path):
        from softae.core.data_store import DataStore

        self.project = project
        self.store = DataStore(project)
        self.run_id = self.store.start_run("commission_fixture", mode="commissioning")
        self._n = 0

    def add(self, role: str, channel: int, Z: np.ndarray, *,
            nominal: float | None = None, u: float | None = None,
            params: dict | None = None) -> int:
        from softae.analysis.eis_data import EISResult

        f = _grid()
        eis = EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                        phase=np.degrees(np.angle(Z)), z_real=Z.real,
                        z_imag_neg=-Z.imag, eis_params=dict(params or {}))
        self._n += 1
        dest = self.project / "eis" / f"{role}_ch{channel}_{self._n}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        eis.save(dest)
        eis.raw_file_path = str(dest)
        mode = "two" if role in TWO_TERMINAL_ROLES else "unknown"
        return self.store.record_measurement(
            self.run_id, eis, role=role, fixture_id=FIXTURE, nominal_value=nominal,
            nominal_uncertainty_pct=u, electrode_mode=mode)

    def close(self) -> None:
        self.store.close()


@pytest.fixture()
def store(tmp_path):
    s = _Store(tmp_path / "proj")
    yield s
    s.close()


@pytest.fixture()
def saved(monkeypatch, tmp_path) -> list:
    """``(cal, toml_text)`` per derive, written under *tmp_path*, never the repo."""
    import softae.tools.commission as commission
    from softae.analysis.eis.calibration import save_calibration

    out: list = []

    def _save(cal):
        path = save_calibration(cal, root=tmp_path / "cal" / str(len(out)))
        out.append((cal, path.read_text(encoding="utf-8")))
        return path

    monkeypatch.setattr(commission, "save_calibration", _save)
    return out


@pytest.fixture()
def marking_log(monkeypatch) -> list[dict]:
    from softae.tools import commission_marking

    events: list[dict] = []
    real = commission_marking.logger.info

    def _spy(event, **kw):
        if event == "commissioning_marking_check":
            events.append(kw)
        return real(event, **kw)

    monkeypatch.setattr(commission_marking.logger, "info", _spy)
    return events


def _derive(project: Path, capsys, *extra: str) -> str:
    args = build_parser().parse_args(
        ["derive", "--fixture", FIXTURE, "--project", str(project), *extra])
    assert args.func(args) == EXIT_OK, capsys.readouterr()
    return capsys.readouterr().out


def _block(out: str) -> list[str]:
    """The marking-check lines: after its heading, up to the next blank line."""
    lines = out.splitlines()
    (start,) = [i for i, ln in enumerate(lines) if ln.startswith("Marking check (")]
    block = []
    for ln in lines[start + 1:]:
        if not ln.strip():
            break
        block.append(ln)
    return block


def _line(out: str, mid: int) -> str:
    (line,) = [ln for ln in _block(out) if f" #{mid} ch" in ln]
    return line


# ── parser and refusals ──────────────────────────────────────────────────────

def test_parser_run_import_accept_nominal_uncertainty_pct():
    p = build_parser()
    run = p.parse_args(["run", "reference_r", "--nominal", "1e8",
                        "--nominal-uncertainty-pct", "5"])
    imp = p.parse_args(["import", "reference_r", "--file", "x.csv",
                        "--electrode-mode", "two", "--nominal-uncertainty-pct", "0.5"])
    assert (run.nominal_uncertainty_pct, imp.nominal_uncertainty_pct) == (5.0, 0.5)
    # Absent is None — unknown — and never a 0 default.
    assert p.parse_args(["run", "reference_r"]).nominal_uncertainty_pct is None
    with pytest.raises(SystemExit):
        p.parse_args(["derive", "--nominal-uncertainty-pct", "5"])


def _refused_run(monkeypatch, tmp_path, *argv: str) -> tuple[int, Path]:
    """``run`` with every route past the refusal booby-trapped."""
    import softae.drivers.factory as factory

    def _never(*_a, **_kw):
        raise AssertionError("reached past the refusal")

    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr("builtins.input", _never)
    project = tmp_path / "proj"
    args = build_parser().parse_args(
        ["run", *argv, "--channels", "1", "--mock", "--yes", "--electrode-mode", "two",
         "--project", str(project)])
    from softae.tools.commission import _cmd_run

    return _cmd_run(args), project


def test_run_uncertainty_without_nominal_refused_before_store(
        monkeypatch, tmp_path, capsys):
    code, project = _refused_run(monkeypatch, tmp_path, "reference_r",
                                     "--nominal-uncertainty-pct", "5")
    assert code == EXIT_FAILED
    assert "needs --nominal" in capsys.readouterr().err
    assert not project.exists()


def test_refuse_nominal_uncertainty_without_nominal_names_the_dependency(capsys):
    from softae.tools.commission_common import _refuse_nominal_uncertainty

    args = SimpleNamespace(role="reference_r", nominal=None, nominal_uncertainty_pct=5.0)
    assert _refuse_nominal_uncertainty(args) is True
    assert capsys.readouterr().err.strip() == (
        "--nominal-uncertainty-pct 5: needs --nominal; it is the uncertainty of that "
        "value.")
    # Control: the same namespace with its nominal passes.
    args.nominal = 1e8
    assert _refuse_nominal_uncertainty(args) is False


def test_run_uncertainty_role_without_nominal_refused(monkeypatch, tmp_path, capsys):
    code, project = _refused_run(monkeypatch, tmp_path, "blank_short",
                                     "--nominal-uncertainty-pct", "5")
    assert code == EXIT_FAILED
    assert capsys.readouterr().err.strip() == (
        "--nominal-uncertainty-pct: 'blank_short' takes no reference value; nothing "
        "to attach it to.")
    assert not project.exists()


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "100"])
def test_run_uncertainty_invalid_value_refused(monkeypatch, tmp_path, capsys, value):
    code, project = _refused_run(monkeypatch, tmp_path, "reference_r",
                                     "--nominal", "1e8",
                                     f"--nominal-uncertainty-pct={value}")
    assert code == EXIT_FAILED
    err = capsys.readouterr().err.strip()
    assert err == (f"--nominal-uncertainty-pct {float(value):g}: must be a finite "
                   f"percentage above 0 and below 100; leave it out if not known.")
    assert not project.exists()


@pytest.mark.parametrize("value", [1e-3, 99.999])
def test_refuse_nominal_uncertainty_inside_open_range_accepted(value):
    """The control for the invalid-value refusals: the bounds are open, not shifted."""
    from softae.tools.commission_common import _refuse_nominal_uncertainty

    args = SimpleNamespace(role="reference_r", nominal=1e8, nominal_uncertainty_pct=value)
    assert _refuse_nominal_uncertainty(args) is False


# ── recording ────────────────────────────────────────────────────────────────

def _uncertainties(project: Path) -> list:
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        return [r[0] for r in ds._conn.execute(
            "SELECT nominal_uncertainty_pct FROM measurements ORDER BY measurement_id")]


def test_run_mock_uncertainty_recorded_on_every_row(tmp_path, capsys):
    """End to end on the mock rig: parser, workflow tag, router, store."""
    from softae.tools.commission import _cmd_run

    def _run(project: Path, *extra: str) -> str:
        args = build_parser().parse_args(
            ["run", "reference_r", "--channels", "2,5", "--nominal", "1e8", "--mock",
             "--yes", "--electrode-mode", "two", "--project", str(project), *extra])
        assert _cmd_run(args) == EXIT_OK
        return capsys.readouterr().out

    out = _run(tmp_path / "with", "--nominal-uncertainty-pct", "5")
    assert "  reference value: 1e+08 ohms ±5 % (entered)" in out.splitlines()
    assert _uncertainties(tmp_path / "with") == [5.0, 5.0]

    # Control: the same run without the flag records NULL and says unknown, not 0.
    out = _run(tmp_path / "without")
    assert ("  reference value: 1e+08 ohms, uncertainty unknown (not entered)"
            in out.splitlines())
    assert _uncertainties(tmp_path / "without") == [None, None]


def _spectrum_file(path: Path) -> Path:
    from softae.analysis.eis_data import EISResult

    Z = _resistor(1e6)
    EISResult(channel=3, frequency=_grid(), z_magnitude=np.abs(Z),
              phase=np.degrees(np.angle(Z)), z_real=Z.real,
              z_imag_neg=-Z.imag).save(path)
    return path


def _import(tmp_path: Path, project: Path, *extra: str) -> int:
    from softae.tools.commission import _cmd_import

    src = _spectrum_file(tmp_path / "spectrum.csv")
    args = build_parser().parse_args(
        ["import", "reference_r", "--file", str(src), "--channel", "3",
         "--electrode-mode", "two", "--project", str(project), *extra])
    return _cmd_import(args)


def test_import_uncertainty_recorded_on_row(tmp_path, capsys):
    project = tmp_path / "proj"
    assert _import(tmp_path, project, "--nominal", "1e6",
                   "--nominal-uncertainty-pct", "1") == EXIT_OK
    assert _uncertainties(project) == [1.0]
    (success,) = [ln for ln in capsys.readouterr().out.splitlines()
                  if ln.startswith("Imported ")]
    assert success.endswith("; reference value: 1e+06 ohms ±1 % (entered)")


def test_import_uncertainty_without_nominal_refused_nothing_written(tmp_path, capsys):
    project = tmp_path / "proj"
    assert _import(tmp_path, project, "--nominal-uncertainty-pct", "1") == EXIT_FAILED
    assert "needs --nominal" in capsys.readouterr().err
    assert not project.exists()


# ── derive: the marking check ────────────────────────────────────────────────

def test_derive_marking_check_inside_uncertainty_says_inside(store, saved, capsys):
    mid = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    out = _derive(store.project, capsys)
    assert ("Marking check (measured vs entered reference value; informational — "
            "derives nothing):") in out
    line = _line(out, mid)
    assert line.startswith(f"  reference_r #{mid} ch3: 1.02e+06 ohms parallel (")
    assert line.endswith(
        " Hz, scatter 0.0 %) vs 1e+06 entered, +2.00 % — inside the entered ±5 %")
    # A pure resistor: both figures agree, so the line carries the one value.
    assert "series median" not in line


def test_derive_marking_check_outside_uncertainty_says_outside(store, saved, capsys):
    narrow = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=1)
    wide = store.add("reference_r", 4, _resistor(1.02e6), nominal=1e6, u=5)
    out = _derive(store.project, capsys)
    assert _line(out, narrow).endswith(
        "+2.00 % — OUTSIDE the entered ±1 %; the reference value does not explain it")
    # Control: the identical spectrum with the uncertainty widened reads inside.
    assert _line(out, wide).endswith("+2.00 % — inside the entered ±5 %")


def test_derive_marking_check_absent_uncertainty_says_unknown_never_zero(
        store, saved, capsys, marking_log):
    mid = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6)
    out = _derive(store.project, capsys)
    line = _line(out, mid)
    assert line.endswith("+2.00 % — reference uncertainty unknown (not entered)")
    assert "±0" not in out
    assert _uncertainties(store.project) == [None]
    (event,) = marking_log
    assert event["nominal_uncertainty_pct"] is None and event["within"] is None
    assert event["nominal_source"] == "recorded"


def test_derive_marking_check_override_uncertainty_unknown(store, saved, capsys):
    mid = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    # The override equals the recorded value: still unknown, the operator gave no ±.
    out = _derive(store.project, capsys, "--nominal-r", "1e6")
    assert _line(out, mid).endswith(
        "— reference uncertainty unknown (value overridden by --nominal-r)")
    # Control: the same row without the override is judged against its ±5 %.
    assert _line(_derive(store.project, capsys), mid).endswith(
        "— inside the entered ±5 %")


def test_derive_marking_check_role_fallback_uncertainty_unknown(store, saved, capsys):
    own = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    borrowed = store.add("reference_r", 4, _resistor(1.02e6))
    out = _derive(store.project, capsys)
    assert _line(out, borrowed).endswith(
        "vs 1e+06 entered, +2.00 % — reference uncertainty unknown (no value of its "
        "own; role fallback used)")
    # Control: the row the fallback was borrowed from is judged on its own ±.
    assert _line(out, own).endswith("— inside the entered ±5 %")


def test_derive_marking_check_no_nominal_says_nothing_to_compare(store, saved, capsys):
    bare = store.add("reference_r", 3, _resistor(1.02e6))
    load = store.add("blank_load", 4, _resistor(1.02e6), nominal=1e6, u=5)
    out = _derive(store.project, capsys)
    assert _line(out, bare) == (
        f"  reference_r #{bare} ch3: no entered value — nothing to compare")
    # Control: a row with a value in the same pass is compared.
    assert _line(out, load).endswith("— inside the entered ±5 %")


def test_derive_marking_check_no_reference_rows_prints_no_heading(store, saved, capsys):
    store.add("blank_short", 3, _short())
    assert "Marking check" not in _derive(store.project, capsys)


def test_derive_marking_check_cap_uses_derive_stray(store, saved, capsys):
    store.add("blank_open", 3, _capacitor(50e-12))
    corrected = store.add("reference_cap", 3, _capacitor(150e-12), nominal=1e-10, u=5)
    raw = store.add("reference_cap", 5, _capacitor(150e-12), nominal=1e-10, u=5)
    out = _derive(store.project, capsys)
    line = _line(out, corrected)
    assert line.startswith(
        f"  reference_cap #{corrected} ch3: 1.000e-10 farads vs 1e-10 entered "
        f"(stray-corrected), ")
    assert line.endswith("— inside the entered ±5 %")
    # Control: no open on ch5, so no stray is borrowed across channels: the raw value
    # (part plus shunt) is what is judged, and it reads 50 % high.
    assert _line(out, raw).endswith(
        "1.500e-10 farads vs 1e-10 entered (raw; no open blank on this channel), "
        "+50.00 % — OUTSIDE the entered ±5 %; the reference value does not explain it")


def test_derive_marking_check_high_r_judged_on_parallel_value(
        store, saved, capsys, marking_log):
    mid = store.add("reference_r", 3, _resistor(1e8, 15e-12), nominal=1e8, u=5)
    line = _line(_derive(store.project, capsys), mid)
    assert " ohms parallel (" in line and " points, " in line
    # 1e8 ohms at 10 mV is ~20 current steps of ~4.9 %: under ±5 %, so still judged.
    assert (", scatter 0.0 %, about 20 current steps assuming 10 mV) vs 1e+08 "
            "entered, ") in line
    assert "— inside the entered ±5 %; series median " in line
    assert line.endswith(" ohms (stray-shunted)")
    (event,) = marking_log
    assert event["within"] is True
    assert abs(event["measured_parallel"] - 1e8) / 1e8 < 1e-3
    # The control arm: judged on derive's series figure this part would read OUTSIDE.
    assert (event["measured_series"] - 1e8) / 1e8 * 100 < -50


def test_derive_marking_check_too_few_points_not_judged(store, saved, capsys):
    f = np.sort(_grid())
    C = 15e-12

    def _r_with_corner_between(i: int) -> float:
        """R whose R‖C corner sits between the i-th and (i+1)-th lowest grid points,
        so exactly i + 1 points are within 45 degrees of resistive."""
        return 1.0 / (2.0 * math.pi * C * math.sqrt(f[i] * f[i + 1]))

    r2, r3 = _r_with_corner_between(1), _r_with_corner_between(2)
    two = store.add("reference_r", 3, _resistor(r2, C), nominal=r2, u=5)
    three = store.add("reference_r", 4, _resistor(r3, C), nominal=r3, u=5)
    out = _derive(store.project, capsys)
    line = _line(out, two)
    assert line.startswith(
        f"  reference_r #{two} ch3: no parallel value (2 of {f.size} points "
        f"near-resistive) — not judged; series median ")
    assert "inside" not in line and "OUTSIDE" not in line
    # Control: one more near-resistive point and the part is judged.
    assert f"parallel (3 of {f.size} points" in _line(out, three)


def test_derive_marking_check_scattered_points_not_judged(
        store, saved, capsys, marking_log):
    # Every point near-resistive, the readings cycling 0.5x / 1x / 2x the marking: the
    # median lands exactly on it (+0.00 %), the way a no-contact read landed 1.9 % off.
    scattered_Z = 1e6 * np.resize([0.5, 1.0, 2.0], _grid().size) + 0j
    scattered = store.add("reference_r", 3, scattered_Z, nominal=1e6, u=5)
    clean = store.add("reference_r", 4, _resistor(1e6), nominal=1e6, u=5)
    out = _derive(store.project, capsys)
    line = _line(out, scattered)
    assert line.startswith(f"  reference_r #{scattered} ch3: 1e+06 ohms parallel (")
    assert line.endswith(
        " Hz, scatter 50 %) vs 1e+06 entered — not judged: the points disagree "
        "(scatter 50 %, limit 10 %); check contact and re-read")
    assert "inside" not in line and "OUTSIDE" not in line
    events = {e["measurement_id"]: e for e in marking_log}
    assert events[scattered]["within"] is None
    assert events[scattered]["error_pct"] is None
    assert events[scattered]["parallel_rel_scatter"] == 0.5
    # Control: the same nominal and uncertainty on a clean spectrum is judged inside.
    assert _line(out, clean).endswith(
        "scatter 0.0 %) vs 1e+06 entered, +0.00 % — inside the entered ±5 %")
    assert events[clean]["within"] is True


#: The rig's 2026-12-08 300 MΩ read: every low-frequency point on 2023 MΩ / 6 steps.
_SIX_STEPS_OHM = 2023e6 / 6


def test_derive_marking_check_pinned_on_few_steps_not_judged(
        store, saved, capsys, marking_log):
    Z = _resistor(_SIX_STEPS_OHM, 15e-12)   # identical 1/Re(1/Z) on every used point
    narrow = store.add("reference_r", 3, Z, nominal=300e6, u=1)
    wide = store.add("reference_r", 4, Z, nominal=300e6, u=20)
    out = _derive(store.project, capsys)
    line = _line(out, narrow)
    assert ", scatter 0.0 %, about 6 current steps assuming 10 mV) vs 3e+08 entered, " \
        in line
    assert (", +12.39 % — not judged to ±1 %: the reading rests on about 6 current "
            "steps, about 17 % each; series median ") in line
    assert "inside" not in line and "OUTSIDE" not in line
    events = {e["measurement_id"]: e for e in marking_log}
    assert events[narrow]["within"] is None
    assert abs(events[narrow]["current_steps"] - 6.0) < 0.01
    assert abs(events[narrow]["resolution_pct"] - 100.0 / 6) < 0.05
    # Control: the same spectrum against a ± wider than one step is judged.
    assert ", +12.39 % — inside the entered ±20 %; series median " in _line(out, wide)
    assert events[wide]["within"] is True


def test_derive_marking_check_spread_across_steps_resolves_below_one_step(
        store, saved, capsys):
    # Points cycling over 21/22/23 steps: spread across steps, not pinned on one, so
    # the median of all of them resolves one ~4.5 % step over sqrt(points used).
    Z = np.resize([2023e6 / 21, 2023e6 / 22, 2023e6 / 23], _grid().size) + 0j
    judged = store.add("reference_r", 3, Z, nominal=9.2e7, u=1)
    finer = store.add("reference_r", 4, Z, nominal=9.2e7, u=0.5)
    out = _derive(store.project, capsys)
    assert _line(out, judged).endswith("% — inside the entered ±1 %")
    # Control: a ± finer than that resolution is not judged, and says over how many.
    # 2023e6/22 ohms at 4.94 pA per step and 10 mV is 22.01 steps of 4.54 %.
    n = _grid().size
    assert _line(out, finer).endswith(
        f"not judged to ±0.5 %: the reading rests on about 22 current steps, about "
        f"4.5 % each, about {100 / 22.01 / math.sqrt(n):.2g} % over {n} points")


def test_derive_marking_check_many_steps_line_unchanged(store, saved, capsys):
    ordinary = store.add("reference_r", 3, _resistor(1e6), nominal=1e6, u=5)
    few = store.add("reference_r", 4, _resistor(_SIX_STEPS_OHM), nominal=300e6)
    out = _derive(store.project, capsys)
    line = _line(out, ordinary)
    assert line.endswith(
        " Hz, scatter 0.0 %) vs 1e+06 entered, +0.00 % — inside the entered ±5 %")
    assert "current steps" not in line and "mV" not in line
    # Control: a few-step part in the same pass carries the note — and, with no ±
    # entered, keeps the unknown text rather than a step verdict.
    few_line = _line(out, few)
    assert "about 6 current steps assuming 10 mV)" in few_line
    assert few_line.endswith("— reference uncertainty unknown (not entered)")


def test_derive_marking_check_excitation_from_row_params(
        store, saved, capsys, marking_log):
    from softae.workflows.commissioning import excitation_from_params as _excitation_V

    at_100 = store.add("reference_r", 3, _resistor(1e9), nominal=1e9,
                       params={"mv_ac": 100})
    unrecorded = store.add("reference_r", 4, _resistor(1e9), nominal=1e9)
    out = _derive(store.project, capsys)
    assert "about 20 current steps at 100 mV)" in _line(out, at_100)
    events = {e["measurement_id"]: e for e in marking_log}
    assert events[at_100]["excitation_V"] == 0.1
    assert abs(events[at_100]["current_steps"] - 20.24) < 0.01
    # Control: without mv_ac the row is read at the assumed 10 mV, and says so.
    line = _line(out, unrecorded)
    assert "about 2 current steps assuming 10 mV)" in line
    assert events[unrecorded]["excitation_V"] == 0.01
    # Unparseable or non-physical excitations are treated as absent, never as 0 V.
    for bad in ("", "{}", "not json", "[100]", '{"mv_ac": "x"}', '{"mv_ac": 0}',
                '{"mv_ac": null}', None):
        assert _excitation_V(bad) is None, bad
    assert _excitation_V('{"mv_ac": 10}') == 0.01


def _boom(*_a, **_kw):
    raise RuntimeError("synthetic marking-check fault")


def test_derive_marking_check_error_does_not_abort_derive(
        monkeypatch, store, saved, capsys):
    from softae.tools import commission_marking

    mid = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    sibling = store.add("reference_cap", 4, _capacitor(1e-10), nominal=1e-10, u=5)

    # The resistor estimator raises: that row says so, the capacitor (which does not
    # use it) is still judged, and derive still saves its asset (_derive: EXIT_OK).
    monkeypatch.setattr(commission_marking, "parallel_resistance", _boom)
    out = _derive(store.project, capsys)
    assert _line(out, mid) == (
        f"  reference_r #{mid} ch3: marking check failed for this row (RuntimeError)")
    assert _line(out, sibling).endswith("— inside the entered ±5 %")
    assert len(saved) == 1 and "Wrote " in out

    # The block-level fault (before any row): one line, and the asset still saved.
    monkeypatch.setattr(commission_marking, "_recorded_uncertainty", _boom)
    out = _derive(store.project, capsys)
    assert ("Marking check unavailable (RuntimeError: synthetic marking-check fault); "
            "the derive itself is unaffected.") in out.splitlines()
    assert "Marking check (" not in out
    assert len(saved) == 2 and "Wrote " in out

    # Control: without the guards the same faults raise — the row body and the
    # block body, called directly.
    from softae.tools.commission_rows import _load_role_spectra

    artifacts, nominals, _modes = _load_role_spectra(store.store, FIXTURE)
    (acq,) = artifacts["reference_r"]
    cal = saved[-1][0]
    with pytest.raises(RuntimeError, match="synthetic"):
        commission_marking._row("reference_r", acq, cal, nominals, {}, {})
    with pytest.raises(RuntimeError, match="synthetic"):
        commission_marking._marking_check(store.store, artifacts, cal, nominals, {})


def test_derive_marking_check_row_refused_on_electrode_mode_not_judged(
        store, saved, capsys):
    kept = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    refused = store.add("reference_r", 4, _resistor(1.02e6), nominal=1e6, u=5)

    def _set_mode(mode: str) -> None:
        # The store refuses a two-terminal row in another mode at write time, so the
        # pre-R24 shape is made the way old rows got it: in the table.
        with store.store._conn as conn:
            conn.execute("UPDATE measurements SET electrode_mode = ? "
                         "WHERE measurement_id = ?", (mode, refused))

    _set_mode("three")
    out = _derive(store.project, capsys)
    line = _line(out, refused)
    assert line == (f"  reference_r #{refused} ch4: not judged — refused by derive "
                    f"(electrode mode 'three')")
    assert "inside" not in line and "OUTSIDE" not in line
    assert _line(out, kept).endswith("— inside the entered ±5 %")

    # Control: the same row with mode 'two' is judged.
    _set_mode("two")
    assert _line(_derive(store.project, capsys), refused).endswith(
        "+2.00 % — inside the entered ±5 %")


def test_derive_marking_check_infinite_nominal_not_judged(store, saved, capsys):
    mid = store.add("reference_r", 3, _resistor(1.02e6), nominal=1e6, u=5)
    out = _derive(store.project, capsys, "--nominal-r", "inf")
    line = _line(out, mid)
    assert line.endswith(
        "vs inf entered, not judged (the comparison is not a finite number)")
    assert "inside" not in line and "OUTSIDE" not in line and "nan" not in line
    # Control: a finite override of the same row is compared, not refused.
    assert _line(_derive(store.project, capsys, "--nominal-r", "1e6"), mid).endswith(
        "+2.00 % — reference uncertainty unknown (value overridden by --nominal-r)")


def test_marking_check_pct_negative_zero_prints_positive():
    from softae.tools.commission_marking import _pct

    assert _pct(-0.001) == "+0.00 %"
    # Control: a negative that survives rounding keeps its sign.
    assert _pct(-0.01) == "-0.01 %"


# ── derive: the asset does not move ──────────────────────────────────────────

class _FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 8, 12, 0, 0)


def _full_pass(project: Path, *, u: bool, load_nominal: float = 1e6) -> None:
    s = _Store(project)
    try:
        s.add("blank_short", 3, _short())
        s.add("blank_open", 3, _capacitor(50e-12))
        s.add("blank_load", 3, _resistor(1.02e6), nominal=load_nominal,
              u=5 if u else None)
        s.add("reference_r", 3, _resistor(1e5, 15e-12), nominal=1e5,
              u=1 if u else None)
        s.add("reference_cap", 3, _capacitor(150e-12), nominal=1e-10,
              u=2 if u else None)
    finally:
        s.close()


def _derived(monkeypatch, tmp_path, saved, capsys, name: str, **kw) -> tuple[dict, str]:
    import softae.tools.commission as commission

    monkeypatch.setattr(commission, "datetime", _FixedClock)
    _full_pass(tmp_path / name, **kw)
    _derive(tmp_path / name, capsys)
    cal, text = saved[-1]
    as_dict = cal.to_dict()
    as_dict.pop("created_at")
    return as_dict, text


def test_derive_asset_identical_with_and_without_uncertainty(
        monkeypatch, tmp_path, saved, capsys):
    with_u = _derived(monkeypatch, tmp_path, saved, capsys, "with", u=True)
    without = _derived(monkeypatch, tmp_path, saved, capsys, "without", u=False)
    assert with_u[0] == without[0]
    assert with_u[1] == without[1]


def test_derive_asset_control_changed_nominal_differs(
        monkeypatch, tmp_path, saved, capsys):
    """The positive control: the comparison above can see a change in an input."""
    base = _derived(monkeypatch, tmp_path, saved, capsys, "base", u=False)
    moved = _derived(monkeypatch, tmp_path, saved, capsys, "moved", u=False,
                     load_nominal=1.1e6)
    assert base[0] != moved[0]
    assert base[1] != moved[1]
