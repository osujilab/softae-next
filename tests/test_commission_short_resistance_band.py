"""A short blank outside the seated-contact band is WARNED about, never refused.

Operator ruling, 2026-12-02: "add the tighter resistance check but make it 6-9 Ohm." A
well-seated short on mux16 reads 6.5-7.8 Ω; poor contact read 10.02 Ω (#4591, ch27) and
38 Ω (#4585, ch11). ``short_is_plausible`` refuses only above 1 kΩ, so both were written
into the calibration as fixture constants. The check is a warning: the derived numbers do
not move, and a legitimately different future fixture stays derivable.

Every test runs against synthetic spectra and a temporary store; none reads the live store,
writes the operator's ``%TEMP%`` scripts or the repository's ``calibration/eis/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from structlog.testing import capture_logs

from softae.analysis.eis.calibration import (
    MAX_PLAUSIBLE_SHORT_OHM,
    SHORT_R_BAND_HI_OHM,
    SHORT_R_BAND_LO_OHM,
    short_resistance_in_band,
)
from softae.tools.commission import EXIT_OK, build_parser
from softae.workflows.commissioning import AcquiredSpectrum, derive_calibration

#: Not ``mux16``: nothing here may depend on the real fixture's file.
FIXTURE = "band_probe"
EVENT = "commissioning_short_resistance_out_of_band"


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
    assert Path(mscr_path_for_channel(1)).parent == scripts


@pytest.fixture()
def saved(monkeypatch) -> list:
    """Capture the CalibrationSet ``derive`` would write to ``calibration/eis/``."""
    import softae.tools.commission as commission

    out: list = []
    monkeypatch.setattr(commission, "save_calibration",
                        lambda cal: out.append(cal) or Path("captured.toml"))
    return out


def _sweep() -> np.ndarray:
    """27 points, 200 kHz down to 6.475 Hz, descending as the instrument reports them."""
    return np.logspace(math.log10(200_000), math.log10(6.475), 27)


def _short_Z(R: float, L: float = 1.0e-6) -> np.ndarray:
    return R + 1j * (2 * np.pi * _sweep()) * L


def _acq(channel: int, R: float, mid: int, *, L: float = 1.0e-6) -> AcquiredSpectrum:
    return AcquiredSpectrum(channel=channel, freq_hz=_sweep(), Z=_short_Z(R, L),
                            electrode_mode="two", measurement_id=mid)


def _band_events(logs: list[dict]) -> list[dict]:
    return [e for e in logs if e["event"] == EVENT]


# ── the judgement ────────────────────────────────────────────────────────────

def test_short_band_constants_ruled_values_below_plausibility_ceiling():
    assert (SHORT_R_BAND_LO_OHM, SHORT_R_BAND_HI_OHM) == (6.0, 9.0)
    assert SHORT_R_BAND_HI_OHM < MAX_PLAUSIBLE_SHORT_OHM


@pytest.mark.parametrize("R", [6.0, 6.458, 7.44, 7.805, 9.0])
def test_short_resistance_in_band_edges_and_valid_shorts_inside(R):
    assert short_resistance_in_band(R) == (True, "")


@pytest.mark.parametrize("R, shown", [(10.023453, "10.02"), (38.0, "38")])
def test_short_resistance_in_band_poor_contact_warns_with_reseat_advice(R, shown):
    ok, reason = short_resistance_in_band(R)
    assert not ok
    assert f"{shown} Ω" in reason
    assert "6–9 Ω" in reason
    assert "contact resistance" in reason
    assert "re-seat" in reason and "re-run" in reason


def test_short_resistance_in_band_below_band_warns():
    ok, reason = short_resistance_in_band(5.9)
    assert not ok
    assert "5.9 Ω" in reason and "below" in reason and "6–9 Ω" in reason


@pytest.mark.parametrize("R", [float("nan"), float("inf")])
def test_short_resistance_in_band_non_finite_warns_not_passes(R):
    # "Could not judge" must not be spelled like "judged and clean" (§3.1a).
    ok, reason = short_resistance_in_band(R)
    assert not ok
    assert "cannot be judged" in reason


# ── derive_calibration ───────────────────────────────────────────────────────

def test_derive_calibration_applied_out_of_band_short_one_event():
    notes: list[str] = []
    with capture_logs() as logs:
        cal = derive_calibration(
            {"blank_short": [_acq(25, 7.73, 4590), _acq(27, 10.023453, 4591)]},
            notify=notes.append)
    (event,) = _band_events(logs)
    assert event["log_level"] == "warning"
    assert event["channels"] == [27]
    assert event["measurement_ids"] == [4591]
    assert event["R_ohm"] == [pytest.approx(10.023453)]
    assert cal.R_short_ohm[27] == pytest.approx(10.023453)     # applied, not refused
    (line,) = notes
    assert line.startswith("short blank ch27 #4591: 10.02 Ω")


def test_derive_calibration_out_of_band_superseded_by_in_band_no_warning():
    """The old 10.02 Ω row followed by its 7.44 Ω re-run: the re-run is what applies."""
    with capture_logs() as logs:
        cal = derive_calibration(
            {"blank_short": [_acq(27, 10.023453, 4591), _acq(27, 7.44, 4632)]})
    assert _band_events(logs) == []
    assert cal.R_short_ohm[27] == pytest.approx(7.44)


def test_derive_calibration_in_band_superseded_by_out_of_band_warns():
    with capture_logs() as logs:
        cal = derive_calibration(
            {"blank_short": [_acq(27, 7.44, 4632), _acq(27, 10.023453, 4700)]})
    (event,) = _band_events(logs)
    assert event["channels"] == [27] and event["measurement_ids"] == [4700]
    assert cal.R_short_ohm[27] == pytest.approx(10.023453)


def test_derive_calibration_refused_newer_short_older_applied_one_warns():
    """A refused short does not unseat the one before it, so that one is still judged."""
    with capture_logs() as logs:
        cal = derive_calibration(
            {"blank_short": [_acq(11, 38.0, 4585), _acq(11, 3.2e6, 4586)]})
    assert [e["measurement_ids"] for e in _band_events(logs)] == [[4585]]
    assert cal.R_short_ohm[11] == pytest.approx(38.0)


def test_derive_calibration_refused_short_not_double_reported():
    with capture_logs() as logs:
        derive_calibration(
            {"blank_short": [_acq(1, 7.5, 10), _acq(2, 3.2e6, 11)]})
    refused = [e for e in logs if e["event"] == "commissioning_short_implausible"]
    assert [e["channel"] for e in refused] == [2]     # the control: it was refused
    assert _band_events(logs) == []


def test_derive_calibration_inherited_channels_not_reported_twice():
    """Assumed channels copy the representative's pair; the warning names its source."""
    with capture_logs() as logs:
        cal = derive_calibration({"blank_short": [_acq(27, 10.023453, 4591)]},
                                 all_channels=[25, 26, 27], representative_channel=27)
    assert cal.R_short_ohm[25] == pytest.approx(10.023453)    # inherited, as before
    (event,) = _band_events(logs)
    assert event["channels"] == [27]


def test_derive_calibration_band_warning_output_identical(monkeypatch):
    import softae.workflows.commissioning as commissioning

    artifacts = {"blank_short": [_acq(25, 7.73, 4590), _acq(27, 10.023453, 4591),
                                 _acq(11, 38.0, 4585)]}
    kwargs = dict(fixture_id=FIXTURE, created_at="2026-12-02T00:00:00",
                  all_channels=list(range(1, 33)), representative_channel=25)
    with capture_logs() as logs:
        warned = derive_calibration(artifacts, **kwargs)
    assert len(_band_events(logs)) == 1          # the control: the warning fired

    monkeypatch.setattr(commissioning, "short_resistance_in_band",
                        lambda _R: (True, ""))
    with capture_logs() as logs:
        silent = derive_calibration(artifacts, **kwargs)
    assert _band_events(logs) == []              # ... and here it did not
    # repr, not ==: the set carries NaN fields (no load or phase artifacts here).
    assert repr(warned.to_dict()) == repr(silent.to_dict())
    assert warned.R_short_ohm[27] == pytest.approx(10.023453)


# ── the CLI: derive and run ──────────────────────────────────────────────────

def _short_result(channel: int, R: float):
    from softae.analysis.eis_data import EISResult

    Z = _short_Z(R)
    return EISResult(channel=channel, frequency=_sweep(), z_magnitude=np.abs(Z),
                     phase=np.degrees(np.angle(Z)), z_real=Z.real, z_imag_neg=-Z.imag)


def _record_short(store, run_id: str, channel: int, R: float, n: int) -> int:
    eis = _short_result(channel, R)
    dest = Path(store.project_dir) / "eis" / f"short_ch{channel}_{n}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    eis.save(dest)
    eis.raw_file_path = str(dest)
    return store.record_measurement(run_id, eis, role="blank_short", fixture_id=FIXTURE,
                                    electrode_mode="two")


def _seed(project: Path, shorts: list[tuple[int, float]]) -> list[int]:
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        run_id = ds.start_run("commission_fixture", mode="commissioning")
        return [_record_short(ds, run_id, ch, R, n)
                for n, (ch, R) in enumerate(shorts)]


def _derive(project: Path) -> int:
    args = build_parser().parse_args(
        ["derive", "--fixture", FIXTURE, "--project", str(project)])
    return args.func(args)


def _band_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith("  ⚠ short blank")]


def test_cmd_derive_out_of_band_short_prints_line_and_one_event(tmp_path, saved, capsys):
    project = tmp_path / "proj"
    _ok, bad = _seed(project, [(25, 7.73), (27, 10.023453)])

    with capture_logs() as logs:
        assert _derive(project) == EXIT_OK

    out = capsys.readouterr().out
    (line,) = _band_lines(out)
    assert line.startswith(f"  ⚠ short blank ch27 #{bad}: 10.02 Ω")
    assert "warn only" in out
    (event,) = _band_events(logs)
    assert event["measurement_ids"] == [bad]
    (cal,) = saved
    assert cal.R_short_ohm[27] == pytest.approx(10.023453)


def test_cmd_derive_superseded_out_of_band_short_no_line(tmp_path, saved, capsys):
    project = tmp_path / "proj"
    _seed(project, [(27, 10.023453), (27, 7.44)])

    assert _derive(project) == EXIT_OK
    assert _band_lines(capsys.readouterr().out) == []


class _Manager:
    async def connect_all(self):
        return None

    async def disconnect_all(self):
        return None


def _arrange_run(monkeypatch, shorts: list[tuple[int, float]]) -> None:
    """``_cmd_run`` with an executor that records *shorts* and drives nothing."""
    import softae.core.hardware_safety as safety
    import softae.drivers.factory as factory
    import softae.workflows.workflow_executor as wfx

    monkeypatch.setattr(factory, "create_manager", lambda **_kw: _Manager())
    monkeypatch.setattr(safety, "assert_hardware_armed", lambda *_a, **_kw: None)

    class _Executor:
        def __init__(self, _manager, *, data_store, run_id):
            self._store, self._run_id = data_store, run_id

        async def run(self, _wf):
            for n, (ch, R) in enumerate(shorts):
                _record_short(self._store, self._run_id, ch, R, n)

    monkeypatch.setattr(wfx, "WorkflowExecutor", _Executor)


def _run(project: Path, channels: str) -> int:
    args = build_parser().parse_args(
        ["run", "blank_short", "--channels", channels, "--fixture", FIXTURE, "--yes",
         "--electrode-mode", "two", "--project", str(project)])
    return args.func(args)


def test_cmd_run_blank_short_out_of_band_warns_after_acquisition(
        monkeypatch, tmp_path, capsys):
    _arrange_run(monkeypatch, [(25, 7.73), (27, 10.023453)])

    assert _run(tmp_path / "proj", "25,27") == EXIT_OK

    (line,) = _band_lines(capsys.readouterr().out)
    assert line.startswith("  ⚠ short blank ch27 #")
    assert "10.02 Ω" in line and "re-seat" in line


def test_cmd_run_blank_short_in_band_no_warning(monkeypatch, tmp_path, capsys):
    _arrange_run(monkeypatch, [(25, 7.73), (27, 7.44)])

    assert _run(tmp_path / "proj", "25,27") == EXIT_OK
    assert _band_lines(capsys.readouterr().out) == []


def test_cmd_run_blank_short_implausible_names_refusal_not_band(
        monkeypatch, tmp_path, capsys):
    _arrange_run(monkeypatch, [(27, 3.2e6)])

    assert _run(tmp_path / "proj", "27") == EXIT_OK
    (line,) = _band_lines(capsys.readouterr().out)
    assert "derive will refuse" in line and "jumper" in line
