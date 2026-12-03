"""``softae-board`` slice 1: register, list, run, report, and the storage seams.

Temp stores only; the default project and the ``.mscr`` folder are redirected and the
fixture stray is a fixed in-test reference, so no test reads the live calibration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis import board_baseline as bb
from softae.core import board_registry as reg
from softae.tools import board_baseline as cli
from softae.tools import board_baseline_report as rpt
from softae.tools.commission import EXIT_DECLINED, EXIT_FAILED, EXIT_OK

STRAY = {ch: 12e-12 for ch in range(1, 33)}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    import tempfile

    from softae.config import loader
    from softae.core.eis_scripts import mscr_path_for_channel

    scripts = tmp_path / "mscr"
    scripts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scripts))
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))
    monkeypatch.setattr(rpt, "fixture_reference", lambda fx: bb.FixtureReference(
        fx, STRAY, "hash0", "2026-12-02T15:05:49"))
    assert Path(mscr_path_for_channel(1)).parent == scripts


@pytest.fixture()
def project(tmp_path) -> Path:
    return tmp_path / "proj"


def _cli(*argv: str) -> int:
    args = cli.build_parser().parse_args(list(argv))
    return args.func(args)


def _register(project: Path, label: str = "B7") -> None:
    assert _cli("register", "--board", label, "--project", str(project)) == EXIT_OK


def _runs(project: Path, mode: str = "board_baseline") -> list[dict]:
    from softae.core.data_store import DataStore

    if not (project / "db").exists():
        return []
    with DataStore(project) as ds:
        return [dict(r) for r in ds._conn.execute(
            "SELECT * FROM experiments WHERE workflow_mode = ?", (mode,))]


def _no_manager(monkeypatch) -> None:
    import softae.drivers.factory as factory

    def _never(**_kw):
        raise AssertionError("the instruments were opened")
    monkeypatch.setattr(factory, "create_manager", _never)


def _mock_run(project: Path, *extra: str) -> int:
    return _cli("run", "--board", "b7", "--channels", "1-3", "--mock", "--project",
                str(project), *extra)


# ── run, end to end on the mock rig ──────────────────────────────────────────

def test_run_mock_registered_board_records_board_open_rows_and_baselines(project, capsys):
    from softae.core.data_store import DataStore

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK

    with DataStore(project) as ds:
        rows = [tuple(r) for r in ds._conn.execute(
            "SELECT channel, role, fixture_id, electrode_mode, re_connection, eis_file_path "
            "FROM measurements ORDER BY channel")]
        baselines = reg.baseline_rows(ds._conn, "B7")
    assert [r[:5] for r in rows] == [
        (ch, "board_open", "mux16", "two", "tied_to_ce") for ch in (1, 2, 3)]
    assert all(Path(r[5]).name.startswith(f"board_open_ch{r[0]}") for r in rows)
    assert [(b["channel"], b["label"], b["fixture_stray_F"]) for b in baselines] == [
        (ch, "B7", 12e-12) for ch in (1, 2, 3)]
    (run,) = _runs(project)
    assert (run["status"], run["eis_preset"], run["annotation"]) == (
        "done", "Quick", "board_open / B7")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "[info" not in ln]
    assert lines[0] == f"store: {project}"
    assert any(ln.startswith("Board 'B7'") for ln in lines)
    assert any("board offset m" in ln for ln in lines)


def test_run_mock_jumper_answered_at_prompt_records_tied_to_ce(project, monkeypatch):
    from softae.core.data_store import DataStore

    _register(project)
    answers = iter(["y", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    assert _mock_run(project) == EXIT_OK
    with DataStore(project) as ds:
        states = {r[0] for r in ds._conn.execute("SELECT re_connection FROM measurements")}
    assert states == {"tied_to_ce"}


def test_run_twice_same_channels_supersedes_and_report_counts_history(project, capsys):
    _register(project)
    for _ in range(2):
        assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project), "--history") == EXIT_OK
    out = capsys.readouterr().out
    assert "superseded rows kept as drift record: 3" in out
    assert out.count("superseded 20") == 3


# ── run refusals: each before any run row ────────────────────────────────────

def test_run_yes_without_electrode_mode_refused_before_instruments(project, monkeypatch,
                                                                    capsys):
    _register(project)
    _no_manager(monkeypatch)
    assert _mock_run(project, "--yes") == EXIT_FAILED
    assert "--yes cannot answer the jumper question" in capsys.readouterr().err
    assert _runs(project) == []


def test_run_jumper_declined_at_prompt_measures_nothing(project, monkeypatch):
    _register(project)
    _no_manager(monkeypatch)
    answers = iter(["y", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    assert _mock_run(project) == EXIT_DECLINED
    assert _runs(project) == []


def test_run_unarmed_declines_before_run_row(project, monkeypatch):
    import softae.core.hardware_safety as safety
    import softae.drivers.factory as factory
    from softae.core.hardware_safety import HardwareNotArmedError

    _register(project)
    monkeypatch.setattr(factory, "create_manager", lambda **_kw: object())

    def _refuse(_manager, *, action="move hardware"):
        raise HardwareNotArmedError(f"SAFETY INTERLOCK: refusing to {action}.")
    monkeypatch.setattr(safety, "assert_hardware_armed", _refuse)

    assert _cli("run", "--board", "B7", "--channels", "1", "--yes", "--electrode-mode",
                "two", "--project", str(project)) == EXIT_DECLINED
    assert _runs(project) == []


@pytest.mark.parametrize("setup, expected", [
    ("unregistered", "no board registered"),
    ("retired", "was retired"),
    ("no_registry", "no board registry"),
])
def test_run_unusable_label_refused_before_prompt(project, monkeypatch, capsys, setup,
                                                  expected):
    if setup != "no_registry":
        _register(project, "B8")
    if setup == "retired":
        assert _cli("retire", "--board", "B8", "--project", str(project)) == EXIT_OK
    label = "B8" if setup == "retired" else "B7"
    monkeypatch.setattr("builtins.input", lambda _p: pytest.fail("prompted"))
    _no_manager(monkeypatch)
    assert _cli("run", "--board", label, "--mock", "--project", str(project)) == EXIT_FAILED
    assert expected in capsys.readouterr().err
    assert _runs(project) == []


def test_run_preset_with_two_band_points_refused_before_store(project, monkeypatch, capsys):
    from softae.core.eis_scripts import EISParams

    tiny = EISParams(f_hi=200_000, f_lo_mHz=5_000_000, npts=7)   # 200 kHz..5 kHz
    assert cli.band_points(tiny.f_hi, tiny.f_lo_mHz / 1000, tiny.npts) == 2
    monkeypatch.setattr(cli, "_resolve_preset", lambda _name: ("Tiny", tiny))
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_FAILED
    assert "needs 3" in capsys.readouterr().err
    assert not (project / "db").exists()


@pytest.mark.parametrize("preset, stored_band_points", [("Quick", 12), ("Extended", 20)])
def test_band_points_configured_presets_match_stored_spectra(preset, stored_band_points):
    """The log-grid model agrees with what the instrument actually swept (read from the
    09-17 and 12-01 opens: 12 points in band at 27, 20 at 53)."""
    from softae.core.eis_scripts import EISParams

    p = EISParams.from_preset(preset)
    assert cli.band_points(p.f_hi, p.f_lo_mHz / 1000, p.npts) == stored_band_points


# ── register / list / report ─────────────────────────────────────────────────

def test_register_cli_case_clash_refused(project, capsys):
    _register(project, "B7")
    assert _cli("register", "--board", "b7", "--project", str(project)) == EXIT_FAILED
    assert "already registered as 'B7'" in capsys.readouterr().err


def test_register_cli_unknown_pcb_refused_before_store(project, capsys):
    assert _cli("register", "--board", "B7", "--pcb", "NoSuchBoard", "--project",
                str(project)) == EXIT_FAILED
    assert "not a [pcb.*] board type" in capsys.readouterr().err
    assert not (project / "db").exists()


def test_report_fresh_store_unknown_and_creates_no_registry(project, capsys):
    from softae.core.data_store import DataStore

    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_FAILED
    assert "Unknown" in capsys.readouterr().err
    with DataStore(project) as ds:
        assert reg.has_tables(ds._conn) is False


def test_list_fresh_store_says_unknown(project, capsys):
    assert _cli("list", "--project", str(project)) == EXIT_OK
    assert "unknown" in capsys.readouterr().out


def test_report_registered_without_baseline_says_none_recorded(project, capsys):
    _register(project)
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    assert "No baseline recorded for 'B7'" in capsys.readouterr().out


# ── seams: storage keeps a board_open row out of derive ──────────────────────

def _record(project: Path, role: str, mode: str = "two", fixture: str = "mux16") -> int:
    from softae.analysis.eis_data import EISResult
    from softae.core.data_store import DataStore

    f = np.geomspace(2e5, 1.351, 53)
    Z = 1.0 / (2 * np.pi * f * 15e-12 * (0.01 + 1j))
    eis = EISResult(channel=4, frequency=f, z_magnitude=np.abs(Z),
                    phase=np.degrees(np.angle(Z)), z_real=Z.real, z_imag_neg=-Z.imag)
    dest = project / "eis" / f"{role}_ch4.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    eis.save(dest)
    eis.raw_file_path = str(dest)
    with DataStore(project) as ds:
        run_id = ds.start_run("seam", mode="commissioning")
        return ds.record_measurement(run_id, eis, role=role, fixture_id=fixture,
                                     electrode_mode=mode, re_connection="tied_to_ce")


def test_record_measurement_board_open_reads_back_board_open(project):
    from softae.core.data_store import DataStore

    mid = _record(project, "board_open")
    with DataStore(project) as ds:
        role = ds._conn.execute("SELECT role FROM measurements WHERE measurement_id = ?",
                                (mid,)).fetchone()[0]
    assert role == "board_open"


def test_record_measurement_board_open_not_two_electrode_refused(project):
    with pytest.raises(ValueError, match="board_open"):
        _record(project, "board_open", mode="unknown")


@pytest.mark.parametrize("role, loaded", [("board_open", False), ("blank_open", True)])
def test_fixture_rows_board_open_at_mux16_excluded_blank_open_control_included(
        project, role, loaded):
    from softae.core.data_store import DataStore
    from softae.tools.commission import _invalid_rows, _load_role_spectra

    mid = _record(project, role, fixture="mux16")
    with DataStore(project) as ds:
        assert (role in _load_role_spectra(ds, "mux16")[0]) is loaded
        ds.set_measurement_invalid(mid, "probe")
        assert (role in _invalid_rows(ds, "mux16")) is loaded


def test_board_open_role_outside_commissioning_and_sample_roles():
    from softae.analysis.eis.calibration import COMMISSIONING_ROLES
    from softae.analysis.eis.envelope import SAMPLE_ROLES

    assert "board_open" not in COMMISSIONING_ROLES and "board_open" not in SAMPLE_ROLES


def test_build_workflow_steps_not_campaign_measurements():
    from softae.core.autonomous_wiring import is_primary_measurement
    from softae.workflows.board_baseline import build_board_baseline_workflow

    wf = build_board_baseline_workflow("B7", [1, 9], fixture_id="mux16")
    assert [s.name for s in wf.setup] == ["board_open_ch1", "board_open_ch9"]
    assert {s.tags["role"] for s in wf.setup} == {"board_open"}
    assert not any(is_primary_measurement(s.tags) for s in wf.setup)


def test_commission_invalidate_board_open_row_report_names_and_excludes(project, capsys):
    from softae.tools import commission

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        mid = ds._conn.execute("SELECT measurement_id FROM measurements WHERE channel = 2"
                               ).fetchone()[0]
    inv = commission.build_parser().parse_args(
        ["invalidate", "--ids", str(mid), "--reason", "pin on stage", "--project",
         str(project)])
    assert inv.func(inv) == EXIT_OK
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    out = capsys.readouterr().out
    assert f"#{mid:<5} marked invalid ('pin on stage') — excluded" in out
    assert "invalid 1" in out


# ── a requested channel with no row is named, counted, and fails the exit ────

_REAL_FIXTURE_REFERENCE = rpt.fixture_reference   # captured before the autouse patch


def _run_status(project: Path) -> str:
    (run,) = _runs(project)
    return run["status"]


def test_run_router_swallows_one_channel_named_not_recorded_exit_failed(project, monkeypatch,
                                                                       capsys):
    """The EIS router logs and swallows a failed record, so the step SUCCEEDS with no
    row: the production shape of a silent hole."""
    from softae.core.data_store import DataStore

    _register(project)
    real = DataStore.record_measurement

    def _flaky(self, run_id, eis, *a, **kw):
        if int(getattr(eis, "channel", 0)) == 2:
            raise OSError("disk hiccup")
        return real(self, run_id, eis, *a, **kw)
    monkeypatch.setattr(DataStore, "record_measurement", _flaky)

    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_FAILED
    out = capsys.readouterr().out
    assert "3 channel(s) requested, 2 recorded, 1 NOT RECORDED" in out
    assert "NOT RECORDED: ch2 (requested, no measurement)" in out
    assert "not recorded 1 (of 3 requested)" in out
    assert _run_status(project) == "partial"


def test_run_step_raises_midsweep_records_measured_names_rest_exit_failed(project,
                                                                          monkeypatch,
                                                                          capsys):
    """``WorkflowExecutor.run`` raises (it returns None); ch1 is kept, ch2-3 named."""
    from softae.drivers.mock_espico import MockESPico

    _register(project)
    real = MockESPico.sendscript_getdata

    def _dies_on_2(self, mscrpath, outdir, chan):
        if int(chan) == 2:
            raise RuntimeError("pico lost")
        return real(self, mscrpath, outdir, chan)
    monkeypatch.setattr(MockESPico, "sendscript_getdata", _dies_on_2)

    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_FAILED
    cap = capsys.readouterr()
    assert "Sweep failed:" in cap.err
    for ch in (2, 3):
        assert f"NOT RECORDED: ch{ch} (requested, no measurement)" in cap.out
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        assert [r["channel"] for r in reg.baseline_rows(ds._conn, "B7")] == [1]
    assert _run_status(project) == "error"


def test_report_after_partial_run_names_requested_absent_channel(project, monkeypatch,
                                                                 capsys):
    from softae.core.data_store import DataStore

    _register(project)
    real = DataStore.record_measurement
    monkeypatch.setattr(DataStore, "record_measurement", lambda self, run_id, eis, *a, **kw: (
        (_ for _ in ()).throw(OSError("x")) if int(eis.channel) == 3
        else real(self, run_id, eis, *a, **kw)))
    _mock_run(project, "--yes", "--electrode-mode", "two")
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    out = capsys.readouterr().out
    assert "NOT RECORDED: ch3 (requested (--channels 1-3), run " in out
    assert "not recorded 1 (of 3 requested)" in out


def test_report_store_without_request_records_says_requested_set_unknown(project, capsys):
    from softae.core.data_store import DataStore

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    with DataStore(project) as ds:
        ds._conn.execute("DROP TABLE board_baseline_requests")
        ds._conn.commit()
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    out = capsys.readouterr().out
    assert "not recorded: unknown (requested set unknown)" in out
    assert "not recorded 0" not in out


# ── B-2: a failed baseline write is named and rescued by adopt ───────────────

def test_run_baseline_write_fails_names_state_then_adopt_rescues(project, monkeypatch,
                                                                 capsys):
    from softae.core.data_store import DataStore

    _register(project)
    real_insert = reg.insert_baselines

    def _boom(_conn, _rows):
        raise RuntimeError("disk full")
    monkeypatch.setattr(reg, "insert_baselines", _boom)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_FAILED
    err = capsys.readouterr().err
    (run,) = _runs(project)
    assert f"Run {run['run_id']} (finished) holds 3 'board_open' measurement row(s)" in err
    assert "NO baseline rows were written" in err
    assert f"softae-board adopt --run {run['run_id']} --board \"B7\"" in err
    with DataStore(project) as ds:
        assert reg.baseline_rows(ds._conn, "B7") == []

    monkeypatch.setattr(reg, "insert_baselines", real_insert)
    assert _cli("adopt", "--run", run["run_id"], "--board", "B7", "--reason", "rescue",
                "--project", str(project)) == EXIT_OK
    with DataStore(project) as ds:
        assert [r["channel"] for r in reg.baseline_rows(ds._conn, "B7")] == [1, 2, 3]
        (audit,) = [dict(r) for r in ds._conn.execute(
            "SELECT * FROM experiments WHERE workflow_name = 'adopt_board_open'")]
    assert "no re-tag" in audit["annotation"] and audit["status"] == "done"
    # A second rescue is refused: the rows now back a baseline.
    assert _cli("adopt", "--run", run["run_id"], "--board", "B7", "--reason", "again",
                "--project", str(project)) == EXIT_FAILED
    assert "already the baseline of 'B7'" in capsys.readouterr().err


# ── B-3: a baseline whose measurement row is gone is never ok ────────────────

def test_report_measurement_row_deleted_flagged_missing_not_ok(project, capsys):
    from softae.core.data_store import DataStore

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    with DataStore(project) as ds:
        mid = ds._conn.execute("SELECT measurement_id FROM measurements WHERE channel = 2"
                               ).fetchone()[0]
        with ds._conn:
            ds._conn.execute("DELETE FROM conditions WHERE measurement_id = ?", (mid,))
            ds._conn.execute("DELETE FROM measurements WHERE measurement_id = ?", (mid,))
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    out = capsys.readouterr().out
    assert f"#{mid:<5} measurement row missing" in out
    assert "measurement missing 1" in out
    row2 = [ln for ln in out.splitlines() if ln.startswith("    2  #")]
    assert row2 and not any(ln.rstrip().endswith(("ok", "departs")) for ln in row2)


# ── corrupt calibration: no_reference with the reason, never ok, no crash ────

@pytest.mark.parametrize("text, reason", [
    ("not toml [[[", "did not load"),
    ('fixture_id = "mux16"\nphase_acc = "x"\n', "AttributeError"),
], ids=["unparseable", "wrong_shape"])
def test_run_corrupt_calibration_file_no_reference_reason_named(project, monkeypatch,
                                                                capsys, tmp_path, text,
                                                                reason):
    from softae.analysis.eis import calibration_set

    caldir = tmp_path / "cal"
    caldir.mkdir()
    (caldir / "mux16.toml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(calibration_set, "_calibration_dir", lambda: caldir)
    monkeypatch.setattr(rpt, "fixture_reference", _REAL_FIXTURE_REFERENCE)

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    out = capsys.readouterr().out
    assert "no_reference 3" in out and " ok" not in out.split("verdicts:")[1].split("\n")[0]
    assert reason in out and "unreadable" in out
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    assert "no_reference 3" in capsys.readouterr().out


# ── B-4: well = channel is the cast path's own indexing ──────────────────────

def test_baseline_rows_well_is_channel_matching_cast_geometry(project):
    """Every cast path places channel N at ``electrode_xy_for_channel(pcb, N)`` = grid
    index N-1, so the stored well is the channel. A channel->well map would break this."""
    from softae.config import loader
    from softae.core.data_store import DataStore
    from softae.core.geometry import electrode_positions, electrode_xy_for_channel

    _register(project)
    assert _mock_run(project, "--yes", "--electrode-mode", "two") == EXIT_OK
    with DataStore(project) as ds:
        rows = reg.baseline_rows(ds._conn, "B7")
    pcb = loader.pcb_configs()["SoftAE_EIS_4Stripe"]
    xs, ys = electrode_positions(pcb)
    assert [r["well"] for r in rows] == [r["channel"] for r in rows] == [1, 2, 3]
    for r in rows:
        assert electrode_xy_for_channel(pcb, r["channel"]) == (xs[r["well"] - 1],
                                                                ys[r["well"] - 1])


# ── a rig held by another process refuses the run before any side effect ────

def _hold_rig_elsewhere(monkeypatch, tmp_path) -> None:
    """A real lock file in a test scope, owned by a LIVE process that is not this one."""
    import json
    import os
    import socket

    from softae.core import run_lock

    scope = tmp_path / "rig_scope"
    scope.mkdir()
    monkeypatch.setattr(run_lock, "DEFAULT_SCOPE", scope)
    holder = run_lock.RunLock(pid=os.getppid(), what="gui:desktop",
                              started_at="2026-12-02T00:00:00+00:00",
                              host=socket.gethostname())
    run_lock.lock_path().write_text(json.dumps(holder.to_dict()), encoding="utf-8")
    assert run_lock.foreign_run_lock() is not None


def _real_path_on_mock_drivers(monkeypatch) -> list[str]:
    """``create_manager(mock=False)`` handed mock drivers, so the run takes the real
    (claiming) path; returns a list that records any port-open."""
    import softae.drivers.factory as factory

    real = factory.create_manager
    opened: list[str] = []

    def _manager(**_kw):
        manager = real(mock=True)

        async def _connect_all():
            opened.append("connect_all")
        manager.connect_all = _connect_all
        return manager
    monkeypatch.setattr(factory, "create_manager", _manager)
    return opened


def _assert_untouched(project: Path, tmp_path: Path) -> None:
    from softae.core.data_store import DataStore

    assert _runs(project) == []
    assert list((tmp_path / "mscr").iterdir()) == []        # no sweep script written
    with DataStore(project) as ds:
        assert reg.baseline_requests(ds._conn, "B7") in ([], reg.NO_TABLE)


def test_run_rig_held_by_other_process_refused_before_run_row(project, monkeypatch,
                                                             tmp_path, capsys):
    _register(project)
    _hold_rig_elsewhere(monkeypatch, tmp_path)
    opened = _real_path_on_mock_drivers(monkeypatch)

    assert _cli("run", "--board", "B7", "--channels", "1-3", "--yes", "--electrode-mode",
                "two", "--project", str(project)) == cli.EXIT_BUSY
    assert "would drive the same rig" in capsys.readouterr().out
    assert opened == []
    _assert_untouched(project, tmp_path)


def test_run_rig_taken_between_peek_and_claim_refused_before_run_row(project, monkeypatch,
                                                                    tmp_path, capsys):
    """The holder arrives after the peek: the claim itself refuses, still before any
    script, run row or port-open."""
    from softae.core import rig_session, run_lock

    _register(project)
    _hold_rig_elsewhere(monkeypatch, tmp_path)
    monkeypatch.setattr(run_lock, "foreign_run_lock", lambda *_a, **_k: None)
    monkeypatch.setattr(rig_session, "session_is_simulated", lambda _m: False)
    opened = _real_path_on_mock_drivers(monkeypatch)

    assert _cli("run", "--board", "B7", "--channels", "1-3", "--yes", "--electrode-mode",
                "two", "--project", str(project)) == cli.EXIT_BUSY
    assert "would drive the same rig" in capsys.readouterr().out
    assert opened == []
    _assert_untouched(project, tmp_path)
