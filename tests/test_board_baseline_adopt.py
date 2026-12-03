"""``softae-board adopt`` (slice 2): all-or-nothing re-tag of a ``blank_open`` run.

The fixture mirrors run ``20261202T203243Z_commission_blank_open``: a finished
commissioning run of two-electrode, tied, valid ``blank_open`` rows under a fixture label
that is not the configured one. Temp stores only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis import board_baseline as bb
from softae.core import board_registry as reg
from softae.tools import board_baseline as cli
from softae.tools import board_baseline_report as rpt
from softae.tools.commission import EXIT_FAILED, EXIT_OK, _load_role_spectra

OLD_LABEL = "mux16-board-baselineTest"
C_PF = {1: 12.0, 2: 13.0, 3: 14.0}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    from softae.config import loader

    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))
    monkeypatch.setattr(rpt, "fixture_reference", lambda fx: bb.FixtureReference(
        fx, {ch: 12.5e-12 for ch in range(1, 33)}, "hash0", "2026-12-02T15:05:49"))
    _pcb_channels(monkeypatch, len(C_PF))


def _pcb_channels(monkeypatch, n: int | None) -> None:
    """The board type's ``[pcb.*] channels`` (adopt's expected set): the 3-well source
    covers a 3-channel type in full unless a test says otherwise; ``None`` drops the key."""
    from softae.config import loader

    real = loader.pcb_configs()
    entry = {k: v for k, v in real["SoftAE_EIS_4Stripe"].items() if k != "channels"}
    if n is not None:
        entry["channels"] = n
    monkeypatch.setattr(loader, "pcb_configs", lambda: {**real, "SoftAE_EIS_4Stripe": entry})


def _spectrum(channel: int, c_f: float):
    from softae.analysis.eis_data import EISResult

    f = np.geomspace(2e5, 1.351, 53)
    Z = 1.0 / (2 * np.pi * f * c_f * (0.01 + 1j))
    return EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                     phase=np.degrees(np.angle(Z)), z_real=Z.real, z_imag_neg=-Z.imag)


@pytest.fixture()
def source(tmp_path):
    """``(project, run_id, ids)``: a finished blank_open run on the test label."""
    from softae.core.data_store import DataStore

    project = tmp_path / "proj"
    with DataStore(project) as ds:
        run_id = ds.start_run("commission_blank_open", mode="commissioning",
                              eis_preset="Extended", annotation=f"blank_open / {OLD_LABEL}")
        ids = []
        for ch, c_pf in C_PF.items():
            eis = _spectrum(ch, c_pf * 1e-12)
            dest = project / "eis" / f"open_ch{ch}.csv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            eis.save(dest)
            eis.raw_file_path = str(dest)
            mid = ds.record_measurement(run_id, eis, role="blank_open", fixture_id=OLD_LABEL,
                                        electrode_mode="two", re_connection="tied_to_ce")
            ds.record_conditions(mid, "measurement", stage_temp_pv_C=27.2, rh_pv_pct=26.9)
            ids.append(mid)
        ds.finish_run(run_id, "done")
    assert _cli("register", "--board", "B7", "--project", str(project)) == EXIT_OK
    return project, run_id, ids


def _cli(*argv: str) -> int:
    args = cli.build_parser().parse_args(list(argv))
    return args.func(args)


def _adopt(project: Path, run_id: str, board: str = "b7") -> int:
    return _cli("adopt", "--run", run_id, "--board", board, "--reason", "operator ruling",
                "--project", str(project))


def _state(project: Path) -> dict:
    """Everything adoption may change, so 'nothing changed' is one comparison."""
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        c = ds._conn
        return {
            "rows": [tuple(r) for r in c.execute(
                "SELECT measurement_id, role, fixture_id FROM measurements ORDER BY 1")],
            "runs": [tuple(r) for r in c.execute(
                "SELECT run_id, status FROM experiments ORDER BY 1")],
            "baselines": reg.baseline_rows(c, "B7", include_superseded=True),
        }


def _sql(project: Path, statement: str, *params) -> None:
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        with ds._conn:
            ds._conn.execute(statement, params)


# ── success ──────────────────────────────────────────────────────────────────

def test_adopt_eligible_run_retags_records_baselines_and_audit(source, capsys):
    from softae.core.data_store import DataStore

    project, run_id, ids = source
    assert _adopt(project, run_id) == EXIT_OK

    state = _state(project)
    assert state["rows"] == [(mid, "board_open", "mux16") for mid in ids]
    base = state["baselines"]
    assert [(b["measurement_id"], b["label"], b["fixture_id"]) for b in base] == [
        (mid, "B7", "mux16") for mid in ids]
    assert [round(b["c_bare_F"] * 1e12, 6) for b in base] == list(C_PF.values())
    assert {(b["temperature_C"], b["rh_pv_pct"]) for b in base} == {(27.2, 26.9)}
    with DataStore(project) as ds:
        (audit,) = [dict(r) for r in ds._conn.execute(
            "SELECT * FROM experiments WHERE workflow_name = 'adopt_board_open'")]
        assert _load_role_spectra(ds, "mux16")[0] == {}
        assert _load_role_spectra(ds, OLD_LABEL)[0] == {}
    assert (audit["workflow_mode"], audit["status"]) == ("commissioning", "done")
    assert f"#{ids[0]}-{ids[-1]}" in audit["annotation"]
    assert "reason: operator ruling" in audit["annotation"] and run_id in audit["annotation"]
    out = capsys.readouterr().out
    assert "re_connection: tied_to_ce ×3" in out and "Board 'B7'" in out


def test_adopt_unverified_re_connection_warns_and_still_adopts(source, capsys):
    project, run_id, ids = source
    _sql(project, "UPDATE measurements SET re_connection = 'unverified' "
                  "WHERE measurement_id = ?", ids[0])
    assert _adopt(project, run_id) == EXIT_OK
    out = capsys.readouterr().out
    assert "tied_to_ce ×2, unverified ×1" in out and "R19" in out


def test_adopt_same_run_twice_second_refused(source, capsys):
    project, run_id, _ids = source
    assert _adopt(project, run_id) == EXIT_OK
    before = _state(project)
    assert _adopt(project, run_id) == EXIT_FAILED
    assert "already the baseline of 'B7'" in capsys.readouterr().err
    assert _state(project) == before


# ── refusals: nothing changed, no audit run, and the reason named ────────────

def _unregistered(project, run_id, ids):
    return run_id, "B9"


def _retired(project, run_id, ids):
    assert _cli("retire", "--board", "B7", "--project", str(project)) == EXIT_OK
    return run_id, "B7"


def _one_invalid(project, run_id, ids):
    _sql(project, "UPDATE measurements SET invalid_reason = 'jumper' "
                  "WHERE measurement_id = ?", ids[1])
    return run_id, "B7"


def _one_unknown_mode(project, run_id, ids):
    _sql(project, "UPDATE measurements SET electrode_mode = 'unknown' "
                  "WHERE measurement_id = ?", ids[1])
    return run_id, "B7"


def _one_other_role(project, run_id, ids):
    _sql(project, "UPDATE measurements SET role = 'blank_short' WHERE measurement_id = ?",
         ids[1])
    return run_id, "B7"


def _one_configured_fixture(project, run_id, ids):
    _sql(project, "UPDATE measurements SET fixture_id = 'mux16' WHERE measurement_id = ?",
         ids[1])
    return run_id, "B7"


def _one_null_fixture(project, run_id, ids):
    _sql(project, "UPDATE measurements SET fixture_id = NULL WHERE measurement_id = ?",
         ids[1])
    return run_id, "B7"


def _unfinished(project, run_id, ids):
    _sql(project, "UPDATE experiments SET finished_at = NULL, status = 'running' "
                  "WHERE run_id = ?", run_id)
    return run_id, "B7"


def _unknown_run(project, run_id, ids):
    return "20990101T000000Z_nothing", "B7"


def _unreadable(project, run_id, ids):
    (project / "eis" / "open_ch2.csv").unlink()
    return run_id, "B7"


def _empty_run(project, run_id, ids):
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        empty = ds.start_run("commission_blank_open", mode="commissioning")
        ds.finish_run(empty, "done")
    return empty, "B7"


@pytest.mark.parametrize("mutate, reason", [
    (_unregistered, "no board registered"),
    (_retired, "was retired"),
    (_one_invalid, "marked invalid"),
    (_one_unknown_mode, "electrode_mode 'unknown'"),
    (_one_other_role, "role 'blank_short'"),
    (_one_configured_fixture, "fixture is the configured 'mux16'"),
    (_one_null_fixture, "no fixture label"),
    (_unfinished, "unfinished"),
    (_unknown_run, "no such run"),
    (_unreadable, "spectrum unreadable"),
    (_empty_run, "no measurement rows"),
], ids=lambda v: getattr(v, "__name__", "")[1:] if callable(v) else "")
def test_adopt_ineligible_refused_nothing_changed(source, capsys, mutate, reason):
    project, run_id, ids = source
    target, board = mutate(project, run_id, ids)
    before = _state(project)
    assert _adopt(project, target, board) == EXIT_FAILED
    err = capsys.readouterr().err
    assert reason in err and "Nothing was changed." in err
    assert _state(project) == before


# ── one transaction ──────────────────────────────────────────────────────────

def test_adopt_baseline_insert_fails_retag_rolled_back_audit_error(source, monkeypatch):
    project, run_id, ids = source
    rows_before = _state(project)["rows"]

    def _boom(_conn, _rows):
        raise RuntimeError("disk full")
    monkeypatch.setattr(reg, "insert_baselines", _boom)
    with pytest.raises(RuntimeError, match="disk full"):
        _adopt(project, run_id)

    state = _state(project)
    assert state["rows"] == rows_before and state["baselines"] == []
    assert [s for r, s in state["runs"] if r != run_id] == ["error"]


def test_adopt_insert_fails_audit_done_rolled_back_with_retag(source, monkeypatch):
    """The audit's 'done' is written INSIDE the transaction. With the finalizer silenced,
    a 'done' committed ahead of the re-tag would survive the rollback; it must not."""
    project, run_id, _ids = source
    monkeypatch.setattr(cli, "run_finalizer", lambda _store, _run: lambda _status: None)

    def _boom(_conn, _rows):
        raise RuntimeError("disk full")
    monkeypatch.setattr(reg, "insert_baselines", _boom)
    with pytest.raises(RuntimeError):
        _adopt(project, run_id)
    assert [s for r, s in _state(project)["runs"] if r != run_id] == ["running"]


def test_adopt_row_moves_after_check_update_guard_rolls_back(source, monkeypatch, capsys):
    """The UPDATE carries the eligibility test itself, so a row that stops qualifying
    between the check and the write is not swept in (the check is bypassed here)."""
    project, run_id, ids = source
    _one_invalid(project, run_id, ids)
    rows_before = _state(project)["rows"]
    monkeypatch.setattr(cli, "_adoption_refusals", lambda *_a: [])

    assert _adopt(project, run_id) == EXIT_FAILED
    assert "2 of 3 row(s) still qualified" in capsys.readouterr().err
    state = _state(project)
    assert state["rows"] == rows_before and state["baselines"] == []
    assert [s for r, s in state["runs"] if r != run_id] == ["error"]


# ── coverage: a partial run adopts, and its holes are named ──────────────────

def test_adopt_interrupted_run_on_larger_board_names_missing_exit_failed(source, monkeypatch,
                                                                         capsys):
    """Partial runs stay adoptable; the board type's [pcb.*] channels is the expected
    set (adopt has no request), so ch4 of a 4-channel type is named and fails the exit."""
    project, run_id, ids = source
    _sql(project, "UPDATE experiments SET status = 'interrupted' WHERE run_id = ?", run_id)
    _pcb_channels(monkeypatch, 4)

    assert _adopt(project, run_id) == EXIT_FAILED
    out = capsys.readouterr().out
    assert f"run {run_id}: status 'interrupted' (not done: the run may be partial)" in out
    assert "channels in run: 3 (ch1-3)" in out
    assert (f"NOT RECORDED: ch4 (expected by [pcb.SoftAE_EIS_4Stripe] channels = 4; "
            f"not in run {run_id})") in out
    assert "not recorded 1 (of 4 requested)" in out
    assert _state(project)["rows"] == [(mid, "board_open", "mux16") for mid in ids]
    capsys.readouterr()
    assert _cli("report", "--board", "B7", "--project", str(project)) == EXIT_OK
    assert "not recorded 1 (of 4 requested)" in capsys.readouterr().out


def test_adopt_board_type_without_channel_count_lists_present_says_unknown(source,
                                                                          monkeypatch,
                                                                          capsys):
    project, run_id, _ids = source
    _pcb_channels(monkeypatch, None)

    assert _adopt(project, run_id) == EXIT_OK
    out = capsys.readouterr().out
    assert "channels in run: 3 (ch1-3)" in out
    assert "expected set unknown ([pcb.SoftAE_EIS_4Stripe] declares no channel count)" in out
    assert "not recorded: unknown (requested set unknown)" in out
