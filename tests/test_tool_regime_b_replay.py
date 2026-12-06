"""``softae.tools.regime_b_replay``: the read-only before/after shadow table.

A temp project with the real schema (a temp ``DataStore``, never the real one), two
synthetic two-feature spectra on disk, and one ``cell_capacitance`` row through eis-acq's
own ``record_cell_capacitance``. Each spectrum runs through the real gated engine twice.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import re
import sqlite3
from pathlib import Path

import pytest

from softae.analysis.eis import regime_b as rb
from softae.tools import regime_b_replay as tool
from tests import eis_two_feature_synthetic as tf
from tests.project_guard import EMPTY_VALUES, exit_code, install_store_guard

RUN = "20260101T000000Z_replay"
BOARD = 7


def _engine_config(monkeypatch, engine: str) -> None:
    """``[eis] engine`` as the tool will read it (it never names one itself, [a23])."""
    from softae.analysis.eis import engine as engine_mod

    real = engine_mod.eis_settings
    monkeypatch.setattr(engine_mod, "eis_settings",
                        lambda: dataclasses.replace(real(), engine=engine))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Channel 3 (group 1-8, a store row) and channel 12 (no row): one film arc each."""
    from softae.analysis.eis_data import EISResult
    from softae.config import loader
    from softae.core.data_store import DataStore

    monkeypatch.setattr(loader, "data_db_filename", lambda: "softae.db")
    _engine_config(monkeypatch, "gated")
    store = DataStore(tmp_path)
    store.record_cell_capacitance(board_id=BOARD, group=(1, 8), c_cell_F=tf.C_CELL,
                                  spread=0.0, method="test", source_measurement_ids=[1],
                                  accepted_by="T")
    store.close()
    conn = sqlite3.connect(tmp_path / "db" / "softae.db")
    conn.execute("INSERT INTO experiments (run_id, started_at, workflow_name) "
                 "VALUES (?, '2026-01-01T00:00:00', 't')", (RUN,))
    for ch, seed in ((3, 1), (12, 2)):
        f, Z = tf.spectrum(tf.TwoFeature(), seed=seed)
        rel = f"runs/{RUN}/eis/ch{ch}.txt"
        EISResult.from_arrays(ch, f, Z.real, -Z.imag).save(tmp_path / rel)
        conn.execute("INSERT INTO measurements (run_id, channel, timestamp, eis_file_path) "
                     "VALUES (?, ?, '2026-01-01T01:00:00', ?)", (RUN, ch, rel))
        conn.execute("INSERT INTO electrode_occupancy (board_id, electrode, run_id, cast_at) "
                     "VALUES (?, ?, ?, '2026-01-01T00:30:00+00:00')", (BOARD, ch, RUN))
    conn.commit()
    conn.close()
    return tmp_path


#: SQLite's own WAL-mode side files. Closing the last connection may delete an EMPTY
#: ``-wal`` / ``-shm`` pair; that is housekeeping, not a write — so they are left out of
#: the digest, and :func:`_no_pending_wal` checks no data is sitting in a WAL instead.
_SQLITE_AUX = ("-wal", "-shm")


def _tree_digest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.endswith(_SQLITE_AUX)}


def _no_pending_wal(root: Path) -> bool:
    return all(p.stat().st_size == 0 for p in root.rglob("*-wal"))


def _row(out: str, ch: int) -> str:
    return next(line for line in out.splitlines()
                if re.match(rf"^[* ]\s+\d+\s+{ch}\s", line))


def test_regime_b_replay_store_c_cell_moves_row_and_never_writes(project, capsys):
    before = _tree_digest(project)
    code = tool.main(["--run", RUN, "--project", str(project), "--thickness-um", "150"])
    out = capsys.readouterr().out
    assert code == tool.EXIT_OK
    assert _tree_digest(project) == before                  # not one byte, not one file
    assert _no_pending_wal(project)
    ch3, ch12 = _row(out, 3), _row(out, 12)
    # ch3: the board (from electrode_occupancy) has a group row, so the route is live.
    assert ch3.startswith("*") and "store #1" in ch3
    assert "regime_b_film_arc" in ch3 and rb.RESOLVED_IN_BAND in ch3 and "film_arc" in ch3
    # ch12: no row covers it — unmeasured, never a default; nothing moves.
    assert ch12.startswith(" ") and "unmeasured" in ch12 and rb.C_CELL_UNMEASURED in ch12
    assert "2 spectra, 1 moved. Nothing was written." in out


def test_regime_b_replay_override_beats_store_and_channel_beats_group(project, capsys):
    code = tool.main(["--run", RUN, "--project", str(project), "--thickness-um", "150",
                      "--channels", "12", "--c-cell", "9-16=1e-12", "--c-cell", "12=2.5e-10"])
    out = capsys.readouterr().out
    assert code == tool.EXIT_OK
    ch12 = _row(out, 12)
    assert "override" in ch12 and "2.5e-10" in ch12 and "regime_b_film_arc" in ch12
    assert "1 spectra, 1 moved" in out


def test_regime_b_replay_legacy_engine_config_says_nothing_can_move(project, monkeypatch,
                                                                    capsys):
    """The tool leaves the engine to config; on legacy it says why no row moves."""
    _engine_config(monkeypatch, "legacy")
    assert tool.main(["--run", RUN, "--project", str(project), "--thickness-um", "150",
                      "--channels", "3"]) == tool.EXIT_OK
    out = capsys.readouterr().out
    assert "1 spectra, 0 moved" in out and "engine is not 'gated'" in out


def test_regime_b_replay_store_without_table_notes_and_reads_unmeasured(tmp_path):
    """An older store (no ``cell_capacitance`` table, like the rig's today) is a note,
    not a crash — and its C_cell is *unmeasured*, never a default."""
    db = tmp_path / "old.db"
    sqlite3.connect(db).close()
    conn = tool.connect_ro(db)
    try:
        rows, note = tool.store_c_cell_rows(conn, BOARD)
    finally:
        conn.close()
    assert rows == [] and "no cell_capacitance table" in note
    assert tool.resolve_c_cell(3, [], rows) == tool.CCell(None, "unmeasured")


def test_regime_b_replay_connection_refuses_writes(project):
    """The positive control for "never writes": the tool's own connection cannot."""
    conn = tool.connect_ro(project / "db" / "softae.db")
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM cell_capacitance")
    finally:
        conn.close()


def test_regime_b_replay_board_from_occupancy_only_when_unique(project):
    conn = tool.connect_ro(project / "db" / "softae.db")
    try:
        assert tool.board_for_runs(conn, [RUN]) == BOARD
        assert tool.board_for_runs(conn, ["no_such_run"]) is None
        assert tool.board_for_runs(conn, []) is None
    finally:
        conn.close()


@pytest.mark.parametrize("text, parsed", [("1-8=2.66e-10", ((1, 8), 2.66e-10)),
                                          ("19=3e-10", ((19, 19), 3e-10))])
def test_regime_b_replay_parse_c_cell_group_and_channel(text, parsed):
    assert tool.parse_c_cell(text) == parsed


@pytest.mark.parametrize("text", ["1-8", "x=1e-10", "1-8=-1", "8-1=1e-10", "1-8=nan"])
def test_regime_b_replay_parse_c_cell_refuses_malformed(text):
    with pytest.raises(argparse.ArgumentTypeError):
        tool.parse_c_cell(text)


def test_regime_b_replay_nothing_selected_fails(capsys):
    assert tool.main([]) == tool.EXIT_FAILED
    assert "Nothing selected" in capsys.readouterr().err


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_regime_b_replay_project_empty_refused_before_read(tmp_path, monkeypatch, capsys,
                                                           value):
    """Before the shared rule ``""`` read the production store and ``" "`` connected to
    ``" /db/..."``. Both are refused before the read-only connect."""
    def _never(*_a, **_k):
        raise AssertionError("reached past the --project check")
    monkeypatch.setattr(tool, "connect_ro", _never)
    default, paths = install_store_guard(monkeypatch, tmp_path)
    code = exit_code(tool.main, ["--run", RUN, "--project", value])
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert code == tool.EXIT_FAILED
    assert len(lines) == 1 and "--project" in lines[0], lines
    assert paths == [] and not default.exists() and not (tmp_path / "db").exists()


# ── --wide (regime_b_keep_legacy_spec.md §4) ─────────────────────────────────────────

WIDE_HEAD = ("C_f/C_cell", "n_f", "pair", "ceil", "f*", "tanδ*", "floor", "ε", "after/ceil")


def test_replay_render_wide_prints_c_ratio_n_f_pair_and_ceiling_columns(project, capsys):
    args = ["--run", RUN, "--project", str(project), "--thickness-um", "150",
            "--channels", "3"]
    assert tool.main(args) == tool.EXIT_OK
    narrow = capsys.readouterr().out
    assert tool.main(args + ["--wide"]) == tool.EXIT_OK
    wide = capsys.readouterr().out
    head = next(line for line in wide.splitlines() if "before: mode" in line)
    assert all(h in head for h in WIDE_HEAD)
    assert not any(h in narrow for h in ("C_f/C_cell", "after/ceil"))   # default unchanged
    row_n, row_w = _row(narrow, 3), _row(wide, 3)
    assert row_w.startswith(row_n)                                     # appended, not moved
    cells = row_w[len(row_n):].split("|")[-1].split()
    assert len(cells) == len(WIDE_HEAD)
    c_ratio, n_f, pair = (float(c) for c in cells[:3])      # the B route fitted ch3
    assert 0.5 < c_ratio < 2.0 and 0.5 < n_f <= 1.0 and pair >= 1.0


def _sigma(**kw):
    from softae.analysis.eis.report import SigmaReport

    return SigmaReport(**kw)


def test_replay_tand_at_numerator_read_from_before_report_phase():
    import math
    from types import SimpleNamespace

    est = SimpleNamespace(c_ratio=1.2, pair_ratio=1.1, fit=SimpleNamespace(n_f=0.93))
    before = SimpleNamespace(
        sigma=_sigma(mode="bound", upper_bound=1e-6, upper_bound_f_hz=100.0,
                     upper_bound_basis="loss_at_numerator", numerator_phase_deg=-80.0,
                     phase_headroom=2.0),
        envelope=SimpleNamespace(eps_rad=0.107))
    after = SimpleNamespace(sigma=_sigma(mode="value", value=1e-5,
                                         regime_b_estimates=est), envelope=None)
    w = tool.wide_columns(before, after)
    tand = 1.0 / math.tan(math.radians(80.0))
    assert w.tand_star == pytest.approx(tand)
    assert w.floor == pytest.approx(tand / 2.0)
    assert (w.ceil, w.f_star) == (1e-6, 100.0)
    assert w.after_over_ceil == pytest.approx(1.0)
    assert (w.c_ratio, w.n_f, w.pair) == (1.2, 0.93, 1.1)
    # A ceiling on another basis is not the decision's: no ceil, no ratio, no ε.
    other = SimpleNamespace(sigma=dataclasses.replace(before.sigma,
                                                      upper_bound_basis="regime_a_passive"),
                            envelope=before.envelope)
    w2 = tool.wide_columns(other, SimpleNamespace(sigma=_sigma(), envelope=None))
    assert all(math.isnan(x) for x in (w2.ceil, w2.f_star, w2.after_over_ceil, w2.c_ratio,
                                       w2.n_f, w2.pair, w2.eps))


def test_wide_columns_eps_is_the_floor_the_ceiling_used():
    """``eps`` is ``atan(floor)`` — the label's floor, which the ceiling now multiplies.

    The envelope's headline ``eps_rad`` is set deliberately far from it (0.107 rad, the
    old 6.12° headline, against a floor here of ~0.088 rad), so reading the envelope
    goes red rather than agreeing by coincidence.
    """
    import math
    from types import SimpleNamespace

    before = SimpleNamespace(
        sigma=_sigma(mode="bound", upper_bound=1e-6, upper_bound_f_hz=100.0,
                     upper_bound_basis="loss_at_numerator", numerator_phase_deg=-80.0,
                     phase_headroom=2.0),
        envelope=SimpleNamespace(eps_rad=0.107))
    w = tool.wide_columns(before, SimpleNamespace(sigma=_sigma(), envelope=None))

    assert w.eps == pytest.approx(math.atan(w.floor), rel=1e-12)
    assert abs(w.eps - before.envelope.eps_rad) > 0.01
