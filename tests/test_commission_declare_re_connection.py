"""``softae-commission declare-re-connection``: correct the RE state of stored open blanks.

The 2026-12-01 opens were taken with RE jumpered to CE but stored ``'unverified'``, because
``run`` did not copy the jumper answer into ``re_connection`` before 2026-12-02. The command
is the audited correction: ``blank_open`` rows only, from ``unverified`` only, valid rows
only, all or nothing, a required reason, and a run row in the store as the durable record.

Every test runs against a temporary store; none opens the default project, writes the
operator's ``%TEMP%`` scripts or the repository's ``calibration/eis/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from softae.tools.commission import EXIT_FAILED, EXIT_OK, build_parser

#: Not ``mux16``: ``status`` reads ``calibration/eis/<fixture>.toml`` from the repository.
FIXTURE = "r19_probe"
REASON = "jumper fitted, operator 2026-12-02"
COMMAND = "declare-re-connection"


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


@pytest.fixture()
def saved(monkeypatch) -> list:
    """Capture the CalibrationSet ``derive`` would write to ``calibration/eis/``."""
    import softae.tools.commission as commission

    out: list = []
    monkeypatch.setattr(commission, "save_calibration",
                        lambda cal: out.append(cal) or Path("captured.toml"))
    return out


def _open_spectrum(channel: int):
    """A usable open: 1 nF with a 0.05 loss tangent (as the R19 tests use)."""
    from softae.analysis.eis_data import EISResult

    f = np.logspace(math.log10(200_000), math.log10(1.2), 45)
    omega_C = 2 * np.pi * f * 1e-9
    Z = 1.0 / (0.05 * omega_C + 1j * omega_C)
    return EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                     phase=np.degrees(np.angle(Z)), z_real=Z.real, z_imag_neg=-Z.imag)


class _Rows:
    """Rows written through the real ``record_measurement``, with real spectrum files."""

    def __init__(self, project: Path):
        from softae.core.data_store import DataStore

        self.project = project
        self.store = DataStore(project)
        self.run_id = self.store.start_run("commission_fixture", mode="commissioning")
        self._n = 0

    def add(self, channel: int, re: str = "unverified", *,
            role: str = "blank_open") -> int:
        eis = _open_spectrum(channel)
        self._n += 1
        dest = self.project / "eis" / f"{role}_ch{channel}_{self._n}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        eis.save(dest)
        eis.raw_file_path = str(dest)
        return self.store.record_measurement(
            self.run_id, eis, role=role, fixture_id=FIXTURE,
            electrode_mode="two", re_connection=re)

    def states(self) -> dict[int, str]:
        return {int(mid): str(state) for mid, state in self.store._conn.execute(
            "SELECT measurement_id, re_connection FROM measurements")}

    def runs(self) -> list[dict]:
        return [dict(r) for r in self.store._conn.execute(
            "SELECT run_id, workflow_name, workflow_mode, status, finished_at, "
            "annotation FROM experiments WHERE run_id != ? ORDER BY started_at",
            (self.run_id,))]


@pytest.fixture()
def rows(tmp_path):
    made = _Rows(tmp_path / "proj")
    try:
        yield made
    finally:
        made.store.close()


def _run(*argv: str) -> int:
    args = build_parser().parse_args(list(argv))
    return args.func(args)


def _declare(project: Path, ids: str, *extra: str,
             state: str = "tied_to_ce", reason: str | None = REASON) -> int:
    argv = [COMMAND, "--ids", ids, "--re-connection", state, "--project", str(project)]
    if reason is not None:
        argv += ["--reason", reason]
    return _run(*argv, *extra)


def _span(ids: list[int]) -> str:
    return f"{min(ids)}-{max(ids)}"


def _r19_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "R19:" in line]


# ── the argument surface ──────────────────────────────────────────────────────

def test_parser_declare_re_connection_states_exclude_unverified():
    """The control: before this change the subcommand did not exist."""
    from softae.analysis.eis.policy import RE_STATES

    p = build_parser()
    for state in RE_STATES:
        argv = [COMMAND, "--ids", "1", "--re-connection", state, "--reason", "x"]
        if state == "unverified":
            with pytest.raises(SystemExit):
                p.parse_args(argv)
        else:
            assert p.parse_args(argv).re_connection == state


@pytest.mark.parametrize("argv", [
    [COMMAND, "--ids", "1", "--re-connection", "tied_to_ce"],          # no reason
    [COMMAND, "--ids", "1", "--reason", "x"],                          # no state
    [COMMAND, "--re-connection", "tied_to_ce", "--reason", "x"],       # no ids
    [COMMAND, "--ids", "1", "--re-connection", "tied_to_ce", "--reason", "x",
     "--undo"],                                                        # no undo
])
def test_parser_declare_re_connection_incomplete_call_rejected(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_declare_blank_reason_refused_before_store(tmp_path, capsys):
    project = tmp_path / "never_opened"
    assert _declare(project, "1", reason="   ") == EXIT_FAILED
    assert not project.exists()
    assert "--reason" in capsys.readouterr().err


@pytest.mark.parametrize("ids_text", ["", " , ", "abc"])
def test_declare_unparseable_ids_refused_before_store(tmp_path, ids_text):
    project = tmp_path / "never_opened"
    assert _declare(project, ids_text) == EXIT_FAILED
    assert not project.exists()


# ── which store ───────────────────────────────────────────────────────────────

def _command_output(capsys, call) -> tuple[int, str, str]:
    """Exit code, stdout and stderr of *call*, with log events kept off stdout.

    Unconfigured structlog prints to stdout, so without the capture the first line
    would be ``data_store_opened`` rather than anything the command printed.
    """
    from structlog.testing import capture_logs

    capsys.readouterr()
    with capture_logs():
        code = call()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_declare_success_first_line_names_store(rows, capsys):
    mid = rows.add(1)
    code, out, _err = _command_output(capsys, lambda: _declare(rows.project, str(mid)))
    assert code == EXIT_OK
    assert out.splitlines()[0] == f"store: {rows.project.resolve()}"


def test_declare_refusal_first_line_names_store(rows, capsys):
    code, out, err = _command_output(capsys, lambda: _declare(rows.project, "999999"))
    assert code == EXIT_FAILED
    assert out.splitlines() == [f"store: {rows.project.resolve()}"]
    assert "Nothing was changed." in err


def test_declare_without_project_names_default_store(tmp_path, capsys):
    """No --project: the line names the [data] project_dir default the call acted on."""
    code, out, _err = _command_output(capsys, lambda: _run(
        COMMAND, "--ids", "999999", "--re-connection", "tied_to_ce", "--reason", REASON))
    assert code == EXIT_FAILED
    assert out.splitlines()[0] == f"store: {(tmp_path / 'default').resolve()}"


# ── the correction ────────────────────────────────────────────────────────────

def test_declare_unverified_opens_set_and_each_transition_printed(rows, capsys):
    ids = [rows.add(ch) for ch in (1, 2, 3)]

    assert _declare(rows.project, _span(ids)) == EXIT_OK

    states = rows.states()
    assert [states[mid] for mid in ids] == ["tied_to_ce"] * 3
    out = capsys.readouterr().out
    for mid, ch in zip(ids, (1, 2, 3), strict=True):
        line = next(x for x in out.splitlines() if f"#{mid} " in x)
        assert line.strip().startswith(f"#{mid} blank_open ch{ch} ")
        assert line.endswith(": unverified -> tied_to_ce")
    assert "3 row(s) declared tied_to_ce" in out


def test_declare_unnamed_rows_left_unverified(rows):
    """Only the named opens change: a short and an unnamed open keep 'unverified'."""
    short = rows.add(4, role="blank_short")
    unnamed = rows.add(5)
    named = rows.add(6)

    assert _declare(rows.project, str(named)) == EXIT_OK

    states = rows.states()
    assert (states[named], states[short], states[unnamed]) == (
        "tied_to_ce", "unverified", "unverified")


def test_declare_other_state_verbatim(rows):
    """The target is the operator's, not a forced tied_to_ce."""
    mid = rows.add(1)
    assert _declare(rows.project, str(mid), state="bridged_by_sample") == EXIT_OK
    assert rows.states()[mid] == "bridged_by_sample"


def test_declare_audit_run_durable_and_read_back(rows, tmp_path):
    """The record is a finished run whose annotation carries ids, states and reason.

    Read back through a second, fresh connection, so "durable" means committed to the
    file and not merely visible to the writer's own connection.
    """
    from softae.core.data_store import DataStore

    ids = [rows.add(ch) for ch in (1, 2, 3)]
    assert rows.runs() == []      # the control: no record before the call

    assert _declare(rows.project, _span(ids)) == EXIT_OK

    with DataStore(rows.project) as fresh:
        (run,) = [dict(r) for r in fresh._conn.execute(
            "SELECT workflow_name, workflow_mode, status, finished_at, annotation "
            "FROM experiments WHERE workflow_name = 'declare_re_connection'")]
    assert run["workflow_mode"] == "commissioning"
    assert run["status"] == "done" and run["finished_at"]
    note = run["annotation"]
    assert f"#{_span(ids)}" in note
    assert "unverified -> tied_to_ce" in note
    assert f"reason: {REASON}" in note
    assert "3 row(s)" in note


def test_declare_successful_call_logs_structured_event(rows):
    from structlog.testing import capture_logs

    ids = [rows.add(ch) for ch in (1, 2)]
    with capture_logs() as logs:
        assert _declare(rows.project, f"{ids[0]},{ids[1]}") == EXIT_OK

    (event,) = [e for e in logs if e["event"] == "commissioning_re_connection_declared"]
    assert event["measurement_ids"] == ids
    assert (event["from_state"], event["to_state"]) == ("unverified", "tied_to_ce")
    assert event["reason"] == REASON
    assert event["run_id"]


def test_declare_successful_call_saves_no_calibration(rows, saved):
    """The correction must not trigger a re-derive: no calibration is built or saved."""
    mid = rows.add(1)
    assert _declare(rows.project, str(mid)) == EXIT_OK
    assert saved == []


# ── all or nothing ────────────────────────────────────────────────────────────

def _offender(rows: _Rows, kind: str) -> tuple[str, str]:
    """An id the command must refuse, and the text its refusal must carry."""
    if kind == "missing":
        return "999999", "#999999: no such measurement"
    if kind == "other_role":
        mid = rows.add(7, role="blank_short")
        return str(mid), f"#{mid}: role 'blank_short', not blank_open"
    if kind == "other_state":
        mid = rows.add(7, "open_by_geometry")
        return str(mid), f"#{mid}: re_connection is 'open_by_geometry', not 'unverified'"
    mid = rows.add(7)
    rows.store.set_measurement_invalid(mid, "jumper not seated")
    return str(mid), f"#{mid}: marked invalid ('jumper not seated')"


@pytest.mark.parametrize("kind", ["missing", "other_role", "other_state", "invalid"])
def test_declare_offending_id_in_batch_refused_nothing_written(rows, capsys, kind):
    good = rows.add(1)
    bad, why = _offender(rows, kind)
    before = rows.states()

    assert _declare(rows.project, f"{good},{bad}") == EXIT_FAILED

    # All or nothing: the acceptable open listed FIRST is not changed either, and no
    # audit run is recorded for a declaration that did not happen.
    assert rows.states() == before
    assert rows.runs() == []
    err = capsys.readouterr().err
    assert why in err
    assert "Nothing was changed." in err


def test_declare_every_offending_id_listed(rows, capsys):
    good = rows.add(1)
    named = [_offender(rows, kind) for kind in ("missing", "other_role", "invalid")]

    ids = ",".join([str(good), *(mid for mid, _why in named)])
    assert _declare(rows.project, ids) == EXIT_FAILED

    err = capsys.readouterr().err
    for _mid, why in named:
        assert why in err
    assert f"#{good}:" not in err


def test_declare_row_changed_after_check_rolls_back(rows, monkeypatch, capsys):
    """Between the check and the write a row stops qualifying: nothing commits.

    The WHERE clause repeats every condition the check applied, so a row another writer
    (the GUI shares this store) changed in between is not swept in by a stale check.
    """
    # The caller, `_cmd_declare_re_connection`, lives in `commission_records`, so the
    # patch goes where it looks the name up; the hub's re-export would not reach it.
    import softae.tools.commission_records as records

    ids = [rows.add(ch) for ch in (1, 2)]
    real = records._re_declaration_targets

    def _check_then_change(store, mids):
        out = real(store, mids)
        store._conn.execute(
            "UPDATE measurements SET invalid_reason = 'meanwhile' "
            "WHERE measurement_id = ?", (ids[1],))
        store._conn.commit()
        return out

    monkeypatch.setattr(records, "_re_declaration_targets", _check_then_change)

    assert _declare(rows.project, f"{ids[0]},{ids[1]}") == EXIT_FAILED

    assert [rows.states()[m] for m in ids] == ["unverified", "unverified"]
    (run,) = rows.runs()
    assert run["status"] == "error"
    assert "Nothing was changed." in capsys.readouterr().err


def test_declare_finish_run_fails_rows_roll_back(rows, monkeypatch):
    """The row update and the run's 'done' are one transaction: one fails, neither lands."""
    from softae.core.data_store import DataStore

    ids = [rows.add(ch) for ch in (1, 2)]
    real = DataStore.finish_run

    def _fail_done(self, run_id, status="done", **kw):
        if status == "done":
            raise RuntimeError("disk full")
        return real(self, run_id, status, **kw)

    monkeypatch.setattr(DataStore, "finish_run", _fail_done)

    with pytest.raises(RuntimeError, match="disk full"):
        _declare(rows.project, f"{ids[0]},{ids[1]}")

    assert [rows.states()[m] for m in ids] == ["unverified", "unverified"]
    (run,) = rows.runs()
    assert run["status"] == "error"


# ── status and derive stop naming corrected opens ─────────────────────────────

def test_declare_clears_status_and_derive_r19_warning(rows, saved, capsys):
    from softae.tools.commission import _open_re_in_use

    ids = [rows.add(ch) for ch in (1, 2, 3)]
    # Positive control: before the declaration both surfaces name the three opens.
    assert _run("status", "--fixture", FIXTURE, "--project", str(rows.project)) \
        == EXIT_OK
    (line,) = _r19_lines(capsys.readouterr().out)
    assert "3 open blank(s) in use not recorded" in line
    assert _run("derive", "--fixture", FIXTURE, "--project", str(rows.project)) \
        == EXIT_OK
    assert len(_r19_lines(capsys.readouterr().out)) == 1

    assert _declare(rows.project, _span(ids)) == EXIT_OK
    capsys.readouterr()

    in_use, superseded = _open_re_in_use(rows.store, FIXTURE)
    assert {ch: state for ch, (_m, state, _e) in in_use.items()} == {
        1: "tied_to_ce", 2: "tied_to_ce", 3: "tied_to_ce"}
    assert superseded == 0
    assert _run("status", "--fixture", FIXTURE, "--project", str(rows.project)) \
        == EXIT_OK
    assert _r19_lines(capsys.readouterr().out) == [
        "R19: every open blank in use is recorded tied_to_ce."]
    assert _run("derive", "--fixture", FIXTURE, "--project", str(rows.project)) \
        == EXIT_OK
    assert _r19_lines(capsys.readouterr().out) == []
