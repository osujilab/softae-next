"""A bad ``--channels`` / ``--ids`` spec is refused on one stderr line, never a traceback.

Every command-line tool reads channel and measurement-id lists through the shared
``softae.core.channel_spec.parse_channel_spec``. Before that, three private copies
turned a reversed range into nothing (``"1,8-5"`` measured channel 1 alone and said
nothing) and a typo into a Python traceback. These tests drive each tool through its
own entry point and assert what the operator sees: the exit code, a stderr line naming
the option, the text and the reason, and that nothing past the parse ran.

Channels are bounded by the 32-channel board; measurement ids are not (``1931-1932``
is a normal id range), so each id test carries a positive control showing a large id
range gets *past* the parse.
"""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from softae.tools import board_baseline, c_cell, commission, regime_b_replay, thickness

# (spec, a fragment of the reason the operator must be told)
BAD_CHANNELS = [
    ("1,8-5", "reversed"),
    ("8-5", "reversed"),
    ("1-x", "invalid"),
    ("0", "out of range"),
    ("33", "out of range"),
]
BAD_IDS = [
    ("1,8-5", "reversed"),
    ("1935-1931", "reversed"),
    ("4583,x", "invalid"),
    ("0", "out of range"),
]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path) -> None:
    """No store but the temp one, no prompt answered, no instrument opened."""
    import tempfile

    import softae.drivers.factory as factory
    from softae.config import loader

    scripts = tmp_path / "mscr"
    scripts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scripts))
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))

    def _never(*_a, **_kw):
        raise AssertionError("got past the parse: the instruments were opened")

    def _no_prompt(*_a, **_kw):
        raise AssertionError("got past the parse: the operator was prompted")

    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr(builtins, "input", _no_prompt)


@pytest.fixture()
def project(tmp_path) -> Path:
    return tmp_path / "proj"


def _assert_refusal(err: str, option: str, spec: str, reason: str) -> None:
    """One line naming option, text and reason; no traceback."""
    assert "Traceback" not in err
    lines = [ln for ln in err.splitlines() if option in ln]
    assert len(lines) == 1, err
    assert repr(spec) in lines[0], err
    assert reason in lines[0], err


# ── commission run ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("spec, reason", BAD_CHANNELS)
def test_commission_run_malformed_channels_exit_failed_no_traceback(
        spec, reason, project, capsys):
    code = commission.main(["run", "blank_short", "--channels", spec, "--mock",
                            "--project", str(project)])
    assert code == commission.EXIT_FAILED
    out, err = capsys.readouterr()
    _assert_refusal(err, "--channels", spec, reason)
    assert "Commissioning:" not in out          # the run plan was never printed
    assert not (project / "db").exists()


# ── commission derive ────────────────────────────────────────────────────────

@pytest.mark.parametrize("spec, reason", BAD_IDS)
def test_commission_derive_declare_ids_malformed_exit_failed(spec, reason, project,
                                                              capsys):
    code = commission.main(["derive", "--declare-electrode-mode", "two",
                            "--declare-ids", spec, "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--declare-ids", spec, reason)
    assert not (project / "db").exists()


@pytest.mark.parametrize("spec, reason", BAD_CHANNELS)
def test_commission_derive_malformed_channels_refused_before_store(spec, reason,
                                                                   project, capsys):
    code = commission.main(["derive", "--channels", spec, "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--channels", spec, reason)
    assert not (project / "db").exists()


@pytest.mark.parametrize("spec", ["", "   "])
@pytest.mark.parametrize("option, extra", [
    ("--declare-ids", ["--declare-electrode-mode", "two"]),
    ("--declare-ids", []),
    ("--channels", []),
])
def test_commission_derive_explicit_empty_list_refused_before_store(
        option, extra, spec, project, capsys):
    # Truthiness read an explicit "" as "option not given"; the store then opened.
    code = commission.main(["derive", *extra, option, spec, "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, option, spec, "empty")
    assert not (project / "db").exists()


def test_commission_derive_declare_ids_above_32_reach_the_store(project, capsys):
    # Positive control: ids are not channels, so 1931 is not "out of range".
    code = commission.main(["derive", "--declare-electrode-mode", "two",
                            "--declare-ids", "1931-1932", "--project", str(project)])
    err = capsys.readouterr().err
    assert code == commission.EXIT_FAILED
    assert "No commissioning spectra found" in err
    assert "out of range" not in err


# ── commission invalidate / declare-re-connection ────────────────────────────

@pytest.mark.parametrize("spec, reason", BAD_IDS)
def test_commission_invalidate_malformed_ids_names_reason(spec, reason, project,
                                                         capsys):
    code = commission.main(["invalidate", "--ids", spec, "--reason", "open",
                            "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--ids", spec, reason)
    assert not (project / "db").exists()


@pytest.mark.parametrize("spec, reason", BAD_IDS)
def test_commission_declare_re_connection_malformed_ids_names_reason(
        spec, reason, project, capsys):
    code = commission.main(["declare-re-connection", "--ids", spec,
                            "--re-connection", "tied_to_ce", "--reason", "jumpered",
                            "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--ids", spec, reason)
    assert not (project / "db").exists()


@pytest.mark.parametrize("sub, extra", [
    ("invalidate", ["--reason", "open"]),
    ("declare-re-connection", ["--re-connection", "tied_to_ce", "--reason", "jumpered"]),
])
def test_commission_ids_above_32_reach_the_store(sub, extra, project, capsys):
    # Positive control: the id range parses, and the store answers about the ids.
    code = commission.main([sub, "--ids", "1931-1932", *extra, "--project", str(project)])
    err = capsys.readouterr().err
    assert code == commission.EXIT_FAILED
    assert "#1931: no such measurement" in err
    assert "#1932: no such measurement" in err


@pytest.mark.parametrize("sub, extra", [
    ("invalidate", ["--reason", "open"]),
    ("declare-re-connection", ["--re-connection", "tied_to_ce", "--reason", "jumpered"]),
])
def test_commission_ids_above_sqlite_integer_range_refused_one_line(sub, extra, project,
                                                                    capsys):
    """F4: an id past 2**63 - 1 passed the parser and died in sqlite3 as OverflowError."""
    spec = "99999999999999999999"
    code = commission.main([sub, "--ids", spec, *extra, "--project", str(project)])
    assert code == commission.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--ids", spec, "2**63 - 1")
    assert not (project / "db").exists()


# ── board baseline run ───────────────────────────────────────────────────────

@pytest.mark.parametrize("spec, reason", BAD_CHANNELS)
def test_board_baseline_run_malformed_channels_exit_failed(spec, reason, project,
                                                           capsys):
    code = board_baseline.main(["run", "--board", "B7", "--channels", spec, "--mock",
                                "--yes", "--electrode-mode", "two",
                                "--project", str(project)])
    assert code == board_baseline.EXIT_FAILED
    _assert_refusal(capsys.readouterr().err, "--channels", spec, reason)
    assert not (project / "db").exists()


# ── thickness plan ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("spec, reason", BAD_CHANNELS)
def test_thickness_plan_malformed_channels_exit_failed(spec, reason, project, capsys):
    code = thickness.main(["plan", "--levels", "100,150,200,250", "--channels", spec,
                           "--project", str(project)])
    assert code == thickness.EXIT_FAILED
    out, err = capsys.readouterr()
    _assert_refusal(err, "--channels", spec, reason)
    assert "Cast list" not in out
    assert not (project / "db").exists()


def test_thickness_plan_channel_syntax_matches_shared_parser(monkeypatch, project):
    from softae.core.thickness_series import ThicknessPlanError

    seen: list[list[int]] = []

    def _capture(levels, channels, **_kw):
        seen.append(list(channels))
        raise ThicknessPlanError("stop here")

    monkeypatch.setattr(thickness, "plan_series", _capture)
    for spec in ("1, 3-6", "5,5,5", "10,2,3-5"):
        assert thickness.main(["plan", "--levels", "100,200", "--channels", spec,
                               "--project", str(project)]) == thickness.EXIT_FAILED
    assert seen == [[1, 3, 4, 5, 6], [5], [10, 2, 3, 4, 5]]


# ── c_cell / regime_b_replay (argparse type=) ────────────────────────────────

@pytest.mark.parametrize("tool", [c_cell, regime_b_replay], ids=["c_cell", "replay"])
@pytest.mark.parametrize("spec, reason", BAD_CHANNELS)
def test_channel_filter_malformed_channels_argparse_error(tool, spec, reason, capsys):
    argv = ["--channels", spec, "--run", "R"]
    if tool is c_cell:
        argv = ["--board", "5", *argv]
    with pytest.raises(SystemExit) as exc:
        tool.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "argument --channels" in err
    assert repr(spec) in err and reason in err


def test_c_cell_channels_duplicates_collapse_in_entry_order():
    args = c_cell.build_parser().parse_args(["--board", "5", "--channels", "3,3,1-3"])
    assert args.channels == [3, 1, 2]
