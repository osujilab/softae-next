"""``softae-run-summary`` exit codes and write semantics (spec §4, §6, §7)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from softae.core import run_summary as rs
from softae.tools import run_summary as cli
from tests.support import run_summary_reference as ref


@pytest.fixture
def root(tmp_path) -> Path:
    return ref.build_reference_project(tmp_path / "proj")


def _run_dir(root: Path) -> Path:
    return root / "runs" / ref.RUN_ID


def _main(root: Path, *extra: str, run_id: str = ref.RUN_ID) -> int:
    return cli.main([run_id, "--project", str(root), *extra])


def _summary_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.startswith("run_summary"))


def test_run_summary_cli_unknown_run_exits_usage(root, capsys):
    assert _main(root, run_id="20990101T000000Z_nope") == cli.EXIT_USAGE
    assert "Unknown run" in capsys.readouterr().err


def test_run_summary_cli_missing_project_exits_usage():
    with pytest.raises(SystemExit) as exc:
        cli.main([ref.RUN_ID])
    assert exc.value.code == cli.EXIT_USAGE


def test_run_summary_cli_writes_pair_into_run_dir_by_default(root, capsys):
    assert _main(root) == cli.EXIT_OK
    assert _summary_files(_run_dir(root)) == [rs.CSV_NAME, rs.MD_NAME]
    md = (_run_dir(root) / rs.MD_NAME).read_text(encoding="utf-8")
    assert md.rstrip().endswith("(regenerated)")
    assert "wrote" in capsys.readouterr().out


def test_run_summary_cli_existing_summary_exits_refused_names_files(root, capsys):
    (_run_dir(root) / rs.MD_NAME).write_text("by hand", encoding="utf-8")
    assert _main(root) == cli.EXIT_DECLINED
    assert rs.MD_NAME in capsys.readouterr().err
    assert _summary_files(_run_dir(root)) == [rs.MD_NAME]
    assert (_run_dir(root) / rs.MD_NAME).read_text(encoding="utf-8") == "by hand"


def test_run_summary_cli_pre_inception_run_exits_refused_writes_nothing(tmp_path, capsys):
    root = ref.build_reference_project(tmp_path / "p",
                                       doe_rows=[(*r[:4], None) for r in ref.DOE_ROWS])
    assert _main(root) == cli.EXIT_DECLINED
    assert "predates per-well observation records" in capsys.readouterr().err
    assert _summary_files(_run_dir(root)) == []


def test_run_summary_cli_out_dir_writes_there_not_in_run_dir(root, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert _main(root, "--out", str(out)) == cli.EXIT_OK
    assert _summary_files(out) == [rs.CSV_NAME, rs.MD_NAME]
    assert _summary_files(_run_dir(root)) == []


def test_run_summary_cli_store_opened_read_only(root, tmp_path):
    db = root / "db" / "softae.db"
    before = (hashlib.sha256(db.read_bytes()).hexdigest(), db.stat().st_mtime_ns)
    out = tmp_path / "out"
    out.mkdir()
    assert _main(root, "--out", str(out)) == cli.EXIT_OK
    assert (hashlib.sha256(db.read_bytes()).hexdigest(), db.stat().st_mtime_ns) == before


def test_run_summary_cli_running_run_refused_without_stdout(root, capsys):
    conn = sqlite3.connect(root / "db" / "softae.db")
    conn.execute("UPDATE experiments SET finished_at = NULL, status = 'running'")
    conn.commit()
    conn.close()
    assert _main(root) == cli.EXIT_DECLINED
    assert "has not finished" in capsys.readouterr().err
    assert _summary_files(_run_dir(root)) == []
    assert _main(root, "--stdout") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "status running · not finished" in out and ref.EXPECTED_CONDITIONS in out


def test_run_summary_cli_non_sigma_run_exits_refused_accurate_message(tmp_path, capsys):
    root = ref.build_reference_project(tmp_path / "p",
                                       doe_rows=[(*r[:4], None) for r in ref.DOE_ROWS])
    ref.set_objective(root, "mean_abs_z")
    assert _main(root) == cli.EXIT_DECLINED == 3
    err = capsys.readouterr().err
    assert "run objective is mean_abs_z, not conductivity" in err
    assert "predates" not in err
    assert _summary_files(_run_dir(root)) == []


def test_run_summary_cli_malformed_parameters_json_exits_read_failure(tmp_path, capsys):
    rows = [(*ref.DOE_ROWS[0][:3], "{not json", ref.DOE_ROWS[0][4]), *ref.DOE_ROWS[1:]]
    root = ref.build_reference_project(tmp_path / "p", doe_rows=rows)
    assert _main(root) == cli.EXIT_FAILED
    assert "Read failure: doe_parameters 864: parameters_json" in capsys.readouterr().err


def test_run_summary_cli_unreadable_cast_record_exits_read_failure(root, capsys):
    adoption = {**ref.ADOPTION_JSON, "wells": [{**ref.ADOPTION_JSON["wells"][0],
                                                "channel": "one"}]}
    (_run_dir(root) / "adoption.json").write_text(json.dumps(adoption), encoding="utf-8")
    assert _main(root) == cli.EXIT_FAILED
    assert "Read failure: adoption.json wells[0]: channel" in capsys.readouterr().err


def test_run_summary_cli_stale_tmp_exits_refused_names_file(root, capsys):
    stale = _run_dir(root) / (rs.MD_NAME + ".tmp")
    stale.write_text("crash leftover", encoding="utf-8")
    assert _main(root) == cli.EXIT_DECLINED
    err = capsys.readouterr().err
    assert "stale temporary file" in err and str(stale) in err
    assert stale.read_text(encoding="utf-8") == "crash leftover"
    assert _summary_files(_run_dir(root)) == [stale.name]
