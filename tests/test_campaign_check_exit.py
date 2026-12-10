"""``softae-campaign check`` exits 3 on a Final-Check BLOCK (operator ruling 2026-12-09).

A block is the one finding ``run`` refuses whatever is answered, so a ``check``
returning 0 on it told a script the launch was clear when ``run`` was certain to
say no. The page itself is unchanged: everything ``check`` printed before still
prints, and one stderr line names the block so the non-zero exit is not silent.
Warnings — the unchecked board without ``--project`` among them — leave it at 0.
"""

from __future__ import annotations

import pytest

from softae.core import campaign_resume, final_check
from softae.core.data_store import DataStore
from softae.core.final_check import BLOCK, OK, WARN, FinalCheck, Finding, Section
from softae.tools import campaign as cli
from tests.test_campaign_cli import DEMO, _write

#: The stderr line's fixed part; the count after it is asserted separately.
BLOCKED_LINE = "check: BLOCKED"


def _spy_digest(monkeypatch) -> list:
    """Record the digest `check` builds, so each test can assert its premise."""
    real = final_check.build_final_check
    seen: list = []

    def _spy(*args, **kwargs):
        digest = real(*args, **kwargs)
        seen.append(digest)
        return digest

    monkeypatch.setattr(final_check, "build_final_check", _spy)
    return seen


def _never_ask(monkeypatch) -> None:
    """`check` launches nothing, so it asks nothing — on a block least of all."""
    def _never(*_a, **_k):
        raise AssertionError("`check` runs nothing, so it asks nothing")

    monkeypatch.setattr(final_check, "confirm_final_check", _never)
    monkeypatch.setattr("builtins.input", _never)


def _cast(project, *electrodes) -> None:
    """Record *electrodes* as cast on the project's current board."""
    store = DataStore(project)
    try:
        for electrode in electrodes:
            store.record_electrode_cast(store.current_board_id(), electrode)
    finally:
        store.close()


def _check(tmp_path, *extra):
    return cli.main(["check", str(_write(tmp_path, DEMO)), *extra])


def _board(digest) -> Section:
    return next(s for s in digest.sections if s.title == "Board")


# ── A real block: the spec's channels land on wells already cast ─────────────

def test_campaign_check_board_overlap_block_exits_declined_with_page_printed(
        tmp_path, capsys, monkeypatch):
    project = tmp_path / "proj"
    _cast(project, 21)          # DEMO targets 21 and 22 and has no allocator
    seen = _spy_digest(monkeypatch)
    _never_ask(monkeypatch)

    rc = _check(tmp_path, "--project", str(project))
    captured = capsys.readouterr()

    # Premise: the digest holds a block, and it is the board overlap.
    assert len(seen) == 1
    digest = seen[0]
    assert digest.has_block
    assert [f.severity for f in _board(digest).findings] == [BLOCK]
    assert "already cast" in _board(digest).findings[0].text

    assert rc == cli.EXIT_DECLINED
    # The whole page still printed, its own last line included.
    assert "FINAL CHECK — cli_test" in captured.out
    assert "Campaign 'cli_test'" in captured.out
    assert "EIS calibration [advisory]" in captured.out
    assert (f"{digest.n_block} blocking, {digest.n_warn} warning(s). "
            "Resolve the blocking item(s) before launching.") in captured.out
    # The page is stdout; the block's one line is stderr, never stdout.
    assert BLOCKED_LINE not in captured.out
    assert f"{BLOCKED_LINE} — {digest.n_block} BLOCK finding(s)" in captured.err


def test_campaign_check_block_with_checkpoint_still_prints_resume_then_exits_declined(
        tmp_path, capsys, monkeypatch):
    """The resume description is printed before the exit, not lost to it."""
    project = tmp_path / "proj"
    _cast(project, 21)
    plan = object()
    monkeypatch.setattr(campaign_resume, "load_resume_plan",
                        lambda store, spec, *, strict: plan)
    monkeypatch.setattr(campaign_resume, "describe_resume",
                        lambda p: "RESUME-DESCRIPTION" if p is plan else "wrong plan")
    seen = _spy_digest(monkeypatch)

    rc = _check(tmp_path, "--project", str(project))
    captured = capsys.readouterr()

    assert seen and seen[0].has_block                       # premise
    assert rc == cli.EXIT_DECLINED
    assert "A checkpoint exists for this campaign:" in captured.out
    assert "RESUME-DESCRIPTION" in captured.out
    assert BLOCKED_LINE in captured.err


# ── No block: 0, and no stderr line ──────────────────────────────────────────

def test_campaign_check_warn_only_exits_ok(tmp_path, capsys, monkeypatch):
    seen = _spy_digest(monkeypatch)

    rc = _check(tmp_path, "--project", str(tmp_path / "proj"))
    captured = capsys.readouterr()

    # Premise: warnings present (DEMO has no formulation and no run plan), no block.
    assert len(seen) == 1
    assert seen[0].n_warn >= 1
    assert seen[0].n_block == 0
    assert rc == cli.EXIT_OK
    assert "[warn ]" in captured.out
    assert BLOCKED_LINE not in captured.err


def test_campaign_check_clean_digest_exits_ok(tmp_path, capsys, monkeypatch):
    clean = FinalCheck("cli_test", (Section("Campaign", (("name", "cli_test"),), (
        Finding(OK, "Pump 0 is loaded with what the spec assigns to it."),)),))
    monkeypatch.setattr(final_check, "build_final_check", lambda *a, **k: clean)

    rc = _check(tmp_path)
    captured = capsys.readouterr()

    assert clean.findings and clean.n_block == 0 and clean.n_warn == 0   # premise
    assert rc == cli.EXIT_OK
    assert "0 blocking, 0 warning(s)" in captured.out
    assert BLOCKED_LINE not in captured.err


def test_campaign_check_no_project_unchecked_board_exits_ok(
        tmp_path, capsys, monkeypatch):
    """An unchecked board is reported as unchecked — a warning, not a block."""
    seen = _spy_digest(monkeypatch)

    rc = _check(tmp_path)
    captured = capsys.readouterr()

    assert len(seen) == 1
    board = _board(seen[0])
    assert "NOT CHECKED" in dict(board.rows)["occupancy"]
    assert [f.severity for f in board.findings] == [WARN]
    assert seen[0].n_block == 0
    assert rc == cli.EXIT_OK
    assert "NOT CHECKED — no project directory supplied" in captured.out
    assert BLOCKED_LINE not in captured.err


# ── The stderr line: present on a block only, and counts from the digest ─────

@pytest.mark.parametrize("severities,expected_line", [
    ((BLOCK, BLOCK, WARN), f"{BLOCKED_LINE} — 2 BLOCK finding(s)"),
    ((WARN, OK), None),
    ((OK,), None),
])
def test_campaign_check_stderr_line_present_only_on_block(
        tmp_path, capsys, monkeypatch, severities, expected_line):
    digest = FinalCheck("cli_test", (Section("Campaign", (), tuple(
        Finding(sev, f"finding {i}") for i, sev in enumerate(severities))),))
    monkeypatch.setattr(final_check, "build_final_check", lambda *a, **k: digest)

    rc = _check(tmp_path)
    err = capsys.readouterr().err

    if expected_line is None:
        assert rc == cli.EXIT_OK
        assert BLOCKED_LINE not in err
    else:
        assert rc == cli.EXIT_DECLINED
        lines = [ln for ln in err.splitlines() if BLOCKED_LINE in ln]
        assert len(lines) == 1
        assert lines[0].startswith(expected_line)


# ── An exception keeps the code it had ───────────────────────────────────────

def test_campaign_check_exception_after_block_keeps_exit_failed(
        tmp_path, capsys, monkeypatch):
    """A failure after the page was printed is still a failure (1), not a block (3)."""
    project = tmp_path / "proj"
    _cast(project, 21)
    seen = _spy_digest(monkeypatch)

    def _corrupt(*_a, **_k):
        raise ValueError("checkpoint spec_json is not JSON")

    monkeypatch.setattr(campaign_resume, "load_resume_plan", _corrupt)

    rc = _check(tmp_path, "--project", str(project))
    captured = capsys.readouterr()

    assert seen and seen[0].has_block                       # premise
    assert rc == cli.EXIT_FAILED
    assert "Campaign failed: checkpoint spec_json is not JSON" in captured.err
    assert BLOCKED_LINE not in captured.err


def test_campaign_check_bad_spec_keeps_exit_usage(tmp_path, capsys):
    rc = cli.main(["check", str(_write(tmp_path, 'name = "x"'))])

    assert rc == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "Spec error" in err
    assert BLOCKED_LINE not in err
