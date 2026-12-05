"""``--project ""`` is refused, not read as "the default store".

An explicit empty ``--project`` is far likelier a shell variable that expanded to nothing
than a wish for the production store, and several of these subcommands write. So
``commission_common._open_store`` distinguishes *not given* (``None`` -> the default)
from *given but empty* (refused, nothing opened), for every ``softae-commission``
subcommand and for ``softae-board``, which share it.

Hazard of this file: before the fix the empty value FELL BACK to the default store. So
the default is redirected into ``tmp_path`` and every ``DataStore`` construction is
guarded to refuse a path outside it, BEFORE any CLI call — and the guard and the
redirect are each proved to hold by their own test first.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from softae.config import loader
from softae.core import data_store as data_store_mod
from softae.tools import board_baseline, commission
from softae.tools.commission_common import EXIT_FAILED, EXIT_OK

EMPTY_VALUES = ["", "   "]


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """``(default_dir, paths)``: the redirected default store, and every store opened.

    The guard raises before constructing anything outside ``tmp_path``, so no test here
    can create or open a store elsewhere, whatever the code under test resolves to.
    """
    # A whitespace --project is a relative path; keep whatever it resolves to here.
    monkeypatch.chdir(tmp_path)
    default = tmp_path / "default"
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(default))
    root = tmp_path.resolve()
    paths: list[Path] = []
    real = data_store_mod.DataStore

    class GuardedStore(real):
        def __init__(self, project_dir, *args, **kwargs):
            resolved = Path(project_dir).expanduser().resolve()
            if not resolved.is_relative_to(root):
                raise AssertionError(f"store opened outside tmp_path: {resolved}")
            paths.append(resolved)
            super().__init__(project_dir, *args, **kwargs)

    monkeypatch.setattr(data_store_mod, "DataStore", GuardedStore)
    return default, paths


def _exit_code(main, argv: list[str]) -> int:
    """The process exit code *argv* produces, whether returned or raised."""
    try:
        return int(main(argv))
    except SystemExit as exc:
        return int(exc.code)


# ── the instruments, proved first ────────────────────────────────────────────

def test_store_guard_outside_tmp_path_raises(opened, tmp_path):
    _default, paths = opened
    elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    with pytest.raises(AssertionError, match="outside tmp_path"):
        data_store_mod.DataStore(str(elsewhere))
    assert paths == []
    assert not elsewhere.exists()


def test_default_store_redirect_resolves_under_tmp_path(opened, tmp_path):
    default, _paths = opened
    resolved = Path(loader.data_project_dir()).expanduser().resolve()
    assert resolved == default.resolve()
    assert resolved.is_relative_to(tmp_path.resolve())


# ── given but empty: refused, nothing opened ─────────────────────────────────

def _assert_refused(code: int, paths: list[Path], default: Path, err: str) -> None:
    assert paths == [], f"a store was opened: {paths}"
    assert not default.exists()
    assert code == EXIT_FAILED
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, lines
    assert "--project" in lines[0]
    assert "leave --project out" in lines[0]


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_commission_history_project_empty_refused(opened, capsys, value):
    default, paths = opened
    code = _exit_code(commission.main, ["history", "--project", value])
    _assert_refused(code, paths, default, capsys.readouterr().err)


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_commission_invalidate_project_empty_refused(opened, capsys, value):
    default, paths = opened
    code = _exit_code(commission.main, ["invalidate", "--ids", "1", "--reason", "x",
                                        "--project", value])
    _assert_refused(code, paths, default, capsys.readouterr().err)


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_commission_run_project_empty_refused_before_peek_and_prompt(
        opened, capsys, monkeypatch, value):
    """``run`` reaches the store only inside the rig claim, after the bench prompts; the
    empty value is refused before the rig peek, any prompt and the instruments."""
    from softae.core import run_lock
    from softae.drivers import factory

    def _never(*_a, **_k):
        raise AssertionError("reached past the --project check")
    monkeypatch.setattr(run_lock, "foreign_run_lock", _never)
    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr("builtins.input", _never)
    default, paths = opened
    code = _exit_code(commission.main, ["run", "blank_short", "--channels", "1",
                                        "--project", value])
    _assert_refused(code, paths, default, capsys.readouterr().err)


def test_board_run_project_empty_refused_before_prompt(opened, capsys, monkeypatch):
    """``softae-board run`` opens its store before the prompts and the rig peek."""
    monkeypatch.setattr("builtins.input", lambda *_a: pytest.fail("prompted"))
    default, paths = opened
    code = _exit_code(board_baseline.main, ["run", "--board", "B-empty", "--channels",
                                            "1", "--project", ""])
    _assert_refused(code, paths, default, capsys.readouterr().err)


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_board_register_project_empty_refused(opened, capsys, value):
    default, paths = opened
    code = _exit_code(board_baseline.main, ["register", "--board", "B-empty",
                                            "--project", value])
    _assert_refused(code, paths, default, capsys.readouterr().err)


# ── not given, and a real path: unchanged ────────────────────────────────────

def test_commission_history_project_omitted_opens_default(opened):
    default, paths = opened
    assert _exit_code(commission.main, ["history"]) == EXIT_OK
    assert paths == [default.resolve()]


def test_commission_history_project_path_opens_that_store(opened, tmp_path):
    default, paths = opened
    project = tmp_path / "named"
    assert _exit_code(commission.main, ["history", "--project", str(project)]) == EXIT_OK
    assert paths == [project.resolve()]
    assert not default.exists()


def test_open_store_project_with_surrounding_whitespace_uses_stripped_path(
        opened, tmp_path):
    """``--project "  named  "`` opens ``named``: unstripped, it would be a directory
    literally named with the spaces, relative to the current folder (``tmp_path``)."""
    default, paths = opened
    assert _exit_code(commission.main, ["history", "--project", "  named  "]) == EXIT_OK
    assert paths == [(tmp_path / "named").resolve()]
    assert [p.name for p in tmp_path.iterdir() if p.name.strip() != p.name] == []
    assert not default.exists()


def test_board_list_project_path_opens_that_store(opened, tmp_path):
    default, paths = opened
    project = tmp_path / "named"
    assert _exit_code(board_baseline.main, ["list", "--project", str(project)]) == EXIT_OK
    assert paths == [project.resolve()]
    assert not default.exists()
