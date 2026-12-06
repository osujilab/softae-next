"""Shared harness for "a blank project option is refused, nothing opened" tests.

Plain functions, not fixtures, so a test file writes its own three-line fixture
around :func:`install_store_guard` and no fixture is imported across modules.

Hazard these exist for: before the shared rule, a blank value FELL BACK to the
production store or built one in the current directory. So the default is redirected
into ``tmp_path`` and every ``DataStore`` construction is guarded to refuse a path
outside it, BEFORE any CLI call. ``tests/test_commission_project_empty.py`` proves the
guard and the redirect each hold.
"""

from __future__ import annotations

from pathlib import Path

from softae.config import loader
from softae.core import data_store as data_store_mod

#: The blank values every refusal test is parametrized over: empty, and whitespace.
EMPTY_VALUES = ["", "   "]


def install_store_guard(monkeypatch, tmp_path: Path) -> tuple[Path, list[Path]]:
    """``(default_dir, paths)``: the redirected default store, and every store opened.

    Changes into *tmp_path* (a whitespace project is a relative path; whatever it
    resolves to stays here), points ``loader.data_project_dir`` at ``tmp_path/default``,
    and replaces ``data_store.DataStore`` with a subclass that raises before
    constructing anything outside *tmp_path* and records each resolved path it opens.
    Every ``DataStore`` import at the guarded sites is function-local, so patching the
    module attribute reaches all of them.
    """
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


def exit_code(main, argv: list[str]) -> int:
    """The process exit code *argv* produces, whether returned or raised."""
    try:
        return int(main(argv))
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
