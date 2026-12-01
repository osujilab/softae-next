"""``softae-commission import`` records the store's own copy, not the source path.

``EISResult.load`` points ``raw_file_path`` at the source and ``save`` does not move
it, so the row used to name the source: a relative source outside the project did not
resolve from it (derive dropped the row with only a log warning — stored row 4598), and
an absolute one resolved to a file that could move or change. The copy name was also
fixed per role and channel, so a second import overwrote the first one's copy.

Every store here is a temp-directory store; nothing touches the live DataStore.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from softae.tools.commission import (
    EXIT_OK,
    _cmd_import,
    _load_role_spectra,
    build_parser,
)

FIXTURE = "import_path_test"


def _spectrum(path: Path, scale: float = 1.0) -> Path:
    from softae.analysis.eis_data import EISResult

    z = np.array([100.0, 110.0, 120.0]) * scale
    EISResult(
        channel=1,
        frequency=np.array([1e5, 1e4, 1e3]),
        z_magnitude=z,
        phase=np.array([-1.0, -2.0, -3.0]),
        z_real=z,
        z_imag_neg=np.array([1.0, 2.0, 3.0]),
    ).save(path)
    return path


def _import(file_arg: str, project: Path) -> int:
    args = build_parser().parse_args(
        ["import", "blank_short", "--file", file_arg, "--channel", "1",
         "--electrode-mode", "two", "--fixture", FIXTURE,
         "--project", str(project)])
    return _cmd_import(args)


def _rows(project: Path):
    from softae.core.data_store import DataStore

    store = DataStore(project)
    try:
        rows = store._conn.execute(
            "SELECT measurement_id, eis_file_path FROM measurements "
            "WHERE fixture_id = ? ORDER BY measurement_id", (FIXTURE,)).fetchall()
        artifacts, _nominals, _modes = _load_role_spectra(store, FIXTURE)
        project_dir = Path(store.project_dir)
    finally:
        store.close()
    return rows, artifacts, project_dir


def _assert_one_resolving_row(project: Path) -> None:
    rows, artifacts, project_dir = _rows(project)
    assert len(rows) == 1
    (mid, stored), = rows
    assert stored and not Path(stored).is_absolute(), stored
    assert (project_dir / stored).is_file()
    assert [a.measurement_id for a in artifacts.get("blank_short", [])] == [mid]


class TestImportRecordsTheCopy:
    def test_import_absolute_outside_path_records_project_relative_copy(self, tmp_path):
        src = _spectrum(tmp_path / "outside" / "spectrum.csv")
        project = tmp_path / "proj"

        assert _import(str(src.resolve()), project) == EXIT_OK
        _assert_one_resolving_row(project)

    def test_import_relative_path_other_cwd_records_project_relative_copy(
            self, tmp_path, monkeypatch):
        outside = tmp_path / "outside"
        _spectrum(outside / "spectrum.csv")
        project = tmp_path / "proj"
        monkeypatch.chdir(outside)

        assert _import("spectrum.csv", project) == EXIT_OK
        _assert_one_resolving_row(project)

    def test_import_twice_same_role_channel_keeps_two_copies(self, tmp_path):
        first = _spectrum(tmp_path / "outside" / "first.csv", scale=1.0)
        second = _spectrum(tmp_path / "outside" / "second.csv", scale=2.0)
        project = tmp_path / "proj"

        assert _import(str(first), project) == EXIT_OK
        assert _import(str(second), project) == EXIT_OK
        # The store must hold its own copies: the sources may go away.
        first.unlink()
        second.unlink()

        rows, artifacts, project_dir = _rows(project)
        stored = [path for _mid, path in rows]
        assert len(stored) == 2 and len(set(stored)) == 2
        assert all((project_dir / p).is_file() for p in stored)
        loaded = artifacts.get("blank_short", [])
        assert [a.measurement_id for a in loaded] == [mid for mid, _p in rows]
        assert np.allclose(loaded[0].Z.real, [100.0, 110.0, 120.0])
        assert np.allclose(loaded[1].Z.real, [200.0, 220.0, 240.0])
