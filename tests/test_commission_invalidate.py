"""``softae-commission invalidate`` and the rule that ``derive`` skips what it marks.

A commissioning read can be recorded with the part out of circuit: the store then holds
a ``blank_short`` that is really an open, and ``derive`` would use it. These tests run
against a real temp store, never the default project and never the real ``%TEMP%``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from softae.tools.commission import EXIT_FAILED, EXIT_OK, build_parser

FIXTURE = "mux16"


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


class _Store:
    """Rows written through the real ``record_measurement``, with real spectrum files."""

    def __init__(self, project: Path):
        from softae.core.data_store import DataStore

        self.project = project
        self.store = DataStore(project)
        self.run_id = self.store.start_run("commission_fixture", mode="commissioning")

    def add(self, role: str, channel: int, *, R: float = 0.5, L: float = 4e-6) -> int:
        """A series R-L spectrum: a plausible short blank at the default values."""
        from softae.analysis.eis_data import EISResult

        f = np.logspace(5, 1, 21)
        Z = R + 1j * 2 * np.pi * f * L
        eis = EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                        phase=np.degrees(np.angle(Z)), z_real=Z.real,
                        z_imag_neg=-Z.imag)
        dest = self.project / "eis" / f"{role}_ch{channel}_{len(self.ids())}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        eis.save(dest)
        eis.raw_file_path = str(dest)
        return self.store.record_measurement(
            self.run_id, eis, role=role, fixture_id=FIXTURE,
            electrode_mode="two" if role != "sample" else "unknown")

    def ids(self) -> list[int]:
        return [r[0] for r in self.store._conn.execute(
            "SELECT measurement_id FROM measurements")]

    def reason(self, mid: int) -> str | None:
        return self.store.measurement_invalid_reason(mid)


@pytest.fixture()
def rows(tmp_path):
    project = tmp_path / "proj"
    store = _Store(project)
    ids = {"short": store.add("blank_short", 3),
           "open_as_short": store.add("blank_short", 17, R=2.0),
           "sample": store.add("sample", 5),
           "drift": store.add("drift_repeat", 5)}
    try:
        yield store, ids, project
    finally:
        store.store.close()


def _run(*argv: str) -> int:
    args = build_parser().parse_args(list(argv))
    return args.func(args)


def _invalidate(project: Path, ids: str, *extra: str) -> int:
    return _run("invalidate", "--ids", ids, "--project", str(project), *extra)


# ── invalidate ────────────────────────────────────────────────────────────────

class TestInvalidate:
    def test_invalidate_two_ids_marks_both_and_prints_each_transition(
            self, rows, capsys):
        store, ids, project = rows
        a, b = ids["short"], ids["open_as_short"]
        assert _invalidate(project, f"{a},{b}", "--reason", "open") == EXIT_OK

        assert (store.reason(a), store.reason(b)) == ("open", "open")
        out = capsys.readouterr().out
        assert f"#{b} blank_short ch17 " in out
        assert "valid -> invalid ('open')" in out

    def test_invalidate_range_syntax_accepted(self, rows):
        store, ids, project = rows
        a, b = sorted((ids["short"], ids["open_as_short"]))
        assert b == a + 1           # else the range would sweep in another row
        assert _invalidate(project, f"{a}-{b}", "--reason", "open") == EXIT_OK
        assert store.reason(a) == store.reason(b) == "open"

    def test_invalidate_undo_clears_and_prints_old_reason(self, rows, capsys):
        store, ids, project = rows
        mid = ids["open_as_short"]
        _invalidate(project, str(mid), "--reason", "open")
        capsys.readouterr()

        assert _invalidate(project, str(mid), "--undo") == EXIT_OK
        assert store.reason(mid) is None
        assert "invalid ('open') -> valid" in capsys.readouterr().out

    def test_invalidate_already_invalid_replaces_reason_and_says_so(self, rows, capsys):
        store, ids, project = rows
        mid = ids["short"]
        _invalidate(project, str(mid), "--reason", "first")
        capsys.readouterr()

        assert _invalidate(project, str(mid), "--reason", "second") == EXIT_OK
        assert store.reason(mid) == "second"
        assert "invalid ('first') -> invalid ('second')" in capsys.readouterr().out

    @pytest.mark.parametrize("data_row", ["sample", "drift"])
    def test_invalidate_data_role_in_batch_refused_nothing_written(
            self, rows, capsys, data_row):
        store, ids, project = rows
        batch = f"{ids['short']},{ids[data_row]}"
        assert _invalidate(project, batch, "--reason", "open") == EXIT_FAILED

        # All or nothing: the valid artifact listed FIRST is not marked either.
        assert store.reason(ids["short"]) is None
        assert store.reason(ids[data_row]) is None
        err = capsys.readouterr().err
        assert f"#{ids[data_row]}: role" in err
        assert "Nothing was changed." in err

    def test_invalidate_unknown_id_refused_nothing_written(self, rows, capsys):
        store, ids, project = rows
        assert _invalidate(project, f"{ids['short']},999999", "--reason", "x") \
            == EXIT_FAILED
        assert store.reason(ids["short"]) is None
        assert "#999999: no such measurement" in capsys.readouterr().err

    @pytest.mark.parametrize("ids_text", ["", " , ", "abc"])
    def test_invalidate_unparseable_ids_refused_before_store(
            self, tmp_path, ids_text):
        project = tmp_path / "never_opened"
        assert _invalidate(project, ids_text, "--reason", "x") == EXIT_FAILED
        assert not project.exists()

    def test_invalidate_blank_reason_refused_before_store(self, tmp_path, capsys):
        project = tmp_path / "never_opened"
        assert _invalidate(project, "1", "--reason", "   ") == EXIT_FAILED
        assert not project.exists()
        assert "--reason" in capsys.readouterr().err

    @pytest.mark.parametrize("argv", [
        ["invalidate", "--ids", "1"],                                # neither
        ["invalidate", "--ids", "1", "--reason", "x", "--undo"],     # both
        ["invalidate", "--reason", "x"],                             # no ids
    ])
    def test_invalidate_argument_surface_rejects_ambiguous_calls(self, argv):
        with pytest.raises(SystemExit):
            build_parser().parse_args(argv)


# ── derive and status honour the mark ─────────────────────────────────────────

@pytest.fixture()
def saved(monkeypatch) -> list:
    """Capture the CalibrationSet ``derive`` would write to ``calibration/eis/``."""
    import softae.tools.commission as commission

    out: list = []
    monkeypatch.setattr(commission, "save_calibration",
                        lambda cal: out.append(cal) or Path("captured.toml"))
    return out


class TestDeriveSkipsInvalid:
    def test_derive_invalidated_short_excluded_and_named(self, rows, saved, capsys):
        """Must fail without the exclusion: ch17 would then appear in R_short_ohm."""
        store, ids, project = rows
        bad = ids["open_as_short"]
        store.store.set_measurement_invalid(bad, "open, not a short")

        assert _run("derive", "--fixture", FIXTURE, "--project", str(project)) \
            == EXIT_OK

        (cal,) = saved
        assert set(cal.R_short_ohm) == {3}
        out = capsys.readouterr().out
        assert "Skipped as invalid" in out
        assert f"blank_short: 1 row(s) — #{bad}" in out

    def test_derive_no_invalid_rows_uses_both_shorts(self, rows, saved, capsys):
        # The control: without a mark the second short IS used, so the test above
        # is measuring the exclusion and not a short_is_plausible refusal of ch17.
        _store, _ids, project = rows
        assert _run("derive", "--fixture", FIXTURE, "--project", str(project)) \
            == EXIT_OK
        (cal,) = saved
        assert set(cal.R_short_ohm) == {3, 17}
        assert "Skipped as invalid" not in capsys.readouterr().out

    def test_derive_every_row_invalid_refused_and_still_names_them(
            self, tmp_path, saved, capsys):
        # Shorts only: `rows` also holds a drift_repeat, which derive's role filter
        # (`role != 'sample'`) reads as an artifact -- a pre-existing quirk, not this.
        project = tmp_path / "shorts_only"
        store = _Store(project)
        try:
            ids = [store.add("blank_short", ch) for ch in (3, 17)]
            for mid in ids:
                store.store.set_measurement_invalid(mid, "open")
        finally:
            store.store.close()

        assert _run("derive", "--fixture", FIXTURE, "--project", str(project)) \
            == EXIT_FAILED
        assert saved == []
        captured = capsys.readouterr()
        assert f"blank_short: 2 row(s) — #{ids[0]}, #{ids[1]}" in captured.out
        assert "No commissioning spectra found" in captured.err

    def test_declare_unscoped_sweep_skips_invalid_rows(self, rows):
        from softae.tools.commission import _declare_electrode_mode, _load_role_spectra

        store, ids, _project = rows
        bad = ids["open_as_short"]
        store.store._conn.execute(
            "UPDATE measurements SET electrode_mode = 'unknown' "
            "WHERE measurement_id IN (?, ?)", (ids["short"], bad))
        store.store._conn.commit()
        store.store.set_measurement_invalid(bad, "open")

        artifacts = _load_role_spectra(store.store, FIXTURE)[0]
        _declare_electrode_mode(store.store, FIXTURE, "two", artifacts)

        modes = dict(store.store._conn.execute(
            "SELECT measurement_id, electrode_mode FROM measurements"))
        assert (modes[ids["short"]], modes[bad]) == ("two", "unknown")


class TestStatusListsInvalid:
    def test_status_counts_invalid_rows_per_role(self, rows, capsys, monkeypatch):
        import softae.tools.commission as commission

        monkeypatch.setattr(commission, "resolve_calibration", lambda _f: None)
        store, ids, project = rows
        store.store.set_measurement_invalid(ids["open_as_short"], "open")

        assert _run("status", "--fixture", FIXTURE, "--project", str(project)) \
            == EXIT_OK
        out = capsys.readouterr().out
        assert f"blank_short: 1 row(s) — #{ids['open_as_short']}" in out

    def test_status_no_invalid_rows_says_none(self, rows, capsys, monkeypatch):
        import softae.tools.commission as commission

        monkeypatch.setattr(commission, "resolve_calibration", lambda _f: None)
        _store, _ids, project = rows
        assert _run("status", "--fixture", FIXTURE, "--project", str(project)) \
            == EXIT_OK
        assert f"Marked invalid: none for '{FIXTURE}'." in capsys.readouterr().out
