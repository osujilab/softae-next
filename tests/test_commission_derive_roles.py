"""``softae-commission derive`` reads only the commissioning roles, named explicitly.

The row filter used to be ``role != 'sample'``: the "everything except sample"
subtraction ``calibration.py`` warns against. It admitted ``drift_repeat`` (a re-measured
film) and ``reference_r_misplaced_lead`` (a quarantine role) into derive, status and the
invalid-row report. These tests run against a real temp store, never the default
project and never the real ``%TEMP%``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.calibration import (
    COMMISSIONING_ROLES,
    MEASUREMENT_ROLES,
    TWO_TERMINAL_ROLES,
)
from softae.tools.commission import (
    EXIT_FAILED,
    EXIT_OK,
    _declare_electrode_mode,
    _invalid_rows,
    _load_role_spectra,
    _sources,
    build_parser,
)

FIXTURE = "mux16"
NON_COMMISSIONING = tuple(r for r in MEASUREMENT_ROLES
                          if r not in COMMISSIONING_ROLES and r != "sample")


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
        self._n = 0

    def add(self, role: str, channel: int, *, mode: str | None = None,
            nominal: float | None = None) -> int:
        """A series R-L spectrum: a plausible short blank whatever the role says."""
        from softae.analysis.eis_data import EISResult

        f = np.logspace(5, 1, 21)
        Z = 0.5 + 1j * 2 * np.pi * f * 4e-6
        eis = EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                        phase=np.degrees(np.angle(Z)), z_real=Z.real,
                        z_imag_neg=-Z.imag)
        self._n += 1
        dest = self.project / "eis" / f"{role}_ch{channel}_{self._n}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        eis.save(dest)
        eis.raw_file_path = str(dest)
        if mode is None:
            mode = "two" if role in TWO_TERMINAL_ROLES else "unknown"
        return self.store.record_measurement(
            self.run_id, eis, role=role, fixture_id=FIXTURE,
            nominal_value=nominal, electrode_mode=mode)

    def mode(self, mid: int) -> str:
        return self.store._conn.execute(
            "SELECT electrode_mode FROM measurements WHERE measurement_id = ?",
            (mid,)).fetchone()[0]


@pytest.fixture()
def mixed(tmp_path):
    """A short beside one row of each non-commissioning role, all on the fixture."""
    store = _Store(tmp_path / "proj")
    ids = {"blank_short": store.add("blank_short", 3),
           "drift_repeat": store.add("drift_repeat", 5, nominal=1e-9),
           "reference_r_misplaced_lead": store.add(
               "reference_r_misplaced_lead", 7, nominal=1e3)}
    try:
        yield store, ids
    finally:
        store.store.close()


@pytest.fixture()
def saved(monkeypatch) -> list:
    """Capture the CalibrationSet ``derive`` would write to ``calibration/eis/``."""
    import softae.tools.commission as commission

    out: list = []
    monkeypatch.setattr(commission, "save_calibration",
                        lambda cal: out.append(cal) or Path("captured.toml"))
    return out


def _derive(project: Path, *extra: str) -> int:
    args = build_parser().parse_args(
        ["derive", "--fixture", FIXTURE, "--project", str(project), *extra])
    return args.func(args)


def test_load_role_spectra_non_commissioning_roles_beside_short_excluded(mixed):
    store, _ids = mixed
    artifacts, nominals, modes = _load_role_spectra(store.store, FIXTURE)
    assert set(artifacts) == {"blank_short"}
    assert set(modes) == {"blank_short"}
    # Both extra rows carry a marking; neither may become a role fallback.
    assert nominals == {}


def test_derive_only_non_commissioning_rows_refused_nothing_saved(
        tmp_path, saved, capsys):
    project = tmp_path / "no_artifacts"
    store = _Store(project)
    try:
        for i, role in enumerate(NON_COMMISSIONING):
            store.add(role, 3 + i)
    finally:
        store.store.close()

    assert _derive(project) == EXIT_FAILED
    assert saved == []
    assert "No commissioning spectra found" in capsys.readouterr().err


def test_derive_sources_non_commissioning_roles_have_no_key(mixed, saved):
    store, ids = mixed
    assert set(_sources(_load_role_spectra(store.store, FIXTURE)[0])) \
        <= set(COMMISSIONING_ROLES)

    assert _derive(store.project) == EXIT_OK
    (cal,) = saved
    assert set(cal.sources) <= set(COMMISSIONING_ROLES)
    assert cal.sources.get("blank_short") == ids["blank_short"]


def test_declare_electrode_mode_unscoped_unknown_drift_repeat_unchanged(tmp_path):
    store = _Store(tmp_path / "proj")
    try:
        short = store.add("blank_short", 3)
        drift = store.add("drift_repeat", 5, mode="unknown")
        store.store._conn.execute(
            "UPDATE measurements SET electrode_mode = 'unknown' "
            "WHERE measurement_id = ?", (short,))
        store.store._conn.commit()

        artifacts = _load_role_spectra(store.store, FIXTURE)[0]
        _declare_electrode_mode(store.store, FIXTURE, "two", artifacts)

        # The control: the sweep did run, on the commissioning row.
        assert store.mode(short) == "two"
        assert store.mode(drift) == "unknown"
    finally:
        store.store.close()


def test_invalid_rows_invalidated_drift_repeat_not_listed(mixed):
    store, ids = mixed
    store.store.set_measurement_invalid(ids["blank_short"], "open")
    store.store.set_measurement_invalid(ids["drift_repeat"], "open")

    assert _invalid_rows(store.store, FIXTURE) == {
        "blank_short": [ids["blank_short"]]}


@pytest.mark.parametrize("role", MEASUREMENT_ROLES)
def test_fixture_rows_every_measurement_role_selected_iff_commissioning(
        tmp_path, role):
    """Fails when a role is added to MEASUREMENT_ROLES without a decision here."""
    store = _Store(tmp_path / "proj")
    try:
        mid = store.add(role, 3)
        expected = role in COMMISSIONING_ROLES

        assert (role in _load_role_spectra(store.store, FIXTURE)[0]) is expected
        store.store.set_measurement_invalid(mid, "probe")
        assert (role in _invalid_rows(store.store, FIXTURE)) is expected
    finally:
        store.store.close()
