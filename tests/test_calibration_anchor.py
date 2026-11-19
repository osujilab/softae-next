"""The calibration directory is anchored at the config file, never at the cwd.

The config is found from any cwd (it falls back to the repo root), while a bare
``Path("calibration")`` was not: launched from another directory, the configured
fixture's file read as absent, the rig fitted uncorrected, and the only trace was an
``info`` line. Every test here redirects the config into ``tmp_path`` and runs from a
*different* ``tmp_path`` directory, so nothing reads or writes the real
``calibration/`` asset.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from structlog.testing import capture_logs

from softae.analysis.eis import calibration_set
from softae.analysis.eis.calibration import (
    CalibrationSet,
    calibration_path,
    hardware_hash,
    load_calibration,
    resolve_calibration,
    save_calibration,
)
from softae.config import loader


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """A config in ``tmp_path/cfg``, loaded; the cwd moved to ``tmp_path/elsewhere``.

    The loader's module cache is restored afterwards so the redirect cannot leak into
    a later test (the same snapshot ``test_config_hash.py`` takes).
    """
    snapshot = (loader._config, loader._config_path, loader._config_hash)
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    toml = cfg_dir / "softae_config.toml"
    toml.write_text("[eis.fixture]\nfixture_id = 'probe'\n", encoding="utf-8")
    loader.load(path=toml, reload=True)

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    try:
        yield cfg_dir.resolve()
    finally:
        loader._config, loader._config_path, loader._config_hash = snapshot


def test_calibration_path_default_anchored_at_config_dir_not_cwd(config_dir):
    path = calibration_path("probe")
    assert path == config_dir / "calibration" / "eis" / "probe.toml"
    assert path.is_absolute()
    assert Path.cwd().resolve() not in path.parents


@pytest.mark.parametrize("raised", [FileNotFoundError, AssertionError],
                         ids=["no_config", "load_replaced"])
def test_calibration_dir_unknown_config_falls_back_to_cwd_with_warning(
        tmp_path, monkeypatch, raised):
    def _no_config():
        raise raised("config location unknown")

    monkeypatch.setattr(loader, "config_path", _no_config)
    monkeypatch.chdir(tmp_path)
    with capture_logs() as logs:
        path = calibration_path("probe")
    assert path == Path.cwd() / "calibration" / "eis" / "probe.toml"
    (event,) = [e for e in logs if e["event"] == "eis_calibration_dir_cwd_fallback"]
    assert event["log_level"] == "warning"
    assert event["error"] == raised.__name__


def test_calibration_dir_other_config_failure_propagates(monkeypatch):
    """Only the loader's two 'location unknown' signals fall back; nothing else is masked."""
    def _broken():
        raise PermissionError("config unreadable")

    monkeypatch.setattr(loader, "config_path", _broken)
    with pytest.raises(PermissionError):
        calibration_path("probe")


def test_calibration_dir_loader_load_replaced_raises_assertion_error(monkeypatch):
    """The shape the AssertionError fallback exists for, produced the way tests produce it.

    Not injected: ``loader.load`` is replaced, as ~25 tests do, and ``config_path``'s
    own guard is what raises. If the loader stops raising AssertionError here, the
    fallback's second class is dead and this goes red.
    """
    monkeypatch.setattr(loader, "_config_path", None)
    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    with pytest.raises(AssertionError):
        loader.config_path()


def test_calibration_path_explicit_root_wins_over_anchor(config_dir, tmp_path):
    assert calibration_path("probe", root=tmp_path) == tmp_path / "probe.toml"


def test_resolve_calibration_from_foreign_cwd_loads_configured_fixture(config_dir):
    """The reproduced defect: same config, another cwd, and the calibration came back None."""
    cal = CalibrationSet(fixture_id="probe", hardware_hash=hardware_hash(),
                         channels_measured=(1, 2))
    save_calibration(cal, root=config_dir / "calibration" / "eis")

    resolved = resolve_calibration("probe")
    assert resolved is not None
    assert resolved.channels_measured == (1, 2)
    assert resolved.stale_reason == ""


def test_load_calibration_configured_fixture_absent_logs_warning(config_dir):
    with capture_logs() as logs:
        assert load_calibration("probe") is None
    (event,) = [e for e in logs if e["event"].startswith("eis_calibration")]
    assert event["event"] == "eis_calibration_configured_but_absent"
    assert event["log_level"] == "warning"
    assert Path(event["path"]).is_absolute()
    assert Path(event["path"]) == config_dir / "calibration" / "eis" / "probe.toml"


def test_load_calibration_default_fixture_absent_stays_info(config_dir):
    with capture_logs() as logs:
        assert load_calibration("default") is None
    (event,) = [e for e in logs if e["event"].startswith("eis_calibration")]
    assert event["event"] == "eis_calibration_absent"
    assert event["log_level"] == "info"


def test_save_calibration_default_writes_under_config_dir(config_dir):
    """``softae-commission derive`` saves through this default, so it writes here too."""
    from softae.tools import commission

    # `_cmd_derive` calls `save_calibration(cal)` with no root; it is the same function.
    assert commission.save_calibration is calibration_set.save_calibration

    path = save_calibration(CalibrationSet(fixture_id="probe"))
    assert path == config_dir / "calibration" / "eis" / "probe.toml"
    assert path.exists()
    assert not (Path.cwd() / "calibration").exists()


def test_measurability_sweep_default_root_anchored_at_config_dir(config_dir, monkeypatch):
    from softae.tools import measurability_sweep

    seen: list[Path] = []

    class _Stop(Exception):
        pass

    def _record(root):
        seen.append(Path(root))
        raise _Stop

    monkeypatch.setattr(measurability_sweep, "load_phase_tables", _record)
    with pytest.raises(_Stop):
        measurability_sweep.sweep(config_dir / "absent.db", config_dir)
    assert seen == [config_dir / "calibration" / "eis"]


def test_measurability_sweep_cli_default_root_is_none_not_cwd():
    """``None`` hands the default to ``sweep``, which anchors it; a Path would be cwd's."""
    import argparse

    from softae.tools import measurability_sweep

    captured = {}

    def _parse(self, argv=None, namespace=None):
        captured["default"] = self.get_default("calibration_root")
        raise SystemExit(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", _parse)
        with pytest.raises(SystemExit):
            measurability_sweep.main([])
    assert captured["default"] is None
