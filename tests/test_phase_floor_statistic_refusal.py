"""``[eis] phase_floor_statistic``: an unknown value is refused once, at config load.

``stray_corrected_phase_floor_spec.md`` §5.2. The loader raises
:class:`~softae.config.loader.ConfigError` — the channel a malformed file already uses
(``tomllib.TOMLDecodeError`` is a ``ValueError`` out of ``load()`` too) — so an entry
point stops at its first load, before it reaches any of the call sites that catch
everything and would turn the typo into a different engine, objective, fixture or σ.
A mapping handed straight to ``eis_settings`` never passed the loader: it falls back to
raw, logged and recorded as raw, and the rest of ``[eis]`` parses as written.

Every config here is a copy of the shipped one under *tmp_path*, its store redirected
there too; the calibration directory sits beside the config, so even the control derive
writes only under *tmp_path*.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

import softae.analysis.eis.settings as settings_mod
from softae.analysis.eis.calibration import CalibrationSet, hardware_hash
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.settings import eis_settings
from softae.config import loader
from softae.config.loader import ConfigError
from tests.test_eis_phase_floor_statistic import SYNTH, _table

REPO = Path(__file__).resolve().parents[1]
TYPO = "stray-corrected"


def _reset_loader() -> None:
    loader._config = loader._config_path = loader._config_hash = None
    loader._last_good = None


@pytest.fixture(autouse=True)
def _fresh_loader(monkeypatch):
    """No cached config in, none out: the next test re-reads the repo's own file."""
    monkeypatch.delenv("SOFTAE_CONFIG", raising=False)
    _reset_loader()
    yield
    _reset_loader()


def _config(where: Path, value: object = None, *, z_max: float | None = None) -> Path:
    """The shipped config with its store under *where* and the selector set (None:
    the key absent)."""
    where.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads((REPO / "softae_config.toml").read_text(encoding="utf-8"))
    cfg.setdefault("data", {})["project_dir"] = str(where / "default_store")
    eis = cfg.setdefault("eis", {})
    eis.pop("phase_floor_statistic", None)
    if value is not None:
        eis["phase_floor_statistic"] = value
    if z_max is not None:
        eis.setdefault("instrument", {})["z_max_ohm"] = z_max
    path = where / "softae_config.toml"
    path.write_text(tomli_w.dumps(cfg), encoding="utf-8")
    return path


def _use(monkeypatch, path: Path) -> None:
    """Make *path* the config every ``loader.load()`` in this process finds."""
    monkeypatch.setenv("SOFTAE_CONFIG", str(path))
    _reset_loader()


def _spy(monkeypatch, module) -> list[str]:
    seen: list[str] = []
    real = module.logger.warning

    def spy(event, **kw):
        seen.append(event)
        return real(event, **kw)

    monkeypatch.setattr(module.logger, "warning", spy)
    return seen


# ── The loader ───────────────────────────────────────────────────────────────

class TestTheLoaderRefuses:
    def test_loader_unknown_statistic_refused_naming_key_value_and_choices(self, tmp_path):
        path = _config(tmp_path, TYPO)
        with pytest.raises(ConfigError) as caught:
            loader.load(path)
        msg = str(caught.value)
        for part in ("[eis] phase_floor_statistic", repr(TYPO), "'raw'",
                     "'stray_corrected'", str(path)):
            assert part in msg, part
        assert isinstance(caught.value, ValueError), "the TOMLDecodeError channel"
        assert loader._config is None, "nothing cached: the next load refuses too"
        with pytest.raises(ConfigError):
            loader.load(path)

    @pytest.mark.parametrize("value, expected", [
        (None, "raw"), ("raw", "raw"), ("stray_corrected", "stray_corrected"),
        (" RAW ", "raw"),
    ])
    def test_loader_known_or_absent_statistic_loads(self, tmp_path, monkeypatch,
                                                    value, expected):
        _use(monkeypatch, _config(tmp_path, value))
        assert loader.load()["eis"].get("phase_floor_statistic") == value
        assert eis_settings().phase_floor_statistic == expected

    def test_loader_reload_refused_keeps_the_running_config(self, tmp_path):
        """A GUI save re-reads the file it started from: a typo typed into that file
        meanwhile is refused to the save, and the running process keeps its config."""
        path = _config(tmp_path, "raw")
        running = loader.load(path)
        running_hash = loader.config_hash()
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('phase_floor_statistic = "raw"',
                                     f'phase_floor_statistic = "{TYPO}"'), encoding="utf-8")

        with pytest.raises(ConfigError):
            loader.set_dropcast_default_recipe("two_phase")    # writes, then reloads
        assert loader.load() is running
        assert (loader.config_path(), loader.config_hash()) == (path, running_hash)
        assert eis_settings().phase_floor_statistic == "raw"

        # Control: a valid edit to the same file does replace the running config.
        path.write_text(text.replace('phase_floor_statistic = "raw"',
                                     'phase_floor_statistic = "stray_corrected"'),
                        encoding="utf-8")
        loader.set_dropcast_default_recipe("two_phase")
        assert eis_settings().phase_floor_statistic == "stray_corrected"
        assert loader.config_hash() != running_hash

    def test_loader_refused_other_file_keeps_nothing(self, tmp_path):
        """Only a re-read of the running file keeps the running config."""
        loader.load(_config(tmp_path / "a", "raw"))
        with pytest.raises(ConfigError):
            loader.load(_config(tmp_path / "b", TYPO), reload=True)
        assert loader._config is None

    def test_selector_flip_through_the_loader_leaves_hardware_hash_unchanged(
            self, tmp_path, monkeypatch):
        hashes = set()
        for value in (None, "raw", "stray_corrected"):
            _use(monkeypatch, _config(tmp_path / str(value), value))
            hashes.add(hardware_hash())
        assert len(hashes) == 1
        # Control: a hashed [eis.instrument] key, loaded the same way, does move it.
        _use(monkeypatch, _config(tmp_path / "moved", "raw", z_max=1.2345e9))
        assert hardware_hash() not in hashes


# ── A mapping that never passed the loader ──────────────────────────────────

class TestAMappingTheLoaderNeverSaw:
    def test_eis_settings_unknown_statistic_falls_back_raw_rest_as_written(
            self, monkeypatch):
        seen = _spy(monkeypatch, settings_mod)
        section = {"engine": "gated", "objective": "sigma",
                   "fixture": {"fixture_id": "mux16"}, "phase_floor_statistic": TYPO}
        got = eis_settings(section)
        assert (got.engine, got.objective, got.fixture.fixture_id,
                got.phase_floor_statistic) == ("gated", "sigma", "mux16", "raw")
        assert seen == ["phase_floor_statistic_unknown"]
        # Control: the known value is taken, and nothing is logged.
        seen.clear()
        section["phase_floor_statistic"] = "stray_corrected"
        assert eis_settings(section).phase_floor_statistic == "stray_corrected"
        assert seen == []

    def test_envelope_unknown_section_value_publishes_and_records_raw(self, monkeypatch):
        cal = CalibrationSet(fixture_id="synth", phase_acc=_table())
        monkeypatch.setattr(settings_mod, "_eis_section",
                            lambda: {"phase_floor_statistic": TYPO})
        env = cal.envelope(InstrumentEnvelope())
        assert env.phase_floor_statistic == "raw"
        assert env.floor_at(2.0e5).statistic == "raw"
        assert [r.eps_deg for r in env.phase_rows] == [s[1] for s in SYNTH]
        # Control: the same table under the valid spelling publishes the corrected one.
        monkeypatch.setattr(settings_mod, "_eis_section",
                            lambda: {"phase_floor_statistic": "stray_corrected"})
        assert [r.eps_deg for r in cal.envelope(InstrumentEnvelope()).phase_rows] == [
            s[2] for s in SYNTH]

    def test_eis_section_refused_config_is_not_an_empty_section(self, tmp_path,
                                                                monkeypatch):
        """``_eis_section`` answers {} for an unreadable file, never for a refused one."""
        _use(monkeypatch, _config(tmp_path, TYPO))
        with pytest.raises(ConfigError):
            settings_mod._eis_section()
        _use(monkeypatch, tmp_path / "missing.toml")
        assert settings_mod._eis_section() == {}


# ── Entry points: refused before any site that would swallow it ──────────────

class _Reached(Exception):
    """Raised by a stand-in to prove the entry point got as far as it."""


def _recorder(calls: list[str], name: str):
    def stand_in(*_a, **_kw):
        calls.append(name)
        raise _Reached(name)
    return stand_in


def _assert_refused_one_line(exit_code, capsys) -> None:
    """Exit 2 and one stderr line naming the key and the value — no traceback."""
    from softae.tools import EXIT_CONFIG_REFUSED

    assert exit_code == EXIT_CONFIG_REFUSED
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(err) == 1 and err[0].startswith("softae: configuration refused: ")
    assert "phase_floor_statistic" in err[0] and repr(TYPO) in err[0]


def _spec(tmp_path: Path) -> Path:
    from tests.test_campaign_cli import MINIMAL

    path = tmp_path / "spec.toml"
    path.write_text(tomli_w.dumps(MINIMAL), encoding="utf-8")
    return path


class TestEntryPointsRefuseAtLoad:
    @pytest.mark.parametrize("command", ["check", "run"])
    def test_campaign_typo_refused_before_dispatch(self, tmp_path, monkeypatch, capsys,
                                                   command):
        """Every swallowing site on this path (the calibration advisory, Final-Check's
        ``_try``, ``objective_kind``, the σ wrapper) is reached only through dispatch."""
        from softae.tools import campaign

        calls: list[str] = []
        monkeypatch.setattr(campaign, "_cmd_check", _recorder(calls, "check"))
        monkeypatch.setattr(campaign, "_cmd_run", _recorder(calls, "run"))
        argv = [command, str(tmp_path / "spec.toml"), "--project", str(tmp_path / "p")]
        argv += ["--mock"] if command == "run" else []

        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        with pytest.raises(SystemExit) as stopped:
            campaign.main(argv)
        _assert_refused_one_line(stopped.value.code, capsys)
        assert calls == [] and not (tmp_path / "p").exists()
        # Control: the valid config reaches dispatch (the stand-in's error is reported
        # by main's own boundary as a failed campaign).
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        assert campaign.main(argv) == campaign.EXIT_FAILED
        assert calls == [command]

    def test_final_check_typo_refused_before_any_section(self, tmp_path, monkeypatch,
                                                         capsys):
        from softae.core import final_check

        calls: list[str] = []
        monkeypatch.setattr(final_check, "build_final_check", _recorder(calls, "digest"))
        argv = [str(_spec(tmp_path)), "--project", str(tmp_path / "p")]

        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        with pytest.raises(SystemExit) as stopped:
            final_check.main(argv)
        _assert_refused_one_line(stopped.value.code, capsys)
        assert calls == [] and not (tmp_path / "p").exists()
        # Control: the valid config reaches the digest (whose sections `_try` all).
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        with pytest.raises(_Reached):
            final_check.main(argv)
        assert calls == ["digest"]

    def test_shadow_rehearse_typo_refused_before_the_store_is_read(
            self, tmp_path, monkeypatch, capsys):
        from softae.tools import shadow_rehearse, shadow_review

        calls: list[str] = []
        monkeypatch.setattr(shadow_rehearse, "cmd_rehearse", _recorder(calls, "rehearse"))
        argv = ["rehearse", "--project", str(tmp_path / "p"), "--dry-run"]

        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        with pytest.raises(SystemExit) as stopped:
            shadow_review.main(argv)
        _assert_refused_one_line(stopped.value.code, capsys)
        assert calls == [] and not (tmp_path / "p").exists()
        # Control: the valid config dispatches.
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        with pytest.raises(_Reached):
            shadow_review.main(argv)
        assert calls == ["rehearse"]

    def test_replay_settings_reraises_refusal_keeps_other_fallbacks(
            self, tmp_path, monkeypatch):
        from softae.analysis.eis.settings import EISSettings
        from softae.tools.shadow_rehearse import replay_settings

        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        with pytest.raises(ConfigError):
            replay_settings()
        # Controls: the valid file is read as written; an unreadable one still
        # falls back to the defaults, as before.
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        assert replay_settings().fixture.fixture_id == "mux16"
        _use(monkeypatch, tmp_path / "missing.toml")
        assert replay_settings().fixture == EISSettings().fixture

    @pytest.mark.parametrize("verbose", [False, True])
    def test_configure_logging_typo_refused_one_line(self, tmp_path, monkeypatch, capsys,
                                                     verbose):
        import logging

        import structlog

        from softae.tools import configure_logging

        monkeypatch.setattr(structlog, "configure", lambda **_kw: None)
        monkeypatch.setattr(logging, "basicConfig", lambda **_kw: None)
        monkeypatch.setattr(logging.getLogger(), "setLevel", lambda _lvl: None)
        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        with pytest.raises(SystemExit) as stopped:
            configure_logging(verbose)
        _assert_refused_one_line(stopped.value.code, capsys)
        # Control: valid config configures and returns a level.
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        assert configure_logging(verbose) in (logging.DEBUG, logging.INFO,
                                              logging.WARNING)

    def test_gui_typo_refused_before_any_window(self, tmp_path, monkeypatch, capsys):
        import logging

        import structlog

        import softae.gui.app as app_mod

        # run_app configures logging for the process; keep this test's run from doing it.
        monkeypatch.setattr(structlog, "configure", lambda **_kw: None)
        monkeypatch.setattr(logging, "basicConfig", lambda **_kw: None)
        calls: list[str] = []
        monkeypatch.setattr(app_mod, "QApplication", _recorder(calls, "QApplication"))

        _use(monkeypatch, _config(tmp_path / "typo", TYPO))
        _assert_refused_one_line(app_mod.run_app(mock=True), capsys)
        assert calls == []
        # Control: the valid config gets as far as creating the application.
        _use(monkeypatch, _config(tmp_path / "ok", "raw"))
        with pytest.raises(_Reached):
            app_mod.run_app(mock=True)
        assert calls == ["QApplication"]


class TestCommissionDerive:
    @pytest.fixture()
    def project(self, tmp_path) -> Path:
        """A full commissioning pass for mux16, written under the repo's own config
        (the grid reads its preset), before any test config is installed."""
        from tests.test_commission_nominal_uncertainty import _full_pass

        proj = tmp_path / "proj"
        _full_pass(proj, u=False)
        return proj

    def test_commission_derive_typo_exits_nonzero_writes_no_calibration(
            self, tmp_path, project):
        cfg = _config(tmp_path / "typo", TYPO)
        db = project / "db" / "softae.db"
        before = db.stat().st_mtime_ns
        env = {**os.environ, "SOFTAE_CONFIG": str(cfg), "PYTHONIOENCODING": "utf-8"}
        done = subprocess.run(
            [sys.executable, "-m", "softae.tools.commission", "derive",
             "--project", str(project)],
            cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8",
            timeout=180)
        assert done.returncode == 2
        assert "phase_floor_statistic" in done.stderr and repr(TYPO) in done.stderr
        assert "Traceback" not in done.stderr
        assert not (cfg.parent / "calibration").exists()
        assert db.stat().st_mtime_ns == before, "the store was not opened for writing"

    def test_commission_derive_valid_config_writes_the_configured_fixture(
            self, tmp_path, monkeypatch, project):
        """Control for the test above: the same store and config shape do derive, and
        name the asset from ``[eis.fixture]`` (mux16), not the swallowed 'default'."""
        from softae.tools import commission

        cfg = _config(tmp_path / "ok", "raw")
        _use(monkeypatch, cfg)
        assert commission.main(["derive", "--project", str(project)]) == (
            commission.EXIT_OK)
        written = sorted(p.name for p in (cfg.parent / "calibration" / "eis").iterdir())
        assert written == ["mux16.toml"]
