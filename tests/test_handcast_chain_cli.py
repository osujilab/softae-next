"""§2.4 CLI: ``softae-campaign-handcast plan|run <sheet> --campaign <spec.toml>``.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.4, §7. The refusals here all
land before anything is asked, connected or written; the one-command run itself is
``tests/test_handcast_chain.py``'s (its rig and helpers are reused).
"""

from __future__ import annotations

import json

import pytest

from softae.core import handcast_chain as chain
from softae.core import run_lock as rl
from softae.core.data_store import DataStore
from softae.tools import campaign_handcast as cli
from softae.tools.campaign import EXIT_BUSY
from tests.support.handcast_fixtures import sheet_text
from tests.test_adopt_multi_source import HAND_WELLS
from tests.test_handcast_chain import (
    RIG,
    campaign_file,
    install_rig,
    new_project,
    runs_by_mode,
    sheet_file,
)


@pytest.fixture(autouse=True)
def _isolated_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "DEFAULT_SCOPE", tmp_path / "scope")


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    from tests.support.handcast_fixtures import use_handcast_chemistry

    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def rig(monkeypatch, fake_clock, chemistry):
    return install_rig(monkeypatch, fake_clock)


def _snapshot(project) -> dict:
    return {p: p.read_bytes() for p in sorted(project.rglob("*"))
            if p.is_file() and p.suffix not in (".db-shm", ".db-wal")}


def _run(tmp_path, project, *extra, sheet=None, spec=None, flags=RIG) -> int:
    return cli.main(["run", str(sheet or sheet_file(tmp_path)), "--campaign",
                     str(spec or campaign_file(tmp_path)), "--project", str(project),
                     *flags, *extra])


def test_chain_plan_writes_nothing_opens_nothing(tmp_path, chemistry, monkeypatch, capsys):
    from softae.drivers import factory

    def _no_rig(*_a, **_k):
        raise AssertionError("plan opened an instrument")

    monkeypatch.setattr(factory, "create_manager", _no_rig)
    project = new_project(tmp_path)
    sheet, spec = sheet_file(tmp_path), campaign_file(tmp_path)
    before = _snapshot(project)
    rc = cli.main(["plan", str(sheet), "--campaign", str(spec), "--project", str(project),
                   "--measure-temp-c", "27.5"])
    page = capsys.readouterr().out
    assert rc == cli.EXIT_OK, page
    assert "Board layout, 16 well(s)" in page and "Sequence (one process" in page
    assert "FINAL CHECK — castonly_test" in page and "FINAL CHECK — handcast_test" in page
    assert "using 27.5 C (flag; nothing asked)" in page
    assert _snapshot(project) == before
    assert runs_by_mode(project) == {}


def test_chain_plan_refusal_exit3(tmp_path, chemistry, capsys):
    project = new_project(tmp_path)
    wide = campaign_file(tmp_path)
    wide.write_text(wide.read_text(encoding="utf-8").replace(
        "electrode_capacity = 12", "electrode_capacity = 32"), encoding="utf-8")
    rc = cli.main(["plan", str(sheet_file(tmp_path)), "--campaign", str(wide),
                   "--project", str(project)])
    assert rc == cli.EXIT_DECLINED
    assert "REFUSED: the campaign may cast electrode(s) [13, 14, 15, 16]" in \
        capsys.readouterr().out


def test_cli_plan_measure_temp_without_campaign_exit2(tmp_path, chemistry, capsys):
    project = new_project(tmp_path)
    rc = cli.main(["plan", str(sheet_file(tmp_path)), "--project", str(project),
                   "--measure-temp-c", "27"])
    assert rc == cli.EXIT_USAGE
    assert "applies to the chain (--campaign) only" in capsys.readouterr().err


def _occupy_rig_window(project) -> None:
    """Wells 5-12 already cast: the campaign's Final-Check BLOCKs a full board."""
    with DataStore(project) as store:
        run = store.start_run("earlier", "{}")
        for i, ch in enumerate(range(5, 13)):
            store.record_electrode_cast(3, ch, run_id=run, iteration=i,
                                        sample_uuid=f"u{ch}")


@pytest.mark.parametrize("mutate", [False, True])
def test_chain_plan_campaign_block_refuses_before_any_prompt(
        tmp_path, rig, monkeypatch, capsys, mutate):
    """A BLOCK on the campaign's page ends the launch before the temperature, the head,
    the jumper or a connection. ``mutate`` is the positive control: with the P1 verdict
    forced to pass, the head IS asked — so the zero below measures the guard."""
    from softae.tools import campaign_handcast_chain as chain_cli

    asked = []
    measure = chain_cli._measure_temp
    monkeypatch.setattr(chain_cli, "_measure_temp",
                        lambda *a, **k: (asked.append("temp"), measure(*a, **k))[1])
    if mutate:
        monkeypatch.setattr(chain.ChainPlan, "ok", property(lambda self: True))
    project = new_project(tmp_path)
    _occupy_rig_window(project)
    rc = _run(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED, out
    assert "is full" in out
    assert rig.connects == 0
    if mutate:
        assert rig.head_questions == 1 and asked == ["temp"]
    else:
        assert rig.head_questions == 0 and asked == []
    modes = runs_by_mode(project)
    assert "autonomous" not in modes and "campaign_handcast" not in modes


def test_cli_run_campaign_flag_without_cure_exit3(tmp_path, rig, capsys):
    project = new_project(tmp_path)
    plain = sheet_file(tmp_path, sheet_text(HAND_WELLS, anneal=False))
    rc = _run(tmp_path, project, sheet=plain)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED, out
    assert "--campaign needs the sheet to name its cure campaign" in out
    assert rig.connects == 0 and rig.head_questions == 0


def test_cli_run_cure_sheet_without_campaign_flag_exit3(tmp_path, rig, capsys):
    project = new_project(tmp_path)
    rc = cli.main(["run", str(sheet_file(tmp_path)), "--project", str(project), "--mock",
                   "--yes", "--head-up", "--re-untied"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED, out
    assert "give `--campaign <its spec.toml>`" in out
    assert rig.connects == 0 and rig.managers == []


def test_cli_run_campaign_with_run_flag_refused_exit3(tmp_path, rig, capsys):
    project = new_project(tmp_path)
    rc = _run(tmp_path, project, "--with-run", "20261201T000000Z_x")
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED, out
    assert "--with-run with --campaign" in out
    assert rig.connects == 0


def test_cli_run_campaign_rig_busy_exit4(tmp_path, rig, monkeypatch, capsys):
    import softae.core.autonomous_wiring  # noqa: F401 - bind the real predicate first

    scope = tmp_path / "scope"
    rl.lock_path(scope).parent.mkdir(parents=True, exist_ok=True)
    rl.lock_path(scope).write_text(json.dumps(
        {"pid": 4321, "what": "campaign:overnight:run-7", "host": "some-other-machine",
         "started_at": "2026-12-15T07:30:00+00:00", "log_path": ""}), encoding="utf-8")
    monkeypatch.setattr(rl, "rig_is_simulated", lambda _m: False)
    project = new_project(tmp_path)
    rc = _run(tmp_path, project, flags=["--yes", "--head-up", "--re-untied"])
    out = capsys.readouterr().out
    assert rc == EXIT_BUSY, out
    assert "campaign:overnight:run-7" in out
    assert rig.connects == 0 and runs_by_mode(project) == {}


def test_cli_run_campaign_claims_the_rig_as_the_chain(tmp_path, rig, monkeypatch, capsys):
    """P0: a real rig is claimed as ``campaign_handcast_chain:<sheet>:<chain id>``."""
    import softae.core.autonomous_wiring  # noqa: F401 - bind the real predicate first

    seen = []
    held = rl.held_run_lock

    def _held(*a, **k):
        seen.append(k.get("what"))
        return held(*a, **k)

    monkeypatch.setattr(rl, "held_run_lock", _held)
    monkeypatch.setattr(rl, "rig_is_simulated", lambda _m: False)
    project = new_project(tmp_path)
    plain = sheet_file(tmp_path, sheet_text(HAND_WELLS, anneal=False))
    rc = _run(tmp_path, project, sheet=plain, flags=["--yes", "--head-up", "--re-untied"])
    assert rc == cli.EXIT_DECLINED, capsys.readouterr().out
    assert len(seen) == 1 and seen[0].startswith("campaign_handcast_chain:handcast_test:")
    assert seen[0].endswith("_handcast_test")
    assert not rl.lock_path(tmp_path / "scope").exists()        # released on refusal


def test_cli_run_campaign_mock_into_production_exit2(tmp_path, rig, monkeypatch, capsys):
    from softae.config import loader

    project = new_project(tmp_path)
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(project))
    rc = _run(tmp_path, project)
    assert rc == cli.EXIT_USAGE
    assert "that is the production store" in capsys.readouterr().err
    assert rig.managers == []
