"""``softae-campaign-handcast``: exit codes, head flags, ``measure``/``read`` on the mock rig.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §7, §10 (build step 1). Mock rig,
``tmp_path`` stores, a fake settle clock; nothing touches ``data/`` or the real store.
"""

from __future__ import annotations

import json

import pytest

from softae.core import campaign_adopt as adopt
from softae.core.campaign_handcast_plan import HANDCAST_MODE
from softae.core.data_store import DataStore
from softae.tools import campaign_handcast as cli
from tests.support.handcast_fixtures import (
    PLAIN_WELLS,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

MOTION = {"stage", "syringe", "liquid_handler", "piezo"}


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "proj"
    with DataStore(path) as store:
        make_board(store)
    return path


@pytest.fixture
def fake_settle(monkeypatch, fake_clock):
    monkeypatch.setattr(adopt, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    return fake_clock


@pytest.fixture
def executed(monkeypatch):
    from softae.workflows.workflow_executor import WorkflowExecutor

    seen: list[tuple[str, str, str]] = []
    original = WorkflowExecutor.run

    async def _spy(self, wf):
        seen.extend((s.name, s.instrument, s.method) for s in wf.resolve_steps())
        return await original(self, wf)

    monkeypatch.setattr(WorkflowExecutor, "run", _spy)
    return seen


def _sheet(tmp_path, **kw):
    return write_sheet(tmp_path / "s.toml", sheet_text(**kw))


def _measure(sheet, project, *extra) -> int:
    return cli.main(["measure", str(sheet), "--project", str(project), "--mock", "--yes",
                     "--head-up", "--re-untied", *extra])


def _runs(project) -> dict[str, list[dict]]:
    with DataStore(project) as store:
        rows = store.query_runs()
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["workflow_mode"], []).append(r)
    return out


def _events(store, run_id):
    path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# ── plan ─────────────────────────────────────────────────────────────────────

def test_cli_plan_exit0_and_refusal_exit3(tmp_path, chemistry, project, capsys):
    assert cli.main(["plan", str(_sheet(tmp_path)), "--project", str(project)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "27 °C" in out and "production read on 'Long'" in out
    refused = _sheet(tmp_path, hold_end="FILL-ME: the end")
    assert cli.main(["plan", str(refused), "--project", str(project)]) == cli.EXIT_DECLINED
    assert "[handcast.anneal] hold_ended_at" in capsys.readouterr().out


def test_cli_plan_writes_nothing_opens_nothing(tmp_path, chemistry, project, monkeypatch):
    from softae.drivers import factory, mock_factory

    def _never(*_a, **_k):
        raise AssertionError("plan opened an instrument manager")

    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr(mock_factory, "create_mock_manager", _never)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*")
              if p.is_file()}
    assert cli.main(["plan", str(_sheet(tmp_path)), "--project", str(project)]) == 0
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*")
             if p.is_file()}
    assert before == after


def test_cli_plan_missing_project_exit2_creates_nothing(tmp_path, chemistry, capsys):
    missing = tmp_path / "no_such_project"
    rc = cli.main(["plan", str(_sheet(tmp_path)), "--project", str(missing)])
    assert rc == cli.EXIT_USAGE
    assert not missing.exists()
    assert "No data store" in capsys.readouterr().err


def test_measure_run_a_db_error_finalised_error_not_parked(
        tmp_path, chemistry, project, fake_settle, monkeypatch, capsys):
    import sqlite3

    from softae.core import shutdown

    parks: list[str] = []
    monkeypatch.setattr(shutdown, "park_on_shutdown",
                        lambda _m, reason, *a, **k: parks.append(reason))

    def _db_error(*_a, **_k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(DataStore, "record_formulation", _db_error)
    monkeypatch.setattr("sys.stdin", None)
    assert _measure(_sheet(tmp_path), project) == cli.EXIT_FAILED
    assert parks == []
    assert "NOT parked" in capsys.readouterr().out
    run_a = _runs(project)[HANDCAST_MODE][0]
    assert run_a["status"] == "error"
    assert adopt.ADOPT_MODE not in _runs(project)
    with DataStore(project) as store:
        types = [e["type"] for e in _events(store, run_a["run_id"])]
    assert "handcast_registration_failed" in types


def test_cli_bad_file_exit2(tmp_path, project):
    bad = write_sheet(tmp_path / "bad.toml", "[handcast\n")
    assert cli.main(["plan", str(bad), "--project", str(project)]) == cli.EXIT_USAGE


def test_cli_mock_production_store_exit2(tmp_path, chemistry, monkeypatch):
    from softae.config import loader

    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "prod"))
    assert _measure(_sheet(tmp_path), tmp_path / "prod") == cli.EXIT_USAGE


def test_cli_run_verb_refuses_not_built(tmp_path, chemistry, project, capsys):
    rc = cli.main(["run", str(_sheet(tmp_path)), "--project", str(project), "--mock"])
    assert rc == cli.EXIT_DECLINED
    assert "declares a manual anneal" in capsys.readouterr().out
    assert _runs(project) == {}


def test_cli_no_terminal_no_flag_declined_exit3(tmp_path, chemistry, project, monkeypatch):
    monkeypatch.setattr("sys.stdin", None)
    rc = cli.main(["measure", str(_sheet(tmp_path)), "--project", str(project),
                   "--mock", "--yes"])
    assert rc == cli.EXIT_DECLINED
    assert _runs(project) == {}


def test_cli_measure_refused_plan_writes_no_run(tmp_path, chemistry, project):
    assert _measure(_sheet(tmp_path, hold_end="FILL-ME"), project) == cli.EXIT_DECLINED
    assert _runs(project) == {}


# ── measure on the mock rig ──────────────────────────────────────────────────

def test_measure_mock_reads_long_preset_under_registered_ids(
        tmp_path, chemistry, project, fake_settle, executed, monkeypatch):
    monkeypatch.setattr("sys.stdin", None)                 # headless: the flag is taken
    assert _measure(_sheet(tmp_path), project) == cli.EXIT_OK
    runs = _runs(project)
    run_a = runs[HANDCAST_MODE][0]["run_id"]
    run_b = runs[adopt.ADOPT_MODE][0]["run_id"]
    with DataStore(project) as store:
        uuids = {f["channel"]: f["sample_uuid"] for f in store.query_formulations(run_id=run_a)}
        rows = store.query_measurements(run_id=run_b)
        sidecar = json.loads((store.run_dir(run_b) / adopt.ADOPTION_SIDECAR)
                             .read_text(encoding="utf-8"))
        doe = {d["channel"]: json.loads(d["observation_json"] or "{}")
               for d in store.query_doe_parameters(run_id=run_b)}
        summary = list(store.run_dir(run_b).glob("*summary*"))
    production = [m for m in rows if m.get("certification") is not None]
    assert {m["channel"]: m["sample_uuid"] for m in production} == uuids
    assert {int(m["npts"]) for m in production} == {37}
    assert {int(m["npts"]) for m in rows if m.get("certification") is None} == {53}
    assert sidecar["anneal"]["source"] == adopt.ANNEAL_SOURCE_OPERATOR
    assert sidecar["anneal"]["reported_via"] == "sheet"
    assert all(doe[ch].get("reported") is not None for ch in (1, 2, 3)), doe
    assert summary, "run B wrote no summary"
    assert not {inst for _n, inst, _m in executed} & MOTION
    assert not any(m in ("anneal", "head_descend", "head_retract", "move_to", "dispense")
                   for _n, _i, m in executed)


def test_measure_mock_hot_board_cools_then_reads(tmp_path, chemistry, project, fake_settle,
                                                 monkeypatch):
    from softae.drivers.mock_temp_controller import MockTempController

    original = MockTempController.connect

    async def _hot(self):
        await original(self)
        self._pv = 95.0

    monkeypatch.setattr(MockTempController, "connect", _hot)
    monkeypatch.setattr("sys.stdin", None)
    assert _measure(_sheet(tmp_path, wells=PLAIN_WELLS), project) == cli.EXIT_OK
    run_b = _runs(project)[adopt.ADOPT_MODE][0]["run_id"]
    with DataStore(project) as store:
        events = _events(store, run_b)
    started = next(e for e in events if e["type"] == "conditions_approach_started")
    assert started["start_stage_pv_C"] > 90.0 and started["temp_setpoint_C"] == 27.0


def test_read_after_failed_cooldown_completes(tmp_path, chemistry, project, fake_settle,
                                              monkeypatch, capsys):
    from softae.drivers.mock_temp_controller import MockTempController

    original = MockTempController.connect

    async def _stuck(self):
        await original(self)
        self.never_arrives = True

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    monkeypatch.setattr("sys.stdin", None)
    sheet = _sheet(tmp_path, wells=PLAIN_WELLS)
    assert _measure(sheet, project) == cli.EXIT_FAILED
    run_a = _runs(project)[HANDCAST_MODE][0]["run_id"]
    monkeypatch.setattr(MockTempController, "connect", original)
    rc = cli.main(["read", str(sheet), "--project", str(project), "--run", run_a,
                   "--mock", "--yes", "--head-up", "--re-untied"])
    assert rc == cli.EXIT_OK, capsys.readouterr()
    statuses = sorted(r["status"] for r in _runs(project)[adopt.ADOPT_MODE])
    assert statuses == ["done", "error"]


def test_read_anneal_flag_and_sheet_disagree_refused(tmp_path, chemistry, project,
                                                     fake_settle, monkeypatch, capsys):
    from softae.drivers.mock_temp_controller import MockTempController

    async def _stuck(self, _orig=MockTempController.connect):
        await _orig(self)
        self.never_arrives = True

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    monkeypatch.setattr("sys.stdin", None)
    sheet = _sheet(tmp_path, wells=PLAIN_WELLS)
    _measure(sheet, project)
    run_a = _runs(project)[HANDCAST_MODE][0]["run_id"]
    rc = cli.main(["read", str(sheet), "--project", str(project), "--run", run_a, "--mock",
                   "--yes", "--head-up", "--anneal-ended-utc", "2026-12-13T23:00:00Z"])
    assert rc == cli.EXIT_DECLINED
    assert "disagrees with the sheet's hold_ended_at" in capsys.readouterr().out


def test_cli_parser_measure_and_read_share_head_flags():
    parser = cli.build_parser()
    for argv in (["measure", "s", "--project", "p", "--head-down"],
                 ["read", "s", "--project", "p", "--run", "r", "--head-up"]):
        args = parser.parse_args(argv)
        assert args.head_up or args.head_down


# ── the ROLES line (spec §11): once on every page that shows a read ──────────

ROLES_SECTION = "\n[handcast.roles]\nspectated = [3]\n"


def _read_page(tmp_path, chemistry, project, text: str) -> str:
    """``read``'s page for *text*, after run A registered it (the CLI's own ``_build``)."""
    from types import SimpleNamespace

    from softae.core.handcast_sheet import load_sheet
    from tests.test_adopt_reread import register

    sheet = load_sheet(write_sheet(tmp_path / "read.toml", text))
    with DataStore(project) as store:
        run_a = register(sheet, store, chemistry, None)
        args = SimpleNamespace(command="read", run=run_a, anneal_ended_utc=None,
                               anneal_note=None, with_run=None)
        return cli._build(args, sheet, store)[2]


def test_cli_read_page_roles_line_printed_once(tmp_path, chemistry, project, capsys):
    """A roles section: the read page carries ROLES once, as the plan page (``measure``'s
    page too: both are ``_page(plan)``) does before run A exists."""
    text = sheet_text(wells=PLAIN_WELLS) + ROLES_SECTION
    line = ("ROLES: gating 1-2, 4; reference none; spectated 3; listed in the roles "
            "section: 3")
    sheet = write_sheet(tmp_path / "plan.toml", text)
    assert cli.main(["plan", str(sheet), "--project", str(project)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.count("ROLES") == 1 and line in out, out
    page = _read_page(tmp_path, chemistry, project, text)
    assert page.count("ROLES") == 1 and line in page, page


def test_cli_read_page_no_settle_section_unchanged(tmp_path, chemistry, project):
    """Neither section: the read page is exactly the pre-§11 page, no ROLES line."""
    from softae.core import campaign_handcast as core
    from softae.core.campaign_handcast_plan import handcast_final_check
    from softae.core.final_check import render_final_check
    from softae.core.handcast_sheet import load_sheet

    page = _read_page(tmp_path, chemistry, project, sheet_text(wells=PLAIN_WELLS))
    sheet = load_sheet(tmp_path / "read.toml")
    with DataStore(project) as store:
        runs = [r["run_id"] for r in store.query_runs() if r["workflow_mode"] == HANDCAST_MODE]
        plan = core.plan_read(sheet, store, runs[0])
        fc = handcast_final_check(sheet.spec, store, str(sheet.path))
    before = (f"{plan.describe()}\n   settle-excluded reference wells: "
              f"{sorted(sheet.reference_channels) or 'none'}\n\n{render_final_check(fc)}")
    assert "ROLES" not in page
    assert page == before
