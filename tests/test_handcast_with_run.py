"""§2.3: the two-command route — a cast-only campaign, then ``measure --with-run``.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.3 (ruled 2026-12-15). The
sheet names its cure campaign (``[handcast.cure]``); ``--with-run`` names the run.
Planned before run A registers anything, so a wrong id refuses with nothing written.
The campaign is real and cast-only (``tests/test_adopt_multi_source.py``'s module
fixture, re-run here); every store is a copy under ``tmp_path``; the rig is the mock.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core import run_summary as rs
from softae.core.campaign_adopt_plan import ANNEAL_SOURCE_RUN_RECORD
from softae.core.campaign_handcast_plan import CURED_BY_EVENT, HANDCAST_MODE, plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet, validate_sheet
from softae.tools import campaign_handcast as cli
from tests import test_adopt_multi_source as multi
from tests.support.handcast_fixtures import BOARD, sheet_text, write_sheet
from tests.test_adopt_multi_source import ALL_CHANNELS, HAND_WELLS, REFERENCE, cure_sheet_text
from tests.test_campaign_cast_only import CAMPAIGN, RIG_CHANNELS

RIG = ["--mock", "--yes", "--head-up", "--re-untied"]
#: The real cast-only campaign (module scope) and the fixture chemistry, shared.
campaign_base = multi.campaign_base
chemistry = multi.chemistry


@pytest.fixture
def project(tmp_path, campaign_base):
    return Path(shutil.copytree(campaign_base[0], tmp_path / "proj"))


@pytest.fixture
def campaign_run(campaign_base):
    return campaign_base[1]


@pytest.fixture
def fake_settle(monkeypatch, fake_clock):
    monkeypatch.setattr(adopt, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    monkeypatch.setattr("sys.stdin", None)
    return fake_clock


def _sheet_path(tmp_path, text=None) -> Path:
    return write_sheet(tmp_path / "s.toml", text or cure_sheet_text())


def _snapshot(project) -> dict:
    return {p: p.read_bytes() for p in sorted(project.rglob("*"))
            if p.is_file() and p.suffix not in (".db-shm", ".db-wal")}


def _runs(project) -> list[dict]:
    with DataStore(project) as store:
        return store.query_runs()


def _events(store, run_id) -> list[dict]:
    return [json.loads(x) for x in (store.run_dir(run_id) / "events.jsonl")
            .read_text(encoding="utf-8").splitlines()]


# ── the sheet ────────────────────────────────────────────────────────────────

def test_sheet_cure_and_anneal_blocks_together_refused(tmp_path, chemistry):
    both = sheet_text(HAND_WELLS).replace(
        "[solutions.P]", f'[handcast.cure]\ncampaign = "{CAMPAIGN}"\n\n[solutions.P]', 1)
    out = validate_sheet(load_sheet(_sheet_path(tmp_path, both)))
    assert any("[handcast.cure] and [handcast.anneal] are both present" in r for r in out), out
    nameless = cure_sheet_text().replace(f'campaign = "{CAMPAIGN}"', "")
    out = validate_sheet(load_sheet(write_sheet(tmp_path / "n.toml", nameless)))
    assert any("[handcast.cure] names no campaign" in r for r in out), out
    sheet = load_sheet(_sheet_path(tmp_path))
    assert sheet.cure_campaign == CAMPAIGN and sheet.anneal is None
    assert validate_sheet(sheet) == []


# ── plan (nothing written, nothing opened) ───────────────────────────────────

def test_plan_cure_without_with_run_refused_lists_candidates(
        tmp_path, chemistry, project, campaign_run):
    chem, sols = chemistry
    with DataStore(project) as store:
        plan = plan_handcast(load_sheet(_sheet_path(tmp_path)), store, chem=chem, sols=sols)
    assert any("give --with-run" in r and campaign_run in r for r in plan.refusals), \
        plan.refusals


def test_plan_anneal_ended_utc_without_with_run_refused(
        tmp_path, chemistry, project):
    chem, sols = chemistry
    with DataStore(project) as store:
        plan = plan_handcast(load_sheet(_sheet_path(tmp_path)), store, chem=chem, sols=sols,
                             anneal_ended_utc="2026-12-15T12:00:00Z")
    assert any("--anneal-ended-utc corrects a campaign cure" in r for r in plan.refusals)


def test_plan_with_run_wrong_campaign_refused(tmp_path, chemistry, project,
                                              campaign_run):
    chem, sols = chemistry
    other = cure_sheet_text().replace(f'campaign = "{CAMPAIGN}"', 'campaign = "elsewhere"')
    with DataStore(project) as store:
        plan = plan_handcast(load_sheet(_sheet_path(tmp_path, other)), store, chem=chem,
                             sols=sols, with_run=campaign_run)
    assert any("not 'elsewhere'" in r for r in plan.refusals), plan.refusals


def test_cli_plan_with_run_sixteen_wells_exit0_writes_nothing(
        tmp_path, chemistry, project, campaign_run, capsys, monkeypatch):
    from softae.drivers import factory

    def _no_rig(*_a, **_k):
        raise AssertionError("plan opened an instrument")

    monkeypatch.setattr(factory, "create_manager", _no_rig)
    sheet = _sheet_path(tmp_path)
    before = _snapshot(project)
    rc = cli.main(["plan", str(sheet), "--project", str(project), "--with-run", campaign_run])
    page = capsys.readouterr().out
    assert rc == cli.EXIT_OK, page
    assert f"8 adopted from campaign run {campaign_run} (rig)" in page
    assert f"cured by campaign '{CAMPAIGN}' run {campaign_run}" in page
    assert _snapshot(project) == before
    assert [r for r in _runs(project) if r["workflow_mode"] == HANDCAST_MODE] == []


def test_cli_plan_unknown_with_run_exit2(tmp_path, chemistry, project, capsys):
    rc = cli.main(["plan", str(_sheet_path(tmp_path)), "--project", str(project),
                   "--with-run", "no_such_run"])
    assert rc == cli.EXIT_USAGE
    assert "--with-run 'no_such_run' is unknown" in capsys.readouterr().out


def test_cli_with_run_on_run_route_exit3(tmp_path, chemistry, project, campaign_run,
                                         capsys):
    rc = cli.main(["run", str(_sheet_path(tmp_path)), "--project", str(project),
                   "--with-run", campaign_run])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED
    assert "use `measure --with-run`" in out


def test_cli_measure_temp_equal_to_campaign_cure_refused(
        tmp_path, chemistry, project, campaign_run, fake_settle, capsys):
    """The campaign's own cure setpoint (here moved to 90 C) is never a measure T."""
    with DataStore(project) as store:
        path = store.run_dir(campaign_run) / "events.jsonl"
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        path.write_text("".join(json.dumps({**e, "target_C": 90.0} if e["type"] ==
                                           "anneal_hold_started" else e) + "\n"
                                for e in lines), encoding="utf-8")
    rc = cli.main(["measure", str(_sheet_path(tmp_path)), "--project", str(project), *RIG,
                   "--with-run", campaign_run, "--measure-temp-c", "90"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_USAGE, out
    assert "90 C equals the cure temperature" in out
    assert [r for r in _runs(project) if r["workflow_mode"] == HANDCAST_MODE] == []


# ── read: the link run A recorded ────────────────────────────────────────────

def test_read_with_run_defaults_from_run_a_event_and_differs_refused(
        tmp_path, chemistry, project, campaign_run):
    from tests.test_adopt_multi_source import _register

    sheet = load_sheet(_sheet_path(tmp_path))
    with DataStore(project) as store:
        run_a = _register(sheet, store, chemistry, campaign_run)
        linked = [e for e in _events(store, run_a) if e["type"] == CURED_BY_EVENT]
        default = core.plan_read(sheet, store, run_a)
        differs = core.plan_read(sheet, store, run_a, with_run="20261201T000000Z_other")
        refs = core._cured_by(store, run_a, None, sheet)
    assert linked == [dict(linked[0], campaign=CAMPAIGN, run_id=campaign_run)]
    assert default.ok and default.anneal_run_id == campaign_run, default.refusals
    assert any("differs from the campaign run" in r for r in differs.refusals)
    assert refs == (campaign_run, [])


def test_read_cure_sheet_with_no_link_refused(tmp_path, chemistry, project,
                                              campaign_run):
    from tests.test_adopt_multi_source import _register

    sheet = load_sheet(_sheet_path(tmp_path))
    with DataStore(project) as store:
        run_a = _register(sheet, store, chemistry, campaign_run)
        path = store.run_dir(run_a) / "events.jsonl"
        kept = [x for x in path.read_text(encoding="utf-8").splitlines()
                if json.loads(x)["type"] != CURED_BY_EVENT]
        path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        plan = core.plan_read(sheet, store, run_a)
    assert any(f"recorded no `{CURED_BY_EVENT}`" in r for r in plan.refusals), plan.refusals


# ── end to end: campaign (cast-only), then measure --with-run ────────────────

def test_batch1_shape_cast_only_campaign_then_measure_with_run_reads_sixteen_in_one_settle(
        tmp_path, chemistry, project, campaign_run, fake_settle, capsys):
    with DataStore(project) as store:
        campaign_events = [e["type"] for e in _events(store, campaign_run)]
        occupancy_before = sorted((r["electrode"], r["sample_uuid"], r["run_id"])
                                  for r in store.electrode_occupancy_rows(BOARD))
    assert "park" not in campaign_events and campaign_events.count("well_cast_only") == 8

    rc = cli.main(["measure", str(_sheet_path(tmp_path)), "--project", str(project), *RIG,
                   "--with-run", campaign_run])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out

    with DataStore(project) as store:
        runs = store.query_runs()
        run_a = next(r["run_id"] for r in runs if r["workflow_mode"] == HANDCAST_MODE)
        run_b = next(r["run_id"] for r in runs if r["workflow_mode"] == adopt.ADOPT_MODE)
        run_dir = store.run_dir(run_b)
        settle = json.loads((run_dir / "settle.json").read_text(encoding="utf-8"))
        record = json.loads((run_dir / adopt.ADOPTION_SIDECAR).read_text(encoding="utf-8"))
        production = [m for m in store.query_measurements(run_id=run_b)
                      if m.get("certification") is not None]
        doe = store.query_doe_parameters(run_id=run_b)
        occupancy = {r["electrode"]: r for r in store.electrode_occupancy_rows(BOARD)}
        occupancy_after = sorted((r["electrode"], r["sample_uuid"], r["run_id"])
                                 for r in store.electrode_occupancy_rows(BOARD))
        md = (run_dir / rs.MD_NAME).read_text(encoding="utf-8")
        verdict = next(e for e in _events(store, run_b) if e["type"] == "settle_verdict")

    assert len(settle) == 1 and sorted(verdict["participating"] + [REFERENCE]) == ALL_CHANNELS
    assert sorted(m["channel"] for m in production) == ALL_CHANNELS
    assert {m["npts"] for m in production} == {37}            # the Long preset
    assert {m["channel"]: m["sample_uuid"] for m in production} == {
        ch: occupancy[ch]["sample_uuid"] for ch in ALL_CHANNELS}
    assert sorted(r["channel"] for r in doe) == ALL_CHANNELS
    assert [s["run_id"] for s in record["sources"]] == [run_a, campaign_run]
    assert record["anneal"]["source"] == ANNEAL_SOURCE_RUN_RECORD
    assert record["anneal_run_id"] == campaign_run
    assert {occupancy[ch]["run_id"] for ch in RIG_CHANNELS} == {campaign_run}
    assert {r[0] for r in occupancy_after} - {r[0] for r in occupancy_before} == {
        w[0] for w in HAND_WELLS}                         # run A registered only its own
    assert set(occupancy_before) <= set(occupancy_after)  # run B wrote no occupancy
    assert md.count("| hand |") == 8 and md.count("| rig |") == 8
