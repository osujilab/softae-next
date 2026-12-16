"""S1-S7: one settle and one read over a hand-cast run A and a cast-only campaign run.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.2 (ruled 2026-12-15). The
campaign is REAL (``run_autonomous_campaign`` on the mock rig, cast-only, the driver's
hold events supplied by :func:`eventing_anneal`), run once per module and copied per
test; run A is a real registration of a ``[handcast.cure]`` sheet. A refusal case
alters the copy's store or transcript, never the shared original.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_adopt_sources as sources
from softae.core import campaign_handcast as core
from softae.core import run_summary as rs
from softae.core.campaign_adopt_plan import (
    ANNEAL_SOURCE_RUN_RECORD,
    REPORTED_VIA_FLAG,
    adoption_record,
)
from softae.core.campaign_handcast_plan import plan_handcast
from softae.core.campaign_spec_io import load_campaign_spec
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from tests.conftest import FakeClock
from tests.support.handcast_fixtures import (
    BOARD,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_campaign_cast_only import (
    CAMPAIGN,
    RIG_CHANNELS,
    campaign_toml,
    eventing_anneal,
    load_fast_spec,
    run_cast_only_campaign,
)

#: The batch-1 hand half: wells 1-4 and 13-16, one PAA reference at 4.
HAND_WELLS = [(1, "P", 33.2, 80), (2, "P", 66.4, 160), (3, "P", 99.6, 240),
              (4, "A", 73.6, 160, "reference"), (13, "P", 49.8, 120), (14, "P", 33.2, 80),
              (15, "P", 66.4, 160), (16, "P", 99.6, 240)]
HAND_CHANNELS = sorted(w[0] for w in HAND_WELLS)
ALL_CHANNELS = list(range(1, 17))
REFERENCE = 4


def cure_sheet_text(**kw) -> str:
    """A hand sheet cured by :data:`CAMPAIGN` (``[handcast.cure]``), short settle."""
    text = sheet_text(HAND_WELLS, anneal=False, **kw)
    text = text.replace("[solutions.P]",
                        f'[handcast.cure]\ncampaign = "{CAMPAIGN}"\n\n[solutions.P]', 1)
    return text.replace("min_hold_s = 1500.0", "min_hold_s = 480.0").replace(
        "max_hold_s = 3000.0", "max_hold_s = 960.0")


@pytest.fixture(scope="module")
def campaign_base(tmp_path_factory):
    """``(project dir, campaign run id, campaign spec file)``: cast, cured, not read."""
    root = tmp_path_factory.mktemp("multi_source")
    spec_path = root / "campaign.toml"
    spec_path.write_text(campaign_toml(), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        use_handcast_chemistry(mp, root / "chem")
        eventing_anneal(mp)
        with DataStore(root / "proj") as store:
            make_board(store)
            result = run_cast_only_campaign(load_fast_spec(spec_path), store)
    assert result.park_reason is None
    return root / "proj", result.run_id, spec_path


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def project(tmp_path, campaign_base):
    base, _run, _spec = campaign_base
    return Path(shutil.copytree(base, tmp_path / "proj"))


@pytest.fixture
def campaign_run(campaign_base):
    return campaign_base[1]


def _sheet(tmp_path, **kw):
    return load_sheet(write_sheet(tmp_path / "s.toml", cure_sheet_text(**kw)))


def _register(sheet, store, chemistry, with_run) -> str:
    """Run A of *sheet* (route measure, ``--with-run``): registration only."""
    from softae.drivers.factory import create_manager

    chem, sols = chemistry
    plan = plan_handcast(sheet, store, chem=chem, sols=sols, with_run=with_run)
    assert plan.ok, plan.refusals

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        manager.get("syringe").set_head_state(True)
        try:
            return await core.run_handcast_register(plan, manager=manager, data_store=store)
        finally:
            await manager.disconnect_all()

    return asyncio.run(_go())


def _events_file(store, run_id) -> Path:
    return store.run_dir(run_id) / "events.jsonl"


def _rewrite_events(store, run_id, edit) -> None:
    """*edit* each transcript event of *run_id* (return ``None`` to drop it)."""
    path = _events_file(store, run_id)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        event = edit(json.loads(line))
        if event is not None:
            out.append(json.dumps(event))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _registered(tmp_path, project, chemistry, campaign_run):
    """``(store, sheet, run A)`` with the store left open for the test."""
    store = DataStore(project)
    sheet = _sheet(tmp_path)
    return store, sheet, _register(sheet, store, chemistry, campaign_run)


# ── S1/S3: the sources ───────────────────────────────────────────────────────

def test_source_spec_from_provenance_roundtrip_param_space(campaign_base, chemistry):
    project, run, spec_path = campaign_base
    with DataStore(project) as store:
        spec, why = sources.source_spec(store, run)
    assert why is None and spec.name == CAMPAIGN
    assert set(spec.parameter_space) == set(load_campaign_spec(spec_path).parameter_space)


def test_plan_multi_source_sixteen_wells_merged(tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        plan = core.plan_read(sheet, store, run_a)
    assert plan.ok, plan.refusals
    assert plan.channels == ALL_CHANNELS and plan.board_id == BOARD
    assert [s.run_id for s in plan.sources] == [run_a, campaign_run]
    assert [s.method for s in plan.sources] == ["hand", "rig"]
    method = {w.channel: w.method for w in plan.wells}
    assert {ch for ch, m in method.items() if m == "rig"} == set(RIG_CHANNELS)
    assert {ch for ch, m in method.items() if m == "hand"} == set(HAND_CHANNELS)
    assert all(plan.source_of(ch) == campaign_run for ch in RIG_CHANNELS)
    assert all(plan.source_of(ch) == run_a for ch in HAND_CHANNELS)
    assert len(set(plan.sample_uuid_by_channel.values())) == 16
    page = plan.describe()
    assert f"source extra: {campaign_run}" in page and "[rig from" in page


def test_plan_multi_source_param_space_checked_per_source(
        tmp_path, project, chemistry, campaign_run, monkeypatch):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        against_sheet = sources.plan_source(sheet.spec, store, campaign_run)
        assert any("do not match the spec's parameter space" in r
                   for r in against_sheet.refusals), against_sheet.refusals
        plan = core.plan_read(sheet, store, run_a)
        rig = next(w for w in plan.wells if w.channel == RIG_CHANNELS[0])
        hand = next(w for w in plan.wells if w.channel == 1)
    assert plan.ok, plan.refusals
    assert "thickness_um" in rig.params and "target_thickness_um" in hand.params


def test_plan_multi_source_channel_collision_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        primary = sources.plan_source(sheet.spec, store, run_a)
        extra, _r, _u = sources.plan_extra(sheet.spec, store, campaign_run)
    clashing = dataclasses.replace(
        extra, source=dataclasses.replace(extra.source, channels=(1,) + extra.source.channels))
    out = sources._merge_refusals(primary, clashing)
    assert any("channel(s) [1] are cast by both" in r for r in out), out
    assert sources._merge_refusals(primary, extra) == []


def test_plan_multi_source_duplicate_uuid_refused(tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        primary = sources.plan_source(sheet.spec, store, run_a)
        extra, _r, _u = sources.plan_extra(sheet.spec, store, campaign_run)
    shared = next(iter(primary.occupancy_uuids))
    dup = dataclasses.replace(extra, occupancy_uuids=extra.occupancy_uuids | {shared})
    out = sources._merge_refusals(primary, dup)
    assert any(f"sample id(s) ['{shared}'] belong to both" in r for r in out), out


def test_plan_multi_source_board_mismatch_refused(tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        store._conn.execute("UPDATE electrode_occupancy SET board_id = ? WHERE run_id = ?",
                            (BOARD - 1, campaign_run))
        store._conn.commit()
        plan = core.plan_read(sheet, store, run_a)
    assert any(f"run {campaign_run}'s wells are on board(s) [{BOARD - 1}]" in r
               for r in plan.refusals), plan.refusals


def test_merge_refusals_sources_on_different_boards_refused(
        tmp_path, project, chemistry, campaign_run):
    """The merge's own board check (belt to each source's ``_locate_board``)."""
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        primary = sources.plan_source(sheet.spec, store, run_a)
        extra, _r, _u = sources.plan_extra(sheet.spec, store, campaign_run)
    elsewhere = dataclasses.replace(
        extra, source=dataclasses.replace(extra.source, board_id=BOARD - 1))
    out = sources._merge_refusals(primary, elsewhere)
    assert any("sources on different boards" in r for r in out), out


def test_plan_multi_source_extra_has_spectra_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        store._conn.execute("INSERT INTO measurements (run_id, channel, timestamp) "
                            "VALUES (?, 5, '2026-12-15T00:00:00Z')", (campaign_run,))
        store._conn.commit()
        plan = core.plan_read(sheet, store, run_a)
    assert any(f"run {campaign_run} already has recorded spectra" in r
               for r in plan.refusals), plan.refusals


def test_plan_multi_source_extra_not_autonomous_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        plan = core.plan_read(sheet, store, run_a, with_run=run_a)
    # run A recorded the campaign run as its cure, so naming another one is refused
    assert any("differs from the campaign run" in r for r in plan.refusals), plan.refusals
    with DataStore(project) as again:
        extra, refusals, unknown = sources.plan_extra(sheet.spec, again, run_a)
    assert extra is None and not unknown
    assert any("'campaign_handcast' run, not a campaign cast on the rig" in r
               for r in refusals), refusals


def test_plan_multi_source_extra_provenance_missing_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        (store.run_dir(campaign_run) / sources.PROVENANCE).unlink()
        plan = core.plan_read(sheet, store, run_a)
    assert any(f"run {campaign_run} has no provenance.json" in r
               for r in plan.refusals), plan.refusals


def test_plan_multi_source_objective_kind_mismatch_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        path = store.run_dir(campaign_run) / sources.PROVENANCE
        prov = json.loads(path.read_text(encoding="utf-8"))
        prov["spec"].pop("general_formulation", None)      # volume mode: mean |Z|
        prov["spec"]["parameter_space"] = {
            "vol_p0": {"type": "float", "low": 5.0, "high": 30.0}}
        path.write_text(json.dumps(prov), encoding="utf-8")
        plan = core.plan_read(sheet, store, run_a)
    assert any("resolves its objective to 'mean_abs_z'" in r
               for r in plan.refusals), plan.refusals


# ── S4: the cure is the campaign run's own ───────────────────────────────────

def test_plan_multi_source_anneal_from_campaign_run_record(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        plan = core.plan_read(sheet, store, run_a)
    assert plan.ok, plan.refusals
    assert plan.anneal_run_id == campaign_run
    assert plan.anneal.source == ANNEAL_SOURCE_RUN_RECORD
    assert plan.anneal.target_C == 95.0
    record = adoption_record(plan)
    assert record["anneal"]["anneal_run_id"] == campaign_run


def test_plan_multi_source_hand_cast_after_anneal_started_refused(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        _rewrite_events(store, campaign_run, lambda e: (
            {**e, "ts": "2026-12-13T19:00:00+00:00"} if e["type"] == "anneal_started" else e))
        plan = core.plan_read(sheet, store, run_a)
    assert any("after campaign run" in r and "anneal ramp began" in r
               for r in plan.refusals), plan.refusals


def test_plan_multi_source_aborted_hold_refused(tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        _rewrite_events(store, campaign_run, lambda e: (
            {**e, "aborted": True} if e["type"] == "anneal_hold_ended" else e))
        plan = core.plan_read(sheet, store, run_a)
    assert any("anneal hold was aborted" in r for r in plan.refusals), plan.refusals


def test_plan_multi_source_missing_hold_end_needs_flag(
        tmp_path, project, chemistry, campaign_run):
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        _rewrite_events(store, campaign_run, lambda e: (
            None if e["type"] == "anneal_hold_ended" else e))
        refused = core.plan_read(sheet, store, run_a)
        start = next(e for e in map(json.loads, _events_file(store, campaign_run)
                                    .read_text(encoding="utf-8").splitlines())
                     if e["type"] == "anneal_hold_started")["ts"]
        flagged = core.plan_read(sheet, store, run_a, anneal_ended_utc=start)
    assert any("recorded no `anneal_hold_ended`" in r for r in refused.refusals)
    assert flagged.ok, flagged.refusals
    assert flagged.anneal.reported_via == REPORTED_VIA_FLAG


def test_plan_multi_source_writes_nothing_opens_nothing(
        tmp_path, project, chemistry, campaign_run, monkeypatch):
    from softae.drivers import factory

    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    store.close()

    def _snapshot():
        return {p: p.read_bytes() for p in sorted(project.rglob("*")) if p.is_file()}

    def _no_rig(*_a, **_k):
        raise AssertionError("plan opened an instrument")

    monkeypatch.setattr(factory, "create_manager", _no_rig)
    before = _snapshot()
    with DataStore(project) as again:
        plan = core.plan_read(sheet, again, run_a)
        plan.describe()
    assert plan.ok, plan.refusals
    after = _snapshot()
    changed = [p for p in before if p.suffix != ".db-shm" and before[p] != after.get(p)]
    assert changed == [] or all(p.name.endswith((".db", ".db-wal")) for p in changed)
    with DataStore(project) as again:
        assert [r for r in again.query_runs() if r["workflow_mode"] == adopt.ADOPT_MODE] == []


# ── run_adoption over both sources (one read) ────────────────────────────────

@pytest.fixture(scope="module")
def read_project(tmp_path_factory, campaign_base):
    """Run A then run B of the batch-1 shape: ``(project, run A, run B, campaign run)``."""
    from softae.drivers.factory import create_manager

    base, campaign_run, _spec = campaign_base
    root = tmp_path_factory.mktemp("multi_read")
    project = Path(shutil.copytree(base, root / "proj"))
    clock = FakeClock()
    with pytest.MonkeyPatch.context() as mp:
        chem = use_handcast_chemistry(mp, root / "chem")
        sheet = load_sheet(write_sheet(root / "s.toml", cure_sheet_text()))
        with DataStore(project) as store:
            run_a = _register(sheet, store, chem, campaign_run)
            plan = core.plan_read(sheet, store, run_a)
            assert plan.ok, plan.refusals

            async def _go():
                manager = create_manager(mock=True)
                await manager.connect_all()
                try:
                    return await core.run_read(sheet, plan, manager=manager, data_store=store,
                                               sleep=clock.sleep, now=clock.now)
                finally:
                    await manager.disconnect_all()

            result = asyncio.run(_go())
    return project, run_a, result.run_id, campaign_run


def _read_events(project, run_id) -> list[dict]:
    with DataStore(project) as store:
        return [json.loads(x) for x in _events_file(store, run_id)
                .read_text(encoding="utf-8").splitlines()]


def _production(project, run_b) -> list[dict]:
    with DataStore(project) as store:
        return [m for m in store.query_measurements(run_id=run_b)
                if m.get("certification") is not None]


def test_run_adoption_multi_source_thickness_from_each_source_run(read_project):
    project, run_a, run_b, campaign_run = read_project
    resolved = next(e for e in _read_events(project, run_b)
                    if e["type"] == "objective_resolved")
    assert {k: sorted(v) for k, v in resolved["thickness_run_ids"].items()} == {
        run_a: HAND_CHANNELS, campaign_run: RIG_CHANNELS}
    rows = _production(project, run_b)
    assert sorted(m["channel"] for m in rows) == ALL_CHANNELS
    with DataStore(project) as store:
        doe = {r["channel"]: r for r in store.query_doe_parameters(run_id=run_b)}
    assert sorted(doe) == ALL_CHANNELS
    # σ needs the well's thickness: a reported value on every rig well proves its
    # lookup reached the campaign run (run A's own lookup has no ch5-12). Admission
    # (objective_value) is the regime judgement's, not the thickness's.
    reported = {ch: json.loads(doe[ch]["observation_json"] or "{}").get("reported")
                for ch in ALL_CHANNELS}
    assert all(v is not None for v in reported.values()), reported


def test_run_adoption_multi_source_spectra_carry_source_uuids(read_project):
    project, run_a, run_b, campaign_run = read_project
    with DataStore(project) as store:
        occupancy = {r["electrode"]: r["sample_uuid"]
                     for r in store.electrode_occupancy_rows(BOARD)}
    rows = _production(project, run_b)
    assert {m["channel"]: m["sample_uuid"] for m in rows} == {
        ch: occupancy[ch] for ch in ALL_CHANNELS}


def test_adoption_record_sources_and_per_well_method(read_project):
    project, run_a, run_b, campaign_run = read_project
    with DataStore(project) as store:
        record = json.loads((store.run_dir(run_b) / adopt.ADOPTION_SIDECAR)
                            .read_text(encoding="utf-8"))
        annotation = json.loads(next(r for r in store.query_runs()
                                     if r["run_id"] == run_b)["annotation"])
    assert [s["run_id"] for s in record["sources"]] == [run_a, campaign_run]
    assert record["anneal_run_id"] == campaign_run
    assert record["anneal"]["source"] == ANNEAL_SOURCE_RUN_RECORD
    wells = {w["channel"]: w for w in record["wells"]}
    assert {ch for ch, w in wells.items() if w["method"] == "rig"} == set(RIG_CHANNELS)
    assert all(wells[ch]["source_run_id"] == wells[ch]["thickness_run_id"] == run_a
               for ch in HAND_CHANNELS)
    assert annotation["sources"] == [run_a, campaign_run]
    adopted = next(e for e in _read_events(project, run_b) if e["type"] == "adopted_from")
    assert adopted["anneal_run_id"] == campaign_run


def test_settle_reference_wells_still_excluded_with_extra_source(read_project):
    project, _run_a, run_b, _campaign = read_project
    verdict = next(e for e in _read_events(project, run_b) if e["type"] == "settle_verdict")
    assert verdict["settle_excluded_references"] == [REFERENCE]
    assert REFERENCE not in verdict["participating"]
    assert set(RIG_CHANNELS) <= set(verdict["participating"])
    with DataStore(project) as store:
        settle = json.loads((store.run_dir(run_b) / "settle.json").read_text(encoding="utf-8"))
    assert len(settle) == 1                               # one settle for all sixteen


def test_summary_method_column_only_for_multi_source(read_project, tmp_path):
    project, run_a, run_b, campaign_run = read_project
    with DataStore(project) as store:
        md = (store.run_dir(run_b) / rs.MD_NAME).read_text(encoding="utf-8")
        single = (store.run_dir(campaign_run) / rs.MD_NAME).read_text(encoding="utf-8")
    assert "| Method |" in md
    assert md.count("| hand |") == 8 and md.count("| rig |") == 8
    assert f"Adopted from `{run_a}` (hand, 8) and `{campaign_run}` (rig, 8)." in md
    assert "| Method |" not in single


def test_read_after_failed_run_b_readopts_both_sources(
        tmp_path, project, chemistry, campaign_run, monkeypatch, fake_clock):
    """R1: a run B that died mid-settle leaves both sources re-adoptable."""
    from softae.drivers.factory import create_manager

    real = adopt.build_settle_round_workflow

    def _die_at_round_1(spec_, channels, i):
        if i >= 1:
            raise RuntimeError("host lost mid-settle")
        return real(spec_, channels, i)

    monkeypatch.setattr(adopt, "build_settle_round_workflow", _die_at_round_1)
    store, sheet, run_a = _registered(tmp_path, project, chemistry, campaign_run)
    with store:
        plan = core.plan_read(sheet, store, run_a)

        async def _go():
            manager = create_manager(mock=True)
            await manager.connect_all()
            try:
                await core.run_read(sheet, plan, manager=manager, data_store=store,
                                    sleep=fake_clock.sleep, now=fake_clock.now)
            finally:
                await manager.disconnect_all()

        with pytest.raises(Exception, match="host lost"):
            asyncio.run(_go())
        replan = core.plan_read(sheet, store, run_a)
    assert replan.ok, replan.refusals
    assert replan.channels == ALL_CHANNELS
    assert [s.run_id for s in replan.sources] == [run_a, campaign_run]
