"""R1: a re-read — N sources, named and scoped admission, per-well anneal history.

Spec: ``docs/SubAgent docs/reread_joint_read_spec.md`` §3.1-3.3, §5 (lane R1). The
fixture store is board 4's shape on 2026-12-17, built by the REAL code paths where the
real store's rows came from them:

==========================  ======================  ==================================
board 4 (live store)        here                    how
==========================  ======================  ==================================
074245Z fixedcast batch1    ``campaign1`` 5-12      ``run_autonomous_campaign``, mock
110019Z_handcast            ``hand1`` 1-4, 13-16    ``run_handcast_register`` (cure)
110019Z_adopt (aborted)     ``aborted_read``        ``_start_run`` + ``aborted``, 0 spectra
150556Z_adopt (done)        ``read1``               ``_start_run`` + ``done``, 128 spectra
batch-2 campaign            ``campaign2`` 18-31     ``run_autonomous_campaign``, mock
batch-2 run A               ``hand2`` 17, 32        ``run_handcast_register`` (cure)
==========================  ======================  ==================================

The two adopt runs are started by adopt's own ``_start_run`` from a real ``plan_read``
(so ``adoption.json`` is the writer's own bytes) and finished by ``finish_run``; their
spectra are inserted rows — 7 settle rounds + 1 production per well, as 150556Z holds
(112 + 16) — because only ``run_id`` and ``sample_uuid`` decide admission.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_adopt_reread as reread
from softae.core import campaign_adopt_sources as sources
from softae.core import campaign_handcast as core
from softae.core.campaign_adopt_plan import adoption_record, plan_adoption
from softae.core.campaign_adopt_reread import Reread
from softae.core.campaign_handcast_plan import plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from tests.support.handcast_fixtures import (
    BOARD,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_campaign_cast_only import (
    campaign_toml,
    eventing_anneal,
    load_fast_spec,
    run_cast_only_campaign,
)

CAMPAIGN1, CAMPAIGN2 = "castonly_b1", "castonly_b2"
HAND1, HAND2 = "batch1hand", "batch2hand"
RIG1, RIG2 = list(range(5, 13)), list(range(18, 32))
HAND1_WELLS = [(1, "P", 33.2, 80), (2, "P", 66.4, 160), (3, "P", 99.6, 240),
               (4, "A", 73.6, 160, "reference"), (13, "P", 49.8, 120), (14, "P", 33.2, 80),
               (15, "P", 66.4, 160), (16, "P", 99.6, 240)]
HAND2_WELLS = [(17, "P", 33.2, 80), (32, "P", 49.8, 120)]
HAND1_CHANNELS = sorted(w[0] for w in HAND1_WELLS)
HAND2_CHANNELS = sorted(w[0] for w in HAND2_WELLS)
BATCH1 = list(range(1, 17))
BOARD_ALL = list(range(1, 33))
SETTLE_ROUNDS = 7                     # 150556Z: 7 settle rounds + 1 production read


def hand_sheet_text(wells, *, name: str, campaign: str, **kw) -> str:
    """A ``[handcast.cure]`` sheet over *wells*, cured by *campaign*."""
    text = sheet_text(wells, anneal=False, name=name, **kw)
    return text.replace("[solutions.P]",
                        f'[handcast.cure]\ncampaign = "{campaign}"\n\n[solutions.P]', 1)


def register(sheet, store, chemistry, with_run) -> str:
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


def insert_spectra(store, run_id: str, uuid_by_channel: dict[int, str], *,
                   rounds: int = SETTLE_ROUNDS) -> None:
    """*rounds* settle rows + one production row per well, under *run_id*."""
    rows = []
    for ch, uuid in sorted(uuid_by_channel.items()):
        for i in range(rounds + 1):
            rows.append((run_id, ch, f"2026-12-16T{15 + i:02d}:00:00+00:00", uuid,
                         "certified" if i == rounds else None))
    store._conn.executemany(
        "INSERT INTO measurements (run_id, channel, timestamp, sample_uuid, certification) "
        "VALUES (?, ?, ?, ?, ?)", rows)
    store._conn.commit()


def adopt_run(spec, plan, store, status: str) -> str:
    """A finished adopt run started by adopt's own writer (``adoption.json`` included)."""
    run_id = adopt._start_run(spec, plan, store)
    store.finish_run(run_id, status)
    return run_id


def _campaign(root: Path, store, name: str, channels: list[int]) -> str:
    """A real cast-only campaign over *channels* (mock rig, eventing anneal).

    The grid holds one point per thickness choice, cast twice: seven choices for
    batch 2's fourteen wells (the shared toml carries four, batch 1's eight).
    """
    path = root / f"{name}.toml"
    text = campaign_toml(name=name, channels=tuple(channels))
    if len(channels) > 8:
        text = text.replace("choices = [200.0, 225.0, 250.0, 270.0]",
                            "choices = [200.0, 210.0, 225.0, 235.0, 250.0, 260.0, 270.0]")
    path.write_text(text, encoding="utf-8")
    result = run_cast_only_campaign(load_fast_spec(path), store)
    assert result.park_reason is None
    return result.run_id


def build_board(root: Path) -> dict:
    """The board-4 shape (module docstring) under *root*; returns names and run ids."""
    with pytest.MonkeyPatch.context() as mp:
        chemistry = use_handcast_chemistry(mp, root / "chem")
        eventing_anneal(mp)
        project = root / "proj"
        out: dict = {"project": project}
        with DataStore(project) as store:
            make_board(store)
            out["campaign1"] = _campaign(root, store, CAMPAIGN1, RIG1)
            out["sheet1"] = write_sheet(root / "hand1.toml", hand_sheet_text(
                HAND1_WELLS, name=HAND1, campaign=CAMPAIGN1))
            sheet1 = load_sheet(out["sheet1"])
            out["hand1"] = register(sheet1, store, chemistry, out["campaign1"])
            read_plan = core.plan_read(sheet1, store, out["hand1"])
            assert read_plan.ok, read_plan.refusals
            out["aborted_read"] = adopt_run(sheet1.spec, read_plan, store, "aborted")
            out["read1"] = adopt_run(sheet1.spec, read_plan, store, "done")
            insert_spectra(store, out["read1"], read_plan.sample_uuid_by_channel)
            # The batch-2 hand cast ends after batch 1's cure and before batch 2's
            # campaign starts (13:01 -05:00 vs 18:33Z on the rig).
            cast_at = datetime.now(timezone.utc).isoformat()
            out["campaign2"] = _campaign(root, store, CAMPAIGN2, RIG2)
            out["sheet2"] = write_sheet(root / "hand2.toml", hand_sheet_text(
                HAND2_WELLS, name=HAND2, campaign=CAMPAIGN2,
                cast_start=cast_at, cast_end=cast_at))
            out["hand2"] = register(load_sheet(out["sheet2"]), store, chemistry,
                                    out["campaign2"])
    return out


@pytest.fixture(scope="module")
def board4(tmp_path_factory) -> dict:
    """Board 4 after batch 2's cast and cure, before its read. Never mutated."""
    return build_board(tmp_path_factory.mktemp("reread_board4"))


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def board(tmp_path, board4) -> dict:
    """A per-test copy of :func:`board4` (a refusal case may alter it)."""
    return {**board4, "project": Path(shutil.copytree(board4["project"], tmp_path / "proj"))}


def test_fixture_board4_shape_mirrors_live_store(board4):
    """The facts the plan reads: who owns which wells, statuses, 128 spectra."""
    with DataStore(board4["project"]) as store:
        runs = {r["run_id"]: r for r in store.query_runs()}
        occupancy = {r["electrode"]: r for r in store.electrode_occupancy_rows(BOARD)}
        spectra = store.query_measurements()
    assert sorted(occupancy) == BOARD_ALL
    owner = {ch: r["run_id"] for ch, r in occupancy.items()}
    assert {ch for ch, run in owner.items() if run == board4["hand1"]} == set(HAND1_CHANNELS)
    assert {ch for ch, run in owner.items() if run == board4["campaign1"]} == set(RIG1)
    assert {ch for ch, run in owner.items() if run == board4["campaign2"]} == set(RIG2)
    assert {ch for ch, run in owner.items() if run == board4["hand2"]} == set(HAND2_CHANNELS)
    assert (runs[board4["read1"]]["status"], runs[board4["aborted_read"]]["status"]) == (
        "done", "aborted")
    assert {runs[board4[k]]["workflow_mode"] for k in ("read1", "aborted_read")} == {
        adopt.ADOPT_MODE}
    assert len(spectra) == 128 and {m["run_id"] for m in spectra} == {board4["read1"]}
    assert {m["sample_uuid"] for m in spectra} == {occupancy[ch]["sample_uuid"]
                                                  for ch in BATCH1}


# ── helpers over the fixture ─────────────────────────────────────────────────

def _uuids(store, channels) -> dict[int, str]:
    rows = {r["electrode"]: r["sample_uuid"] for r in store.electrode_occupancy_rows(BOARD)}
    return {ch: rows[ch] for ch in channels}


def _reread_plan(b: dict, store, **kw):
    """Batch 2's read: run A (17, 32) + its cure + a re-read of the named reads."""
    reads = kw.pop("reads", (b["read1"],))
    return plan_adoption(load_sheet(b["sheet2"]).spec, store, b["hand2"],
                         extra_runs=kw.pop("extra_runs", (b["campaign2"],)),
                         reread=Reread(reads=tuple(reads), **kw))


def _source_plans(b: dict, store) -> dict:
    """The four sources, each planned against its own spec."""
    s1, s2 = load_sheet(b["sheet1"]).spec, load_sheet(b["sheet2"]).spec
    cure, _r, _u = sources.plan_extra(s2, store, b["campaign2"])
    hand1, _r = reread.plan_reread_source(s2, store, b["hand1"])
    rig1, _r = reread.plan_reread_source(s2, store, b["campaign1"])
    return {"primary": sources.plan_source(s2, store, b["hand2"]), "cure": cure,
            "hand1": hand1, "rig1": rig1, "spec1": s1}


def _with(plan, **source_kw):
    return dataclasses.replace(plan, source=dataclasses.replace(plan.source, **source_kw))


def _edit_json(path: Path, edit) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── admission: asked for by name, scoped ─────────────────────────────────────

def test_plan_adoption_reread_undeclared_already_measured_refused(board4, chemistry):
    """No re-read declared: re-adopting batch 1 is today's refusal, word for word."""
    with DataStore(board4["project"]) as store:
        plan = plan_adoption(load_sheet(board4["sheet1"]).spec, store, board4["hand1"],
                             extra_runs=(board4["campaign1"],))
    assert plan.refusals == ("16 adopted sample id(s) already carry spectra in this store "
                             "(a finished adoption, or another run's read)",)
    assert plan.reread is None


def test_plan_adoption_reread_declared_prior_read_admitted(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store)
        batch1 = set(_uuids(store, BATCH1).values())
        admitted = reread.admitted_ids(store, set(plan.sample_uuid_by_channel.values()),
                                       (board4["read1"],))
    assert plan.ok, plan.refusals
    assert plan.channels == BOARD_ALL and admitted == batch1
    again = {w.channel: w.reread_of for w in plan.wells}
    assert all(again[ch] == (board4["read1"],) for ch in BATCH1)
    assert all(again[ch] == () for ch in range(17, 33))
    assert f"RE-READ: wells {BATCH1} from {[board4['read1']]}" in plan.describe()


def test_plan_adoption_reread_spectrum_from_unnamed_run_still_refused(board, chemistry):
    """Admission is scoped: one spectrum from a run the re-read does not name refuses
    that id, by the run's name, while the other fifteen stay admitted."""
    with DataStore(board["project"]) as store:
        other = store.start_run("manual_eis", mode="full", campaign="manual")
        store.finish_run(other, "done")
        insert_spectra(store, other, {8: _uuids(store, [8])[8]}, rounds=0)
        plan = _reread_plan(board, store)
        admitted = reread.admitted_ids(store, set(plan.sample_uuid_by_channel.values()),
                                       (board["read1"],))
        uuid8 = _uuids(store, [8])[8]
    assert any(r.startswith("1 adopted sample id(s) carry spectra from run(s) the re-read "
                            f"does not name: ['{other}']") for r in plan.refusals), plan.refusals
    assert uuid8 not in admitted and len(admitted) == 15


def test_plan_adoption_reread_prior_read_not_done_refused(board4, chemistry):
    """110019Z_adopt was aborted before any read (0 spectra): it cannot be named, alone
    or beside the finished read."""
    with DataStore(board4["project"]) as store:
        alone = _reread_plan(board4, store, reads=(board4["aborted_read"],))
        both = _reread_plan(board4, store, reads=(board4["read1"], board4["aborted_read"]))
    why = (f"re-read names {board4['aborted_read']}, which ended 'aborted': only a "
           "finished read ('done') is read again")
    assert why in alone.refusals and why in both.refusals
    # a refused read contributes no source: nothing of batch 1 is planned from it
    assert [s.role for s in alone.sources] == ["primary", "extra"]


def test_plan_adoption_reread_prior_read_other_board_refused(board, chemistry):
    with DataStore(board["project"]) as store:
        _edit_json(store.run_dir(board["read1"]) / adopt.ADOPTION_SIDECAR,
                   lambda d: d.update(board_id=BOARD - 1))
        plan = _reread_plan(board, store)
    assert (f"re-read names {board['read1']}, a read of board {BOARD - 1}, not of board "
            f"{BOARD} (the board on the rig)") in plan.refusals


def test_plan_adoption_reread_source_well_recast_refused(board, chemistry):
    with DataStore(board["project"]) as store:
        old = _uuids(store, [6])[6]
        store._conn.execute("UPDATE electrode_occupancy SET sample_uuid = 'SAM-recast' "
                            "WHERE board_id = ? AND electrode = 6", (BOARD,))
        store._conn.commit()
        plan = _reread_plan(board, store)
    assert any(r.startswith(f"ch6: read {board['read1']} read sample {old}, but board "
                            f"{BOARD} now holds SAM-recast there") for r in plan.refusals)


def test_plan_adoption_reread_without_cure_refused(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store, extra_runs=())
    assert plan.refusals[-1].startswith("a re-read is read with its campaign cure")


# ── N sources ────────────────────────────────────────────────────────────────

def test_merge_sources_four_sources_thirty_two_wells_merged(board4, chemistry):
    b = board4
    with DataStore(b["project"]) as store:
        plan = _reread_plan(b, store)
    assert plan.ok, plan.refusals
    assert [(s.run_id, s.role, s.method) for s in plan.sources] == [
        (b["hand2"], "primary", "hand"), (b["campaign2"], "extra", "rig"),
        (b["hand1"], "reread", "hand"), (b["campaign1"], "reread", "rig")]
    owner = {ch: plan.source_of(ch) for ch in BOARD_ALL}
    assert owner == {**{ch: b["hand1"] for ch in HAND1_CHANNELS},
                     **{ch: b["campaign1"] for ch in RIG1},
                     **{ch: b["campaign2"] for ch in RIG2},
                     **{ch: b["hand2"] for ch in HAND2_CHANNELS}}
    assert len(set(plan.sample_uuid_by_channel.values())) == 32
    assert plan.anneal_run_id == b["campaign2"]


def test_merge_sources_any_pair_channel_collision_refused(board4, chemistry):
    """Two RE-READ sources clashing — neither is the primary — is still refused."""
    with DataStore(board4["project"]) as store:
        p = _source_plans(board4, store)
    clash = _with(p["hand1"], channels=p["hand1"].source.channels + (5,))
    out = sources._merge_refusals(p["primary"], p["cure"], clash, p["rig1"])
    assert out == [f"channel(s) [5] are cast by both {board4['hand1']} and "
                   f"{board4['campaign1']}"]
    assert sources._merge_refusals(p["primary"], p["cure"], p["hand1"], p["rig1"]) == []


def test_merge_sources_any_pair_duplicate_uuid_refused(board4, chemistry):
    with DataStore(board4["project"]) as store:
        p = _source_plans(board4, store)
    shared = sorted(p["hand1"].occupancy_uuids)[0]
    dup = dataclasses.replace(p["rig1"], occupancy_uuids=p["rig1"].occupancy_uuids | {shared})
    out = sources._merge_refusals(p["primary"], p["cure"], p["hand1"], dup)
    assert out == [f"sample id(s) ['{shared}'] belong to both sources"]


def test_merge_sources_second_cure_source_refused(board4, chemistry):
    with DataStore(board4["project"]) as store:
        p = _source_plans(board4, store)
        named = _reread_plan(board4, store,
                             extra_runs=(board4["campaign2"], board4["campaign1"]))
    out = sources._merge_refusals(p["primary"], p["cure"], p["hand1"],
                                  _with(p["rig1"], role=sources.ROLE_EXTRA))
    assert out == [f"more than one cure source {[board4['campaign2'], board4['campaign1']]}"
                   ": one read follows one cure, and every other source is a re-read"]
    assert named.refusals[-1].startswith("one extra source is supported (the campaign cure)")


def test_source_spec_handcast_run_loaded_from_sheet_copy(board4, chemistry):
    with DataStore(board4["project"]) as store:
        spec, why = sources.source_spec(store, board4["hand1"])
        copy = store.run_dir(board4["hand1"]) / "handcast_source.toml"
        assert not (store.run_dir(board4["hand1"]) / sources.PROVENANCE).exists()
        assert copy.read_bytes() == Path(board4["sheet1"]).read_bytes()
    sheet = load_sheet(board4["sheet1"])
    assert why is None and spec.name == HAND1 == sheet.spec.name
    assert spec.parameter_space == sheet.spec.parameter_space


def test_source_spec_handcast_copy_unloadable_refused_by_name(board, chemistry):
    with DataStore(board["project"]) as store:
        (store.run_dir(board["hand1"]) / "handcast_source.toml").write_text(
            "[handcast]\n", encoding="utf-8")
        spec, why = sources.source_spec(store, board["hand1"])
    assert spec is None
    assert why.startswith(f"run {board['hand1']}'s handcast_source.toml spec cannot be "
                          "loaded: KeyError")


# ── anneal history ───────────────────────────────────────────────────────────

def test_anneal_history_reread_wells_two_anneals_in_order(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store)
    for w in plan.wells:
        if w.channel in BATCH1:
            assert [a["run"] for a in w.anneals] == [board4["campaign1"], board4["campaign2"]]
            first, second = w.anneals
            assert first["hold_ended"] <= second["hold_started"]
            assert all(a["target_C"] == 95 and a["held_s"] is not None for a in w.anneals)


def test_anneal_history_first_read_wells_one_anneal(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store)
    for w in plan.wells:
        if w.channel > 16:
            assert [a["run"] for a in w.anneals] == [board4["campaign2"]], w.channel
            assert set(w.anneals[0]) == {"run", "target_C", "held_s", "hold_started",
                                         "hold_ended"}


def test_thermal_history_json_compact_cast_end_then_anneals(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store)
    well = next(w for w in plan.wells if w.channel == 1)
    text = reread.thermal_history_json(well)
    assert " " not in text.replace("-05:00", "")[:40]
    assert json.loads(text) == {"cast_ended": well.cast_ended_at,
                                "anneals": [dict(a) for a in well.anneals]}


def test_anneal_history_ramp_before_cast_end_excluded():
    anneals = [{"run": "late", "ramp_started": "2026-12-17T19:00:00+00:00"},
               {"run": "early", "ramp_started": "2026-12-16T08:43:07+00:00"}]
    kept = reread.anneal_history(anneals, "2026-12-17T13:01:00-05:00")
    assert [a["run"] for a in kept] == ["late"]
    assert [a["run"] for a in reread.anneal_history(anneals, "2026-12-15T17:15:00-05:00")] \
        == ["early", "late"]
    # a campaign's last well_cast and its anneal_started can share one clock tick
    assert [a["run"] for a in reread.anneal_history(anneals, "2026-12-17T19:00:00Z")] == [
        "late"]


# ── records ──────────────────────────────────────────────────────────────────

def _head_adoption_record(plan) -> dict:
    """``adoption_record`` exactly as HEAD (ca0a16b) wrote it: the byte-identity oracle."""
    multi = bool(plan.sources)

    def _well(w):
        row = {"channel": w.channel, "sample_uuid": w.sample_uuid,
               "iteration": w.iteration, "params": w.params,
               "predicted_thickness_um": w.predicted_thickness_um,
               "thickness_run_id": plan.source_of(w.channel)}
        if multi:
            row.update(source_run_id=plan.source_of(w.channel), method=w.method,
                       cast_started_at=w.cast_started_at, cast_ended_at=w.cast_ended_at)
        return row

    record = {
        "adopted_from": plan.dead_run_id,
        "board_id": plan.board_id,
        "wells": [_well(w) for w in plan.wells],
        "anneal": None if plan.anneal is None else plan.anneal.as_event(plan.dead_run_id),
    }
    if multi:
        record.update(sources=[s.as_record() for s in plan.sources],
                      anneal_run_id=plan.anneal_run_id)
        if record["anneal"] is not None:
            record["anneal"]["anneal_run_id"] = plan.anneal_run_id
    return record


def test_adoption_record_without_reread_byte_identical(board4, chemistry):
    b = board4
    with DataStore(b["project"]) as store:
        plans = [plan_adoption(load_sheet(b["sheet2"]).spec, store, b["hand2"],
                               extra_runs=(b["campaign2"],)),
                 core.plan_read(load_sheet(b["sheet2"]), store, b["hand2"]),
                 plan_adoption(load_sheet(b["sheet1"]).spec, store, b["hand1"])]
    assert plans[0].ok and plans[1].ok, (plans[0].refusals, plans[1].refusals)
    for plan in plans:
        assert json.dumps(adoption_record(plan), indent=2, default=str) == \
            json.dumps(_head_adoption_record(plan), indent=2, default=str)
        assert all((w.reread_of, w.anneals, w.altered) == ((), (), None) for w in plan.wells)


def test_adoption_record_reread_wells_carry_prior_ids_anneals_altered(board4, chemistry):
    altered = {"at": "2026-12-17T12:00:00-05:00", "note": "strip removed",
               "evidence_measurement_ids": [5094, 5095]}
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store, reason="joint read", altered={8: altered})
        ids = {m["sample_uuid"]: m["measurement_id"] for m in store.query_measurements()}
    assert plan.ok, plan.refusals
    record = adoption_record(plan)
    assert record["reread"] == {"reads": [board4["read1"]], "reason": "joint read"}
    wells = {w["channel"]: w for w in record["wells"]}
    assert all(len(wells[ch]["prior_measurement_ids"]) == SETTLE_ROUNDS + 1 for ch in BATCH1)
    assert wells[1]["prior_measurement_ids"][-1] == ids[wells[1]["sample_uuid"]]
    assert all(wells[ch]["prior_measurement_ids"] == [] for ch in range(17, 33))
    assert wells[8]["altered"] == altered and wells[8]["poolable"] is False
    assert all(wells[ch]["poolable"] for ch in BOARD_ALL if ch != 8)
    assert [a["run"] for a in wells[1]["anneals"]] == [board4["campaign1"],
                                                       board4["campaign2"]]
    assert "ALTERED ch8 at 2026-12-17T12:00:00-05:00" in plan.describe()


def test_plan_adoption_reread_altered_well_not_read_refused(board4, chemistry):
    with DataStore(board4["project"]) as store:
        plan = _reread_plan(board4, store, altered={40: {"note": "x"}})
    assert "altered well(s) [40] are not read by this plan" in plan.refusals


def test_plan_adoption_reread_writes_nothing_opens_nothing(board, chemistry, monkeypatch):
    from softae.drivers import factory

    project = board["project"]

    def _snapshot():
        return {p: p.read_bytes() for p in sorted(project.rglob("*")) if p.is_file()}

    def _no_rig(*_a, **_k):
        raise AssertionError("plan opened an instrument")

    monkeypatch.setattr(factory, "create_manager", _no_rig)
    before = _snapshot()
    with DataStore(project) as store:
        runs = len(store.query_runs())
        plan = _reread_plan(board, store)
        plan.describe()
        adoption_record(plan)
    assert plan.ok, plan.refusals
    after = _snapshot()
    assert sorted(map(str, after)) == sorted(map(str, before))
    changed = [p for p in before if p.suffix != ".db-shm" and before[p] != after.get(p)]
    assert all(p.name.endswith((".db", ".db-wal")) for p in changed), changed
    with DataStore(project) as store:
        assert len(store.query_runs()) == runs
        assert len(store.query_measurements()) == 128
