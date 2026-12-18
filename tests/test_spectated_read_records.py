"""A re-read adoption on the mock rig: spectated cadence, records, rows (spec sec. 3.4-3.5, 10).

``reread_joint_read_spec.md``, ruling 2026-12-17. The plan is a hand-cast read's, with
R1's re-read fields set on its wells (``reread_of`` / ``anneals`` / ``altered``) the
way :func:`~softae.core.campaign_adopt_reread.annotate_wells` sets them: wells 1-2 are
re-read (2 is altered), 3 gates, 4 is the PAA reference. Mock rig, fake settle clock.

``run`` reads the spectated wells every 2nd round (the explicit sparse cadence);
``run0`` takes the default, 0: round 0 and the production read only (sec. 10).
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from softae.analysis.equilibration import EXCLUDED_REFERENCE, EXCLUDED_SPECTATED
from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core.campaign_adopt_control import ABORTED_STATUS, AdoptionControl
from softae.core.campaign_adopt_reread import Reread
from softae.core.campaign_handcast_plan import plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from softae.workflows.workflow_executor import WorkflowExecutor
from tests.conftest import FakeClock
from tests.support.handcast_fixtures import (
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

REREAD, ALTERED_WELL, GATING, REFERENCE = (1, 2), 2, 3, 4
FIRST_READ = "20261216T150556Z_batch1hand_adopt"
ANNEAL_1 = {"run": "20261216T074245Z_batch1", "target_C": 95, "held_s": 7200.0,
            "hold_started": "2026-12-16T09:00:00+00:00",
            "hold_ended": "2026-12-16T11:00:00+00:00"}
ANNEAL_2 = {"run": "20261217T090000Z_batch2", "target_C": 95, "held_s": 7200.0,
            "hold_started": "2026-12-17T10:00:00+00:00",
            "hold_ended": "2026-12-17T12:00:00+00:00"}
ALTERED = {"at": "2026-12-17T10:00:00-05:00", "note": "film strip removed",
           "evidence_measurement_ids": [5094, 5095]}
#: The floor holds six rounds (0-5): rounds take no fake time, 240 s apart.
SHEET = dict(min_hold_s=1200.0, rh_band_pct=100.0)
_ROUND = re.compile(r"settle_eis_ch(\d+)_r(\d+)")


def _reread(plan):
    """R1's fields, as ``annotate_wells`` sets them on a two-source re-read."""
    wells = tuple(replace(w, reread_of=(FIRST_READ,) if w.channel in REREAD else (),
                          anneals=(ANNEAL_1, ANNEAL_2) if w.channel in REREAD else (ANNEAL_2,),
                          altered=dict(ALTERED) if w.channel == ALTERED_WELL else None)
                  for w in plan.wells)
    return replace(plan, wells=wells, reread=Reread(reads=(FIRST_READ,), reason="test",
                                                    altered={ALTERED_WELL: ALTERED}))


def _adopt(tmp, *, reread=True, control=None, step_hook=None, **adopt_kw):
    """Register run A, plan its read, re-read it on the mock rig. Returns a namespace.

    *adopt_kw* (``spectate_every``, ``roles``, ...) go to ``run_adoption``; absent, its
    defaults are in force."""
    import softae.core.production_read as production_read
    from softae.drivers.factory import create_manager

    project = tmp / "proj"
    events: list[dict] = []
    read_tags: dict[int, dict] = {}
    clock = FakeClock()
    with pytest.MonkeyPatch.context() as mp:
        chem, sols = use_handcast_chemistry(mp, tmp / "chem")
        real_read = production_read.take_production_read

        async def _read(*a, extra_tags_by_channel=None, **k):   # the relay, as handed over
            read_tags.update(extra_tags_by_channel or {})
            return await real_read(*a, extra_tags_by_channel=extra_tags_by_channel, **k)

        mp.setattr(production_read, "take_production_read", _read)
        if step_hook is not None:
            real = WorkflowExecutor._run_step

            async def _step(self, step, *a, **k):
                result = await real(self, step, *a, **k)
                step_hook(step.name)
                return result

            mp.setattr(WorkflowExecutor, "_run_step", _step)
        sheet = load_sheet(write_sheet(tmp / "s.toml", sheet_text(**SHEET)))
        with DataStore(project) as store:
            make_board(store)

            async def _go():
                manager = create_manager(mock=True)
                await manager.connect_all()
                try:
                    run_a = await core.run_handcast_register(
                        plan_handcast(sheet, store, chem=chem, sols=sols),
                        manager=manager, data_store=store)
                    plan = core.plan_read(sheet, store, run_a)
                    plan = _reread(plan) if reread else plan
                    return run_a, plan, await adopt.run_adoption(
                        sheet.spec, plan, manager=manager, data_store=store,
                        on_event=events.append, sleep=clock.sleep, now=clock.now,
                        settle_exclude=sheet.reference_channels, control=control,
                        **adopt_kw)
                finally:
                    await manager.disconnect_all()

            outcome: dict = {}
            try:
                outcome["run_a"], outcome["plan"], outcome["result"] = asyncio.run(_go())
            except (adopt.AdoptionAborted, adopt.AdoptionRefused) as exc:
                outcome["error"] = exc
            run_b = next((r["run_id"] for r in store.query_runs()
                          if r["workflow_mode"] == adopt.ADOPT_MODE), None)
            if run_b is None:                           # refused before anything was written
                return SimpleNamespace(run_b=None, events=events, **outcome)
            run_dir = store.run_dir(run_b)
            read = lambda name: (json.loads((run_dir / name).read_text(encoding="utf-8"))  # noqa: E731
                                 if (run_dir / name).is_file() else None)
            return SimpleNamespace(
                run_b=run_b, events=events, rows=store.query_measurements(run_id=run_b),
                settle=read("settle.json"), adoption=read("adoption.json"),
                status=store.run_outcome(run_b)["status"],
                doe=store.query_doe_parameters(run_id=run_b), read_tags=read_tags, **outcome)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return _adopt(tmp_path_factory.mktemp("reread"), spectate_every=2)


@pytest.fixture(scope="module")
def run0(tmp_path_factory):
    return _adopt(tmp_path_factory.mktemp("reread0"))


def _settle_rows(rows):
    return [m for m in rows if m.get("certification") is None]


def _rounds_by_channel(rows) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for m in _settle_rows(rows):
        ch, i = map(int, _ROUND.search(str(m["payload_path"])).groups())
        assert ch == m["channel"]
        out.setdefault(ch, []).append(i)
    return {ch: sorted(rounds) for ch, rounds in out.items()}


def test_run_adoption_reread_wells_measured_on_even_rounds_only(run):
    n = run.settle[0]["n_rounds"]
    assert n >= 5, n                                   # enough rounds to see the cadence
    by_channel = _rounds_by_channel(run.rows)
    for ch in REREAD:
        assert by_channel[ch] == list(range(0, n, 2))
    for ch in (GATING, REFERENCE):
        assert by_channel[ch] == list(range(n))
    measured = {e["round"]: e["measured"] for e in run.events if e["type"] == "settle_round"}
    assert measured[0] == [GATING, REFERENCE, *REREAD]       # gating and reference first
    assert measured[1] == [GATING, REFERENCE]


def test_run_adoption_production_read_reads_all_channels_with_spectate(run):
    production = [m for m in run.rows if m.get("certification") is not None]
    assert sorted(m["channel"] for m in production) == [1, 2, 3, 4]
    assert run.result.status == "done" and run.result.n_measured == 4
    words = {m["channel"]: m["well_verdict"] for m in production}
    assert words[1] == words[2] == EXCLUDED_SPECTATED
    assert words[REFERENCE] == EXCLUDED_REFERENCE
    # `settle_excluded` rides the production step's tags (no column stores it).
    assert {ch: t.get("settle_excluded") for ch, t in run.read_tags.items()} == {
        1: EXCLUDED_SPECTATED, 2: EXCLUDED_SPECTATED, GATING: None,
        REFERENCE: EXCLUDED_REFERENCE}


def test_run_adoption_settle_json_spectated_by_channel_rounds_and_word(run):
    settle = run.settle[0]
    n = settle["n_rounds"]
    planned = list(range(0, n, 2))
    assert settle["spectate_every"] == 2
    assert {settle["excluded"][str(ch)] for ch in REREAD} == {EXCLUDED_SPECTATED}
    assert {settle["deviation_by_channel"][str(ch)]["word"] for ch in REREAD} == {
        EXCLUDED_SPECTATED}
    for ch in REREAD:
        record = settle["spectated_by_channel"][str(ch)]
        assert record["rounds"] == planned
        assert record["window_rounds"] == planned[-3:]
        assert record["spectator_word"] not in (None, EXCLUDED_SPECTATED)
        assert "word" not in record
    assert set(settle["spectated_by_channel"]) == {"1", "2"}
    assert run.adoption["settle_spectated"] == {"channels": [1, 2], "every": 2}


def test_run_adoption_reread_rows_carry_existing_uuids_under_new_run(run):
    uuids = {w.channel: w.sample_uuid for w in run.plan.wells}
    assert {m["run_id"] for m in run.rows} == {run.run_b} != {run.run_a}
    assert all(m["sample_uuid"] == uuids[m["channel"]] for m in run.rows)
    assert {w["channel"]: w["reread_of"] for w in run.adoption["wells"]} == {
        1: [FIRST_READ], 2: [FIRST_READ], 3: [], 4: []}


def test_run_adoption_thermal_history_json_lists_anneals(run):
    for m in run.rows:
        history = json.loads(m["thermal_history"])
        runs = [a["run"] for a in history["anneals"]]
        assert runs == ([ANNEAL_1["run"], ANNEAL_2["run"]] if m["channel"] in REREAD
                        else [ANNEAL_2["run"]]), m["payload_path"]
    assert {bool(m.get("certification")) for m in run.rows} == {True, False}


def test_run_adoption_altered_rows_marked_not_poolable(run):
    altered = [m for m in run.rows if m["channel"] == ALTERED_WELL]
    assert altered and len(altered) == len(_rounds_by_channel(run.rows)[ALTERED_WELL]) + 1
    assert {m["invalid_reason"] for m in altered} == {
        f"not_poolable: altered {ALTERED['at']} ({ALTERED['note']})"}
    assert all(m["invalid_reason"] is None for m in run.rows if m["channel"] != ALTERED_WELL)
    well = next(w for w in run.adoption["wells"] if w["channel"] == ALTERED_WELL)
    assert well["poolable"] is False


def test_run_adoption_abort_during_spectated_round_parks_as_before(tmp_path, monkeypatch):
    """Abort right after a spectated well's round-2 sweep: the same park, status and
    error the 16-well read gives (``test_adopt_control``), and no production read."""
    from softae.core import shutdown

    control = AdoptionControl()
    parks: list[str] = []
    real_park = shutdown.park_on_shutdown
    monkeypatch.setattr(shutdown, "park_on_shutdown",
                        lambda manager, reason: parks.append(reason) or real_park(manager, reason))

    def _hook(name: str) -> None:
        if name == f"settle_eis_ch{REREAD[0]}_r2":
            control.abort("test abort in a spectated round")

    aborted = _adopt(tmp_path, control=control, step_hook=_hook, spectate_every=2)
    assert isinstance(aborted.error, adopt.AdoptionAborted)
    assert aborted.error.stage == "settle_round"
    assert aborted.status == ABORTED_STATUS and len(parks) == 1
    finished = [e for e in aborted.events if e["type"] == "run_finished"]
    assert finished[-1]["status"] == ABORTED_STATUS
    assert [e["round"] for e in aborted.events if e["type"] == "settle_round"] == [0, 1]
    assert not [m for m in aborted.rows if m.get("certification") is not None]
    assert aborted.doe == []
    # Rows the aborted round did take are still marked: the mark runs in `finally`.
    assert all(m["invalid_reason"] for m in aborted.rows if m["channel"] == ALTERED_WELL)


def test_run_adoption_without_reread_wells_records_unchanged(tmp_path):
    """No re-read well: no cadence, no new keys, no stamp, no mark (the R3 contract)."""
    plain = _adopt(tmp_path, reread=False)
    settle = plain.settle[0]
    assert "spectate_every" not in settle and "spectated_by_channel" not in settle
    assert "settle_spectated" not in plain.adoption
    assert all("measured" not in e for e in plain.events if e["type"] == "settle_round")
    assert {m["thermal_history"] for m in plain.rows} == {""}
    assert {m["invalid_reason"] for m in plain.rows} == {None}
    n = settle["n_rounds"]
    assert all(rounds == list(range(n)) for rounds in _rounds_by_channel(plain.rows).values())


def test_run_adoption_failed_read_spectated_fallback_names_its_round(tmp_path, monkeypatch):
    """The production read fails outright: every well falls back to its newest settle
    spectrum, and a spectated well's -- older than the last round -- says which round."""
    import softae.core.production_read as production_read

    async def _fail(*_a, **_k):
        raise RuntimeError("read failed")

    monkeypatch.setattr(production_read, "take_production_read", _fail)
    failed = _adopt(tmp_path, spectate_every=2)
    n = failed.settle[0]["n_rounds"]
    assert (n - 1) % 2 == 1, n                         # the last round spectated nothing
    fell = {e["channel"]: e["fell_back_to"] for e in failed.events
            if e["type"] == "production_read_incomplete"}
    newest = max(range(0, n, 2))
    assert fell == {1: f"settle_round_{newest}", 2: f"settle_round_{newest}",
                    GATING: "last_settle_round", REFERENCE: "last_settle_round"}
    assert failed.result.n_measured == 4


# ── the default, 0: round 0 and the production read only (spec sec. 10) ──────

def test_run_adoption_spectate_zero_rows_are_round_zero_and_production_only(run0):
    n = run0.settle[0]["n_rounds"]
    assert n >= 5, n
    by_channel = _rounds_by_channel(run0.rows)
    production = [m for m in run0.rows if m.get("certification") is not None]
    for ch in REREAD:
        assert by_channel[ch] == [0]                         # one settle row ...
        assert [m["channel"] for m in production].count(ch) == 1   # ... and one read
    for ch in (GATING, REFERENCE):
        assert by_channel[ch] == list(range(n))
    measured = {e["round"]: e["measured"] for e in run0.events if e["type"] == "settle_round"}
    assert measured[0] == [GATING, REFERENCE, *REREAD]
    assert all(measured[i] == [GATING, REFERENCE] for i in range(1, n))
    assert run0.result.status == "done" and run0.result.n_measured == 4


def test_run_adoption_spectate_zero_records_every_zero_no_word(run0):
    settle = run0.settle[0]
    assert settle["spectate_every"] == 0
    assert run0.adoption["settle_spectated"] == {"channels": [1, 2], "every": 0}
    for ch in REREAD:
        record = settle["spectated_by_channel"][str(ch)]
        assert (record["rounds"], record["window_rounds"]) == ([0], [])
        assert record["spectator_word"] is None
        assert "one settle point by design" in record["reason"]
        assert settle["excluded"][str(ch)] == EXCLUDED_SPECTATED
    verdict = next(e for e in run0.events if e["type"] == "settle_verdict")
    assert verdict["spectate_every"] == 0


def test_run_adoption_failed_read_spectate_zero_fallback_names_round_zero(
        tmp_path, monkeypatch):
    import softae.core.production_read as production_read

    async def _fail(*_a, **_k):
        raise RuntimeError("read failed")

    monkeypatch.setattr(production_read, "take_production_read", _fail)
    failed = _adopt(tmp_path)
    fell = {e["channel"]: e["fell_back_to"] for e in failed.events
            if e["type"] == "production_read_incomplete"}
    assert fell == {1: "settle_round_0", 2: "settle_round_0",
                    GATING: "last_settle_round", REFERENCE: "last_settle_round"}


@pytest.mark.parametrize("every", [-1, 1.5, True, "0"])
def test_run_adoption_spectate_negative_refused_before_write(tmp_path, every):
    refused = _adopt(tmp_path, spectate_every=every)
    assert isinstance(refused.error, adopt.AdoptionRefused)
    assert "spectate_every" in str(refused.error)
    assert refused.run_b is None                     # no adopt run row, no run directory
    assert refused.events == []
