"""C1-C3: a run plan with no MEASURE phase casts and cures, and closes its wells cast-only.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.1 (ruled 2026-12-15). Before
C1 a formulate + anneal campaign closed every well ``trial_unmeasured`` and the
three-failure streak parked it (stage to 10 °C, dry purge, CRITICAL alert, exit 1).

The campaign helpers here (:func:`campaign_toml`, :func:`run_cast_only_campaign`,
:func:`eventing_anneal`) are shared with ``test_adopt_multi_source.py`` and
``test_handcast_with_run.py``. The campaign is REAL — ``run_autonomous_campaign`` on
the mock rig, ``time_scale = 0`` — not a hand-written store, so the source run the
adopt tests read is the shape production writes (SUBAGENT_RULES §3.2).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from softae.core import final_check as fc_mod
from softae.core import run_summary as rs
from softae.core.autonomous_loop import OUTCOME_CAST_ONLY, AutonomousLoop
from softae.core.autonomous_wiring import is_cast_only_plan
from softae.core.campaign_spec_io import load_campaign_spec
from softae.core.data_store import DataStore
from softae.optimizers import GridSearchOptimizer
from tests.support.handcast_fixtures import (
    BOARD,
    LICL,
    PEO,
    make_board,
    use_handcast_chemistry,
)

CAMPAIGN = "castonly_test"
#: The batch-1 campaign's shape: 8 rig wells 5-12, fenced by capacity 12.
RIG_CHANNELS = list(range(5, 13))


def campaign_toml(*, name: str = CAMPAIGN, channels=tuple(RIG_CHANNELS), measure: bool = False,
                  rest_temp_C: float = 27.0) -> str:
    """A composition-mode (σ) campaign over the fixture stocks, formulate + anneal."""
    chs = list(channels)
    tail = ('[[run_plan.phases]]\nkind = "measure"\nscope = "per_batch"\n' if measure else "")
    return f"""
name = "{name}"
pcb_name = "SoftAE_EIS_4Stripe"
objective = "auto"
optimizer = "grid"
seed = 7
channels = {chs}
batch = true
electrode_start = {chs[0]}
electrode_capacity = {chs[-1]}
budget = {len(chs) // 2}
replicates = 2
replicate_layout = "interleaved"
pump_ids = [0, 1, 2]

[parameter_space.thickness_um]
type = "categorical"
choices = [200.0, 225.0, 250.0, 270.0]

[general_formulation]
stocks = ["{PEO}", "{LICL}"]
thickness_basis = "dry"
budget_uL = 118.0
[general_formulation.pump_assignment]
"{PEO}" = 0
"{LICL}" = 2
[[general_formulation.axes]]
kind = "molar_ratio"
a = "Ethylene oxide"
b = "Lithium chloride"
low = 18.0
high = 18.0
basis = "volume"

[measurement]
modality = "eis"
enabled = true
preset = "Extended"

[conditions]
name = "baseline"
temp_setpoint_C = 27.0
rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind = "formulate"
scope = "per_sample"

[[run_plan.phases]]
kind = "anneal"
scope = "per_batch"
anneal_task = "anneal_95C_2h"
  [run_plan.phases.conditions]
  name = "anneal"
  temp_setpoint_C = {rest_temp_C}
  rh_setpoint_pct = 22.0
{tail}"""


def load_fast_spec(path: Path):
    """The file's spec at ``time_scale = 0`` (not spellable in TOML)."""
    return dataclasses.replace(load_campaign_spec(path), time_scale=0.0)


def eventing_anneal(monkeypatch, *, aborted: bool = False, end: bool = True) -> None:
    """The mock anneal, emitting the real driver's hold events (F7: the mock emits none)."""
    from softae.drivers.mock_temp_controller import MockTempController

    original = MockTempController.anneal

    def _anneal(self, target_temp_C, hold_time_s, *args, **kwargs):
        self._note("anneal_started", target_C=target_temp_C)
        self._note("anneal_hold_started", target_C=target_temp_C, hold_s=hold_time_s,
                   pv_C=target_temp_C)
        original(self, target_temp_C, hold_time_s, *args, **kwargs)
        if end:
            self._note("anneal_hold_ended", held_s=hold_time_s, excursion_C=0.0,
                       aborted=aborted)
        self._note("anneal_restored")

    monkeypatch.setattr(MockTempController, "anneal", _anneal)


def run_cast_only_campaign(spec, store) -> object:
    """``run_autonomous_campaign`` on a connected mock rig (fast conditions)."""
    from softae.core.autonomous_wiring import run_autonomous_campaign
    from softae.drivers.mock_factory import create_mock_manager
    from softae.tools.eis_validate_mock import install_fast_conditions

    async def _go():
        manager = create_mock_manager({})
        install_fast_conditions(manager)
        await manager.connect_all()
        try:
            return await run_autonomous_campaign(spec, manager=manager, data_store=store)
        finally:
            await manager.disconnect_all()

    return asyncio.run(_go())


def events(store, run_id) -> list[dict]:
    path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def store(tmp_path):
    with DataStore(tmp_path / "proj") as s:
        make_board(s)
        yield s


# ── the loop (C1) ────────────────────────────────────────────────────────────

SPACE = {"x": {"type": "float", "low": 0.0, "high": 10.0}}


def _loop(path: str, store, run_id, manager, n: int, *, cast_only: bool, told: list):
    """*n* wells through one of the three trial paths; every extractor says "not measured"."""
    from softae.core.electrode_allocator import ElectrodeAllocator
    from softae.workflows.workflow_model import Workflow

    optimizer = GridSearchOptimizer(SPACE, n_points=max(n, 2))
    original_tell = optimizer.tell
    optimizer.tell = lambda *a, **k: (told.append(a), original_tell(*a, **k))
    empty = Workflow(name="empty_trial")
    common = dict(optimizer=optimizer, workflow_template=empty, manager=manager,
                  data_store=store, run_id=run_id, auto_approve=True, max_iterations=n,
                  park_after_failed_trials=3, convergence_fn=lambda h: False,
                  cast_only=cast_only)
    none = lambda *_a: None  # noqa: E731 - "no observation", the probe's F1 extraction
    if path == "single":
        return AutonomousLoop(objective_extractor=none, **common)
    if path == "batch":
        return AutonomousLoop(objective_extractor=none, batch_size=n,
                              batch_workflow_builder=lambda batch: empty,
                              batch_objective_extractor=none, **common)
    return AutonomousLoop(objective_extractor=none, batch_size=n,
                          electrode_allocator=ElectrodeAllocator(capacity=max(n, 2)),
                          placement_workflow_builder=lambda batch, chs: empty,
                          placement_objective_extractor=none, **common)


def _drive(path: str, store, n: int, *, cast_only: bool):
    from softae.drivers.factory import create_manager

    run_id = store.start_run("castonly_loop", "{}")
    told: list = []
    hooks = {"cast_only": [], "unmeasured": [], "park": []}

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        try:
            loop = _loop(path, store, run_id, manager, n, cast_only=cast_only, told=told)
            loop.on_well_cast_only = hooks["cast_only"].append
            loop.on_trial_unmeasured = hooks["unmeasured"].append
            loop.on_park = hooks["park"].append
            await loop.run()
            return loop
        finally:
            await manager.disconnect_all()

    loop = asyncio.run(_go())
    return loop, run_id, told, hooks


@pytest.mark.parametrize("path", ["single", "batch", "placement"])
def test_loop_cast_only_plan_closes_wells_without_park(tmp_path, path):
    with DataStore(tmp_path / "p") as store:
        loop, run_id, told, hooks = _drive(path, store, 5, cast_only=True)
        rows = store.query_doe_parameters(run_id=run_id)
    assert loop.park_reason is None and hooks["park"] == []
    assert hooks["unmeasured"] == [] and len(hooks["cast_only"]) == 5
    assert told == []
    assert [r["outcome"] for r in rows] == [OUTCOME_CAST_ONLY] * 5
    assert all(r["objective_value"] is None for r in rows)
    assert loop.iteration == 5                       # every well advanced its iteration


@pytest.mark.parametrize("path", ["single", "batch", "placement"])
def test_loop_measuring_plan_unmeasured_wells_still_park(tmp_path, path):
    """Regression: C1 keys on the plan's structure, never on an absent observation."""
    with DataStore(tmp_path / "p") as store:
        loop, run_id, told, hooks = _drive(path, store, 5, cast_only=False)
    assert loop.park_reason is not None and "consecutive trial failures" in loop.park_reason
    assert hooks["cast_only"] == [] and len(hooks["unmeasured"]) >= 3
    assert told == []


def test_is_cast_only_plan_structural_not_measurement_enabled(tmp_path, chemistry):
    measuring = tmp_path / "m.toml"
    measuring.write_text(campaign_toml(measure=True), encoding="utf-8")
    cast = tmp_path / "c.toml"
    cast.write_text(campaign_toml().replace("enabled = true", "enabled = false"),
                    encoding="utf-8")
    assert is_cast_only_plan(load_campaign_spec(cast))
    assert not is_cast_only_plan(load_campaign_spec(measuring))
    assert not is_cast_only_plan(dataclasses.replace(load_campaign_spec(cast), run_plan=None))


# ── the campaign (C1 wired) ──────────────────────────────────────────────────

def _spec_file(tmp_path, **kw) -> Path:
    path = tmp_path / "campaign.toml"
    path.write_text(campaign_toml(**kw), encoding="utf-8")
    return path


def test_campaign_cast_only_doe_rows_null_objective_optimizer_never_told(
        tmp_path, chemistry, store, monkeypatch):
    eventing_anneal(monkeypatch)
    result = run_cast_only_campaign(load_fast_spec(_spec_file(tmp_path)), store)
    assert result.park_reason is None
    assert result.history == [] and result.best_objective is None
    rows = store.query_doe_parameters(run_id=result.run_id)
    assert sorted(r["channel"] for r in rows) == RIG_CHANNELS
    assert {r["outcome"] for r in rows} == {OUTCOME_CAST_ONLY}
    assert all(r["objective_value"] is None and r["observation_json"] is None for r in rows)
    types = [e["type"] for e in events(store, result.run_id)]
    assert types.count("cast_only_plan") == 1 and types.count("well_cast_only") == 8
    assert "trial_unmeasured" not in types and "park" not in types
    assert "result" not in types and "safe_park" not in types
    plan_event = next(e for e in events(store, result.run_id) if e["type"] == "cast_only_plan")
    assert plan_event["phases"] == ["formulate", "anneal"]
    occupied = {r["electrode"] for r in store.electrode_occupancy_rows(BOARD)}
    assert occupied == set(RIG_CHANNELS)
    assert store.run_outcome(result.run_id)["status"] == "stopped"


def test_campaign_cast_only_cli_exit0_no_alert(tmp_path, chemistry, monkeypatch):
    """`softae-campaign run` of a cast-only file: exit 0, no park, no alert row."""
    from softae.core import autonomous_wiring
    from softae.drivers import factory
    from softae.drivers.mock_factory import create_mock_manager
    from softae.tools import campaign as campaign_cli
    from softae.tools.eis_validate_mock import install_fast_conditions

    project = tmp_path / "proj"
    with DataStore(project) as s:
        make_board(s)
    eventing_anneal(monkeypatch)

    def _create(*_a, **_k):
        manager = create_mock_manager({})
        install_fast_conditions(manager)
        return manager

    original = autonomous_wiring.run_autonomous_campaign

    async def _fast(spec, **kwargs):
        return await original(dataclasses.replace(spec, time_scale=0.0), **kwargs)

    monkeypatch.setattr(factory, "create_manager", _create)
    monkeypatch.setattr(autonomous_wiring, "run_autonomous_campaign", _fast)
    monkeypatch.setattr("sys.stdin", None)
    rc = campaign_cli.main(["run", str(_spec_file(tmp_path)), "--project", str(project),
                            "--mock", "--yes", "--head-up", "--re-untied"])
    assert rc == campaign_cli.EXIT_OK
    with DataStore(project) as s:
        alerts = s._conn.execute("SELECT kind, severity FROM alerts").fetchall()
        run = s.query_runs()[0]
        types = [e["type"] for e in events(s, run["run_id"])]
    assert [tuple(a) for a in alerts] == []
    assert "park" not in types and types.count("well_cast_only") == 8


# ── Final-Check (C2) and the summary (C3) ────────────────────────────────────

def test_final_check_cast_only_plan_finding_names_followup_read(tmp_path, chemistry):
    cast = fc_mod.build_final_check(load_campaign_spec(_spec_file(tmp_path)))
    texts = [f.text for f in cast.findings]
    assert fc_mod.CAST_ONLY_FINDING in texts
    assert "--with-run <run id>" in fc_mod.CAST_ONLY_FINDING
    assert ("plan", "cast-only (no MEASURE phase)") in cast.sections[0].rows
    assert not cast.has_block
    measuring = fc_mod.build_final_check(load_campaign_spec(_spec_file(tmp_path, measure=True)))
    assert fc_mod.CAST_ONLY_FINDING not in [f.text for f in measuring.findings]


def test_summary_cast_only_run_classified_cast_only_not_pre_inception(
        tmp_path, chemistry, store, monkeypatch):
    assert rs.classify_run("autonomous", 8, 0, 8) == "pre_inception"          # unchanged
    assert rs.classify_run("autonomous", 8, 0, 8, cast_only_plan=True) == "cast_only"
    eventing_anneal(monkeypatch)
    result = run_cast_only_campaign(load_fast_spec(_spec_file(tmp_path)), store)
    md = (store.run_dir(result.run_id) / rs.MD_NAME).read_text(encoding="utf-8")
    assert md.count("| Not measured |") == 8
    assert "cast only: the plan has no MEASURE phase" in md
