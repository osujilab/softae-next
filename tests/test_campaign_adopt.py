"""``softae-campaign-adopt``: read the cast wells of an interrupted run, nothing else.

Spec: ``docs/SubAgent docs/campaign_adopt_spec.md`` (RULED 2026-12-10: no anneal).
Everything runs on the mock rig against a ``tmp_path`` store. The interrupted run
is written through the DataStore's public API (run row, formulation rows,
occupancy rows) plus the run directory's ``events.jsonl`` / ``conditions.json``,
in the shapes ``run_autonomous_campaign`` writes them.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from softae.core import autonomous_wiring as aw
from softae.core import campaign_adopt as core
from softae.core.campaign_spec_io import load_campaign_spec
from softae.core.data_store import DataStore
from softae.tools import campaign_adopt as cli

SPEC = """
name = "adopt_test"
channels = [1, 2, 3, 4]
pcb_name = "SoftAE_EIS_4Stripe"
budget = 2
replicates = 2
replicate_layout = "interleaved"
batch = true
electrode_capacity = 32
electrode_start = 1
vol_params = ["vol_p0"]
pump_ids = [0]
optimizer = "grid"
seed = 7
time_scale = 0.0

[parameter_space.vol_p0]
type = "categorical"
choices = [10.0, 20.0]

[measurement]
modality = "eis"
enabled = true

[[run_plan.phases]]
kind = "formulate"
scope = "per_sample"

[[run_plan.phases]]
kind = "anneal"
scope = "per_batch"
anneal_task = "anneal_95C_2h"
hold_s = 7200.0
  [run_plan.phases.conditions]
  name = "anneal"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0
  rh_approach_timeout_s = 14400.0

[[run_plan.phases]]
kind = "equilibrate"
scope = "per_batch"
  [run_plan.phases.settle]
  round_period_s = 240.0
  # Two periods: the first judged window (round 2) clears the floor, so a read
  # costs three rounds. Rounds start with the phase; 1500 s would cost eight.
  min_hold_s = 480.0
  max_hold_s = 3000.0
  settle_tol_rel = 0.2
  [run_plan.phases.conditions]
  name = "equilibrate"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0
  approach_timeout_s = 10800.0

[[run_plan.phases]]
kind = "measure"
scope = "per_batch"
"""

HOLD_START = "2026-12-10T05:18:06+00:00"
LAST_READ = "2026-12-10T07:00:04+00:00"          # 6 118 s after the hold start
MOTION = {"stage", "syringe", "liquid_handler", "piezo"}


def _thickness(ch: int) -> float:
    return 2.0 + 0.5 * ch


def _write_events(run_dir: Path, records: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "events.jsonl", "w", encoding="utf-8") as fh:
        for seq, rec in enumerate(records):
            fh.write(json.dumps({"ts": rec.pop("ts", HOLD_START), "seq": seq, **rec}) + "\n")


def make_interrupted_run(store: DataStore, spec, *, crashed=None, skip=()) -> str:
    """A run killed during its cure: cast, no spectra, no checkpoint, row open.

    ``skip`` removes one piece by name (``"formulation"``, ``"uuid"``,
    ``"thickness"``, ``"events"``) on channel 2 or for the whole run.
    """
    board = store.advance_board()
    run_id = (crashed(store, spec.name, mode="autonomous", campaign=spec.name)
              if crashed else store.start_run(spec.name, mode="autonomous",
                                              campaign=spec.name))
    optimizer = aw.ReplicatingOptimizer(aw.build_optimizer(spec), spec.replicates,
                                        layout=spec.replicate_layout)
    channels = list(spec.channels)
    batch = optimizer.suggest_batch(len(channels))
    uuids = aw.mint_sample_uuids(channels)
    events: list[dict] = [{"type": "run_started", "run_id": run_id, "spec": spec.name}]
    for k, (ch, params) in enumerate(zip(channels, batch)):
        events.append({"type": "suggestion", "iteration": k, "params": dict(params)})
    for k, (ch, params) in enumerate(zip(channels, batch)):
        if not (ch == 2 and "formulation" in skip):
            store.record_formulation(
                run_id, ch, pump0_uL=float(params["vol_p0"]),
                total_uL=float(params["vol_p0"]),
                predicted_thickness_um=(None if ch == 2 and "thickness" in skip
                                        else _thickness(ch)),
                deposit_area_mm2=18.704, thickness_method="predicted",
                sample_uuid=uuids[ch])
        store.record_electrode_cast(
            board, ch, run_id=run_id, iteration=k,
            sample_uuid=None if ch == 2 and "uuid" in skip else uuids[ch])
        events.append({"type": "well_cast", "board": board, "channel": ch,
                       "iteration": k, "params": dict(params),
                       "sample_uuid": uuids[ch], "confirmed": True})
    events.append({"type": "anneal_hold_started", "ts": HOLD_START, "target_C": 95.0,
                   "hold_s": 7200.0, "pv_C": 94.2})
    run_dir = store.run_dir(run_id)
    if "events" not in skip:
        _write_events(run_dir, events)
    (run_dir / "conditions.json").write_text(json.dumps({
        "started_at": LAST_READ, "completed_at": LAST_READ,
        "env": {"stage_temp_pv_C": 95.1, "rh_pv_pct": 22.0}}), encoding="utf-8")
    return run_id


@pytest.fixture
def spec_path(tmp_path) -> Path:
    path = tmp_path / "adopt_test.toml"
    path.write_text(SPEC, encoding="utf-8")
    return path


@pytest.fixture
def spec(spec_path):
    return load_campaign_spec(spec_path)


@pytest.fixture
def sigma_kind(monkeypatch):
    """The campaign-level metric, which the real PEO/PAA spec resolves to 'sigma'.

    This volume-mode test spec has no twin, so ``resolve_direction`` would answer
    mean |Z|; supplying the answer is the only thing patched — every analysis
    call below it is the real one.
    """
    monkeypatch.setattr(core, "resolve_direction", lambda _spec: ("maximize", "sigma"))


@pytest.fixture
def project(tmp_path) -> Path:
    return tmp_path / "proj"


@pytest.fixture
def fake_settle(monkeypatch, fake_clock):
    monkeypatch.setattr(core, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    return fake_clock


@pytest.fixture
def executed(monkeypatch):
    """Every step every WorkflowExecutor ran, as ``(name, instrument, method)``."""
    from softae.workflows.workflow_executor import WorkflowExecutor

    seen: list[tuple[str, str, str]] = []
    original = WorkflowExecutor.run

    async def _spy(self, wf):
        seen.extend((s.name, s.instrument, s.method) for s in wf.resolve_steps())
        return await original(self, wf)

    monkeypatch.setattr(WorkflowExecutor, "run", _spy)
    return seen


def _run_cli(spec_path, project, run_id, *extra) -> int:
    return cli.main(["run", str(spec_path), "--project", str(project), "--run", run_id,
                     "--mock", "--yes", *extra])


def _events(store: DataStore, run_id: str) -> list[dict]:
    path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _adopt_run(store: DataStore) -> str:
    rows = [r for r in store.query_runs() if r["workflow_mode"] == core.ADOPT_MODE]
    assert len(rows) == 1
    return rows[0]["run_id"]


# ── plan: A1/A2 refusals ─────────────────────────────────────────────────────

def test_plan_adoption_complete_run_no_refusals(spec, project):
    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec)
        plan = core.plan_adoption(spec, store, run_id)
    assert plan.ok, plan.refusals
    assert plan.channels == [1, 2, 3, 4]
    assert [w.predicted_thickness_um for w in plan.wells] == [_thickness(c) for c in (1, 2, 3, 4)]
    assert plan.conditions.name == "equilibrate"
    assert plan.conditions.approach_timeout_s == 10800.0


@pytest.mark.parametrize("piece,needle", [
    ("formulation", "no formulation row"),
    ("uuid", "carries no sample id"),
    ("thickness", "no usable predicted thickness"),
    ("events", "is missing"),
])
def test_plan_adoption_missing_piece_refuses(spec, project, piece, needle):
    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec, skip=(piece,))
        plan = core.plan_adoption(spec, store, run_id)
    assert not plan.ok
    assert any(needle in r for r in plan.refusals), plan.refusals


def test_plan_adoption_spectra_already_recorded_refuses(spec, project):
    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec)
        store._conn.execute("INSERT INTO measurements (run_id, channel, timestamp) "
                            "VALUES (?, 1, '2026-12-10T08:00:00')", (run_id,))
        store._conn.commit()
        plan = core.plan_adoption(spec, store, run_id)
    assert any("already has recorded spectra" in r for r in plan.refusals)


def test_plan_adoption_board_pointer_moved_refuses(spec, project):
    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec)
        store.advance_board()
        plan = core.plan_adoption(spec, store, run_id)
    assert any("board pointer is board 2" in r for r in plan.refusals), plan.refusals


def test_plan_adoption_unknown_run_refuses_as_usage(spec, project):
    with DataStore(project) as store:
        make_interrupted_run(store, spec)
        plan = core.plan_adoption(spec, store, "no_such_run")
    assert plan.run_unknown and cli._refusal_code(plan) == cli.EXIT_USAGE


def test_plan_adoption_well_cast_iteration_mismatch_refuses(spec, project):
    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec)
        path = store.run_dir(run_id) / "events.jsonl"
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        for rec in lines:
            if rec["type"] == "well_cast" and rec["channel"] == 3:
                rec["iteration"] = 0
        path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
        plan = core.plan_adoption(spec, store, run_id)
    assert any(r.startswith("ch3:") and "disagrees" in r for r in plan.refusals)


# ── the anneal record ────────────────────────────────────────────────────────

def test_plan_adoption_no_operator_end_actual_hold_unknown(spec, project):
    with DataStore(project) as store:
        plan = core.plan_adoption(spec, store, make_interrupted_run(store, spec))
    a = plan.anneal
    assert a.source == core.ANNEAL_SOURCE_UNKNOWN and a.actual_hold_s is None
    assert a.lower_bound_hold_s == pytest.approx(6118.0)
    assert a.spec_hold_s == 7200.0 and a.last_stage_pv_C == 95.1
    assert "UNKNOWN" in plan.describe()


def test_plan_adoption_operator_end_actual_hold_computed(spec, project):
    with DataStore(project) as store:
        plan = core.plan_adoption(spec, store, make_interrupted_run(store, spec),
                                  anneal_ended_utc="2026-12-10T15:10:00Z",
                                  anneal_note="heater held 95 C until manual 15 C")
    a = plan.anneal
    assert a.source == core.ANNEAL_SOURCE_OPERATOR
    assert a.actual_hold_s == pytest.approx(35514.0)       # 05:18:06 -> 15:10:00
    assert a.note == "heater held 95 C until manual 15 C"


def test_plan_adoption_operator_end_before_last_read_refuses(spec, project):
    with DataStore(project) as store:
        plan = core.plan_adoption(spec, store, make_interrupted_run(store, spec),
                                  anneal_ended_utc="2026-12-10T06:00:00")
    assert any("--anneal-ended-utc" in r for r in plan.refusals)


# ── plan: opens nothing, writes nothing ──────────────────────────────────────

def test_cli_plan_no_instrument_no_write_exits_ok(spec, spec_path, project, monkeypatch,
                                                  capsys):
    from softae.drivers import factory, mock_factory

    with DataStore(project) as store:
        run_id = make_interrupted_run(store, spec)

    def _never(*_a, **_k):
        raise AssertionError("plan opened an instrument manager")

    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr(mock_factory, "create_mock_manager", _never)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*")
              if p.is_file()}
    rc = cli.main(["plan", str(spec_path), "--project", str(project), "--run", run_id])
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in project.rglob("*")
             if p.is_file()}
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK
    assert before == after
    assert "manual 15 C" in out and "ch4" in out


# ── run --mock: the whole path ───────────────────────────────────────────────

def test_cli_run_mock_adopted_wells_read_attributed_and_scored(
        spec, spec_path, project, fake_settle, executed, sigma_kind, capsys):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        occupancy_before = store.electrode_occupancy_rows(store.current_board_id())
        uuids = core.plan_adoption(spec, store, dead).sample_uuid_by_channel

    rc = _run_cli(spec_path, project, dead)
    assert rc == cli.EXIT_OK, capsys.readouterr()

    with DataStore(project) as store:
        new = _adopt_run(store)
        production = [m for m in store.query_measurements(run_id=new)
                      if m.get("certification") is not None]
        assert sorted(m["channel"] for m in production) == [1, 2, 3, 4]
        assert {m["channel"]: m["sample_uuid"] for m in production} == uuids
        assert store.electrode_occupancy_rows(store.current_board_id()) == occupancy_before
        assert store.campaign_checkpoints() == []
        assert store.query_measurements(run_id=dead) == []
        doe = store.query_doe_parameters(run_id=new)
        events = _events(store, new)
        run_row = next(r for r in store.query_runs() if r["run_id"] == new)
    assert sorted(d["channel"] for d in doe) == [1, 2, 3, 4]
    assert all(json.loads(d["parameters_json"]) for d in doe)
    types = [e["type"] for e in events]
    assert core.ANNEAL_DEVIATION_EVENT in types and core.ADOPTED_FROM_EVENT in types
    assert json.loads(run_row["annotation"])["adopted_from"] == dead
    assert run_row["status"] == "done"
    instruments = {inst for _n, inst, _m in executed}
    assert not instruments & MOTION, sorted(instruments)
    assert not any(m in ("anneal", "head_descend", "head_retract", "move_to")
                   for _n, _i, m in executed)


def test_cli_run_mock_sigma_from_dead_run_thickness_present(
        spec, spec_path, project, fake_settle, sigma_kind):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    rc = _run_cli(spec_path, project, dead)
    with DataStore(project) as store:
        doe = store.query_doe_parameters(run_id=_adopt_run(store))
    observed = [json.loads(d["observation_json"] or "{}") for d in doe]
    # σ first: a thickness looked up under the wrong run id must fail HERE, by name.
    assert len(observed) == 4
    assert all(o.get("reported") is not None for o in observed), observed
    assert [o.get("kind") for o in observed] == ["value"] * 4, observed
    assert rc == cli.EXIT_OK


def test_cli_run_mock_recovery_park_before_conditions_rh_restarted(
        spec, spec_path, project, fake_settle, sigma_kind, crashed_run, monkeypatch):
    from softae.drivers.mock_rh_controller import MockRHController

    calls: list[str] = []
    for name in ("safe_dry", "safe_off", "set_setpoint", "start"):
        original = getattr(MockRHController, name)

        def _spy(self, *a, _orig=original, _name=name, **k):
            calls.append(_name)
            return _orig(self, *a, **k)

        monkeypatch.setattr(MockRHController, name, _spy)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec, crashed=crashed_run)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        assert store.run_outcome(dead)["status"] == "interrupted"
    park = max(i for i, c in enumerate(calls) if c in ("safe_dry", "safe_off"))
    assert "set_setpoint" in calls[park:] and "start" in calls[park:], calls


def test_cli_run_mock_descent_from_hot_board_reaches_settle(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    from softae.drivers.mock_temp_controller import MockTempController

    original = MockTempController.connect

    async def _hot(self):
        await original(self)
        self._pv = 95.0

    monkeypatch.setattr(MockTempController, "connect", _hot)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        events = _events(store, _adopt_run(store))
    started = next(e for e in events if e["type"] == "conditions_approach_started")
    assert started["start_stage_pv_C"] > 90.0 and started["temp_setpoint_C"] == 25.0
    types = [e["type"] for e in events]
    assert types.index("conditions_established") < types.index("settle_verdict")


def test_cli_run_mock_approach_timeout_parks_nothing_measured(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch, capsys):
    from softae.drivers.mock_temp_controller import MockTempController

    original = MockTempController.connect

    async def _stuck(self):          # the mock's own "approach times out" switch
        await original(self)
        self.never_arrives = True

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        occupancy_before = store.electrode_occupancy_rows(store.current_board_id())
    rc = _run_cli(spec_path, project, dead)
    assert rc == cli.EXIT_FAILED
    assert "conditions not reached" in capsys.readouterr().out
    with DataStore(project) as store:
        new = _adopt_run(store)
        assert store.query_measurements(run_id=new) == []
        assert store.electrode_occupancy_rows(store.current_board_id()) == occupancy_before
        assert store.run_outcome(new)["status"] == "error"
        types = [e["type"] for e in _events(store, new)]
        # Adoptable again: nothing the plan reads has changed.
        assert core.plan_adoption(spec, store, dead).ok
    assert "park" in types and "conditions_approach_failed" in types


def test_cli_run_mock_operator_end_recorded_on_event(
        spec, spec_path, project, fake_settle, sigma_kind):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead,
                    "--anneal-ended-utc", "2026-12-10T15:10:00Z") == cli.EXIT_OK
    with DataStore(project) as store:
        new = _adopt_run(store)
        event = next(e for e in _events(store, new)
                     if e["type"] == core.ANNEAL_DEVIATION_EVENT)
        sidecar = json.loads((store.run_dir(new) / core.ADOPTION_SIDECAR)
                             .read_text(encoding="utf-8"))
    assert event["source"] == core.ANNEAL_SOURCE_OPERATOR
    assert event["actual_hold_s"] == pytest.approx(35514.0)
    assert sidecar["anneal"]["actual_hold_s"] == pytest.approx(35514.0)


def test_cli_run_mock_refused_plan_exits_declined_writes_no_run(
        spec, spec_path, project):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec, skip=("uuid",))
    assert _run_cli(spec_path, project, dead) == cli.EXIT_DECLINED
    with DataStore(project) as store:
        assert not [r for r in store.query_runs() if r["workflow_mode"] == core.ADOPT_MODE]


# ── the head question ────────────────────────────────────────────────────────

def test_ask_head_no_terminal_declines(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "stdin", None)
    assert cli._ask_head(object(), mock=False) is None
    assert "takes no flag" in capsys.readouterr().out


def test_ask_head_terminal_answer_registered_from_prompt(monkeypatch):
    from types import SimpleNamespace

    class _Tty:
        def isatty(self):
            return True

    syringe = SimpleNamespace(set_head_state=lambda up: setattr(syringe, "up", up))
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr("builtins.input", lambda _p: "y")
    head = cli._ask_head(SimpleNamespace(get=lambda _n: syringe), mock=False)
    assert head["source"] == "prompt" and syringe.up is True


# ── R1: a failed adoption leaves the wells adoptable; a finished one does not ──

def _adopt_statuses(store: DataStore) -> list[str]:
    return sorted(r["status"] for r in store.query_runs()
                  if r["workflow_mode"] == core.ADOPT_MODE)


def _spectra_refused(plan) -> bool:
    return any("already carry spectra" in r for r in plan.refusals)


def test_plan_adoption_after_adoption_aborted_mid_settle_readoptable(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    real = core.build_settle_round_workflow

    def _die_at_round_1(spec_, channels, i):
        if i >= 1:
            raise RuntimeError("host lost mid-settle")
        return real(spec_, channels, i)

    monkeypatch.setattr(core, "build_settle_round_workflow", _die_at_round_1)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        uuids = set(core.plan_adoption(spec, store, dead).sample_uuid_by_channel.values())
    assert _run_cli(spec_path, project, dead) == cli.EXIT_FAILED
    with DataStore(project) as store:
        aborted = _adopt_run(store)
        stored = {m["sample_uuid"] for m in store.query_measurements(run_id=aborted)}
        replan = core.plan_adoption(spec, store, dead)
        assert store.run_outcome(aborted)["status"] == "error"
    assert stored == uuids                    # round 0 stored under the adopted ids
    assert replan.ok, replan.refusals

    monkeypatch.setattr(core, "build_settle_round_workflow", real)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        assert _adopt_statuses(store) == ["done", "error"]


def test_plan_adoption_after_done_adoption_refuses(
        spec, spec_path, project, fake_settle, sigma_kind):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        plan = core.plan_adoption(spec, store, dead)
    assert _spectra_refused(plan), plan.refusals


@pytest.mark.parametrize("mode,status,refused", [
    (core.ADOPT_MODE, None, False),           # host death: no final status at all
    (core.ADOPT_MODE, "interrupted", False),  # ... after the recovery sweep
    (core.ADOPT_MODE, "error", False),
    (core.ADOPT_MODE, "done", True),
    ("autonomous", "error", True),            # another run's read always counts
])
def test_plan_adoption_prior_spectrum_counted_by_run_mode_and_status(
        spec, project, mode, status, refused):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        uuid = core.plan_adoption(spec, store, dead).sample_uuid_by_channel[1]
        prior = store.start_run("prior", mode=mode, campaign=spec.name)
        if status is not None:
            store.finish_run(prior, status)
        store._conn.execute(
            "INSERT INTO measurements (run_id, channel, timestamp, sample_uuid) "
            "VALUES (?, 1, '2026-12-10T08:00:00', ?)", (prior, uuid))
        store._conn.commit()
        plan = core.plan_adoption(spec, store, dead)
    assert _spectra_refused(plan) is refused, plan.refusals


# ── R2/R5: one well's failure is that well's; production rows carry the verdict ──

@pytest.mark.parametrize("failure", ["raises", "unmeasured"])
def test_cli_run_mock_one_well_unscored_partial_exits_failed(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch, failure):
    real = aw.eis_impedance_objective_for_channel

    def _ch2_fails(step_results, channel, **kw):
        if channel != 2:
            return real(step_results, channel, **kw)
        if failure == "raises":
            raise ValueError("fit blew up on ch2")
        return None

    monkeypatch.setattr(aw, "eis_impedance_objective_for_channel", _ch2_fails)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
        uuid2 = core.plan_adoption(spec, store, dead).sample_uuid_by_channel[2]
    assert _run_cli(spec_path, project, dead) == cli.EXIT_FAILED
    with DataStore(project) as store:
        new = _adopt_run(store)
        status = store.run_outcome(new)["status"]
        doe = {d["channel"]: json.loads(d["observation_json"] or "null")
               for d in store.query_doe_parameters(run_id=new)}
        events = _events(store, new)
    assert status == "partial"
    assert doe[2] is None
    assert all(doe[ch]["reported"] is not None for ch in (1, 3, 4)), doe
    assert [e["channel"] for e in events if e["type"] == "trial_unmeasured"] == [2]
    failed = [e for e in events if e["type"] == core.EXTRACTION_FAILED_EVENT]
    if failure == "raises":
        assert [(e["channel"], e["sample_uuid"]) for e in failed] == [(2, uuid2)]
        assert "fit blew up on ch2" in failed[0]["error"]
    else:
        assert failed == []


def test_cli_run_mock_production_rows_certified_with_settle_outcome(
        spec, spec_path, project, fake_settle, sigma_kind):
    from softae.analysis.equilibration import (
        SETTLE_CEILING,
        SETTLE_NOT_EVALUABLE,
        SETTLE_SETTLED,
    )

    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        new = _adopt_run(store)
        rows = store.query_measurements(run_id=new)
        verdict = next(e for e in _events(store, new) if e["type"] == "settle_verdict")
    production = [m for m in rows if m.get("certification") is not None]
    assert len(rows) > len(production) == 4            # settle rounds carry none
    outcome = verdict["settle_outcome"]
    assert outcome in (SETTLE_SETTLED, SETTLE_CEILING, SETTLE_NOT_EVALUABLE)
    assert {m["certification"] for m in production} == {outcome}


def test_cli_run_mock_deviation_verdict_names_every_well_row_carries_word(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    """F6 S3 on the adopt path: each well's word and own window deviation reach the
    verdict and ``settle.json``; the production row carries the same word. The
    instrument ceiling reaches the settle fits (S1): pinned at the envelope's one
    parse point, so the check holds whatever ceiling the shipped config carries."""
    from softae.analysis.eis import envelope

    z_max = 2.5e9
    real_envelope = envelope.instrument_envelope
    monkeypatch.setattr(envelope, "instrument_envelope",
                        lambda config=None: replace(real_envelope(config), z_max_ohm=z_max))
    assert aw.settle_z_max_ohm() == z_max
    seen_z_max: list = []
    real = core.settle_round_fits

    def _spy(*a, **kw):
        seen_z_max.append(kw.get("z_max_ohm"))
        return real(*a, **kw)

    monkeypatch.setattr(core, "settle_round_fits", _spy)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == cli.EXIT_OK
    with DataStore(project) as store:
        new = _adopt_run(store)
        rows = store.query_measurements(run_id=new)
        verdict = next(e for e in _events(store, new) if e["type"] == "settle_verdict")
        sidecar = json.loads((store.run_dir(new) / "settle.json").read_text(encoding="utf-8"))
    per_well = verdict["deviation_by_channel"]
    assert sidecar[0]["deviation_by_channel"] == per_well
    assert sorted(int(ch) for ch in per_well) == [1, 2, 3, 4]
    for ch in verdict["participating"]:
        assert per_well[str(ch)]["deviation_rel"] is not None
    production = [m for m in rows if m.get("certification") is not None]
    assert {m["channel"]: m["well_verdict"] for m in production} == {
        int(ch): v["word"] for ch, v in per_well.items()}
    assert seen_z_max and set(seen_z_max) == {z_max}


def _well() -> core.AdoptedWell:
    return core.AdoptedWell(channel=1, sample_uuid="u-1", iteration=0,
                            params={"vol_p0": 10.0}, predicted_thickness_um=2.5)


def test_record_well_plain_float_written_as_value(project):
    events: list[str] = []
    with DataStore(project) as store:
        run = store.start_run("w", mode=core.ADOPT_MODE)
        summary = core._record_well(store, run, _well(), 1.5e-6,
                                    lambda t, **_p: events.append(t))
        row = store.query_doe_parameters(run_id=run)[0]
    assert summary["kind"] == "value" and summary["measured"] is True
    assert row["objective_value"] == pytest.approx(1.5e-6)
    assert row["objective_kind"] == "value"
    assert events == ["result"]


@pytest.mark.parametrize("kind,lower", [("upper_bound", 1e-10), ("lower_bound", None)])
def test_record_well_admitted_bound_written_as_bound_not_value(project, kind, lower):
    from softae.analysis.eis.observation import SigmaObservation

    obs = SigmaObservation(kind=kind, reported=3e-9, lower=lower, regime="C", basis="b",
                           R_film_ohm=1e8, admitted=True, classified=True)
    events: list[str] = []
    with DataStore(project) as store:
        run = store.start_run("w", mode=core.ADOPT_MODE)
        summary = core._record_well(store, run, _well(), obs,
                                    lambda t, **_p: events.append(t))
        row = store.query_doe_parameters(run_id=run)[0]
    assert summary["kind"] == kind and summary["measured"] is True
    assert row["objective_value"] is None
    assert row["objective_kind"] == kind
    assert row["objective_reported"] == pytest.approx(3e-9)
    assert row["objective_lower"] == (None if lower is None else pytest.approx(lower))
    assert json.loads(row["observation_json"])["kind"] == kind
    assert events == ["result_untold"]


def test_cli_parser_head_flags_absent():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "s.toml", "--project", "p", "--run", "r",
                                       "--head-up"])


# ── RH on the ramp (operator ruling 2026-12-14) ──────────────────────────────

def test_establish_conditions_unmarked_conditions_rh_started_before_temp_wait(monkeypatch):
    """Run B's cool-down always follows a cure, so the adopt path marks it itself:
    conditions handed over UNMARKED (as from a plan with no anneal phase) still
    start RH with the temperature command, and the RH wait stays last."""
    import asyncio
    from types import SimpleNamespace

    from softae.core.phase_setpoints import PhaseSetpoints

    ran: list[tuple[str, str]] = []

    async def _capture(manager, data_store, run_id, wf):
        ran.extend((s.instrument, s.method) for s in wf.setup)
        return {}

    monkeypatch.setattr(core, "_run_workflow", _capture)
    cond = PhaseSetpoints("equilibrate", temp_setpoint_C=25.0, rh_setpoint_pct=22.0)
    assert cond.rh_with_ramp is False
    asyncio.run(core._establish_conditions(
        SimpleNamespace(conditions=cond), SimpleNamespace(name="adopt_test"),
        manager=None, data_store=None, run_id="r", emit=lambda *a, **k: None))
    assert ran == [("temp_controller", "write_sp"), ("rh_controller", "set_setpoint"),
                   ("rh_controller", "start"), ("temp_controller", "wait"),
                   ("rh_controller", "wait")]
