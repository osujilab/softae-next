"""§2.4: one command — the campaign casts and cures, run A registers, run B reads all 16.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.4, §7 (rulings 2026-12-15).
The campaign is REAL (``run_autonomous_campaign`` on the mock rig, cast-only, the
driver's hold events supplied by ``eventing_anneal``; ``time_scale = 0``); runs A and B
are the real registration and adoption; every store is under ``tmp_path``. The shapes
are batch 1's: hand wells 1-4 and 13-16, rig wells 5-12 fenced by capacity 12.

:class:`Rig` records, in ONE ordered log, every stage setpoint, every RH setpoint, every
``safe_park`` and the events that bound the window between the campaign's hold end and
run B's ``conditions_established`` — so "no park, no foreign setpoint in between" is a
statement about one sequence, not about timestamps in three files.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import pytest

from softae.core import autonomous_wiring
from softae.core import campaign_adopt as adopt
from softae.core import handcast_chain as chain
from softae.core import run_lock as rl
from softae.core import run_summary as rs
from softae.core.campaign_adopt_sources import source_spec
from softae.core.campaign_handcast_plan import CURED_BY_EVENT, HANDCAST_MODE
from softae.core.campaign_spec_io import load_campaign_spec
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from softae.core.launch_jumper import declared_label
from softae.core.launch_temperature import PIN_EVENT, spec_setpoints
from softae.tools import campaign_handcast as cli
from softae.tools import campaign_handcast_chain as chain_cli
from tests.conftest import FakeClock
from tests.support.handcast_fixtures import (
    BOARD,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_adopt_multi_source import ALL_CHANNELS, HAND_WELLS, REFERENCE, cure_sheet_text
from tests.test_campaign_cast_only import CAMPAIGN, RIG_CHANNELS, campaign_toml

MEASURE_T, RH = 27.5, 22.0
RIG = ["--mock", "--yes", "--head-up", "--re-untied", "--measure-temp-c", str(MEASURE_T)]


# ── the rig ──────────────────────────────────────────────────────────────────

class Rig:
    """The mock rig of one chain, and the ordered log of what it was told."""

    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.connects = self.disconnects = 0
        self.managers: list = []
        self.head_questions = 0


#: Events whose position in :attr:`Rig.log` the window assertions use.
_MARKERS = {"anneal_hold_started", "anneal_hold_ended", "run_started",
            "conditions_approach_started", "conditions_established", CURED_BY_EVENT}


def install_rig(mp, clock, *, aborted: bool = False, end: bool = True, hold_hook=None,
                pump_hook=None) -> Rig:
    """Patch the mock rig, the campaign's time scale, the settle clock and the terminal."""
    from softae.core import shutdown
    from softae.drivers import factory
    from softae.drivers.mock_factory import create_mock_manager
    from softae.drivers.mock_rh_controller import MockRHController
    from softae.drivers.mock_syringe import MockSyringe
    from softae.drivers.mock_temp_controller import MockTempController
    from softae.tools.eis_validate_mock import install_fast_conditions

    rig = Rig()
    original_sp, original_rh = MockTempController.write_sp, MockRHController.set_setpoint
    original_note, original_anneal = MockTempController._note, MockTempController.anneal
    original_pump, original_emit = MockSyringe.single_pump, adopt._Emitter.__call__

    def _write_sp(self, T_SP, *a, **k):
        rig.log.append(("sp", float(T_SP)))
        return original_sp(self, T_SP, *a, **k)

    def _set_rh(self, val):
        rig.log.append(("rh", float(val)))
        return original_rh(self, val)

    def _note(self, event_type, **payload):
        if event_type in _MARKERS:
            rig.log.append(("event", event_type))
        return original_note(self, event_type, **payload)

    def _anneal(self, target_temp_C, hold_time_s, *args, **kwargs):
        """``eventing_anneal``: the real driver's hold events (F7: the mock emits none)."""
        self._note("anneal_started", target_C=target_temp_C)
        self._note("anneal_hold_started", target_C=target_temp_C, hold_s=hold_time_s,
                   pv_C=target_temp_C)
        if hold_hook is not None:
            hold_hook(self)
        original_anneal(self, target_temp_C, hold_time_s, *args, **kwargs)
        if end:
            self._note("anneal_hold_ended", held_s=hold_time_s, excursion_C=0.0,
                       aborted=aborted)
        self._note("anneal_restored")

    def _pump(self, *a, **k):
        if pump_hook is not None:
            pump_hook()
        return original_pump(self, *a, **k)

    def _emit(self, event_type, **payload):
        if event_type in _MARKERS:
            rig.log.append(("event", event_type))
        return original_emit(self, event_type, **payload)

    def _traced(original):
        def _park(*a, **k):
            rig.log.append(("safe_park", k.get("reason")))
            return original(*a, **k)
        return _park

    def _create(*_a, **_k):
        manager = create_mock_manager({})
        install_fast_conditions(manager)
        connect, disconnect = manager.connect_all, manager.disconnect_all

        async def _connect():
            rig.connects += 1
            return await connect()

        async def _disconnect():
            rig.disconnects += 1
            return await disconnect()

        manager.connect_all, manager.disconnect_all = _connect, _disconnect
        rig.managers.append(manager)
        return manager

    fast = autonomous_wiring.run_autonomous_campaign

    async def _fast(spec, **kwargs):
        return await fast(dataclasses.replace(spec, time_scale=0.0), **kwargs)

    head = chain_cli._register_head_state

    def _head(*a, **k):
        rig.head_questions += 1
        return head(*a, **k)

    mp.setattr(MockTempController, "write_sp", _write_sp)
    mp.setattr(MockRHController, "set_setpoint", _set_rh)
    mp.setattr(MockTempController, "_note", _note)
    mp.setattr(MockTempController, "anneal", _anneal)
    mp.setattr(MockSyringe, "single_pump", _pump)
    mp.setattr(adopt._Emitter, "__call__", _emit)
    mp.setattr(autonomous_wiring, "safe_park", _traced(autonomous_wiring.safe_park))
    mp.setattr(shutdown, "safe_park", _traced(shutdown.safe_park))
    mp.setattr(factory, "create_manager", _create)
    mp.setattr(autonomous_wiring, "run_autonomous_campaign", _fast)
    mp.setattr(chain_cli, "_register_head_state", _head)
    mp.setattr(adopt, "settle_clock", lambda: (clock.sleep, clock.now))
    mp.setattr("sys.stdin", None)
    return rig


def window_violations(log: list[tuple]) -> list[tuple]:
    """Between the campaign's last hold end and run B's ``conditions_established``:
    every ``safe_park`` and every setpoint other than the measurement's."""
    ends = [i for i, x in enumerate(log) if x == ("event", "anneal_hold_ended")]
    if not ends:
        return [("no anneal_hold_ended",)]
    start = ends[-1]
    stop = next((i for i, x in enumerate(log) if i > start
                 and x == ("event", "conditions_established")), len(log))
    bad = [x for x in log[start:stop] if x[0] == "safe_park"
           or (x[0] == "sp" and x[1] != MEASURE_T) or (x[0] == "rh" and x[1] != RH)]
    if stop == len(log):
        bad.append(("no conditions_established",))
    return bad


def new_project(root: Path) -> Path:
    with DataStore(root / "proj") as store:
        make_board(store)
    return root / "proj"


def campaign_file(root: Path, **kw) -> Path:
    path = root / "campaign.toml"
    path.write_text(campaign_toml(**kw), encoding="utf-8")
    return path


def sheet_file(root: Path, text: str | None = None) -> Path:
    return write_sheet(root / "sheet.toml", text or cure_sheet_text())


def run_chain(root: Path, project: Path, *extra: str, sheet=None, spec=None) -> int:
    return cli.main(["run", str(sheet or sheet_file(root)), "--campaign",
                     str(spec or campaign_file(root)), "--project", str(project), *RIG,
                     *extra])


def events(store, run_id) -> list[dict]:
    return [json.loads(x) for x in (store.run_dir(run_id) / "events.jsonl")
            .read_text(encoding="utf-8").splitlines()]


def runs_by_mode(project: Path) -> dict[str, list[str]]:
    with DataStore(project) as store:
        out: dict[str, list[str]] = {}
        for r in store.query_runs():
            out.setdefault(r["workflow_mode"], []).append(r["run_id"])
    return out


@pytest.fixture(autouse=True)
def _isolated_lock(tmp_path, monkeypatch):
    """Never read the operator's real rig lock."""
    monkeypatch.setattr(rl, "DEFAULT_SCOPE", tmp_path / "scope")


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def rig(monkeypatch, fake_clock, chemistry):
    return install_rig(monkeypatch, fake_clock)


# ── the one-command run, once per module ─────────────────────────────────────

@pytest.fixture(scope="module")
def batch1(tmp_path_factory):
    """The batch-1 shape through ``run <sheet> --campaign`` on the mock rig: one run."""
    import io
    from contextlib import redirect_stdout

    root = tmp_path_factory.mktemp("chain_batch1")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rl, "DEFAULT_SCOPE", root / "scope")
        use_handcast_chemistry(mp, root / "chem")
        rig = install_rig(mp, FakeClock())
        project = new_project(root)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = run_chain(root, project)
    with DataStore(project) as store:
        runs = {r["workflow_mode"]: r["run_id"] for r in store.query_runs()}
    return dict(root=root, project=project, rc=rc, out=out.getvalue(), rig=rig,
                campaign=runs["autonomous"], run_a=runs[HANDCAST_MODE],
                run_b=runs[adopt.ADOPT_MODE])


def test_batch1_one_command_mock_chain_reads_sixteen_in_one_settle(batch1):
    assert batch1["rc"] == cli.EXIT_OK, batch1["out"][-3000:]
    assert batch1["rig"].connects == 1 and batch1["rig"].disconnects == 1
    assert len(batch1["rig"].managers) == 1
    with DataStore(batch1["project"]) as store:
        run_b = batch1["run_b"]
        run_dir = store.run_dir(run_b)
        settle = json.loads((run_dir / "settle.json").read_text(encoding="utf-8"))
        verdict = next(e for e in events(store, run_b) if e["type"] == "settle_verdict")
        production = [m for m in store.query_measurements(run_id=run_b)
                      if m.get("certification") is not None]
        occupancy = {r["electrode"]: r for r in store.electrode_occupancy_rows(BOARD)}
        record = json.loads((run_dir / adopt.ADOPTION_SIDECAR).read_text(encoding="utf-8"))
        md = (run_dir / rs.MD_NAME).read_text(encoding="utf-8")
        campaign_types = [e["type"] for e in events(store, batch1["campaign"])]
    assert "park" not in campaign_types and "safe_park" not in campaign_types
    assert len(settle) == 1 and sorted(verdict["participating"] + [REFERENCE]) == ALL_CHANNELS
    assert sorted(m["channel"] for m in production) == ALL_CHANNELS
    assert {m["npts"] for m in production} == {37}                      # Long
    assert {m["channel"]: m["sample_uuid"] for m in production} == {
        ch: occupancy[ch]["sample_uuid"] for ch in ALL_CHANNELS}
    assert {occupancy[ch]["run_id"] for ch in RIG_CHANNELS} == {batch1["campaign"]}
    assert [s["run_id"] for s in record["sources"]] == [batch1["run_a"], batch1["campaign"]]
    assert md.count("| hand |") == 8 and md.count("| rig |") == 8


def test_chain_event_order_campaign_then_link_then_conditions(batch1):
    with DataStore(batch1["project"]) as store:
        camp, run_a, run_b = (events(store, batch1[k]) for k in ("campaign", "run_a", "run_b"))

    def _ts(stream, kind):
        return datetime.fromisoformat(next(e for e in stream if e["type"] == kind)["ts"])

    types = [e["type"] for e in camp]
    assert types.index("anneal_hold_ended") < types.index("run_finished")
    approach = next(e for e in run_b if e["type"] == "conditions_approach_started")
    assert (approach["temp_setpoint_C"], approach["rh_setpoint_pct"]) == (MEASURE_T, RH)
    assert (_ts(camp, "run_finished") <= _ts(run_a, CURED_BY_EVENT)
            <= _ts(run_b, "conditions_approach_started"))


def test_chain_records_chain_id_in_all_three_runs(batch1):
    roles = {"campaign": chain.STAGE_CAMPAIGN, "run_a": chain.STAGE_REGISTER,
             "run_b": chain.STAGE_READ}
    with DataStore(batch1["project"]) as store:
        sidecars = {k: json.loads((store.run_dir(batch1[k]) / chain.CHAIN_SIDECAR)
                                  .read_text(encoding="utf-8")) for k in roles}
        link = next(e for e in events(store, batch1["run_a"]) if e["type"] == CURED_BY_EVENT)
    ids = {s["chain_id"] for s in sidecars.values()}
    assert len(ids) == 1 and ids.pop().endswith("_handcast_test")
    assert {k: s["role"] for k, s in sidecars.items()} == roles
    full = {chain.STAGE_CAMPAIGN: batch1["campaign"], chain.STAGE_REGISTER: batch1["run_a"],
            chain.STAGE_READ: batch1["run_b"]}
    assert all(s["runs"] == full for s in sidecars.values())       # refreshed at the end
    assert all(s["sheet_sha256"] and s["campaign_spec_sha256"] for s in sidecars.values())
    assert (link["campaign"], link["run_id"], link["chain_id"]) == (
        CAMPAIGN, batch1["campaign"], sidecars["campaign"]["chain_id"])


def test_chain_head_asked_once_recorded_in_three_runs(batch1):
    assert batch1["rig"].head_questions == 1
    with DataStore(batch1["project"]) as store:
        heads = {k: [e for e in events(store, batch1[k]) if e["type"] == "head_registered"]
                 for k in ("campaign", "run_a", "run_b")}
        jumpers = {k: declared_label(store.run_dir(batch1[k]))
                   for k in ("campaign", "run_a", "run_b")}
    assert all(len(h) == 1 for h in heads.values()), heads
    assert heads["campaign"][0]["source"] == "--head-up"
    assert {heads[k][0]["source"] for k in ("run_a", "run_b")} == {"chain"}
    assert all(h[0]["head"] == "up" for h in heads.values())
    assert set(jumpers.values()) == {"bridged_by_sample"}


def test_chain_measure_temp_applied_to_both_specs(batch1):
    with DataStore(batch1["project"]) as store:
        pins = {k: [e["value_used_C"] for e in events(store, batch1[k])
                    if e["type"] == PIN_EVENT] for k in ("campaign", "run_a", "run_b")}
        campaign_spec, _why = source_spec(store, batch1["campaign"])
    assert pins == {"campaign": [MEASURE_T], "run_a": [MEASURE_T], "run_b": [MEASURE_T]}
    assert set(spec_setpoints(campaign_spec)) == {MEASURE_T}  # casting, rest, baseline


def test_chain_no_park_and_no_foreign_setpoint_between_hold_end_and_read(batch1):
    log = batch1["rig"].log
    assert window_violations(log) == []
    assert not any(x[0] == "safe_park" for x in log)


def test_chain_window_check_goes_red_when_c1_is_reverted(tmp_path, rig, monkeypatch, capsys):
    """Positive control for the window assertion, and the campaign-park stop: without C1
    the cast-only campaign parks after its hold — the chain stops, registers nothing."""
    monkeypatch.setattr(autonomous_wiring, "is_cast_only_plan", lambda _spec: False)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out
    assert any(x[0] == "safe_park" for x in window_violations(rig.log))
    assert HANDCAST_MODE not in runs_by_mode(project)
    campaign = runs_by_mode(project)["autonomous"][0]
    recovery = out[out.index("!! The chain stopped"):]
    assert f"--with-run {campaign}" in recovery and "--anneal-ended-utc" not in recovery


def test_chain_connect_once_check_goes_red_when_stages_reconnect(tmp_path, rig, monkeypatch):
    """Positive control for the one-connection assertion: a chain that dropped and
    re-opened the rig at its boundaries would count three connections, not one."""
    boundary = chain.ChainRunner._boundary

    async def _reconnect(self, next_stage):
        await self.manager.disconnect_all()
        await self.manager.connect_all()
        return await boundary(self, next_stage)

    monkeypatch.setattr(chain.ChainRunner, "_boundary", _reconnect)
    assert run_chain(tmp_path, new_project(tmp_path)) == cli.EXIT_OK
    assert (rig.connects, rig.disconnects) == (3, 3)


def test_chain_measure_temp_equal_to_campaign_cure_refused(tmp_path, rig, capsys):
    project = new_project(tmp_path)
    rc = cli.main(["run", str(sheet_file(tmp_path)), "--campaign",
                   str(campaign_file(tmp_path)), "--project", str(project), "--mock",
                   "--yes", "--head-up", "--re-untied", "--measure-temp-c", "95"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_USAGE, out
    assert "95 C equals the cure temperature" in out
    assert runs_by_mode(project) == {} and rig.connects == 0 and rig.head_questions == 0


# ── failures at each stage ───────────────────────────────────────────────────

def test_chain_campaign_park_before_hold_stops_no_registration_exit1(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys):
    calls = []

    def _interrupt():
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt

    rig = install_rig(monkeypatch, fake_clock, pump_hook=_interrupt)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out
    assert HANDCAST_MODE not in runs_by_mode(project)
    assert any(x[0] == "safe_park" for x in rig.log)                # the campaign parked
    assert not any(x == ("event", "anneal_hold_started") for x in rig.log)
    recovery = out[out.index("!! The chain stopped"):]
    assert "anneal hold never started" in recovery and "--with-run" not in recovery


def test_chain_campaign_fails_during_hold_prints_with_run_and_anneal_flag(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys):
    def _cut(_controller):
        raise KeyboardInterrupt

    install_rig(monkeypatch, fake_clock, hold_hook=_cut)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out
    campaign = runs_by_mode(project)["autonomous"][0]
    assert HANDCAST_MODE not in runs_by_mode(project)
    assert f"measure {tmp_path / 'sheet.toml'}" in out
    assert f"--with-run {campaign} --anneal-ended-utc " in out
    assert "<park time" not in out                      # the park's own time is given


def test_chain_source_gate_refusal_no_registration_no_park_exit3(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys):
    rig = install_rig(monkeypatch, fake_clock, aborted=True)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED, out
    assert "anneal hold was aborted" in out and "rig was NOT parked" in out
    assert HANDCAST_MODE not in runs_by_mode(project)
    assert not any(x[0] == "safe_park" for x in rig.log)
    assert rig.disconnects == 1


def test_chain_run_b_conditions_not_reached_parks_prints_read_recovery(
        tmp_path, rig, monkeypatch, capsys):
    from softae.core import campaign_handcast as core

    register = core.run_handcast_register

    async def _then_stall(plan, *, manager, **kw):
        run_a = await register(plan, manager=manager, **kw)
        temp = manager.get("temp_controller")
        temp.never_arrives, temp._pv = True, 60.0          # beyond the cool-down hold
        return run_a

    monkeypatch.setattr(core, "run_handcast_register", _then_stall)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    run_a = runs_by_mode(project)[HANDCAST_MODE][0]
    assert rc == cli.EXIT_FAILED, out
    assert "PARKED: conditions not reached" in out
    assert f"read {tmp_path / 'sheet.toml'} --project {project} --run {run_a}" in out
    assert any(x[0] == "safe_park" for x in rig.log)


def test_chain_keyboard_interrupt_mid_settle_parks_names_read(
        tmp_path, rig, monkeypatch, fake_clock, capsys):
    interrupted = []

    async def _interrupt(_seconds):
        interrupted.append(asyncio.current_task())
        raise KeyboardInterrupt

    monkeypatch.setattr(adopt, "settle_clock", lambda: (_interrupt, fake_clock.now))
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    # Retrieve the task's KeyboardInterrupt here. Left unretrieved, GC finalizes the task
    # later, possibly inside another test's ast.parse; 3.11's traceback caret formatting
    # then re-enters ast.parse and corrupts the shared AST recursion counter
    # ("AST constructor recursion depth mismatch" in test_rig_claim_coverage).
    for task in interrupted:
        if task is not None and task.done() and not task.cancelled():
            task.exception()
    out = capsys.readouterr().out
    run_a = runs_by_mode(project)[HANDCAST_MODE][0]
    assert rc == cli.EXIT_FAILED, out
    assert "Interrupted" in out and f"--run {run_a}" in out and " read " in out
    assert any(x[0] == "safe_park" for x in rig.log)
    with DataStore(project) as store:
        run_b = runs_by_mode(project)[adopt.ADOPT_MODE][0]
        assert store.run_outcome(run_b)["status"] != "done"
        # Mid-settle: the first settle sleep follows round 0 (no pre-round wait
        # since 2026-12-16), so exactly one round was measured before the interrupt.
        assert [e["round"] for e in events(store, run_b)
                if e["type"] == "settle_round"] == [0]


def test_chain_partial_cast_reads_what_exists_and_exits1(tmp_path, rig, monkeypatch, capsys):
    """Q12: a rig well the campaign did not cast (no occupancy) is not read; exit 1."""
    fast = autonomous_wiring.run_autonomous_campaign

    async def _skip_last(spec, *, data_store, **kw):
        result = await fast(spec, data_store=data_store, **kw)
        data_store._conn.execute("DELETE FROM electrode_occupancy WHERE electrode = 12")
        data_store._conn.commit()
        return result

    monkeypatch.setattr(autonomous_wiring, "run_autonomous_campaign", _skip_last)
    project = new_project(tmp_path)
    rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out
    with DataStore(project) as store:
        campaign = runs_by_mode(project)["autonomous"][0]
        partial = [e for e in events(store, campaign) if e["type"] == chain.PARTIAL_CAST_EVENT]
        run_b = runs_by_mode(project)[adopt.ADOPT_MODE][0]
        read = sorted({m["channel"] for m in store.query_measurements(run_id=run_b)
                       if m.get("certification") is not None})
    assert [(p["planned"], p["cast"]) for p in partial] == [(8, 7)]
    assert read == [ch for ch in ALL_CHANNELS if ch != 12]


# ── P1: the preflight (read-only) ────────────────────────────────────────────

def _plan(tmp_path, chemistry, *, sheet_text_=None, **campaign_kw) -> chain.ChainPlan:
    project = new_project(tmp_path)
    chem, sols = chemistry
    spec = load_campaign_spec(campaign_file(tmp_path, **campaign_kw))
    with DataStore(project) as store:
        return chain.plan_chain(load_sheet(sheet_file(tmp_path, sheet_text_)), store, spec,
                                chain_id="c1", campaign_source="campaign.toml",
                                chem=chem, sols=sols)


def test_chain_plan_batch1_shape_ok_predicted_layout_sixteen_wells(tmp_path, chemistry):
    plan = _plan(tmp_path, chemistry)
    assert plan.ok, (plan.all_refusals, plan.campaign_fc.n_block)
    assert [ch for ch, _p in plan.predicted] == RIG_CHANNELS
    assert {p["thickness_um"] for _ch, p in plan.predicted} == {200.0, 225.0, 250.0, 270.0}
    page = plan.describe()
    layout = page[page.index("Board layout"):page.index("Sequence")].splitlines()
    methods = [row.split()[1] for row in layout[1:] if row.strip()]
    assert methods.count("hand") == 8 and methods.count("rig") == 8
    assert "16 well(s)" in layout[0]


@pytest.mark.parametrize("phase", ["measure", "equilibrate"])
def test_chain_plan_campaign_not_cast_only_refused(tmp_path, chemistry, phase):
    tail = f'[[run_plan.phases]]\nkind = "{phase}"\nscope = "per_batch"\n'
    if phase == "equilibrate":
        tail += ('  [run_plan.phases.settle]\n  round_period_s = 240.0\n'
                 '  min_hold_s = 480.0\n  max_hold_s = 960.0\n')
    path = tmp_path / "x.toml"
    path.write_text(campaign_toml() + tail, encoding="utf-8")
    project = new_project(tmp_path)
    with DataStore(project) as store:
        plan = chain.plan_chain(load_sheet(sheet_file(tmp_path)), store,
                                load_campaign_spec(path), chain_id="c1",
                                campaign_source=str(path), chem=chemistry[0],
                                sols=chemistry[1])
    assert any("is not cast-only" in r and phase in r for r in plan.refusals), plan.refusals


def test_chain_plan_no_anneal_phase_refused(tmp_path, chemistry):
    text = campaign_toml().split('[[run_plan.phases]]\nkind = "anneal"')[0]
    path = tmp_path / "x.toml"
    path.write_text(text, encoding="utf-8")
    project = new_project(tmp_path)
    with DataStore(project) as store:
        plan = chain.plan_chain(load_sheet(sheet_file(tmp_path)), store,
                                load_campaign_spec(path), chain_id="c1",
                                campaign_source=str(path), chem=chemistry[0],
                                sols=chemistry[1])
    assert any("has no ANNEAL phase" in r for r in plan.refusals), plan.refusals


def test_chain_plan_allocator_window_overlaps_hand_wells_refused(tmp_path, chemistry,
                                                                 monkeypatch):
    wide = campaign_toml().replace("electrode_capacity = 12", "electrode_capacity = 32")
    plan = _plan(tmp_path, chemistry)
    assert not any("may cast electrode" in r for r in plan.refusals)
    (tmp_path / "w").mkdir()
    path = tmp_path / "w" / "wide.toml"
    path.write_text(wide, encoding="utf-8")
    with DataStore(tmp_path / "proj") as store:
        args = dict(chain_id="c1", campaign_source=str(path), chem=chemistry[0],
                    sols=chemistry[1])
        sheet, spec = load_sheet(tmp_path / "sheet.toml"), load_campaign_spec(path)
        refused = chain.plan_chain(sheet, store, spec, **args)
        # Positive control: with the window check blinded, the same file passes.
        monkeypatch.setattr(chain, "allocator_window", lambda _spec: set())
        blinded = chain.plan_chain(sheet, store, spec, **args)
    assert any("may cast electrode(s) [13, 14, 15, 16]" in r for r in refused.refusals)
    assert not any("may cast electrode" in r for r in blinded.refusals)


def test_chain_plan_cure_names_other_campaign_refused(tmp_path, chemistry):
    other = cure_sheet_text().replace(f'campaign = "{CAMPAIGN}"', 'campaign = "elsewhere"')
    plan = _plan(tmp_path, chemistry, sheet_text_=other)
    assert any("names campaign 'elsewhere'" in r for r in plan.refusals), plan.refusals


def test_chain_plan_sheet_anneal_block_refused(tmp_path, chemistry):
    plan = _plan(tmp_path, chemistry, sheet_text_=sheet_text(HAND_WELLS))
    refusals = plan.all_refusals
    assert any("one cure, stated once" in r for r in refusals), refusals
    assert any("needs the sheet to name its cure campaign" in r for r in refusals)


def test_chain_plan_anneal_rest_differs_from_measure_conditions_refused(tmp_path, chemistry):
    plan = _plan(tmp_path, chemistry, rest_temp_C=30.0)
    assert any("the rest must equal the measure conditions" in r for r in plan.refusals)
    assert any("more than one temperature" in r for r in plan.refusals)


def test_chain_plan_resume_checkpoint_present_refused(tmp_path, chemistry):
    project = new_project(tmp_path)
    with DataStore(project) as store:
        store.save_campaign_checkpoint(CAMPAIGN, iteration=3, run_id="20261201T000000Z_x")
    chem, sols = chemistry
    with DataStore(project) as store:
        plan = chain.plan_chain(load_sheet(sheet_file(tmp_path)), store,
                                load_campaign_spec(campaign_file(tmp_path)), chain_id="c1",
                                campaign_source="c", chem=chem, sols=sols)
    assert any("a resume checkpoint exists" in r for r in plan.refusals), plan.refusals


def test_lock_label_per_stage():
    kw = dict(sheet_name="sheet", chain_id="cid", campaign="camp", run_id="r1")
    assert chain.lock_label(chain.STAGE_PREFLIGHT, **kw) == "campaign_handcast_chain:sheet:cid"
    assert chain.lock_label(chain.STAGE_GATE, **kw) == "campaign_handcast_chain:sheet:cid"
    assert chain.lock_label(chain.STAGE_CAMPAIGN, **kw) == "campaign:camp:r1"
    assert chain.lock_label(chain.STAGE_REGISTER, **kw) == "campaign_handcast:sheet:r1"
    assert chain.lock_label(chain.STAGE_READ, **kw) == "campaign_adopt:sheet:r1"
