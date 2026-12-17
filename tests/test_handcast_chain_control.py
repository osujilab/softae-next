"""§2.5(c): Pause, Resume and Abort across the one-command chain's stages.

Spec: ``docs/SubAgent docs/handcast_single_read_spec.md`` §2.5(c), §7 (Q13 reversed).
Every request is written to a run directory's ``control.json`` by
:func:`~softae.core.campaign_events.write_control_request`, as ``softae-campaign
control`` and the GUI bar write it, and its answer is read back from that directory's
``events.jsonl`` with :func:`~softae.core.campaign_events.ack_answers_request`, as they
read it. The chain is lane 2's, end to end through ``softae-campaign-handcast run
--campaign`` on the mock rig (``tests/test_handcast_chain.py``'s :func:`install_rig`:
real cast-only campaign at ``time_scale = 0``, real runs A and B, fake settle clock);
every watcher polls at 10 ms.

Requests are scripted at named points of the chain, in its own event loop: a campaign
pump (``pump``), the campaign's return (``tail``), run A's registration (``register``),
a settle sleep (``sleep``), and a hold landing (``on_hold``: a ``campaign_pause``
``holding`` event, answered with a resume — the operator pressing Resume).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import pytest

from softae.core import autonomous_wiring
from softae.core import campaign_adopt as adopt
from softae.core import campaign_adopt_control as actl
from softae.core import campaign_events as ce
from softae.core import campaign_handcast as core
from softae.core import handcast_chain as chain
from softae.core import run_lock as rl
from softae.core.campaign_discovery import CONTROLLABLE_KINDS, parse_run_claim
from softae.core.campaign_events import ack_answers_request, read_events, write_control_request
from softae.core.campaign_handcast_plan import HANDCAST_MODE
from softae.core.data_store import DataStore
from softae.tools import campaign_handcast as cli
from tests.test_handcast_chain import (
    install_rig,
    new_project,
    run_chain,
    runs_by_mode,
)

#: Real seconds a scripted request may take to be answered before the test fails.
ACK_BUDGET_S = 10.0
CAMPAIGN_MODE = "autonomous"


@pytest.fixture(autouse=True)
def _isolated_lock(tmp_path, monkeypatch):
    """Never read the operator's real rig lock."""
    monkeypatch.setattr(rl, "DEFAULT_SCOPE", tmp_path / "scope")


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    """Run B's and the chain's poll (``actl``) and the campaign's (``ce``)."""
    monkeypatch.setattr(actl, "CONTROL_POLL_S", 0.01)
    monkeypatch.setattr(ce, "DEFAULT_CONTROL_POLL_S", 0.01)


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    from tests.support.handcast_fixtures import use_handcast_chemistry

    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


# ── the scripted operator ────────────────────────────────────────────────────

class Operator:
    """Requests written at named points of one chain; the runs' ids as they start."""

    def __init__(self, project: Path) -> None:
        self.project = project
        self.current: str | None = None             # the run A/B whose events flow now
        self.campaign_watchers: list = []
        self.hooks: dict[tuple, Callable] = {}
        self.sent: list[tuple[Path, Any]] = []
        self.n_pumps = self.n_sleeps = 0

    def run_dir(self, run_id: str) -> Path:
        return self.project / "runs" / run_id

    def request(self, run_dir: Path, action: str) -> Any:
        request = write_control_request(run_dir, action, requested_by="test")
        self.sent.append((Path(run_dir), request))
        return request

    def fire(self, point: tuple, *args: Any) -> Any:
        hook = self.hooks.pop(point, None)
        return None if hook is None else hook(*args)

    async def answered(self, run_dir: Path, request: Any) -> dict[str, Any]:
        """The ``control_ack`` on disk answering *request*, as the GUI matches it."""
        deadline = time.monotonic() + ACK_BUDGET_S
        while True:
            for record in read_events(run_dir)[0]:
                if record.get("type") == "control_ack" and ack_answers_request(record, request):
                    return record
            assert time.monotonic() < deadline, f"no answer to {request} in {run_dir}"
            await asyncio.sleep(0.01)


def install_operator(mp, fake_clock, project: Path) -> Operator:
    """Hook the campaign's pumps, return and watcher; run A; run B's events and sleeps."""
    op = Operator(project)
    real_watcher = autonomous_wiring.open_control_watcher
    campaign = autonomous_wiring.run_autonomous_campaign            # install_rig's
    register_wells = core._register_wells
    emit = adopt._Emitter.__call__                                   # install_rig's

    def _watcher(run_dir, **kw):
        watcher = real_watcher(run_dir, **kw)
        op.campaign_watchers.append(watcher)
        return watcher

    async def _campaign(spec, **kw):
        result = await campaign(spec, **kw)
        op.fire(("tail",), op.run_dir(result.run_id))
        return result

    def _register(plan, data_store, run_id, emit_):
        op.fire(("register",), op.run_dir(run_id))
        return register_wells(plan, data_store, run_id, emit_)

    def _emit(self, event_type, **payload):
        if event_type == "run_started":
            op.current = payload.get("run_id")
        emit(self, event_type, **payload)
        if event_type == actl.PAUSE_EVENT and payload.get("phase") == "holding":
            op.fire(("on_hold", op.current), op.run_dir(op.current))
            op.fire(("on_hold",), op.run_dir(op.current))

    async def _sleep(seconds: float) -> None:
        await fake_clock.sleep(seconds)
        op.n_sleeps += 1
        hook = op.fire(("sleep", op.n_sleeps), op.run_dir(op.current))
        if hook is not None:
            await hook

    mp.setattr(autonomous_wiring, "open_control_watcher", _watcher)
    mp.setattr(autonomous_wiring, "run_autonomous_campaign", _campaign)
    mp.setattr(core, "_register_wells", _register)
    mp.setattr(adopt._Emitter, "__call__", _emit)
    mp.setattr(adopt, "settle_clock", lambda: (_sleep, fake_clock.now))
    return op


def _pump_hook(op: Operator) -> Callable[[], None]:
    def _hook() -> None:
        op.n_pumps += 1
        op.fire(("pump", op.n_pumps))
    return _hook


@contextmanager
def chain_rig(monkeypatch, fake_clock, tmp_path):
    """``(rig, operator, project)``: lane 2's mock rig with the operator's hooks."""
    project = new_project(tmp_path)
    holder: dict[str, Operator] = {}
    rig = install_rig(monkeypatch, fake_clock,
                      pump_hook=lambda: _pump_hook(holder["op"])())
    holder["op"] = op = install_operator(monkeypatch, fake_clock, project)
    yield rig, op, project
    assert not op.hooks, f"scripted points never reached: {sorted(op.hooks)}"


def events_of(project: Path, run_id: str) -> list[dict[str, Any]]:
    return read_events(project / "runs" / run_id)[0]


def acks(project: Path, run_id: str) -> list[tuple]:
    return [(e.get("seq"), e["action"], e["outcome"]) for e in events_of(project, run_id)
            if e["type"] == "control_ack" and "action" in e]


def pauses(project: Path, run_id: str) -> list[dict[str, Any]]:
    return [e for e in events_of(project, run_id) if e["type"] == actl.PAUSE_EVENT]


def parks(rig) -> list:
    return [x for x in rig.log if x[0] == "safe_park"]


def resume(op: Operator) -> Callable[[Path], None]:
    return lambda run_dir: op.request(run_dir, "resume")


def the_run(project: Path, mode: str) -> str:
    runs = runs_by_mode(project).get(mode, [])
    assert len(runs) == 1, runs
    return runs[0]


# ── no request: the chain is lane 2's, and the claim follows the live stage ─────

@pytest.fixture
def lock_recorder(monkeypatch):
    """Retitles of the claim by the chain, run A and run B, on a rig that is "real" to
    those three modules only (the campaign's own claim is bound at import, and every
    other module still sees the mock it is)."""
    seen: list[tuple[str, str]] = []
    real_simulated = rl.rig_is_simulated
    claimants = {chain.__name__, core.__name__, adopt.__name__}

    def _simulated(manager):
        import sys

        if sys._getframe(1).f_globals.get("__name__") in claimants:
            return False
        return real_simulated(manager)

    @contextmanager
    def _held(*_a, **_k):
        yield None

    monkeypatch.setattr(rl, "rig_is_simulated", _simulated)
    monkeypatch.setattr(rl, "held_run_lock", _held)
    monkeypatch.setattr(rl, "retitle_run_lock",
                        lambda *_a, what, log_path="": seen.append((what, log_path)) or True)
    return seen


def test_chain_lock_label_per_stage(tmp_path, monkeypatch, fake_clock, chemistry,
                                    lock_recorder, capsys):
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (_rig, op, project):
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    camp, run_a, run_b = (the_run(project, m) for m in (CAMPAIGN_MODE, HANDCAST_MODE,
                                                         adopt.ADOPT_MODE))
    chain_id = json.loads((op.run_dir(camp) / chain.CHAIN_SIDECAR).read_text("utf-8"))[
        "chain_id"]
    label = chain.lock_label
    kw = dict(sheet_name="handcast_test", chain_id=chain_id)
    assert lock_recorder == [
        (label(chain.STAGE_GATE, **kw), str(op.run_dir(camp))),
        (label(chain.STAGE_REGISTER, **kw, run_id=run_a), str(op.run_dir(run_a))),
        (label(chain.STAGE_GATE, **kw), str(op.run_dir(camp))),
        (label(chain.STAGE_READ, **kw, run_id=run_b), str(op.run_dir(run_b))),
    ]
    # Every label a stage writes is one discovery hands a Pause/Abort to.
    assert all(parse_run_claim(what).kind in CONTROLLABLE_KINDS for what, _ in lock_recorder)


class _InertControl(chain.ChainControl):
    """Lane 2's chain: no drain, no trailing poll, run B makes its own control."""

    def leave(self, run_dir, run_id):
        return None

    def attach_read(self):
        return None

    async def aclose(self, also=()):
        return None


def _shape(project: Path) -> dict[str, list[str]]:
    """Each run's event types, in order, without the clock-driven ones."""
    noise = {"heartbeat", "conditions_published"}
    return {mode: [e["type"] for e in events_of(project, the_run(project, mode))
                   if e["type"] not in noise]
            for mode in (CAMPAIGN_MODE, HANDCAST_MODE, adopt.ADOPT_MODE)}


_LOG_LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[")


def _lines(out: str) -> list[str]:
    """What the CLI printed — structlog's lines aside (some are once per process) — with
    every number (ids, stamps, mock values, the run root's digit) blanked."""
    return [re.sub(r"[\d.]+", "#", line) for line in out.splitlines()
            if not _LOG_LINE.match(line)]


def _quiet_chain(root: Path, *, inert: bool, capsys) -> tuple[int, str, Any, Path]:
    """One chain nobody controls, in its own patch context (rig, lock, poll, chemistry)."""
    from tests.conftest import FakeClock
    from tests.support.handcast_fixtures import use_handcast_chemistry

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rl, "DEFAULT_SCOPE", root / "scope")
        mp.setattr(actl, "CONTROL_POLL_S", 0.01)
        mp.setattr(ce, "DEFAULT_CONTROL_POLL_S", 0.01)
        use_handcast_chemistry(mp, root / "chem")
        if inert:
            mp.setattr(chain, "ChainControl", _InertControl)
        with chain_rig(mp, FakeClock(), root) as (rig, _op, project):
            rc = run_chain(root, project)
    return rc, capsys.readouterr().out, rig, project


def test_chain_no_request_output_identical_to_lane2_chain(tmp_path, capsys):
    """With no request, the chain's control writes nothing and prints nothing: every
    run's event stream and the whole terminal output match lane 2's chain (an inert
    control: no drain, no poll, run B builds its own)."""
    # Same-length roots differing by one digit: a path the page wraps blanks alike.
    rc, out, rig, project = _quiet_chain(tmp_path / "run1", inert=False, capsys=capsys)
    rc2, out2, _rig2, lane2 = _quiet_chain(tmp_path / "run2", inert=True, capsys=capsys)
    assert (rc, rc2) == (cli.EXIT_OK, cli.EXIT_OK), out[-3000:]
    assert _shape(project) == _shape(lane2)
    assert _lines(out) == _lines(out2)
    assert "chain control" not in out and not parks(rig)
    for mode in (CAMPAIGN_MODE, HANDCAST_MODE, adopt.ADOPT_MODE):
        assert not acks(project, the_run(project, mode))


# ── pause ────────────────────────────────────────────────────────────────────

def test_chain_pause_during_campaign_holds_and_resumes(tmp_path, monkeypatch, fake_clock,
                                                       chemistry, capsys):
    """The campaign's own watcher obeys it: held at a step boundary, no park, resumed;
    nothing is carried (its acks answered it) and run B is never paused."""
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        def _pause():
            watcher = op.campaign_watchers[-1]
            op.request(watcher.run_dir, "pause")
            watcher.poll_once()

        op.hooks[("pump", 3)] = _pause
        op.hooks[("campaign_hold",)] = resume(op)
        chain_events = chain.ChainRunner._events

        def _events(self, role):
            sink = chain_events(self, role)

            def _on(event):
                sink(event)
                if (role == chain.STAGE_CAMPAIGN and event.get("type") == actl.PAUSE_EVENT
                        and event.get("phase") == "holding"):
                    op.fire(("campaign_hold",), op.campaign_watchers[-1].run_dir)
            return _on

        monkeypatch.setattr(chain.ChainRunner, "_events", _events)
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    camp = the_run(project, CAMPAIGN_MODE)
    assert [a[1:] for a in acks(project, camp)] == [("pause", "applied"), ("resume", "applied")]
    assert [p["phase"] for p in pauses(project, camp)] == ["requested", "holding", "resumed"]
    assert not parks(rig)
    assert "chain control" not in out                                # nothing to carry
    assert not pauses(project, the_run(project, adopt.ADOPT_MODE))


@pytest.mark.parametrize("mutate", [None, "no_drain", "no_ack"])
def test_chain_pause_at_campaign_tail_carried_into_read_starts_held(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys, mutate):
    """A pause written after the campaign's watcher closed: answered by the chain in the
    campaign's directory, carried, and run B holds before it commands anything.

    ``mutate`` is the positive control: without the boundary drain nothing answers the
    request and run B never holds; without the ack, run B holds but the operator's
    request is never answered where it was written."""
    if mutate == "no_drain":
        monkeypatch.setattr(chain.ChainControl, "drain", lambda self, run_dir: None)
    if mutate == "no_ack":
        monkeypatch.setattr(chain.ChainControl, "_ack", lambda self, *a: None)
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        op.hooks[("tail",)] = lambda run_dir: op.request(run_dir, "pause")
        if mutate != "no_drain":
            op.hooks[("on_hold",)] = resume(op)
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    camp, run_b = the_run(project, CAMPAIGN_MODE), the_run(project, adopt.ADOPT_MODE)
    request = op.sent[0][1]
    answers = [e for e in events_of(project, camp)
               if e["type"] == "control_ack" and ack_answers_request(e, request)]
    carried = [e for e in events_of(project, camp) if e["type"] == chain.CARRIED_EVENT]
    held = [p["phase"] for p in pauses(project, run_b)]
    if mutate == "no_drain":
        assert [a["outcome"] for a in answers] == ["ended"]           # only at the end
        assert held == [] and len(carried) == 1
        return
    assert held == ["requested", "holding", "resumed"]
    if mutate == "no_ack":
        assert answers == []
        return
    assert [(a["outcome"], a["carried_by"]) for a in answers] == [
        ("applied", carried[0]["chain_id"])]
    assert [(c["from_run"], c["seq"], c["action"], c["to_stage"]) for c in carried] == [
        (camp, request.seq, "pause", chain.STAGE_GATE)]
    stream = [(e["type"], e.get("phase")) for e in events_of(project, run_b)]
    assert stream.index((actl.PAUSE_EVENT, "resumed")) < stream.index(
        ("conditions_approach_started", None))                     # held before commanding
    assert next(p for p in pauses(project, run_b) if p["phase"] == "holding")["stage"] == \
        "conditions"
    assert [a[1:] for a in acks(project, run_b)] == [("resume", "applied")]
    assert "run B starts PAUSED" in out and not parks(rig)


def test_chain_request_during_registration_carried_to_read(tmp_path, monkeypatch, fake_clock,
                                                           chemistry, capsys):
    """Run A is not pausable: a pause written to its directory is answered and carried at
    the next boundary, and run B starts held."""
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        op.hooks[("register",)] = lambda run_dir: op.request(run_dir, "pause")
        op.hooks[("on_hold",)] = resume(op)
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    run_a, run_b = the_run(project, HANDCAST_MODE), the_run(project, adopt.ADOPT_MODE)
    with DataStore(project) as store:
        assert store.run_outcome(run_a)["status"] == "done"
    assert [a[1:] for a in acks(project, run_a)] == [("pause", "applied")]
    carried = [e for e in events_of(project, run_a) if e["type"] == chain.CARRIED_EVENT]
    assert [(c["from_run"], c["to_stage"]) for c in carried] == [(run_a, chain.STAGE_READ)]
    assert [p["phase"] for p in pauses(project, run_b)] == ["requested", "holding", "resumed"]
    assert not parks(rig)


def test_chain_pause_resume_during_settle(tmp_path, monkeypatch, fake_clock, chemistry,
                                          capsys):
    """During the read, run B's own watcher: the settle holds and its clock excludes it."""
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        async def _pause(run_dir):
            answer = await op.answered(run_dir, op.request(run_dir, "pause"))
            assert answer["outcome"] == "applied", answer

        def _resume_after(run_dir):
            fake_clock.t += 5_000.0                                  # held for 5000 s
            op.request(run_dir, "resume")

        op.hooks[("sleep", 1)] = _pause
        op.hooks[("on_hold",)] = _resume_after
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    run_b = the_run(project, adopt.ADOPT_MODE)
    assert [a[1:] for a in acks(project, run_b)] == [("pause", "applied"),
                                                    ("resume", "applied")]
    holding = next(p for p in pauses(project, run_b) if p["phase"] == "holding")
    assert holding["stage"] == "settle_round"
    verdict = next(e for e in events_of(project, run_b) if e["type"] == "settle_verdict")
    assert verdict["paused_s"] == pytest.approx(5_000.0)
    assert not parks(rig)


# ── abort ────────────────────────────────────────────────────────────────────

def test_chain_abort_during_campaign_no_registration_exit1(tmp_path, monkeypatch, fake_clock,
                                                           chemistry, capsys):
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        def _abort():
            watcher = op.campaign_watchers[-1]
            op.request(watcher.run_dir, "abort")
            watcher.poll_once()

        op.hooks[("pump", 3)] = _abort
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out[-3000:]
    camp = the_run(project, CAMPAIGN_MODE)
    assert HANDCAST_MODE not in runs_by_mode(project)
    assert [a[1:] for a in acks(project, camp)] == [("abort", "applied")]
    assert len(parks(rig)) == 1                                       # the campaign's own
    recovery = out[out.index("!! ABORTED by operator in the campaign"):]
    assert f"(run {camp})" in recovery and "anneal hold never started" in recovery


@pytest.mark.parametrize("where", ["tail", "register"])
def test_chain_abort_carried_across_boundary_parks_prints_recovery(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys, where):
    """``tail``: before registration — nothing registered, `measure --with-run`.
    ``register``: run A is done, no run B — `read --run <A>`. Both park once, exit 1."""
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        op.hooks[(where,)] = lambda run_dir: op.request(run_dir, "abort")
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out[-3000:]
    camp = the_run(project, CAMPAIGN_MODE)
    modes = runs_by_mode(project)
    assert adopt.ADOPT_MODE not in modes
    assert len(parks(rig)) == 1 and "aborted by operator" in parks(rig)[0][1]
    aborted = [e for e in events_of(project, camp) if e["type"] == chain.ABORTED_EVENT]
    sheet = tmp_path / "sheet.toml"
    if where == "tail":
        assert HANDCAST_MODE not in modes
        assert [a[1:] for a in acks(project, camp)] == [("abort", "applied")]
        assert [e["before"] for e in aborted] == [chain.STAGE_GATE]
        assert "Nothing was registered" in out
        assert f"measure {sheet} --project {project} --with-run {camp}" in out
        return
    run_a = the_run(project, HANDCAST_MODE)
    assert [a[1:] for a in acks(project, run_a)] == [("abort", "applied")]
    assert [e["before"] for e in aborted] == [chain.STAGE_READ]
    assert f"read {sheet} --project {project} --run {run_a}" in out
    assert "!! ABORTED by operator at the chain boundary, before the read stage" in out


def test_chain_abort_during_read_parks_status_aborted_prints_read_recovery(
        tmp_path, monkeypatch, fake_clock, chemistry, capsys):
    """Run B parks itself and closes ``aborted``; the CLI names the re-read. (One park:
    the CLI's own catch-all would be declined by the active ParkGuard anyway, so the
    count below does not test the ``_NO_PARK`` exemption — it tests that one happened.)"""
    with chain_rig(monkeypatch, fake_clock, tmp_path) as (rig, op, project):
        async def _abort(run_dir):
            await op.answered(run_dir, op.request(run_dir, "abort"))

        op.hooks[("sleep", 1)] = _abort
        rc = run_chain(tmp_path, project)
    out = capsys.readouterr().out
    assert rc == cli.EXIT_FAILED, out[-3000:]
    run_a, run_b = the_run(project, HANDCAST_MODE), the_run(project, adopt.ADOPT_MODE)
    assert len(parks(rig)) == 1
    with DataStore(project) as store:
        assert store.run_outcome(run_b)["status"] == actl.ABORTED_STATUS
    assert [a[1:] for a in acks(project, run_b)] == [("abort", "applied")]
    recovery = out[out.index("!! ABORTED by operator during the read"):]
    assert f"Run B {run_b}: status aborted" in recovery
    assert f"read {tmp_path / 'sheet.toml'} --project {project} --run {run_a}" in recovery
    assert "failed: AdoptionAborted" not in out


# ── the read's control in isolation ──────────────────────────────────────────

def test_chain_dispatch_before_read_pause_resume_abort_outcomes():
    control = chain.ChainControl("c1", say=lambda _s: None)
    req = lambda action, seq: ce.ControlRequest(seq=seq, action=action)  # noqa: E731
    assert control.dispatch(req("resume", 1)) == "not_paused"
    assert control.dispatch(req("pause", 2)) == "applied" and control.paused
    assert control.dispatch(req("pause", 3)) == "already_paused"
    assert control.dispatch(req("abort", 4)) == "applied"
    assert control.dispatch(req("resume", 5)) == "ended"


def test_chain_outstanding_request_includes_one_the_finished_stage_answered_ended(tmp_path):
    run_dir = tmp_path / "run"
    request = write_control_request(run_dir, "pause", requested_by="test")
    assert chain.outstanding_request(run_dir) == request              # nobody answered
    chain.append_event(run_dir, "control_ack", outcome="ended", seq=request.seq,
                       action="pause")
    assert ce.unanswered_request(run_dir) is None
    assert chain.outstanding_request(run_dir) == request              # the stage was over
    chain.append_event(run_dir, "control_ack", outcome="applied", seq=request.seq,
                       action="pause")
    assert chain.outstanding_request(run_dir) is None                 # the chain answered
