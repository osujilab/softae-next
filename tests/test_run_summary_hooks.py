"""The finish hook on both campaign paths (spec ``docs/SubAgent docs/run_summary.md`` §5).

Mock rig only. The hook is the last statement of ``run_autonomous_campaign``'s and
``run_adoption``'s outer ``finally``: it writes the pair beside the run's data, and
nothing it does — a refusal, a builder fault — alters the status, the return value or
the exception unwinding.
"""

# Fixtures are imported from test_campaign_adopt and requested by parameter
# name, which ruff reads as redefining the import.
# ruff: noqa: F811

from __future__ import annotations

from pathlib import Path

import pytest

from softae.analysis.eis.observation import SigmaObservation
from softae.core import autonomous_wiring as aw
from softae.core import campaign_adopt as core
from softae.core import run_summary as rs
from softae.core import run_summary_sources
from softae.core.autonomous_wiring import CampaignSpec, run_autonomous_campaign
from softae.core.data_store import DataStore
from softae.drivers.mock_factory import create_mock_manager
from tests.support import run_summary_reference as ref
from tests.test_campaign_adopt import (  # noqa: F401 - fixtures, see above
    _adopt_run,
    _run_cli,
    fake_settle,
    make_interrupted_run,
    project,
    sigma_kind,
    spec,
    spec_path,
)


class Boom(RuntimeError):
    """The exception the campaign must re-raise unchanged."""


def _spec(**over) -> CampaignSpec:
    base = dict(name="summary_hook", channels=(21, 22), pcb_name="SoftAE_EIS_4Stripe",
                parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
                vol_params=("vol_p0",), pump_ids=(0,), deadvols=(10.0,), time_scale=0.0,
                budget=2, seed=7, optimizer="grid")
    return CampaignSpec(**{**base, **over})


def _observation(_results, params) -> SigmaObservation:
    """An admitted σ value, so every DOE row carries an observation record (forward run)."""
    return SigmaObservation(kind="value", reported=1e-6 * float(params["vol_p0"]), lower=None,
                            regime="A", basis="sum", R_film_ohm=1e6, admitted=True,
                            classified=True)


@pytest.fixture
async def connected():
    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


def _pair(run_dir: Path) -> list[str]:
    return sorted(p.name for p in run_dir.iterdir() if p.name.startswith("run_summary"))


async def test_run_summary_hook_autonomous_finish_writes_summary(connected, tmp_path):
    with DataStore(tmp_path / "proj") as store:
        result = await run_autonomous_campaign(_spec(batch=True), manager=connected,
                                               data_store=store, objective_extractor=_observation)
        assert _pair(store.run_dir(result.run_id)) == [rs.CSV_NAME, rs.MD_NAME]
        md = (store.run_dir(result.run_id) / rs.MD_NAME).read_text(encoding="utf-8")
        assert store.run_outcome(result.run_id)["status"] == "stopped"     # budget spent
    assert md.rstrip().endswith("(hook)")
    assert "2 of 2 wells closed" in md
    assert [line.split(" | ")[0] for line in md.splitlines() if line.startswith("| 2")] == [
        "| 21", "| 22"]


async def test_run_summary_hook_autonomous_exception_writes_summary_reraises_original(
        connected, tmp_path):
    def _fail_at_first_result(event):
        if event["type"] == "result":
            raise Boom("a consumer failed mid-run")

    with DataStore(tmp_path / "proj") as store:
        with pytest.raises(Boom, match="a consumer failed mid-run"):
            await run_autonomous_campaign(_spec(batch=True), manager=connected,
                                          data_store=store, objective_extractor=_observation,
                                          on_event=_fail_at_first_result)
        run_id = store.query_runs()[0]["run_id"]
        assert store.run_outcome(run_id)["status"] == "error"
        assert _pair(store.run_dir(run_id)) == [rs.CSV_NAME, rs.MD_NAME]


async def test_run_summary_hook_nothing_cast_writes_no_files(connected, tmp_path):
    from softae.core.autonomous_loop import BoardCheck

    with DataStore(tmp_path / "proj") as store:
        store.record_electrode_cast(0, 1)
        result = await run_autonomous_campaign(
            _spec(channels=(1, 2), electrode_capacity=8, equilibration_s=0.0),
            manager=connected, data_store=store,
            on_board_check=lambda bid, occ: BoardCheck.CANCEL)
        assert result.n_trials == 0
        assert _pair(store.run_dir(result.run_id)) == []


async def test_run_summary_hook_builder_failure_leaves_status_and_result_unchanged(
        connected, tmp_path, monkeypatch):
    reached: list[str] = []

    def _unreadable(*_a, **_k):                # inside collect_run_summary, not the wrapper
        reached.append("payload")
        raise RuntimeError("payload store went away")

    monkeypatch.setattr(run_summary_sources, "read_abs_z", _unreadable)
    with DataStore(tmp_path / "proj") as store:
        result = await run_autonomous_campaign(_spec(batch=True), manager=connected,
                                               data_store=store, objective_extractor=_observation)
        assert reached                         # the fault fired, so the catch was exercised
        assert (result.n_trials, result.final_state) == (2, "STOPPED")
        assert store.run_outcome(result.run_id)["status"] == "stopped"
        run_dir = store.run_dir(result.run_id)
        assert _pair(run_dir) == []
        assert not list(run_dir.glob("*.tmp"))


async def test_run_summary_hook_runs_after_rig_claim_released(
        connected, tmp_path, monkeypatch):
    order: list[str] = []

    class _Stack(aw.ExitStack):
        def close(self):
            order.append("claim_closed")
            super().close()

    monkeypatch.setattr(aw, "ExitStack", _Stack)
    monkeypatch.setattr(aw, "write_run_summary_safely",
                        lambda *_a, **_k: order.append("summary"))
    with DataStore(tmp_path / "proj") as store:
        await run_autonomous_campaign(_spec(), manager=connected, data_store=store,
                                      objective_extractor=_observation)
    assert order[-2:] == ["claim_closed", "summary"]


# ── run_adoption ─────────────────────────────────────────────────────────────

def test_run_summary_hook_adoption_done_writes_summary(
        spec, spec_path, project, fake_settle, sigma_kind):
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == 0
    with DataStore(project) as store:
        new = _adopt_run(store)
        assert store.run_outcome(new)["status"] == "done"
        assert _pair(store.run_dir(new)) == [rs.CSV_NAME, rs.MD_NAME]
        md = (store.run_dir(new) / rs.MD_NAME).read_text(encoding="utf-8")
    assert "4 of 4 wells closed" in md and f"Adopted from `{dead}`" in md


def test_run_summary_hook_adoption_abort_writes_summary_reraises(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    from softae.drivers.mock_temp_controller import MockTempController

    original_connect, original_run = MockTempController.connect, core.run_adoption
    raised: list[BaseException] = []

    async def _stuck(self):
        await original_connect(self)
        self.never_arrives = True

    async def _spy(*a, **k):
        try:
            return await original_run(*a, **k)
        except BaseException as exc:
            raised.append(exc)
            raise

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    monkeypatch.setattr(core, "run_adoption", _spy)
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == 1
    assert [type(e) for e in raised] == [core.ConditionsNotReached]
    with DataStore(project) as store:
        new = _adopt_run(store)
        assert store.run_outcome(new)["status"] == "error"
        assert _pair(store.run_dir(new)) == [rs.CSV_NAME, rs.MD_NAME]
        md = (store.run_dir(new) / rs.MD_NAME).read_text(encoding="utf-8")
    assert "0 of 4 wells closed" in md


def test_run_summary_hook_adoption_runs_after_rig_claim_released(
        spec, spec_path, project, fake_settle, sigma_kind, monkeypatch):
    order: list[str] = []

    class _Stack(core.ExitStack):
        def close(self):
            order.append("claim_closed")
            super().close()

    monkeypatch.setattr(core, "ExitStack", _Stack)
    monkeypatch.setattr(core, "write_run_summary_safely",
                        lambda *_a, **_k: order.append("summary"))
    with DataStore(project) as store:
        dead = make_interrupted_run(store, spec)
    assert _run_cli(spec_path, project, dead) == 0
    assert order[-2:] == ["claim_closed", "summary"]


# ── the hook against the reference run ──────────────────────────────────────

def test_run_summary_hook_configured_db_filename_honoured(tmp_path, monkeypatch):
    from softae.config import loader

    root = ref.build_reference_project(tmp_path / "proj")
    for suffix in ("", "-wal", "-shm"):                     # the store under another name
        old = root / "db" / f"softae.db{suffix}"
        if old.exists():
            old.rename(root / "db" / f"instance.db{suffix}")
    monkeypatch.setattr(loader, "data_db_filename", lambda: "softae.db")
    assert rs.write_run_summary_safely(root, ref.RUN_ID) is None       # control: not found
    monkeypatch.setattr(loader, "data_db_filename", lambda: "instance.db")
    run_dir = root / "runs" / ref.RUN_ID
    assert rs.write_run_summary_safely(root, ref.RUN_ID) == [run_dir / rs.MD_NAME,
                                                             run_dir / rs.CSV_NAME]
    assert _pair(run_dir) == [rs.CSV_NAME, rs.MD_NAME]


def test_run_summary_hook_non_sigma_run_writes_nothing_logs_accurate_reason(tmp_path):
    from structlog.testing import capture_logs

    root = ref.build_reference_project(tmp_path / "proj",
                                       doe_rows=[(*r[:4], None) for r in ref.DOE_ROWS])
    ref.set_objective(root, "mean_abs_z")
    with capture_logs() as logs:
        assert rs.write_run_summary_safely(root, ref.RUN_ID) is None
    assert _pair(root / "runs" / ref.RUN_ID) == []
    skipped = [e for e in logs if e["event"] == "run_summary_skipped"]
    assert [e["reason"] for e in skipped] == [
        "run objective is mean_abs_z, not conductivity; the run summary covers conductivity "
        "runs only"]
