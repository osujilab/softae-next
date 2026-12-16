"""Q11: reference wells are measured every round but kept out of the settle criterion.

Ruling 2026-12-14 (``handcast_adopt_spec.md`` Q11, changed): the sheet's reference
wells (role = "reference") reach ``run_adoption(settle_exclude=...)``; the gate
names them ``reference`` (F6 S2, 2026-12-15; they read ``absent`` before), their
raws are still stored every round and they are still read in production. Mock
rig, ``tmp_path`` stores, fake settle clock.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from softae.analysis.equilibration import EXCLUDED_REFERENCE
from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core.campaign_handcast_plan import plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from softae.tools import campaign_handcast as cli
from tests.support.handcast_fixtures import (
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

REFERENCE = 4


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
    monkeypatch.setattr("sys.stdin", None)
    return fake_clock


def _measure(tmp_path, project) -> int:
    sheet = write_sheet(tmp_path / "s.toml", sheet_text())
    return cli.main(["measure", str(sheet), "--project", str(project), "--mock", "--yes",
                     "--head-up", "--re-untied"])


def _run_b(project) -> tuple[list[dict], list[dict], list[dict]]:
    with DataStore(project) as store:
        run_b = next(r["run_id"] for r in store.query_runs()
                     if r["workflow_mode"] == adopt.ADOPT_MODE)
        events = [json.loads(x) for x in (store.run_dir(run_b) / "events.jsonl")
                  .read_text(encoding="utf-8").splitlines()]
        settle = json.loads((store.run_dir(run_b) / "settle.json").read_text(encoding="utf-8"))
        rows = store.query_measurements(run_id=run_b)
    return events, settle, rows


def _excluded(verdict: dict) -> dict[int, str]:
    return {int(k): v for k, v in (verdict.get("excluded") or {}).items()}


def test_run_adoption_settle_exclude_reference_named_from_gate_still_read(
        tmp_path, chemistry, project, fake_settle):
    assert _measure(tmp_path, project) == cli.EXIT_OK
    events, settle, rows = _run_b(project)
    verdict = next(e for e in events if e["type"] == "settle_verdict")
    assert verdict["settle_excluded_references"] == [REFERENCE]
    assert settle[0]["settle_excluded_references"] == [REFERENCE]
    assert _excluded(verdict).get(REFERENCE) == EXCLUDED_REFERENCE
    assert REFERENCE not in verdict["participating"]
    settle_rows = [m for m in rows if m.get("certification") is None]
    production = [m for m in rows if m.get("certification") is not None]
    n_rounds = verdict["n_rounds"]
    assert sum(1 for m in settle_rows if m["channel"] == REFERENCE) == n_rounds
    assert sorted(m["channel"] for m in production) == [1, 2, 3, REFERENCE]
    # S3 on the hand-cast path: every well carries its own word, and the
    # production row carries the same word the verdict gave it.
    words = {int(ch): v["word"] for ch, v in verdict["deviation_by_channel"].items()}
    assert words[REFERENCE] == EXCLUDED_REFERENCE
    assert set(words) == {1, 2, 3, REFERENCE}
    assert {m["channel"]: m["well_verdict"] for m in production} == words


def test_run_adoption_no_exclusion_reference_participates(
        tmp_path, chemistry, project, fake_settle, monkeypatch):
    """Fault control: the same board without the keyword leaves the reference judged."""
    real = adopt.run_adoption

    async def _without(*a, settle_exclude=frozenset(), **k):
        return await real(*a, **k)

    monkeypatch.setattr(adopt, "run_adoption", _without)
    assert _measure(tmp_path, project) == cli.EXIT_OK
    events, _settle, _rows = _run_b(project)
    verdict = next(e for e in events if e["type"] == "settle_verdict")
    assert "settle_excluded_references" not in verdict
    assert _excluded(verdict).get(REFERENCE) != EXCLUDED_REFERENCE


def test_run_adoption_settle_exclude_unknown_channel_refused_before_writing(
        tmp_path, chemistry, project):
    from softae.drivers.factory import create_manager

    chem, sols = chemistry
    sheet = load_sheet(write_sheet(tmp_path / "s.toml", sheet_text()))

    async def _go(store):
        manager = create_manager(mock=True)
        await manager.connect_all()
        try:
            run_a = await core.run_handcast_register(
                plan_handcast(sheet, store, chem=chem, sols=sols),
                manager=manager, data_store=store)
            adoption = core.plan_read(sheet, store, run_a)
            with pytest.raises(adopt.AdoptionRefused, match="settle_exclude"):
                await adopt.run_adoption(sheet.spec, adoption, manager=manager,
                                         data_store=store, settle_exclude=frozenset({99}))
        finally:
            await manager.disconnect_all()

    with DataStore(project) as store:
        asyncio.run(_go(store))
        assert not [r for r in store.query_runs() if r["workflow_mode"] == adopt.ADOPT_MODE]
