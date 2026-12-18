"""R2: a re-read asked for in the sheet — the plan page, ``plan_read``/``run_read``, the chain.

Spec: ``docs/SubAgent docs/reread_joint_read_spec.md`` §3.2, §3.4, §3.5, §5 (lane R2).
The fixture store is board 4 on 2026-12-17 AFTER batch 2's cast-only campaign and
BEFORE run A registers wells 17 and 32 — the state the operator's ``plan`` and
``measure --with-run`` start from. It is built by lane R1's helpers
(``tests/test_adopt_reread.py``) through the real code paths:

==========================  ======================  ==================================
board 4 (live store)        here                    how
==========================  ======================  ==================================
074245Z fixedcast batch1    ``campaign1`` 5-12      ``run_autonomous_campaign``, mock
110019Z_handcast            ``hand1`` 1-4, 13-16    ``run_handcast_register`` (cure)
150556Z_adopt (done)        ``read1``               adopt's ``_start_run``, 128 spectra
batch-2 campaign            ``campaign2`` 18-31     ``run_autonomous_campaign``, mock
batch-2 sheet               17, 32 (PAA references) NOT registered (run A is the test's)
==========================  ======================  ==================================
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core import handcast_chain as chain
from softae.core.campaign_handcast_plan import HANDCAST_MODE, ROUTE_CHAIN, plan_handcast
from softae.core.data_store import DataStore
from softae.core.handcast_sheet import load_sheet
from softae.tools import campaign_handcast as cli
from tests.support.handcast_fixtures import (
    BOARD,
    make_board,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_adopt_reread import (
    BATCH1,
    BOARD_ALL,
    CAMPAIGN1,
    CAMPAIGN2,
    HAND1,
    HAND1_WELLS,
    HAND2,
    RIG1,
    RIG2,
    _campaign,
    adopt_run,
    hand_sheet_text,
    insert_spectra,
    register,
)
from tests.test_campaign_cast_only import eventing_anneal

#: Batch 2's hand half as the real sheet has it: two PAA references at the range ends.
HAND2_REFS = [(17, "A", 73.6, 160, "reference"), (32, "A", 73.6, 160, "reference")]
REFS = [17, 32]
ALTERED = 8
RIG = ["--mock", "--yes", "--head-up", "--re-untied"]
_ROUND = re.compile(r"settle_eis_ch(\d+)_r(\d+)")


def reread_section(reads, *, every: int | None = 0, altered: int | None = ALTERED) -> str:
    cadence = "" if every is None else f"spectate_every = {every}\n"
    block = (f"[handcast.reread]\nreads = {json.dumps(list(reads))}\n"
             f'reason = "joint read of board 4 (ruling 2026-12-17)"\n{cadence}')
    if altered is not None:
        block += (f"[[handcast.reread.altered]]\nelectrode = {altered}\n"
                  'at = "2026-12-16T12:00:00-05:00"\n'
                  'note = "film strip removed between RE and WE; not poolable"\n'
                  "evidence_measurement_ids = [5094, 5095]\n")
    return block


def batch2_sheet(b: dict, path: Path, section: str | None = "default") -> Path:
    """Batch 2's hand sheet (17, 32), with *section* (``None``: no re-read at all)."""
    if section == "default":
        section = reread_section([b["read1"]])
    text = hand_sheet_text(HAND2_REFS, name=HAND2, campaign=CAMPAIGN2,
                           cast_start=b["cast_at"], cast_end=b["cast_at"])
    if section is not None:
        text = text.replace("[solutions.P]", f"{section}\n[solutions.P]", 1)
    return write_sheet(path, text)


def build_pre_board(root: Path) -> dict:
    """Board 4 after batch 2's cast-only campaign, before run A (module docstring)."""
    from datetime import datetime, timezone

    with pytest.MonkeyPatch.context() as mp:
        chemistry = use_handcast_chemistry(mp, root / "chem")
        eventing_anneal(mp)
        out: dict = {"project": root / "proj"}
        with DataStore(out["project"]) as store:
            make_board(store)
            out["campaign1"] = _campaign(root, store, CAMPAIGN1, RIG1)
            sheet1 = load_sheet(write_sheet(root / "hand1.toml", hand_sheet_text(
                HAND1_WELLS, name=HAND1, campaign=CAMPAIGN1)))
            out["hand1"] = register(sheet1, store, chemistry, out["campaign1"])
            read_plan = core.plan_read(sheet1, store, out["hand1"])
            assert read_plan.ok, read_plan.refusals
            out["aborted_read"] = adopt_run(sheet1.spec, read_plan, store, "aborted")
            out["read1"] = adopt_run(sheet1.spec, read_plan, store, "done")
            insert_spectra(store, out["read1"], read_plan.sample_uuid_by_channel)
            out["cast_at"] = datetime.now(timezone.utc).isoformat()
            out["campaign2"] = _campaign(root, store, CAMPAIGN2, RIG2)
    return out


@pytest.fixture(scope="module")
def pre_board(tmp_path_factory) -> dict:
    """Never mutated: tests that write work on :func:`board`'s copy."""
    return build_pre_board(tmp_path_factory.mktemp("reread_pre_board"))


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


@pytest.fixture
def board(tmp_path, pre_board) -> dict:
    return {**pre_board,
            "project": Path(shutil.copytree(pre_board["project"], tmp_path / "proj"))}


def _plan(b: dict, tmp_path: Path, chemistry, section="default", **kw):
    chem, sols = chemistry
    sheet = load_sheet(batch2_sheet(b, tmp_path / "s.toml", section))
    kw.setdefault("with_run", b["campaign2"])
    with DataStore(b["project"]) as store:
        return plan_handcast(sheet, store, chem=chem, sols=sols, **kw)


def _register_a(b: dict, sheet, chemistry) -> str:
    with DataStore(b["project"]) as store:
        return register(sheet, store, chemistry, b["campaign2"])


# ── the plan page (before run A exists) ──────────────────────────────────────

def test_plan_handcast_reread_page_lists_thirty_two_wells_and_cadence(pre_board, tmp_path,
                                                                     chemistry):
    b = pre_board
    plan = _plan(b, tmp_path, chemistry)
    page = plan.describe()
    assert plan.ok, plan.refusals
    assert sorted(plan.reread_channels) == BATCH1
    assert "   run B reads 32 well(s): 2 hand, 14 rig, 16 re-read" in page
    assert (f"RE-READ: wells {BATCH1} from {[b['read1']]}; reason: joint read of board 4 "
            "(ruling 2026-12-17)") in page
    assert ("ROLES: gating 18-31; reference 17, 32; spectated 1-16; no roles section, all "
            "by default") in page
    assert (f"   spectated wells {BATCH1}: measured at the start of settle (round 0) and at "
            "the production read only, NOT in the settle gate") in page
    assert "0th" not in page
    assert (f"   ALTERED ch{ALTERED} at 2026-12-16T12:00:00-05:00: film strip removed "
            "between RE and WE; not poolable (read; not poolable)") in page
    listed = [int(m.group(1)) for m in re.finditer(r"^\s+(\d+) (?:hand|rig)\s+SAM-", page,
                                                   re.MULTILINE)]
    assert sorted(listed) == list(range(1, 17)) + RIG2       # every adopted well, once
    assert not plan.warnings, plan.warnings                   # 18-31 gate


@pytest.mark.parametrize("every,words", [
    (None, "measured at the start of settle (round 0) and at the production read only, "
           "NOT in the settle gate"),
    (1, "spectated every round (rounds 0, 1, 2, ...), NOT in the settle gate; all read in "
        "the production read"),
    (2, "spectated every 2nd round (rounds 0, 2, 4, ...), NOT in the settle gate; all read "
        "in the production read"),
    (3, "spectated every 3rd round (rounds 0, 3, 6, ...), NOT in the settle gate"),
], ids=["absent_is_zero", "one", "two", "three"])
def test_plan_handcast_reread_cadence_line_names_rounds(pre_board, tmp_path, chemistry,
                                                        every, words):
    plan = _plan(pre_board, tmp_path, chemistry, reread_section([pre_board["read1"]],
                                                                every=every))
    assert f"   spectated wells {BATCH1}: {words}" in plan.describe()


def test_plan_handcast_reread_block_printed_above_every_refusal(pre_board, tmp_path,
                                                                chemistry):
    b = pre_board
    plan = _plan(b, tmp_path, chemistry, reread_section([b["read1"], b["aborted_read"]]))
    lines = plan.describe().splitlines()
    assert any(f"re-read names {b['aborted_read']}, which ended 'aborted'" in r
               for r in plan.refusals), plan.refusals
    first_refusal = next(i for i, x in enumerate(lines) if x.startswith("REFUSED:"))
    assert lines.index(next(x for x in lines if x.startswith("RE-READ:"))) < first_refusal


def test_plan_handcast_reread_unknown_read_refused_before_run_a(pre_board, tmp_path,
                                                                chemistry):
    plan = _plan(pre_board, tmp_path, chemistry, reread_section(["no_such_read"]))
    assert "re-read names 'no_such_read', which is unknown to this store" in plan.refusals
    assert plan.describe().count("RE-READ: wells [] from ['no_such_read']") == 1


def test_plan_handcast_reread_spectrum_from_unnamed_run_refused(board, tmp_path, chemistry):
    with DataStore(board["project"]) as store:
        uuid8 = next(r["sample_uuid"] for r in store.electrode_occupancy_rows(BOARD)
                     if r["electrode"] == ALTERED)
        other = store.start_run("manual_eis", mode="full", campaign="manual")
        store.finish_run(other, "done")
        insert_spectra(store, other, {ALTERED: uuid8}, rounds=0)
    plan = _plan(board, tmp_path, chemistry)
    assert any(r.startswith("1 adopted sample id(s) carry spectra from run(s) the re-read "
                            f"does not name: ['{other}']") for r in plan.refusals), \
        plan.refusals


def test_sheet_altered_well_not_in_reread_refused(board, tmp_path, chemistry):
    """Page: a hand well (17) and a rig well (20) are read but never read before.
    ``plan_read``: the same rule over the wells run B reads."""
    b = board
    section = reread_section([b["read1"]], altered=17) + (
        '[[handcast.reread.altered]]\nelectrode = 20\nat = "2026-12-16T12:00:00-05:00"\n'
        'note = "x"\n')
    plan = _plan(b, tmp_path, chemistry, section)
    assert (f"[handcast.reread] altered well(s) [17, 20] are not re-read wells ({BATCH1}): "
            "an alteration is stated against an earlier read, so only a well read before "
            "can carry one") in plan.refusals
    run_a = _register_a(b, load_sheet(batch2_sheet(b, tmp_path / "ok.toml")), chemistry)
    with DataStore(b["project"]) as store:
        read = core.plan_read(load_sheet(batch2_sheet(b, tmp_path / "s.toml", section)),
                              store, run_a)
    assert any(r.startswith("[handcast.reread] altered well(s) [17, 20] are not re-read")
               for r in read.refusals), read.refusals


def test_plan_handcast_warning_when_no_well_gates(pre_board, tmp_path, chemistry):
    """The cure's rig wells gate: no warning with them, and none while they are unknown
    (the page names them as the gate instead of printing "gating none")."""
    b = pre_board
    assert _plan(b, tmp_path, chemistry).warnings == ()
    alone = _plan(b, tmp_path, chemistry, with_run=None)           # rig wells not known
    assert alone.warnings == ()
    assert ("ROLES (the cure campaign's wells are not known yet; checked again at the read): "
            "gating the cure campaign's unlisted wells; reference 17, 32; spectated 1-16; "
            "no roles section, all by default") in alone.describe()
    from softae.core.campaign_handcast_plan import _no_gating_warning
    roles = SimpleNamespace(reference=frozenset(REFS), spectated=frozenset(BATCH1))
    assert _no_gating_warning(roles) == (
        f"no well gates the settle: wells {REFS} are references and wells {BATCH1} "
        "are spectated; it holds to max_hold_s and records not_evaluable")


def test_plan_handcast_all_reference_sheet_with_cure_wells_no_warning(pre_board, tmp_path,
                                                                     chemistry):
    """Spec §2 row 11: the warning counted the sheet's wells only. The cure's 14 rig
    wells gate, so the old warning was false; without them it stands, word for word."""
    b = pre_board
    old = ("every well is a reference: no well gates the settle, so it holds to max_hold_s "
           "and records not_evaluable")
    assert _plan(b, tmp_path, chemistry, None).warnings == ()
    assert old not in _plan(b, tmp_path, chemistry, None, with_run=None).warnings
    chained = _plan(b, tmp_path, chemistry, None, with_run=None, route=ROUTE_CHAIN)
    assert old not in chained.warnings            # the chain's campaign casts the gate


# ── plan_read / run_read (run B) ─────────────────────────────────────────────

def test_plan_read_reread_from_sheet_thirty_two_wells(board, tmp_path, chemistry):
    b = board
    sheet = load_sheet(batch2_sheet(b, tmp_path / "s.toml"))
    run_a = _register_a(b, sheet, chemistry)
    with DataStore(b["project"]) as store:
        plan = core.plan_read(sheet, store, run_a)
        plain = core.plan_read(load_sheet(batch2_sheet(b, tmp_path / "p.toml", None)),
                               store, run_a)
    assert plan.ok, plan.refusals
    assert plan.channels == BOARD_ALL and plan.reread.reads == (b["read1"],)
    assert [w.channel for w in plan.wells if w.reread_of] == BATCH1
    assert [w.channel for w in plan.wells if w.altered] == [ALTERED]
    assert plain.ok and plain.reread is None and plain.channels == list(range(17, 33))


def test_run_read_spectate_every_passed_from_sheet(board, tmp_path, monkeypatch):
    seen: list[dict] = []

    async def _fake(*_a, **kw):
        seen.append(kw)

    monkeypatch.setattr(adopt, "run_adoption", _fake)
    for section in (reread_section([board["read1"]], every=3),
                    reread_section([board["read1"]], every=None), None):
        sheet = load_sheet(batch2_sheet(board, tmp_path / "s.toml", section))
        asyncio.run(core.run_read(sheet, None, manager=None, data_store=None))
    assert seen[0]["spectate_every"] == 3
    assert seen[1]["spectate_every"] == 0             # key absent: the ruled default (§10)
    assert "spectate_every" not in seen[2]            # no section: the call is as before
    assert {frozenset(s["settle_exclude"]) for s in seen} == {frozenset(REFS)}


def test_chain_read_inherits_reread_from_sheet(board, tmp_path, chemistry, monkeypatch):
    """No edit to ``handcast_chain.py``: its gate, registration and read take the sheet."""
    from softae.drivers.factory import create_manager

    b = board
    chem, sols = chemistry
    sheet = load_sheet(batch2_sheet(b, tmp_path / "s.toml",
                                    reread_section([b["read1"]], every=3)
                                    + "[handcast.roles]\ngating = [5]\n"))
    seen: dict = {}

    async def _fake(spec, plan, **kw):
        seen.update(plan=plan, **kw)
        return SimpleNamespace(run_id="fake_run_b")

    monkeypatch.setattr(adopt, "run_adoption", _fake)
    plan = SimpleNamespace(sheet=sheet, chain_id="chain-test",
                           campaign_spec=SimpleNamespace(budget=14, replicates=1))

    async def _go():
        manager = create_manager(mock=True)
        await manager.connect_all()
        manager.get("syringe").set_head_state(True)
        try:
            with DataStore(b["project"]) as store:
                runner = chain.ChainRunner(plan, manager=manager, data_store=store,
                                           on_event_for=lambda _role: None, chem=chem,
                                           sols=sols, say=lambda _s: None)
                runner.state.campaign_run = b["campaign2"]
                gate = runner._gate()
                run_a = await runner._register(gate)
                await runner._read(run_a)
                return gate
        finally:
            await manager.disconnect_all()

    gate = asyncio.run(_go())
    assert sorted(gate.reread_channels) == BATCH1
    assert seen["plan"].channels == BOARD_ALL and seen["spectate_every"] == 3
    assert seen["roles"] == {"gating": [5]} and seen["allow_no_gating"] is False
    assert "ROLES: gating 5, 18-31;" in gate.describe()


# ── end to end: the batch-2 shape, mock rig ──────────────────────────────────

@pytest.fixture
def fake_settle(monkeypatch, fake_clock):
    monkeypatch.setattr(adopt, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    monkeypatch.setattr("sys.stdin", None)
    return fake_clock


@pytest.mark.parametrize("every", [0, 2], ids=["ruled_round0_only", "every_2nd"])
def test_batch2_shape_mock_cast_only_then_measure_reread_reads_thirty_two_in_one_settle(
        board, tmp_path, chemistry, fake_settle, capsys, every):
    """``measure --with-run`` from the sheet: run A registers 17/32, run B settles once
    with 1-16 spectated, then reads all 32 (spec §3.4, §5 E2E). 0 is the ruling (§10):
    1-16 in settle round 0 only; 2 is the explicit sparse option."""
    b = board
    sheet = batch2_sheet(b, tmp_path / "s.toml", reread_section([b["read1"]], every=every))
    rc = cli.main(["measure", str(sheet), "--project", str(b["project"]), *RIG,
                   "--with-run", b["campaign2"]])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out[-3000:]
    with DataStore(b["project"]) as store:
        runs = {r["workflow_mode"]: r["run_id"] for r in store.query_runs()
                if r["run_id"] not in (b["read1"], b["aborted_read"])}
        run_b = next(r["run_id"] for r in store.query_runs()
                     if r["workflow_mode"] == adopt.ADOPT_MODE
                     and r["run_id"] not in (b["read1"], b["aborted_read"]))
        rows = store.query_measurements(run_id=run_b)
        run_dir = store.run_dir(run_b)
        settle = json.loads((run_dir / "settle.json").read_text(encoding="utf-8"))[0]
        record = json.loads((run_dir / adopt.ADOPTION_SIDECAR).read_text(encoding="utf-8"))
    assert HANDCAST_MODE in runs
    production = [m for m in rows if m.get("certification") is not None]
    assert sorted(m["channel"] for m in production) == BOARD_ALL
    rounds: dict[int, list[int]] = {}
    for m in rows:
        if m.get("certification") is None:
            ch, i = map(int, _ROUND.search(str(m["payload_path"])).groups())
            rounds.setdefault(ch, []).append(i)
    n = settle["n_rounds"]
    assert n >= 3, n
    spectated = [0] if every == 0 else list(range(0, n, every))
    assert {ch: sorted(r) for ch, r in rounds.items() if ch in BATCH1} == {
        ch: spectated for ch in BATCH1}
    assert {ch: sorted(r) for ch, r in rounds.items() if ch > 16} == {
        ch: list(range(n)) for ch in range(17, 33)}
    per_round = {i: sorted(ch for ch, r in rounds.items() if i in r) for i in range(n)}
    assert per_round[0] == BOARD_ALL                  # 32 at the start of settle
    if every == 0:
        assert all(per_round[i] == list(range(17, 33)) for i in range(1, n)), per_round
    assert settle["spectate_every"] == every
    assert record["settle_spectated"] == {"channels": BATCH1, "every": every}
    assert record["reread"]["reads"] == [b["read1"]]
    assert {m["invalid_reason"] is not None for m in rows if m["channel"] == ALTERED} == {True}
    assert all(m["invalid_reason"] is None for m in rows if m["channel"] != ALTERED)
    assert f"RE-READ: wells {BATCH1}" in out


# ── [handcast.roles] (spec §11): declared settle roles ───────────────────────

from tests import test_adopt_multi_source as multi  # noqa: E402

campaign_base = multi.campaign_base
NOT_EVALUABLE = "the settle holds to max_hold_s and reports not_evaluable"


def roles_section(body: str) -> str:
    return f"[handcast.roles]\n{body}\n"


def _run_b(project: Path, before: set[str]) -> SimpleNamespace:
    """Run B of a ``measure``: its rows, settle record, adoption record, events."""
    with DataStore(project) as store:
        run_b = next(r["run_id"] for r in store.query_runs()
                     if r["workflow_mode"] == adopt.ADOPT_MODE and r["run_id"] not in before)
        run_dir = store.run_dir(run_b)
        rows = store.query_measurements(run_id=run_b)
        events = [json.loads(x) for x in (run_dir / "events.jsonl")
                  .read_text(encoding="utf-8").splitlines()]
        return SimpleNamespace(
            rows=rows, events=events,
            settle=json.loads((run_dir / "settle.json").read_text(encoding="utf-8"))[0],
            record=json.loads((run_dir / adopt.ADOPTION_SIDECAR).read_text(encoding="utf-8")))


def _settle_rounds(rows) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for m in rows:
        if m.get("certification") is None:
            ch, i = map(int, _ROUND.search(str(m["payload_path"])).groups())
            out.setdefault(ch, []).append(i)
    return {ch: sorted(r) for ch, r in out.items()}


def test_plan_handcast_roles_declared_moves_reread_well_to_gating(pre_board, tmp_path,
                                                                  chemistry):
    b = pre_board
    plan = _plan(b, tmp_path, chemistry,
                 reread_section([b["read1"]]) + roles_section("gating = [5]"))
    page = plan.describe()
    assert plan.ok, plan.refusals
    assert ("ROLES: gating 5, 18-31; reference 17, 32; spectated 1-4, 6-16; listed in the "
            "roles section: 5") in page
    assert f"   spectated wells {[c for c in BATCH1 if c != 5]}: measured at the start" in page


@pytest.mark.parametrize("body,needle", [
    ("gating = [5]\nspectated = [5]", "well(s) listed in more than one roles group: "
                                      "5 (gating, spectated)"),
    ("spectated = [40]", "the roles section lists well(s) [40] that are not part of this "
                         "read"),
    ("gating = [17]", 'well(s) [17] have role = "reference" on the hand sheet but the roles '
                      "section lists them under gating; the two must agree"),
    (f"spectated = {list(range(18, 32))}", "no well gates the settle: wells [17, 32] are "
                                            "references and wells"),
], ids=["twice", "not_in_read", "hand_reference_conflict", "no_gating"])
def test_plan_handcast_roles_resolver_refusal_on_page(pre_board, tmp_path, chemistry, body,
                                                      needle):
    plan = _plan(pre_board, tmp_path, chemistry,
                 reread_section([pre_board["read1"]]) + roles_section(body))
    assert any(needle in r for r in plan.refusals), plan.refusals
    assert "ROLES: not resolved (see the refusals below)" in plan.describe()


def test_plan_handcast_roles_no_gating_allowed_says_not_evaluable(pre_board, tmp_path,
                                                                  chemistry):
    plan = _plan(pre_board, tmp_path, chemistry, reread_section([pre_board["read1"]])
                 + roles_section(f"spectated = {list(range(18, 32))}\nallow_no_gating = true"))
    assert plan.ok, plan.refusals
    assert plan.warnings == ()                    # the opt-in is stated on the ROLES line
    assert "gating none; reference 17, 32; spectated 1-16, 18-31" in plan.describe()
    assert NOT_EVALUABLE in plan.describe()


def test_plan_handcast_roles_without_reread_plain_read(pre_board, tmp_path, chemistry):
    """No re-read: the operator spectates a fresh rig well (20) of a plain 16-well read."""
    plan = _plan(pre_board, tmp_path, chemistry, roles_section("spectated = [20]"))
    page = plan.describe()
    assert plan.ok, plan.refusals
    assert "RE-READ" not in page
    assert ("ROLES: gating 18-19, 21-31; reference 17, 32; spectated 20; listed in the "
            "roles section: 20") in page
    assert "   spectated wells [20]: measured at the start of settle (round 0)" in page


def test_plan_handcast_roles_chain_route_checked_again_at_read(pre_board, tmp_path,
                                                               chemistry):
    """Before the campaign casts its wells are unknown: listing one is not refused, no
    well gating is not refused, and the page says the read checks again."""
    plan = _plan(pre_board, tmp_path, chemistry,
                 reread_section([pre_board["read1"]]) + roles_section("spectated = [20]"),
                 with_run=None, route=ROUTE_CHAIN)
    assert not any("roles" in r or "gates" in r for r in plan.refusals), plan.refusals
    assert ("ROLES (the cure campaign's wells are not known yet; checked again at the "
            "read): gating the cure campaign's unlisted wells; reference 17, 32; spectated "
            "1-16, 20; listed in the roles section: 20") in plan.describe()
    twice = _plan(pre_board, tmp_path, chemistry,
                  roles_section("gating = [20]\nspectated = [20]"), with_run=None,
                  route=ROUTE_CHAIN)
    assert any("more than one roles group" in r for r in twice.refusals), twice.refusals


def test_plan_read_roles_refused_and_roles_line(board, tmp_path, chemistry):
    b = board
    run_a = _register_a(b, load_sheet(batch2_sheet(b, tmp_path / "ok.toml")), chemistry)
    bad = load_sheet(batch2_sheet(b, tmp_path / "bad.toml", reread_section([b["read1"]])
                                  + roles_section("spectated = [40]")))
    good = load_sheet(batch2_sheet(b, tmp_path / "good.toml", reread_section([b["read1"]])
                                   + roles_section("gating = [5]")))
    with DataStore(b["project"]) as store:
        refused = core.plan_read(bad, store, run_a)
        planned = core.plan_read(good, store, run_a)
    assert any("lists well(s) [40] that are not part of this read" in r
               for r in refused.refusals), refused.refusals
    assert planned.ok, planned.refusals
    assert core.roles_line(good, planned) == (
        "ROLES: gating 5, 18-31; reference 17, 32; spectated 1-4, 6-16; listed in the roles "
        "section: 5")
    assert core.roles_line(good, refused) is None


def test_run_read_roles_passed_from_sheet(board, tmp_path, monkeypatch):
    seen: list[dict] = []

    async def _fake(*_a, **kw):
        seen.append(kw)

    monkeypatch.setattr(adopt, "run_adoption", _fake)
    for section in (roles_section("spectated = [20]\nallow_no_gating = true\n"
                                  "spectate_every = 2"),
                    reread_section([board["read1"]]), None):
        sheet = load_sheet(batch2_sheet(board, tmp_path / "s.toml", section))
        asyncio.run(core.run_read(sheet, None, manager=None, data_store=None))
    assert (seen[0]["roles"], seen[0]["allow_no_gating"], seen[0]["spectate_every"]) == (
        {"spectated": [20]}, True, 2)
    assert "roles" not in seen[1] and seen[1]["spectate_every"] == 0
    assert not {"roles", "allow_no_gating", "spectate_every"} & set(seen[2])


def test_batch2_shape_mock_reread_well_declared_gating_holds_settle(
        board, tmp_path, chemistry, fake_settle, capsys):
    """A re-read well listed under gating is measured every round and judged."""
    b = board
    sheet = batch2_sheet(b, tmp_path / "s.toml",
                         reread_section([b["read1"]]) + roles_section("gating = [5]"))
    rc = cli.main(["measure", str(sheet), "--project", str(b["project"]), *RIG,
                   "--with-run", b["campaign2"]])
    assert rc == cli.EXIT_OK, capsys.readouterr().out[-3000:]
    run = _run_b(b["project"], {b["read1"], b["aborted_read"]})
    n = run.settle["n_rounds"]
    rounds = _settle_rounds(run.rows)
    assert rounds[5] == list(range(n))
    assert all(rounds[ch] == [0] for ch in BATCH1 if ch != 5)
    verdict = next(e for e in run.events if e["type"] == "settle_verdict")
    assert 5 in verdict["participating"]
    assert run.settle["excluded"].get("5") != "spectated"
    assert run.record["settle_roles"]["gating"] == [5, *RIG2]
    assert run.record["settle_roles"]["listed"] == [5]
    assert sorted(m["channel"] for m in run.rows if m.get("certification")) == BOARD_ALL


def test_plain_read_fresh_well_declared_spectated_measured_twice_only(
        tmp_path, chemistry, campaign_base, fake_settle, capsys):
    """No re-read: a fresh hand well (13) of the batch-1-shaped read, spectated at the
    default cadence, is measured in settle round 0 and at the production read only."""
    base, run, _spec = campaign_base
    project = Path(shutil.copytree(base, tmp_path / "proj"))
    text = multi.cure_sheet_text().replace(
        "[solutions.P]", roles_section("spectated = [13]") + "\n[solutions.P]", 1)
    sheet = write_sheet(tmp_path / "s.toml", text)
    rc = cli.main(["measure", str(sheet), "--project", str(project), *RIG, "--with-run", run])
    assert rc == cli.EXIT_OK, capsys.readouterr().out[-3000:]
    b = _run_b(project, set())
    n = b.settle["n_rounds"]
    rounds = _settle_rounds(b.rows)
    assert n >= 2 and rounds[13] == [0]
    assert all(rounds[ch] == list(range(n)) for ch in multi.ALL_CHANNELS if ch != 13)
    production = [m["channel"] for m in b.rows if m.get("certification")]
    assert production.count(13) == 1 and sorted(production) == multi.ALL_CHANNELS
    assert b.record["settle_roles"]["spectated"] == [13]
    assert b.record["settle_spectated"] == {"channels": [13], "every": 0}
