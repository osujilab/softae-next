"""F10: the RE-to-CE jumper answer — resolved, recorded, stored, analysed, checked.

Spec: ``docs/SubAgent docs/launch_jumper_question_spec.md`` (RULED 2026-12-15).
Covers J1 (``core/launch_jumper.py``), J3 (the label reaching every sample row and
every analysis on the campaign and adopt paths), J4's record helpers and J5 (Final
Check). Every store is a temp store; every rig is the mock.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from softae.core import autonomous_wiring as wiring
from softae.core import launch_jumper as lj
from softae.core.data_store import DataStore
from softae.core.final_check import (
    OK,
    RE_SECTION_TITLE,
    WARN,
    build_final_check,
    re_connection_section,
    render_final_check,
)
from softae.drivers.mock_factory import create_mock_manager
from tests.eis_synthetic import as_eis_result, log_frequencies, reference_spectrum


def _replies(*answers, log=None):
    """A scripted terminal: each prompt pops the next answer; EOF when they run out."""
    queue = list(answers)

    def _ask(prompt):
        if log is not None:
            log.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)
    return _ask


def _never(_prompt):
    raise AssertionError("asked the jumper question")


# ── J1: resolve ──────────────────────────────────────────────────────────────

def test_resolve_no_terminal_no_flag_declines():
    with pytest.raises(lj.LaunchJumperDeclined, match="--re-tied or --re-untied"):
        lj.resolve(None, tty=False, ask_fn=_never, out=lambda _s: None)


@pytest.mark.parametrize("flag, tied", [(lj.FLAG_TIED, True), (lj.FLAG_UNTIED, False)])
def test_resolve_flag_without_terminal_taken_nothing_asked(flag, tied):
    answer = lj.resolve(flag, tty=False, ask_fn=_never, out=lambda _s: None)
    assert (answer.tied, answer.source) == (tied, flag)
    assert answer.label == (lj.RE_TIED if tied else lj.RE_UNTIED)


def test_resolve_terminal_empty_answer_reasks_then_takes_answer():
    prompts: list[str] = []
    answer = lj.resolve(None, tty=True, ask_fn=_replies("", "y", log=prompts),
                        out=lambda _s: None)
    assert answer.tied is True and answer.source == lj.SOURCE_PROMPT
    assert len(prompts) == 2 and all(lj.QUESTION in p for p in prompts)
    assert all("[y/n]" in p for p in prompts)          # no default offered


def test_resolve_terminal_only_empty_answers_declines_never_no():
    """An empty answer is not an answer: five of them decline, never 'untied'."""
    with pytest.raises(lj.LaunchJumperDeclined, match="unanswered"):
        lj.resolve(None, tty=True, ask_fn=_replies(*[""] * lj.MAX_ATTEMPTS),
                   out=lambda _s: None)


def test_resolve_terminal_junk_exhausts_attempts_declines():
    with pytest.raises(lj.LaunchJumperDeclined):
        lj.resolve(None, tty=True, ask_fn=_replies(*["maybe"] * lj.MAX_ATTEMPTS),
                   out=lambda _s: None)


def test_resolve_terminal_eof_declines():
    with pytest.raises(lj.LaunchJumperDeclined, match="no answer"):
        lj.resolve(None, tty=True, ask_fn=_replies(), out=lambda _s: None)


@pytest.mark.parametrize("reply, tied, verb", [("", True, "confirmed"),
                                               ("y", True, "confirmed"),
                                               ("n", False, "overrode")])
def test_resolve_terminal_with_flag_flag_is_default_head_convention(reply, tied, verb):
    prompts: list[str] = []
    answer = lj.resolve(lj.FLAG_TIED, tty=True, ask_fn=_replies(reply, log=prompts),
                        out=lambda _s: None)
    assert answer.tied is tied
    assert answer.source == f"prompt ({verb} {lj.FLAG_TIED})"
    assert "[Y/n]" in prompts[0] and lj.FLAG_TIED in prompts[0]


def test_resolve_terminal_with_flag_ask_over_flag_false_takes_flag():
    answer = lj.resolve(lj.FLAG_UNTIED, tty=True, ask_over_flag=False, ask_fn=_never,
                        out=lambda _s: None)
    assert answer.tied is False and answer.source == lj.FLAG_UNTIED


def test_resolve_not_asked_untied_under_named_source():
    answer = lj.resolve(None, tty=True, not_asked="mock (not asked)", ask_fn=_never,
                        out=lambda _s: None)
    assert (answer.label, answer.source) == (lj.RE_UNTIED, "mock (not asked)")
    flagged = lj.resolve(lj.FLAG_TIED, tty=True, not_asked="mock (not asked)",
                         ask_fn=_never, out=lambda _s: None)
    assert (flagged.label, flagged.source) == (lj.RE_TIED, lj.FLAG_TIED)


def test_resolve_previous_differs_prints_one_line_event_records_both():
    lines: list[str] = []
    answer = lj.resolve(None, tty=True, previous=lj.RE_TIED, ask_fn=_replies("n"),
                        out=lines.append)
    assert answer.changed
    notes = [s for s in lines if "earlier run declared" in s]
    assert len(notes) == 1 and lj.RE_TIED in notes[0] and lj.RE_UNTIED in notes[0]
    assert answer.event() == {"tied": False, "re_connection": lj.RE_UNTIED,
                              "source": "prompt", "previous_re_connection": lj.RE_TIED,
                              "changed": True}


def test_require_label_accepts_none_and_both_labels_refuses_others():
    for label in (None, lj.RE_TIED, lj.RE_UNTIED):
        lj.require_label(label)
    with pytest.raises(ValueError, match="'connected' is not one of"):
        lj.require_label("connected")


async def test_run_adoption_unknown_label_refused_as_adoption_refused():
    from softae.core import campaign_adopt as adopt

    with pytest.raises(adopt.AdoptionRefused, match="'connected' is not one of"):
        await adopt.run_adoption(None, SimpleNamespace(ok=True, refusals=()),
                                 manager=None, data_store=None, re_connection="connected")


def test_resolve_previous_is_never_the_default():
    """Q4: asked again every time — an empty reply is re-asked, not the earlier answer."""
    answer = lj.resolve(None, tty=True, previous=lj.RE_TIED, ask_fn=_replies("", "y"),
                        out=lambda _s: None)
    assert answer.tied and not answer.changed


# ── J4: record and read back ─────────────────────────────────────────────────

def test_record_appends_declared_event_and_reads_back(tmp_path):
    answer = lj.JumperAnswer(True, lj.FLAG_TIED, previous=lj.RE_UNTIED)
    lj.record(tmp_path, answer)
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[-1])
    assert event["type"] == lj.DECLARED_EVENT == "re_connection_declared"
    assert {k: event[k] for k in ("tied", "re_connection", "source",
                                  "previous_re_connection", "changed")} == {
        "tied": True, "re_connection": lj.RE_TIED, "source": lj.FLAG_TIED,
        "previous_re_connection": lj.RE_UNTIED, "changed": True}
    assert "seq" not in event and "ts" in event
    assert lj.declared_label(tmp_path) == lj.RE_TIED


def test_record_none_writes_nothing_declared_label_absent_is_none(tmp_path):
    lj.record(tmp_path, None)
    assert not (tmp_path / "events.jsonl").exists()
    assert lj.declared_label(tmp_path) is None
    assert lj.declared_label(tmp_path / "missing") is None


# ── the board's last state ───────────────────────────────────────────────────

def _spectrum(channel=1):
    return as_eis_result(*reference_spectrum(), channel=channel)


def _sample_row(store, board, label, channel=1):
    run = store.start_run("jumper_test", mode="autonomous")
    uuid = wiring.mint_sample_uuid()
    store.record_electrode_cast(board, channel, run_id=run, iteration=0, sample_uuid=uuid)
    return store.record_measurement(run, _spectrum(channel), re_connection=label,
                                    sample_uuid=uuid)


def test_last_on_board_empty_store_none_no_raise(tmp_path):
    with DataStore(tmp_path / "p") as store:
        assert lj.last_on_board(store) is None


class _LockedConn:
    """A connection whose every read fails, as a locked or corrupt database does."""

    def execute(self, *_a, **_k):
        raise sqlite3.OperationalError("database is locked")


def _board_raises():
    raise sqlite3.OperationalError("no such table: boards")


@pytest.mark.parametrize("store, reason", [
    (SimpleNamespace(), "no database connection"),
    (None, "no database connection"),
    (SimpleNamespace(_conn=_LockedConn(), current_board_id=lambda: 3), "database is locked"),
    (SimpleNamespace(_conn=_LockedConn(), current_board_id=_board_raises),
     "no such table: boards"),
], ids=["no-conn", "none", "execute-raises", "current-board-raises"])
def test_last_on_board_unreadable_store_is_unreadable_never_nothing_recorded(store, reason):
    last = lj.last_on_board(store)
    assert isinstance(last, lj.Unreadable) and reason in last.reason
    assert lj.disagrees(lj.RE_UNTIED, last) is False


@pytest.mark.parametrize("store", [
    SimpleNamespace(_conn=_LockedConn(), current_board_id=lambda: 3),
    SimpleNamespace(_conn=_LockedConn(), current_board_id=_board_raises),
], ids=["execute-raises", "current-board-raises"])
def test_re_connection_section_unreadable_store_not_checked_row_no_finding(store):
    section = re_connection_section(lj.RE_UNTIED, store, casts=False)
    recorded = dict(section.rows)["board last recorded"]
    assert recorded.startswith("NOT CHECKED — could not read the store")
    assert "nothing recorded" not in recorded
    assert section.findings == ()


def test_last_on_board_newest_sample_on_current_board(tmp_path):
    with DataStore(tmp_path / "p") as store:
        board = store.advance_board()
        _sample_row(store, board, lj.RE_UNTIED, channel=1)
        newest = _sample_row(store, board, lj.RE_TIED, channel=2)
        last = lj.last_on_board(store)
        assert (last.re_connection, last.measurement_id, last.board_id) == (
            lj.RE_TIED, newest, board)
        other = store.advance_board()
        assert lj.last_on_board(store) is None            # nothing on the fresh board
        assert lj.last_on_board(store, board_id=board).re_connection == lj.RE_TIED
        assert other != board


def _baseline_row(store, board):
    """A board baseline as ``workflows/board_baseline.py`` stores one: role
    ``board_open``, two-electrode, ``tied_to_ce``, derived into ``board_baselines``."""
    from softae.core import board_registry as reg
    from softae.workflows.board_baseline import BOARD_OPEN_ROLE

    run = store.start_run("baseline", mode="board_baseline")
    mid = store.record_measurement(run, _spectrum(3), role=BOARD_OPEN_ROLE,
                                   electrode_mode="two", re_connection=lj.RE_TIED)
    reg.register_board(store._conn, "P1", "SoftAE_EIS_4Stripe")
    reg.assign_label(store, "P1", board)
    with store._conn:
        store._conn.execute(
            "INSERT INTO board_baselines (label, channel, well, measurement_id, "
            "fixture_id, usable, method, created_at) VALUES (?,?,?,?,?,?,?,?)",
            ("P1", 3, 3, mid, "default", 1, "test", "2026-12-15T00:00:00"))
    return mid


def test_last_on_board_baseline_session_counts_labelled_as_baseline(tmp_path):
    """A board baseline (empty wells read with RE tied to CE) is that board's last
    record, and says it is a baseline read."""
    with DataStore(tmp_path / "p") as store:
        board = store.advance_board()
        _sample_row(store, board, lj.RE_UNTIED)
        mid = _baseline_row(store, board)
        last = lj.last_on_board(store)
    assert (last.re_connection, last.measurement_id, last.role) == (
        lj.RE_TIED, mid, "board_open")
    assert last.is_baseline and "board baseline read" in last.describe()


@pytest.mark.parametrize("label, last, expected", [
    (lj.RE_UNTIED, lj.RE_TIED, True), (lj.RE_TIED, lj.RE_UNTIED, True),
    (lj.RE_TIED, lj.RE_TIED, False), (lj.RE_UNTIED, lj.RE_UNTIED, False)])
@pytest.mark.parametrize("role", ["sample", "reference"])
def test_disagrees_tied_untied_sense(label, last, expected, role):
    row = lj.LastRecorded(1, last, 7, "r", role, "t")
    assert not row.is_baseline
    assert lj.disagrees(label, row) is expected
    assert lj.disagrees(label, None) is False
    assert lj.disagrees(None, row) is False


@pytest.mark.parametrize("label", [lj.RE_UNTIED, lj.RE_TIED])
def test_disagrees_baseline_never_disagrees(label):
    row = lj.LastRecorded(1, lj.RE_TIED, 7, "r", "board_open", "t")
    assert row.is_baseline and lj.disagrees(label, row) is False


# ── J5: Final Check ──────────────────────────────────────────────────────────

def _spec(**over):
    base = dict(name="jumper_fc", channels=(21, 22), pcb_name="SoftAE_EIS_4Stripe",
                parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
                vol_params=("vol_p0",), pump_ids=(0,), time_scale=0.0, budget=1)
    base.update(over)
    return wiring.CampaignSpec(**base)


def test_build_final_check_not_declared_renders_nothing_new(tmp_path):
    with DataStore(tmp_path / "p") as store:
        plain = build_final_check(_spec(), data_store=store)
        explicit = build_final_check(_spec(), data_store=store, re_connection=None)
    assert RE_SECTION_TITLE not in [s.title for s in plain.sections]
    assert render_final_check(plain) == render_final_check(explicit)


def test_build_final_check_declared_section_after_environment_empty_store(tmp_path):
    with DataStore(tmp_path / "p") as store:
        fc = build_final_check(_spec(), data_store=store, re_connection=lj.RE_UNTIED)
    titles = [s.title for s in fc.sections]
    assert titles[titles.index("Environment & calibration") + 1] == RE_SECTION_TITLE
    section = fc.sections[titles.index(RE_SECTION_TITLE)]
    assert dict(section.rows)["board last recorded"] == "nothing recorded on this board"
    assert section.findings == ()
    assert "Reference electrode" in render_final_check(fc)


@pytest.mark.parametrize("declared, last", [(lj.RE_UNTIED, lj.RE_TIED),
                                            (lj.RE_TIED, lj.RE_UNTIED)])
def test_re_connection_section_changed_state_warns_never_blocks(tmp_path, declared, last):
    with DataStore(tmp_path / "p") as store:
        _sample_row(store, store.advance_board(), last)
        section = re_connection_section(declared, store, casts=False)
    warns = [f for f in section.findings if f.severity == WARN]
    assert len(warns) == 1 and "last session on board" in warns[0].text
    assert all(f.severity in (OK, WARN) for f in section.findings)


def test_re_connection_section_unchanged_state_no_warning(tmp_path):
    with DataStore(tmp_path / "p") as store:
        _sample_row(store, store.advance_board(), lj.RE_UNTIED)
        section = re_connection_section(lj.RE_UNTIED, store, casts=True)
    assert [f.severity for f in section.findings] == [OK]


def test_re_connection_section_tied_on_casting_campaign_warns_q3(tmp_path):
    with DataStore(tmp_path / "p") as store:
        casting = re_connection_section(lj.RE_TIED, store, casts=True)
        reading = re_connection_section(lj.RE_TIED, store, casts=False)
    assert [f.severity for f in casting.findings] == [WARN]
    assert "casts" in casting.findings[0].text
    assert reading.findings == ()


def test_re_connection_section_no_store_unchecked_row_no_finding():
    section = re_connection_section(lj.RE_UNTIED, None, casts=False)
    assert dict(section.rows)["board last recorded"] == (
        "NOT CHECKED — no project directory supplied")
    assert section.findings == ()


@pytest.mark.parametrize("declared", [lj.RE_UNTIED, lj.RE_TIED])
def test_re_connection_section_last_is_baseline_shown_never_warns(tmp_path, declared):
    """F2: a baseline is read tied by construction, so an untied launch after one
    must not WARN — and neither must a tied one (it is not compared at all)."""
    with DataStore(tmp_path / "p") as store:
        _baseline_row(store, store.advance_board())
        section = re_connection_section(declared, store, casts=False)
    assert "board baseline read" in dict(section.rows)["board last recorded"]
    assert [f.severity for f in section.findings] == [OK]
    assert "not compared" in section.findings[0].text


def test_re_connection_section_sample_after_baseline_disagreeing_still_warns(tmp_path):
    with DataStore(tmp_path / "p") as store:
        board = store.advance_board()
        _baseline_row(store, board)
        _sample_row(store, board, lj.RE_TIED)
        section = re_connection_section(lj.RE_UNTIED, store, casts=False)
    assert [f.severity for f in section.findings] == [WARN]
    assert "last session on board" in section.findings[0].text


# ── J3: the label in the analysis — σ unmoved under the shipped config ───────

def _raw(f, Z):
    return [np.column_stack([f, np.abs(Z), np.degrees(np.angle(Z)), Z.real, -Z.imag])]


def _film_raw():
    from softae.drivers.mock_espico import MOCK_R0_OHM

    return _raw(*reference_spectrum(
        freq=log_frequencies(f_lo=6.475, f_hi=200_000, npts=27), R_series=MOCK_R0_OHM,
        R_bulk=1.0e5, C_par=3.4e-10, Q=1.0e-7, n=0.8, noise_pct=1.0, seed=3))


def _quadrant_raw():
    from tests.eis_synthetic import negative_real_part

    return _raw(*negative_real_part(n_points=12))


#: ``[eis.cell]`` as this test states it, never as shipped: the factor unset, and a
#: three-electrode factor armed — which still must not move σ, because the campaign
#: path never asserts RE contact, the precondition the label could change.
_CELL_CONFIGS = {"factor-unset": {},
                 "factor-armed": {"electrode_configuration": "3-electrode",
                                  "k_config_verified": True, "k_config_factor": 2.0}}


@pytest.mark.parametrize("cell", list(_CELL_CONFIGS), ids=list(_CELL_CONFIGS))
@pytest.mark.parametrize("make_raw", [_film_raw, _quadrant_raw])
def test_sigma_from_eis_raw_re_contact_unasserted_tied_and_untied_same_sigma(
        make_raw, cell, monkeypatch):
    import softae.analysis.eis.geometry as geometry

    real_cell_config = geometry.cell_config
    monkeypatch.setattr(geometry, "cell_config",
                        lambda config=None: real_cell_config(dict(_CELL_CONFIGS[cell])))
    raw = make_raw()
    untied = wiring._sigma_from_eis_raw(raw, channel=3, thickness_um=50.0,
                                        re_connection=lj.RE_UNTIED)
    tied = wiring._sigma_from_eis_raw(raw, channel=3, thickness_um=50.0,
                                      re_connection=lj.RE_TIED)
    assert untied is not None and tied is not None
    assert (tied.kind, tied.reported, tied.lower, tied.admitted) == (
        untied.kind, untied.reported, untied.lower, untied.admitted)
    reports = [wiring._spectrum_report_from_raw(raw, channel=3, thickness_um=50.0,
                                                re_connection=label)
               for label in (lj.RE_UNTIED, lj.RE_TIED)]
    a, b = reports
    assert repr(a.sigma) == repr(b.sigma)          # value, mode, K, k_config_factor …
    assert a.sigma.k_config_factor == b.sigma.k_config_factor
    # Every other report field is identical too, except the gate log's text.
    import dataclasses

    differing = [f.name for f in dataclasses.fields(a)
                 if repr(getattr(a, f.name)) != repr(getattr(b, f.name))]
    assert differing in ([], ["gate_log"])


def _quadrant_detail(report):
    (gate,) = [g for g in report.gate_log if g["gate"] == "quadrant"]
    return gate["detail"]


def test_spectrum_report_quadrant_detail_names_the_declared_label():
    """What the label DOES change: the quadrant gate's text names the state given."""
    raw = _quadrant_raw()
    reports = {label: wiring._spectrum_report_from_raw(
        raw, channel=3, thickness_um=50.0, re_connection=label)
        for label in (lj.RE_UNTIED, lj.RE_TIED)}
    # The report carries the label nowhere structured, so the detail text is the
    # surface; only the label itself is pinned, not the engine's wording around it.
    tied, untied = (_quadrant_detail(reports[k]) for k in (lj.RE_TIED, lj.RE_UNTIED))
    assert lj.RE_TIED in tied and lj.RE_UNTIED not in tied
    assert lj.RE_UNTIED in untied and lj.RE_TIED not in untied
    # Only that text moves: strip the label and the gate logs are identical.
    strip = [[{**g, "detail": g["detail"].replace(label, "<label>")}
              for g in reports[label].gate_log] for label in reports]
    assert strip[0] == strip[1]


def test_spectrum_report_default_is_untied_as_before():
    spy: list[str] = []
    import softae.analysis.eis.engine as engine

    real = engine.analyze_spectrum

    def _spy(*a, **k):
        spy.append(k.get("re_connection"))
        return real(*a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(engine, "analyze_spectrum", _spy)
        wiring._spectrum_report_from_raw(_film_raw(), channel=3, thickness_um=50.0)
    assert spy == [lj.RE_UNTIED]


def test_objective_reads_re_connection_from_step_tags():
    seen: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wiring, "_scalar_from_eis_raw",
                   lambda raw, **k: seen.append(k["re_connection"]) or 1.0)
        tags = {"s": {"channel": "3", "re_connection": lj.RE_TIED},
                "u": {"channel": "4"}}
        wiring.eis_impedance_objective({"s": object(), "u": object()}, {},
                                       step_tags=tags, kind="mean_abs_z")
        wiring.eis_impedance_objective_for_channel({"s": object()}, 3, step_tags=tags,
                                                   kind="mean_abs_z")
        wiring.eis_impedance_objective_for_channel({"measure_eis_ch3": object()}, 3,
                                                   kind="mean_abs_z")
    assert seen == [lj.RE_TIED, lj.RE_UNTIED, lj.RE_TIED, lj.RE_UNTIED]


# ── J3: the label on the workflow steps ──────────────────────────────────────

def test_stamp_re_connection_none_touches_nothing():
    wf = wiring.build_settle_round_workflow(_spec(), [21, 22], 0)
    before = [dict(s.tags) for s in wf.setup], dict(wf.metadata)
    assert wiring._stamp_re_connection(wf, None) is wf
    assert ([dict(s.tags) for s in wf.setup], dict(wf.metadata)) == before
    assert wiring._stamp_re_connection(None, lj.RE_TIED) is None


def test_stamp_re_connection_tags_measurement_steps_and_index():
    wf = wiring._stamp_re_connection(
        wiring.build_settle_round_workflow(_spec(), [21, 22], 0), lj.RE_TIED)
    assert {s.tags["re_connection"] for s in wf.setup} == {lj.RE_TIED}
    index = wf.metadata[wiring._MEASUREMENT_TAGS_KEY]
    assert {t["re_connection"] for t in index.values()} == {lj.RE_TIED}
    assert wiring.step_re_connection(index[wf.setup[0].name]) == lj.RE_TIED
    assert wiring.step_re_connection(None) == lj.RE_UNTIED


def _untagged_warnings(wf, label):
    from structlog.testing import capture_logs

    with capture_logs() as logs:
        wiring._stamp_re_connection(wf, label)
    return [e for e in logs if e["event"] == "re_connection_untagged"]


def test_stamp_re_connection_label_given_every_step_tagged_logs_nothing():
    wf = wiring.build_settle_round_workflow(_spec(), [21, 22], 0)
    assert _untagged_warnings(wf, lj.RE_TIED) == []


def test_stamp_re_connection_label_given_no_index_warns():
    wf = wiring.build_settle_round_workflow(_spec(), [21, 22], 0)
    wf.metadata = {k: v for k, v in wf.metadata.items()
                   if k != wiring._MEASUREMENT_TAGS_KEY}
    (warning,) = _untagged_warnings(wf, lj.RE_TIED)
    assert warning["log_level"] == "warning" and warning["reason"] == "no measurement index"


def test_stamp_re_connection_label_given_indexed_step_missing_warns_naming_it():
    wf = wiring.build_settle_round_workflow(_spec(), [21, 22], 0)
    index = dict(wf.metadata[wiring._MEASUREMENT_TAGS_KEY])
    index["measure_eis_ch99"] = {"channel": "99"}
    wf.metadata = {**wf.metadata, wiring._MEASUREMENT_TAGS_KEY: index}
    (warning,) = _untagged_warnings(wf, lj.RE_TIED)
    assert warning["steps"] == ["measure_eis_ch99"]


def test_stamp_re_connection_no_label_never_warns():
    wf = wiring.build_settle_round_workflow(_spec(), [21, 22], 0)
    wf.metadata = {}
    assert _untagged_warnings(wf, None) == []


def test_production_read_workflow_tagged_only_when_given():
    from softae.core.production_read import build_production_read_workflow

    plain = build_production_read_workflow(_spec(), [21])
    tied = build_production_read_workflow(_spec(), [21], re_connection=lj.RE_TIED)
    assert "re_connection" not in plain.setup[0].tags
    assert tied.setup[0].tags["re_connection"] == lj.RE_TIED


# ── J3 end to end: rows on the campaign route (mock rig, temp store) ─────────

@pytest.fixture
async def connected():
    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


def _settle_spec():
    return _spec(name="jumper_campaign", channels=(21, 22), budget=1,
                 equilibration_method="settle", round_period_s=0.01, min_hold_s=0.0,
                 max_hold_s=0.05, settle_min_channels=1, rh_stability_pct=None)


def _rows_by_kind(store, run_id):
    rows = store.query_measurements(run_id=run_id)
    kinds: dict[str, list[str]] = {"settle": [], "production": [], "trial": []}
    for row in rows:
        path = Path(str(row.get("eis_file_path") or "")).name
        kind = ("settle" if path.startswith(wiring.SETTLE_STEP) else
                "production" if path.startswith("production") else "trial")
        kinds[kind].append(row["re_connection"])
    return kinds


@pytest.mark.parametrize("given, stored", [(lj.RE_TIED, lj.RE_TIED),
                                           (lj.RE_UNTIED, lj.RE_UNTIED),
                                           (None, lj.RE_UNTIED)])
async def test_run_autonomous_campaign_label_on_settle_and_production_rows(
        connected, tmp_path, monkeypatch, given, stored):
    """Yes stores tied_to_ce, no stores bridged_by_sample, and a caller passing
    nothing stores bridged_by_sample exactly as before — on every row kind, and the
    analysis (settle fits and objective) sees the same label as the rows."""
    analysed: list[str] = []
    real = wiring._spectrum_report_from_raw

    def _spy(raw, **kw):
        analysed.append(kw.get("re_connection", "<default>"))
        return real(raw, **kw)

    monkeypatch.setattr(wiring, "_spectrum_report_from_raw", _spy)
    extra = {} if given is None else {"re_connection": given}
    with DataStore(tmp_path / "proj") as store:
        result = await wiring.run_autonomous_campaign(
            _settle_spec(), manager=connected, data_store=store, **extra)
        kinds = _rows_by_kind(store, result.run_id)
    assert kinds["settle"] and kinds["production"] and kinds["trial"]
    assert {label for labels in kinds.values() for label in labels} == {stored}
    assert analysed and set(analysed) == {stored}


async def test_run_autonomous_campaign_unknown_label_refused_before_a_run_row(
        connected, tmp_path):
    with DataStore(tmp_path / "proj") as store:
        with pytest.raises(ValueError, match="re_connection"):
            await wiring.run_autonomous_campaign(
                _settle_spec(), manager=connected, data_store=store,
                re_connection="connected")
        assert store.query_runs() == []


# ── J3 end to end: rows on the adopt route ───────────────────────────────────

@pytest.mark.parametrize("given, stored", [(lj.RE_TIED, lj.RE_TIED), (None, lj.RE_UNTIED)])
async def test_run_adoption_label_on_settle_and_production_rows(
        connected, tmp_path, fake_clock, monkeypatch, given, stored):
    from softae.core import campaign_adopt as adopt
    from softae.core.campaign_spec_io import load_campaign_spec
    from tests.test_campaign_adopt import SPEC, make_interrupted_run

    monkeypatch.setattr(adopt, "resolve_direction", lambda _spec: ("maximize", "sigma"))
    analysed: list[str] = []
    real = wiring._spectrum_report_from_raw
    monkeypatch.setattr(wiring, "_spectrum_report_from_raw", lambda raw, **kw: (
        analysed.append(kw.get("re_connection", "<default>")) or real(raw, **kw)))
    spec_path = tmp_path / "adopt.toml"
    spec_path.write_text(SPEC, encoding="utf-8")
    spec = load_campaign_spec(spec_path)
    extra = {} if given is None else {"re_connection": given}
    with DataStore(tmp_path / "proj") as store:
        plan = adopt.plan_adoption(spec, store, make_interrupted_run(store, spec))
        result = await adopt.run_adoption(spec, plan, manager=connected, data_store=store,
                                          sleep=fake_clock.sleep, now=fake_clock.now,
                                          **extra)
        kinds = _rows_by_kind(store, result.run_id)
    assert kinds["settle"] and kinds["production"]
    assert {label for labels in kinds.values() for label in labels} == {stored}
    assert analysed and set(analysed) == {stored}


async def test_run_read_passes_the_label_to_the_adoption(monkeypatch):
    from softae.core import campaign_handcast as handcast

    seen: dict = {}

    async def _fake(*_a, **kw):
        seen.update(kw)

    monkeypatch.setattr(handcast.adopt, "run_adoption", _fake)
    sheet = SimpleNamespace(spec=None, reference_channels=frozenset())
    await handcast.run_read(sheet, None, manager=None, data_store=None,
                            re_connection=lj.RE_TIED)
    assert seen["re_connection"] == lj.RE_TIED
