"""F10 J2/J4/Q4/G3/G4: the RE-to-CE jumper question on the three launch routes.

Spec: ``docs/SubAgent docs/launch_jumper_question_spec.md`` §2-§5. Every run is on
the mock rig against a ``tmp_path`` store; no prompt reaches a real terminal and no
dialog is entered. The core (resolve, record, the Final Check section, the threaded
label) is pinned in ``tests/test_launch_jumper.py``; this file pins the callers.
"""

from __future__ import annotations

import json

import pytest

from softae.core import autonomous_wiring as wiring
from softae.core import campaign_adopt as adopt_core
from softae.core import launch_jumper as lj
from softae.core.campaign_handcast_plan import HANDCAST_MODE
from softae.core.data_store import DataStore
from softae.core.final_check import RE_SECTION_TITLE
from softae.core.launch_temperature import PIN_EVENT
from softae.drivers.mock_temp_controller import MockTempController
from softae.tools import campaign as cli
from softae.tools import campaign_adopt as adopt_cli
from softae.tools import campaign_handcast as handcast_cli
from tests.support.handcast_fixtures import (
    PLAIN_WELLS,
    make_board,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)
from tests.test_campaign_adopt import SPEC as ADOPT_SPEC
from tests.test_campaign_adopt import make_interrupted_run
from tests.test_launch_jumper import _rows_by_kind
from tests.test_launch_temperature_cli import CAMPAIGN, _real_checkpoint

_UNKNOWN = "RE-to-CE jumper state unknown"


class _Tty:
    def isatty(self):
        return True


# ── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def session(monkeypatch, capsys):
    """A terminal whose prompts are answered by kind; the transcript in order.

    ``log`` interleaves ``("out", printed since the last prompt)``, ``("ask", kind)``
    and ``("prompt", text)``. A reply that is a list is popped one per prompt (for
    the re-ask). The Final Check confirmation is replaced by a recorder that keeps
    the page it was judged on (``("page", fc)``) and declines, so nothing connects.
    """
    log: list[tuple[str, object]] = []
    replies: dict[str, object] = {"head": "y", "jumper": "n", "temp": "",
                                  "confirm": "n", "stock": "y"}

    def _kind(prompt: str) -> str:
        for needle, kind in (("dispenser head", "head"), (lj.QUESTION, "jumper"),
                             ("Measurement temperature", "temp"), ("Start anyway", "stock")):
            if needle in prompt:
                return kind
        return "confirm"

    def _input(prompt=""):
        kind = _kind(prompt)
        log.extend([("out", capsys.readouterr().out), ("ask", kind), ("prompt", prompt)])
        reply = replies[kind]
        return reply.pop(0) if isinstance(reply, list) else reply

    def _final(fc, *, assume_yes, ask=None):
        log.extend([("out", capsys.readouterr().out), ("ask", "final"), ("page", fc)])
        return False

    monkeypatch.setattr("sys.stdin", _Tty())
    monkeypatch.setattr("builtins.input", _input)
    monkeypatch.setattr("softae.core.final_check.confirm_final_check", _final)
    return log, replies


def _asks(log):
    return [v for k, v in log if k == "ask" and v != "stock"]


def _prompts(log, kind):
    return [p for (k, v), (_k2, p) in zip(log, log[1:]) if k == "ask" and v == kind]


def _out_between(log, first, then):
    """Everything printed after the first *first* prompt and before the first *then*."""
    text, inside = "", False
    for k, v in log:
        if k == "ask" and v == first:
            inside = True
        elif k == "ask" and v == then:
            return text
        elif k == "out" and inside:
            text += v
    raise AssertionError(f"never asked {first} then {then}: {_asks(log)}")


def _stop(*_a, **_k):
    raise RuntimeError("stopped before the rig")


def _page(log):
    return next(v for k, v in log if k == "page")


def _section(fc):
    return next(s for s in fc.sections if s.title == RE_SECTION_TITLE)


@pytest.fixture
def connects(monkeypatch):
    """Every manager the tools create is the mock; each ``connect_all`` is recorded."""
    from softae.drivers import factory
    from softae.drivers.mock_factory import create_mock_manager

    seen: list[bool] = []

    def _make(mock=False):
        manager = create_mock_manager(config={})
        real = manager.connect_all

        async def _spy(*a, **k):
            seen.append(True)
            return await real(*a, **k)

        manager.connect_all = _spy
        return manager

    monkeypatch.setattr(factory, "create_manager", _make)
    return seen


@pytest.fixture
def no_terminal(monkeypatch):
    monkeypatch.setattr("sys.stdin", None)


@pytest.fixture
def campaign_spec(tmp_path):
    path = tmp_path / "jumper_cli.toml"
    path.write_text(CAMPAIGN, encoding="utf-8")
    return path


@pytest.fixture
def settle_spec(tmp_path):
    """A campaign that settles and takes a production read, as a file the CLI loads."""
    from softae.core.campaign_spec_io import write_campaign_spec_toml

    spec = wiring.CampaignSpec(
        name="jumper_cli_settle", channels=(21, 22), pcb_name="SoftAE_EIS_4Stripe",
        parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
        vol_params=("vol_p0",), pump_ids=(0,), time_scale=0.0, budget=1,
        equilibration_method="settle", round_period_s=0.01, min_hold_s=0.0,
        max_hold_s=0.05, settle_min_channels=1, rh_stability_pct=None)
    return write_campaign_spec_toml(spec, tmp_path / "jumper_cli_settle.toml")


@pytest.fixture
def adopt_spec_path(tmp_path):
    path = tmp_path / "adopt_test.toml"
    path.write_text(ADOPT_SPEC, encoding="utf-8")
    return path


@pytest.fixture
def adopt_dead_run(tmp_path, adopt_spec_path):
    from softae.core.campaign_spec_io import load_campaign_spec

    project = tmp_path / "proj"
    with DataStore(project) as store:
        dead = make_interrupted_run(store, load_campaign_spec(adopt_spec_path))
    return project, dead


@pytest.fixture
def adopt_ready(monkeypatch, fake_clock):
    monkeypatch.setattr(adopt_core, "resolve_direction", lambda _spec: ("maximize", "sigma"))
    monkeypatch.setattr(adopt_core, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))


@pytest.fixture
def hc_project(tmp_path, monkeypatch):
    use_handcast_chemistry(monkeypatch, tmp_path / "chem")
    path = tmp_path / "hc_proj"
    with DataStore(path) as store:
        make_board(store)
    return path


@pytest.fixture
def sheet(tmp_path):
    return write_sheet(tmp_path / "s.toml", sheet_text(wells=PLAIN_WELLS))


def _events(project, run_id):
    with DataStore(project) as store:
        path = store.run_dir(run_id) / "events.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _declared(events):
    return [e for e in events if e["type"] == lj.DECLARED_EVENT]


def _runs(project):
    with DataStore(project) as store:
        rows = store.query_runs()
    out: dict[str, list[dict]] = {}
    for row in rows:
        out.setdefault(row["workflow_mode"], []).append(row)
    return out


# ── order: head, then jumper, then the confirmation ──────────────────────────

def test_campaign_run_terminal_order_head_jumper_then_confirmation(
        tmp_path, campaign_spec, session, connects):
    log, _replies = session
    rc = cli.main(["run", str(campaign_spec), "--mock", "--project", str(tmp_path / "p")])
    assert rc == cli.EXIT_DECLINED and connects == []
    assert _asks(log) == ["head", "jumper", "temp", "final"]
    assert _prompts(log, "jumper") == [f"{lj.QUESTION} [y/n] "]          # G3: no default
    assert dict(_section(_page(log)).rows)["declared at launch"] == \
        lj.describe_label(lj.RE_UNTIED)


def test_adopt_run_terminal_order_head_jumper_then_confirmation(
        adopt_spec_path, adopt_dead_run, session, connects):
    log, replies = session
    replies["jumper"] = "y"
    project, dead = adopt_dead_run
    rc = adopt_cli.main(["run", str(adopt_spec_path), "--project", str(project),
                         "--run", dead])
    assert rc == adopt_cli.EXIT_DECLINED and connects == []
    assert _asks(log) == ["temp", "head", "jumper", "confirm"]
    assert "RE jumper: RE tied to CE" in _out_between(log, "jumper", "confirm")


def test_handcast_measure_terminal_section_printed_before_confirmation_g4(
        hc_project, sheet, session, connects):
    log, replies = session
    replies["jumper"] = "y"
    rc = handcast_cli.main(["measure", str(sheet), "--project", str(hc_project), "--mock"])
    assert rc == handcast_cli.EXIT_DECLINED and connects == []
    assert _asks(log) == ["temp", "head", "jumper", "final"]
    added = _out_between(log, "jumper", "final")
    assert f"FINAL CHECK, added: {RE_SECTION_TITLE}" in added
    assert lj.describe_label(lj.RE_TIED) in added
    # The confirmation is judged on the page that carries the section.
    page = _page(log)
    assert [s.title for s in page.sections][-1] == RE_SECTION_TITLE
    assert dict(_section(page).rows)["declared at launch"] == lj.describe_label(lj.RE_TIED)
    # Q3's tied-on-a-cast WARN is the campaign's: a hand cast was not cast on the rig.
    assert not any("casts" in f.text for f in _section(page).findings)
    assert _runs(hc_project) == {}


# ── the terminal: no default, re-ask, --yes ──────────────────────────────────

def test_campaign_run_terminal_empty_answer_reasks_then_takes_answer(
        tmp_path, campaign_spec, session):
    log, replies = session
    replies["jumper"] = ["", "y"]
    cli.main(["run", str(campaign_spec), "--mock", "--project", str(tmp_path / "p")])
    assert _prompts(log, "jumper") == [f"{lj.QUESTION} [y/n] "] * 2
    assert dict(_section(_page(log)).rows)["declared at launch"] == \
        lj.describe_label(lj.RE_TIED)


@pytest.mark.parametrize("route", ["campaign", "adopt", "handcast"])
def test_launch_yes_at_terminal_still_asks_jumper(
        tmp_path, route, campaign_spec, adopt_spec_path, adopt_dead_run, hc_project,
        sheet, session, connects, monkeypatch):
    """Q5: ``--yes`` answers the confirmations, never the jumper (flag = default)."""
    log, replies = session
    replies["jumper"] = "y"
    if route == "campaign":
        cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up", "--re-untied",
                  "--project", str(tmp_path / "p")])
    elif route == "adopt":
        # --yes approves adopt's own confirmation, so stop at the first step after it.
        monkeypatch.setattr(adopt_cli, "_unfinished_runs", _stop)
        project, dead = adopt_dead_run
        adopt_cli.main(["run", str(adopt_spec_path), "--project", str(project), "--run",
                        dead, "--yes", "--re-untied"])
    else:
        handcast_cli.main(["measure", str(sheet), "--project", str(hc_project), "--mock",
                           "--yes", "--head-up", "--re-untied"])
    assert _prompts(log, "jumper") == [f"{lj.QUESTION} ({lj.FLAG_UNTIED} given) [y/N] "]


# ── no terminal: the flag, or exit 3 before anything ────────────────────────

@pytest.mark.parametrize("route", ["campaign", "handcast"])
def test_launch_no_terminal_no_flag_exit_3_nothing_connected_no_run_row(
        tmp_path, route, campaign_spec, hc_project, sheet, no_terminal, connects, capsys):
    if route == "campaign":
        project = tmp_path / "p"
        rc = cli.main(["run", str(campaign_spec), "--mock", "--yes", "--head-up",
                       "--project", str(project)])
    else:
        project = hc_project
        rc = handcast_cli.main(["measure", str(sheet), "--project", str(project), "--mock",
                                "--yes", "--head-up"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_DECLINED
    assert [line for line in out.splitlines() if _UNKNOWN in line] == [
        f"{_UNKNOWN}: pass {lj.FLAG_TIED} or {lj.FLAG_UNTIED} (it is recorded on every "
        "spectrum, so it must not be guessed)."]
    assert connects == [] and _runs(project) == {}
    assert not list(project.rglob("events.jsonl"))


def test_adopt_mock_no_flag_not_asked_untied_under_mock_source(
        adopt_spec_path, adopt_dead_run, no_terminal, monkeypatch, capsys):
    """Adopt's ``--mock`` asks neither head nor jumper (the previous lane's table)."""
    monkeypatch.setattr(adopt_cli, "_unfinished_runs", lambda *_a: pytest.fail("ran"))
    project, dead = adopt_dead_run
    rc = adopt_cli.main(["run", str(adopt_spec_path), "--project", str(project), "--run",
                         dead, "--mock"])
    assert rc == adopt_cli.EXIT_DECLINED                    # no --yes: the confirmation
    assert f"RE jumper: {lj.describe_label(lj.RE_UNTIED)} [{adopt_cli.MOCK_NOT_ASKED}]" in \
        capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["softae-campaign", "run", "s.toml", "--project", "p"],
    ["softae-campaign", "resume", "s.toml", "--project", "p"],
    ["adopt", "run", "s.toml", "--project", "p", "--run", "r"],
    ["handcast", "measure", "s.toml", "--project", "p"],
    ["handcast", "read", "s.toml", "--project", "p", "--run", "r"],
])
def test_launch_both_jumper_flags_refused_by_argparse(argv, capsys):
    parser = {"softae-campaign": cli, "adopt": adopt_cli, "handcast": handcast_cli}[argv[0]]
    with pytest.raises(SystemExit) as exc:
        parser.build_parser().parse_args(argv[1:] + [lj.FLAG_TIED, lj.FLAG_UNTIED])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["check", "s.toml"], ["control", "pause"]])
def test_campaign_verbs_without_rig_rows_take_no_jumper_flag(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(argv + [lj.FLAG_TIED])
    assert exc.value.code == 2
    assert f"unrecognized arguments: {lj.FLAG_TIED}" in capsys.readouterr().err


# ── rows and the event, through each CLI on the mock rig ─────────────────────

@pytest.mark.parametrize("flag, stored", [(lj.FLAG_TIED, lj.RE_TIED),
                                          (lj.FLAG_UNTIED, lj.RE_UNTIED)])
def test_campaign_run_flag_no_terminal_rows_and_event_carry_label(
        tmp_path, settle_spec, flag, stored, no_terminal, capsys):
    project = tmp_path / "p"
    rc = cli.main(["run", str(settle_spec), "--mock", "--yes", "--head-up", flag,
                   "--project", str(project)])
    assert rc == cli.EXIT_OK, capsys.readouterr().out
    run_id = _runs(project)["autonomous"][0]["run_id"]
    with DataStore(project) as store:
        kinds = _rows_by_kind(store, run_id)
    assert kinds["settle"] and kinds["production"] and kinds["trial"]
    assert {label for labels in kinds.values() for label in labels} == {stored}
    # J4: one declaration, directly after the head registration (and the pin,
    # when the spec has a measurement temperature to pin; this one has none).
    events = _events(project, run_id)
    types = [e["type"] for e in events]
    head, declared_at = types.index(cli.HEAD_REGISTERED), types.index(lj.DECLARED_EVENT)
    assert head < declared_at and set(types[head + 1:declared_at]) <= {PIN_EVENT}
    (declared,) = _declared(events)
    assert (declared["re_connection"], declared["source"]) == (stored, flag)
    assert "previous_re_connection" not in declared


@pytest.mark.parametrize("flag, stored", [(lj.FLAG_TIED, lj.RE_TIED),
                                          (lj.FLAG_UNTIED, lj.RE_UNTIED)])
def test_adopt_run_flag_rows_and_event_carry_label(
        adopt_spec_path, adopt_dead_run, adopt_ready, flag, stored, no_terminal, capsys):
    project, dead = adopt_dead_run
    rc = adopt_cli.main(["run", str(adopt_spec_path), "--project", str(project), "--run",
                         dead, "--mock", "--yes", flag])
    assert rc == adopt_cli.EXIT_OK, capsys.readouterr().out
    run_id = _runs(project)[adopt_core.ADOPT_MODE][0]["run_id"]
    with DataStore(project) as store:
        kinds = _rows_by_kind(store, run_id)
    assert kinds["settle"] and kinds["production"]
    assert {label for labels in kinds.values() for label in labels} == {stored}
    (declared,) = _declared(_events(project, run_id))
    assert (declared["re_connection"], declared["source"]) == (stored, flag)


@pytest.mark.parametrize("flag, stored", [(lj.FLAG_TIED, lj.RE_TIED),
                                          (lj.FLAG_UNTIED, lj.RE_UNTIED)])
def test_handcast_measure_flag_rows_and_both_runs_declare(
        hc_project, sheet, fake_clock, monkeypatch, flag, stored, no_terminal, capsys):
    monkeypatch.setattr(adopt_core, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    rc = handcast_cli.main(["measure", str(sheet), "--project", str(hc_project), "--mock",
                            "--yes", "--head-up", flag])
    assert rc == handcast_cli.EXIT_OK, capsys.readouterr().out
    runs = _runs(hc_project)
    run_a = runs[HANDCAST_MODE][0]["run_id"]
    run_b = runs[adopt_core.ADOPT_MODE][0]["run_id"]
    with DataStore(hc_project) as store:
        kinds = _rows_by_kind(store, run_b)
    assert kinds["settle"] and kinds["production"]
    assert {label for labels in kinds.values() for label in labels} == {stored}
    for run_id in (run_a, run_b):
        (declared,) = _declared(_events(hc_project, run_id))
        assert declared["re_connection"] == stored


# ── Q4: the earlier run's answer is shown and recorded, never the default ───

_EARLIER = "20261214T000000Z_prev"


def test_campaign_resume_different_answer_prints_note_records_both(
        tmp_path, campaign_spec, no_terminal, capsys):
    project = tmp_path / "proj"
    _real_checkpoint(project, campaign_spec, ran_at=25.0, pinned=None)
    with DataStore(project) as store:
        lj.record(store.run_dir(_EARLIER), lj.JumperAnswer(True, lj.SOURCE_PROMPT))
    rc = cli.main(["resume", str(campaign_spec), "--mock", "--yes", "--head-up",
                   lj.FLAG_UNTIED, "--project", str(project)])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK, out
    assert (f"note: the earlier run declared {lj.describe_label(lj.RE_TIED)}; this launch "
            f"declares {lj.describe_label(lj.RE_UNTIED)} (both recorded)") in out
    resumed = [r["run_id"] for r in _runs(project)["autonomous"] if r["run_id"] != _EARLIER]
    (declared,) = _declared(_events(project, resumed[0]))
    assert (declared["re_connection"], declared["previous_re_connection"],
            declared["changed"]) == (lj.RE_UNTIED, lj.RE_TIED, True)


def test_campaign_resume_terminal_earlier_answer_is_not_the_default(
        tmp_path, campaign_spec, session):
    log, replies = session
    replies["jumper"] = ["", "n"]
    project = tmp_path / "proj"
    _real_checkpoint(project, campaign_spec, ran_at=25.0, pinned=None)
    with DataStore(project) as store:
        lj.record(store.run_dir(_EARLIER), lj.JumperAnswer(True, lj.SOURCE_PROMPT))
    cli.main(["resume", str(campaign_spec), "--mock", "--project", str(project)])
    # An empty answer re-asks: the earlier "tied" did not become the default.
    assert _prompts(log, "jumper") == [f"{lj.QUESTION} [y/n] "] * 2
    assert "note: the earlier run declared" in _out_between(log, "jumper", "temp")


def test_adopt_previous_from_interrupted_run_note_printed(
        adopt_spec_path, adopt_dead_run, no_terminal, monkeypatch, capsys):
    project, dead = adopt_dead_run
    with DataStore(project) as store:
        lj.record(store.run_dir(dead), lj.JumperAnswer(True, lj.SOURCE_PROMPT))
    adopt_cli.main(["run", str(adopt_spec_path), "--project", str(project), "--run", dead,
                    "--mock", lj.FLAG_UNTIED])                 # declines at the confirmation
    assert "note: the earlier run declared RE tied to CE" in capsys.readouterr().out


def test_handcast_read_previous_from_run_a_note_printed(
        hc_project, sheet, fake_clock, monkeypatch, no_terminal, capsys):
    """Run A is made by a measure whose read cannot reach conditions; it declared
    tied. ``read`` then shows that, and the untied flag is what is declared."""
    monkeypatch.setattr(adopt_core, "settle_clock", lambda: (fake_clock.sleep, fake_clock.now))
    original = MockTempController.connect

    async def _stuck(self):
        await original(self)
        self.never_arrives = True

    monkeypatch.setattr(MockTempController, "connect", _stuck)
    assert handcast_cli.main(["measure", str(sheet), "--project", str(hc_project), "--mock",
                              "--yes", "--head-up", lj.FLAG_TIED]) == handcast_cli.EXIT_FAILED
    run_a = _runs(hc_project)[HANDCAST_MODE][0]["run_id"]
    assert lj.declared_label(_runs_dir(hc_project, run_a)) == lj.RE_TIED
    capsys.readouterr()
    monkeypatch.setattr("softae.core.final_check.confirm_final_check",
                        lambda *_a, **_k: False)
    rc = handcast_cli.main(["read", str(sheet), "--project", str(hc_project), "--run", run_a,
                            "--mock", "--head-up", lj.FLAG_UNTIED])
    assert rc == handcast_cli.EXIT_DECLINED
    assert "note: the earlier run declared RE tied to CE" in capsys.readouterr().out


def _runs_dir(project, run_id):
    with DataStore(project) as store:
        return store.run_dir(run_id)


# ── G1: the GUI's dialog ─────────────────────────────────────────────────────

def test_launch_jumper_question_nothing_preselected_ok_disabled(qapp):
    from softae.gui.widgets.jumper_question import LaunchJumperQuestion

    dialog = LaunchJumperQuestion()
    try:
        assert dialog.answer() is None and not dialog._ok.isEnabled()
        dialog._tied.setChecked(True)
        assert dialog.answer() is True and dialog._ok.isEnabled()
        dialog._untied.setChecked(True)
        assert dialog.answer() is False
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("pick, accepted, expected", [
    ("_tied", True, True), ("_untied", True, False), ("_tied", False, None)])
def test_ask_launch_jumper_accept_returns_answer_cancel_returns_none(
        qapp, monkeypatch, pick, accepted, expected):
    from softae.gui.widgets import jumper_question as jq

    def _exec(self):
        getattr(self, pick).setChecked(True)
        return 1 if accepted else 0

    monkeypatch.setattr(jq.LaunchJumperQuestion, "exec", _exec)
    assert jq.ask_launch_jumper(None) is expected


def _drive_open_jumper_dialog(how: str, done: list[str]):
    """Find the open :class:`LaunchJumperQuestion` from inside its own ``exec`` loop
    and act on it as an operator would; a 5 s watchdog rejects it so a missed
    dialog fails the test instead of hanging the run."""
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialogButtonBox

    from softae.gui.widgets.jumper_question import LaunchJumperQuestion

    def _open():
        return next((w for w in QApplication.topLevelWidgets()
                     if isinstance(w, LaunchJumperQuestion) and w.isVisible()), None)

    def _act(tries: int = 0) -> None:
        dialog = _open()
        if dialog is None:
            if tries < 100:
                QTimer.singleShot(10, lambda: _act(tries + 1))
            return
        done.append(how)
        if how == "cancel button":
            dialog.findChild(QDialogButtonBox).button(
                QDialogButtonBox.StandardButton.Cancel).click()
        elif how == "escape":
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        elif how == "close":
            dialog.close()
        elif how == "reject":
            dialog.reject()
        else:                                # "untied, ok": the positive control
            dialog._untied.setChecked(True)
            dialog._ok.click()

    def _watchdog() -> None:
        dialog = _open()
        if dialog is not None:
            done.append("watchdog")
            dialog.reject()

    QTimer.singleShot(0, _act)
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(_watchdog)
    watchdog.start(5000)
    return watchdog


@pytest.mark.parametrize("how, expected", [
    ("cancel button", None), ("escape", None), ("close", None), ("reject", None),
    ("untied, ok", False)])
def test_ask_launch_jumper_real_dialog_every_exit_but_ok_returns_none(qapp, how, expected):
    """The real ``exec``: every way out but an answer and OK is ``None`` (no launch)."""
    from softae.gui.widgets.jumper_question import ask_launch_jumper

    done: list[str] = []
    watchdog = _drive_open_jumper_dialog(how, done)
    try:
        answer = ask_launch_jumper(None)
    finally:
        watchdog.stop()
    assert answer is expected
    assert done == [how]
