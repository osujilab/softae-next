"""The launcher hands the rig over — or refuses to, and says why.

Every test here is about a way the handover can be wrong: launching into a running
sequence, launching while this process still holds the ports, offering a sequence that
does nothing, or reading the lock from a file nobody writes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from softae.analysis.eis.calibration import TWO_TERMINAL_ROLES
from softae.analysis.eis.policy import RE_STATES
from softae.core.run_lock import RunLock
from softae.drivers.mock_factory import create_mock_manager
from softae.gui.widgets import calibration_launcher as cl
from softae.gui.widgets import jumper_question as jq


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _no_box(*a, **_k):
    """A message box no test patched must FAIL the test, not block on a modal."""
    pytest.fail(f"unpatched message box: {a[1:3]!r}")


@pytest.fixture
def dlg(qapp, tmp_path, monkeypatch):
    """A launcher whose coroutine scheduler runs the callback synchronously."""
    # A test that expects a box patches it inside the test; that patch stacks on this
    # guard and restores to it, so a box nobody expected fails rather than blocks.
    for name in ("warning", "question", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, _no_box)
    manager = create_mock_manager(config={})
    scheduled: list = []

    def _schedule(coro, done):
        coro.close()                 # never actually disconnect in a test
        scheduled.append(done)

    with patch.object(cl, "read_run_lock", return_value=None), \
         patch.object(cl, "foreign_run_lock", return_value=None):
        d = cl.CalibrationLauncherDialog(
            manager, str(tmp_path), schedule=_schedule)
    d._scheduled = scheduled
    # The jumper question is modal; the handover tests answer it the only launchable
    # way. TestJumperQuestion drives the real dialog and the other answers.
    d._ask_jumper = lambda role, install: ("two", "tied_to_ce")
    yield d
    d._timer.stop()
    d.close()


def _foreign_lock() -> RunLock:
    return RunLock(pid=os.getpid() + 1, what="commissioning blank_short",
                   started_at="2026-08-07T14:02:00+00:00", host="")


def _own_lock() -> RunLock:
    """This process's own ``gui:desktop`` session claim."""
    return RunLock(pid=os.getpid(), what="gui:desktop",
                   started_at="2026-08-19T09:00:00+00:00", host="")


# ── Scope: the defect that made the busy check invisible ─────────────────────


class TestLockScope:
    def test_the_lock_is_read_at_the_machine_scope_not_the_project_directory(self, dlg):
        """`WorkflowExecutor.run()` acquires at ``~/.softae/rig.lock``.

        Reading a project-scoped path instead would find no file, report "Free" for the
        whole length of a running sequence, and let this dialog launch a second one
        onto the same ports. Passing *any* scope here is the bug.
        """
        with patch.object(cl, "foreign_run_lock", return_value=None) as foreign, \
             patch.object(cl, "read_run_lock", return_value=None) as read:
            dlg._refresh_state()
        foreign.assert_called_once_with()
        read.assert_called_once_with()

    def test_taking_over_breaks_the_lock_at_the_same_scope_it_was_read_from(self, dlg):
        with patch.object(cl, "foreign_run_lock", return_value=_foreign_lock()), \
             patch.object(cl, "break_run_lock", return_value=_foreign_lock()) as brk, \
             patch.object(QMessageBox, "warning",
                          return_value=QMessageBox.StandardButton.Yes):
            dlg._on_break_lock()
        brk.assert_called_once_with()


# ── Refusals ─────────────────────────────────────────────────────────────────


class TestRefusals:
    def test_a_live_lock_disables_launching_rather_than_only_warning_on_click(self, dlg):
        with patch.object(cl, "foreign_run_lock", return_value=_foreign_lock()):
            dlg._refresh_state()
        assert not dlg._btn_launch.isEnabled()
        assert dlg._btn_break.isEnabled()
        assert "commissioning blank_short" in dlg._state_label.text()

    def test_launch_rechecks_the_lock_even_though_the_button_was_enabled(self, dlg):
        """The button reflects a 2 s poll; the check at click time is the real one."""
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("1-8")
        with patch.object(cl, "foreign_run_lock", return_value=_foreign_lock()), \
             patch.object(QMessageBox, "warning") as warn, \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
        assert spawn.call_count == 0
        assert warn.call_count == 1


# ── This process's own claim is not a second owner (rig_session) ─────────────


class TestOwnSessionClaim:
    """``gui:desktop`` is held for the whole connected life of the window.

    Read as "the rig is busy", it disabled this dialog's launch button
    permanently — the defect this class pins. Left standing at spawn time, it
    would have the child refused its own rig lock, so the *other* half is that
    releasing it is mandatory before the spawn.
    """

    def test_refresh_leaves_the_launch_usable_while_this_process_holds_the_rig(
        self, dlg
    ):
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "read_run_lock", return_value=_own_lock()):
            dlg._refresh_state()
        assert dlg._btn_launch.isEnabled()
        assert not dlg._btn_break.isEnabled()
        assert "Busy" not in dlg._state_label.text()
        assert "releases" in dlg._state_label.text()

    def test_launch_proceeds_while_this_process_holds_its_own_claim(self, dlg):
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("1-8")
        released: list = []
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "read_run_lock", return_value=None), \
             patch.object(cl, "release_rig_session",
                          side_effect=lambda *a, **k: released.append(True)), \
             patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(QMessageBox, "information"), \
             patch.object(cl, "spawn_detached", return_value=99) as spawn:
            dlg._on_launch()
        assert released == [True], "the session claim must be handed back"
        assert spawn.call_count == 1

    def test_a_claim_still_standing_after_the_release_refuses_the_spawn(self, dlg):
        """The child's own ``acquire_run_lock`` would refuse it and exit into a log."""
        with patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "read_run_lock", return_value=_own_lock()), \
             patch.object(QMessageBox, "critical") as crit, \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._after_release(True, ["-m", "softae.tools.commission"])
        assert spawn.call_count == 0
        assert crit.call_count == 1

    def test_the_release_coroutine_gives_back_the_claim_even_if_disconnect_raises(
        self, dlg
    ):
        import asyncio

        async def _boom():
            raise RuntimeError("port stuck")

        released: list = []
        with patch.object(dlg._manager, "disconnect_all", side_effect=_boom), \
             patch.object(cl, "release_rig_session",
                          side_effect=lambda *a, **k: released.append(True)):
            with pytest.raises(RuntimeError):
                asyncio.run(dlg._release_rig_for_handover())
        assert released == [True]

    def test_launching_with_instruments_open_schedules_the_releasing_coroutine(
        self, dlg
    ):
        """Not a bare ``disconnect_all()`` — the claim must go with the ports."""
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("1-8")
        coros: list = []
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(dlg._manager, "list_instruments",
                          return_value=[{"name": "stage", "connected": True}]), \
             patch.object(QMessageBox, "question",
                          return_value=QMessageBox.StandardButton.Ok), \
             patch.object(dlg, "_schedule",
                          side_effect=lambda coro, done: coros.append(coro)):
            dlg._on_launch()
        assert len(coros) == 1
        assert coros[0].__qualname__.endswith("_release_rig_for_handover")
        coros[0].close()

    def test_a_sequence_needing_channels_refuses_an_empty_field(self, dlg):
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("")
        with patch.object(QMessageBox, "warning"):
            assert dlg._argv() is None

    def test_a_reference_part_refuses_without_its_marked_value(self, dlg):
        """Marking-versus-measurement disagreement is the check that catches an
        unusable reference; it needs both numbers."""
        dlg._combo.setCurrentText("Commissioning — reference capacitor")
        dlg._channels.setText("1")
        dlg._nominal.setText("")
        with patch.object(QMessageBox, "warning"):
            assert dlg._argv() is None


# ── The handover ─────────────────────────────────────────────────────────────


class TestHandover:
    def test_instruments_are_released_before_the_child_is_spawned(self, dlg):
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("1-8")
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(dlg._manager, "list_instruments",
                          return_value=[{"name": "stage", "connected": True}]), \
             patch.object(QMessageBox, "question",
                          return_value=QMessageBox.StandardButton.Ok), \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
            assert spawn.call_count == 0, "spawn must wait for the release callback"
            assert dlg._scheduled, "a disconnect must have been scheduled"

    def test_a_failed_release_aborts_the_launch_rather_than_racing_the_ports(self, dlg):
        with patch.object(dlg._manager, "list_instruments",
                          return_value=[{"name": "stage", "connected": True}]), \
             patch.object(cl, "read_run_lock", return_value=None), \
             patch.object(QMessageBox, "critical") as crit, \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._after_release(True, ["-m", "softae.tools.commission"])
        assert spawn.call_count == 0, "stage is still connected"
        assert crit.call_count == 1

    def test_a_clean_release_proceeds_to_spawn(self, dlg):
        with patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(cl, "read_run_lock", return_value=None), \
             patch.object(cl, "spawn_detached", return_value=4242) as spawn, \
             patch.object(QMessageBox, "information"):
            dlg._after_release(True, ["-m", "softae.tools.commission"])
        assert spawn.call_count == 1


# ── argv: the dialog and a terminal must run the same command ────────────────


class TestArgv:
    def test_argv_carries_the_project_and_skips_the_cli_prompt(self, dlg, tmp_path):
        dlg._combo.setCurrentText("Commissioning — open blank")
        dlg._channels.setText("1-8")
        argv = dlg._argv()
        assert argv[:4] == ["-m", "softae.tools.commission", "run", "blank_open"]
        assert argv[argv.index("--channels") + 1] == "1-8"
        assert argv[argv.index("--project") + 1] == str(tmp_path)
        assert "--yes" in argv, "the dialog asked the jumper question itself"

    def test_every_sequence_maps_to_a_console_entry_point(self):
        """No GUI-only path that can drift from what a terminal run does."""
        for name, spec in cl.SEQUENCES.items():
            assert spec["argv"][0] == "-m", name
            assert spec["argv"][1].startswith("softae.tools."), name


class TestSequenceCatalogue:
    def test_the_geometry_series_cast_is_absent_while_its_execute_path_is_a_no_op(self):
        """`softae-thickness cast --execute` prints instructions and exits.

        Listed here, it would spawn a detached child, return, and have the dialog
        report "Started as PID nnnn" — an operator could wait at the rig for a cast
        that was never going to happen. An entry that looks like the others and does
        nothing is worse than an absent one.
        """
        assert not any("eometry" in name for name in cl.SEQUENCES)
        assert not any("thickness" in " ".join(s["argv"]) for s in cl.SEQUENCES.values())

    def test_the_lock_claim_this_dialog_rests_on_is_checkable_in_one_place(self):
        assert cl.CHILDREN_ACQUIRE_THE_LOCK is True


# ── Detachment ───────────────────────────────────────────────────────────────


class TestSpawnDetached:
    def test_the_child_is_detached_from_this_processs_session(self, tmp_path):
        """Without this the child joins this console group and dies with the GUI —
        the single behaviour the dialog exists to avoid."""
        log = tmp_path / "run.log"
        with patch.object(cl.subprocess, "Popen") as popen:
            popen.return_value = MagicMock(pid=1234)
            assert cl.spawn_detached(["-m", "x"], log_file=log) == 1234
        kwargs = popen.call_args.kwargs
        if os.name == "nt":
            assert kwargs["creationflags"] == 0x00000008 | 0x00000200
        else:
            assert kwargs["start_new_session"] is True

    def test_output_goes_to_a_file_not_a_pipe(self, tmp_path):
        """A pipe needs a reader for the child's whole life, which reintroduces the
        dependency on the GUI staying open, and a full buffer would block mid-sweep."""
        log = tmp_path / "run.log"
        with patch.object(cl.subprocess, "Popen") as popen:
            popen.return_value = MagicMock(pid=1)
            cl.spawn_detached(["-m", "x"], log_file=log)
        assert popen.call_args.kwargs["stdout"].name == str(log)
        assert popen.call_args.kwargs["stdin"] == cl.subprocess.DEVNULL
        assert "-m x" in log.read_text(encoding="utf-8")

    def test_the_log_directory_is_created_under_the_project(self, tmp_path):
        assert cl._log_dir(tmp_path) == Path(tmp_path) / "logs"
        assert (Path(tmp_path) / "logs").is_dir()


# ── The jumper question (claim a-launcher-jumper-flags, 2026-12-02) ──────────
#
# `_argv` used to append `--yes` to every commissioning run without `--electrode-mode`,
# which `commission._cmd_run` refuses for every two-terminal role -- every role this
# dialog offers. The child exited into its log while the dialog said "Started as PID".

#: role -> sequence name, read from the catalogue rather than retyped.
ROLE_SEQUENCES = {cl._commission_role(s): n for n, s in cl.SEQUENCES.items()
                  if cl._commission_role(s)}
ROLES = sorted(ROLE_SEQUENCES)


def _fill(dlg, role: str) -> None:
    dlg._combo.setCurrentText(ROLE_SEQUENCES[role])
    dlg._channels.setText("1")
    dlg._nominal.setText("1000")


def _no_modal(*_a, **_k):
    """A launch that gets through must FAIL the test, not block on a modal box."""
    pytest.fail("the launch reached the 'Running' box")


def _cli_run_option(dest: str) -> argparse.Action:
    from softae.tools.commission import build_parser

    sub = next(a for a in build_parser()._actions
               if isinstance(a, argparse._SubParsersAction))
    return next(a for a in sub.choices["run"]._actions if a.dest == dest)


class TestJumperFlags:
    def test_catalogue_offers_five_two_terminal_roles(self):
        # The guard the defect tripped governs TWO_TERMINAL_ROLES; every role offered
        # here must be one, or the tests below would not reach it (SUBAGENT_RULES 3.2).
        assert ROLES == sorted(["blank_short", "blank_load", "reference_cap",
                                "reference_r", "blank_open"])
        assert set(ROLES) <= TWO_TERMINAL_ROLES

    @pytest.mark.parametrize("role", ROLES)
    def test_argv_each_role_carries_operator_answers(self, dlg, role):
        # 'connected' is deliberately not the CLI's tied_to_ce default: the flag must be
        # the operator's answer passed through, not a constant that happens to match.
        # Only blank_open draws the R19 warning for it, as only the CLI's does.
        asked: list = []
        dlg._ask_jumper = lambda r, i: asked.append(r) or ("two", "connected")
        _fill(dlg, role)
        with patch.object(QMessageBox, "warning",
                          return_value=QMessageBox.StandardButton.Yes) as warn:
            argv = dlg._argv()
        assert warn.call_count == (role == "blank_open")
        assert asked == [role]
        assert argv[argv.index("--electrode-mode") + 1] == "two"
        assert argv[argv.index("--re-connection") + 1] == "connected"
        assert argv[-1] == "--yes"

    def test_argv_question_cancelled_returns_none(self, dlg):
        dlg._ask_jumper = lambda r, i: None
        _fill(dlg, "blank_short")
        assert dlg._argv() is None

    def test_launch_question_cancelled_releases_and_spawns_nothing(self, dlg):
        dlg._ask_jumper = lambda r, i: None
        _fill(dlg, "blank_open")
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "release_rig_session") as release, \
             patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(QMessageBox, "information", side_effect=_no_modal), \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
        assert spawn.call_count == 0
        assert release.call_count == 0, "cancelling must not hand the rig over"

    def test_launch_three_electrode_refused_spawns_nothing(self, dlg):
        dlg._ask_jumper = lambda r, i: ("three", "tied_to_ce")
        _fill(dlg, "reference_r")
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "release_rig_session") as release, \
             patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(QMessageBox, "warning") as warn, \
             patch.object(QMessageBox, "information", side_effect=_no_modal), \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
        assert spawn.call_count == 0 and release.call_count == 0
        assert warn.call_count == 1
        assert "uncalibratable" in warn.call_args.args[2]

    @pytest.mark.parametrize("role", ROLES)
    def test_argv_fed_to_cli_run_passes_yes_guard_reaches_instruments(
            self, dlg, role, monkeypatch):
        """The test that would have caught the defect.

        The launcher's argv goes through the real ``commission`` parser and
        ``_cmd_run``. ``create_manager`` is the first thing after every refusal and
        prompt, so reaching it is "not refused"; it raises there, so nothing opens.
        """
        import softae.drivers.factory as factory
        from softae.tools import commission

        reached: list = []

        def _stop(**kw):
            reached.append(kw)
            raise RuntimeError("far enough")

        monkeypatch.setattr(factory, "create_manager", _stop)
        monkeypatch.setattr("builtins.input",
                            lambda *_a: pytest.fail("the CLI prompted a headless child"))
        _fill(dlg, role)
        argv = dlg._argv()
        assert argv[:2] == ["-m", "softae.tools.commission"]

        rc = commission._cmd_run(commission.build_parser().parse_args(argv[2:]))
        assert reached == [{"mock": False}], f"refused before the instruments (rc={rc})"

    def test_cli_refuses_yes_without_electrode_mode_positive_control(
            self, monkeypatch, tmp_path):
        # POSITIVE CONTROL for the test above: the guard it must pass is live, so its
        # green means "not refused" rather than "no guard to refuse".
        import softae.drivers.factory as factory
        from softae.tools import commission

        monkeypatch.setattr(factory, "create_manager",
                            lambda **_kw: pytest.fail("opened the instruments"))
        args = commission.build_parser().parse_args(
            ["run", "blank_short", "--channels", "1", "--project", str(tmp_path),
             "--yes"])
        assert commission._cmd_run(args) == commission.EXIT_FAILED

    def test_electrode_modes_match_cli_parser_choices(self):
        assert tuple(_cli_run_option("electrode_mode").choices) == jq.ELECTRODE_MODES
        assert tuple(_cli_run_option("re_connection").choices) == tuple(RE_STATES)

    def test_argv_non_commissioning_sequence_not_asked(self, dlg, tmp_path):
        other = {"argv": ["-m", "softae.tools.other", "go"]}
        dlg._ask_jumper = lambda r, i: pytest.fail("asked a non-commissioning run")
        with patch.dict(cl.SEQUENCES, {"Other": other}):
            dlg._combo.addItem("Other")
            dlg._combo.setCurrentText("Other")
            assert dlg._argv() == ["-m", "softae.tools.other", "go",
                                   "--project", str(tmp_path)]


class TestOpenBlankWarning:
    """R19 in the dialog: the CLI's warning would land in a log nobody reads."""

    def _launch(self, dlg, reply):
        dlg._ask_jumper = lambda r, i: ("two", "connected")
        _fill(dlg, "blank_open")
        with patch.object(cl, "foreign_run_lock", return_value=None), \
             patch.object(cl, "read_run_lock", return_value=None), \
             patch.object(cl, "release_rig_session") as release, \
             patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(QMessageBox, "warning", return_value=reply) as warn, \
             patch.object(QMessageBox, "information"), \
             patch.object(cl, "spawn_detached", return_value=99) as spawn:
            dlg._on_launch()
        return warn, release, spawn

    def test_launch_open_blank_not_tied_cancel_warns_launches_nothing(self, dlg):
        from softae.tools.commission import _r19_warning

        warn, release, spawn = self._launch(dlg, QMessageBox.StandardButton.Cancel)
        assert warn.call_count == 1
        assert _r19_warning("connected").strip() in warn.call_args.args[2]
        assert spawn.call_count == 0 and release.call_count == 0

    def test_launch_open_blank_not_tied_proceed_keeps_answer(self, dlg):
        warn, release, spawn = self._launch(dlg, QMessageBox.StandardButton.Yes)
        assert warn.call_count == 1 and spawn.call_count == 1
        argv = spawn.call_args.args[0]
        assert argv[argv.index("--re-connection") + 1] == "connected"

    def test_argv_open_blank_tied_no_warning(self, dlg):
        # The fixture's answer is tied_to_ce; its guard fails the test on any box.
        _fill(dlg, "blank_open")
        assert dlg._argv() is not None


class TestBusyBeforeQuestion:
    def test_launch_rig_busy_jumper_not_asked(self, dlg):
        dlg._ask_jumper = lambda r, i: pytest.fail("asked about a rig that is busy")
        _fill(dlg, "blank_short")
        with patch.object(cl, "foreign_run_lock", return_value=_foreign_lock()), \
             patch.object(QMessageBox, "warning") as warn, \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
        assert warn.call_args.args[1] == "Rig is busy" and spawn.call_count == 0

    def test_launch_rig_taken_during_question_releases_nothing(self, dlg):
        """The question is modal; a claim taken while it is open still refuses."""
        asked: list = []
        dlg._ask_jumper = lambda r, i: asked.append(r) or ("two", "tied_to_ce")
        _fill(dlg, "blank_short")
        with patch.object(cl, "foreign_run_lock",
                          side_effect=lambda: _foreign_lock() if asked else None), \
             patch.object(cl, "release_rig_session") as release, \
             patch.object(dlg._manager, "list_instruments", return_value=[]), \
             patch.object(QMessageBox, "warning") as warn, \
             patch.object(cl, "spawn_detached") as spawn:
            dlg._on_launch()
        assert asked == ["blank_short"]
        assert warn.call_args.args[1] == "Rig is busy"
        assert release.call_count == 0 and spawn.call_count == 0


class TestJumperQuestion:
    def test_question_opens_unanswered_confirm_disabled(self, qapp):
        q = jq.JumperQuestion("blank_short", "a jumpered channel")
        assert q._mode.currentIndex() == -1 and q._re.currentIndex() == -1
        assert not q._ok.isEnabled()
        assert q.answers() is None

    def test_question_one_answer_confirm_still_disabled(self, qapp):
        q = jq.JumperQuestion("blank_short", "x")
        q._mode.setCurrentIndex(0)
        assert not q._ok.isEnabled()
        assert q.answers() is None

    def test_question_both_answered_confirm_enabled(self, qapp):
        q = jq.JumperQuestion("blank_short", "x")
        q._mode.setCurrentIndex(jq.ELECTRODE_MODES.index("two"))
        q._re.setCurrentIndex(RE_STATES.index("tied_to_ce"))
        assert q._ok.isEnabled()
        assert q.answers() == ("two", "tied_to_ce")

    def test_question_offers_cli_wording_and_choices(self, qapp):
        q = jq.JumperQuestion("blank_short", "x")
        assert [q._mode.itemText(i) for i in range(q._mode.count())] == list(
            jq.ELECTRODE_MODES)
        assert [q._re.itemText(i) for i in range(q._re.count())] == list(RE_STATES)
        assert jq.JUMPER_QUESTION == "Is RE tied to CE (two-electrode)?"

    def test_ask_jumper_rejected_returns_none(self, dlg):
        with patch.object(cl.JumperQuestion, "exec",
                          return_value=QDialog.DialogCode.Rejected):
            assert cl.CalibrationLauncherDialog._ask_jumper(dlg, "blank_open", "x") \
                is None

    def test_ask_jumper_accepted_returns_chosen_answers(self, dlg):
        class _Answered(cl.JumperQuestion):
            def exec(self):
                self._mode.setCurrentIndex(jq.ELECTRODE_MODES.index("two"))
                self._re.setCurrentIndex(RE_STATES.index("tied_to_ce"))
                return QDialog.DialogCode.Accepted

        with patch.object(cl, "JumperQuestion", _Answered):
            assert cl.CalibrationLauncherDialog._ask_jumper(
                dlg, "blank_open", "x") == ("two", "tied_to_ce")

    def test_launcher_jumper_question_is_split_module_class(self):
        # The launcher asks through the split module's class, not a stale copy.
        assert cl.JumperQuestion is jq.JumperQuestion


# ── A child that dies at once is visible ─────────────────────────────────────


class _Handle:
    """What ``subprocess.Popen`` gives the watcher: a pid and ``poll()``."""

    def __init__(self, pid: int, rc: int | None):
        self.pid, self._rc = pid, rc

    def poll(self):
        return self._rc


COMMISSION_ARGV = ["-m", "softae.tools.commission", "run", "blank_open"]


class TestChildWatch:
    def test_poll_children_failed_exit_claims_only_code_time_log(self, dlg, tmp_path):
        """EXIT_FAILED is also an interrupted sweep with spectra recorded: no claim
        that the sequence never ran."""
        from softae.tools.commission import EXIT_FAILED

        log = tmp_path / "c.log"
        cl._SPAWNED[777001] = _Handle(777001, EXIT_FAILED)
        dlg._watch_child(777001, log, COMMISSION_ARGV)
        assert dlg._child_timer.isActive()
        assert 777001 not in cl._SPAWNED, "the dialog takes the handle"
        dlg._poll_children()
        text = dlg._log.toPlainText()
        assert f"PID 777001 exited with code {EXIT_FAILED} after" in text
        assert f"read the log: {log}" in text
        assert "did NOT run" not in text and "before any channel" not in text
        assert not dlg._child_timer.isActive()

    def test_poll_children_commission_declined_says_nothing_measured(
            self, dlg, tmp_path):
        from softae.tools.commission import EXIT_DECLINED

        cl._SPAWNED[777005] = _Handle(777005, EXIT_DECLINED)
        dlg._watch_child(777005, tmp_path / "c.log", COMMISSION_ARGV)
        dlg._poll_children()
        assert "only before any channel is measured" in dlg._log.toPlainText()

    def test_poll_children_commission_busy_says_nothing_written(self, dlg, tmp_path):
        """Code 4 only from the busy peeks and the claim's entry, before the scripts,
        the store and the port-open (pinned in test_commission_rig_claim.py)."""
        from softae.tools.commission import EXIT_BUSY

        cl._SPAWNED[777007] = _Handle(777007, EXIT_BUSY)
        dlg._watch_child(777007, tmp_path / "c.log", COMMISSION_ARGV)
        dlg._poll_children()
        text = dlg._log.toPlainText()
        assert f"exited with code {EXIT_BUSY}" in text
        assert "rig held by another process; nothing was written or measured" in text

    def test_poll_children_other_cli_same_code_claims_nothing(self, dlg, tmp_path):
        from softae.tools.commission import EXIT_DECLINED

        cl._SPAWNED[777006] = _Handle(777006, EXIT_DECLINED)
        dlg._watch_child(777006, tmp_path / "c.log", ["-m", "softae.tools.other"])
        dlg._poll_children()
        assert "before any channel" not in dlg._log.toPlainText()

    def test_poll_children_running_inside_window_says_nothing(self, dlg, tmp_path):
        cl._SPAWNED[777002] = _Handle(777002, None)
        dlg._watch_child(777002, tmp_path / "c.log")
        dlg._poll_children()
        assert dlg._log.toPlainText() == ""
        assert dlg._child_timer.isActive()

    def test_poll_children_window_elapsed_reports_still_running(
            self, dlg, tmp_path, monkeypatch):
        monkeypatch.setattr(cl, "CHILD_WATCH_S", 0.0)
        cl._SPAWNED[777003] = _Handle(777003, None)
        dlg._watch_child(777003, tmp_path / "c.log")
        dlg._poll_children()
        assert "PID 777003 still running" in dlg._log.toPlainText()
        assert not dlg._child_timer.isActive()

    def test_spawn_watch_started_before_running_box(self, dlg):
        cl._SPAWNED[777004] = _Handle(777004, 2)
        watched_at_box: list = []
        with patch.object(cl, "spawn_detached", return_value=777004), \
             patch.object(QMessageBox, "information",
                          side_effect=lambda *a: watched_at_box.append(
                              len(dlg._watched))):
            dlg._spawn(["-m", "softae.tools.commission"])
        assert watched_at_box == [1]

    def test_spawn_detached_real_child_exit_code_reaches_dialog(self, dlg, tmp_path):
        """End to end through the registry: a real child that exits 3 at once."""
        log = tmp_path / "real.log"
        pid = cl.spawn_detached(["-c", "import sys; sys.exit(3)"], log_file=log)
        cl._SPAWNED[pid].wait(timeout=30)   # our own child: reaped before asserting
        dlg._watch_child(pid, log)
        dlg._poll_children()
        assert f"PID {pid} exited with code 3" in dlg._log.toPlainText()
