"""The autonomous run harness is surface-independent (P2.4).

Live BO must be *one instance* of an autonomous run, not the owner of the
machinery. These tests drive the harness through a minimal host that has no BO
parts at all — if any of them start needing a parameter space, an optimizer, or a
convergence plot, the harness has leaked back into being BO-specific.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from softae.core.run_lock import RunLock
from softae.drivers.mock_factory import create_mock_manager
from softae.gui.tabs._autonomous_run import AutonomousRunMixin


def _foreign_lock(**over) -> RunLock:
    base = dict(pid=4242, what="campaign:phase_map:20260817T090000Z_phase_map",
                started_at="2026-08-17T09:00:00+00:00", host="another-host",
                log_path=r"C:\proj\runs\20260817T090000Z_phase_map")
    base.update(over)
    return RunLock(**base)


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


class _BareHost(AutonomousRunMixin, QWidget):
    """A surface with none of the Bayesian apparatus — the general façade shape."""

    _sig_log = Signal(str)
    _sig_done = Signal(bool, str)

    def __init__(self, manager, data_store=None):
        super().__init__()
        self._manager = manager
        self._data_store = data_store
        self.logs: list[str] = []
        self.done: list[tuple[bool, str]] = []
        self._sig_log.connect(self.logs.append)
        self._sig_done.connect(lambda ok, msg: self.done.append((ok, msg)))


class _PanelHost(_BareHost):
    """A surface that *does* carry a config panel, as the BO tabs do."""

    def _panel_state(self) -> dict:
        return {"name": "phase_map", "budget": 8}


@pytest.fixture
def host(qapp):
    h = _BareHost(create_mock_manager(config={}))
    yield h
    h.deleteLater()


@pytest.fixture
def panel_host(qapp, tmp_path):
    """A panel-carrying host whose files land in ``tmp_path``, never the data root.

    A real store rather than a stub: the launch digest reads occupancy and the
    pump loadout from it, so a stub would only prove the digest was skipped.
    """
    from softae.core.data_store import DataStore

    store = DataStore(tmp_path / "proj")
    h = _PanelHost(create_mock_manager(config={}), data_store=store)
    yield h
    h.deleteLater()
    store.close()


def test_a_non_bo_surface_can_host_the_whole_harness(host):
    """The point of P2.4: no BO apparatus required to drive the rig."""
    for name in (
        "_verify_head_position", "_refuse_if_rig_busy", "_preflight_overflow_ok",
        "_hand_over_to_a_detached_campaign",
    ):
        assert hasattr(host, name), name


def test_the_harness_no_longer_runs_a_campaign_in_this_process(host):
    """Step J's whole point, pinned introspectively.

    ``_execute_campaign`` drove the loop on a daemon thread over this process's
    own instrument sessions, which cost the run its lock identity and put two
    processes on one serial bus. Its absence is what the handover replaced it
    with; a later "simplification" that restores it would undo the step, so the
    absence is asserted rather than merely intended. Same for the OS-shutdown
    block, which hung on *this* window's HWND and so protected nothing once the
    campaign stopped living here.
    """
    for gone in ("_execute_campaign", "_acquire_shutdown_block",
                 "_release_shutdown_block", "_rig_run"):
        assert not hasattr(host, gone), gone


class TestSingleOccupancy:
    """One campaign owns the rig, and being refused costs nothing (S5.I).

    The refusal is outright — never a queue, never a takeover offer — and its
    words are the CLI's, so the two surfaces cannot come to say different things
    about one lock file.
    """

    @staticmethod
    def _hold_rig(monkeypatch, lock):
        """Install a foreign holder and make the rig read as real hardware.

        Both halves are needed: the mock manager reads as *simulated*, and a
        simulated rig is deliberately not refused — the same exemption
        ``softae-campaign run`` grants a ``--mock`` run.
        """
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock", lambda *a: lock)
        monkeypatch.setattr("softae.core.run_lock.rig_is_simulated", lambda m: False)

    @staticmethod
    def _capture_dialog(monkeypatch) -> list[str]:
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda parent, title, text, *a, **k: shown.append(text)))
        return shown

    def test_refuse_if_rig_busy_with_a_free_rig_permits_the_launch(
        self, host, monkeypatch
    ):
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock", lambda *a: None)
        assert host._refuse_if_rig_busy(None) is False

    def test_refuse_if_rig_busy_with_a_foreign_holder_refuses(
        self, panel_host, monkeypatch
    ):
        self._hold_rig(monkeypatch, _foreign_lock())
        self._capture_dialog(monkeypatch)
        assert panel_host._refuse_if_rig_busy(None) is True

    def test_refuse_if_rig_busy_on_a_simulated_rig_permits_the_launch(
        self, panel_host, monkeypatch
    ):
        """Parity with the CLI: a run that claims nothing is not refused."""
        monkeypatch.setattr(
            "softae.core.run_lock.foreign_run_lock", lambda *a: _foreign_lock())
        assert panel_host._refuse_if_rig_busy(None) is False

    def test_refuse_if_rig_busy_reuses_the_cli_refusal_wording(
        self, panel_host, monkeypatch
    ):
        """One sentence, one place. A second wording is a second policy."""
        from softae.core.run_lock import busy_rig_message

        lock = _foreign_lock()
        self._hold_rig(monkeypatch, lock)
        shown = self._capture_dialog(monkeypatch)
        panel_host._refuse_if_rig_busy(None)
        assert busy_rig_message(lock, action="This campaign") in shown[0]

    def test_refuse_if_rig_busy_offers_no_takeover_or_queue(
        self, panel_host, monkeypatch
    ):
        """Taking the rig stays a separate, deliberate act — never a Run button."""
        self._hold_rig(monkeypatch, _foreign_lock())
        shown = self._capture_dialog(monkeypatch)
        broken: list[int] = []
        monkeypatch.setattr("softae.core.run_lock.break_run_lock",
                            lambda *a, **k: broken.append(1))
        panel_host._refuse_if_rig_busy(None)
        assert broken == []
        assert "queue" not in shown[0].lower()

    def test_refuse_if_rig_busy_writes_the_panel_state(self, panel_host, monkeypatch):
        self._hold_rig(monkeypatch, _foreign_lock())
        shown = self._capture_dialog(monkeypatch)
        panel_host._refuse_if_rig_busy(None)

        written = sorted((panel_host._project_dir() / "rejected").glob("*.json"))
        assert len(written) == 1
        assert str(written[0]) in shown[0]

    def test_refuse_if_rig_busy_without_a_panel_state_still_refuses(
        self, host, monkeypatch, tmp_path
    ):
        """A surface with no config panel is still refused, and still says why."""
        host._data_store = SimpleNamespace(project_dir=tmp_path)
        self._hold_rig(monkeypatch, _foreign_lock())
        shown = self._capture_dialog(monkeypatch)
        assert host._refuse_if_rig_busy(None) is True
        assert "Nothing was started" in shown[0]

    @staticmethod
    def _plain_spec():
        from softae.core.autonomous_wiring import CampaignSpec

        return CampaignSpec(
            name="phase_map", channels=(1,),
            parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
            vol_params=("vol_p0",), pump_ids=(0,), budget=2)

    def test_autonomous_run_preserve_rejected_launch_passes_mock(self, panel_host):
        """An all-mock window's relaunch command must not lose ``--mock``: pasted, it
        would run ``create_manager(mock=False)``, which means real drivers."""
        from softae.gui.campaign_launch import campaign_runs_on_mocks

        assert campaign_runs_on_mocks(panel_host._manager) is True   # precondition
        out = panel_host._preserve_rejected_launch(self._plain_spec())
        parts = out.command.split()
        assert "--mock" in parts
        assert parts[parts.index("--project") + 1] == str(
            panel_host._project_dir() / "mock")

    def test_autonomous_run_preserve_rejected_launch_real_rig_no_mock(
        self, panel_host, monkeypatch
    ):
        """Control: the flag follows the manager, it is not always on."""
        monkeypatch.setattr("softae.core.rig_session.session_is_simulated",
                            lambda _m: False)
        out = panel_host._preserve_rejected_launch(self._plain_spec())
        parts = out.command.split()
        assert "--mock" not in parts
        assert parts[parts.index("--project") + 1] == str(panel_host._project_dir())

    def test_refuse_if_rig_busy_logs_the_holder_to_the_campaign_log(
        self, panel_host, monkeypatch
    ):
        self._hold_rig(monkeypatch, _foreign_lock())
        self._capture_dialog(monkeypatch)
        panel_host._refuse_if_rig_busy(None)
        assert any("4242" in line for line in panel_host.logs)


class TestPreflight:
    def test_a_scan_failure_never_blocks_the_run(self, host, monkeypatch):
        """Advisory only — an unavailable scan is not evidence of a problem."""
        import softae.core.autonomous_wiring as wiring

        def boom(spec):
            raise RuntimeError("scan unavailable")

        monkeypatch.setattr(wiring, "preflight_overflow", boom)
        assert host._preflight_overflow_ok(object()) is True


class TestHandover:
    """The campaign is prepared here and *run somewhere else* (S5.J).

    These replace ``TestExecution`` and ``TestShutdownBlock``, which asserted a
    contract that no longer exists: the harness ran the loop in this process on a
    daemon thread and blocked OS shutdown on this window's HWND. Both were
    written around ``_execute_campaign``, so they are rewritten rather than
    deleted — the behaviour they described moved, it did not stop mattering.
    """

    @staticmethod
    def _spec():
        from softae.core.autonomous_wiring import CampaignSpec

        return CampaignSpec(
            name="handover", channels=(1,),
            parameter_space={"vol_p0": {"type": "float", "low": 5.0, "high": 30.0}},
            vol_params=("vol_p0",), pump_ids=(0,), budget=2)

    @staticmethod
    def _answer_digest(monkeypatch, answer: bool = True) -> list:
        """Answer the Final-Check modal without entering it; returns what it showed."""
        shown: list = []
        monkeypatch.setattr(
            "softae.gui.widgets.final_check_dialog.show_final_check_dialog",
            lambda parent, fc: shown.append(fc) or answer)
        return shown

    @staticmethod
    def _answer_jumper(monkeypatch, answer: bool | None = False) -> list:
        """Answer the RE-jumper modal without entering it (``False``: untied, today's
        state); returns one entry per time it was asked."""
        asked: list = []
        monkeypatch.setattr(
            "softae.gui.widgets.jumper_question.ask_launch_jumper",
            lambda parent=None: asked.append(parent) or answer)
        return asked

    @staticmethod
    def _arm(host, monkeypatch, *, released=None, spawned=None, lock=None,
             digest=True):
        """Drive the handover synchronously and let nothing reach the rig.

        The scheduler is replaced because the real one needs the qasync loop the
        GUI runs on; the lock reader, the spawn and the digest modal are replaced
        because this test must not read the operator's live rig lock, start a
        process, or block on a dialog nobody can answer. ``digest=None`` leaves
        the real modal in place for a test that drives it.
        """
        import asyncio

        import softae.gui.campaign_launch as launch

        released = [] if released is None else released
        spawned = [] if spawned is None else spawned
        TestHandover._answer_jumper(monkeypatch)
        if digest is not None:
            TestHandover._answer_digest(monkeypatch, digest)
        monkeypatch.setattr(
            host, "_schedule",
            lambda coro, done: done(asyncio.run(coro) is None))
        monkeypatch.setattr("softae.core.rig_session.release_rig_session",
                            lambda *a, **k: released.append(True) or True)
        monkeypatch.setattr("softae.core.run_lock.read_run_lock",
                            lambda *a, **k: lock)
        monkeypatch.setattr(
            launch, "spawn_campaign",
            lambda argv, *, log_file: spawned.append((argv, log_file)) or 31337)
        monkeypatch.setattr(
            QMessageBox, "information",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    def test_handover_writes_a_spec_file_and_spawns_a_child(
        self, panel_host, monkeypatch
    ):
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is True

        written = sorted((panel_host._project_dir() / "launched").glob("*.toml"))
        assert len(written) == 1
        assert spawned and str(written[0]) in spawned[0][0]

    def test_handover_argv_is_the_cli_command_a_terminal_would_run(
        self, panel_host, monkeypatch
    ):
        """One entry point. A GUI-only launch path is one that can drift."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        panel_host._hand_over_to_a_detached_campaign(self._spec())

        argv = spawned[0][0]
        assert argv[:3] == ["-m", "softae.tools.campaign", "run"]
        assert "--project" in argv
        # The child's stdin is DEVNULL, so an un-pre-approved prompt is a refusal
        # and an unstated head position is a refusal to start at all.
        assert "--yes" in argv
        assert "--head-up" in argv or "--head-down" in argv
        # And an unstated RE jumper is likewise a refusal: `_arm` answers "no".
        assert "--re-untied" in argv and "--re-tied" not in argv

    def test_handover_releases_the_rig_before_it_spawns(
        self, panel_host, monkeypatch
    ):
        """Disconnect *and* give the claim back — the child acquires its own."""
        order: list[str] = []
        import asyncio

        import softae.gui.campaign_launch as launch

        async def _disconnect():
            order.append("disconnect")

        self._answer_jumper(monkeypatch)
        self._answer_digest(monkeypatch)
        monkeypatch.setattr(panel_host._manager, "disconnect_all", _disconnect)
        monkeypatch.setattr(
            panel_host, "_schedule",
            lambda coro, done: done(asyncio.run(coro) is None))
        monkeypatch.setattr("softae.core.rig_session.release_rig_session",
                            lambda *a, **k: order.append("release") or True)
        monkeypatch.setattr("softae.core.run_lock.read_run_lock",
                            lambda *a, **k: None)
        monkeypatch.setattr(launch, "spawn_campaign",
                            lambda argv, *, log_file: order.append("spawn") or 7)
        monkeypatch.setattr(QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))

        panel_host._hand_over_to_a_detached_campaign(self._spec())
        assert order == ["disconnect", "release", "spawn"]

    def test_handover_jumper_asked_before_digest_and_release_argv_carries_answer(
        self, panel_host, monkeypatch
    ):
        """G1: asked first in the handover (the head gate ran in ``_on_run``), the
        digest shows the answer, and the child's argv carries it as a flag."""
        import asyncio

        import softae.gui.campaign_launch as launch
        from softae.core.final_check import RE_SECTION_TITLE

        order: list[str] = []
        spawned: list = []
        pages: list = []
        monkeypatch.setattr("softae.gui.widgets.jumper_question.ask_launch_jumper",
                            lambda parent=None: order.append("jumper") or True)
        monkeypatch.setattr(
            "softae.gui.widgets.final_check_dialog.show_final_check_dialog",
            lambda parent, fc: order.append("digest") or pages.append(fc) or True)
        real_head = panel_host._head_state_after_gate
        monkeypatch.setattr(panel_host, "_head_state_after_gate",
                            lambda: order.append("head read") or real_head())
        monkeypatch.setattr(panel_host, "_schedule",
                            lambda coro, done: done(asyncio.run(coro) is None))
        monkeypatch.setattr("softae.core.rig_session.release_rig_session",
                            lambda *a, **k: order.append("release") or True)
        monkeypatch.setattr("softae.core.run_lock.read_run_lock", lambda *a, **k: None)
        monkeypatch.setattr(launch, "spawn_campaign",
                            lambda argv, *, log_file: order.append("spawn")
                            or spawned.append(argv) or 7)
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
        boxes = self._no_modal_boxes(monkeypatch)

        assert panel_host._hand_over_to_a_detached_campaign(
            self._spec(), on_answered=lambda: order.append("answered")) is True

        assert order == ["jumper", "answered", "digest", "head read", "release", "spawn"]
        assert boxes == []
        assert [a for a in spawned[0] if a.startswith("--re-")] == ["--re-tied"]
        section = next(s for s in pages[0].sections if s.title == RE_SECTION_TITLE)
        assert "tied_to_ce" in dict(section.rows)["declared at launch"]

    @staticmethod
    def _no_modal_boxes(monkeypatch) -> list:
        """Record, never open, a warning / critical / question box."""
        boxes: list = []
        for name in ("warning", "critical", "question"):
            monkeypatch.setattr(
                QMessageBox, name,
                staticmethod(lambda *a, _n=name, **k: boxes.append(_n)
                             or QMessageBox.StandardButton.Cancel))
        return boxes

    def test_handover_jumper_cancelled_releases_nothing_launches_nothing(
        self, panel_host, monkeypatch
    ):
        spawned: list = []
        released: list = []
        answered: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned, released=released)
        asked = self._answer_jumper(monkeypatch, None)
        shown = self._answer_digest(monkeypatch)
        boxes = self._no_modal_boxes(monkeypatch)

        assert panel_host._hand_over_to_a_detached_campaign(
            self._spec(), on_answered=lambda: answered.append(True)) is False

        assert asked and shown == [] and released == [] and spawned == []
        assert answered == [] and boxes == []
        assert list((panel_host._project_dir() / "launched").glob("*")) == []
        assert any("jumper question was not answered" in line for line in panel_host.logs)

    def test_handover_refuses_to_spawn_while_an_instrument_is_still_connected(
        self, panel_host, monkeypatch
    ):
        """Two processes on one set of ports is the collision the lock prevents."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        monkeypatch.setattr(
            panel_host._manager, "list_instruments",
            lambda: [{"name": "syringe", "connected": True}])
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "critical",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

        panel_host._hand_over_to_a_detached_campaign(self._spec())
        assert spawned == []
        assert "NOT started" in shown[0]

    def test_handover_refuses_to_spawn_while_this_process_still_claims_the_rig(
        self, panel_host, monkeypatch
    ):
        """A surviving claim means the child's own acquire would be refused."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned,
                  lock=_foreign_lock(pid=1, what="gui:desktop"))
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "critical",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))

        panel_host._hand_over_to_a_detached_campaign(self._spec())
        assert spawned == []
        assert "still claimed" in shown[0]

    def test_handover_asks_before_disconnecting_and_a_refusal_starts_nothing(
        self, panel_host, monkeypatch
    ):
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        monkeypatch.setattr(
            panel_host._manager, "list_instruments",
            lambda: [{"name": "syringe", "connected": True}])
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel))

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is False
        assert spawned == []

    def test_a_spec_a_file_cannot_carry_is_refused_rather_than_launched(
        self, panel_host, monkeypatch
    ):
        """The cost of shelling out, stated where the operator meets it.

        A composition campaign written to TOML reloads with no
        ``general_formulation`` *and* no ``vol_params``, so the child would search
        the composition axes as raw µL volumes and raise nothing. The launch is
        refused, and the panel state — which is lossless — is written.
        """
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))

        spec = self._spec()
        object.__setattr__(spec, "prior_mean", lambda params: 0.0)

        assert panel_host._hand_over_to_a_detached_campaign(spec) is False
        assert spawned == []
        assert "prior_mean" in shown[0]
        assert list((panel_host._project_dir() / "launched").glob("*")) == []
        assert len(list((panel_host._project_dir() / "rejected").glob("*.json"))) == 1

    def test_the_unwritable_refusal_does_not_tell_the_operator_to_retry(
        self, panel_host, monkeypatch
    ):
        """The rig-busy paragraph would; this refusal is not about the rig.

        ``PreservedLaunch.describe`` says "press Run again once the rig is free"
        and "relaunching it through this tab is the only way" — both written for
        a *busy* rig, and both false here. Pressing Run will refuse forever, and
        the tab runs nothing.
        """
        self._arm(panel_host, monkeypatch)
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))

        spec = self._spec()
        object.__setattr__(spec, "prior_mean", lambda params: 0.0)
        panel_host._hand_over_to_a_detached_campaign(spec)

        assert "once the rig is free" not in shown[0]
        assert "only way to run the campaign" not in shown[0]
        assert "Waiting will not help" in shown[0]
        # …but the setup is still preserved and the file is still named.
        saved = next((panel_host._project_dir() / "rejected").glob("*.json"))
        assert str(saved) in shown[0]

    def test_an_unreadable_head_belief_refuses_rather_than_guessing(
        self, panel_host, monkeypatch
    ):
        """The loop drives the head conditionally; a guess costs one wrong flip."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        monkeypatch.setattr(panel_host, "_head_state_after_gate", lambda: None)
        monkeypatch.setattr(QMessageBox, "critical",
                            staticmethod(lambda *a, **k: None))

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is False
        assert spawned == []

    def test_handover_accepted_digest_spawns_and_was_built_from_this_store(
        self, panel_host, monkeypatch
    ):
        """The digest the operator answers is the one built from this host's store."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned, digest=None)
        shown = self._answer_digest(monkeypatch)

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is True

        assert len(shown) == 1 and shown[0].title == "handover"
        assert spawned

    def test_handover_declined_digest_does_not_spawn(self, panel_host, monkeypatch):
        """Declining must cost nothing: no spec written, no head asked, no child."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned, digest=False)
        head: list = []
        monkeypatch.setattr(panel_host, "_head_state_after_gate",
                            lambda: head.append(True) or True)

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is False

        assert spawned == [] and head == []
        assert list((panel_host._project_dir() / "launched").glob("*")) == []
        assert any("final check" in line for line in panel_host.logs)

    def test_handover_blocking_digest_does_not_spawn_even_when_accepted(
        self, panel_host, monkeypatch
    ):
        """A block is the file and the bench disagreeing; a click does not settle it.

        Driven through the real digest and the real modal loop: the store records
        a cast on the well this spec targets, and the spec declares no
        ``electrode_capacity``, so nothing would skip it.
        """
        from PySide6.QtWidgets import QDialog

        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned, digest=None)
        panel_host._data_store.record_electrode_cast(
            panel_host._data_store.current_board_id(), 1)
        entered: list = []
        monkeypatch.setattr(
            QDialog, "exec",
            lambda self: (entered.append(self), 1)[1], raising=False)

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is False

        assert spawned == []
        assert entered and entered[-1]._btn_proceed.isEnabled() is False

    def test_handover_unbuildable_digest_refuses_rather_than_launching(
        self, panel_host, monkeypatch
    ):
        """A check that could not run must not be spelled like a check that passed."""
        spawned: list = []
        self._arm(panel_host, monkeypatch, spawned=spawned)
        monkeypatch.setattr(
            "softae.core.final_check.build_final_check",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("catalog gone")))
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "critical",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))

        assert panel_host._hand_over_to_a_detached_campaign(self._spec()) is False

        assert spawned == []
        assert shown and "catalog gone" in shown[0]

    def test_a_failed_spawn_says_the_instruments_were_released(
        self, panel_host, monkeypatch
    ):
        """The one state the operator cannot see for themselves: nothing runs,
        and the ports this window used to hold are now open to nobody."""
        import softae.gui.campaign_launch as launch

        self._arm(panel_host, monkeypatch)

        def boom(argv, *, log_file):
            raise OSError("no such interpreter")

        monkeypatch.setattr(launch, "spawn_campaign", boom)
        shown: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "critical",
            staticmethod(lambda p, t, text, *a, **k: shown.append(text)))

        panel_host._hand_over_to_a_detached_campaign(self._spec())
        assert "released" in shown[0] and "Init tab" in shown[0]
