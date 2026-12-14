"""Application bootstrap — creates QApplication, InstrumentManager, and MainWindow."""

from __future__ import annotations

import asyncio
import logging
import sys

import qasync
import structlog
from PySide6.QtWidgets import QApplication

from softae.drivers.factory import create_manager
from softae.gui.launch_mode import LaunchMode, decide_launch_mode
from softae.gui.main_window import MainWindow
from softae.config import loader as cfg
from softae.core.data_store import DataStore

log = logging.getLogger(__name__)


async def _connect_and_refresh(
    manager,
    window: MainWindow,
) -> None:
    """Connect instruments in background, then refresh the Init tab."""
    try:
        await manager.connect_all()
    except Exception as exc:
        log.error("Background instrument connection failed: %s", exc)
    # Trigger a near-immediate Init tab poll refresh when available.
    worker = getattr(window._tab_init, "_poll_worker", None)
    if worker is not None:
        worker.poke()
    else:
        window._tab_init._refresh_table()
    # Re-sync the head label now that every driver is up.  Connection happens
    # after the launch prompt, so this is the last point at which the displayed
    # state could drift from the driver's belief.
    manual_tab = getattr(window, "_tab_manual", None)
    if manual_tab is not None and hasattr(manual_tab, "refresh_head_label"):
        manual_tab.refresh_head_label()


def _begin_owner_session(manager, window: MainWindow) -> bool:
    """The acts that make this process the rig's live owner. Whether it began.

    Grouped rather than left inline because they share one precondition — that
    no other process is driving the hardware — and an attached session performs
    none of them. Arming is not here: it happens before the window exists.

    **The claim comes first, and it is what makes the rest honest.** Every other
    act here opens or touches hardware, so a claim taken afterwards would leave a
    window in which this process holds ports while the lock file says the rig is
    free — which is the whole defect. It also has to precede the head prompt
    specifically: that prompt is modal and an operator may leave it open for
    minutes while they walk to the rig, and the launch decision that found the rig
    free is by then that many minutes old.

    A refusal here is a genuine race — a headless run started between
    :func:`~softae.gui.launch_mode.decide_launch_mode` and this line. Nothing is
    opened, armed further, or asked; the window stays up as a viewer.
    """
    from softae.core.head_line import prime_head_line, prime_log_level
    from softae.core.rig_session import claim_rig_session
    from softae.core.run_lock import RunLockHeld, busy_rig_message
    from softae.gui.widgets.head_check_dialog import ask_head_state, register_head_state

    try:
        claim_rig_session(manager)
    except RunLockHeld as exc:
        log.error(
            "The rig was claimed by another process between the launch decision "
            "and connecting — opening nothing.\n%s",
            busy_rig_message(exc.lock, action="Opening the instruments"))
        return False

    # Register the physical dispenser-head position at launch.  The head has no
    # position feedback and may have been flipped manually while the app was
    # closed, so the operator confirms it up front; the answer is recorded into
    # the syringe driver's belief (no motion — there is no imminent stage
    # travel at launch).  Re-verified at each HT-experiment / campaign start.
    # The line is primed low first so a stray edge (line idling high after a
    # DAQ power-up) moves the head before the operator describes it, not after.
    line_prime = prime_head_line(manager)["outcome"]
    log.log(prime_log_level(line_prime), "head line primed: %s", line_prime)
    head_state = ask_head_state(window, context="starting the session")
    register_head_state(manager, head_state)
    manual_tab = getattr(window, "_tab_manual", None)
    if manual_tab is not None and hasattr(manual_tab, "refresh_head_label"):
        manual_tab.refresh_head_label()

    # Schedule instrument connection in background (non-blocking)
    asyncio.ensure_future(_connect_and_refresh(manager, window))
    return True


def run_app(*, mock: bool | None = None) -> int:
    """Create and run the SoftAE desktop application.

    Parameters
    ----------
    mock : bool or None
        ``True`` forces all mock drivers.  ``None`` auto-detects
        real hardware, falling back to mocks when unavailable.

    Returns the Qt exit code (0 = normal).
    """
    # Startup only, before any window exists: a config value the loader refuses
    # (e.g. a mistyped [eis] phase_floor_statistic) ends the launch with one line.
    try:
        _log_level = cfg.log_level()
    except cfg.ConfigError as exc:
        from softae.tools import EXIT_CONFIG_REFUSED

        print(f"softae: configuration refused: {exc}", file=sys.stderr)
        return EXIT_CONFIG_REFUSED
    # Configure log level from softae_config.toml [logging] level (default INFO)
    _level = getattr(logging, _log_level, logging.INFO)
    logging.basicConfig(level=_level, format="%(message)s")
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(_level),
    )

    app = QApplication(sys.argv)
    app.setApplicationName("SoftAE")
    app.setOrganizationName("OsujiLab")

    # --- Who owns the rig?  Decided once, here, before anything is opened. ---
    #
    # A headless campaign may already be driving these instruments.  If it is,
    # this window attaches: it opens no session, arms nothing, and asks the
    # operator nothing about hardware another process is moving.  The decision
    # is never re-derived later — see softae.gui.launch_mode.
    mode: LaunchMode = decide_launch_mode()
    if mode.attached:
        log.warning("Attached mode — %s", mode.reason)
    else:
        log.info("Owner mode — %s", mode.reason)

    # --- Instrument manager (auto-detect real vs mock) ---
    manager = create_manager(mock=mock)

    # Launching the desktop GUI is a deliberate, human-driven act, so it arms
    # the hardware interlock for this process when real motion instruments are
    # present. Headless/agent paths never reach here and stay gated on the
    # SOFTAE_ALLOW_HARDWARE env var. See softae.core.hardware_safety.
    #
    # Not in attached mode: arming licenses *this* process to drive, and a
    # process that holds no instrument sessions must not carry that licence.
    # Nothing re-evaluates it: an attached window stays unarmed for its lifetime
    # (its Connect All refuses), and the way to an armed window is a relaunch.
    from softae.core.hardware_safety import arm_hardware, real_motion_instruments

    if mode.owner and real_motion_instruments(manager):
        arm_hardware(True)
        log.warning("Real motion hardware detected — GUI armed for this session.")

    # --- qasync event loop (combined Qt + asyncio) ---
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    # --- Project data store ---
    data_store = DataStore(
        project_dir=cfg.data_project_dir(),
        db_filename=cfg.data_db_filename(),
    )

    # --- Main window ---
    # The mode is a constructor argument, not an attribute set afterwards: the
    # window is *built* differently by it — no exit park, no idle-purge timer,
    # no Safe Exit in attached mode — and none of that could be undone by a
    # later assignment. ``MainWindow.launch_mode`` is read-only for the same
    # reason.
    window = MainWindow(manager, data_store=data_store, launch_mode=mode)
    window.show()

    from softae.gui.widgets.unclean_shutdown import check_unclean_shutdown

    # Did the last session end cleanly?  Every terminal path finalizes its run
    # row, so an unfinished one means the process died mid-experiment (crash,
    # power cut, or an OS-forced update restart).  This check never races the
    # shutdown — it runs afterwards — which makes it the most reliable layer of
    # the shutdown story.
    #
    # Runs BEFORE the head prompt on purpose: the head is a motor flipper that
    # holds position without power, so an unclean stop can leave it lowered over
    # an electrode.  Asking "is the head up or down?" first would make the
    # operator answer from memory before being told to go and look.
    check_unclean_shutdown(window, manager, data_store)

    if mode.owner and not _begin_owner_session(manager, window):
        log.warning(
            "The window is up but owns nothing — no ports opened and no head "
            "prompt. Use Init tab → Connect All once the other run has finished.")
    elif mode.attached:
        log.warning(
            "No instruments connected, none armed, and the head prompt was "
            "skipped — the rig belongs to another process.")

    with loop:
        rc = loop.run_forever()
        # Cleanup: disconnect instruments before exit
        loop.run_until_complete(manager.disconnect_all())
        # The claim follows the session, so it ends where the session does —
        # after the ports are closed, not before. Releasing first would leave a
        # window in which another process may legitimately open ports this one
        # is still closing.
        #
        # Asked unconditionally, and *not* branched on the launch decision: a
        # window that started attached may have taken the rig since — not by
        # Connect All, which refuses there, but by the E-Stop ladder's takeover
        # rung, which breaks the holder's lock and claims for this process. The
        # release is keyed on what this process actually holds, which is the
        # only thing true in every one of those paths.
        from softae.core.rig_session import release_rig_session

        release_rig_session()
        data_store.close()

    return rc
