"""``softae-campaign`` — run an autonomous campaign headlessly (P6.2).

    softae-campaign check   <spec.toml>            # parse + project, run nothing
    softae-campaign run     <spec.toml> [--yes] [--resume] [--mock] [--re-tied|--re-untied]
    softae-campaign resume  <spec.toml>            # alias for `run --resume`
    softae-campaign control pause|resume|abort     # reach a campaign already running

Exit codes: 0 ok · 1 campaign parked or failed · 2 usage/spec error · 3 declined ·
4 rig busy.

**3 and 4 are split because a wrapper answers them oppositely.** 3 is a decision —
a gate was answered no, a projected shortfall was not accepted, the head state or
the RE jumper was not stated, ``check`` found a Final-Check BLOCK — and re-running
changes nothing until a person changes something. 4 is a schedule collision: another
process holds the rig, it will finish, and retrying later is exactly right.
Unattended overnight running is the production path, so a cron wrapper must be able
to tell "give up and page me" from "come back in an hour" without parsing stdout.

**This does not reimplement the campaign.** It calls the same
:func:`~softae.core.autonomous_wiring.run_autonomous_campaign` the GUI does, so
workflow generation, the interlocks, and the resume path are literally the same
code — the requirement that the two surfaces never diverge is met by there being
only one implementation, not by keeping two in step.

What *is* CLI-specific is how the human gates are answered, since there is no
window to raise a dialog in. Every one of them defaults to the **safe** answer:

* **Head position** must be stated explicitly (``--head-up`` / ``--head-down``)
  or confirmed on the terminal. It is never assumed — the loop drives the head
  with conditional commands, so a wrong belief costs one wrong flip. On a
  terminal the head line is primed low first and then the question is asked,
  even when a flag was given (the flag becomes the default) and even under
  ``--yes``. A flag without a terminal is taken as-is, with no prime: the
  launcher (the GUI) primed before its own dialog.
* **RE-to-CE jumper** (``run`` and ``resume``: directly after the head question):
  "Is RE tied to CE (jumper on)?", asked by the head question's rule
  (:func:`softae.core.launch_jumper.resolve`): on a terminal always, even under
  ``--yes``, with ``--re-tied`` / ``--re-untied`` as the default and ``[y/n]``
  (no default) without one; without a terminal the flag is taken, and no flag
  declines (exit 3) before anything connects. The answer is stamped on every
  spectrum, so it is never assumed. On resume the earlier run's answer is shown,
  never defaulted. Adopt asks it after its head question; hand-cast after its
  head question, then prints the page's Reference-electrode section.
* **Measurement temperature** (``run`` and ``resume``: after the head question,
  before the projection): the stage reading and the controller setpoint are read,
  read-only, and the operator picks the one temperature every stage setpoint
  becomes — asked on a terminal even under ``--yes``, like the head; without one
  ``--measure-temp-c``, a resumed run's pin, or the file's value is used and
  printed. ``check`` takes the flag only: it never asks and never reads the stage.
  The adopt and hand-cast tools ask it earlier — before their plan, so before the
  head question; each one's docstring states its own order.
* **Board exchange** cancels: swapping a plate is physical, and nobody is there.
* **Board freshness** resumes past used wells, never re-casting them.
* A **projected stock shortfall** stops the run unless ``--yes`` is given.

Stopping is a CLI concern for the same reason. There is no window to close, so
:mod:`softae.core.shutdown` installs SIGINT/SIGTERM/SIGBREAK handlers that drive
the rig safe **while the instruments are still connected** — the teardown that
disconnects them is what makes a later park impossible — and the next launch
picks up whatever a hard kill left behind, via the unfinished run row.

``control`` is the same concern reached from a *different terminal*. Ctrl-C only
works where the campaign was started, which is no use over a dropped remote
desktop session or from a second window — and it has no "pause" at all. So
``control`` writes one file into the run directory and returns; the owning
process picks it up on its own poll and acts where the instruments are. Three
stop scopes exist and this command carries exactly two of them: **Abort**
(terminal, parks the rig, keeps the checkpoint) and **Pause** (resumable,
touches no setpoint, no lamp, no head). The third, **E-Stop**, is rig-scale and
lives on the GUI's main toolbar, not here.

**Watching is a CLI concern too.** The terminal transcript below is prose for a
human and dies with the console; the same events are also appended to
``runs/<run_id>/events.jsonl`` (:mod:`softae.core.campaign_events`), flushed per
record, alongside a heartbeat that ticks even inside an eight-hour anneal. That
is what makes a headless run watchable — by ``tail -f`` today, by an attached GUI
later — and what tells a returning operator whether a quiet process is working or
wedged.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from typing import Any

from softae.core import project_arg
from softae.core.campaign_events import EVENTS_FILENAME, events_path
from softae.core.campaign_spec_io import SpecLoadError, load_campaign_spec
from softae.core.head_line import SKIPPED_ANSWER_PRECEDES_PRIME
from softae.tools import add_verbosity_flag, configure_logging, use_utf8_console

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_DECLINED = 3
#: Refused because another live process holds the rig — **retryable**, and the
#: only code here that is. See the module docstring on why it is not 3.
EXIT_BUSY = 4


# ── Output ───────────────────────────────────────────────────────────────────

def _emit(event: dict[str, Any]) -> None:
    """Print the campaign event stream in a form a human or a log can read."""
    etype = event.get("type", "?")
    if etype == "suggestion":
        print(f"  [{event.get('iteration')}] suggest {_fmt(event.get('params'))}",
              flush=True)
    elif etype == "result":
        print(f"  [{event.get('iteration')}] -> {event.get('objective'):.6g}",
              flush=True)
    elif etype == "park":
        print(f"!! PARKED: {event.get('reason')}", flush=True)
    elif etype == "safe_park":
        state = "ok" if event.get("ok") else f"INCOMPLETE {event.get('errors')}"
        print(f"   safe-park: {state}", flush=True)
    elif etype == "resumed":
        print(f"   resumed at iteration {event.get('iteration')} with "
              f"{event.get('n_observations')} observation(s)", flush=True)
        for warning in event.get("warnings") or []:
            print(f"   note: {warning}", flush=True)
    elif etype == "control_ack":
        # Loud, and on its own line. This is the operator's confirmation that a
        # button in another process reached this one — including when the answer
        # is "no", which is the case a generic dict dump would bury.
        print(f"** CONTROL {event.get('action', '?')} -> "
              f"{event.get('outcome')}", flush=True)
    elif etype == "campaign_pause":
        print(f"   pause {event.get('phase')}: {event.get('detail')}", flush=True)
    elif etype in ("run_started", "converged", "run_finished", "board_check",
                   "step_skipped", "step_recovered"):
        print(f"   {etype}: "
              f"{ {k: v for k, v in event.items() if k != 'type'} }", flush=True)


def _report_park(reason: str, result) -> None:
    """Say what the shutdown park did, on the terminal and in the log.

    Printed rather than only logged because the operator who pressed Ctrl-C is
    looking at this terminal, and "which subsystems refused to go safe" is the
    one thing they need before walking away from the rig.

    ``result.describe()`` rather than a verdict: it separates what was
    *commanded* from what was *verified* (nothing, on this rig) and names the
    head as unverifiable. A shutdown park does not move the head, so "the rig is
    safe" is the one sentence this must not print.
    """
    print(f"\n!! PARKING ({reason})", flush=True)
    print(result.describe(), flush=True)


def _fmt(params: Any) -> str:
    if not isinstance(params, dict):
        return str(params)
    return ", ".join(f"{k}={float(v):g}" for k, v in params.items())


# ── Gates (headless equivalents of the GUI dialogs) ──────────────────────────

def _confirm(prompt: str, *, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        # Non-interactive and not pre-approved: refuse rather than guess. A
        # cron-launched run that silently assumed "yes" would be exactly the
        # unattended failure this whole phase exists to prevent.
        print(f"{prompt} — no terminal to ask on; pass --yes to pre-approve.")
        return False
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


#: Event type for the head belief the run started from. See
#: :func:`_record_head_registration`.
HEAD_REGISTERED = "head_registered"


def _register_head_state(manager, args, *,
                         ask_over_flag: bool = True) -> dict[str, Any] | None:
    """Establish the dispenser-head belief before anything moves.

    The head line is primed low only when the operator is about to be asked
    (:mod:`softae.core.head_line`), so any stray edge it causes happens before
    the answer, never after it. See :func:`_head_answer` for every route.

    Returns the registration as an event payload — the belief, where it came
    from, and the prime's outcome (``line_prime``) — or ``None`` when no belief
    was established (the caller declines the run). The payload is what
    :func:`_record_head_registration` writes into the run's event stream once
    the run exists.

    ``ask_over_flag=False`` accepts a flag without asking even on a terminal,
    for a caller whose flag is not an operator's answer (adopt's ``--mock``).
    """
    flag = "--head-up" if args.head_up else "--head-down" if args.head_down else None
    tty = bool(sys.stdin) and sys.stdin.isatty()
    answer = _head_answer(manager, flag, tty=tty, ask_over_flag=ask_over_flag)
    if answer is None:
        return None
    is_up, source, line_prime = answer

    try:
        syringe = manager.get("syringe")
        applied = hasattr(syringe, "set_head_state")
        if applied:
            syringe.set_head_state(is_up)
    except Exception as exc:
        print(f"Could not register head state: {exc}")
        return None
    print(f"   head registered as {'raised' if is_up else 'LOWERED'}")
    # `applied` is recorded rather than assumed: a syringe without the setter
    # keeps its driver default, and a transcript claiming the flag reached it
    # would answer the diagnostic question this event exists for wrongly.
    return {"head": "up" if is_up else "down", "is_up": is_up,
            "source": source, "applied": applied, "line_prime": line_prime}


def _head_answer(manager, flag: str | None, *, tty: bool,
                 ask_over_flag: bool) -> tuple[bool, str, str] | None:
    """``(is_up, source, line_prime)``, or ``None`` to decline the launch.

    ====== ======== ============= ===================== =========================
    flag   terminal ask_over_flag prime                 answer
    ====== ======== ============= ===================== =========================
    none   no       any           no                    declines (cannot ask)
    none   yes      any           yes, then asks        the prompt
    given  yes      True          yes, then asks        the prompt; flag = default
    given  yes      False         no                    the flag (adopt --mock)
    given  no       any           no                    the flag
    ====== ======== ============= ===================== =========================

    A flag typed at a terminal was answered before the prime, which may have
    moved the head, so the terminal is asked anyway and a different answer wins.
    A ``failed:`` prime on a real rig declines (D2): a DAQ that cannot drive the
    line low cannot flip the head either.
    """
    if flag is None and not tty:
        print("Head position unknown: pass --head-up or --head-down "
              "(the loop issues conditional head commands, so it must not "
              "be guessed).")
        return None
    if flag is not None and not (tty and ask_over_flag):
        # The flag IS the answer and it pre-dates this process, so a prime now
        # would land AFTER the answer and could silently invert the belief. The
        # legitimate caller here is the GUI's child, and the GUI primed before
        # its own dialog; a plain headless caller gets no prime rather than a
        # prime that moves the head behind its stated position.
        print(f"   head line primed: {SKIPPED_ANSWER_PRECEDES_PRIME} (flag given "
              "without a terminal; the launcher is responsible for the line)")
        return flag == "--head-up", flag, SKIPPED_ANSWER_PRECEDES_PRIME
    line_prime = _prime_before_asking(manager)
    if line_prime is None:
        return None
    is_up, source = _ask_with_default(flag)
    return is_up, source, line_prime


def _prime_before_asking(manager) -> str | None:
    """Prime the line and print the outcome; ``None`` when D2 declines."""
    from softae.core.head_line import prime_failed, prime_head_line
    from softae.core.run_lock import rig_is_simulated

    line_prime = prime_head_line(manager)["outcome"]
    print(f"   head line primed: {line_prime}")
    if prime_failed(line_prime) and not rig_is_simulated(manager):
        print("Head line could not be driven low, so the head cannot be flipped "
              "either: not starting.")
        return None
    return line_prime


def _ask_with_default(flag: str | None) -> tuple[bool, str]:
    """Ask on the terminal; a given flag is the default and the source says so."""
    expected = flag == "--head-up"
    is_up = _ask_head_raised(default=expected, flag=flag)
    if flag is None:
        return is_up, "prompt"
    verb = "confirmed" if is_up == expected else "overrode"
    return is_up, f"prompt ({verb} {flag})"


def _ask_head_raised(*, default: bool, flag: str | None) -> bool:
    choices = "[Y/n]" if default else "[y/N]"
    hint = f" ({flag} says {'raised' if default else 'LOWERED'})" if flag else ""
    answer = input(f"Is the dispenser head raised?{hint} {choices} ").strip().lower()
    if not answer:
        return default
    return answer in ("y", "yes")


def _record_head_registration(run_dir: Any, head: dict[str, Any]) -> None:
    """Append the run's starting head belief to its ``events.jsonl``. Never raises.

    Every conditional head command the campaign issues (under ``[purge]
    rest_head = "down"``, ``anneal_rest_all``'s descend and
    ``anneal_leave_rest_all``'s retract; under ``"up"`` those bracket steps are
    not emitted) is a flip decided against this belief, so a wrong flag inverts
    all of them — and without this record a later
    diagnosis cannot tell which flag the run was given
    (``docs/SubAgent docs/gui_reclaim_after_campaign.md`` §4, H2).

    Written here, at ``run_started``, because the belief is registered before the
    run — and so its directory — exists. The campaign's own narrator persists
    each event *before* dispatching it, so this line lands directly after
    ``run_started``. It carries no ``seq``: that is the narrator's own record
    counter, and a second writer reusing it would put two records under one
    number.
    """
    record ={"ts": datetime.now(tz=timezone.utc).isoformat(),
              "type": HEAD_REGISTERED, **head}
    try:
        with open(events_path(run_dir), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:
        # A transcript line does not get to stop a campaign that has already
        # claimed the rig and connected; say so where the operator is looking.
        print(f"   note: could not record the head registration ({exc})",
              flush=True)


# ── RE-to-CE jumper (launch prompt) ──────────────────────────────────────────

def _jumper_answer(args, *, previous: str | None = None, not_asked: str | None = None):
    """The launch's :class:`~softae.core.launch_jumper.JumperAnswer`, or ``None``
    after one printed line (the caller declines, exit 3). Asked only on a terminal —
    the head question's rule, ``--yes`` included; *previous* is shown, never the default.
    """
    from softae.core import launch_jumper as lj

    flag = lj.flag_value(args.re_tied, args.re_untied)
    try:
        return lj.resolve(flag, tty=bool(sys.stdin) and sys.stdin.isatty(),
                          not_asked=not_asked, previous=previous)
    except lj.LaunchJumperDeclined as exc:
        print(str(exc))
        return None


def _earlier_jumper(store, run_id: str | None) -> str | None:
    """The jumper label *run_id* declared, or ``None`` (none named, or none declared)."""
    from softae.core.launch_jumper import declared_label

    return declared_label(store.run_dir(run_id)) if run_id else None


# ── Measurement temperature (launch prompt) ──────────────────────────────────

def _measure_temp(spec, manager, args, *, pinned: float | None = None,
                  ask: bool = True, read: bool = True, extra_cure=()):
    """``(spec to run, choice)`` from :func:`softae.core.launch_temperature.resolve`,
    or an exit code. Asked only on a terminal — the head question's rule, and under
    ``--yes`` too; without one the flag, then *pinned*, then the file is used.
    """
    from softae.core import launch_temperature as lt

    tty = bool(sys.stdin) and sys.stdin.isatty()
    try:
        return lt.resolve(spec, manager, flag=getattr(args, "measure_temp_c", None),
                          pinned=pinned, ask=ask and tty, read=read,
                          extra_cure=extra_cure)
    except lt.LaunchTemperatureRefused as exc:
        print(f"Measurement temperature: {exc}")
        return EXIT_USAGE if exc.usage else EXIT_DECLINED


def _earlier_pin(store, run_id: str | None, what: str) -> float | None:
    """The measurement temperature *run_id* was pinned at; says so when there is none."""
    from softae.core import launch_temperature as lt

    pinned = None if not run_id else lt.pinned_value(store.run_dir(run_id))
    if pinned is None:
        where = f"run {run_id}" if run_id else "no run is named"
        print(f"   {what}: {where} — no `{lt.PIN_EVENT}` found, so the default is the "
              "file value")
    return pinned


# ── Anti-clog purge (P8) — the same wiring the GUI does ──────────────────────

def _attach_purge(manager, store=None):
    """Attach the purge scheduler on the headless path, as the GUI does.

    Without this, ``attach_purge_scheduler`` was reachable **only** from
    ``gui/main_window.py``, so a headless campaign resolved a
    :class:`~softae.core.purge_runner.NullPurgeRunner` and never purged — while
    :func:`_project` billed the purge consumption to the runway all the same. A
    projection that charges for something the run cannot do is the same class of
    untruth as a comment that outlived its behaviour.

    Attachment is orthogonal to actuation: ``[purge] actuate`` still governs
    whether fluid moves, and it still ships **off**, so this makes the headless
    path log its due purges as dry runs exactly like the GUI's does.

    ``[purge] enabled`` is honoured by declining to attach at all. A disabled
    schedule bills nothing (``uL_per_day()`` is empty), so attaching one would
    stand up the executor's concurrent purge window — a thread and a task per
    co-runnable step — around something that can never fire.
    """
    from softae.core.purge import attach_purge_scheduler, load_purge_settings

    settings = load_purge_settings(store)
    if not settings.enabled:
        return None
    return attach_purge_scheduler(manager, settings, data_store=store)


def _purge_is_attached(manager) -> bool:
    """Will a purge actually be scheduled on this rig?

    Answers the question :func:`softae.core.autonomous_wiring._resolve_purge_runner`
    answers at run time — a real runner iff the syringe carries a runner or a
    scheduler — without constructing anything, so asking it during a projection
    has no side effect on the rig.
    """
    try:
        syringe = manager.get("syringe")
    except Exception:
        return False
    return (getattr(syringe, "purge_runner", None) is not None
            or getattr(syringe, "purge_scheduler", None) is not None)


# ── Projection ───────────────────────────────────────────────────────────────

def _task_catalog_or_none():
    """The bench task catalog for the digest's projection, or None when absent.

    Deliberately softer than :func:`_project`'s load, which lets a
    ``PlanCompileError`` refuse the launch. That refusal has already happened by
    the time the digest is built, so a failure here can only mean the catalog
    became unreadable in between — and costs the projection *row*, not the run.
    """
    from softae.config import loader
    from softae.core.task_catalog import TaskCatalog

    try:
        return TaskCatalog.load_toml(loader.tasks_toml_path())
    except Exception:
        return None


def _project(spec, manager, *, assume_yes: bool, store=None) -> bool:
    """Print the duration/stock projection; stop on a predicted shortfall."""
    from softae.config import loader
    from softae.core.deposition_recipe import PlanCompileError
    from softae.core.preflight import project_campaign
    from softae.core.purge import load_purge_settings
    from softae.core.task_catalog import TaskCatalog

    purge = load_purge_settings(store)
    # Bill purge consumption only when a purge can actually happen. The rate and
    # the attachment are two independent facts and the projection must read the
    # second, not assume it from the first.
    billed = _purge_is_attached(manager)
    try:
        catalog = TaskCatalog.load_toml(loader.tasks_toml_path())
        ledger = getattr(manager.get("syringe"), "reservoir_ledger", None)
        projection = project_campaign(
            spec, catalog=catalog, ledger=ledger,
            purge_uL_per_day=purge.uL_per_day() if billed else {})
    except PlanCompileError:
        # A named task the catalog lacks is a refusal, not a missing advisory:
        # every trial this campaign would build names it (Wave 1, T11.59).
        raise
    except Exception as exc:
        print(f"   (projection unavailable: {exc})")
        return True

    print()
    if billed or not purge.enabled:
        print(purge.describe())
    else:
        print("Anti-clog purging is configured but no scheduler is attached "
              "here — nothing will purge, so nothing is billed.")
    print(projection.describe())
    print()

    if projection.stock_sufficient is False:
        return _confirm("Declared stock will not cover the budget. Start anyway?",
                        assume_yes=assume_yes)
    return True


# ── Calibration freshness (advisory) ─────────────────────────────────────────

def _calibration_advisory(spec) -> None:
    """Report EIS calibration state for the channels this campaign declares.

    **Advisory only — never a stop.** With the shipped ``[eis] engine =
    "legacy"`` the commissioning constants are not applied to anything the
    campaign computes, so refusing to start over a missing short blank would
    block a run for a reason that does not bear on its numbers. It is printed
    because it *will* bear on them the moment the engine is flipped, and an
    operator deciding to flip it should not have to run a second command to
    find out which channels are uncommissioned.

    Reads exactly what ``softae-commission status`` reads —
    :func:`~softae.analysis.eis.calibration.resolve_calibration` on
    ``[eis.fixture] fixture_id`` — so the two surfaces cannot disagree. Read
    only: nothing here writes, derives or invalidates a calibration.

    The channels reported are the ones the **spec declares**; a board-aware
    campaign may allocate elsewhere on the same board, and a channel absent
    from the calibration is uncommissioned wherever it is used.
    """
    try:
        from softae.analysis.eis.calibration import (
            describe_or_absent,
            resolve_calibration,
        )
        from softae.analysis.eis.settings import eis_settings

        modality = getattr(getattr(spec, "measurement", None), "modality", "eis")
        if modality != "eis":
            return

        eis = eis_settings()
        fixture = eis.fixture.fixture_id or "default"
        calibration = resolve_calibration(fixture)
    except Exception as exc:  # noqa: BLE001 - an advisory never breaks preflight
        print(f"   (calibration state unavailable: {exc})")
        return

    measured = set(getattr(calibration, "channels_measured", ()) or ())
    assumed = set(getattr(calibration, "channels_assumed", ()) or ())
    channels = [int(c) for c in (getattr(spec, "channels", ()) or ())]
    uncalibrated = [c for c in channels if c not in measured and c not in assumed]
    inherited = [c for c in channels if c in assumed and c not in measured]

    print(f"EIS calibration [advisory] — fixture '{fixture}':")
    print(f"   {describe_or_absent(calibration)}")
    if uncalibrated:
        print("   uncalibrated channels: "
              + ", ".join(str(c) for c in uncalibrated))
    if inherited:
        print("   channels inheriting another channel's constants: "
              + ", ".join(str(c) for c in inherited))
    if channels and not uncalibrated and not inherited:
        print("   every declared channel was measured on this fixture.")
    # Which engine is running is printed via the settings' own rendered line
    # rather than by reading `[eis] engine` here. `analyze_spectrum` is the ONE
    # place that key is resolved (T2.6b / [a23]), and a second read — even one
    # that only formats a sentence — is how a second opinion starts.
    print(f"   {eis.describe()}")
    print("   [advisory] Commissioning constants are applied by the gated engine "
          "only, and nothing on this line ever stops a campaign.")
    print()


# ── The launch page ──────────────────────────────────────────────────────────

def campaign_launch_page(spec, manager, store, *, source: str, assume_yes: bool,
                         re_connection: str | None = None, projection_store=None):
    """Print the projection, the calibration advisory and the Final-Check; return the digest.

    The one page ``run``, ``check`` and the hand-cast chain
    (``softae-campaign-handcast run --campaign``) show, so none of them mirrors it.
    ``None`` when a projected stock shortfall was not accepted (``run`` declines). A
    ``PlanCompileError`` from the projection propagates: a named task the catalog
    lacks is a refusal. *projection_store* is the store whose purge overrides the
    projection bills (``run``: the run's; ``check``: none, the config's own).
    Asks nothing else and confirms nothing: the caller judges the digest.
    """
    from softae.core.final_check import build_final_check, render_final_check

    if not _project(spec, manager, assume_yes=assume_yes, store=projection_store):
        return None
    _calibration_advisory(spec)
    digest = build_final_check(spec, data_store=store, source=source,
                               task_catalog=_task_catalog_or_none(),
                               re_connection=re_connection)
    print(render_final_check(digest))
    return digest


# ── Commands ─────────────────────────────────────────────────────────────────

def _cmd_check(args) -> int:
    """Parse and project without touching hardware."""
    spec = load_campaign_spec(args.spec)
    print(f"Campaign '{spec.name}': {len(spec.parameter_space)} parameter(s), "
          f"budget {spec.budget}, channels {list(spec.channels)}")
    # The flag only: `check` asks nothing and opens nothing, the instrument included.
    chosen = _measure_temp(spec, None, args, ask=False, read=False)
    if isinstance(chosen, int):
        return chosen
    spec = chosen[0]

    from softae.drivers.mock_factory import create_mock_manager

    manager = create_mock_manager(config={})
    # Attached here too, so `check` projects the run that `run` would perform
    # rather than a purge-free variant of it.
    _attach_purge(manager, None)

    from softae.core.data_store import DataStore

    project = project_arg.given(args.project, absent_means=project_arg.UNCHECKED_ABSENT)
    store = DataStore(project) if project is not None else None
    try:
        # The same page `run` shows, and **no prompt**: `check` connects nothing
        # and moves nothing, so there is no launch here to decline.
        #
        # A BLOCK exits EXIT_DECLINED (operator ruling 2026-12-09), after the
        # whole page. A block is the one finding `run` refuses whatever is
        # answered (`confirm_final_check`), so a `check` that returned 0 on it
        # would tell a script the launch is clear when `run` is certain to say
        # no. 3, not 2: the spec parsed — the file and the bench disagree — and
        # 3 is what `run` and `py -m softae.core.final_check` return on the same
        # page. Warnings do not move the code; they are for a person to read.
        #
        # With no `--project` there is no store, and the digest says the board is
        # *unchecked* rather than clean — the absence is reported, not defaulted,
        # and it is a warning, so it does not move the code either.
        digest = campaign_launch_page(spec, manager, store, source=str(args.spec),
                                      assume_yes=True)

        if store is not None:
            from softae.core.campaign_resume import describe_resume, load_resume_plan

            plan = load_resume_plan(store, spec, strict=False)
            if plan is not None:
                print("A checkpoint exists for this campaign:")
                print(describe_resume(plan))
    finally:
        if store is not None:
            store.close()
    if digest.has_block:
        # Last, on stderr: the page above is unchanged, and a non-zero exit
        # must not be silent to someone reading only the end of the output.
        print(f"check: BLOCKED — {digest.n_block} BLOCK finding(s) on the Final "
              f"Check above; `run` would refuse this launch (exit {EXIT_DECLINED}).",
              file=sys.stderr)
        return EXIT_DECLINED
    return EXIT_OK


def _cmd_run(args) -> int:
    spec = load_campaign_spec(args.spec)

    from softae.core.autonomous_wiring import run_autonomous_campaign
    from softae.core.data_store import DataStore
    from softae.core.launch_jumper import record as record_jumper
    from softae.core.launch_temperature import checkpoint_run_id, record_pin
    from softae.core.reservoir import attach_reservoir_ledger
    # Local, not module-level, and that is load-bearing rather than style.
    # `autonomous_wiring` binds these at *import* time, so a monkeypatch applied
    # afterwards never reaches its copies; a local import re-resolves the name on
    # every call and does see one. That asymmetry is what makes this file's
    # liveness behaviour testable without real drivers — see the `_real_rig`
    # fixture in `tests/test_campaign_liveness_guard.py`.
    from softae.core.run_lock import (
        RunLockHeld,
        busy_rig_message,
        foreign_run_lock,
        held_run_lock,
        rig_is_simulated,
    )

    from softae.core.shutdown import (
        ParkGuard,
        detect_unfinished_runs,
        install_signal_park,
        park_on_shutdown,
        recover_from_unclean_shutdown,
    )

    # `InstrumentManager.from_config()` never existed — this raised AttributeError on
    # every non-mock invocation, so `softae-campaign run` has only ever worked with
    # --mock. `create_manager` is the factory the GUI uses. `mock=False` forces real
    # drivers and raises if they are unavailable, rather than the auto mode's silent
    # fall-back: a campaign that quietly ran on simulated instruments would record
    # fabricated spectra as real data.
    from softae.drivers.factory import create_manager

    manager = create_manager(mock=True if args.mock else False)

    # ── Liveness BEFORE recovery. This ordering is the fix — do not reorder. ──
    #
    # `detect_unfinished_runs` (below) is project-wide and cannot tell a *live*
    # run's row from a crashed one. Asked while another campaign is genuinely
    # running, it reads that campaign's own row, marks it `interrupted` and parks
    # the rig underneath it — killing the run it was meant to protect. Asking who
    # holds the rig first is what makes that unreachable: a live holder is
    # refused here and never reaches the recovery path at all.
    holder = foreign_run_lock()

    # Refused only when this run would itself claim the rig. `run_autonomous_campaign`
    # takes the lock under exactly this predicate (`autonomous_wiring.py`, "the rig is
    # claimed for the whole campaign"), so contention is defined in one place rather
    # than guessed at twice — and a `--mock` run, which claims nothing and moves
    # nothing, is not refused over hardware it will never touch.
    if holder is not None and not rig_is_simulated(manager):
        print(f"\n!! NOT STARTING '{spec.name}'\n\n"
              f"{busy_rig_message(holder, action='This campaign')}", flush=True)
        # EXIT_BUSY, not EXIT_DECLINED: nobody decided anything here, the rig was
        # simply occupied. A wrapper that retried an operator's "no" would be
        # overriding them; one that gives up on a collision loses the night.
        return EXIT_BUSY

    # ── The peek was a question. This is the answer being written down. ──────
    #
    # `foreign_run_lock` above takes nothing: it reads who holds the rig and
    # returns. So everything from here to `run_autonomous_campaign`'s own claim
    # — the store, the ledgers, the head gate, and `connect_all`, which opens the
    # real ports — used to run **unclaimed**. A second launcher started inside
    # that window passed its own peek for the same reason this one did (nobody
    # had claimed anything yet) and both reached the hardware. Claiming here
    # closes the window at the end it opens.
    #
    # Deliberately the *same* mechanism `autonomous_wiring` takes later, not a
    # second one beside it. `acquire_run_lock` is re-entrant for the process that
    # already holds the lock (`tests/test_run_lock.py`) and neither call passes a
    # scope, so both resolve to `DEFAULT_SCOPE` and the later claim is a harmless
    # no-op rather than a deadlock. The price is that `autonomous_wiring`'s
    # richer `campaign:<name>:<run_id>` never reaches the file — a re-entrant
    # acquire keeps the first claim's `what` — and that is accepted: the run id
    # does not exist yet here (`start_run` mints it), and holding the rig from
    # the start of the window is worth more than a better string describing a
    # claim taken too late.
    rig_claim = ExitStack()
    if not rig_is_simulated(manager):
        try:
            rig_claim.enter_context(held_run_lock(what=f"campaign:{spec.name}"))
        except RunLockHeld as busy:
            # The peek narrows this race; only the exclusive create closes it.
            # Same message, same exit code: from the operator's side this is the
            # peek's refusal reached a few milliseconds later, and two wordings
            # for one situation is how a wrapper learns to parse stdout.
            print(f"\n!! NOT STARTING '{spec.name}'\n\n"
                  f"{busy_rig_message(busy.lock, action='This campaign')}",
                  flush=True)
            return EXIT_BUSY

    try:
        # `--project` is required by the parser for `run`/`resume`, so the store is
        # never None here — the campaign always has somewhere to record what it did.
        # `main` refuses a blank one first; this raises for a direct caller.
        store = DataStore(project_arg.given(args.project, absent_means=None))
        attach_reservoir_ledger(manager, store)

        # Same choke point as the stock ledger, for the same reason: every dispense
        # the campaign makes must reset that line's purge timer, or the harness pays
        # the full idle rate for lines the run had just used itself.
        _attach_purge(manager, store)

        guard = ParkGuard(manager, on_park=_report_park)
    except BaseException:
        # Nothing below has started, so there is nothing else to unwind — but the
        # claim is already held, and `_cmd_run` is called in-process (every test
        # here does), where a leaked lock outlives the failure and refuses the
        # next caller for the life of the interpreter.
        rig_claim.close()
        raise

    try:
        head = _register_head_state(manager, args)
        if head is None:
            return EXIT_DECLINED
        earlier = checkpoint_run_id(store, spec.name) if args.resume else None
        jumper = _jumper_answer(args, previous=_earlier_jumper(store, earlier))
        if jumper is None:
            return EXIT_DECLINED
        # Before the projection, so the page and its y/N show the value that runs.
        # On resume the default is the checkpointed run's own pin.
        pinned = _earlier_pin(store, earlier, "resume") if args.resume else None
        chosen = _measure_temp(spec, manager, args, pinned=pinned)
        if isinstance(chosen, int):
            return chosen
        spec, measure_temp = chosen

        # The last thing before anything connects: what the file intends, beside
        # what the bench holds. Sited here because the digest needs the store,
        # which is opened above — and the rig claim is already held, which is
        # safe rather than awkward: `finally: rig_claim.close()` hands it back on
        # this return, so a declined launch occupies the rig for the length of
        # one prompt and nothing else.
        from softae.core.final_check import confirm_final_check

        _digest = campaign_launch_page(spec, manager, store, source=str(args.spec),
                                       assume_yes=args.yes, re_connection=jumper.label,
                                       projection_store=store)
        if _digest is None or not confirm_final_check(_digest, assume_yes=args.yes):
            return EXIT_DECLINED

        # Queried before anything connects so the operator is told early, but
        # acted on after (see `_go`): a park needs live sessions.
        #
        # Skipped outright while another process holds the rig. Only a *real* run
        # is refused above, so this is reachable on the `--mock` path — where the
        # rig is not at stake but the DataStore still is: `record_unclean_shutdown`
        # would mark the live campaign's row `interrupted`, and a simulated run
        # corrupts a real run's record just as thoroughly as a real one would.
        #
        # Deferring loses nothing. The unfinished row is durable and never clears
        # itself, so a genuinely crashed run is still detected and parked at the
        # next launch that is not racing a live campaign.
        unfinished = None if holder is not None else detect_unfinished_runs(store)
        if holder is not None:
            print(f"\n   skipping unclean-shutdown recovery — {holder.describe()}\n"
                  "   Unfinished runs are durable; they will be handled at the "
                  "next launch.", flush=True)
        if unfinished:
            print(f"\n!! PREVIOUS SESSION DID NOT FINISH\n   "
                  f"{unfinished.describe()}", flush=True)

        print(f"Starting '{spec.name}'"
              f"{' (resuming)' if args.resume else ''}...", flush=True)

        def _on_event(event: dict[str, Any]) -> None:
            """``_emit``, plus the head registration, the measurement-temperature
            pin, the RE-jumper declaration and a one-time pointer at the durable
            transcript.

            Printed at ``run_started`` rather than at the end so it survives the
            exits that matter: an operator who comes back to a killed process
            still has the path in the terminal scrollback, and the file itself
            still has everything the campaign got to say before it died.
            """
            _emit(event)
            if event.get("type") == "run_started":
                run_dir = store.run_dir(str(event.get("run_id")))
                _record_head_registration(run_dir, head)
                record_pin(run_dir, measure_temp)
                record_jumper(run_dir, jumper)
                print(f"   transcript: {run_dir / EVENTS_FILENAME}", flush=True)

        async def _go():
            await manager.connect_all()
            try:
                if unfinished:
                    # Sited here, not before `connect_all`, because `safe_park`
                    # skips every instrument that is not `is_connected` — a
                    # recovery park issued earlier would record four skips and
                    # move nothing.
                    recover_from_unclean_shutdown(
                        manager, store, unfinished=unfinished, report=print)
                return await run_autonomous_campaign(
                    spec,
                    manager=manager,
                    data_store=store,
                    on_event=_on_event,
                    # Headless gates default to the safe answer: never swap a
                    # plate nobody is there to change, never re-cast a used well.
                    on_board_exchange=None,
                    on_board_check=None,
                    resume=bool(args.resume),
                    re_connection=jumper.label,
                )
            except BaseException:
                # The campaign parks in its own catch-all, and the guard makes
                # this a no-op when it did. It is here for the exits that never
                # reached the campaign at all — a signal during `connect_all`,
                # the recovery park raising — because the very next statement
                # disconnects, and after that a park is impossible rather than
                # merely late.
                park_on_shutdown(manager, "campaign CLI unwinding")
                raise
            finally:
                # Last, always: `safe_park` needs these sessions open, so every
                # park decision above has to have been made by now.
                await manager.disconnect_all()

        with install_signal_park(guard):
            result = asyncio.run(_go())
    except SpecLoadError:
        raise
    except KeyboardInterrupt:
        print(f"\nInterrupted — {guard.describe()}.")
        print("The checkpoint is retained; resume with `softae-campaign resume`.")
        return EXIT_FAILED
    finally:
        store.close()
        # Last of all, after the store: the claim has to outlive every path that
        # can still touch the rig or the run's record, and `_go`'s own teardown
        # (`disconnect_all`) is inside it. Handing the rig to the next process
        # before that finishes is the window the lock exists to close.
        rig_claim.close()

    print()
    print(f"{result.final_state}: {result.n_trials} trial(s)")
    if result.best_params is not None:
        print(f"best {result.best_objective:.6g} at {_fmt(result.best_params)}")
    if result.park_reason:
        print(f"PARKED: {result.park_reason}")
    # Zero means "ended on purpose", which a park is not. `_park` leaves the loop
    # in STOPPED — the same state a clean stop leaves — so state alone reported a
    # 3 a.m. hard-fault park as success and contradicted this CLI's own header.
    #
    # Character for character the predicate `run_autonomous_campaign` uses to
    # decide whether to drop the checkpoint, so the CLI and the checkpoint cannot
    # come to disagree about what "on purpose" means. That is why `park_reason`
    # disqualifies a CONVERGED run too: a campaign that converged *and* parked
    # keeps its checkpoint, and a run whose checkpoint was worth keeping did not
    # finish.
    ended_on_purpose = (
        result.final_state in ("CONVERGED", "STOPPED") and not result.park_reason
    )
    return EXIT_OK if ended_on_purpose else EXIT_FAILED


# ── Controlling a campaign that is already running ───────────────────────────

def _running_campaign_run_dir() -> "tuple[str | None, str]":
    """Where the live campaign's sidecars are, or why we cannot say.

    The decision itself is :func:`softae.core.campaign_discovery.find_running_campaign`,
    shared with the GUI's Pause/Abort buttons so the two surfaces cannot come to
    disagree about what "no campaign to control" means. This wrapper is the
    tuple shape this module's caller already reads.
    """
    from softae.core.campaign_discovery import find_running_campaign

    target = find_running_campaign()
    return target.run_dir, target.detail


def _cmd_control(args) -> int:
    """Ask a running campaign to pause, resume, or abort.

    This process drives **nothing**. It writes one small file into the run
    directory and returns; the campaign that owns the rig reads it on its own
    poll and acts inside its own process, where the instruments are. That is the
    whole reason the channel is a file: terminating the other process instead
    would be exactly the un-parked death this is here to avoid.
    """
    from softae.core.campaign_discovery import (
        KIND_NOUNS,
        find_running_campaign,
        latency_notes,
    )
    from softae.core.campaign_events import write_control_request

    run_dir = args.run_dir
    kind = _run_dir_kind(run_dir) if run_dir else ""
    if not run_dir:
        target = find_running_campaign()
        run_dir, detail, kind = target.run_dir, target.detail, target.kind
        if run_dir is None:
            print(f"No campaign to control: {detail}", file=sys.stderr)
            print("Pass --run-dir <project>/runs/<run_id> to name one explicitly.",
                  file=sys.stderr)
            return EXIT_USAGE
        print(f"   {KIND_NOUNS.get(kind, 'campaign')}: {detail}", flush=True)

    import os

    request = write_control_request(
        run_dir,
        args.action,
        reason=args.reason or "",
        requested_by=f"softae-campaign control (pid {os.getpid()})",
    )
    print(f"{args.action} requested (seq {request.seq}) -> "
          f"{run_dir}/control.json", flush=True)
    # Said plainly, because the latency is not uniform and promising that it is
    # would be the wrong kind of reassurance (R3). One string per action and per
    # run kind, shared with the GUI's button tooltips: an operator must not be told
    # two different things about what Pause guarantees depending on which surface
    # they used — nor be promised a checkpoint a read does not keep.
    note = latency_notes(kind or "campaign").get(args.action)
    if note:
        print(f"   {note}", flush=True)
    return EXIT_OK


def _run_dir_kind(run_dir: str) -> str:
    """The controllable kind of an explicitly named run directory, ``""`` if unknown.

    Read from the run's own ``run_started`` ``mode`` (adopt and hand-cast runs write
    it); a campaign's carries none, and an unreadable transcript is unknown — both
    fall back to the campaign's sentences, which is what ``--run-dir`` always printed.
    """
    from softae.core.campaign_discovery import CONTROLLABLE_KINDS
    from softae.core.campaign_events import read_events

    try:
        events = read_events(run_dir)[0]
    except Exception:  # noqa: BLE001 - unknown, not an error: the request still goes
        return ""
    mode = next((e.get("mode") for e in events if e.get("type") == "run_started"), None)
    return mode if mode in CONTROLLABLE_KINDS else ""


# ── Entry point ──────────────────────────────────────────────────────────────

def _refuse_mock_into_production(args) -> "int | None":
    """``EXIT_USAGE`` after one stderr line when ``run --mock`` (or ``resume --mock``)
    names the production store; ``None`` otherwise.

    A simulated campaign writes spectra and DOE rows tagged exactly like real ones,
    so in the production store nothing would mark them as simulated. Only the store
    itself is refused: ``<project_dir>/mock`` and every other directory pass. A
    production path that cannot be read refuses too, because "could not check"
    must not be spelled like "not production".
    """
    if args.command != "run" or not getattr(args, "mock", False):
        return None
    from softae.config import loader

    given = project_arg.given(args.project, absent_means=None)
    try:
        production = loader.data_project_dir()
    except Exception as exc:  # noqa: BLE001 - any failure here is "could not check"
        print(f"--mock --project {given}: [data] project_dir could not be read "
              f"({exc}), so this cannot be shown not to be the production store; "
              "refused rather than assumed.", file=sys.stderr)
        return EXIT_USAGE
    try:
        same = project_arg.same_project(given, production)
    except Exception as exc:  # noqa: BLE001 - any failure here is "could not check"
        print(f"--mock --project {given}: could not be compared with the production "
              f"store ([data] project_dir {production}) ({exc}), so this cannot be "
              "shown not to be it; refused rather than assumed.", file=sys.stderr)
        return EXIT_USAGE
    if not same:
        return None
    print(f"--mock --project {given}: that is the production store ([data] "
          "project_dir); a simulated campaign would write rows there that nothing "
          f"marks as simulated. Use --project {project_arg.mock_subdir(production)}.",
          file=sys.stderr)
    return EXIT_USAGE


def add_measure_temp_flag(parser: argparse.ArgumentParser) -> None:
    """``--measure-temp-c``: shared by every route that measures (campaign, adopt, hand-cast)."""
    parser.add_argument(
        "--measure-temp-c", type=float, default=None, metavar="C",
        help="measurement temperature: replaces every stage setpoint in the spec "
             "(never the cure); at a terminal it is the prompt's default")


def add_jumper_flags(parser: argparse.ArgumentParser) -> None:
    """``--re-tied`` / ``--re-untied``: shared by every route that measures on the rig."""
    from softae.core.launch_jumper import FLAG_TIED, FLAG_UNTIED

    group = parser.add_mutually_exclusive_group()
    group.add_argument(FLAG_TIED, action="store_true",
                       help="RE is tied to CE (jumper on); at a terminal it is the "
                            "prompt's default, and without one it is the answer: a "
                            "launch that would ask refuses if neither this nor "
                            f"{FLAG_UNTIED} is given")
    group.add_argument(FLAG_UNTIED, action="store_true",
                       help="RE is not tied to CE (jumper off; the film closes the loop)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="softae-campaign",
        description="Run an autonomous deposition campaign without a GUI.",
    )
    add_verbosity_flag(p)
    sub = p.add_subparsers(dest="command", required=True)

    def _common(sp, *, project_required: bool):
        sp.add_argument("spec", help="campaign spec (.toml)")
        # Required to *run*, optional to `check`. A campaign without a store
        # records no measurements, writes no checkpoint, and so cannot be
        # resumed — the run happens and the evidence of it does not. `check`
        # runs nothing and so needs nowhere to put it.
        sp.add_argument("--project", required=project_required,
                        help="project directory for the data store"
                             + ("" if project_required else " (optional)"))
        return sp

    chk = _common(sub.add_parser("check", help="parse and project; run nothing"),
                  project_required=False)
    add_measure_temp_flag(chk)

    run = _common(sub.add_parser("run", help="run the campaign"),
                  project_required=True)
    run.add_argument("--yes", "-y", action="store_true",
                     help="pre-approve prompts (required when not on a terminal)")
    run.add_argument("--resume", action="store_true",
                     help="continue this campaign's saved checkpoint")
    run.add_argument("--mock", action="store_true",
                     help="run against mock instruments; refused when --project is "
                          "[data] project_dir, so name its mock subfolder")
    head = run.add_mutually_exclusive_group()
    head.add_argument("--head-up", action="store_true",
                      help="dispenser head is raised")
    head.add_argument("--head-down", action="store_true",
                      help="dispenser head is lowered")
    add_jumper_flags(run)
    add_measure_temp_flag(run)

    res = _common(sub.add_parser("resume", help="alias for `run --resume`"),
                  project_required=True)
    res.add_argument("--yes", "-y", action="store_true")
    res.add_argument("--mock", action="store_true")
    add_measure_temp_flag(res)
    rhead = res.add_mutually_exclusive_group()
    rhead.add_argument("--head-up", action="store_true")
    rhead.add_argument("--head-down", action="store_true")
    add_jumper_flags(res)

    # A subcommand with an action argument rather than three top-level verbs:
    # `resume` is already taken here and means "continue a saved checkpoint",
    # which is a different thing from leaving a pause. Two meanings on one verb
    # is a collision nobody would forgive at 3 a.m.
    ctl = sub.add_parser(
        "control", help="pause / resume / abort a campaign already running")
    ctl.add_argument("action", choices=("pause", "resume", "abort"))
    ctl.add_argument("--run-dir", default=None,
                     help="the campaign's run directory (default: read it from "
                          "the rig lock)")
    ctl.add_argument("--reason", default=None,
                     help="recorded verbatim in the campaign's transcript and, "
                          "for abort, in its park alert")

    # Also on every subcommand, not only the top level: `-v` after the verb is
    # the spelling an operator reaches for, and a subparser would otherwise
    # reject it. `add_verbosity_flag`'s `default=argparse.SUPPRESS` is what
    # keeps the outer `-v` from being overwritten by the inner default.
    for parser in (chk, run, res, ctl):
        add_verbosity_flag(parser)
    return p


def main(argv: "list[str] | None" = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    # Before dispatch, so every subcommand is covered and there is exactly one
    # place the level is decided. Without it this entry point inherits
    # structlog's default PrintLogger and prints every level — the RH
    # controller's `rh_duty_sent` on each control update, for the whole run.
    configure_logging(getattr(args, "verbose", False))
    if args.command == "resume":
        args.resume = True
        args.command = "run"
    # Before the spec, the manager, the rig peek and claim, every prompt and every
    # store, on every subcommand that takes --project (`check` included).
    project_arg.given_or_exit(
        getattr(args, "project", None), exit_code=EXIT_USAGE,
        absent_means=None if args.command == "run" else project_arg.UNCHECKED_ABSENT)
    refused = _refuse_mock_into_production(args)
    if refused is not None:
        return refused

    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "control":
            return _cmd_control(args)
        return _cmd_run(args)
    except SpecLoadError as exc:
        print(f"Spec error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - top-level CLI boundary
        print(f"Campaign failed: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
