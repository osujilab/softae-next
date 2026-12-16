"""``softae-campaign-adopt`` — read the cast wells of an interrupted campaign run.

    python -m softae.tools.campaign_adopt plan <spec.toml> --project <dir> --run <run_id>
        [--anneal-ended-utc <ISO>] [--anneal-note <text>]
    python -m softae.tools.campaign_adopt run  <spec.toml> --project <dir> --run <run_id>
        [--mock] [--yes] [--re-tied|--re-untied] [--anneal-ended-utc <ISO>] [--anneal-note <text>]

Spec: ``docs/SubAgent docs/campaign_adopt_spec.md`` (RULED 2026-12-10: no anneal).
The work is :mod:`softae.core.campaign_adopt`; this file is the operator surface,
and its ``run`` keeps ``softae-campaign run``'s gates
(:func:`softae.tools.campaign._cmd_run`) but in its own order — the measurement
temperature comes BEFORE the head question here, because the printed plan must
carry it: liveness peek → rig claim → store → park guard → plan built (a refusing
plan is printed and ends it, nothing read or asked) → measurement temperature
(stage read, prompt;
``--measure-temp-c``; default the interrupted run's pin) → plan printed →
head-line prime, head question → RE-to-CE jumper question (the flag is its
default; ``--mock`` asks neither) → confirmation → unclean-shutdown detection →
connect → recovery park → the work → disconnect → release.

Exit codes are ``softae-campaign``'s: 0 ok · 1 parked or failed · 2 usage/spec
error (an unknown run id included) · 3 declined or refused · 4 rig busy.

Deliberately absent: an anneal step or flag (ruled out), ``--head-up/--head-down``
(the head is asked at the terminal, never taken from a flag), the stock projection
(nothing is dispensed) and the Final-Check page (it BLOCKs on already-cast wells,
which is the whole premise here).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

from softae.core import campaign_adopt as core
from softae.core import project_arg
from softae.core.campaign_events import EVENTS_FILENAME
from softae.core.campaign_spec_io import SpecLoadError, load_campaign_spec
from softae.tools import add_verbosity_flag, configure_logging, use_utf8_console
from softae.tools.campaign import (
    EXIT_BUSY,
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    _calibration_advisory,
    _confirm,
    _earlier_jumper,
    _earlier_pin,
    _emit,
    _jumper_answer,
    _measure_temp,
    _record_head_registration,
    _refuse_mock_into_production,
    _register_head_state,
    _report_park,
    add_jumper_flags,
    add_measure_temp_flag,
)

#: Source of a launch answer ``--mock`` does not ask (head and RE jumper alike).
MOCK_NOT_ASKED = "mock (not asked)"

#: Adopt's own events worth a line on the terminal, beside ``_emit``'s.
_SHOWN = ("conditions_approach_started", "conditions_established",
          "conditions_approach_failed", "settle_verdict", "production_read_failed",
          "production_read_incomplete", "result_untold", "trial_unmeasured",
          core.ANNEAL_DEVIATION_EVENT, core.EXTRACTION_FAILED_EVENT)


def _on_event_printer(store: Any, head: dict[str, Any], pin: Any = None, *,
                      jumper: Any):
    """``_emit`` plus adopt's events; at ``run_started`` the head record, then the
    measurement-temperature pin (*pin*, a ``LaunchTemperature`` or ``None``), then
    the RE-jumper declaration (*jumper*, the launch's ``JumperAnswer``)."""
    from softae.core.launch_jumper import record as record_jumper
    from softae.core.launch_temperature import record_pin

    def _on_event(event: dict[str, Any]) -> None:
        _emit(event)
        etype = event.get("type")
        if etype in _SHOWN:
            print(f"   {etype}: {({k: v for k, v in event.items() if k != 'type'})}",
                  flush=True)
        if etype == "run_started":
            run_dir = store.run_dir(str(event.get("run_id")))
            _record_head_registration(run_dir, head)
            record_pin(run_dir, pin)
            record_jumper(run_dir, jumper)
            print(f"   transcript: {run_dir / EVENTS_FILENAME}", flush=True)
    return _on_event


def _plan(spec: Any, store: Any, args: Any) -> core.AdoptionPlan:
    return core.plan_adoption(spec, store, args.run,
                              anneal_ended_utc=args.anneal_ended_utc,
                              anneal_note=args.anneal_note)


def _plan_at_measure_temp(spec: Any, store: Any, manager: Any,
                          args: Any) -> tuple[Any, core.AdoptionPlan, Any] | int:
    """``(spec, plan, pin)`` with the measurement temperature chosen BEFORE the plan
    that is printed (spec §6a A1), so the plan and ``plan.conditions`` carry it; or
    an exit code. A plan that refuses is returned first, before anything is read or
    asked — whatever the temperature, it would refuse. The default is the
    interrupted run's pin; ``--mock`` is not asked, as its head is not.
    """
    plan = _plan(spec, store, args)                   # read-only; refuse before asking
    if not plan.ok:
        return spec, plan, None
    pinned = _earlier_pin(store, args.run, "adopt")
    chosen = _measure_temp(spec, manager, args, pinned=pinned, ask=not args.mock)
    if isinstance(chosen, int):
        return chosen
    chosen_spec, pin = chosen
    return (chosen_spec, plan if chosen_spec is spec else _plan(chosen_spec, store, args),
            pin)


def _refusal_code(plan: core.AdoptionPlan) -> int:
    return EXIT_USAGE if plan.run_unknown else EXIT_DECLINED


def _cmd_plan(args: Any) -> int:
    """Open nothing, write nothing: print what ``run`` would do."""
    from softae.core.data_store import DataStore

    spec = load_campaign_spec(args.spec)
    with DataStore(project_arg.given(args.project, absent_means=None)) as store:
        plan = _plan(spec, store, args)
    print(plan.describe())
    return EXIT_OK if plan.ok else _refusal_code(plan)


def _ask_head(manager: Any, mock: bool) -> dict[str, Any] | None:
    """The head belief, asked exactly as ``softae-campaign run`` asks it.

    Under ``--mock`` nothing is asked: the simulated head is registered raised and
    the record says it was not asked. Without a terminal the run is declined —
    ``_register_head_state``'s own message names ``softae-campaign``'s flags,
    which this command deliberately does not have, so the refusal is said here.
    """
    if mock:
        head = _register_head_state(manager, SimpleNamespace(head_up=True, head_down=False),
                                    ask_over_flag=False)
        return None if head is None else {**head, "source": MOCK_NOT_ASKED}
    if not sys.stdin or not sys.stdin.isatty():
        print("Head position unknown: run adopt from an interactive terminal — it asks "
              "the head state and takes no flag for it.")
        return None
    return _register_head_state(manager, SimpleNamespace(head_up=False, head_down=False))


def _rig_busy(lock: Any) -> int:
    """The one refusal for a taken rig, whether the peek or the claim found it."""
    from softae.core.run_lock import busy_rig_message

    print(f"\n!! NOT ADOPTING\n\n{busy_rig_message(lock, action='This adoption')}",
          flush=True)
    return EXIT_BUSY


def _ask_operator(plan: core.AdoptionPlan, spec: Any, manager: Any, args: Any,
                  store: Any) -> tuple[dict[str, Any], Any] | int:
    """Refusals, then the head question, then the RE jumper, then the confirmation:
    ``(head record, jumper answer)``, or an exit code.

    The jumper is asked as the head is: under ``--mock`` not at all (untied, or the
    flag, under the source ``mock (not asked)``); the interrupted run's declaration
    is shown, never the default (Q4).
    """
    print(plan.describe())
    if not plan.ok:
        return _refusal_code(plan)
    head = _ask_head(manager, bool(args.mock))
    if head is None:
        return EXIT_DECLINED
    jumper = _jumper_answer(args, previous=_earlier_jumper(store, args.run),
                            not_asked=MOCK_NOT_ASKED if args.mock else None)
    if jumper is None:
        return EXIT_DECLINED
    _calibration_advisory(spec)
    if not _confirm(f"Adopt {len(plan.wells)} well(s) of {plan.dead_run_id} and "
                    "settle + read them?", assume_yes=args.yes):
        return EXIT_DECLINED
    return head, jumper


def _unfinished_runs(store: Any, holder: Any) -> Any:
    """What unclean-shutdown recovery will finalize; none while another process holds the rig."""
    from softae.core.shutdown import detect_unfinished_runs

    if holder is not None:
        print(f"\n   skipping unclean-shutdown recovery — {holder.describe()}", flush=True)
        return None
    unfinished = detect_unfinished_runs(store)
    if unfinished:
        print(f"\n!! PREVIOUS SESSION DID NOT FINISH\n   {unfinished.describe()}", flush=True)
    return unfinished


async def _adopt_on_rig(manager: Any, store: Any, spec: Any, plan: core.AdoptionPlan,
                        head: dict[str, Any], unfinished: Any,
                        pin: Any = None, *, jumper: Any) -> core.AdoptionResult:
    """Connect → recovery park → the adoption → disconnect, parking on any unwind."""
    from softae.core.shutdown import park_on_shutdown, recover_from_unclean_shutdown

    sleep, now = core.settle_clock()
    await manager.connect_all()
    try:
        if unfinished:
            # Before the adoption, so its conditions step re-establishes
            # what this park's safe setpoint and dry purge took away.
            recover_from_unclean_shutdown(manager, store, unfinished=unfinished, report=print)
        return await core.run_adoption(
            spec, plan, manager=manager, data_store=store,
            on_event=_on_event_printer(store, head, pin, jumper=jumper), sleep=sleep,
            now=now, re_connection=jumper.label)
    except core.AdoptionAborted:
        raise                          # an operator's abort: run_adoption has parked
    except BaseException:
        park_on_shutdown(manager, "campaign adopt CLI unwinding")
        raise
    finally:
        await manager.disconnect_all()


def _cmd_run(args: Any) -> int:
    spec = load_campaign_spec(args.spec)

    from softae.core.data_store import DataStore
    from softae.core.run_lock import (
        RunLockHeld,
        foreign_run_lock,
        held_run_lock,
        rig_is_simulated,
    )
    from softae.core.shutdown import ParkGuard, install_signal_park
    from softae.drivers.factory import create_manager

    manager = create_manager(mock=bool(args.mock))
    # Liveness BEFORE recovery, then the claim, both before the store and the
    # connect: `softae-campaign run`'s order, and the order the rig-claim scan
    # (tests/test_rig_claim_coverage.py) reads in this function. A simulated rig
    # neither refuses nor claims.
    holder = foreign_run_lock()
    if holder is not None and not rig_is_simulated(manager):
        return _rig_busy(holder)
    rig_claim = ExitStack()
    if not rig_is_simulated(manager):
        try:
            rig_claim.enter_context(held_run_lock(what=f"campaign_adopt:{spec.name}"))
        except RunLockHeld as busy:      # the peek narrows the race; this closes it
            return _rig_busy(busy.lock)
    try:
        store = DataStore(project_arg.given(args.project, absent_means=None))
        guard = ParkGuard(manager, on_park=_report_park)
    except BaseException:
        rig_claim.close()
        raise

    try:
        prepared = _plan_at_measure_temp(spec, store, manager, args)
        if isinstance(prepared, int):
            return prepared
        spec, plan, pin = prepared
        answers = _ask_operator(plan, spec, manager, args, store)
        if isinstance(answers, int):
            return answers
        head, jumper = answers
        unfinished = _unfinished_runs(store, holder)
        with install_signal_park(guard):
            result = asyncio.run(_adopt_on_rig(manager, store, spec, plan, head, unfinished,
                                               pin, jumper=jumper))
    except SpecLoadError:
        raise
    except KeyboardInterrupt:
        print(f"\nInterrupted — {guard.describe()}. The wells are untouched; re-run "
              "adopt to read them.")
        return EXIT_FAILED
    except core.ConditionsNotReached as exc:
        print(f"\n!! PARKED: conditions not reached — {exc}\n   The adopted wells are "
              "untouched; re-run the same command once the chamber can get there.")
        return EXIT_FAILED
    except core.AdoptionAborted as exc:
        anneal = "".join(f' {flag} "{value}"' for flag, value in (
            ("--anneal-ended-utc", args.anneal_ended_utc), ("--anneal-note", args.anneal_note))
            if value)
        print(f"\n!! ABORTED by operator ({exc.reason}; at {exc.stage}). The rig was "
              f"parked.\n   Run {exc.run_id}: status {core.ABORTED_STATUS}; the adopted wells "
              f"are untouched.\n   Re-read with: softae-campaign-adopt run {args.spec} "
              f"--project {args.project} --run {exc.adopted_from}{anneal}")
        return EXIT_FAILED
    finally:
        store.close()
        rig_claim.close()

    print()
    print(f"{result.status}: {result.n_measured} of {len(plan.wells)} well(s) measured "
          f"in run {result.run_id}")
    return EXIT_OK if result.status == "done" else EXIT_FAILED


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="softae-campaign-adopt",
        description="Settle and read the cast wells of an interrupted campaign run.")
    add_verbosity_flag(p)
    sub = p.add_subparsers(dest="command", required=True)
    parsers = []
    for name, helptext in (("plan", "print what `run` would do; open and write nothing"),
                           ("run", "settle and read the adopted wells")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("spec", help="the interrupted run's campaign spec (.toml)")
        sp.add_argument("--project", required=True, help="project directory (data store)")
        sp.add_argument("--run", required=True, help="run id of the interrupted run")
        sp.add_argument("--anneal-ended-utc", default=None,
                        help="operator-reported end of the interrupted cure (ISO time, "
                             "UTC if no offset); without it the actual hold is unknown")
        sp.add_argument("--anneal-note", default=None,
                        help="free text recorded with the anneal record")
        add_verbosity_flag(sp)
        parsers.append(sp)
    parsers[1].add_argument("--yes", "-y", action="store_true",
                            help="pre-approve the confirmation (the head is still asked)")
    parsers[1].add_argument("--mock", action="store_true",
                            help="mock instruments; refused against [data] project_dir")
    add_measure_temp_flag(parsers[1])
    add_jumper_flags(parsers[1])
    return p


def main(argv: "list[str] | None" = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    project_arg.given_or_exit(args.project, exit_code=EXIT_USAGE, absent_means=None)
    if not getattr(args, "mock", False):
        args.mock = False
    refused = _refuse_mock_into_production(args)
    if refused is not None:
        return refused
    try:
        return _cmd_plan(args) if args.command == "plan" else _cmd_run(args)
    except SpecLoadError as exc:
        print(f"Spec error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - top-level CLI boundary
        print(f"Campaign adopt failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
