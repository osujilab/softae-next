"""``softae-campaign-handcast`` — register hand-cast wells and read them.

    python -m softae.tools.campaign_handcast plan    <sheet.toml> --project <dir>
        [--route measure|run]
    python -m softae.tools.campaign_handcast measure <sheet.toml> --project <dir>
        [--head-up|--head-down] [--yes] [--mock]
    python -m softae.tools.campaign_handcast read    <sheet.toml> --project <dir> --run <run A>
        [--head-up|--head-down] [--yes] [--mock] [--anneal-ended-utc ISO] [--anneal-note TEXT]
    python -m softae.tools.campaign_handcast run     ...   (build step 2: refuses, exit 3)

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §7 (rulings 2026-12-14). The
work is :mod:`softae.core.campaign_handcast`; ``measure`` and ``read`` follow
``softae-campaign-adopt run``'s order of operations: liveness peek → rig claim →
store → park guard → plan (refusals) → head (``softae-campaign``'s flag semantics,
Q4) → Final-Check page and confirmation → unclean-shutdown detection → connect →
recovery park → the work → disconnect → release.

Exit codes are ``softae-campaign``'s: 0 ok · 1 parked, failed or partial · 2 usage
(unreadable sheet, spec error, ``--mock`` into the production store) · 3 declined or
refused · 4 rig busy.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core import project_arg
from softae.core.campaign_handcast_plan import (
    ROUTE_MEASURE,
    ROUTE_RUN,
    handcast_final_check,
    plan_handcast,
)
from softae.core.campaign_spec_io import SpecLoadError
from softae.core.handcast_sheet import load_sheet
from softae.tools import add_verbosity_flag, configure_logging, use_utf8_console
from softae.tools.campaign import (
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    _refuse_mock_into_production,
    _register_head_state,
    _report_park,
)
from softae.tools.campaign_adopt import _on_event_printer, _rig_busy, _unfinished_runs


def _printer(store: Any, head: dict[str, Any]):
    """Adopt's event printer, except ``suggestion``: a hand-cast ratio may be ``None``
    (ruling Q3), which ``tools.campaign._fmt`` cannot format (it floats every value)."""
    shared = _on_event_printer(store, head)

    def _on_event(event: dict[str, Any]) -> None:
        if event.get("type") != "suggestion":
            return shared(event)
        params = ", ".join(f"{k}={'—' if v is None else f'{v:g}'}"
                           for k, v in (event.get("params") or {}).items())
        print(f"  [{event.get('iteration')}] registered {params}", flush=True)
    return _on_event


def _default_route(sheet: Any) -> str:
    return ROUTE_MEASURE if sheet.anneal is not None else ROUTE_RUN


def _page(plan: Any) -> str:
    from softae.core.final_check import render_final_check

    return f"{plan.describe()}\n\n{render_final_check(plan.final_check)}"


def _cmd_plan(args: Any) -> int:
    """Open nothing, write nothing: print what ``measure`` would do.

    The store must already exist: ``DataStore(...)`` creates a missing project's
    directories and database, so a mistyped ``--project`` is refused here instead.
    (``run_summary_sources.connect_ro`` is a raw read-only connection, not the
    ``DataStore`` API the plan reads through, so it cannot stand in.)
    """
    from softae.core.data_store import DataStore
    from softae.core.run_summary_sources import store_path

    sheet = load_sheet(args.sheet)
    project = project_arg.given(args.project, absent_means=None)
    if not store_path(project).is_file():
        print(f"No data store at {store_path(project)}: --project must name an existing "
              "project (plan creates nothing).", file=sys.stderr)
        return EXIT_USAGE
    with DataStore(project) as store:
        plan = plan_handcast(sheet, store, route=args.route or _default_route(sheet))
    print(_page(plan))
    return EXIT_OK if plan.ok and not plan.final_check.has_block else EXIT_DECLINED


def _cmd_run(args: Any) -> int:
    """Build step 2 is not built: the plan names why, and nothing is opened."""
    args.route = ROUTE_RUN
    return _cmd_plan(args)


def _prepare(args: Any, sheet: Any, store: Any, manager: Any) -> tuple[Any, Any]:
    """``(plan, head)`` for the verb, or ``(None, exit code)`` after printing why not."""
    if args.command == "measure":
        plan = plan_handcast(sheet, store, route=ROUTE_MEASURE)
        print(_page(plan))
        fc = plan.final_check
    else:
        from softae.core.final_check import render_final_check

        plan = core.plan_read(sheet, store, args.run, anneal_ended_utc=args.anneal_ended_utc,
                              anneal_note=args.anneal_note)
        fc = handcast_final_check(sheet.spec, store, str(sheet.path))
        print(f"{plan.describe()}\n   settle-excluded reference wells: "
              f"{sorted(sheet.reference_channels) or 'none'}\n\n{render_final_check(fc)}")
    if not plan.ok:
        return None, EXIT_USAGE if getattr(plan, "run_unknown", False) else EXIT_DECLINED
    head = _register_head_state(manager, args)
    if head is None:
        return None, EXIT_DECLINED
    from softae.core.final_check import confirm_final_check

    if fc.has_block or not confirm_final_check(fc, assume_yes=args.yes):
        return None, EXIT_DECLINED
    return plan, head


async def _on_rig(manager: Any, store: Any, sheet: Any, plan: Any, head: dict[str, Any],
                  unfinished: Any, command: str) -> Any:
    """Connect → recovery park → run A and/or run B → disconnect.

    Parks on any unwind EXCEPT a run-A failure or a run-B plan refusal: neither has
    moved anything, and a park would change conditions the operator set by hand.
    """
    from softae.core.shutdown import park_on_shutdown, recover_from_unclean_shutdown

    sleep, now = adopt.settle_clock()
    await manager.connect_all()
    try:
        if unfinished:
            recover_from_unclean_shutdown(manager, store, unfinished=unfinished, report=print)
        printer = _printer(store, head)
        if command == "measure":
            return await core.run_handcast(plan, manager=manager, data_store=store,
                                           on_event=printer, sleep=sleep, now=now)
        result = await core.run_read(sheet, plan, manager=manager, data_store=store,
                                     on_event=printer, sleep=sleep, now=now)
        return core.HandcastResult(run_a=plan.dead_run_id, adoption=result)
    except (core.RegistrationFailed, core.HandcastReadRefused):
        raise
    except BaseException:
        park_on_shutdown(manager, "campaign handcast CLI unwinding")
        raise
    finally:
        await manager.disconnect_all()


def _cmd_rig(args: Any) -> int:
    """``measure`` and ``read``: the one path that opens the rig."""
    sheet = load_sheet(args.sheet)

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
    holder = foreign_run_lock()
    if holder is not None and not rig_is_simulated(manager):
        return _rig_busy(holder)
    rig_claim = ExitStack()
    if not rig_is_simulated(manager):
        try:
            rig_claim.enter_context(held_run_lock(what=f"campaign_handcast:{sheet.spec.name}"))
        except RunLockHeld as busy:
            return _rig_busy(busy.lock)
    try:
        store = DataStore(project_arg.given(args.project, absent_means=None))
        guard = ParkGuard(manager, on_park=_report_park)
    except BaseException:
        rig_claim.close()
        raise
    try:
        plan, head = _prepare(args, sheet, store, manager)
        if plan is None:
            return head
        unfinished = _unfinished_runs(store, holder)
        with install_signal_park(guard):
            result = asyncio.run(_on_rig(manager, store, sheet, plan, head, unfinished,
                                         args.command))
    except KeyboardInterrupt:
        print(f"\nInterrupted — {guard.describe()}.")
        return EXIT_FAILED
    except core.RegistrationFailed as exc:
        print(f"\n!! {exc}\n   Nothing moved and the rig was NOT parked; run A is closed "
              "'error'. Wells it registered before failing stay occupied: check "
              "the board's occupancy before re-running measure.")
        return EXIT_FAILED
    except core.HandcastReadRefused as exc:
        print(f"\n!! Run A {exc.run_a} registered the wells, but the read was refused:\n"
              f"   {exc}\n   Fix it, then: softae-campaign-handcast read {args.sheet} "
              f"--project {args.project} --run {exc.run_a}")
        return EXIT_DECLINED
    except adopt.ConditionsNotReached as exc:
        run_a = (plan.dead_run_id if args.command == "read" else
                 max((r["run_id"] for r in store.query_runs(campaign=sheet.spec.name)
                      if r.get("workflow_mode") == core.HANDCAST_MODE), default="<run A>"))
        print(f"\n!! PARKED: conditions not reached — {exc}\n   The wells are registered "
              f"and untouched; finish with: softae-campaign-handcast read {args.sheet} "
              f"--project {args.project} --run {run_a}")
        return EXIT_FAILED
    finally:
        store.close()
        rig_claim.close()
    status = result.adoption.status
    print(f"\nrun A {result.run_a}; run B {result.adoption.run_id}: {status}, "
          f"{result.adoption.n_measured} of {len(result.adoption.by_channel)} measured")
    return EXIT_OK if status == "done" else EXIT_FAILED


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="softae-campaign-handcast",
                                description="Register hand-cast wells and read them.")
    add_verbosity_flag(p)
    sub = p.add_subparsers(dest="command", required=True)
    verbs = {"plan": "print what `measure` would do; open and write nothing",
             "measure": "register the wells (run A), then settle and read them (run B)",
             "read": "settle and read the wells of a registered run A (recovery)",
             "run": "anneal on the rig, then read (build step 2: not built, refuses)"}
    for name, helptext in verbs.items():
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("sheet", help="the hand-cast sheet (.toml)")
        sp.add_argument("--project", required=True, help="project directory (data store)")
        add_verbosity_flag(sp)
        if name == "plan":
            sp.add_argument("--route", choices=(ROUTE_MEASURE, ROUTE_RUN), default=None,
                            help="default: measure if [handcast.anneal] is present, else run")
            continue
        head = sp.add_mutually_exclusive_group()
        head.add_argument("--head-up", action="store_true", help="dispenser head is raised")
        head.add_argument("--head-down", action="store_true", help="dispenser head is lowered")
        sp.add_argument("--yes", "-y", action="store_true",
                        help="pre-approve the confirmation (BLOCKs still refuse)")
        sp.add_argument("--mock", action="store_true",
                        help="mock instruments; refused against [data] project_dir")
        if name == "read":
            sp.add_argument("--run", required=True, help="run id of run A")
            sp.add_argument("--anneal-ended-utc", default=None,
                            help="correct the anneal END (ISO; UTC if no offset)")
            sp.add_argument("--anneal-note", default=None, help="text for the anneal record")
    return p


def main(argv: "list[str] | None" = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    project_arg.given_or_exit(args.project, exit_code=EXIT_USAGE, absent_means=None)
    if getattr(args, "mock", False):
        # `_refuse_mock_into_production` guards the verb named "run"; every verb here
        # that opens a rig writes the same rows, so each is checked as one.
        refused = _refuse_mock_into_production(
            SimpleNamespace(command="run", mock=True, project=args.project))
        if refused is not None:
            return refused
    commands = {"plan": _cmd_plan, "run": _cmd_run, "measure": _cmd_rig, "read": _cmd_rig}
    try:
        return commands[args.command](args)
    except SpecLoadError as exc:
        print(f"Sheet error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - top-level CLI boundary
        print(f"Campaign handcast failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
