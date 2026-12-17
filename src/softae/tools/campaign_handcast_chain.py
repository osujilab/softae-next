"""``softae-campaign-handcast run|plan <sheet> --campaign <spec.toml>`` — the one-command chain.

``docs/SubAgent docs/handcast_single_read_spec.md`` §2.4. The work is
:mod:`softae.core.handcast_chain`; this is the terminal around it, entered from
:mod:`softae.tools.campaign_handcast` (whose ``_cmd_rig`` holds the one
``create_manager`` site, the rig claim, the store and the park guard — P0).

Order, once the rig is claimed: P1 the read-only preflight (every refusal and both
specs' checks: a refusal or a BLOCK prints the page and exits 3 with nothing asked
or touched) → P2 the measurement temperature, asked once, applied to BOTH specs
(the campaign's casting and anneal-rest setpoints, run B's conditions; never a
cure) → the preflight again at that temperature → P3 the page (chain layout and
sequence, the campaign's projection, calibration advisory and Final-Check, the
sheet's narrowed one) → the head question (once, campaign semantics) → the RE
jumper (once) → one confirmation → P4 unclean-shutdown detection, connect,
recovery park → the stages → disconnect. Head, pin and jumper are recorded in all
three runs.

Pause/Resume/Abort reach the live stage (:class:`~softae.core.handcast_chain.ChainControl`).
An operator's abort ends exit 1 with its own recovery line (``_aborted_recovery``): a
boundary abort is parked here, and that park is recorded in every run directory the
chain left (``_record_park``); run B's and the campaign's park themselves.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Any

from softae.core import campaign_adopt as adopt
from softae.core import campaign_handcast as core
from softae.core import handcast_chain as chain
from softae.core.campaign_spec_io import load_campaign_spec
from softae.tools.campaign import (
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    _attach_purge,
    _jumper_answer,
    _measure_temp,
    _register_head_state,
    campaign_launch_page,
)

#: Exceptions after which nothing is parked here: nothing moved (gate, run A, run B's
#: plan), or the stage already parked itself (a campaign loop park raises no
#: exception; run B parks before it raises an operator's ``AdoptionAborted``).
_NO_PARK = (chain.CampaignNotCured, chain.SourceGateRefused, core.RegistrationFailed,
            core.HandcastReadRefused, adopt.AdoptionAborted)


@dataclass
class ChainLaunch:
    """What P1-P3 settled: the plan at the measurement temperature, and the answers."""

    plan: chain.ChainPlan
    head: dict[str, Any]
    pin: Any
    jumper: Any


def claim_what(args: Any, sheet: Any) -> str:
    """P0: mint the chain id (kept on *args*) and spell the claim's ``what``."""
    args.chain_id = chain.mint_chain_id(sheet.spec.name)
    return chain.lock_label(chain.STAGE_PREFLIGHT, sheet_name=sheet.spec.name,
                            chain_id=args.chain_id)


def _flag_refusals(args: Any) -> tuple[str, ...]:
    out = []
    if getattr(args, "with_run", None):
        out.append("--with-run with --campaign: the chain passes its campaign run "
                   "in-process (two-command route: `measure --with-run`)")
    if getattr(args, "anneal_ended_utc", None):
        out.append("--anneal-ended-utc with --campaign: it corrects a FINISHED campaign "
                   "run's missing hold end (`measure --with-run ... --anneal-ended-utc`)")
    return tuple(out)


def _plan(args: Any, sheet: Any, store: Any, campaign_spec: Any) -> chain.ChainPlan:
    return chain.plan_chain(sheet, store, campaign_spec, chain_id=args.chain_id,
                            campaign_source=str(args.campaign),
                            extra_refusals=_flag_refusals(args))


def _at_measure_temp(args: Any, sheet: Any, campaign_spec: Any, manager: Any, *,
                     ask: bool = True, read: bool = True) -> tuple[Any, Any, Any] | int:
    """P2: ``(sheet, campaign spec, pin)`` at ONE temperature, or an exit code.

    Chosen against the sheet's spec, with the campaign's cure refused too (Q14), then
    substituted into the campaign's setpoints — casting, anneal rest, baseline.
    """
    from softae.core import launch_temperature as lt

    chosen = _measure_temp(sheet.spec, manager, args, ask=ask, read=read,
                           extra_cure=lt.cure_temperatures(campaign_spec))
    if isinstance(chosen, int):
        return chosen
    spec, pin = chosen
    if pin is not None:
        campaign_spec = lt.substitute_measure_temp(campaign_spec, pin.value_C)
    return (sheet if spec is sheet.spec else replace(sheet, spec=spec)), campaign_spec, pin


def _print_page(plan: chain.ChainPlan, manager: Any, store: Any, *, assume_yes: bool,
                projection_store: Any = None) -> Any:
    """P3, printed: the chain page, the campaign's launch page, the sheet's check.

    Returns the campaign's digest, or ``None`` when its projection was declined.
    """
    from softae.core.final_check import render_final_check

    print(plan.describe())
    print(f"\nCAMPAIGN '{plan.campaign_spec.name}':")
    digest = campaign_launch_page(plan.campaign_spec, manager, store,
                                  source=plan.campaign_source, assume_yes=assume_yes,
                                  projection_store=projection_store)
    print(f"\nHAND CAST '{plan.sheet.spec.name}':")
    print(render_final_check(plan.sheet_plan.final_check))
    return digest


def cmd_plan(args: Any, store: Any) -> int:
    """``plan <sheet> --campaign``: exactly the P1 + P3 page; no prompt, nothing written.

    The projection runs on a mock manager, as ``softae-campaign check`` does.
    """
    from softae.core.handcast_sheet import load_sheet
    from softae.drivers.mock_factory import create_mock_manager

    sheet = load_sheet(args.sheet)
    args.chain_id = chain.mint_chain_id(sheet.spec.name)
    campaign_spec = load_campaign_spec(args.campaign)
    chosen = _at_measure_temp(args, sheet, campaign_spec, None, ask=False, read=False)
    if isinstance(chosen, int):
        return chosen
    sheet, campaign_spec, _pin = chosen
    plan = _plan(args, sheet, store, campaign_spec)
    manager = create_mock_manager(config={})
    _attach_purge(manager, None)
    _print_page(plan, manager, store, assume_yes=True)
    return EXIT_OK if plan.ok else EXIT_DECLINED


def _prepare(args: Any, sheet: Any, store: Any, manager: Any) -> ChainLaunch | int:
    """P1-P3: a :class:`ChainLaunch`, or an exit code after printing why not."""
    from softae.core.final_check import (
        FinalCheck,
        confirm_final_check,
        re_connection_section,
        render_added_section,
        render_final_check,
    )

    campaign_spec = load_campaign_spec(args.campaign)
    plan = _plan(args, sheet, store, campaign_spec)          # P1: before any prompt
    if not plan.ok:
        print(plan.describe())
        print(render_final_check(plan.campaign_fc))
        print(render_final_check(plan.sheet_plan.final_check))
        return EXIT_DECLINED
    chosen = _at_measure_temp(args, sheet, campaign_spec, manager)      # P2
    if isinstance(chosen, int):
        return chosen
    sheet, campaign_spec, pin = chosen
    plan = _plan(args, sheet, store, campaign_spec)
    digest = _print_page(plan, manager, store, assume_yes=args.yes,     # P3
                         projection_store=store)
    if digest is None or not plan.ok:
        return EXIT_DECLINED
    head = _register_head_state(manager, args)
    if head is None:
        return EXIT_DECLINED
    jumper = _jumper_answer(args)
    if jumper is None:
        return EXIT_DECLINED
    section = re_connection_section(jumper.label, store, casts=True)
    print(render_added_section(section))
    fc = FinalCheck(title=f"chain {plan.chain_id}", sections=(
        digest.sections + plan.sheet_plan.final_check.sections + (section,)))
    if not confirm_final_check(fc, assume_yes=args.yes):
        return EXIT_DECLINED
    return ChainLaunch(plan=plan, head=head, pin=pin, jumper=jumper)


def _chain_head(manager: Any, head: dict[str, Any], chain_id: str) -> dict[str, Any]:
    """Runs A and B: the belief the campaign left, sourced ``chain`` (never re-asked)."""
    try:
        is_up = bool(manager.get("syringe").is_head_up())
    except Exception:  # noqa: BLE001 - the launch answer stands when the belief is unreadable
        is_up = bool(head.get("is_up"))
    return {**head, "head": "up" if is_up else "down", "is_up": is_up, "source": "chain",
            "chain_id": chain_id}


def _printers(store: Any, manager: Any, launch: ChainLaunch):
    """``role -> event sink``: the campaign's printer, then the hand-cast's for A and B."""
    from softae.tools.campaign_handcast import _printer

    def _for(role: str):
        head = (launch.head if role == chain.STAGE_CAMPAIGN
                else _chain_head(manager, launch.head, launch.plan.chain_id))
        return _printer(store, head, launch.pin, jumper=launch.jumper)
    return _for


def _record_park(run_dirs: tuple[Any, ...], reason: str, result: Any) -> None:
    """A boundary abort's park, ``park`` then ``safe_park``, in each run directory left.

    The fields the campaign's and run B's own parks write (``_on_park``,
    ``campaign_adopt._park_on_abort``): the E-Stop ladder waits on them in whichever
    directory it was pressed against, and ``hold_state`` reads the ``park`` time.
    Written here, inside ``_cmd_rig``'s claim, so they precede its release. Nothing
    when *result* is ``None``: the guard had already parked, so this park did not
    happen (as ``_park_on_abort``).
    """
    if result is None:
        return
    for run_dir in run_dirs:
        chain.append_event(run_dir, "park", reason=reason)
        chain.append_event(run_dir, "safe_park", ok=result.ok, actions=result.actions,
                           errors=result.errors, skipped=result.skipped)


async def _on_rig(manager: Any, store: Any, launch: ChainLaunch, unfinished: Any,
                  box: dict[str, Any]) -> chain.ChainResult:
    """P4 + the stages: connect → recovery park → chain → disconnect (once each)."""
    from softae.core.shutdown import park_on_shutdown, recover_from_unclean_shutdown

    sleep, now = adopt.settle_clock()
    await manager.connect_all()
    try:
        if unfinished:
            recover_from_unclean_shutdown(manager, store, unfinished=unfinished, report=print)
        runner = chain.ChainRunner(launch.plan, manager=manager, data_store=store,
                                   on_event_for=_printers(store, manager, launch),
                                   sleep=sleep, now=now, re_connection=launch.jumper.label)
        box["state"] = runner.state                # the recovery lines read it
        return await runner.run()
    except _NO_PARK:
        raise
    except chain.ChainAborted as exc:
        reason = (f"campaign handcast chain aborted by operator before the {exc.stage} "
                  f"stage: {exc.reason}")[:300]
        _record_park(runner.control.left_dirs, reason, park_on_shutdown(manager, reason))
        raise
    except BaseException:
        park_on_shutdown(manager, "campaign handcast chain unwinding")
        raise
    finally:
        await manager.disconnect_all()


def launch(args: Any, sheet: Any, store: Any, manager: Any, guard: Any, holder: Any) -> int:
    """``run <sheet> --campaign``, inside ``_cmd_rig``'s claim, store and guard."""
    from softae.core.reservoir import attach_reservoir_ledger
    from softae.core.shutdown import install_signal_park
    from softae.tools.campaign_adopt import _unfinished_runs

    attach_reservoir_ledger(manager, store)
    _attach_purge(manager, store)
    prepared = _prepare(args, sheet, store, manager)
    if isinstance(prepared, int):
        return prepared
    unfinished = _unfinished_runs(store, holder)
    box: dict[str, Any] = {"state": chain.ChainState(chain_id=args.chain_id)}
    try:
        with install_signal_park(guard):
            result = asyncio.run(_on_rig(manager, store, prepared, unfinished, box))
    except KeyboardInterrupt:
        print(f"\nInterrupted — {guard.describe()}.")
        return _recovery(args, store, box["state"], None)
    except Exception as exc:  # noqa: BLE001 - every stage's failure prints its recovery
        return _recovery(args, store, box["state"], exc)
    return _finished(args, result)


def _finished(args: Any, result: chain.ChainResult) -> int:
    s, status = result.state, result.adoption.status
    print(f"\nchain {s.chain_id}: campaign {s.campaign_run}; run A {s.run_a}; run B {s.run_b}: "
          f"{status}, {result.adoption.n_measured} of {len(result.adoption.by_channel)} "
          "measured")
    if s.partial_cast:
        print("!! the campaign cast fewer wells than planned (chain_partial_cast): exit 1")
    return EXIT_OK if status == "done" and not s.partial_cast else EXIT_FAILED


def _cmd(args: Any, verb: str, *rest: str) -> str:
    return " ".join(["softae-campaign-handcast", verb, str(args.sheet), "--project",
                     str(args.project), *rest])


def _recovery(args: Any, store: Any, state: chain.ChainState, exc: Any) -> int:
    """Name what happened at ``state.stage`` and the command that finishes the job."""
    why = "" if exc is None else f"{type(exc).__name__}: {exc}"
    run = state.campaign_run
    if isinstance(exc, (chain.ChainAborted, adopt.AdoptionAborted)):
        return _aborted_recovery(args, store, state, exc)
    if state.stage in (chain.STAGE_PREFLIGHT, chain.STAGE_CAMPAIGN):
        return _campaign_recovery(args, store, run, why)
    if state.stage == chain.STAGE_GATE:
        if isinstance(exc, chain.SourceGateRefused):
            print(f"\n!! The source gate refused campaign run {run}; nothing was registered "
                  "and the rig was NOT parked (the chamber holds the anneal's rest):")
            print("\n".join(f"   REFUSED: {r}" for r in exc.refusals))
        else:
            print(f"\n!! The chain stopped at the source gate (campaign run {run}): "
                  f"{why or 'interrupted'}; nothing was registered.")
        print(f"   Once resolved: {_cmd(args, 'measure', '--with-run', str(run))}")
        return EXIT_DECLINED if isinstance(exc, chain.SourceGateRefused) else EXIT_FAILED
    if state.stage == chain.STAGE_REGISTER:
        print(f"\n!! Run A failed: {why}\n   Nothing moved and the rig was NOT parked. "
              "Check the board's occupancy, then: "
              f"{_cmd(args, 'measure', '--with-run', str(run))}")
        return EXIT_FAILED
    run_a = state.run_a or "<run A>"
    if isinstance(exc, core.HandcastReadRefused):
        print(f"\n!! Run A {run_a} registered the wells, but the read was refused:\n   "
              f"{exc}\n   Fix it, then: {_cmd(args, 'read', '--run', run_a)}")
        return EXIT_DECLINED
    parked = "PARKED: conditions not reached — " if isinstance(
        exc, adopt.ConditionsNotReached) else "The read stopped (the rig was parked): "
    print(f"\n!! {parked}{why or 'interrupted'}\n   Both sources are registered and "
          f"re-adoptable; finish with: {_cmd(args, 'read', '--run', run_a)}")
    return EXIT_FAILED


def _aborted_recovery(args: Any, store: Any, state: chain.ChainState, exc: Any) -> int:
    """An operator's abort: where it landed, the park, and the command that re-reads."""
    run_a = getattr(exc, "adopted_from", None) or state.run_a
    if isinstance(exc, adopt.AdoptionAborted):
        print(f"\n!! ABORTED by operator during the read ({exc.reason}; at {exc.stage}). "
              f"The rig was parked.\n   Run B {exc.run_id}: status "
              f"{adopt.ABORTED_STATUS}; campaign {state.campaign_run} and run A {run_a} are "
              f"registered and re-adoptable.\n   Re-read with: "
              f"{_cmd(args, 'read', '--run', str(run_a))}")
        return EXIT_FAILED
    print(f"\n!! ABORTED by operator at the chain boundary, before the {exc.stage} stage "
          f"({exc.reason}). The rig was parked; no read was taken.")
    if run_a:
        print(f"   Run A {run_a} registered the hand wells.\n   Re-read with: "
              f"{_cmd(args, 'read', '--run', run_a)}")
        return EXIT_FAILED
    print("   Nothing was registered.")
    _hold_recovery(args, store, str(exc.campaign_run))
    return EXIT_FAILED


def _operator_aborted(store: Any, run: str) -> bool:
    """Whether *run*'s own watcher applied an operator's abort."""
    from softae.core.campaign_events import read_events

    return any(e.get("type") == "control_ack" and e.get("action") == "abort"
               and e.get("outcome") == "applied"
               for e in read_events(store.run_dir(run))[0])


def _campaign_recovery(args: Any, store: Any, run: str | None, why: str) -> int:
    if run is None:
        print(f"\n!! The campaign did not start a run ({why or 'interrupted'}); nothing was "
              "cast or registered. Fix it and run the chain again.")
        return EXIT_FAILED
    who = "ABORTED by operator" if _operator_aborted(store, run) else "The chain stopped"
    print(f"\n!! {who} in the campaign (run {run}): {why or 'interrupted'}. "
          "Nothing was registered.")
    _hold_recovery(args, store, run)
    return EXIT_FAILED


def _hold_recovery(args: Any, store: Any, run: str) -> None:
    """The campaign's cure, as its anneal hold recorded it, and what reads it."""
    state, park_ts = chain.hold_state(store, run)
    if state == "none":
        print("   The anneal hold never started: the hand wells are uncured and "
              "unregistered. Operator decision — resume is refused by the fence; there is "
              "no automatic route.")
    elif state == "open":
        print("   The anneal hold started and has no recorded end. Once the board is "
              "checked: " + _cmd(args, "measure", "--with-run", run, "--anneal-ended-utc",
                                 park_ts or "<park time, ISO>"))
    elif state == "aborted":
        print("   The anneal hold was aborted: `measure --with-run` refuses that cure.")
    else:
        print("   The anneal hold completed: " + _cmd(args, "measure", "--with-run", run))
