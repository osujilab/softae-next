"""``softae-commission run``: the only commissioning path that drives hardware.

Kept on its own so a hardware review has one file to read. The order inside
:func:`_cmd_run` is the safety property: mode refusals, R19 warning, busy peek, prompts,
mode and RE-connection resolution, ``create_manager``, interlock, busy peek, **rig
claim**, and only inside the claim: sweep scripts, store, ``start_run``, execute
(``commission_rig_claim_first_spec.md``).

``create_manager``, ``assert_hardware_armed``, ``WorkflowExecutor`` and the run-lock
helpers are imported *inside* functions on purpose: tests patch them on their own
modules, which reaches this code only while the lookup happens at call time. Hoisted to
module scope, those tests would call the real rig factory and the real interlock. The
rig-claim source scan expects ``create_manager(``, ``foreign_run_lock(`` and
``held_rig_session(`` in ``_cmd_run``, and ``WorkflowExecutor(`` stays there with them.

Imports only :mod:`softae.tools.commission_common`, never the hub.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import Any

from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS
from softae.core.hardware_safety import ARM_ENV_VAR, HardwareNotArmedError
from softae.tools import run_finalizer
from softae.tools.commission_common import (
    EXIT_BUSY,
    EXIT_DECLINED,
    EXIT_FAILED,
    EXIT_OK,
    _open_store,
    _parse_or_refuse,
    _project_given_but_empty,
    _r19_warning,
    _read_spectrum,
    _reference_value_text,
    _refuse_nominal_uncertainty,
)
from softae.workflows.commissioning import ARTIFACT_SETUP, build_commissioning_workflow

#: The sweep of the 2026-09-17 opens and of five of the six valid reference resistors.
DEFAULT_PRESET = "Extended"

#: ``<kind>`` of this tool's rig claim, ``commission:<role>`` (rig_session's grammar).
CLAIM_KIND = "commission"


def _resolve_preset(name: str) -> tuple[str, Any] | None:
    """``(canonical name, EISParams)`` for a configured preset, or ``None``.

    Looked up here rather than left to ``EISParams.from_preset``, which answers an
    unknown name with the dataclass defaults -- a sweep no real preset describes, and
    one a calibration would then be derived from.
    """
    from softae.config.loader import eis_presets
    from softae.core.eis_scripts import EISParams

    presets = eis_presets()
    canonical = name if name in presets else next(
        (key for key in presets if key.casefold() == name.casefold()), None)
    if canonical is None:
        print(f"Unknown --preset {name!r}. Configured presets: "
              f"{', '.join(sorted(presets)) or '(none)'}.", file=sys.stderr)
        return None
    return canonical, EISParams.from_preset(canonical)


def _describe_sweep(preset: str, params: Any) -> str:
    return (f"{preset}: {params.f_hi:g} Hz to {params.f_lo_mHz / 1000:g} Hz, "
            f"{params.npts} points, {params.mv_ac} mV ac, {params.mv_dc} mV dc")


def _write_sweep_scripts(channels: list[int], params: Any) -> bool:
    """Write every channel's ``.mscr``, overwriting; ``False`` if any is missing.

    The steps read these files by path. Without this, a channel measured whatever an
    earlier, unrelated run had left there -- or failed on a missing file.
    """
    from softae.core.eis_scripts import build_eis_scripts, mscr_path_for_channel

    written = set(build_eis_scripts(channels, params))
    missing = [ch for ch in channels if mscr_path_for_channel(ch) not in written]
    if missing:
        print(f"Could not write the sweep script for "
              f"{', '.join(f'ch{ch}' for ch in missing)} — nothing measured.",
              file=sys.stderr)
    return not missing


def _resolve_re_connection(
    given: str | None, electrode_mode: str, *, prompted: bool,
) -> tuple[str, str]:
    """``(state, source)`` to record: the flag verbatim, else the jumper answer copied.

    Defaulting to ``unverified`` instead would record a fact the operator just
    confirmed under the token for "unknown" (SUBAGENT_RULES §3.1a).
    """
    if given is not None:
        return given, "--re-connection"
    if electrode_mode != "two":
        return "unverified", "not asked"
    return "tied_to_ce", ("from the jumper prompt" if prompted
                          else "from --electrode-mode two")


def _warn_acquired_shorts(store: Any, run_id: str) -> None:
    """Judge the shorts this run just recorded, while the jumper can still be re-seated.

    Warn only, and the same two judgements ``derive`` makes: a short it will refuse is
    named as such, and an accepted one outside the seated-contact band gets the band's
    advice. Nothing is derived or written here.
    """
    from softae.analysis.eis.calibration import (
        derive_short,
        short_is_plausible,
        short_resistance_in_band,
    )

    rows = store._conn.execute(
        "SELECT measurement_id, channel, eis_file_path FROM measurements "
        "WHERE run_id = ? AND role = 'blank_short' ORDER BY measurement_id",
        (run_id,)).fetchall()
    for mid, channel, rel_path in rows:
        eis = _read_spectrum(store, mid, rel_path)
        if eis is None:
            continue
        R, L = derive_short(eis.frequency, eis.z_complex)
        ok, why = short_is_plausible(R, L)
        if not ok:
            why = f"derive will refuse this short: {why}"
        else:
            ok, why = short_resistance_in_band(R)
        if not ok:
            print(f"  ⚠ short blank ch{channel} #{mid}: {why}")


def _parse_run_inputs(args) -> tuple[list[int], str, Any] | None:
    """``(channels, preset, sweep)`` for ``run``, or ``None`` once a refusal is printed."""
    # ``_open_store``'s own refusal, taken here: ``run`` opens its store only inside the
    # rig claim, after the bench questions — too late to refuse an argument.
    if _project_given_but_empty(args):
        return None
    channels = _parse_or_refuse("--channels", args.channels)
    if channels is None:
        return None

    unit = ARTIFACT_NOMINAL_UNITS.get(args.role)
    if unit and args.nominal is None:
        print(f"'{args.role}' needs --nominal (its marked value, in {unit}).",
              file=sys.stderr)
        print("  The marking and the measurement disagreeing is exactly the check",
              file=sys.stderr)
        print("  that catches an unusable reference part — it needs both numbers.",
              file=sys.stderr)
        return None
    if _refuse_nominal_uncertainty(args):
        return None

    resolved = _resolve_preset(args.preset)
    if resolved is None:
        return None
    preset, sweep = resolved
    return channels, preset, sweep


def _print_run_plan(
    args, channels: list[int], preset: str, sweep: Any, needs_two: bool,
) -> None:
    """What is about to be measured and what to install, plus the jumper note."""
    print(f"Commissioning: {args.role} on channel(s) "
          f"{', '.join(str(c) for c in channels)}")
    print(f"  fixture: {args.fixture}")
    print(f"  sweep:   {_describe_sweep(preset, sweep)}")
    print(f"  INSTALL: {ARTIFACT_SETUP.get(args.role, '?')}")

    if needs_two:
        print()
        print("  JUMPER: tie RE to CE at the connector (two-electrode sensing).")
        print("    A two-terminal load gives the reference no ionic path, so in")
        print("    three-electrode mode RE floats onto a capacitive divider whose")
        print("    ratio depends on the load — measured 2.2x to 23x (overhaul F17).")
        print("    A value taken that way is uncalibratable, not merely uncalibrated,")
        print("    and will be REFUSED at derive time.")
    print()


def _refuse_unrecordable_mode(args, needs_two: bool) -> int | None:
    """``EXIT_FAILED`` for a mode the store would refuse, else ``None``."""
    # --yes must not be able to INVENT the electrode mode.
    #
    # `--yes` skips a *prompt*; it cannot answer a question that was never asked. The
    # jumper question used to live entirely inside the interactive branch below, so
    # `--yes` fell through to `electrode_mode = "two"` and recorded, as the operator's
    # provenance, a positive claim about how the bench was wired that nobody made. That
    # is worse than an honest 'unknown': 'unknown' is refused downstream and can still
    # be rescued by an explicit declaration, whereas a fabricated 'two' passes every
    # check there is and is indistinguishable from an operator who really did fit the
    # jumper.
    #
    # An honest 'unknown' is no longer available either: `record_measurement` now
    # refuses any TWO_TERMINAL_ROLES row whose mode is not 'two' (R24/F17), so a sweep
    # recording one would drive the rig and then throw the spectrum away. The only two
    # correct outcomes are therefore a REFUSAL or an EXPLICIT operator assertion, and
    # `--electrode-mode two` already IS that assertion -- it is what `import` demands
    # (required=True) for exactly this fact, so no second flag is invented for it here.
    #
    # Both guards sit before the prompts and before `create_manager`: a run that cannot
    # be recorded must not first ask the operator to confirm hardware, and must never
    # reach the instruments.
    if needs_two and args.electrode_mode not in (None, "two"):
        print(f"'{args.role}' cannot be recorded as {args.electrode_mode}-electrode.",
              file=sys.stderr)
        print("  A two-terminal load has no ionic path to RE, so the value would be",
              file=sys.stderr)
        print("  uncalibratable in principle (F17). The store REFUSES the row, and it",
              file=sys.stderr)
        print("  would be refused after the sweep had already run.", file=sys.stderr)
        print("  Fit the jumper (RE tied to CE) and pass --electrode-mode two.",
              file=sys.stderr)
        return EXIT_FAILED

    if args.yes and needs_two and args.electrode_mode is None:
        print(f"--yes cannot answer the jumper question for '{args.role}'.",
              file=sys.stderr)
        print("  Skipping the prompt is not the same as confirming the jumper, and",
              file=sys.stderr)
        print("  assuming 'two' would record a claim about the bench that nobody made.",
              file=sys.stderr)
        print("  Pass --electrode-mode two to assert it explicitly, or drop --yes and",
              file=sys.stderr)
        print("  answer at the prompt.", file=sys.stderr)
        return EXIT_FAILED
    return None


def _confirm_at_bench(args, needs_two: bool) -> int | None:
    """The operator's prompts: ``EXIT_DECLINED`` on a no, else ``None``.

    A yes to the jumper question sets ``args.electrode_mode = "two"`` on the caller's
    namespace, so ``_cmd_run`` must read ``prompted_for_jumper`` before calling this.
    """
    if not args.yes:
        try:
            reply = input("Is the hardware in place? [y/N] ").strip().lower()
        except EOFError:
            reply = ""
        if reply not in ("y", "yes"):
            print("Declined — nothing measured.")
            return EXIT_DECLINED

        if needs_two and args.electrode_mode is None:
            # Asked separately from "is the hardware in place", and deliberately so:
            # the jumper is the single most consequential thing the operator can get
            # wrong here, and folding it into a general yes/no invites a reflex press.
            try:
                jumper = input("Is RE tied to CE (two-electrode)? [y/N] ").strip().lower()
            except EOFError:
                jumper = ""
            if jumper not in ("y", "yes"):
                print("Declined — measure two-terminal references with RE tied to CE.",
                      file=sys.stderr)
                # The old hint offered `--electrode-mode three` to "record the
                # spectrum anyway". That route is gone: the store refuses the
                # row, so the advice would now cost a sweep and yield nothing.
                print("  Re-run once the jumper is fitted. No mode records this",
                      file=sys.stderr)
                print("  measurement without it — the row is refused at the "
                      "store.", file=sys.stderr)
                return EXIT_DECLINED
            args.electrode_mode = "two"
    return None


def _print_not_armed(exc: Exception) -> None:
    """How to arm the rig, for a refusal at either interlock check."""
    print(f"\nHardware is not armed: {exc}", file=sys.stderr)
    print(f"  Set {ARM_ENV_VAR}=1 in this shell and re-run. It is deliberately",
          file=sys.stderr)
    print("  a conscious, session-scoped act — a headless command must not arm",
          file=sys.stderr)
    print("  real motion hardware on its own.", file=sys.stderr)


def _busy(lock: Any) -> int:
    """Name the holder. Reached only before anything is written or measured."""
    from softae.core.run_lock import busy_rig_message

    print("\n!! NOT STARTING THIS SWEEP — nothing was written or measured.\n\n"
          f"{busy_rig_message(lock, action='This commissioning sweep')}", flush=True)
    return EXIT_BUSY


def _prepare_run(args) -> tuple[list[int], str, Any, str] | int:
    """Everything before the instruments, the operator's questions included.

    ``(channels, preset, sweep, re_connection)``, or the exit code of a refusal it has
    already printed.
    """
    from softae.analysis.eis.calibration import TWO_TERMINAL_ROLES
    from softae.core.run_lock import foreign_run_lock

    parsed = _parse_run_inputs(args)
    if parsed is None:
        return EXIT_FAILED
    channels, preset, sweep = parsed

    needs_two = args.role in TWO_TERMINAL_ROLES
    _print_run_plan(args, channels, preset, sweep, needs_two)

    refused = _refuse_unrecordable_mode(args, needs_two)
    if refused is not None:
        return refused

    # Warned, never refused, as `import` does -- and here, before the prompt, so the
    # operator can still answer N. The default always resolves to tied_to_ce, so only
    # an explicit contrary value reaches this.
    if args.role == "blank_open" and args.re_connection not in (None, "tied_to_ce"):
        print(_r19_warning(args.re_connection), file=sys.stderr)

    # Before the questions, so an operator is not asked about the bench only to be told
    # the rig is busy. A courtesy, not the decision: the claim in `_cmd_run` decides.
    if not args.mock and (holder := foreign_run_lock()) is not None:
        return _busy(holder)

    # Read before the prompts: a yes to the jumper question sets the mode to "two".
    prompted_for_jumper = needs_two and args.electrode_mode is None
    declined = _confirm_at_bench(args, needs_two)
    if declined is not None:
        return declined

    if args.electrode_mode is None:
        # Reachable only for a role that is NOT two-terminal, and every role `run`
        # accepts is in TWO_TERMINAL_ROLES today, so the guards above have already
        # settled the mode for all of them. Left rather than deleted: what makes it
        # dead is COMMISSIONING_ROLES being a subset of TWO_TERMINAL_ROLES, which is a
        # property of the current role set and not a structural one.
        args.electrode_mode = "two" if needs_two else "three"
    re_connection, re_source = _resolve_re_connection(
        args.re_connection, args.electrode_mode, prompted=prompted_for_jumper)
    print(f"  electrode mode: {args.electrode_mode}-electrode")
    print(f"  RE connection:  {re_connection} ({re_source})")
    if line := _reference_value_text(args.role, args.nominal, args.nominal_uncertainty_pct):
        print(f"  {line}")
    return channels, preset, sweep, re_connection


def _cmd_run(args) -> int:
    from softae.core.rig_session import held_rig_session
    from softae.core.run_lock import RunLockHeld, foreign_run_lock
    from softae.workflows.workflow_executor import WorkflowExecutor

    prepared = _prepare_run(args)
    if isinstance(prepared, int):
        return prepared
    channels, preset, sweep, re_connection = prepared

    from softae.drivers.factory import create_manager

    # mock=False forces real drivers and *raises* if they are unavailable, rather
    # than the auto mode's silent fall-back to mocks. That strictness is the whole
    # point here: a commissioning sweep that quietly ran on simulated instruments
    # would write synthetic spectra tagged `blank_short` into the store, and a later
    # `derive` would build a calibration from them with nothing to say they were not
    # real. Failing loudly is the only safe behaviour for this command.
    try:
        manager = create_manager(mock=True if args.mock else False)
    except Exception as exc:
        print(f"Could not open the instruments: {exc}", file=sys.stderr)
        print("  Commissioning refuses to fall back to simulated drivers — a mock",
              file=sys.stderr)
        print("  spectrum tagged as a real blank would corrupt the calibration.",
              file=sys.stderr)
        print("  Use --mock to exercise the workflow without hardware.",
              file=sys.stderr)
        return EXIT_FAILED

    # Check the interlock *before* claiming the rig or starting a run. The executor
    # asserts it too — that is the real choke point — but reaching it first would
    # leave an empty run row behind on every declined attempt, and an operator
    # arming the rig on the second try would find the first one already recorded.
    from softae.core.hardware_safety import assert_hardware_armed

    try:
        assert_hardware_armed(manager, action=f"run the {args.role} sweep")
    except HardwareNotArmedError as exc:
        _print_not_armed(exc)
        return EXIT_DECLINED

    # The rig is claimed BEFORE any side effect: the sweep scripts (a live sweep
    # elsewhere reads the same %TEMP% paths), the store, the run row, the port-open.
    # The executor's own lock comes too late for that -- after start_run and
    # connect_all -- and re-enters this claim rather than taking its own. `--mock`
    # claims nothing and is refused over nothing, as in board_baseline. This peek
    # repeats the one before the questions, which may have stayed open for minutes,
    # and is the only refusal for a session whose drivers are all simulated (the claim
    # is skipped then); the claim's exclusive create is what makes it safe.
    if not args.mock and (holder := foreign_run_lock()) is not None:
        return _busy(holder)
    claim = (contextlib.nullcontext() if args.mock
             else held_rig_session(manager, what=f"{CLAIM_KIND}:{args.role}"))

    async def _go(store, run_id, wf):
        await manager.connect_all()
        try:
            executor = WorkflowExecutor(manager, data_store=store, run_id=run_id)
            return await executor.run(wf)
        finally:
            await manager.disconnect_all()

    with contextlib.ExitStack() as held:
        # Only the claim's ENTRY answers EXIT_BUSY: raised from anything after it,
        # that code would say "nothing was written" over a run row.
        try:
            held.enter_context(claim)
        except RunLockHeld as exc:
            return _busy(exc.lock)
        if not _write_sweep_scripts(channels, sweep):
            return EXIT_FAILED
        return _run_claimed(args, channels, preset, re_connection, _go)


def _run_claimed(args, channels: list[int], preset: str, re_connection: str,
                 execute: Any) -> int:
    """Store, run row, sweep, record. The caller holds the rig and wrote the scripts.

    *execute* is ``_cmd_run``'s ``_go(store, run_id, wf)``, the one call here that opens
    a port.
    """
    store, _project = _open_store(args)
    # The *resolved* path, not the configured string: "~/softae_data" tells an
    # operator nothing about where their commissioning data actually went, and this
    # is the one line that lets them check.
    print(f"  recording to: {store.project_dir}")
    if args.mock:
        print("  ⚠ MOCK — synthetic spectra. Do not derive a calibration from these.")

    wf = build_commissioning_workflow(
        args.role, channels, fixture_id=args.fixture, nominal=args.nominal,
        nominal_uncertainty_pct=args.nominal_uncertainty_pct,
        electrode_mode=args.electrode_mode, re_connection=re_connection)

    # The run-level preset is the campaign path's record of its sweep too; nothing on
    # the executor path fills `measurements.eis_params_json`.
    run_id = store.start_run(wf.name, mode="commissioning", eis_preset=preset,
                             annotation=f"{args.role} / {args.fixture}")
    finalize = run_finalizer(store, run_id)

    try:
        asyncio.run(execute(store, run_id, wf))
    except HardwareNotArmedError as exc:
        # By design: headless paths cannot self-arm, so the operator arms the rig
        # deliberately and session-scoped. Say how, rather than surfacing the raw
        # exception at the bench.
        finalize("aborted")
        _print_not_armed(exc)
        return EXIT_DECLINED
    except KeyboardInterrupt:
        finalize("interrupted")
        print("\nInterrupted — partial spectra are recorded and can be re-run.")
        return EXIT_FAILED
    else:
        finalize("done")
        if args.role == "blank_short":
            _warn_acquired_shorts(store, run_id)
    finally:
        # The catch-all, and it must run before `store.close()` — a closed
        # connection cannot record anything. Idempotent, so it is a no-op unless
        # an exception no `except` above names is on its way out.
        finalize("error")
        store.close()

    print()
    print(f"Recorded run {run_id} with role='{args.role}'.")
    print("Derive the calibration when the artifacts you want are in:")
    print(f"  softae-commission derive --fixture {args.fixture}")
    return EXIT_OK
