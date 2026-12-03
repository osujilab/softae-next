"""``softae-commission`` — run the EIS commissioning pass and derive the calibration.

A CLI rather than a GUI tab, for the same reason ``softae-campaign`` is one: this is a
**bench task**. The operator is standing at the rig with a jumpered board in one hand,
swapping physical parts between sweeps. A terminal that prints what to install next and
waits for Enter fits that better than a tab they have to walk back to.

The subcommands map onto the things an operator actually does::

    softae-commission status                     # what is calibrated, what is missing
    softae-commission run blank_short --channels 1-8
    softae-commission derive --fixture mux16     # spectra -> CalibrationSet -> TOML
    softae-commission history --fixture mux16    # successive sets = drift
    softae-commission invalidate --ids 4583 --reason "jumper not seated"
    softae-commission declare-re-connection --ids 4600 --re-connection tied_to_ce --reason "…"

``run`` acquires and tags; ``derive`` reads the tagged spectra back and writes the
canonical ``calibration/eis/<fixture_id>.toml``. They are separate because acquisition
happens over several sessions as parts arrive — the reference capacitor in particular is
usually the one still on order — and each ``derive`` produces the best calibration the
artifacts so far support.

**Order matters**, and ``status`` tells you the next artifact rather than listing every
absence: short blank → load blank → reference capacitor, by value per hour of bench time
(framework §7.4).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from softae.analysis.eis.calibration import (
    ARTIFACT_NOMINAL_UNITS,
    COMMISSIONING_ROLES,
    DRIFT_REPEAT_ROLE,
    describe_or_absent,
    hardware_hash,
    load_calibration,
    resolve_calibration,
    save_calibration,
)
from softae.analysis.eis.policy import RE_STATES
from softae.core.channel_spec import format_channel_spec
from softae.core.hardware_safety import ARM_ENV_VAR, HardwareNotArmedError
from softae.tools import (
    add_verbosity_flag,
    configure_logging,
    run_finalizer,
    use_utf8_console,
)
from softae.workflows.commissioning import (
    ARTIFACT_SETUP,
    CommissioningError,
    build_commissioning_workflow,
    derive_calibration,
    next_artifact,
)

logger = structlog.get_logger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_DECLINED = 2


def _parse_channels(text: str) -> list[int]:
    """``"1, 3-6"`` → ``[1, 3, 4, 5, 6]`` — the same syntax the GUI accepts.

    Also parses ``--declare-ids``. Channels and measurement ids are both "a list of
    integers the operator types", and a second copy of this would drift from the
    syntax the operator has already learned.
    """
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    seen: set[int] = set()
    return [c for c in out if not (c in seen or seen.add(c))]


def _open_store(args):
    """The project store, defaulting to the one the GUI and campaigns already use.

    ``--project`` was originally required, which is a bad demand to make of someone
    standing at the rig with a jumper in one hand: the answer is not a choice, it is
    *the same store as everything else*, and the operator has no reason to know its
    path. Defaulting to ``[data] project_dir`` also makes ``derive`` work across
    sessions without anyone remembering which directory the last one used — which is
    the whole point of acquiring artifacts weeks apart.
    """
    from softae.config import loader
    from softae.core.data_store import DataStore

    project = args.project
    if not project:
        project = loader.data_project_dir()
        # A --mock run writes synthetic spectra tagged exactly like real ones. Landing
        # those in the production store would let a later `derive` build a calibration
        # from simulated data with nothing in the record to say so — which happened
        # once during development and had to be deleted by hand. Dry runs get their
        # own store unless a project is named explicitly.
        if getattr(args, "mock", False):
            project = str(Path(project).expanduser() / "mock")
    return DataStore(project, db_filename=loader.data_db_filename()), project


# ── status ───────────────────────────────────────────────────────────────────

def _cmd_status(args) -> int:
    cal = resolve_calibration(args.fixture)
    print(describe_or_absent(cal))
    print()

    if cal is not None:
        raw = load_calibration(args.fixture)
        if raw is not None and raw.is_stale(current_hash=hardware_hash()):
            print("  ⚠ STALE — this calibration was taken on different hardware.")
            print(f"    recorded {raw.hardware_hash or '(none)'} vs "
                  f"current {hardware_hash()}")
            print("    Its constants are NOT being applied. Re-run commissioning.")
            print()

    _print_status_invalid(args)

    nxt = next_artifact(cal)
    if nxt is None:
        print("Nothing left to run — every commissioning artifact is present.")
        return EXIT_OK

    print(f"Next: {nxt}")
    print(f"  needs: {ARTIFACT_SETUP.get(nxt, '?')}")
    print(f"  then:  softae-commission run {nxt} --channels 1-8"
          f"{' --nominal <value>' if nxt in ARTIFACT_NOMINAL_UNITS else ''}")
    return EXIT_OK


def _print_status_invalid(args) -> None:
    """The rows ``derive`` will skip for this fixture, so a mark is never invisible.

    Also the R19 line for the opens in use, read through the same store open.
    """
    store, _project = _open_store(args)
    try:
        skipped = _invalid_rows(store, args.fixture)
        in_use, _superseded = _open_re_in_use(store, args.fixture)
    finally:
        store.close()
    if not skipped:
        print(f"Marked invalid: none for '{args.fixture}'.")
    else:
        print(f"Marked invalid for '{args.fixture}' (derive skips these):")
        _print_invalid_lines(skipped)
    # No opens prints nothing: "none to judge" must not read like "all tied" (§3.1a).
    if in_use:
        not_tied = sorted(ch for ch, (_m, state, _e) in in_use.items()
                          if state != "tied_to_ce")
        if not_tied:
            print(f"R19: {len(not_tied)} open blank(s) in use not recorded tied_to_ce "
                  f"— ch{format_channel_spec(not_tied)} (derive warns, does not "
                  f"refuse).")
        else:
            print("R19: every open blank in use is recorded tied_to_ce.")
    print()


# ── run ──────────────────────────────────────────────────────────────────────

#: The sweep of the 2026-09-17 opens and of five of the six valid reference resistors.
DEFAULT_PRESET = "Extended"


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


def _r19_warning(re_connection: str) -> str:
    """R19's text for an open blank not recorded tied; ``import`` and ``run`` share it."""
    return (f"  ! R19: an open blank floats the RE unless it is tied to CE. Recorded "
            f"re_connection = '{re_connection}'; if the jumper was in fact fitted, "
            f"record it with --re-connection tied_to_ce.")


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


def _cmd_run(args) -> int:
    from softae.workflows.workflow_executor import WorkflowExecutor

    channels = _parse_channels(args.channels)
    if not channels:
        print("No channels parsed from --channels.", file=sys.stderr)
        return EXIT_FAILED

    unit = ARTIFACT_NOMINAL_UNITS.get(args.role)
    if unit and args.nominal is None:
        print(f"'{args.role}' needs --nominal (its marked value, in {unit}).",
              file=sys.stderr)
        print("  The marking and the measurement disagreeing is exactly the check",
              file=sys.stderr)
        print("  that catches an unusable reference part — it needs both numbers.",
              file=sys.stderr)
        return EXIT_FAILED

    resolved = _resolve_preset(args.preset)
    if resolved is None:
        return EXIT_FAILED
    preset, sweep = resolved

    print(f"Commissioning: {args.role} on channel(s) "
          f"{', '.join(str(c) for c in channels)}")
    print(f"  fixture: {args.fixture}")
    print(f"  sweep:   {_describe_sweep(preset, sweep)}")
    print(f"  INSTALL: {ARTIFACT_SETUP.get(args.role, '?')}")

    from softae.analysis.eis.calibration import TWO_TERMINAL_ROLES

    needs_two = args.role in TWO_TERMINAL_ROLES
    if needs_two:
        print()
        print("  JUMPER: tie RE to CE at the connector (two-electrode sensing).")
        print("    A two-terminal load gives the reference no ionic path, so in")
        print("    three-electrode mode RE floats onto a capacitive divider whose")
        print("    ratio depends on the load — measured 2.2x to 23x (overhaul F17).")
        print("    A value taken that way is uncalibratable, not merely uncalibrated,")
        print("    and will be REFUSED at derive time.")
    print()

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

    # Warned, never refused, as `import` does -- and here, before the prompt, so the
    # operator can still answer N. The default always resolves to tied_to_ce, so only
    # an explicit contrary value reaches this.
    if args.role == "blank_open" and args.re_connection not in (None, "tied_to_ce"):
        print(_r19_warning(args.re_connection), file=sys.stderr)

    prompted_for_jumper = needs_two and args.electrode_mode is None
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

    if not _write_sweep_scripts(channels, sweep):
        return EXIT_FAILED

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

    # Check the interlock *before* opening a store or starting a run. The executor
    # asserts it too — that is the real choke point — but reaching it first would
    # leave an empty run row behind on every declined attempt, and an operator
    # arming the rig on the second try would find the first one already recorded.
    from softae.core.hardware_safety import assert_hardware_armed

    try:
        assert_hardware_armed(manager, action=f"run the {args.role} sweep")
    except HardwareNotArmedError as exc:
        print(f"\nHardware is not armed: {exc}", file=sys.stderr)
        print(f"  Set {ARM_ENV_VAR}=1 in this shell and re-run. It is deliberately",
              file=sys.stderr)
        print("  a conscious, session-scoped act — a headless command must not arm",
              file=sys.stderr)
        print("  real motion hardware on its own.", file=sys.stderr)
        return EXIT_DECLINED

    store, _project = _open_store(args)
    # The *resolved* path, not the configured string: "~/softae_data" tells an
    # operator nothing about where their commissioning data actually went, and this
    # is the one line that lets them check.
    print(f"  recording to: {store.project_dir}")
    if args.mock:
        print("  ⚠ MOCK — synthetic spectra. Do not derive a calibration from these.")

    wf = build_commissioning_workflow(
        args.role, channels, fixture_id=args.fixture, nominal=args.nominal,
        electrode_mode=args.electrode_mode, re_connection=re_connection)

    # The run-level preset is the campaign path's record of its sweep too; nothing on
    # the executor path fills `measurements.eis_params_json`.
    run_id = store.start_run(wf.name, mode="commissioning", eis_preset=preset,
                             annotation=f"{args.role} / {args.fixture}")
    finalize = run_finalizer(store, run_id)

    async def _go():
        await manager.connect_all()
        try:
            executor = WorkflowExecutor(manager, data_store=store, run_id=run_id)
            return await executor.run(wf)
        finally:
            await manager.disconnect_all()

    try:
        asyncio.run(_go())
    except HardwareNotArmedError as exc:
        # By design: headless paths cannot self-arm, so the operator arms the rig
        # deliberately and session-scoped. Say how, rather than surfacing the raw
        # exception at the bench.
        finalize("aborted")
        print(f"\nHardware is not armed: {exc}", file=sys.stderr)
        print(f"  Set {ARM_ENV_VAR}=1 in this shell and re-run. It is deliberately",
              file=sys.stderr)
        print("  a conscious, session-scoped act — a headless command must not arm",
              file=sys.stderr)
        print("  real motion hardware on its own.", file=sys.stderr)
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


# ── derive ───────────────────────────────────────────────────────────────────

#: The rows ``derive`` considers for a fixture. One fragment, so the load and the
#: skipped-as-invalid report cannot select different populations. Roles are named from
#: ``COMMISSIONING_ROLES``, not as "everything except sample": that subtraction
#: admitted ``drift_repeat`` and ``reference_r_misplaced_lead``. Inlined rather than
#: bound because they are module constants, so every call site keeps its one parameter.
_FIXTURE_ROWS = (
    f"role IN ({', '.join(repr(r) for r in COMMISSIONING_ROLES)}) "
    "AND (fixture_id = ? OR fixture_id IS NULL)"
)


def _invalid_rows(store: Any, fixture_id: str) -> dict[str, list[int]]:
    """role → ids of this fixture's rows marked by ``invalidate``, oldest first."""
    out: dict[str, list[int]] = {}
    for mid, role in store._conn.execute(
            f"SELECT measurement_id, role FROM measurements WHERE {_FIXTURE_ROWS} "
            "AND invalid_reason IS NOT NULL ORDER BY measurement_id",
            (fixture_id,)):
        out.setdefault(str(role), []).append(int(mid))
    return out


def _print_invalid_lines(skipped: dict[str, list[int]]) -> None:
    for role, ids in sorted(skipped.items()):
        print(f"  {role}: {len(ids)} row(s) — "
              f"{', '.join(f'#{mid}' for mid in ids)}")


def _report_skipped_invalid(store: Any, fixture_id: str) -> None:
    """Name every row the load below leaves out, so an exclusion is never silent."""
    skipped = _invalid_rows(store, fixture_id)
    if not skipped:
        return
    print("Skipped as invalid (softae-commission invalidate --undo to restore):")
    _print_invalid_lines(skipped)
    logger.warning("commissioning_invalid_rows_skipped", fixture=fixture_id,
                   ids={role: ids for role, ids in sorted(skipped.items())})


def _open_re_in_use(
    store: Any, fixture_id: str, loaded: Iterable[Any] | None = None,
) -> tuple[dict[int, tuple[int, str, str]], int]:
    """channel → ``(measurement_id, re_connection, electrode_mode)`` of the open in use.

    "In use" is the open ``derive_calibration``'s loop applies last per channel: among
    the opens that loaded, oldest first, the last one R24 admits. One it judges unusable
    still counts — it clears the older constants. *loaded* is ``derive``'s
    ``artifacts["blank_open"]``; without it (``status``) each row goes through
    :func:`_read_spectrum`, the loader's own skip, so a missing or unreadable file hides
    the same open in both. Also returns how many valid opens not in use are not tied,
    so a row this selection passes over is counted rather than dropped (§3.1b).
    """
    from softae.analysis.eis.calibration import electrode_mode_ok

    rows = store._conn.execute(
        "SELECT measurement_id, channel, re_connection, electrode_mode, eis_file_path "
        f"FROM measurements WHERE {_FIXTURE_ROWS} AND role = 'blank_open' "
        "AND invalid_reason IS NULL ORDER BY measurement_id", (fixture_id,)).fetchall()
    if loaded is None:
        candidates = [(mid, ch, mode) for mid, ch, _s, mode, rel in rows
                      if _read_spectrum(store, mid, rel) is not None]
    else:
        candidates = [(a.measurement_id, a.channel, a.electrode_mode) for a in loaded]
    state_of = {int(mid): str(state or "unverified") for mid, _c, state, _m, _p in rows}
    in_use: dict[int, tuple[int, str, str]] = {}
    for mid, channel, mode in candidates:
        mode = str(mode or "unknown")
        if electrode_mode_ok("blank_open", mode)[0]:
            in_use[int(channel)] = (int(mid), state_of[int(mid)], mode)
    kept = {mid for mid, _s, _m in in_use.values()}
    superseded = sum(1 for mid, _ch, state, _m, _p in rows
                     if mid not in kept and state != "tied_to_ce")
    return in_use, superseded


def _warn_open_re_connection(
    store: Any, fixture_id: str, loaded: Iterable[Any],
) -> None:
    """R19, warn only: name the opens in use not recorded with RE tied to CE.

    A read-only side query: nothing here reaches ``derive_calibration``, so the derived
    numbers are the same whatever the field says.
    """
    in_use, superseded = _open_re_in_use(store, fixture_id, loaded)
    flagged = sorted((ch, mid, state, mode) for ch, (mid, state, mode) in in_use.items()
                     if state != "tied_to_ce")
    if not flagged:
        return
    states = dict(Counter(state for _ch, _mid, state, _mode in flagged))
    channels = [ch for ch, *_ in flagged]
    ids = sorted(mid for _ch, mid, _s, _m in flagged)
    n = len(flagged)
    print(f"  ⚠ R19: {n} open blank(s) in use are not recorded with RE tied to CE "
          f"({', '.join(f'{s} ×{k}' for s, k in sorted(states.items()))}): "
          f"ch{format_channel_spec(channels)}, #{format_channel_spec(ids)}.")
    # 'unverified' beside electrode_mode 'two' carries the jumper answer all the same:
    # until 2026-12-02 `run` asked it and did not copy it across (every mux16 open).
    two = sum(1 for *_x, state, mode in flagged
              if state == "unverified" and mode == "two")
    if two:
        print(f"    {'All' if two == n else f'{two} of'} {n} were recorded "
              f"electrode_mode = two (RE tied to CE, answered at acquisition); run did "
              f"not copy that into re_connection before 2026-12-02, so for older rows "
              f"this most likely means unrecorded, not unjumpered.")
    print("    Derived unchanged (warn only). An open's stray capacitance means "
          "something only if RE was tied to CE.")
    logger.warning("commissioning_open_re_not_tied", fixture=fixture_id, rule="R19",
                   channels=channels, measurement_ids=ids, states=states,
                   recorded_two_electrode=two, superseded_not_tied=superseded,
                   msg="warn only — derived unchanged")


def _read_spectrum(store: Any, mid: int, rel_path: str | None) -> Any | None:
    """One row's stored spectrum, or ``None`` where the load must skip the row.

    The single skip rule — no path, no file, unreadable — so ``status`` and ``derive``
    cannot disagree about which rows exist.
    """
    from softae.analysis.eis_data import EISResult

    if not rel_path:
        return None
    path = Path(store.project_dir) / rel_path
    if not path.exists():
        logger.warning("commissioning_spectrum_missing", measurement_id=mid,
                       path=str(path))
        return None
    try:
        return EISResult.load(path)
    except Exception:
        logger.warning("commissioning_spectrum_unreadable",
                       measurement_id=mid, exc_info=True)
        return None


def _load_role_spectra(
    store: Any, fixture_id: str
) -> tuple[dict[str, list], dict[str, float], dict[str, str]]:
    """Read back every commissioning spectrum recorded for this fixture.

    Returns ``(artifacts, nominals, modes)``. Spectra come from the *database*, not from
    whatever this process just measured, so a calibration can be assembled from
    artifacts acquired weeks apart — which is how it actually happens when the
    reference capacitor is still on order.

    The **nominals come back with them**. Requiring them again on the ``derive``
    command was a silent trap: the derivation needs a marked value to compute a load
    error, so omitting the flag left ``load_error_pct`` NaN, left
    ``can_validate_correction`` false, and made ``next_artifact`` keep asking for a
    load blank that had already been measured.

    They come back **per acquisition**, on :class:`AcquiredSpectrum`. The database has
    always stored ``nominal_value`` and ``electrode_mode`` per measurement row; this
    function used to fold them into role-level dicts on the way out, last row winning,
    which is a lossy summary of data that was never ambiguous. On the mux16 record that
    meant three reference capacitors marked 1e-10, 1e-10 and 1e-9 F all derived against
    1e-9, and a pre-jumper ``unknown``-mode sweep inherited a later sibling's "two".

    The role-level dicts are still returned, but their meaning has narrowed: *nominals*
    is now only the **fallback** for an acquisition that recorded none of its own, and
    *modes* is a display summary (``"mixed"`` where a role's rows disagree).

    Rows marked by ``invalidate`` are left out entirely — their nominal does not
    become a role fallback either. :func:`_report_skipped_invalid` names them.
    """
    import numpy as np

    from softae.workflows.commissioning import AcquiredSpectrum

    out: dict[str, list] = {}
    nominals: dict[str, float] = {}
    seen_modes: dict[str, set[str]] = {}
    rows = store._conn.execute(
        "SELECT measurement_id, channel, role, eis_file_path, nominal_value, "
        "electrode_mode "
        "FROM measurements "
        f"WHERE {_FIXTURE_ROWS} AND invalid_reason IS NULL "
        "ORDER BY measurement_id",
        (fixture_id,),
    ).fetchall()

    for mid, channel, role, rel_path, nominal, mode in rows:
        mode = str(mode or "unknown")
        if nominal is not None:
            # Last one wins — but only as the fallback for acquisitions that recorded
            # nothing. Each acquisition's own value governs its own derivation.
            nominals[role] = float(nominal)
        eis = _read_spectrum(store, mid, rel_path)
        if eis is None:
            continue
        Z = np.asarray(eis.z_real, dtype=float) - 1j * np.asarray(
            eis.z_imag_neg, dtype=float)
        seen_modes.setdefault(role, set()).add(mode)
        out.setdefault(role, []).append(AcquiredSpectrum(
            channel=int(channel),
            freq_hz=np.asarray(eis.frequency),
            Z=Z,
            nominal=float(nominal) if nominal is not None else None,
            electrode_mode=mode,
            measurement_id=int(mid),
        ))

    modes = {role: (next(iter(seen)) if len(seen) == 1 else "mixed")
             for role, seen in seen_modes.items()}
    return out, nominals, modes


def _declare_electrode_mode(
    store: Any, fixture_id: str, mode: str, artifacts: dict[str, list],
    measurement_ids: Iterable[int] | None = None,
) -> None:
    """Record an operator's assertion about how existing spectra were sensed.

    The refusal exists to stop an *unknown* being silently trusted, not to stop the
    operator saying what they know. Someone who remembers fitting the jumper has
    genuine information the database does not, and re-measuring to supply it would be
    wasteful.

    Two constraints keep the affordance from becoming a laundering route:

    **Only ``unknown`` rows are touched.** A spectrum explicitly recorded as
    three-electrode stays refused, because that is not missing information — it is
    information saying the value is uncalibratable (F17). Overriding it would be
    asserting something known to be false; re-import the file if the record itself is
    wrong.

    **The declaration is persisted, not applied in passing.** It is written back to the
    measurement rows, so the next derive does not ask again and the provenance shows
    what was asserted rather than what was measured. The caller re-reads the spectra
    afterwards, so what the derivation sees is what the database now says.

    Roles are inspected **per acquisition**. A role summarised by its newest row would
    report "two" for a set that still contains an unknown-mode sweep, and this branch
    would then skip the very rows it exists to fix.

    **The declaration can name its rows.** *measurement_ids* narrows it to exactly those
    acquisitions; ``None`` keeps the original role-wide sweep, which is still the right
    shape when a whole pre-jumper session is being declared at once. The scoped form
    exists because the role was never a scope: it is a *kind of artifact*, and an
    operator who remembers fitting the jumper for two specific sweeps is asserting
    something about those two sweeps and nothing else. A ``--channel`` filter would not
    do — on the mux16 record the two rows to declare are ch32 and the row to leave alone
    is ch31, so channel happens to separate them *today*, and a ch32 unknown row
    imported next month would be swept in silently by a filter that looked correct when
    it was written.

    An id that names no unknown-mode acquisition is **reported, not ignored**. Silently
    declaring nothing for a mistyped id is a refusal wearing a pass's clothes
    (SUBAGENT_RULES.md §3.1a), and the operator would go on believing the row was
    declared.
    """
    scope = None if measurement_ids is None else {int(i) for i in measurement_ids}
    changed: list[str] = []
    declared: list[int] = []
    for role, items in sorted(artifacts.items()):
        unknown = [a for a in items if (a.electrode_mode or "unknown") == "unknown"]
        if scope is not None:
            # Narrowed, not substituted: the role loop and the fixture clause below
            # still apply, and the id list only removes rows from what they selected.
            unknown = [a for a in unknown if a.measurement_id in scope]
            if not unknown:
                continue    # this role holds none of the named rows — not a mismatch
        if not unknown:
            explicit = sorted({a.electrode_mode for a in items if a.electrode_mode})
            if explicit and mode not in explicit:
                print(f"  ! {role} is recorded as {'/'.join(explicit)}-electrode — not "
                      f"overridden. Re-import the file if that record is wrong.")
            continue
        # `invalid_reason IS NULL`: the unscoped sweep must not assert a mode for rows
        # derive no longer shows the operator.
        sql = ("UPDATE measurements SET electrode_mode = ? "
               "WHERE role = ? AND electrode_mode = 'unknown' "
               "AND (fixture_id = ? OR fixture_id IS NULL) "
               "AND invalid_reason IS NULL")
        params: list[Any] = [mode, role, fixture_id]
        if scope is not None:
            ids = sorted(int(a.measurement_id) for a in unknown
                         if a.measurement_id is not None)
            sql += f" AND measurement_id IN ({', '.join('?' * len(ids))})"
            params.extend(ids)
            declared.extend(ids)
        cur = store._conn.execute(sql, tuple(params))
        if cur.rowcount:
            changed.append(f"{role} ({cur.rowcount} row(s))")
    store._conn.commit()

    unmatched = sorted(scope - set(declared)) if scope is not None else []

    if changed:
        where = (f", scoped to id(s) {', '.join(str(i) for i in sorted(declared))}"
                 if scope is not None else "")
        print(f"  Declared {mode}-electrode for: {', '.join(changed)}{where}")
        print("    Recorded against the measurements — this is now their provenance.")
        # The scope is part of the provenance, not decoration: a declaration naming two
        # rows and one that swept three are different assertions, and the log is the
        # only place that difference survives.
        logger.warning("commissioning_electrode_mode_declared", fixture=fixture_id,
                       mode=mode, roles=changed,
                       scope="measurement_ids" if scope is not None else "all_unknown",
                       requested_ids=sorted(scope) if scope is not None else None,
                       declared_ids=sorted(declared) if scope is not None else None,
                       msg="operator assertion, not a measured fact")
    elif scope is None:
        print(f"  (nothing to declare — no '{fixture_id}' spectra had an unknown mode)")

    if unmatched:
        named = ", ".join(str(i) for i in unmatched)
        print(f"  ! no unknown-mode '{fixture_id}' acquisition for id(s) {named} — "
              f"nothing was declared for them. Check the id, and that the row is "
              f"still 'unknown'.")
        logger.warning("commissioning_electrode_mode_scope_unmatched",
                       fixture=fixture_id, mode=mode, ids=unmatched,
                       msg="named rows were not declared — an unmatched id is a "
                           "declaration that did not happen")


def _print_found(artifacts: dict[str, list], modes: dict[str, str]) -> None:
    """What the database holds, per acquisition rather than per role.

    A role line reading "reference_cap: 3 channel(s) [two-electrode]" hid exactly the
    facts that turned out to matter — that one of the three was recorded at a different
    marking, and one at an unknown mode. Listing them is how an operator can see the
    thing the derivation is about to act on.
    """
    print("Found:")
    for role, items in sorted(artifacts.items()):
        unit = ARTIFACT_NOMINAL_UNITS.get(role, "")
        print(f"  {role}: {len(items)} acquisition(s) "
              f"[{modes.get(role, 'unknown')}-electrode]")
        for acq in items:
            marked = f"{acq.nominal:g} {unit}" if acq.nominal is not None else \
                ("no marking" if unit else "—")
            print(f"      #{acq.measurement_id} ch{acq.channel}: {marked}, "
                  f"{acq.electrode_mode or 'unknown'}-electrode")


def _warn_missing_nominals(
    artifacts: dict[str, list], nominals: dict[str, float],
    overrides: dict[str, float],
) -> None:
    """Say which acquisitions have no marking of their own, and what will be used."""
    for role in sorted(artifacts):
        if role not in ARTIFACT_NOMINAL_UNITS or role in overrides:
            continue
        missing = [a for a in artifacts[role] if a.nominal is None]
        if not missing:
            continue
        where = ", ".join(f"ch{a.channel}" for a in missing)
        if role in nominals:
            print(f"  ⚠ {role}: {where} recorded no marked value — falling back to the "
                  f"role's latest, {nominals[role]:g} "
                  f"{ARTIFACT_NOMINAL_UNITS[role]}.")
        else:
            print(f"  ⚠ {role}: no marked value recorded — its check will be "
                  f"skipped. Re-run it with --nominal, or pass "
                  f"--nominal-{role.split('_')[-1]} here.")


def _sources(artifacts: dict[str, list]) -> dict[str, int]:
    """role → newest contributing ``measurement_id``, for R17 traceability.

    One id per role is lossy where a role has several acquisitions, and deliberately
    so: ``CalibrationSet.sources`` is a pointer back into the record, not a second copy
    of it. The newest is the one an operator asking "which spectrum is this?" means.
    """
    out: dict[str, int] = {}
    for role, items in artifacts.items():
        ids = [a.measurement_id for a in items if a.measurement_id is not None]
        if ids:
            out[role] = max(ids)
    return out


def _cmd_derive(args) -> int:
    declare_ids: list[int] | None = None
    if args.declare_ids:
        # Refused rather than ignored: a scope silently dropped because the mode flag
        # was forgotten would declare EVERY unknown row of every role — the opposite
        # of what was typed, and invisible until the next derive.
        if not args.declare_electrode_mode:
            print("--declare-ids scopes --declare-electrode-mode; pass that too, or "
                  "drop --declare-ids to declare every unknown-mode row.",
                  file=sys.stderr)
            return EXIT_FAILED
        declare_ids = _parse_channels(args.declare_ids)
        if not declare_ids:
            print(f"--declare-ids {args.declare_ids!r} names no measurement id.",
                  file=sys.stderr)
            return EXIT_FAILED

    store, _project = _open_store(args)
    try:
        _report_skipped_invalid(store, args.fixture)
        artifacts, nominals, modes = _load_role_spectra(store, args.fixture)
        if not artifacts:
            print(f"No commissioning spectra found for fixture '{args.fixture}'.",
                  file=sys.stderr)
            print("Run one first:  softae-commission run blank_short --channels 1-8",
                  file=sys.stderr)
            return EXIT_FAILED

        _print_found(artifacts, modes)

        if args.declare_electrode_mode:
            _declare_electrode_mode(
                store, args.fixture, args.declare_electrode_mode, artifacts,
                measurement_ids=declare_ids)
            # Re-read rather than patch in place: the declaration was written to the
            # database, and what derives must be what the record now says.
            artifacts, nominals, modes = _load_role_spectra(store, args.fixture)

        # Each acquisition's own recorded value governs. The flags stay as a role-wide
        # OVERRIDE for a part that was mis-entered at acquisition time — they correct
        # the whole role's records, so they are announced rather than applied quietly.
        overrides: dict[str, float] = {}
        for role, value in (("blank_load", args.nominal_load),
                            ("reference_cap", args.nominal_cap),
                            ("reference_r", args.nominal_r)):
            if value is not None:
                overrides[role] = value
                unit = ARTIFACT_NOMINAL_UNITS.get(role, "")
                print(f"  ! {role}: overriding every acquisition's recorded marking "
                      f"with {value:g} {unit}.")

        _warn_missing_nominals(artifacts, nominals, overrides)
        _warn_open_re_connection(store, args.fixture, artifacts.get("blank_open", []))

        notes: list[str] = []
        try:
            cal = derive_calibration(
                artifacts,
                fixture_id=args.fixture,
                created_at=datetime.now().isoformat(timespec="seconds"),
                hardware_hash_value=hardware_hash(),
                nominals=nominals,
                nominal_overrides=overrides,
                sources=_sources(artifacts),
                all_channels=_parse_channels(args.channels) if args.channels else None,
                representative_channel=args.representative,
                electrode_modes=modes,
                notify=notes.append,
            )
        except CommissioningError as exc:
            # A setup mistake, not a crash: the operator can fix it and re-run, so
            # they get the reason rather than a traceback.
            print()
            print(str(exc), file=sys.stderr)
            return EXIT_FAILED

        if notes:
            print()
            for line in notes:
                print(f"  ⚠ {line}")
            print("    Derived unchanged (warn only). A newer short on the channel "
                  "replaces it; or mark the row with softae-commission invalidate.")
        print()
        print(cal.describe())
        print()

        path = save_calibration(cal)
        store.record_calibration(cal)
        print(f"Wrote {path}")
        print("  ^ commit this: framework §8.5 requires commissioning data to be")
        print("    version-controlled with the code.")
        print("Appended to the calibration history.")

        nxt = next_artifact(cal)
        if nxt:
            print()
            print(f"Next most valuable artifact: {nxt} "
                  f"({ARTIFACT_SETUP.get(nxt, '?')})")
    finally:
        store.close()
    return EXIT_OK


# ── history ──────────────────────────────────────────────────────────────────

def _cmd_history(args) -> int:
    store, _project = _open_store(args)
    try:
        rows = store.calibration_history(args.fixture)
        if not rows:
            print(f"No calibration history for '{args.fixture}'.")
            return EXIT_OK

        print(f"{len(rows)} calibration(s) for '{args.fixture}', oldest first.")
        print("Successive sets on the same hardware ARE a drift measurement.")
        print()
        for row in rows:
            cal = row["calibration"]
            live = "" if row["superseded_at"] else "  ← current"
            shorts = cal.get("R_short_ohm") or {}
            summary = (", ".join(f"ch{k}={float(v):.4g}Ω"
                                 for k, v in sorted(shorts.items())[:4])
                       or "no short blank")
            print(f"  [{row['created_at']}] @{row['hardware_hash'][:8] or '?':8s} "
                  f"{summary}{live}")
    finally:
        store.close()
    return EXIT_OK


# ── invalidate ───────────────────────────────────────────────────────────────

#: Roles ``invalidate`` refuses: these rows are data, not commissioning artifacts.
_DATA_ROLES = frozenset({"sample", DRIFT_REPEAT_ROLE})


def _invalidation_targets(store: Any, ids: list[int]) -> tuple[list[dict], list[str]]:
    """The rows *ids* name, and one refusal per id that may not be touched."""
    rows: list[dict] = []
    refusals: list[str] = []
    for mid in ids:
        row = store._conn.execute(
            "SELECT measurement_id, role, channel, timestamp, invalid_reason "
            "FROM measurements WHERE measurement_id = ?", (mid,)).fetchone()
        if row is None:
            refusals.append(f"#{mid}: no such measurement")
        elif row["role"] in _DATA_ROLES:
            refusals.append(f"#{mid}: role '{row['role']}' is data, not a "
                            f"commissioning artifact")
        else:
            rows.append(dict(row))
    return rows, refusals


def _state(reason: str | None) -> str:
    return "valid" if reason is None else f"invalid ({reason!r})"


def _cmd_invalidate(args) -> int:
    """Mark commissioning rows unusable (or restore them), all or nothing per call."""
    try:
        ids = _parse_channels(args.ids)
    except ValueError:
        ids = []
    if not ids:
        print(f"--ids {args.ids!r} names no measurement id.", file=sys.stderr)
        return EXIT_FAILED
    reason = None if args.undo else str(args.reason).strip()
    if not args.undo and not reason:
        print("--reason must say why the row is unusable.", file=sys.stderr)
        return EXIT_FAILED

    store, _project = _open_store(args)
    try:
        rows, refusals = _invalidation_targets(store, ids)
        if refusals:
            # Checked for every id before any write, so a refusal never leaves the
            # call half-applied.
            for line in refusals:
                print(f"  ! {line}", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        for row in rows:
            mid = row["measurement_id"]
            old = (store.clear_measurement_invalid(mid) if args.undo
                   else store.set_measurement_invalid(mid, reason))
            print(f"  #{mid} {row['role']} ch{row['channel']} {row['timestamp']}: "
                  f"{_state(old)} -> {_state(reason)}")
    finally:
        store.close()
    print("derive skips invalid rows; status lists them.")
    return EXIT_OK


# ── declare-re-connection ────────────────────────────────────────────────────

#: The only rows the declaration may change, as SQL. The check and the UPDATE both use
#: it, so a row that stops qualifying in between is left alone rather than swept in.
_DECLARABLE = ("role = 'blank_open' AND re_connection = 'unverified' "
               "AND invalid_reason IS NULL")


class _RowsMoved(Exception):
    """The UPDATE matched fewer rows than the check approved; rolls the call back."""


def _re_declaration_targets(store: Any, ids: list[int]) -> tuple[list[dict], list[str]]:
    """The rows *ids* name, and every reason each refused id may not be declared."""
    rows: list[dict] = []
    refusals: list[str] = []
    for mid in ids:
        row = store._conn.execute(
            "SELECT measurement_id, role, channel, timestamp, re_connection, "
            "invalid_reason FROM measurements WHERE measurement_id = ?",
            (mid,)).fetchone()
        if row is None:
            refusals.append(f"#{mid}: no such measurement")
            continue
        why = []
        if row["role"] != "blank_open":
            why.append(f"role '{row['role']}', not blank_open")
        if row["re_connection"] != "unverified":
            why.append(f"re_connection is '{row['re_connection']}', not 'unverified'")
        if row["invalid_reason"] is not None:
            why.append(f"marked invalid ({row['invalid_reason']!r})")
        if why:
            refusals.append(f"#{mid}: {'; '.join(why)}")
        else:
            rows.append(dict(row))
    return rows, refusals


def _cmd_declare_re_connection(args) -> int:
    """Correct the RE state of stored open blanks, all or nothing, with a recorded reason.

    For opens whose jumper answer was given but never copied into ``re_connection``
    (``run`` before 2026-12-02). An operator assertion, like ``--declare-electrode-mode``,
    so it moves rows only out of ``unverified``: a recorded state is never overwritten.
    The record is a ``commissioning`` run whose annotation names the ids, the states and
    the reason; it is opened first and finished ``done`` in the same commit as the rows.
    Nothing is re-derived.
    """
    try:
        ids = _parse_channels(args.ids)
    except ValueError:
        ids = []
    if not ids:
        print(f"--ids {args.ids!r} names no measurement id.", file=sys.stderr)
        return EXIT_FAILED
    reason = str(args.reason).strip()
    if not reason:
        print("--reason must say how the RE connection is known.", file=sys.stderr)
        return EXIT_FAILED
    to_state = args.re_connection

    store, _project = _open_store(args)
    # First, on every path past here: --project defaults to the production store, so
    # the operator sees which one a correction lands in before reading what it did.
    print(f"store: {store.project_dir}", flush=True)
    try:
        rows, refusals = _re_declaration_targets(store, ids)
        if refusals:
            for line in refusals:
                print(f"  ! {line}", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        spec = format_channel_spec(ids)
        run_id = store.start_run(
            "declare_re_connection", mode="commissioning",
            annotation=(f"re_connection declared on {len(ids)} row(s), blank_open "
                        f"#{spec}: unverified -> {to_state}; reason: {reason}"))
        finalize = run_finalizer(store, run_id)
        try:
            with store._conn:       # the rows and the run's 'done': both or neither
                cur = store._conn.execute(
                    f"UPDATE measurements SET re_connection = ? WHERE {_DECLARABLE} "
                    f"AND measurement_id IN ({', '.join('?' * len(ids))})",
                    (to_state, *ids))
                if cur.rowcount != len(ids):
                    raise _RowsMoved(cur.rowcount)
                store.finish_run(run_id, "done")
        except _RowsMoved as moved:
            finalize("error")
            print(f"  ! {moved.args[0]} of {len(ids)} row(s) still qualified at write "
                  f"time; another writer changed the rest.", file=sys.stderr)
            print("Nothing was changed.", file=sys.stderr)
            return EXIT_FAILED
        except BaseException:
            finalize("error")
            raise
        for row in rows:
            print(f"  #{row['measurement_id']} blank_open ch{row['channel']} "
                  f"{row['timestamp']}: unverified -> {to_state}")
        logger.warning("commissioning_re_connection_declared", run_id=run_id,
                       measurement_ids=ids, from_state="unverified", to_state=to_state,
                       reason=reason, msg="operator assertion, not a measured fact")
    finally:
        store.close()
    print(f"{len(ids)} row(s) declared {to_state}; recorded as run {run_id}.")
    return EXIT_OK


# ── import ───────────────────────────────────────────────────────────────────

def _cmd_import(args) -> int:
    """Register an existing spectrum file as a commissioning artifact.

    Re-commissioning does not always mean re-measuring. A spectrum already on disk —
    from an earlier session, another rig, or a bench instrument's own export — is just
    as valid an artifact provided its **electrode mode is declared honestly**, which is
    why ``--electrode-mode`` is required here rather than defaulted.

    This is also the only route back for a spectrum that was measured before the mode
    was recorded: if you know the jumper was fitted, re-import it saying so, and the
    derivation will accept it. If you do not know, it stays refused, which is correct.
    """
    from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS as _UNITS
    from softae.analysis.eis.calibration import electrode_mode_ok
    from softae.analysis.eis_data import EISResult

    src = Path(args.file).expanduser()
    if not src.exists():
        print(f"No such file: {src}", file=sys.stderr)
        return EXIT_FAILED

    unit = _UNITS.get(args.role)
    if unit and args.nominal is None:
        print(f"'{args.role}' needs --nominal (its marked value, in {unit}).",
              file=sys.stderr)
        return EXIT_FAILED

    ok, why = electrode_mode_ok(args.role, args.electrode_mode)
    if not ok:
        # Refused here rather than at derive time: importing a spectrum that can never
        # be used, and only discovering it later, wastes the operator's attention twice.
        print(why, file=sys.stderr)
        return EXIT_FAILED

    # R19: an open-cell blank requires RE tied to CE, and the fact must be recorded.
    # Warned rather than refused, because the state is an operator assertion about the
    # past and refusing would only push it to be asserted untruthfully. The measured
    # difference is not subtle: floating, seven nominally identical channels gave
    # capacitances uncorrelated with their true values (Spearman +0.11) and α spanning
    # 6.1–22.9, while the same channel repeated across sessions moved 56%.
    if args.role == "blank_open" and args.re_connection != "tied_to_ce":
        print(_r19_warning(args.re_connection), file=sys.stderr)

    try:
        eis = EISResult.load(src)
    except Exception as exc:
        print(f"Could not read {src}: {exc}", file=sys.stderr)
        return EXIT_FAILED

    store, _project = _open_store(args)
    try:
        channel = args.channel if args.channel is not None else int(
            getattr(eis, "channel", 0) or 0)
        eis.channel = channel

        run_id = store.start_run(f"import_{args.role}", mode="commissioning",
                                 annotation=f"imported {src.name}")
        # One of this module's three `start_run` sites (`run`, `declare-re-connection`,
        # `import`). They are alternatives, not nested — `import` opens its own store
        # and never runs a workflow — so it needs its own finalizer rather than sharing one.
        finalize = run_finalizer(store, run_id)
        try:
            # The row must name the store's own copy, not the source: `load` points
            # `raw_file_path` at the source, and a relative or outside source either
            # does not resolve from the project (derive drops the row) or resolves to
            # a file that can move or change. Named by run id, so a second import of
            # the same role and channel does not overwrite the first one's copy.
            dest = Path(store.project_dir) / "eis" / f"{run_id}_ch{channel}.csv"
            if src.resolve() != dest.resolve():
                eis.save(dest)
            eis.raw_file_path = str(dest)

            mid = store.record_measurement(
                run_id, eis, role=args.role, fixture_id=args.fixture,
                nominal_value=args.nominal, electrode_mode=args.electrode_mode,
                re_connection=args.re_connection,
            )
            finalize("done")
            stored = store._conn.execute(
                "SELECT eis_file_path FROM measurements WHERE measurement_id = ?",
                (mid,)).fetchone()[0]
            print(f"Imported {src.name} as {args.role} on ch{channel} "
                  f"({args.electrode_mode}-electrode), measurement #{mid}")
            print(f"  stored: {stored}")
            print(f"  then:  softae-commission derive --fixture {args.fixture}")
        finally:
            # Idempotent; a no-op once "done" is recorded. A failed `eis.save` or
            # `record_measurement` would otherwise leave the row open forever.
            finalize("error")
    finally:
        store.close()
    return EXIT_OK


# ── Entry point ──────────────────────────────────────────────────────────────

def _default_fixture() -> str:
    """``[eis.fixture] fixture_id``, so the CLI and the engine cannot drift apart.

    Commissioning ``mux16`` while the analysis engine looks for ``default`` would
    produce a calibration nothing ever applies — visible nowhere, because both halves
    behave correctly in isolation. One source of truth removes the possibility.
    """
    try:
        from softae.analysis.eis.settings import eis_settings

        return eis_settings().fixture.fixture_id or "default"
    except Exception:
        return "default"


def build_parser() -> argparse.ArgumentParser:
    default_fixture = _default_fixture()
    p = argparse.ArgumentParser(
        prog="softae-commission",
        description="Acquire and derive the EIS commissioning calibration.",
        epilog="Order by value per hour of bench time: "
               "short blank -> load blank -> reference capacitor.",
    )
    add_verbosity_flag(p)
    sub = p.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="what is calibrated and what to run next")
    st.add_argument("--fixture", default=default_fixture,
                     help=f"fixture id (default: {default_fixture})")
    st.add_argument("--project",
                    help="project directory (default: [data] project_dir)")
    st.set_defaults(func=_cmd_status)

    run = sub.add_parser("run", help="acquire one commissioning artifact")
    run.add_argument("role", choices=list(COMMISSIONING_ROLES))
    run.add_argument("--channels", default="1", help='e.g. "1, 3-6"')
    run.add_argument("--fixture", default=default_fixture,
                     help=f"fixture id (default: {default_fixture})")
    run.add_argument("--project",
                     help="project directory (default: [data] project_dir)")
    run.add_argument("--nominal", type=float,
                     help="the part's marked value (ohms / farads)")
    run.add_argument("--electrode-mode", choices=("two", "three"),
                     dest="electrode_mode", default=None,
                     help="how the cell is sensed; two-terminal references REQUIRE "
                          "'two' (RE tied to CE). Prompted when omitted, and "
                          "MANDATORY alongside --yes.")
    run.add_argument("--yes", "-y", action="store_true",
                     help="skip the 'is the hardware in place?' prompt. Does NOT "
                          "answer the jumper question: --electrode-mode two must be "
                          "given explicitly with it.")
    run.add_argument("--re-connection", dest="re_connection",
                     choices=list(RE_STATES), default=None,
                     help="what closed the RE loop (R19). Default: tied_to_ce, taken "
                          "from the jumper answer (--electrode-mode two or the "
                          "prompt). Give it only to record something else.")
    run.add_argument("--preset", default=DEFAULT_PRESET,
                     help=f"[eis_presets] sweep to measure with (default: "
                          f"{DEFAULT_PRESET}). Unknown names are refused.")
    run.add_argument("--mock", action="store_true")
    run.set_defaults(func=_cmd_run)

    imp = sub.add_parser(
        "import", help="register an existing spectrum file as an artifact")
    imp.add_argument("role", choices=list(COMMISSIONING_ROLES))
    imp.add_argument("--file", required=True, help="path to an EIS spectrum file")
    imp.add_argument("--electrode-mode", choices=("two", "three"),
                     dest="electrode_mode", required=True,
                     help="REQUIRED: declaring it is the point of importing")
    imp.add_argument("--channel", type=int,
                     help="channel (default: whatever the file records)")
    imp.add_argument("--fixture", default=default_fixture,
                     help=f"fixture id (default: {default_fixture})")
    imp.add_argument("--nominal", type=float,
                     help="the part's marked value (ohms / farads)")
    imp.add_argument("--re-connection", dest="re_connection",
                     choices=list(RE_STATES), default="unverified",
                     help="what closed the control loop (R19). 'tied_to_ce' for any "
                          "two-terminal reference and for open blanks")
    imp.add_argument("--project",
                     help="project directory (default: [data] project_dir)")
    imp.set_defaults(func=_cmd_import)

    der = sub.add_parser("derive", help="build the calibration from recorded spectra")
    der.add_argument("--fixture", default=default_fixture,
                     help=f"fixture id (default: {default_fixture})")
    der.add_argument("--project",
                     help="project directory (default: [data] project_dir)")
    der.add_argument("--channels", help="full channel set, to record which are assumed")
    der.add_argument("--representative", type=int,
                     help="channel whose constants unmeasured channels inherit")
    der.add_argument("--declare-electrode-mode", choices=("two", "three"),
                     dest="declare_electrode_mode", default=None,
                     help="assert how spectra with an UNKNOWN mode were sensed, and "
                          "record it. Never overrides an explicitly recorded mode.")
    der.add_argument("--declare-ids", dest="declare_ids", default=None,
                     metavar="IDS",
                     help='scope --declare-electrode-mode to these measurement ids, '
                          'e.g. "1931,1932" or "1931-1932". Without it the declaration '
                          'sweeps EVERY unknown-mode row of every role present.')
    # Overrides, not inputs: each acquisition's own recorded marking governs by
    # default. These exist for a part mis-entered at acquisition time, and they apply
    # to EVERY acquisition of that role.
    der.add_argument("--nominal-load", type=float,
                     help="OVERRIDE every load blank's recorded marking, ohms")
    der.add_argument("--nominal-cap", type=float,
                     help="OVERRIDE every reference capacitor's marking, farads")
    der.add_argument("--nominal-r", type=float,
                     help="OVERRIDE every reference resistor's marking, ohms")
    der.set_defaults(func=_cmd_derive)

    hist = sub.add_parser("history", help="successive calibrations = drift")
    hist.add_argument("--fixture", default=default_fixture,
                     help=f"fixture id (default: {default_fixture})")
    hist.add_argument("--project",
                      help="project directory (default: [data] project_dir)")
    hist.set_defaults(func=_cmd_history)

    inv = sub.add_parser(
        "invalidate", help="mark commissioning rows unusable, so derive skips them")
    inv.add_argument("--ids", required=True, metavar="IDS",
                     help='measurement ids, e.g. "4583,3487-3488"')
    mark = inv.add_mutually_exclusive_group(required=True)
    mark.add_argument("--reason", help="why the rows are unusable (recorded)")
    mark.add_argument("--undo", action="store_true",
                      help="clear the mark, making the rows usable again")
    inv.add_argument("--project",
                     help="project directory (default: [data] project_dir)")
    inv.set_defaults(func=_cmd_invalidate)

    dre = sub.add_parser(
        "declare-re-connection",
        help="record how stored open blanks' RE was connected (from 'unverified' only)")
    dre.add_argument("--ids", required=True, metavar="IDS",
                     help='blank_open measurement ids, e.g. "4600-4631"')
    dre.add_argument("--re-connection", dest="re_connection", required=True,
                     choices=[s for s in RE_STATES if s != "unverified"],
                     help="the state to record (R19: tied_to_ce for a jumpered open)")
    dre.add_argument("--reason", required=True,
                     help="how the connection is known (recorded with the change)")
    dre.add_argument("--project",
                     help="project directory (default: [data] project_dir)")
    dre.set_defaults(func=_cmd_declare_re_connection)

    for parser in (st, run, imp, der, hist, inv, dre):
        add_verbosity_flag(parser)
    return p


def main(argv: list[str] | None = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    # Before dispatch, so every subcommand is covered and there is exactly one
    # place the level is decided.
    configure_logging(getattr(args, "verbose", False))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return EXIT_FAILED


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
