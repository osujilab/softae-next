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

This module is the hub: the parser, ``main``, ``status`` and ``derive``, which stay here
because tests patch their collaborators (``save_calibration``, ``resolve_calibration``,
``_default_fixture``) on this module. The rest lives in siblings, re-exported here:

=======================  ==============================================================
``commission_common``    the shared logger, exit codes, channel parsing, store, spectra
``commission_rows``      what the store holds for a fixture, as ``status``/``derive`` read it
``commission_run``       ``run``: the only path that drives hardware
``commission_records``   ``history``, ``invalidate``, ``declare-re-connection``, ``import``
``commission_marking``   ``derive``'s marking check: measured vs entered reference value
=======================  ==============================================================

Siblings import ``commission_common`` only, never this module (it is ``__main__`` under
``python -m``, and importing it by name would load a second copy).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from softae.analysis.eis.calibration import (
    ARTIFACT_NOMINAL_UNITS,
    COMMISSIONING_ROLES,
    describe_or_absent,
    hardware_hash,
    load_calibration,
    resolve_calibration,
    save_calibration,
)
from softae.analysis.eis.policy import RE_STATES
from softae.core.channel_spec import format_channel_spec
from softae.tools import (
    add_verbosity_flag,
    configure_logging,
    use_utf8_console,
)

# Names imported but unused here are re-exports: tests and `softae.tools.board_baseline`
# import (or patch) them through this path. A patch on the hub reaches only callers in
# the hub, so a test patching a name whose caller lives in a sibling patches the sibling.
from softae.tools.commission_common import (
    EXIT_BUSY,  # noqa: F401  -- re-export; the calibration launcher reads it here
    EXIT_DECLINED,  # noqa: F401  -- re-export
    EXIT_FAILED,
    EXIT_OK,
    _add_nominal_uncertainty_flag,
    _given_but_empty,
    _open_store,
    _parse_channels,  # noqa: F401  -- re-export; tests import it from the hub
    _parse_or_refuse,
    _r19_warning,  # noqa: F401  -- re-export
    _read_spectrum,  # noqa: F401  -- re-export
    logger,  # noqa: F401  -- re-export; the one logger every sibling shares
)
from softae.tools.commission_marking import _print_marking_check
from softae.tools.commission_records import (
    _cmd_declare_re_connection,
    _cmd_history,
    _cmd_import,
    _cmd_invalidate,
    _re_declaration_targets,  # noqa: F401  -- re-export; patch it on commission_records
)
from softae.tools.commission_rows import (
    _declare_electrode_mode,
    _invalid_rows,
    _load_role_spectra,
    _open_re_in_use,
    _print_found,
    _print_invalid_lines,
    _report_skipped_invalid,
    _sources,
    _warn_missing_nominals,
    _warn_open_re_connection,
)
from softae.tools.commission_run import (
    DEFAULT_PRESET,
    _cmd_run,
    _describe_sweep,  # noqa: F401  -- re-export
    _resolve_preset,  # noqa: F401  -- re-export
    _write_sweep_scripts,  # noqa: F401  -- re-export
)
from softae.workflows.commissioning import (
    ARTIFACT_SETUP,
    CommissioningError,
    derive_calibration,
    next_artifact,
)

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


# ── derive ───────────────────────────────────────────────────────────────────

def _cmd_derive(args) -> int:
    # Both checked before the store opens, so nothing has been written by a refusal.
    if (_given_but_empty("--declare-ids", args.declare_ids,
                         "the declaration then covers every unknown-mode row")
            or _given_but_empty("--channels", args.channels,
                                "no channel is then recorded as assumed")):
        return EXIT_FAILED
    declare_ids: list[int] | None = None
    if args.declare_ids is not None:
        # Refused rather than ignored: a scope silently dropped because the mode flag
        # was forgotten would declare EVERY unknown row of every role — the opposite
        # of what was typed, and invisible until the next derive.
        if not args.declare_electrode_mode:
            print("--declare-ids scopes --declare-electrode-mode; pass that too, or "
                  "drop --declare-ids to declare every unknown-mode row.",
                  file=sys.stderr)
            return EXIT_FAILED
        declare_ids = _parse_or_refuse("--declare-ids", args.declare_ids, ids=True)
        if declare_ids is None:
            return EXIT_FAILED
    # Parsed before the store opens, so a typo is refused before
    # --declare-electrode-mode below has written anything.
    all_channels: list[int] | None = None
    if args.channels is not None:
        all_channels = _parse_or_refuse("--channels", args.channels)
        if all_channels is None:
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
                all_channels=all_channels,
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
        _print_marking_check(store, artifacts, cal, nominals, overrides)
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
    _add_nominal_uncertainty_flag(run)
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
    _add_nominal_uncertainty_flag(imp)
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
