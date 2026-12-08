"""Helpers shared by the ``softae-commission`` subcommand modules.

The hub is :mod:`softae.tools.commission`; this module and its siblings
(``commission_rows``, ``commission_run``, ``commission_records``) hold the code it
dispatches to. Siblings import from here and never from the hub: under
``python -m softae.tools.commission`` the hub is ``__main__``, and a sibling importing it
by name would load a second copy with its own globals, so a patch or state on one would
not be seen through the other.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import structlog

from softae.core import project_arg
from softae.core.channel_spec import ChannelSpecError, parse_channel_spec

#: One logger object for the hub and every sibling, named as the hub's always was, so a
#: test patching ``commission.logger`` reaches every caller wherever it now lives.
logger = structlog.get_logger("softae.tools.commission")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_DECLINED = 2
#: Another live process holds the rig; returned only before anything is written or
#: measured. Same code as ``softae-campaign``, ``env-hold`` and ``softae-board``.
EXIT_BUSY = 4


def _parse_channels(text: str, *, ids: bool = False) -> list[int]:
    """``"1, 3-6"`` → ``[1, 3, 4, 5, 6]`` in entry order, through the shared parser.

    Entry order because ``run`` measures channels in the order typed. ``ids=True``
    parses measurement ids (``--declare-ids``, ``--ids``): the same syntax, no
    32-channel ceiling, but none past SQLite's INTEGER (``channel_spec.ID_MAX``). Raises :class:`ChannelSpecError` on an empty, malformed,
    reversed or out-of-range spec — never a silent empty list.
    """
    return parse_channel_spec(text, max_ch=None if ids else 32, order="as-written")


def _parse_or_refuse(option: str, text: str, *, ids: bool = False) -> list[int] | None:
    """The parsed list, or ``None`` after one stderr line naming option, text and reason."""
    try:
        return _parse_channels(text, ids=ids)
    except ChannelSpecError as exc:
        print(f"{option} {text!r}: {exc}", file=sys.stderr)
        return None


def _given_but_empty(option: str, text: str | None, absent_means: str, *,
                     name: str = "at least one") -> bool:
    """True, after one stderr line, if *option* was typed with nothing in it.

    Given-but-empty is not absent: ``--declare-ids ""`` read as "no scope" declared every
    unknown-mode row, the opposite of what typing a scope means. So the test is
    ``is not None``, and an empty value is refused rather than defaulted.
    """
    if text is None or text.strip():
        return False
    print(f"{option} {text!r}: given but empty; name {name}, or leave {option} "
          f"out ({absent_means}).", file=sys.stderr)
    return True


def _add_nominal_uncertainty_flag(parser: Any) -> None:
    """``--nominal-uncertainty-pct``, identical on ``run`` and ``import``."""
    parser.add_argument(
        "--nominal-uncertainty-pct", dest="nominal_uncertainty_pct", type=float,
        default=None, metavar="PCT",
        help="± on the --nominal value, in percent (part tolerance or meter accuracy). "
             "Omit if not known: recorded as unknown, never zero.")


def _refuse_nominal_uncertainty(args) -> bool:
    """True, after one stderr line, if ``--nominal-uncertainty-pct`` cannot be recorded.

    ``run`` and ``import`` share it, and call it before any store, prompt or instrument
    opens. Zero is refused with the rest of the out-of-range values: unknown is spelled
    by leaving the flag out, never as 0 (SUBAGENT_RULES §3.1a).
    """
    from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS

    u = getattr(args, "nominal_uncertainty_pct", None)
    if u is None:
        return False
    if args.role not in ARTIFACT_NOMINAL_UNITS:
        why = f": {args.role!r} takes no reference value; nothing to attach it to."
    elif args.nominal is None:
        why = f" {u:g}: needs --nominal; it is the uncertainty of that value."
    elif not (math.isfinite(u) and 0.0 < u < 100.0):
        why = (f" {u:g}: must be a finite percentage above 0 and below 100; leave it "
               f"out if not known.")
    else:
        return False
    print(f"--nominal-uncertainty-pct{why}", file=sys.stderr)
    return True


def _reference_value_text(role: str, nominal: float | None, u: float | None) -> str | None:
    """``reference value: …`` as ``run`` and ``import`` print it; None for a role
    without a reference value. An absent ``u`` reads as unknown, never as ±0."""
    from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS

    unit = ARTIFACT_NOMINAL_UNITS.get(role)
    if unit is None or nominal is None:
        return None
    if u is None:
        return f"reference value: {nominal:g} {unit}, uncertainty unknown (not entered)"
    return f"reference value: {nominal:g} {unit} ±{u:g} % (entered)"


def _project_given_but_empty(args) -> bool:
    """True, after one stderr line, if ``--project`` was typed with nothing in it: the
    shared :mod:`~softae.core.project_arg` rule :func:`_open_store` applies, callable
    before it by a subcommand that opens its store late (``run``)."""
    if args.project is None:
        return False
    try:
        project_arg.given(args.project,
                          absent_means=f"the store is then {_default_project(args)}")
    except project_arg.BlankProjectError as exc:
        print(exc, file=sys.stderr)
        return True
    return False


def _open_store(args):
    """The project store, defaulting to the one the GUI and campaigns already use.

    ``--project`` was originally required, which is a bad demand to make of someone
    standing at the rig with a jumper in one hand: the answer is not a choice, it is
    *the same store as everything else*, and the operator has no reason to know its
    path. Defaulting to ``[data] project_dir`` also makes ``derive`` work across
    sessions without anyone remembering which directory the last one used — which is
    the whole point of acquiring artifacts weeks apart.

    Only an *absent* ``--project`` defaults. Given but empty (``--project "$P"`` with
    ``P`` unset) is refused with ``SystemExit(EXIT_FAILED)`` before anything is opened:
    defaulting it would put the writes of someone who named a store into production,
    and a whitespace value would be a store in the current directory. Raised rather
    than returned so no caller needs its own check. A given value is used stripped:
    ``" /x"`` would otherwise be a directory literally named so, relative to here.
    """
    from softae.config import loader
    from softae.core.data_store import DataStore

    if _project_given_but_empty(args):
        raise SystemExit(EXIT_FAILED)
    project = project_arg.resolve(args.project, mock=getattr(args, "mock", False))
    return DataStore(project, db_filename=loader.data_db_filename()), project


def _default_project(args) -> str:
    """``[data] project_dir``, or its ``mock`` subdirectory for a ``--mock`` run."""
    return project_arg.default_project(mock=getattr(args, "mock", False))


def _r19_warning(re_connection: str) -> str:
    """R19's text for an open blank not recorded tied; ``import`` and ``run`` share it."""
    return (f"  ! R19: an open blank floats the RE unless it is tied to CE. Recorded "
            f"re_connection = '{re_connection}'; if the jumper was in fact fitted, "
            f"record it with --re-connection tied_to_ce.")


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
