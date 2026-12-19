"""``softae-analyze``: the conductivity analysis suite's command line (read-only).

    python -m softae.tools.analyze load     --project P [selection] [--out DIR]
    python -m softae.tools.analyze outcomes --project P --run R [--x AXIS] [--keep F=V]
                                            [--series FIELD] [--read latest|first|all]
                                            [--mix basis_class] [--out DIR]

Subcommands come from :data:`softae.reports.SUBCOMMANDS`, so a pipeline lane adds one
line there and never edits this file. The store is opened ``mode=ro``; a report goes to
``<project>/reports/<pipeline>/<UTC stamp>_<slug>/`` (or ``--out``, which must not
exist) and nothing is ever overwritten. A live run is refused without ``--allow-live``.
Spec: ``docs/SubAgent docs/conductivity_analysis_suite.md`` §7.
"""

from __future__ import annotations

import argparse
import importlib
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from softae.core import project_arg
from softae.core.run_summary import SummaryReadError
from softae.reports import SUBCOMMANDS
from softae.reports.contract import LiveRunRefused, Selection, SelectionError
from softae.reports.flags import PoolRefused
from softae.reports.report_dir import ReportExists
from softae.reports.sources import connect_ro, store_path
from softae.reports.style import FooterRefused
from softae.tools import add_verbosity_flag, configure_logging, use_utf8_console
from softae.tools.campaign import EXIT_DECLINED, EXIT_FAILED, EXIT_OK, EXIT_USAGE


def _utc(text: str) -> datetime:
    stamp = datetime.fromisoformat(text)
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def add_selection_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--project", required=True, help="data project dir (holds db/ and runs/)")
    for flag, what in (("--run", "a run id or unique run-id prefix"),
                       ("--campaign", "an experiments.campaign name"),
                       ("--stage", "a parsed stage (fixedcast, refcast, batch1hand, …)"),
                       ("--board", "a board id"), ("--mode", "an experiments.workflow_mode"),
                       ("--role", "a record role (sample, reference, reference_r, …)")):
        p.add_argument(flag, action="append", default=[], help=f"{what}; repeatable")
    p.add_argument("--since", type=_utc, default=None, help="runs started at/after (UTC ISO)")
    p.add_argument("--until", type=_utc, default=None, help="runs started before (UTC ISO)")
    p.add_argument("--allow-live", action="store_true",
                   help="read runs still writing rows (recorded in the manifest)")
    p.add_argument("--no-spectra", action="store_true",
                   help="skip reading payloads (no |Z| counts or payload hashes)")
    p.add_argument("--out", default=None,
                   help="report directory to create (must not exist); default under "
                        "<project>/reports/")


def selection_from_args(args: argparse.Namespace) -> Selection:
    return Selection(runs=tuple(args.run), campaigns=tuple(args.campaign),
                     stages=tuple(args.stage), boards=tuple(args.board),
                     modes=tuple(args.mode), roles=tuple(args.role), since=args.since,
                     until=args.until, allow_live=args.allow_live,
                     read_spectra=not args.no_spectra)


def _modules() -> dict[str, Any]:
    return {name: importlib.import_module(path) for name, path in SUBCOMMANDS}


def build_parser(modules: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    modules = modules or _modules()
    parser = argparse.ArgumentParser(
        prog="softae-analyze", description="Read-only reports over stored conductivity data.")
    add_verbosity_flag(parser)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, module in modules.items():
        p = sub.add_parser(name, help=module.HELP, description=module.HELP)
        add_selection_arguments(p)
        module.add_arguments(p)
        add_verbosity_flag(p)
    return parser


def main(argv: "list[str] | None" = None) -> int:
    use_utf8_console()
    modules = _modules()
    args = build_parser(modules).parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    project = Path(project_arg.given_or_exit(args.project, exit_code=EXIT_USAGE,
                                             absent_means=None)).expanduser()
    try:
        selection = selection_from_args(args)
        conn = connect_ro(store_path(project))
        try:
            return modules[args.command].run(args, conn, project, selection) or EXIT_OK
        finally:
            conn.close()
    except (LiveRunRefused, PoolRefused, ReportExists, FooterRefused) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return EXIT_DECLINED
    except (SelectionError, ValueError) as exc:
        print(f"Usage: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (SummaryReadError, sqlite3.Error, OSError) as exc:
        print(f"Read failure: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
