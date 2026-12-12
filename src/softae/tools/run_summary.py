"""``softae-run-summary``: regenerate a campaign run's per-well summary from stored data.

    softae-run-summary <run_id> --project <dir> [--out DIR | --stdout] [-v]

The same builder the finish hook runs (``softae.core.run_summary``), so a regenerated
summary and a hook-written one agree. The store is opened read-only; nothing under it is
ever replaced — an existing summary is a refusal, and there is no overwrite flag.
Spec: ``docs/SubAgent docs/run_summary.md`` §6.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from softae.core import project_arg
from softae.core import run_summary as rs
from softae.tools import add_verbosity_flag, configure_logging, use_utf8_console
from softae.tools.campaign import EXIT_DECLINED, EXIT_FAILED, EXIT_OK, EXIT_USAGE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="softae-run-summary",
        description="Write run_summary.md + run_summary.csv for a finished campaign run.")
    p.add_argument("run_id", help="the run to summarise")
    p.add_argument("--project", required=True, help="data project dir (holds db/ and runs/)")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--out", default=None,
                       help="write the pair into DIR instead of the run directory")
    where.add_argument("--stdout", action="store_true",
                       help="print the Markdown instead of writing files")
    add_verbosity_flag(p)
    return p


def _refuse(message: str) -> int:
    print(f"Refused: {message}", file=sys.stderr)
    return EXIT_DECLINED


def main(argv: "list[str] | None" = None) -> int:
    use_utf8_console()
    args = build_parser().parse_args(argv)
    configure_logging(getattr(args, "verbose", False))
    project = Path(project_arg.given_or_exit(args.project, exit_code=EXIT_USAGE,
                                             absent_means=None)).expanduser()
    try:
        conn = rs.connect_ro(rs.store_path(project))
        try:
            summary = rs.collect_run_summary(conn, project, args.run_id)
        finally:
            conn.close()
    except rs.UnknownRunError as exc:
        print(f"Unknown run: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except rs.SummaryRefused as exc:
        return _refuse(str(exc))
    except (rs.SummaryReadError, sqlite3.Error, OSError) as exc:
        print(f"Read failure: {exc}", file=sys.stderr)
        return EXIT_FAILED
    if summary.finished_at is None and not args.stdout:
        return _refuse(f"run {args.run_id} has not finished (still running, or died before "
                       "recovery marked it); use --stdout to preview")
    markdown, csv_text = rs.render_pair(summary, "regenerated")
    if args.stdout:
        print(markdown, end="")
        return EXIT_OK
    out_dir = Path(args.out) if args.out else project / "runs" / args.run_id
    try:
        paths = rs.write_run_summary(out_dir, markdown, csv_text)
    except rs.SummaryExists as exc:
        return _refuse(f"{exc}; nothing was written")
    except OSError as exc:
        print(f"Write failure: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for path in paths:
        print(f"wrote {path}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
