"""Conductivity analysis suite: a read-only standard read of stored data.

Spec: ``docs/SubAgent docs/conductivity_analysis_suite.md``. One loader turns stored
records into one table (:mod:`softae.reports.loader`); pipelines read that table and
write report directories. Nothing here writes to the store.
"""

from __future__ import annotations

#: ``softae-analyze`` subcommands: ``(name, module)``. Each module defines ``HELP``,
#: ``add_arguments(parser)`` and ``run(args, conn, project_dir, selection) -> int``.
#: One line per pipeline, so parallel lanes each append a line and never edit the CLI.
SUBCOMMANDS: tuple[tuple[str, str], ...] = (
    ("load", "softae.reports.loader"),
    ("outcomes", "softae.reports.pipelines.outcomes"),
)
