"""Report directories: created exclusively, files opened ``"x"``, nothing ever replaced.

``<project>/reports/<pipeline>/<UTC stamp>_<slug>/`` by default (ruling R11): in the
project data root, which outlives the session, never the scratchpad (SUBAGENT_RULES §8).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path


class ReportExists(FileExistsError):
    """The report directory or one of its files already exists; nothing was replaced."""


def slugify(text: str, limit: int = 48) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "-", text).strip("-")[:limit] or "report"


def default_report_dir(project_dir: Path, pipeline: str, slug: str,
                       now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return Path(project_dir) / "reports" / pipeline / f"{stamp}_{slugify(slug)}"


def create_report_dir(path: Path) -> Path:
    """Make *path* (parents as needed); an existing *path* is refused, never reused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise ReportExists(f"report directory already exists: {path}") from exc
    return path


def _target(report_dir: Path, relative: str) -> Path:
    target = Path(report_dir) / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_text(report_dir: Path, relative: str, text: str) -> Path:
    target = _target(report_dir, relative)
    try:
        with open(target, "x", encoding="utf-8", newline="") as fh:
            fh.write(text)
    except FileExistsError as exc:
        raise ReportExists(f"report file already exists: {target}") from exc
    return target


def open_binary(report_dir: Path, relative: str):
    """An exclusive binary handle (for figures); the caller closes it."""
    target = _target(report_dir, relative)
    try:
        return open(target, "xb")
    except FileExistsError as exc:
        raise ReportExists(f"report file already exists: {target}") from exc
