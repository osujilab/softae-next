"""The manifest written beside every report (spec §7): what was read, by which code.

Git is queried read-only (``rev-parse`` and ``status --porcelain`` with optional locks
off, so not even the index stat cache is refreshed). A machine without git, or a tree
that is not a checkout, records ``unknown`` rather than failing the report.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from softae.reports.contract import FLAGS, RULINGS, UNKNOWN

_PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass
class Manifest:
    id: str
    created_utc: str
    pipeline: str
    selection: dict[str, Any]
    store: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)
    code: dict[str, Any] = field(default_factory=dict)
    replay: dict[str, Any] = field(default_factory=dict)
    rulings: list[str] = field(default_factory=lambda: list(RULINGS))
    overrides: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def git_short(self) -> str:
        head = self.code.get("git_head") or UNKNOWN
        return head[:7] + ("+dirty" if self.code.get("git_dirty") else "") \
            if head != UNKNOWN else UNKNOWN

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str, allow_nan=False) + "\n"


def _git(repo: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "--no-optional-locks", *args], cwd=repo,
                              capture_output=True, text=True, timeout=60,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def git_state(repo: Path | None = None) -> dict[str, Any]:
    """``{"git_head", "git_dirty"}``; ``unknown`` / ``None`` when git cannot say."""
    repo = repo or _PACKAGE_DIR
    head = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain") if head else None
    return {"git_head": head.strip() if head else UNKNOWN,
            "git_dirty": None if status is None else bool(status.strip())}


def module_hashes() -> dict[str, str]:
    return {str(p.relative_to(_PACKAGE_DIR)).replace("\\", "/"):
            hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(_PACKAGE_DIR.rglob("*.py"))}


def code_state() -> dict[str, Any]:
    from softae import __version__

    return {"softae_version": __version__, **git_state(), "modules": module_hashes()}


def new_manifest(pipeline: str, selection: dict[str, Any]) -> Manifest:
    return Manifest(id=uuid.uuid4().hex[:12],
                    created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    pipeline=pipeline, selection=selection, code=code_state())


def record_entries(frame: pd.DataFrame, pooled: set[str] | None = None) -> list[dict[str, Any]]:
    """One entry per record: its id, the flags it carries, and whether it was pooled."""
    pooled = pooled or set()
    flags = [f for f in FLAGS if f in frame]
    out = []
    for rec in frame[["record_id", *flags]].to_dict("records"):
        raised = [f for f in flags if rec[f] is not pd.NA and bool(rec[f])]
        out.append({"record_id": rec["record_id"], "flags": raised,
                    "pooled": rec["record_id"] in pooled})
    return out
