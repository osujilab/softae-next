"""Guard for the session-wide temp redirect in ``tests/conftest.py``.

The instrument reads ``%TEMP%/softae_ch{N}.mscr``; the suite must never write
there. These assertions are pure path comparisons — nothing here writes a file.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from softae.core import eis_scripts


def _real_temp_folders() -> set[Path]:
    """The folders ``tempfile`` would pick from the environment, unredirected."""
    return {Path(os.environ[name]).resolve()
            for name in ("TMPDIR", "TEMP", "TMP") if os.environ.get(name)}


def test_gettempdir_inside_suite_is_under_pytest_basetemp(tmp_path_factory):
    redirected = Path(tempfile.gettempdir()).resolve()
    assert redirected not in _real_temp_folders()
    assert redirected.is_relative_to(tmp_path_factory.getbasetemp().resolve())


def test_mscr_path_for_channel_inside_suite_resolves_under_redirect(tmp_path_factory):
    script = Path(eis_scripts.mscr_path_for_channel(7)).resolve()
    assert script.name == "softae_ch7.mscr"
    assert script.parent == Path(tempfile.gettempdir()).resolve()
    assert script.parent not in _real_temp_folders()
    assert script.is_relative_to(tmp_path_factory.getbasetemp().resolve())
