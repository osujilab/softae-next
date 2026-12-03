"""Bare-board open sweeps, and turning their stored spectra into baseline rows.

Like commissioning, a board baseline is an **ordinary EIS measurement with a different
tag**: the same :func:`~softae.core.deposition_steps.eis_measure_step`, executor, router
and ``record_measurement``. Only the tags differ, and they are what keep it out of every
consumer of fixture constants (spec §2.2):

* ``role = 'board_open'`` — outside ``COMMISSIONING_ROLES``, so ``derive`` never reads it
  (G1); in ``MEASUREMENT_ROLES`` so the store does not coerce it to ``sample`` (G2); in
  ``TWO_TERMINAL_ROLES`` so the store refuses it unless ``electrode_mode = 'two'`` (G3).
* step name ``board_open_ch{N}``, never ``measure_eis_ch{N}`` (G4).

``run`` and ``adopt`` both end in :func:`baseline_rows_for`, so a sweep taken today and
one adopted from a ``blank_open`` run are derived by one code path.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from softae.analysis.eis.board_baseline import (
    BAND_HI_HZ,
    METHOD,
    FixtureReference,
    open_from_spectrum,
)
from softae.analysis.eis.calibration_derive import OPEN_VERDICT_BAND_LO_HZ
from softae.core.board_registry import BaselineRow
from softae.core.deposition_steps import eis_measure_step
from softae.workflows.workflow_model import Workflow, WorkflowStep

BOARD_OPEN_ROLE = "board_open"

#: Sweep points needed inside the read band (100 Hz–10 kHz), per the operator ruling
#: of 2026-12-02 on the preset: fewer and the median is a single reading.
MIN_BAND_POINTS = 3

#: The configured preset a baseline uses unless told otherwise. On 2026-09-17 it took
#: 18 s per channel against Extended's ~121 s, and puts 12 points in the read band.
DEFAULT_PRESET = "Quick"


def board_open_step_name(channel: int) -> str:
    """Never ``measure_eis_ch<N>``: a bare well must not be scored as a trial (G4)."""
    return f"board_open_ch{int(channel)}"


def band_points(f_hi_hz: float, f_lo_hz: float, npts: int) -> int:
    """How many of a log-spaced sweep's points fall in the 100 Hz–10 kHz read band."""
    if npts < 1 or f_hi_hz <= 0 or f_lo_hz <= 0:
        return 0
    freqs = np.geomspace(float(f_hi_hz), float(f_lo_hz), int(npts))
    return int(np.count_nonzero((freqs >= OPEN_VERDICT_BAND_LO_HZ) & (freqs <= BAND_HI_HZ)))


def build_board_baseline_workflow(
    label: str, channels: Sequence[int], *, fixture_id: str,
    re_connection: str = "tied_to_ce",
) -> Workflow:
    """One open sweep per channel of a bare plate, tagged ``board_open``.

    *fixture_id* is the fixture the spectra physically pass through (``mux16``): the
    role, not a label, is what keeps them out of that fixture's calibration.
    """
    chans = [int(c) for c in channels]
    if not chans:
        raise ValueError("a board baseline needs at least one channel")
    steps: list[WorkflowStep] = []
    for ch in chans:
        base = eis_measure_step(ch, name=board_open_step_name(ch))
        steps.append(WorkflowStep(
            name=base.name, instrument=base.instrument, method=base.method,
            params=dict(base.params), timeout_s=base.timeout_s, retry=base.retry,
            tags={**base.tags, "role": BOARD_OPEN_ROLE, "fixture_id": fixture_id,
                  "electrode_mode": "two", "re_connection": str(re_connection),
                  "board_label": label}))
    return Workflow(
        name="board_baseline",
        description=f"Bare-board open baseline: {label} on {len(chans)} channel(s)",
        setup=steps,
        iterations=1,
        metadata={"source": "board_baseline", "role": BOARD_OPEN_ROLE,
                  "board_label": label, "fixture_id": fixture_id, "channels": chans,
                  "electrode_mode": "two", "re_connection": str(re_connection)},
    )


def _finite_or_none(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def conditions_for(conn: Any, measurement_ids: Iterable[int]) -> dict[int, tuple]:
    """``mid -> (temperature_C, rh_pv_pct)`` from the router's ``measurement`` snapshot.

    A measurement with no conditions row is absent from the result, and its baseline
    then records NULL: no thermometer spoke, which is not a reading of zero.
    """
    ids = [int(m) for m in measurement_ids]
    if not ids:
        return {}
    out: dict[int, tuple] = {}
    for mid, temp, rh in conn.execute(
            "SELECT measurement_id, temperature_C, rh_pv_pct FROM conditions "
            f"WHERE stage = 'measurement' AND measurement_id IN ({', '.join('?' * len(ids))}) "
            "ORDER BY condition_id", ids):
        out[int(mid)] = (_finite_or_none(temp), _finite_or_none(rh))   # latest wins
    return out


def baseline_rows_for(
    store: Any, measurements: Sequence[Any], label: str, reference: FixtureReference,
    *, read_spectrum: Callable[[Any, int, str | None], Any],
) -> tuple[list[BaselineRow], list[int]]:
    """One :class:`BaselineRow` per readable spectrum, and the ids that were unreadable.

    *measurements* carry ``measurement_id``, ``channel`` and ``eis_file_path``.
    *read_spectrum* is the commissioning loader's single skip rule, passed in so a file
    ``derive`` would skip is skipped here too.
    """
    conds = conditions_for(store._conn, [m["measurement_id"] for m in measurements])
    rows: list[BaselineRow] = []
    unreadable: list[int] = []
    for m in measurements:
        mid, channel = int(m["measurement_id"]), int(m["channel"])
        eis = read_spectrum(store, mid, m["eis_file_path"])
        if eis is None:
            unreadable.append(mid)
            continue
        Z = np.asarray(eis.z_real, dtype=float) - 1j * np.asarray(eis.z_imag_neg, dtype=float)
        read = open_from_spectrum(channel, np.asarray(eis.frequency, dtype=float), Z)
        stray, note = reference.stray_for(channel)
        temp, rh = conds.get(mid, (None, None))
        # well = channel is the identity by construction, not a guess: every cast path
        # places channel N's drop at `geometry.electrode_xy_for_channel(pcb, N)` (grid
        # index N-1; core/dropcast.py, core/deposition_recipe.py) and measures it with
        # `eis_measure_step(N)` (mux chan = N). No channel->well map exists to consult;
        # if one is ever added, it replaces this line.
        rows.append(BaselineRow(
            label=label, channel=channel, well=channel, measurement_id=mid,
            fixture_id=reference.fixture_id, c_bare_F=read.c_bare_F, usable=read.usable,
            over_frac=read.over_frac, flip_frac=read.flip_frac, fixture_stray_F=stray,
            fixture_hash=reference.hardware_hash, fixture_created_at=reference.created_at,
            reference_note=note, temperature_C=temp, rh_pv_pct=rh, method=METHOD))
    return rows, unreadable


__all__ = [
    "BOARD_OPEN_ROLE", "DEFAULT_PRESET", "MIN_BAND_POINTS", "band_points",
    "baseline_rows_for", "board_open_step_name", "build_board_baseline_workflow",
    "conditions_for",
]
