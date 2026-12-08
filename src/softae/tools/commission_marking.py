"""``derive``'s marking check: each reference part measured against the value entered.

Informational, and it derives nothing: the calibration is already built when this runs,
and nothing here feeds back into it (``nominal_uncertainty_spec.md`` §1). One line per
acquisition of ``blank_load``, ``reference_r`` and ``reference_cap``, with the verdict
taken against the ± entered at acquisition time (``--nominal-uncertainty-pct``).

**Resistors are judged on the parallel figure** (§9). Above ~1e5 Ω the fixture's stray
shunts the part, and derive's ungated ``median(Re Z)`` reads it far low; every
high-value resistor would read OUTSIDE for a reason that has nothing to do with its
marking. ``1/median(Re(1/Z))`` removes the shunt, so the verdict is taken on that, and
the series median is shown beside it when the two disagree. Its points' scatter is
always printed, and above ``MAX_PARALLEL_REL_SCATTER`` no verdict is given: a median of
points that disagree (a no-contact read) can land near the marking by chance.

**A resistor is also judged against the instrument's current resolution.** At 10 mV the
potentiostat reports current in whole steps of ~4.94 pA, so a reading resting on few steps
is coarse: 300 MΩ is ~6 steps, ~17 % each. Below 50 steps the line says how many. When an
uncertainty was entered and the reading's resolution is coarser than it, no inside/OUTSIDE
verdict is given. The resolution is one full step when every point sits on the same step
(scatter under a quarter of a step: the median of identical readings resolves nothing
finer), and one step over √(points used) when the points spread across steps.

**It can never fail ``derive``.** It runs before the asset is saved, so an error here
would cost the operator the calibration for the sake of a line that derives nothing:
one bad row prints its own failure line, and anything else prints one "unavailable"
line. Rows ``derive`` refused on electrode mode are not judged at all.

Imports only :mod:`softae.tools.commission_common`, never the hub.
"""

from __future__ import annotations

import json
import math
from typing import Any

from softae.analysis.eis.calibration import (
    derive_reference_cap,
    derive_reference_r,
    electrode_mode_ok,
)
from softae.analysis.eis.reference_parallel import (
    DEFAULT_EXCITATION_V,
    MAX_PARALLEL_REL_SCATTER,
    current_steps,
    parallel_resistance,
    step_resolution_pct,
)
from softae.tools.commission_common import logger
from softae.workflows.commissioning import resolve_nominal

_ROLES = ("blank_load", "reference_r", "reference_cap")
_OVERRIDE_FLAG = {"blank_load": "--nominal-load", "reference_r": "--nominal-r",
                  "reference_cap": "--nominal-cap"}
#: The series median is printed beside the parallel figure once they differ by more.
_SERIES_CLAUSE_PCT = 2.0
_NOT_FINITE = "not judged (the comparison is not a finite number)"
#: Below this many current steps the line says how many the reading rests on.
_STEP_NOTE_BELOW = 50
#: Points whose scatter is under this fraction of one step all sit on the same step.
#: Measured 2026-12-08: a 300 MΩ read pinned on 6 steps (17 % each) scattered 0.4 %,
#: while reads spread across steps scattered 1.0-2.9 % on 1.1-4.6 % steps.
_PINNED_FRACTION_OF_STEP = 0.25

#: ``measurement_id -> (nominal_uncertainty_pct, excitation_V)``; None where not recorded.
Recorded = dict[int, tuple[float | None, float | None]]


def _excitation_V(params_json: Any) -> float | None:
    """The row's ac excitation in volts from its ``eis_params_json`` ``mv_ac``; None
    when absent, unparseable, or not a finite positive number."""
    try:
        mv = float(json.loads(params_json or "{}").get("mv_ac"))
    except (TypeError, ValueError, AttributeError):
        return None
    return mv / 1000.0 if math.isfinite(mv) and mv > 0 else None


def _recorded_uncertainty(store: Any, ids: list[int]) -> Recorded:
    """Each row's entered ± and recorded excitation, in one query."""
    if not ids:
        return {}
    rows = store._conn.execute(
        "SELECT measurement_id, nominal_uncertainty_pct, eis_params_json FROM measurements "
        f"WHERE measurement_id IN ({', '.join('?' * len(ids))})", ids).fetchall()
    return {int(mid): (None if u is None else float(u), _excitation_V(params))
            for mid, u, params in rows}


def _uncertainty(role: str, source: str, recorded: float | None) -> tuple[float | None, str]:
    """``(u, why unknown)``. Only a value's own recorded ± describes it: an override is
    a value typed without one, and a role fallback is borrowed from another row."""
    if source == "override":
        return None, f"value overridden by {_OVERRIDE_FLAG[role]}"
    if source == "role_fallback":
        return None, "no value of its own; role fallback used"
    if recorded is None:
        return None, "not entered"
    return recorded, ""


def _pct(err: float) -> str:
    """``+2.00 %``; a rounded-to-zero negative prints as ``+0.00 %``, not ``-0.00 %``."""
    text = f"{err:+.2f}"
    return f"{'+0.00' if text == '-0.00' else text} %"


def _scatter_pct(frac: float) -> str:
    """``2.3 %``, ``73 %``; ``unknown`` when not finite."""
    if not math.isfinite(frac):
        return "unknown"
    pct = frac * 100.0
    return f"{pct:.0f} %" if pct >= 10.0 else f"{pct:.1f} %"


def _verdict(err: float, u: float | None, why_unknown: str) -> tuple[str, bool | None]:
    if u is None:
        return f"reference uncertainty unknown ({why_unknown})", None
    if abs(err) <= u:
        return f"inside the entered ±{u:g} %", True
    return (f"OUTSIDE the entered ±{u:g} %; the reference value does not explain it",
            False)


def _judged(err: float, u: float | None, why: str) -> tuple[str, dict]:
    """``"<pct> — <verdict>"`` and its log fields; a NaN or infinite *err* is never a
    verdict, because ``abs(nan) <= u`` is False and would print OUTSIDE."""
    if not math.isfinite(err):
        return _NOT_FINITE, {"error_pct": None, "within": None}
    verdict, within = _verdict(err, u, why)
    return f"{_pct(err)} — {verdict}", {"error_pct": err, "within": within}


def _about(x: float) -> str:
    """``6``, ``22``, ``4.6``, ``0.049``: two significant figures, none wasted above 10."""
    return f"{x:.0f}" if x >= 10.0 else f"{x:.2g}"


def _resolution_pct(par: Any, step_pct: float) -> tuple[float, bool]:
    """``(resolution %, pinned)``: how finely the reading resolves the part (module
    docstring). Pinned — every point on one step — leaves the full step; points spread
    across steps let the median resolve a step over √(points used)."""
    if par.rel_scatter < step_pct / 100.0 * _PINNED_FRACTION_OF_STEP:
        return step_pct, True
    return step_pct / math.sqrt(par.n_used), False


def _judged_resistor(par: Any, v: float, u: float | None, why: str,
                     steps: float) -> tuple[str, dict]:
    """``_judged``, unless the entered ± is finer than the reading can resolve."""
    err = (par.R_ohm - v) / v * 100.0
    step_pct = step_resolution_pct(steps)
    resolution, pinned = _resolution_pct(par, step_pct)
    fields = {"resolution_pct": resolution}
    if not (math.isfinite(err) and u is not None and resolution > u):
        judged, extra = _judged(err, u, why)
        return judged, {**fields, **extra}
    spread = "" if pinned else f", about {_about(resolution)} % over {par.n_used} points"
    return (f"{_pct(err)} — not judged to ±{u:g} %: the reading rests on about "
            f"{_about(steps)} current steps, about {_about(step_pct)} % each{spread}",
            {**fields, "error_pct": err, "within": None})


def _resistor(acq: Any, v: float, u: float | None, why: str,
              excitation_V: float | None) -> tuple[str, dict]:
    """The line's text after the prefix, and the log fields, for a resistive part."""
    series = derive_reference_r(acq.freq_hz, acq.Z, nominal_ohm=v).R_ohm
    par = parallel_resistance(acq.freq_hz, acq.Z)
    volts = DEFAULT_EXCITATION_V if excitation_V is None else excitation_V
    steps = current_steps(par.R_ohm, volts)
    fields = {"measured_parallel": par.R_ohm, "n_parallel": par.n_used,
              "parallel_rel_scatter": par.rel_scatter,
              "measured_series": series, "measured": par.R_ohm,
              "current_steps": steps, "excitation_V": volts}
    if math.isnan(par.R_ohm):
        if math.isnan(series):
            return "no measured value — not judged", fields
        return (f"no parallel value ({par.n_used} of {par.n_total} points "
                f"near-resistive) — not judged; series median {series:.3g} ohms", fields)
    scatter = par.rel_scatter
    step_note = ""
    if steps < _STEP_NOTE_BELOW:
        at = (f"assuming {DEFAULT_EXCITATION_V * 1e3:g} mV" if excitation_V is None
              else f"at {volts * 1e3:g} mV")
        step_note = f", about {_about(steps)} current steps {at}"
    text = (f"{par.R_ohm:.3g} ohms parallel ({par.n_used} of {par.n_total} points, "
            f"{par.f_lo_hz:.3g}-{par.f_hi_hz:.3g} Hz, scatter {_scatter_pct(scatter)}"
            f"{step_note}) vs {v:g} entered")
    # Points that disagree give a median that can land anywhere — a no-contact read
    # landed 1.9 % from its marking — so a verdict on it would describe nothing.
    if not scatter <= MAX_PARALLEL_REL_SCATTER:   # also catches NaN
        text += (f" — not judged: the points disagree (scatter {_scatter_pct(scatter)}, "
                 f"limit {_scatter_pct(MAX_PARALLEL_REL_SCATTER)}); check contact and "
                 f"re-read")
        extra: dict = {}
    else:
        judged, extra = _judged_resistor(par, v, u, why, steps)
        text += f", {judged}"
    if abs(series - par.R_ohm) / par.R_ohm * 100.0 > _SERIES_CLAUSE_PCT:
        shunted = " (stray-shunted)" if series < par.R_ohm else ""
        text += f"; series median {series:.3g} ohms{shunted}"
    return text, {**fields, **extra}


def _capacitor(acq: Any, v: float, u: float | None, why: str,
               stray: float | None) -> tuple[str, dict]:
    """The same for a reference capacitor, stray-corrected exactly as derive's check was.

    ``nominal_F=None`` so derive's mismatch warning does not fire a second time.
    """
    cap = derive_reference_cap(acq.freq_hz, acq.Z, nominal_F=None, C_stray_F=stray)
    fields = {"measured": cap.C_F}
    if math.isnan(cap.C_F):
        return "no measured value — not judged", fields
    judged, extra = _judged((cap.C_F - v) / v * 100.0, u, why)
    basis = "stray-corrected" if cap.corrected else "raw; no open blank on this channel"
    return (f"{cap.C_F:.3e} farads vs {v:g} entered ({basis}), {judged}",
            {**fields, **extra})


def _row(role: str, acq: Any, cal: Any, nominals: dict[str, float],
         overrides: dict[str, float], recorded: Recorded) -> str:
    """One acquisition's text after its ``role #id chN:`` prefix; logs the row."""
    mid, ch = acq.measurement_id, int(acq.channel)
    # derive's own R24 predicate, on the mode derive itself read for this row: a row it
    # refused contributed nothing, so a verdict on it would describe a part not used.
    mode = str(getattr(acq, "electrode_mode", None) or "unknown")
    if not electrode_mode_ok(role, mode)[0]:
        logger.info("commissioning_marking_check", measurement_id=mid, role=role,
                    channel=ch, electrode_mode=mode, not_judged="electrode_mode_refused")
        return f"not judged — refused by derive (electrode mode '{mode}')"
    v, source = resolve_nominal(role, acq, nominals, overrides)
    entered_u, excitation_V = recorded.get(mid, (None, None))
    u, why = _uncertainty(role, source, entered_u)
    fields: dict = {"measured": None}
    if v is None or not v > 0:
        text = "no entered value — nothing to compare"
    elif role == "reference_cap":
        text, fields = _capacitor(acq, v, u, why, cal.C_stray_F.get(ch))
    else:
        text, fields = _resistor(acq, v, u, why, excitation_V)
    logger.info("commissioning_marking_check", measurement_id=mid, role=role,
                channel=ch, nominal=v, nominal_source=source,
                nominal_uncertainty_pct=u,
                **{"error_pct": None, "within": None, **fields})
    return text


def _marking_check(store: Any, artifacts: dict[str, list], cal: Any,
                   nominals: dict[str, float], overrides: dict[str, float]) -> None:
    """The block itself. May raise; :func:`_print_marking_check` is the guarded entry."""
    acqs = [(role, acq) for role in _ROLES for acq in artifacts.get(role, [])]
    if not acqs:
        return
    recorded = _recorded_uncertainty(
        store, [int(a.measurement_id) for _r, a in acqs if a.measurement_id is not None])
    print()
    print("Marking check (measured vs entered reference value; informational — "
          "derives nothing):")
    for role, acq in acqs:
        mid = acq.measurement_id
        prefix = f"  {role} #{mid if mid is not None else '?'} ch{acq.channel}:"
        try:
            text = _row(role, acq, cal, nominals, overrides, recorded)
        except Exception as exc:  # noqa: BLE001 — one bad row must not hide the rest
            logger.warning("commissioning_marking_check_failed", measurement_id=mid,
                           role=role, channel=acq.channel,
                           error=f"{type(exc).__name__}: {exc}")
            print(f"{prefix} marking check failed for this row ({type(exc).__name__})")
            continue
        print(f"{prefix} {text}")


def _print_marking_check(store: Any, artifacts: dict[str, list], cal: Any,
                         nominals: dict[str, float],
                         overrides: dict[str, float]) -> None:
    """One line per reference acquisition; nothing at all when there are none.

    Never raises an ``Exception``: it runs before the asset is saved and derives
    nothing, so a failure here costs one line, never the calibration.
    """
    try:
        _marking_check(store, artifacts, cal, nominals, overrides)
    except Exception as exc:  # noqa: BLE001 — informational block; see docstring
        logger.warning("commissioning_marking_check_failed",
                       error=f"{type(exc).__name__}: {exc}")
        print(f"Marking check unavailable ({type(exc).__name__}: {exc}); the derive "
              f"itself is unaffected.")
