"""The loss ceiling takes the label's own floor, and the headline is a resistor row.

``docs/SubAgent docs/bound_floor_at_film_impedance_spec.md`` Step A, with the operator's
rulings of 2026-12-03:

* **O1** — the ceiling is ``K·tan(δ* + ε)·ω*·C(ω*)``: the angle the numerator point read
  plus one floor, so it never sits under the spectrum's own measured loss.
* **O2 (Step A)** — ε is the floor the value-vs-bound label divided by, read from the
  :class:`~softae.analysis.eis.report.HeadroomDecision`, never ``envelope.eps_rad``.
* **O3** — past the resistor ladder there is no loss ceiling: ``unavailable``, with a
  reason naming the impedance and the ladder's top; never ``magnitude_ceiling``.
* **O5** — the envelope's headline row is the largest-ε *resistor* row (T11.41); the
  magnitude window does not move.

Tests that read ``calibration/eis/mux16.toml`` derive their expectations from the
file's own rows through the production lookups, never from literals: the asset is
re-derived again whenever the bench is.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.calibration import (
    CalibrationSet,
    PhaseAccuracyTable,
    load_calibration,
)
from softae.analysis.eis.engine import _admittance_ceiling, analyze_spectrum
from softae.analysis.eis.envelope import instrument_envelope
from softae.analysis.eis.fixture import FixtureCorrection
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.policy import BOUND_MODES
from softae.analysis.eis.regime_route import RegimeSettings
from softae.analysis.eis.report import (
    ARC_OPEN_CEILING,
    SigmaCeiling,
    decide_report_mode,
    headroom_numerator,
    sigma_loss_ceiling,
)
from softae.analysis.eis.settings import EISSettings, GateSettings
from tests.eis_synthetic import as_eis_result
from tests.support.eis_numerator_spectra import numerator_spectrum

REPO_ROOT = Path(__file__).resolve().parents[1]

CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")
K = CELL.K_per_cm

#: The film impedances of the worked example (spec §3): the 100 kΩ bracket, the
#: 216 kΩ / 10 MΩ bracket, then — since the 2026-12-08 re-derive added 22/47/94/300 MΩ
#: rows — the 10 / 22 MΩ and 22 / 47 MΩ brackets (1e7 and 4e7 were the 10 MΩ row alone
#: inside its one-decade extension until then). 1e9 keeps that extension regime covered:
#: the top (300 MΩ) row alone, inside its decade.
PROBE_Z_OHM = (1.0e5, 1.0e6, 1.0e7, 4.0e7, 1.0e9)
#: Every headroom a bound can carry, ``(0, tand_headroom_mult = 3)``.
BOUND_HEADROOMS = tuple(np.linspace(0.05, 2.95, 30))


def _committed() -> CalibrationSet:
    cal = load_calibration("mux16", root=REPO_ROOT / "calibration" / "eis")
    assert cal is not None, "the committed mux16 calibration must travel with the code"
    return cal


def _resistor_rows(cal: CalibrationSet) -> list[tuple[float, float, str, int]]:
    return [r for r in cal.phase_acc.rows()
            if r[2] == "resistive" and math.isfinite(r[1]) and r[0] > 0]


#: The film of the ruling-O3 engine tests: past the resistor ladder, inside the window.
PAST_LADDER_FILM_OHM = 1.3e8


def _ladder_top(env) -> float:
    return max(r.z_ohm for r in env.phase_rows if r.load_kind == "resistive")


def _ladder_short_of(env, z_ohm: float = PAST_LADDER_FILM_OHM):
    """*env* with every resistor row whose one-decade band reaches *z_ohm* removed.

    **Why a cut ladder, not the committed one** (2026-12-08): that re-derive took the
    resistor ladder to 3.17e8 Ω, which is also ``z_max`` — the span of every phase row —
    and the magnitude window drops every point above ``z_max`` even with gates observing
    only. So no survivor median on the committed asset lies past the ladder, and the
    engine's past-ladder exit is unreachable on it (pinned by
    :func:`test_engine_committed_asset_ladder_reaches_window_top_states_a_ceiling`). Cut
    below *z_ohm*, the committed envelope is the shape the asset itself had until then —
    ladder topped by the 10 MΩ row, capacitor rows, window and headline untouched — so
    the exit stays exercised through the real ``analyze_spectrum``.
    """
    decades = env.phase_noise_valid_decades
    rows = tuple(r for r in env.phase_rows
                 if r.load_kind != "resistive" or r.z_ohm * 10.0 ** decades < z_ohm)
    cut = replace(env, phase_rows=rows)
    assert cut.floor_at(z_ohm).in_band is False, "premise: z_ohm is past the cut ladder"
    return cut


def _decide_and_ceil(env, z_ohm: float, headroom: float):
    eps_deg = env.floor_at(z_ohm).eps_deg
    freq, Z = numerator_spectrum(z_ohm, headroom * math.tan(math.radians(eps_deg)))
    decision = decide_report_mode(freq, Z, envelope=env, cell=CELL)
    ceiling = sigma_loss_ceiling(freq, Z, envelope=env, cell=CELL, decision=decision)
    return freq, Z, decision, ceiling


# ── O1: the ceiling never sits under the reading ─────────────────────────────────


@pytest.mark.parametrize("z_lookup", PROBE_Z_OHM)
def test_sigma_loss_ceiling_any_bound_headroom_covers_measured_loss(z_lookup):
    """For every headroom a bound can carry, the ceiling is at or above the reading.

    Two forms of "the measured loss" are checked, and the ceiling clears both: the
    formula's own ``K·tan δ*·ω*·C_app`` (``C_app = 1/(ω|Z''|)``), and the admittance's
    ``K·Re Y(ω*)``, which is smaller by ``1 + tan²δ*``. ``K·ε·ω*·C`` fails the first for
    every headroom above 1 once ε is the label's floor (spec §1.5).
    """
    env = _committed().envelope()
    for h in BOUND_HEADROOMS:
        freq, Z, decision, ceiling = _decide_and_ceil(env, z_lookup, h)

        assert decision.mode in BOUND_MODES, (z_lookup, h)
        assert decision.headroom == pytest.approx(h, rel=1e-9)
        assert ceiling.basis == "loss_at_numerator", (z_lookup, h, ceiling.reason)
        i = int(np.flatnonzero(freq == ceiling.f_hz)[0])
        omega = 2.0 * math.pi * ceiling.f_hz
        reading = K * decision.headroom * decision.floor_tand * omega * ceiling.c_farad
        conductance = K * float((1.0 / Z[i]).real)
        assert ceiling.value >= reading, (z_lookup, h)
        assert ceiling.value >= conductance, (z_lookup, h)
        assert ceiling.value == pytest.approx(
            K * math.tan(math.atan(decision.headroom * decision.floor_tand)
                         + ceiling.eps_rad) * omega * ceiling.c_farad, rel=1e-12)


# ── O2 (Step A): one floor for label and ceiling ────────────────────────────────


@pytest.mark.parametrize("z_lookup", PROBE_Z_OHM)
def test_sigma_loss_ceiling_label_and_ceiling_record_one_floor(z_lookup):
    """The floor recorded on the decision and on the ceiling is the same floor."""
    env = _committed().envelope()
    _f, _Z, decision, ceiling = _decide_and_ceil(env, z_lookup, 0.5)
    at = env.floor_at(z_lookup)

    assert decision.floor_eps_deg == at.eps_deg
    assert ceiling.eps_rad == math.radians(decision.floor_eps_deg)
    assert ceiling.eps_row_ids == decision.floor_row_ids == at.rows_used
    assert ceiling.eps_anchor_ohm == decision.floor_z_anchor_ohm == at.z_anchor_ohm
    assert ceiling.eps_z_ohm == decision.z_lookup_ohm
    assert decision.z_lookup_ohm == pytest.approx(z_lookup, rel=1e-9)
    # Every deciding row is a resistor: the ceiling inherits T11.41 through the label.
    kinds = {row.source_measurement_id: row.load_kind for row in env.phase_rows}
    assert {kinds[mid] for mid in ceiling.eps_row_ids} == {"resistive"}


def test_sigma_loss_ceiling_film_bracket_floor_is_not_the_headline():
    """POSITIVE CONTROL for the test above: on this asset the two ε genuinely differ.

    Inside the 100 kΩ bracket the label's floor is far below the headline, so a
    ceiling reading ``envelope.eps_rad`` cannot agree with the decision by coincidence.
    """
    env = _committed().envelope()
    _f, _Z, decision, ceiling = _decide_and_ceil(env, 1.0e5, 0.5)

    assert decision.floor_eps_deg < 0.5 * env.phase_noise_deg
    assert ceiling.eps_rad != pytest.approx(env.eps_rad)


def test_engine_ceiling_and_label_share_one_floor_on_committed_asset():
    """Through ``analyze_spectrum``: R = 1e6 Ω ∥ C = 1e-10 F on the committed envelope.

    ``upper_bound / (K·ω*·C(ω*))`` recovers ``tan(δ* + ε)``, and ε is the floor at the
    survivors' headroom-numerator ``|Z|`` — the label's — not the headline (the median
    ``|Z|`` until the admission wave, spec §4). No fixture correction, so the surviving
    points are the sweep's own and ``C(ω*)`` can be recomputed here.
    """
    env = _committed().envelope()
    freq = np.logspace(0.0, 5.0, 41)
    Z = 1.0 / (1.0 / 1.0e6 + 1j * 2.0 * np.pi * freq * 1.0e-10)

    report = analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    s = report.sigma

    assert s.is_bound and s.upper_bound_basis == "loss_at_numerator"
    mask = np.asarray(report.mask, dtype=bool)
    num = headroom_numerator(freq[mask], Z[mask])
    eps_deg = env.floor_at(num.z_ohm).eps_deg
    assert s.upper_bound_eps_deg == pytest.approx(eps_deg, rel=1e-12)
    assert num.f_hz == pytest.approx(s.numerator_f_hz, rel=1e-12)
    i = int(np.flatnonzero(np.isclose(freq, s.numerator_f_hz, rtol=1e-12))[0])
    omega = 2.0 * math.pi * freq[i]
    c_app = 1.0 / (omega * abs(Z[i].imag))
    eps = math.radians(eps_deg)
    tand = s.phase_headroom * math.tan(eps)
    assert s.upper_bound / (K * omega * c_app) == pytest.approx(
        math.tan(math.atan(tand) + eps), rel=1e-9)
    assert "floor)" in s.as_text()


# ── O3: past the ladder, no loss ceiling ────────────────────────────────────────


def test_sigma_loss_ceiling_past_ladder_unavailable_names_impedance():
    """The lookup ``|Z|`` beyond the top resistor row's decade: unavailable, never K/Z_max.

    Production-shaped: the decision is ``decide_report_mode``'s own no-floor exit.
    CONTROL: ``K/Z_max`` is finite here, so the magnitude basis was available and
    declined, rather than unreachable.
    """
    cal = _committed()
    env = cal.envelope()
    top = max(r[0] for r in _resistor_rows(cal))
    z_med = top * 10.0 ** (env.phase_noise_valid_decades + 0.5)
    freq, Z = numerator_spectrum(z_med, 0.05)
    assert math.isfinite(K / env.z_max_ohm)

    decision = decide_report_mode(freq, Z, envelope=env, cell=CELL)
    ceiling = sigma_loss_ceiling(freq, Z, envelope=env, cell=CELL, decision=decision)

    assert decision.mode == "bound_unqualified" and math.isnan(decision.floor_eps_deg)
    assert ceiling.basis == "unavailable"
    assert ceiling.basis != "magnitude_ceiling"
    assert math.isnan(ceiling.value) and math.isnan(ceiling.eps_rad)
    assert f"|Z| {decision.z_lookup_ohm:.3g} Ω" in ceiling.reason
    assert f"top row is {top:.3g} Ω" in ceiling.reason
    assert ceiling.eps_z_ohm == decision.z_lookup_ohm


def test_engine_past_ladder_film_reports_no_loss_ceiling():
    """The same, through the engine, inside the committed magnitude window.

    Reachable whenever the ladder stops more than a decade short of the window: every
    survivor sits under ``z_max`` (3.17e8 Ω on this asset), and the resistor band ends a
    decade above the top resistor row. A sweep whose points all lie between those two
    has a median ``|Z|`` with no floor. Since 2026-12-08 the committed ladder reaches
    ``z_max`` itself, so the window is the committed one and the ladder is cut short
    (:func:`_ladder_short_of`) — the shape the asset had until then.

    This sweep's arc does not close (measured 2026-12-03: refusal (a) fires), so the
    row is the arc-open path with an ``unavailable`` loss ceiling beside a computed
    ``K·max(Re Y)`` — the production shape of "an unavailable loss ceiling must not
    displace a stated one".
    """
    env = _ladder_short_of(_committed().envelope())
    edge = _ladder_top(env) * 10.0 ** env.phase_noise_valid_decades
    assert edge < env.z_max_ohm, "premise: a window above the floor's band exists"
    z_lo, z_hi = edge * 1.05, env.z_max_ohm * 0.95
    freq = np.geomspace(100.0, 100.0 * z_hi / z_lo, 21)
    C = 1.0 / (2.0 * np.pi * freq[0] * z_hi)
    Z = 1.0 / (0.01 * 2.0 * np.pi * freq * C + 1j * 2.0 * np.pi * freq * C)

    report = analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    s = report.sigma

    assert int(np.asarray(report.mask, dtype=bool).sum()) == freq.size
    assert s.is_bound and s.provisional
    assert s.upper_bound_basis in ("unavailable", ARC_OPEN_CEILING)
    assert s.upper_bound_basis != "magnitude_ceiling"
    assert math.isnan(s.upper_bound_eps_deg)
    if s.upper_bound_basis == ARC_OPEN_CEILING:
        assert np.isfinite(s.upper_bound) and s.upper_bound > 0


def _closed_arc_past_ladder(R_ohm: float) -> tuple:
    """R ∥ C with its corner at 30 Hz, swept 0.1–100 Hz: the arc closes in band and most
    points sit on the R plateau, so the survivors' median ``|Z|`` is ≈ R. No refusal (a),
    so the loss ceiling is the one reported — the operator's shape, not the arc-open one."""
    freq = np.logspace(-1.0, 2.0, 31)
    C = 1.0 / (2.0 * np.pi * 30.0 * R_ohm)
    return freq, 1.0 / (1.0 / R_ohm + 1j * 2.0 * np.pi * freq * C)


#: The closed arc whose headroom NUMERATOR lies past the ladder cut at
#: :data:`PAST_LADDER_FILM_OHM`. Since the admission wave (spec §4) the floor is looked up
#: at the numerator's ``|Z|`` — the arc's high-f end, ``R/2.33`` here — so a 1.3e8 Ω arc
#: (numerator 5.6e7 Ω) now sits inside that ladder's band and states a value. 3e8 Ω puts
#: the numerator at 1.29e8 Ω, past the 9.75e7 Ω edge, and every point under ``z_max``.
PAST_LADDER_ARC_OHM = 3.0e8


def _survivor_numerator_z(report, freq, Z) -> float:
    mask = np.asarray(report.mask, dtype=bool)
    return headroom_numerator(freq[mask], Z[mask]).z_ohm


def test_engine_past_ladder_closed_arc_report_carries_reason_and_text_says_it():
    """Ruling O3 at the operator's eye level, through the real ``analyze_spectrum``.

    A film whose numerator lies past the ladder (cut short of it since 2026-12-08, see
    :func:`_ladder_short_of`): the reason names the impedance and the ladder's top,
    rides on the report, renders in words — never ``≲ nan`` — and reaches
    ``quality.issues`` as ``ceiling_unstated``.
    """
    from softae.analysis.eis.engine import CEILING_UNSTATED

    env = _ladder_short_of(_committed().envelope())
    top = _ladder_top(env)
    edge = top * 10.0 ** env.phase_noise_valid_decades
    freq, Z = _closed_arc_past_ladder(PAST_LADDER_ARC_OHM)

    report = analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    s = report.sigma
    z_num = _survivor_numerator_z(report, freq, Z)
    text = s.as_text()

    assert edge < z_num < env.z_max_ohm, "premise: past the ladder, inside the window"
    assert report.fit.arc_closure.state != "open", "premise: refusal (a) did not fire"
    assert s.mode == "bound_unqualified" and s.upper_bound_basis == "unavailable"
    assert math.isnan(s.upper_bound)
    assert f"|Z| {z_num:.3g} Ω: past the resistor ladder" in s.upper_bound_reason
    assert f"top row is {top:.3g} Ω" in s.upper_bound_reason
    assert "≲ nan" not in text and "nan" not in text.lower()
    assert text.startswith("σ: bound, no ceiling stated — " + s.upper_bound_reason)
    assert f"{CEILING_UNSTATED}: σ is a bound with no ceiling — {s.upper_bound_reason}" \
        in report.quality.issues


def _engine(freq, Z, env):
    return analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=env,
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))


def test_analyze_spectrum_sweep_bound_headroom_is_deciding_decision(monkeypatch):
    """The decision on the report is the one the label and the ceiling read: a
    ``loss_at_numerator`` ceiling's row ids ARE the carried decision's, the same tuple,
    so the stored ``floor_row_ids`` answers which rows set the ceiling's ε."""
    from softae.analysis.eis import engine as engine_mod

    ceilings: list[SigmaCeiling] = []

    def _spy(*args, **kwargs):
        ceilings.append(sigma_loss_ceiling(*args, **kwargs))
        return ceilings[-1]

    monkeypatch.setattr(engine_mod, "sigma_loss_ceiling", _spy)
    env = _committed().envelope()
    freq = np.logspace(0.0, 5.0, 41)
    report = _engine(freq, 1.0 / (1.0 / 1.0e6 + 1j * 2.0 * np.pi * freq * 1.0e-10), env)
    s, h = report.sigma, report.headroom

    assert s.is_bound and s.upper_bound_basis == "loss_at_numerator"
    assert report.headroom_source == "sweep"
    assert h.mode == s.mode and s.phase_headroom == h.headroom
    (ceiling,) = ceilings
    assert ceiling.eps_row_ids is h.floor_row_ids and h.floor_row_ids
    assert s.upper_bound_eps_deg == pytest.approx(h.floor_eps_deg, rel=1e-12)
    assert h.z_lookup_ohm == ceiling.eps_z_ohm


def test_analyze_spectrum_past_ladder_bound_headroom_names_lookup_without_floor():
    """Ruling O3's bound: the decision says where the floor was looked up and that none
    applied; the reason stays on the sigma report beside the basis it explains. On the
    ladder cut short of the film (:func:`_ladder_short_of`), since 2026-12-08."""
    freq, Z = _closed_arc_past_ladder(PAST_LADDER_ARC_OHM)
    report = _engine(freq, Z, _ladder_short_of(_committed().envelope()))
    s, h = report.sigma, report.headroom

    assert report.headroom_source == "sweep"
    assert math.isfinite(h.z_lookup_ohm) and h.floor_row_ids is None
    assert math.isnan(h.floor_tand)
    assert s.upper_bound_basis == "unavailable" and s.upper_bound_reason
    assert f"|Z| {h.z_lookup_ohm:.3g} Ω" in s.upper_bound_reason


def test_engine_inside_ladder_closed_arc_states_a_ceiling_no_reason():
    """POSITIVE CONTROL for the test above: the same arc shape, lower, sits inside the
    ladder, so a loss ceiling IS stated — the past-ladder outcome is the impedance's
    doing, not the shape's. On the cut ladder the tests above use, and on the committed
    one, so the control holds for the envelope it controls."""
    freq, Z = _closed_arc_past_ladder(1.3e7)
    committed = _committed().envelope()

    for env in (_ladder_short_of(committed), committed):
        s = _engine(freq, Z, env).sigma

        assert s.mode != "bound_unqualified" or s.upper_bound_basis != "unavailable"
        assert s.upper_bound_reason == ""
        assert "no ceiling stated" not in s.as_text()


def test_engine_committed_asset_ladder_reaches_window_top_states_a_ceiling():
    """What the committed asset itself now says, 2026-12-08: no past-ladder window.

    That re-derive's top resistor row (3.17e8 Ω) IS ``z_max``, so the band a decade above
    it lies wholly above the magnitude window, and the arc the tests above put past a cut
    ladder (:data:`PAST_LADDER_ARC_OHM`) is bracketed here and gets a stated loss
    ceiling. If a re-derive re-opens a gap, this goes red — and the cut-ladder tests can
    return to the asset.
    """
    cal = _committed()
    env = cal.envelope()
    top = max(r[0] for r in _resistor_rows(cal))
    freq, Z = _closed_arc_past_ladder(PAST_LADDER_ARC_OHM)

    report = _engine(freq, Z, env)
    s, h = report.sigma, report.headroom
    z_num = _survivor_numerator_z(report, freq, Z)

    assert top == env.z_max_ohm
    assert top * 10.0 ** env.phase_noise_valid_decades > env.z_max_ohm
    assert env.floor_at(z_num).in_band is True
    assert s.is_bound and s.upper_bound_basis == "loss_at_numerator"
    assert s.upper_bound_reason == "" and h.floor_row_ids == env.floor_at(z_num).rows_used


def _bound_log_reasons(monkeypatch, envelope, freq, Z) -> list[str]:
    from softae.analysis.eis import report as report_module

    emitted: list[tuple[str, dict]] = []
    monkeypatch.setattr(report_module.logger, "info",
                        lambda ev, **kw: emitted.append((ev, kw)))
    decide_report_mode(freq, Z, envelope=envelope, cell=CELL)
    return [kw["reason"] for ev, kw in emitted if ev == "eis_reported_as_bound"]


def test_decide_report_mode_no_floor_exit_log_reason_distinguishes_two_causes(monkeypatch):
    """The no-floor exit logged "phase noise unmeasured" for BOTH of its causes; past
    the ladder the floor IS measured. Each cause now logs its own reason."""
    cal = _committed()
    env = cal.envelope()
    top = max(r[0] for r in _resistor_rows(cal))
    past = top * 10.0 ** (env.phase_noise_valid_decades + 0.5)
    freq, Z = numerator_spectrum(past, 0.05)

    unmeasured = _bound_log_reasons(
        monkeypatch, replace(env, phase_noise_measured=False), freq, Z)
    past_ladder = _bound_log_reasons(monkeypatch, env, freq, Z)

    assert unmeasured == ["phase noise unmeasured"]
    assert len(past_ladder) == 1
    assert "past the resistor ladder" in past_ladder[0]
    assert f"top row is {top:.3g} Ω" in past_ladder[0]
    assert past_ladder != unmeasured


def test_sigma_loss_ceiling_unmeasured_envelope_eps_still_magnitude_ceiling():
    """The one route to ``magnitude_ceiling`` survives Step A: envelope ε unmeasured."""
    env = replace(_committed().envelope(), phase_noise_deg=float("nan"))
    assert math.isnan(env.eps_rad)
    freq, Z = numerator_spectrum(1.0e6, 0.05)

    decision = decide_report_mode(freq, Z, envelope=env, cell=CELL)
    ceiling = sigma_loss_ceiling(freq, Z, envelope=env, cell=CELL, decision=decision)

    assert ceiling.basis == "magnitude_ceiling"
    assert ceiling.value == pytest.approx(K / env.z_max_ohm)


# ── The arc-open path keeps the smaller of two STATED ceilings ──────────────────


def test_admittance_ceiling_unavailable_loss_never_displaces_it():
    """The production shape: past the ladder the loss ceiling is NaN with a reason."""
    loss = SigmaCeiling(reason="no phase floor at |Z| 1.5e+08 Ω: past the resistor ladder")

    out = _admittance_ceiling(CELL, 1.0e8, loss)

    assert out.basis == ARC_OPEN_CEILING
    assert out.value == pytest.approx(CELL.sigma(1.0e8))


def test_admittance_ceiling_non_positive_loss_never_displaces_it():
    """A guard, not a production shape: ``sigma_loss_ceiling`` cannot now emit this.

    ``tan(δ*+ε)`` is positive below 90° and refused at or above it, so no stated loss
    ceiling is ≤ 0 (``SUBAGENT_RULES`` §3.1(e) — recorded so nobody mistakes this for
    coverage of a live path). It pins that a "smaller" number must also be a ceiling.
    """
    for bad in (0.0, -1.0e-6):
        loss = SigmaCeiling(value=bad, basis="loss_at_numerator")
        assert _admittance_ceiling(CELL, 1.0e8, loss).basis == ARC_OPEN_CEILING


def test_admittance_ceiling_smaller_stated_loss_wins_larger_loses():
    admittance = CELL.sigma(1.0e8)
    smaller = SigmaCeiling(value=0.5 * admittance, basis="loss_at_numerator")
    larger = SigmaCeiling(value=2.0 * admittance, basis="loss_at_numerator")

    assert _admittance_ceiling(CELL, 1.0e8, smaller) is smaller
    assert _admittance_ceiling(CELL, 1.0e8, larger).basis == ARC_OPEN_CEILING


def test_engine_open_arc_on_committed_asset_ceiling_covers_true_sigma():
    """An unclosed 1e8 Ω Debye arc on the committed envelope: whichever ceiling wins, it
    covers the true σ (the margin is the ~0.01 % post-correction overshoot)."""
    freq = np.geomspace(200_000.0, 6.475, 27)
    Z = 1.0e8 / (1.0 + 1j * 2.0 * np.pi * freq * 1.0e8 * 1.0e-9)

    report = analyze_spectrum(
        as_eis_result(freq, Z), cell=CELL, envelope=_committed().envelope(),
        settings=EISSettings(engine="gated", gates=GateSettings(enabled=False)),
        correction=FixtureCorrection(), regime=RegimeSettings(enabled=False))
    s = report.sigma

    assert report.fit.arc_closure.state == "open"
    assert s.is_bound and np.isfinite(s.upper_bound) and s.upper_bound > 0
    assert CELL.sigma(1.0e8) <= s.upper_bound * (1 + 1e-3)


# ── O5: the headline is a resistor row; the window does not move ────────────────


def test_headline_committed_asset_is_the_largest_resistor_row():
    cal = _committed()
    resistors = _resistor_rows(cal)
    z, eps, kind, _mid = max(resistors, key=lambda r: r[1])

    env = cal.envelope()

    assert kind == "resistive"
    assert env.phase_noise_deg == eps
    assert env.phase_noise_at_ohm == z
    assert env.phase_noise_load == "resistive"
    assert env.phase_noise_measured is True


def test_headline_committed_asset_magnitude_window_unchanged():
    """``z_max_ohm`` is the span of EVERY phase row, capacitors included — not moved."""
    cal = _committed()
    env = cal.envelope()

    assert env.z_max_ohm == cal.z_max_ohm == max(cal.phase_acc.z_ohm)
    assert env.z_min_ohm == cal.z_min_ohm == min(cal.phase_acc.z_ohm)
    assert env.magnitude_window_measured is True


def _classed(rows) -> CalibrationSet:
    return CalibrationSet(created_at="2026-12-03", phase_acc=PhaseAccuracyTable(
        z_ohm=tuple(r[0] for r in rows), eps_deg=tuple(r[1] for r in rows),
        load_kind=tuple(r[2] for r in rows),
        source_measurement_id=tuple(r[3] for r in rows)))


def test_headline_classed_table_skips_larger_capacitor_row():
    """Asset-independent: a capacitor row with the larger ε is not the headline."""
    cal = _classed(((1.0e4, 0.2, "resistive", 1), (1.0e7, 3.8, "resistive", 2),
                    (1.9e8, 8.2, "capacitive", 3)))

    env = cal.envelope()

    assert cal._headline_phase_row() == 1
    assert (env.phase_noise_deg, env.phase_noise_at_ohm) == (3.8, 1.0e7)
    assert env.phase_noise_load == "resistive"


def test_headline_unclassed_table_keeps_argmax_over_all_rows():
    """No per-row classes: nothing says which rows are resistors, so the old rule."""
    cal = CalibrationSet(created_at="2026-12-03", phase_acc=PhaseAccuracyTable(
        z_ohm=(1.0e4, 1.0e7, 1.9e8), eps_deg=(0.2, 3.8, 8.2), load="capacitive"))

    assert cal.phase_acc.rows() == ()
    assert cal._headline_phase_row() == 2
    assert cal.envelope().phase_noise_deg == 8.2


def test_headline_classed_table_without_resistor_promotes_nothing():
    """Capacitor rows never set a floor, so with none else there is no headline."""
    cal = _classed(((1.0e5, 2.2, "capacitive", 3), (1.9e8, 8.2, "capacitive", 4)))
    base = instrument_envelope()

    env = cal.envelope(base)

    assert cal._headline_phase_row() is None
    assert (env.phase_noise_deg, env.phase_noise_at_ohm) == (
        base.phase_noise_deg, base.phase_noise_at_ohm)
