"""``sigma_observation``: one SpectrumReport → value / lower bound / upper bound (R3, R7).

Reports are built from the real ``SigmaReport`` / ``SpectrumReport`` constructors; the
last section runs the engine itself so the mapping is checked on a report the production
path builds, not only on hand-made ones (``SUBAGENT_RULES`` §3.2).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from softae.analysis.eis import observation as ob
from softae.analysis.eis.report import (
    REGIME_A_FIT_RB,
    REGIME_A_FOOT_LOWER,
    REGIME_A_PASSIVE,
    REGIME_B_ARC_LOWER,
    REGIME_B_FILM_ARC,
    REGIME_B_NO_ARC,
    SigmaReport,
    SpectrumReport,
)

NAN = float("nan")


def _unstamped_report(ok: bool = True, **sigma) -> SpectrumReport:
    quality = None if ok else SimpleNamespace(ok=False)
    return SpectrumReport(engine="gated", sigma=SigmaReport(**sigma), quality=quality)


def _report(ok: bool = True, **sigma) -> SpectrumReport:
    """A report as the engine stamps it with ``[eis] regime_aware`` on (the armed rules);
    the flag-off rollback is exercised through :func:`_unstamped_report`."""
    return _unstamped_report(ok=ok, **{"regime_aware": True, **sigma})


#: Route-A states as the engine builds them (``engine._regime_a_sigma``).
A_VALUE = dict(mode="value", value=2e-4, R_reported_ohm=1e5, R_basis=REGIME_A_FIT_RB,
               regime="A", regime_mode="value", regime_sigma=2e-4,
               regime_sigma_lower=1e-4, regime_R_foot_ohm=2e5, regime_active=True)
A_BOUND = dict(mode="bound", upper_bound=5e-4, upper_bound_basis=REGIME_A_PASSIVE,
               R_reported_ohm=4e4, R_basis=REGIME_A_PASSIVE, regime="A",
               regime_mode="bound", regime_sigma=5e-4, regime_sigma_lower=1e-4,
               regime_R_foot_ohm=2e5, regime_active=True)
A_LOWER = dict(mode="unavailable", R_reported_ohm=2e5, R_basis=REGIME_A_FOOT_LOWER,
               regime="A", regime_mode="unavailable", regime_sigma_lower=1e-4,
               regime_R_foot_ohm=2e5, regime_active=True)
LEGACY_BOUND = dict(mode="bound", upper_bound=3e-7, upper_bound_basis="loss_at_numerator",
                    R_reported_ohm=8e5, R_basis="split_bulk", regime="A",
                    regime_sigma_lower=1e-4, regime_R_foot_ohm=2e5)


# ── The mapping, row by row ─────────────────────────────────────────────────────


def test_sigma_observation_value_admitted_with_r_basis():
    o = ob.sigma_observation(_report(**A_VALUE))
    assert (o.kind, o.reported, o.lower) == (ob.VALUE, 2e-4, None)
    assert (o.basis, o.R_film_ohm, o.R_film_basis) == (REGIME_A_FIT_RB, 1e5, REGIME_A_FIT_RB)
    assert o.admitted and o.classified and o.regime == "A"


def test_sigma_observation_legacy_value_flag_off_admitted():
    o = ob.sigma_observation(_report(mode="value", value=1e-5, R_reported_ohm=3e6))
    assert o.kind == ob.VALUE and o.admitted and o.basis == "split_bulk"
    assert not o.classified and o.regime == ""


# ── Regime U, split by reason (F3 as narrowed by the operator, 2026-10-01) ─────────

U_VALUE = dict(mode="value", value=1.8e-4, R_reported_ohm=3e5, regime="U")
U_LEGACY_BOUND = {**LEGACY_BOUND, "regime": "U"}


@pytest.mark.parametrize("reason", [*ob.U_BAD_DATA_REASONS, "", "a_reason_nobody_filed"])
def test_sigma_observation_u_bad_data_value_recorded_not_admitted_not_measured(reason):
    """Bad-data U — and, fail safe, a missing or unknown reason: no tell, counts to a park."""
    o = ob.sigma_observation(_report(**U_VALUE, regime_reason=reason))
    assert (o.kind, o.reported, o.regime, o.regime_reason) == (ob.VALUE, 1.8e-4, "U", reason)
    assert not o.admitted and not o.classified
    assert not o.counts_as_measured


@pytest.mark.parametrize("reason", ob.U_SHAPE_REASONS)
def test_sigma_observation_u_shape_value_recorded_not_admitted_but_measured(reason):
    """Ruling 2026-10-02: an unrecognised-shape U's value is recorded, never told, and
    the spectrum still counts as measured (feasible, never parks)."""
    o = ob.sigma_observation(_report(**U_VALUE, regime_reason=reason))
    assert (o.kind, o.reported, o.regime_reason) == (ob.VALUE, 1.8e-4, reason)
    assert not o.admitted
    assert o.classified and o.counts_as_measured


@pytest.mark.parametrize("reason", ob.U_SHAPE_REASONS)
def test_sigma_observation_u_shape_bound_or_nothing_measured_not_admitted(reason):
    bound = ob.sigma_observation(_report(**U_LEGACY_BOUND, regime_reason=reason))
    assert bound.kind == ob.UPPER_BOUND and not bound.admitted
    assert bound.classified and bound.counts_as_measured
    nothing = ob.sigma_observation(_report(mode="unavailable", regime="U",
                                           regime_reason=reason))
    assert nothing.kind is None and nothing.classified and nothing.counts_as_measured


@pytest.mark.parametrize("reason", [*ob.U_SHAPE_REASONS, *ob.U_BAD_DATA_REASONS])
def test_sigma_observation_u_not_ok_value_not_admitted_classification_unchanged(reason):
    o = ob.sigma_observation(_report(ok=False, **U_VALUE, regime_reason=reason))
    assert o.kind == ob.VALUE and not o.admitted
    assert o.classified is (reason in ob.U_SHAPE_REASONS)


def test_sigma_observation_u_reason_families_cover_every_classifier_u_token():
    """The two families partition every U reason ``classify_regime`` can emit.

    The tokens are retyped (``regime.py`` has no constants for them), so this reads the
    classifier's own source: a new U reason fails here until someone files it — and until
    then the code treats it as bad data, the fail-safe side.
    """
    import re

    from softae.analysis.eis import regime as rg

    src = Path(rg.__file__).read_text(encoding="utf-8")
    emitted = set(re.findall(r'(?:RegimeVerdict|verdict)\(U,\s*"([a-z_]+)"', src))
    shape, bad = set(ob.U_SHAPE_REASONS), set(ob.U_BAD_DATA_REASONS)
    assert len(emitted) >= 8 and not shape & bad
    assert emitted == shape | bad, emitted ^ (shape | bad)


def test_unmeasured_u_without_reason_is_bad_data_with_shape_reason_classified():
    assert not ob.unmeasured("U", regime_aware=True).classified
    shaped = ob.unmeasured("U", "no_cpe_drop", regime_aware=True)
    assert shaped.classified and shaped.counts_as_measured and shaped.kind is None


@pytest.mark.parametrize("regime", ["", "A", "C"])
def test_sigma_observation_value_a_c_or_unclassified_admitted(regime):
    """A and C keep today's value; so does ``""`` (the classifier did not run)."""
    o = ob.sigma_observation(_report(**{**U_VALUE, "regime": regime}))
    assert o.kind == ob.VALUE and o.admitted and o.counts_as_measured
    assert o.classified is (regime != "")


def test_sigma_observation_b_value_recorded_not_admitted_but_measured():
    """Ruling 2026-10-02: a two-feature spectrum's value is the fit's choice of feature,
    not the film's σ — recorded with its regime, never told, and measured (no park)."""
    o = ob.sigma_observation(_report(**{**U_VALUE, "regime": "B",
                                        "regime_reason": "valley_then_rise"}))
    assert (o.kind, o.reported, o.regime) == (ob.VALUE, 1.8e-4, "B")
    assert not o.admitted
    assert o.classified and o.counts_as_measured


@pytest.mark.parametrize("regime, reason", [("B", "valley_then_rise"),
                                            *(("U", r) for r in ob.U_SHAPE_REASONS)])
def test_sigma_observation_withheld_value_flag_off_recorded_not_admitted_but_measured(
        regime, reason):
    """Q3 option B (2026-11-17): flag off no longer re-admits a B / shape-U value. The
    number the old rule told is recorded, never told, and — classified exactly as with the
    flag on — the read is measured (no park). Was: told, unclassified (2026-10-01)."""
    report = _unstamped_report(**{**U_VALUE, "regime": regime, "regime_reason": reason})
    o = ob.sigma_observation(report)
    assert o.kind == ob.VALUE and not o.admitted and o.withheld == ob.WITHHELD_REGIME
    assert o.classified and o.counts_as_measured
    assert o.reported == _pre_5234d37_told(report) == 1.8e-4


def test_sigma_observation_legacy_upper_bound_recorded_not_admitted():
    o = ob.sigma_observation(_report(**LEGACY_BOUND))
    assert (o.kind, o.reported) == (ob.UPPER_BOUND, 3e-7)
    assert o.basis == "loss_at_numerator" and o.R_film_basis == "split_bulk"
    assert o.lower is None            # no interval without the active route
    assert not o.admitted and o.classified


@pytest.mark.parametrize("mode", ["bound", "bound_unqualified"])
def test_sigma_observation_route_a_passive_bound_admitted_with_lower(mode):
    o = ob.sigma_observation(_report(**{**A_BOUND, "mode": mode}))
    assert (o.kind, o.reported, o.lower) == (ob.UPPER_BOUND, 5e-4, 1e-4)
    assert (o.basis, o.R_film_ohm) == (REGIME_A_PASSIVE, 4e4)
    assert o.admitted


def test_sigma_observation_active_bound_non_route_basis_not_admitted():
    """Admission keys on the basis too: an active report whose ceiling is not route A's."""
    o = ob.sigma_observation(_report(**{**A_BOUND, "upper_bound_basis": "arc_open"}))
    assert o.kind == ob.UPPER_BOUND and not o.admitted


def test_sigma_observation_foot_lower_bound_admitted():
    o = ob.sigma_observation(_report(**A_LOWER))
    assert (o.kind, o.reported, o.lower) == (ob.LOWER_BOUND, 1e-4, None)
    assert (o.basis, o.R_film_ohm, o.R_film_basis) == (
        REGIME_A_FOOT_LOWER, 2e5, REGIME_A_FOOT_LOWER)
    assert o.admitted and o.counts_as_measured


def test_sigma_observation_flag_off_lower_bound_never_appears():
    """The flag-off shadow carries a finite regime_sigma_lower; it must never surface."""
    o = ob.sigma_observation(_report(**{**A_LOWER, "regime_active": False}))
    assert o.kind is None and o.reported is None and not o.admitted
    assert o.classified                   # still a measured spectrum for the park counter


def test_sigma_observation_unavailable_without_lower_is_unmeasured():
    o = ob.sigma_observation(_report(**{**A_LOWER, "regime_sigma_lower": NAN}))
    assert o == ob.unmeasured("A", regime_aware=True)


# ── Regime-B route outcomes (slice 2 §3.4), as ``engine._regime_b_sigma`` builds them ──

B_ROUTE_VALUE = dict(mode="value", value=4.9e-5, R_reported_ohm=1.26e6,
                     R_basis=REGIME_B_FILM_ARC, regime="B", regime_reason="valley_then_rise",
                     regime_mode="value", regime_sigma=4.9e-5, regime_active=True,
                     regime_b_mode="value", regime_b_sigma=4.9e-5)
B_ROUTE_LOWER = dict(mode="unavailable", R_reported_ohm=3.7e5, R_basis=REGIME_B_ARC_LOWER,
                     regime="U", regime_reason="no_cpe_drop", regime_mode="unavailable",
                     regime_sigma_lower=1.7e-4, regime_R_foot_ohm=3.7e5,
                     regime_active=True, regime_b_mode="lower_bound")
B_ROUTE_UPPER = dict(mode="bound", upper_bound=2.0e-7, upper_bound_basis=REGIME_B_NO_ARC,
                     R_reported_ohm=3.1e8, R_basis=REGIME_B_NO_ARC, provisional=True,
                     regime="B", regime_reason="valley_then_rise", regime_mode="bound",
                     regime_sigma=2.0e-7, regime_active=True, regime_b_mode="upper_bound")
#: Unavailable route: today's B value stands, flagged only by the shadow fields.
B_ROUTE_UNAVAILABLE = {**U_VALUE, "regime": "B", "regime_reason": "valley_then_rise",
                       "R_basis": "sum", "regime_b_mode": "unavailable",
                       "regime_b_detail": "electrode_not_negligible"}


@pytest.mark.parametrize("state, kind, basis, admitted", [
    (B_ROUTE_VALUE, ob.VALUE, REGIME_B_FILM_ARC, True),
    (B_ROUTE_LOWER, ob.LOWER_BOUND, REGIME_B_ARC_LOWER, True),
    (B_ROUTE_UPPER, ob.UPPER_BOUND, REGIME_B_NO_ARC, False),
    (B_ROUTE_UNAVAILABLE, ob.VALUE, "sum", False),
], ids=["value", "lower", "upper", "unavailable"])
def test_sigma_observation_b_route_admission_matrix(state, kind, basis, admitted):
    """Value told; lower bound admitted censored; no-arc ceiling recorded only (Q5); an
    unavailable route leaves today's B value withheld (f8b08b7). All measured (no park)."""
    o = ob.sigma_observation(_report(**state))
    assert (o.kind, o.basis, o.admitted) == (kind, basis, admitted)
    assert o.classified and o.counts_as_measured


def test_sigma_observation_b_lower_bound_basis_not_regime_a():
    """§3.3: a B lower bound must not reach the store spelled as route A's foot."""
    o = ob.sigma_observation(_report(**B_ROUTE_LOWER))
    assert (o.reported, o.R_film_ohm, o.lower) == (1.7e-4, 3.7e5, None)
    assert o.basis == o.R_film_basis == REGIME_B_ARC_LOWER
    assert REGIME_A_FOOT_LOWER not in (o.basis, o.R_film_basis)


def test_sigma_observation_lower_bound_unknown_basis_is_unmeasured_not_regime_a():
    """An active non-A lower bound with no lower-bound token reads ``""`` (§3.1(a)): an
    unknown never borrows route A's checked token. On A the foot is the only one there is."""
    unknown = ob.sigma_observation(_report(**{**B_ROUTE_LOWER, "R_basis": "split_bulk"}))
    assert unknown.kind == ob.LOWER_BOUND and unknown.basis == unknown.R_film_basis == ""
    a = ob.sigma_observation(_report(**{**A_LOWER, "R_basis": REGIME_A_FIT_RB}))
    assert a.basis == a.R_film_basis == REGIME_A_FOOT_LOWER


@pytest.mark.parametrize("change", [{"regime_active": False}, {"R_basis": "sum"}],
                         ids=["not_active", "other_basis"])
def test_sigma_observation_b_value_carve_out_needs_basis_and_active(change):
    """The carve-out keys on the film-arc basis **and** a taken route, never on the label."""
    o = ob.sigma_observation(_report(**{**B_ROUTE_VALUE, **change}))
    assert o.kind == ob.VALUE and not o.admitted and o.classified


def test_sigma_observation_b_route_upper_bound_never_admitted_even_as_route_a_basis_set():
    """The upper bound's refusal is the basis list, not the regime: positive control that
    the same report with route A's ceiling basis WOULD be admitted."""
    assert REGIME_B_NO_ARC not in ob.ROUTE_A_BOUND_BASES
    a_basis = {**B_ROUTE_UPPER, "upper_bound_basis": REGIME_A_PASSIVE}
    assert ob.sigma_observation(_report(**a_basis)).admitted is True
    assert ob.sigma_observation(_report(**B_ROUTE_UPPER)).admitted is False


@pytest.mark.parametrize("state", [B_ROUTE_VALUE, B_ROUTE_LOWER, B_ROUTE_UPPER,
                                   B_ROUTE_UNAVAILABLE],
                         ids=["value", "lower", "upper", "unavailable"])
def test_sigma_observation_b_route_flag_off_bounds_rolled_back_withholding_kept(state):
    """Flag off rolls back bound admission and classification of every bound; a value is
    told only where the withholding rule allows it (Q3 option B) — here the film-arc value
    — and a withheld one keeps its classification (the unavailable route's B sum value)."""
    o = ob.sigma_observation(_unstamped_report(**state))
    assert o.admitted is (o.kind == ob.VALUE and o.basis == REGIME_B_FILM_ARC)
    assert o.classified is (o.kind == ob.VALUE and not o.admitted)


def test_sigma_observation_not_ok_recorded_not_admitted():
    for state, kind in ((A_VALUE, ob.VALUE), (A_BOUND, ob.UPPER_BOUND),
                        (A_LOWER, ob.LOWER_BOUND)):
        o = ob.sigma_observation(_report(ok=False, **state))
        assert o.kind == kind and o.reported is not None, kind
        assert not o.admitted, kind
        assert o.classified, kind


@pytest.mark.parametrize("bad", [NAN, math.inf, 0.0, -1e-4])
def test_sigma_observation_non_finite_or_nonpositive_reported_is_none(bad):
    for state, field in ((A_VALUE, "value"), (A_BOUND, "upper_bound"),
                         (A_LOWER, "regime_sigma_lower")):
        o = ob.sigma_observation(_report(**{**state, field: bad}))
        assert o.kind is None and o.reported is None and not o.admitted, field
        assert o.regime == "A" and o.classified, field


@pytest.mark.parametrize("regime, classified",
                         [("A", True), ("B", True), ("C", True), ("U", False), ("", False)])
def test_sigma_observation_regime_label_sets_classified(regime, classified):
    o = ob.sigma_observation(_report(mode="unavailable", regime=regime))
    assert o.kind is None and o.regime == regime
    assert o.classified is classified and o.counts_as_measured is classified


def test_sigma_observation_malformed_report_unmeasured_never_raises():
    """Unreadable = unstamped = the pre-regime rule: nothing classified. A stamped report
    that fails mid-read keeps the armed classification."""
    assert ob.sigma_observation(None) == ob.unmeasured(regime_aware=False)
    broken = SimpleNamespace(ok=True, sigma=SimpleNamespace(regime="B"))
    assert ob.sigma_observation(broken) == ob.unmeasured("B", regime_aware=False)
    assert not ob.sigma_observation(broken).classified
    stamped = SimpleNamespace(ok=True, sigma=SimpleNamespace(regime="B", regime_aware=True))
    assert ob.sigma_observation(stamped) == dataclasses.replace(
        ob.unmeasured("B", regime_aware=True), classified=False)


class _SigmaThatRaises:
    """A stamped ``SigmaReport`` stand-in whose labels read cleanly but whose body raises
    inside ``_observe`` -- an analysis crash after the classifier has labelled it."""

    def __init__(self, regime: str, regime_aware: bool) -> None:
        self.regime, self.regime_reason, self.regime_aware = regime, "", regime_aware

    @property
    def regime_active(self):
        raise RuntimeError("analysis crashed")


@pytest.mark.parametrize("aware", [True, False])
@pytest.mark.parametrize("regime", ["A", "B", "C"])
def test_sigma_observation_exception_classified_regime_never_counts_as_measured(regime, aware):
    """Ruling 2026-10-01: a crash is never a measurement, whatever the flag or label; the
    labels are kept as a record."""
    o = ob.sigma_observation(SimpleNamespace(ok=True, sigma=_SigmaThatRaises(regime, aware)))
    assert o.classified is False and o.counts_as_measured is False and o.admitted is False
    assert o.kind is None
    assert (o.regime, o.regime_reason, o.regime_aware) == (regime, "", aware)


def test_unmeasured_is_nothing_stateable():
    o = ob.unmeasured(regime_aware=True)
    assert (o.kind, o.reported, o.lower, o.R_film_ohm) == (None, None, None, None)
    assert (o.regime, o.basis, o.admitted, o.classified) == ("", "", False, False)
    assert not o.counts_as_measured


@pytest.mark.parametrize("kind, admitted, classified, expected", [
    (ob.VALUE, True, False, True),
    (ob.UPPER_BOUND, False, False, False),
    (None, True, False, False),
    (None, False, True, True),
    (ob.UPPER_BOUND, False, True, True),
    (None, False, False, False),
])
def test_sigma_observation_counts_as_measured_truth_table(kind, admitted, classified,
                                                          expected):
    o = dataclasses.replace(ob.unmeasured(regime_aware=True), kind=kind, admitted=admitted,
                            classified=classified)
    assert o.counts_as_measured is expected


def test_sigma_observation_kinds_are_the_store_vocabulary():
    assert ob.KINDS == ("value", "lower_bound", "upper_bound")


# ── On a report the engine built ──────────────────────────────────────────────────


def test_sigma_observation_engine_compressed_a_lower_only_with_flag_on():
    """The production path: flag on → an admitted foot lower bound; flag off → not, and
    nothing classified (the rollback)."""
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.regime_route import RegimeSettings
    from tests import eis_regime_synthetic as syn
    from tests.eis_regime_golden import golden_inputs

    eis = syn.as_eis(syn.RIG_F, syn.regime_a_rs(
        "compressed", 1.5e5, 0.6, 0.85, 1e5, 1e5, 20e-6, True, seed=503))
    on, off = (ob.sigma_observation(analyze_spectrum(
        eis, **golden_inputs(15), regime=RegimeSettings(enabled=flag)))
        for flag in (True, False))
    assert on.kind == ob.LOWER_BOUND and on.basis == REGIME_A_FOOT_LOWER
    assert on.R_film_ohm is not None and on.R_film_ohm > 0
    assert on.classified and on.counts_as_measured
    assert off.kind != ob.LOWER_BOUND and not off.classified


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
def test_sigma_observation_engine_jagged_u_not_judged_unmeasured_either_flag(flag):
    """§3.2 for F3: real data reaches it. Q5 (``142833Z`` ch25) classifies U for bad data
    (``phase_incoherent``). Since the admission wave (A3) the engine states neither a value
    nor a bound for it — ``not_judged``, in both flag states (was: a ~1.8e-4 S/cm value,
    arming review §5.2, refused since Q3 option B). Nothing stated, nothing admitted, and
    bad data, so unclassified: the read counts toward a park either way."""
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.regime_route import RegimeSettings
    from softae.analysis.eis_data import EISResult
    from tests.eis_regime_golden import DATA, golden_inputs

    path = DATA / "jagged_20260820T142833Z_ch25.txt"
    if not path.exists():
        pytest.skip(f"real fixture absent: {path} (tests/data/ is gitignored)")
    report = analyze_spectrum(EISResult.load(path), **golden_inputs(25),
                              regime=RegimeSettings(enabled=flag))
    assert report.sigma.regime == "U" and report.sigma.mode == "not_judged"
    assert report.sigma.regime_reason == "phase_incoherent"        # bad data: Q5 refused
    o = ob.sigma_observation(report)
    assert o.kind is None and o.reported is None and o.lower is None
    assert not o.admitted
    assert not o.classified and not o.counts_as_measured


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
def test_sigma_observation_mock_rig_floor_phase_ambiguous_value_withheld_either_flag(flag):
    """The mock rig's default spectrum is unrecognised-shape U. Through the campaign's
    own raw -> report hop its value is withheld in both flag states (ruling 2026-10-02,
    flag-independent since Q3 option B; was: told flag off) — and measured either way,
    so a mock-rig campaign never parks."""
    from softae.analysis.eis.regime_route import RegimeSettings
    from softae.core.autonomous_wiring import _spectrum_report_from_raw
    from softae.drivers.mock_espico import _synthetic_eis

    report = _spectrum_report_from_raw([_synthetic_eis(seed=0)], channel=5,
                                       thickness_um=150.0,
                                       regime=RegimeSettings(enabled=flag))
    s = report.sigma
    assert (s.regime, s.regime_reason, s.mode) == ("U", "floor_phase_ambiguous", "value")
    o = ob.sigma_observation(report)
    assert o.kind == ob.VALUE and o.reported is not None and o.counts_as_measured
    assert not o.admitted and o.withheld == ob.WITHHELD_REGIME
    assert o.classified                         # a withheld value keeps its label


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
def test_sigma_observation_engine_b_value_withheld_either_flag_a_value_admitted(flag):
    """§3.2 for the 2026-10-02 ruling: engine-built reports reach both sides. A Step-1 B
    spectrum states a value in both flag states (the report is identical); it is recorded
    untold but measured in both (Q3 option B; was: told flag off), and the number recorded
    is the one the pre-``5234d37`` rule told. A Step-1 A spectrum's value is told in both."""
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.regime_route import RegimeSettings
    from tests import eis_regime_synthetic as syn
    from tests.eis_regime_golden import golden_inputs

    def observe(gen):
        _, Z = next(gen())
        report = analyze_spectrum(syn.as_eis(syn.RIG_F, Z), **golden_inputs(15),
                                  regime=RegimeSettings(enabled=flag))
        return report, ob.sigma_observation(report)

    b_report, b = observe(syn.step1_regime_b)
    assert (b_report.sigma.regime, b_report.sigma.mode) == ("B", "value")
    assert b.kind == ob.VALUE and b.reported is not None and b.counts_as_measured
    assert not b.admitted and b.classified
    assert b.reported == _pre_5234d37_told(b_report)

    a_report, a = observe(syn.step1_regime_a)
    assert (a_report.sigma.regime, a_report.sigma.mode) == ("A", "value")
    assert a.kind == ob.VALUE and a.admitted and a.counts_as_measured


#: Board-2 PAA well 14 (``eis_regime_arming_review.md`` §4): non_monotone U, old-route
#: ceiling. Read in place from the run directory, read-only; skips where it is absent.
PAA_NON_MONOTONE = Path(r"C:\Users\Osuji\softae_data\runs\20260929T150528Z_manual_eis"
                        r"\eis\ch14_manual.txt")


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
def test_sigma_observation_engine_paa_non_monotone_bound_counts_as_measured(flag):
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.regime_route import RegimeSettings
    from softae.analysis.eis_data import EISResult
    from tests.eis_regime_golden import golden_inputs

    if not PAA_NON_MONOTONE.exists():
        pytest.skip(f"real spectrum absent: {PAA_NON_MONOTONE}")
    report = analyze_spectrum(EISResult.load(PAA_NON_MONOTONE), **golden_inputs(14),
                              regime=RegimeSettings(enabled=flag))
    assert (report.sigma.regime, report.sigma.regime_reason) == ("U", "non_monotone")
    o = ob.sigma_observation(report)
    assert o.kind == ob.UPPER_BOUND and not o.admitted
    # Flag off: an old-route bound is unmeasured and counts to a park, as before 5234d37.
    assert o.classified is flag and o.counts_as_measured is flag


# ── Flag off: the pre-5234d37 decision (ruling 2026-10-01) minus the withholding, which ──
# ── Q3 option B (2026-11-17) keeps in both flag states ──────────────────────────────────


def _pre_5234d37_told(report) -> float | None:
    """The campaign decision before ``5234d37``, reproduced from git, not from memory.

    ``git show 5234d37^:src/softae/core/autonomous_wiring.py``, ``_sigma_from_eis_raw``
    (unchanged by ``9e586d8``, which touched neither wiring nor the loop)::

        if report is None: return None
        if not report.ok: return None                      # objective_rejected_by_gates
        if not report.sigma.is_value: return None          # objective_declined_bound
        value = float(report.sigma.value)                  # except -> None
        return value if math.isfinite(value) and value > 0 else None

    ``is_value`` is ``mode == "value"`` (``report.py``). The loop then told any non-None
    number and counted ``None`` as unmeasured, toward the park (``_is_unmeasured``).
    """
    if report is None or not report.ok or report.sigma.mode != "value":
        return None
    try:
        value = float(report.sigma.value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _flag_off_decision(report) -> tuple[float | None, bool]:
    """Today's campaign decision: ``(told number or None, counts toward the park)``.

    Read the way ``_sigma_from_eis_raw`` and ``AutonomousLoop._close_well`` read it: an
    admitted ``value`` is told; anything else is measured-untold if it
    ``counts_as_measured``, else unmeasured. The feasibility label and the DOE outcome
    follow from exactly these two facts.
    """
    o = ob.sigma_observation(report)
    told = o.reported if (o.kind == ob.VALUE and o.admitted) else None
    return told, (told is None and not o.counts_as_measured)


def _old_decision(report) -> tuple[float | None, bool]:
    told = _pre_5234d37_told(report)
    return told, told is None


#: The withholding rule restated from the rulings, not imported, so the module under test
#: cannot grade itself: regimes whose value never tells (2026-10-02) and the value bases
#: that may tell (2026-11-17, Q2).
_RULED_WITHHELD_REGIMES = ("B", "U")
_RULED_TELLABLE_BASES = ("split_bulk", "regime_a_fit_rb", "regime_b_film_arc")


def _ruled_flag_off_decision(report) -> tuple[float | None, bool]:
    """The flag-off decision since Q3 option B (2026-11-17): the pre-``5234d37`` rule,
    except that a finite stated value the withholding rule refuses — B or U (bar a taken
    film-arc route), or a basis off the allowlist — is never told, and counts toward a
    park exactly when its label does not classify. Bounds and nothing-stateable keep the
    old rule (the flag still rolls those back)."""
    s = report.sigma
    if s.mode != "value" or ob._positive(s.value) is None:
        return _old_decision(report)
    film_arc = bool(s.regime_active) and s.R_basis == "regime_b_film_arc"
    withheld = ((s.regime in _RULED_WITHHELD_REGIMES and not film_arc)
                or s.R_basis not in _RULED_TELLABLE_BASES)
    if not withheld:
        return _old_decision(report)
    return None, not ob.is_classified(s.regime, s.regime_reason)


#: Flag-off reports as the engine leaves them: classifier labels set (the shadow runs in
#: both flag states), ``regime_active`` False, and no ``regime_aware`` stamp.
FLAG_OFF_CASES = {
    **{f"value_{r or 'unclassified'}": dict(U_VALUE, regime=r) for r in ("", "A", "B", "C")},
    "value_u_incoherent": dict(U_VALUE, regime_reason="incoherent"),
    "value_u_phase_incoherent": dict(U_VALUE, regime_reason="phase_incoherent"),
    "value_u_shape_non_monotone": dict(U_VALUE, regime_reason="non_monotone"),
    "old_bound_b": {**LEGACY_BOUND, "regime": "B", "regime_reason": "valley_then_rise"},
    "old_bound_c": {**LEGACY_BOUND, "regime": "C", "regime_reason": "no_plateau"},
    "old_bound_a": LEGACY_BOUND,
    "old_bound_unqualified_b": {**LEGACY_BOUND, "mode": "bound_unqualified", "regime": "B"},
    "old_bound_u_shape": {**LEGACY_BOUND, "regime": "U", "regime_reason": "non_monotone"},
    "a_shadow_passive_bound": {**A_BOUND, "regime_active": False},
    "a_shadow_lower_unavailable": {**A_LOWER, "regime_active": False},
    # Route-A states with no stamp (hand-built, or older than the field): stored as
    # stated, never admitted.
    "a_route_bound_unstamped": A_BOUND,
    "a_route_lower_unstamped": A_LOWER,
    "a_route_value_unstamped": A_VALUE,
    "c_unavailable": dict(mode="unavailable", regime="C", regime_reason="no_plateau"),
    "u_unavailable_shape": dict(mode="unavailable", regime="U",
                                regime_reason="floor_phase_ambiguous"),
    **{f"value_b_{tag}": dict(U_VALUE, regime="B", value=v)
       for tag, v in (("nan", NAN), ("inf", math.inf), ("zero", 0.0), ("neg", -1e-4))},
    # The basis rule (Q2), which flag off no longer rolls back (Q3 option B).
    **{f"value_c_{basis}": dict(U_VALUE, regime="C", regime_reason="no_plateau",
                                R_basis=basis)
       for basis in ("sum", "sum_unqualified", "a_basis_nobody_filed")},
    "value_unclassified_sum": dict(U_VALUE, regime="", R_basis="sum"),
}


@pytest.mark.parametrize("ok", [True, False], ids=["ok", "not_ok"])
@pytest.mark.parametrize("name", sorted(FLAG_OFF_CASES))
def test_sigma_observation_flag_off_constructed_matches_ruled_decision(name, ok):
    """No stamp = ``regime_aware`` False, the field's default: the old rule for every
    kind, bar the withholding that Q3 option B keeps in both flag states. (Was: the old
    rule exactly, which told every finite value.)"""
    report = _unstamped_report(ok=ok, **FLAG_OFF_CASES[name])
    assert _flag_off_decision(report) == _ruled_flag_off_decision(report)


def test_sigma_observation_flag_off_constructed_cases_reach_both_sides_of_the_ruling():
    """The comparison above is not vacuous: the cases include values the old rule told
    and the ruled one withholds (B, U, C-sum), and values both still tell (A, C split)."""
    moved = kept = 0
    for name, state in FLAG_OFF_CASES.items():
        report = _unstamped_report(**state)
        if _old_decision(report)[0] is None:
            continue
        if _ruled_flag_off_decision(report)[0] is None:
            moved += 1
        else:
            kept += 1
    assert moved >= 6 and kept >= 2, (moved, kept)


def _flag_off_corpus():
    """The 34-spectrum probe set: six Step-1 A/B/C each, plus the real regime corpus."""
    import itertools

    from tests import eis_regime_synthetic as syn
    from tests.eis_regime_golden import real_corpus

    for family, gen in (("A", syn.step1_regime_a), ("B", syn.step1_regime_b),
                        ("C", syn.step1_regime_c)):
        for i, (_, Z) in enumerate(itertools.islice(gen(), 6)):
            yield f"step1_{family}{i}", syn.as_eis(syn.RIG_F, Z), True
    for name, eis in real_corpus():
        yield name, eis, False


def test_sigma_observation_flag_off_engine_corpus_matches_ruled_decision():
    """§3.2: the flag-off decision holds on reports the production path builds.

    The ruled decision is the pre-``5234d37`` rule plus the withholding Q3 option B keeps
    (was: the old rule exactly). Also asserts the branches are actually visited by the
    synthetic half (always present; ``tests/data/`` is gitignored): an old-route bound on
    a classified regime (C), a classified unavailable (C), a bad-data U stated
    ``not_judged`` (neither value nor bound), and a B value — the one the ruling moved — so
    a green here is not a green over a population that never reached them. Since the
    admission wave (A3) every synthetic U is bad data, so the old-route U bound is no longer
    reachable on the synthetic set. Flag off, a Step-1 A spectrum reports today's route,
    so the A-route bound/unavailable never appear (by design). No synthetic spectrum
    states a C value on the sum basis; ``test_admission_basis.py`` reads rung 3c's real one.
    """
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.regime_route import RegimeSettings
    from tests.eis_regime_golden import golden_inputs

    mismatches, visited = [], set()
    for name, eis, synthetic in _flag_off_corpus():
        report = analyze_spectrum(eis, **golden_inputs(15),
                                  regime=RegimeSettings(enabled=False))
        if synthetic:
            visited.add((report.sigma.regime, report.sigma.mode))
        now, ruled = _flag_off_decision(report), _ruled_flag_off_decision(report)
        if now != ruled:
            mismatches.append((name, report.sigma.regime, report.sigma.regime_reason,
                               report.sigma.mode, now, ruled))
    assert {("A", "value"), ("B", "value"), ("C", "bound"), ("C", "unavailable"),
            ("U", "not_judged")} <= visited, visited
    assert mismatches == []


# ── The displaced statement (regime_b_keep_legacy_spec.md §2.2; operator Q1, Q2) ────

#: Today's B value (withheld under the regime rules), and the B route's film-arc value
#: built over it the way ``engine._regime_report`` builds a taken route's report.
B_TODAY = dict(mode="value", value=5.7e-4, R_reported_ohm=9.1e4, R_basis="sum",
               rho=0.98, cross_check_pct=86.0, rel_uncertainty=0.05, regime="B",
               regime_reason="valley_then_rise", fit_implied_sigma=5.7e-4)
B_ROUTED = dict(B_TODAY, value=3.1e-6, R_reported_ohm=1.7e7, R_basis=REGIME_B_FILM_ARC,
                rho=NAN, regime_mode="value", regime_sigma=3.1e-6, regime_active=True)


def _routed_report(**over) -> SpectrumReport:
    today = SigmaReport(**{**B_TODAY, "regime_aware": True})
    return _report(**{**B_ROUTED, **over, "unrouted": today})


def test_sigma_observation_b_taken_unrouted_record_matches_flag_off_observation():
    routed = _routed_report()
    off = _report(**B_TODAY)
    o, o_off = ob.sigma_observation(routed), ob.sigma_observation(off)
    assert (o.kind, o.basis, o.admitted) == (ob.VALUE, REGIME_B_FILM_ARC, True)
    assert o_off.unrouted is None and not o_off.admitted             # today: withheld
    record = dict(o.unrouted)
    assert list(record) == list(ob.UNROUTED_OBSERVATION_FIELDS + ob.UNROUTED_REPORT_FIELDS)
    for f in ob.UNROUTED_OBSERVATION_FIELDS:
        assert record[f] == getattr(o_off, f), f
    for f in ob.UNROUTED_REPORT_FIELDS:
        want = getattr(off.sigma, f)
        assert record[f] == want or (want != want and record[f] != record[f]), f
    hash(o)                                                          # stays hashable


def test_sigma_observation_no_unrouted_record_none():
    assert ob.sigma_observation(_report(**A_VALUE)).unrouted is None
    assert ob.sigma_observation(_report(**B_TODAY)).unrouted is None


def test_sigma_observation_unrouted_unreadable_record_none_routed_observation_stands():
    """A record that cannot be read costs the record, never the routed observation."""
    report = _report(**{**B_ROUTED, "unrouted": SimpleNamespace(mode="value")})
    o = ob.sigma_observation(report)
    assert o.unrouted is None
    assert (o.kind, o.basis, o.admitted) == (ob.VALUE, REGIME_B_FILM_ARC, True)


# ── Floor and ceiling provenance (floor_provenance_persist_spec.md §3.2) ──────────

PAST_LADDER = ("no phase floor at |Z| 1.3e+08 Ω: past the resistor ladder, whose top "
               "row is 1e+07 Ω (floor valid to 1e+08 Ω)")


#: Named, never sliced by position (``eis_value_admission_wave_spec.md`` §5.3 trap).
_FLOOR_KEYS = tuple(k for k in ob.FLOOR_PROVENANCE_FIELDS if k != "floor_source")
#: The fields read off ``report.sigma``: lost together when it is absent or unreadable.
_SIGMA_BORNE = ob.CEILING_PROVENANCE_FIELDS + ob.ADMISSION_FIELDS


def _decision(**over):
    from softae.analysis.eis.report import HeadroomDecision

    base = dict(mode="bound", provisional=False, headroom=0.5, floor_tand=2.5e-3,
                floor_eps_deg=0.14, floor_z_anchor_ohm=1e7, floor_row_ids=(11, 12),
                z_lookup_ohm=3e6, numerator_f_hz=1e3)
    return HeadroomDecision(**{**base, **over})


def _carried(headroom=None, source="", **sigma) -> SpectrumReport:
    return dataclasses.replace(_report(**sigma), headroom=headroom, headroom_source=source)


def test_bound_provenance_ceiling_less_bound_carries_reason():
    """Production-shaped: the no-floor exit's decision and the bound it leaves."""
    no_floor = _decision(mode="bound_unqualified", headroom=NAN, floor_tand=NAN,
                         floor_eps_deg=NAN, floor_z_anchor_ohm=NAN, floor_row_ids=None,
                         z_lookup_ohm=1.3e8)
    p = ob.bound_provenance(_carried(no_floor, "sweep", mode="bound_unqualified",
                                     upper_bound_reason=PAST_LADDER))
    assert (p["ceiling_basis"], p["ceiling_reason"]) == ("unavailable", PAST_LADDER)
    assert (p["floor_source"], p["floor_z_lookup_ohm"]) == ("sweep", 1.3e8)
    assert p["tand_floor"] is None and p["floor_row_ids"] is None


def test_bound_provenance_value_report_ceiling_fields_empty_not_none():
    p = ob.bound_provenance(_carried(_decision(mode="value"), "sweep", mode="value",
                                     value=1e-4))
    assert (p["ceiling_basis"], p["ceiling_reason"]) == ("", "")
    assert (p["ceiling_f_hz"], p["ceiling_eps_deg"]) == (None, None)
    assert (p["floor_source"], p["tand_floor"], p["floor_row_ids"]) == (
        "sweep", 2.5e-3, (11, 12))


def test_bound_provenance_report_without_headroom_source_none():
    """A report read with no decision says so: ``"none"``, never a floor, never NULL."""
    p = ob.bound_provenance(_report(mode="value", value=1e-4))
    assert p["floor_source"] == ob.FLOOR_SOURCE_NONE
    assert all(p[k] is None for k in _FLOOR_KEYS)
    assert ob.bound_provenance(None) is None


def test_bound_provenance_decision_without_floor_number_none_any_source():
    """A carried decision holding no floor number (``decide_report_mode`` with no cell:
    ``mode='unavailable'``, every floor field NaN) is ``"none"`` whatever source it rides
    under — no floor decided it, so no source may claim one."""
    import numpy as np

    from softae.analysis.eis.report import decide_report_mode

    f = np.logspace(0, 5, 21)
    no_cell = decide_report_mode(f, 1e5 / (1 + 1j * f / 1e3), envelope=None, cell=None)
    assert no_cell.mode == "unavailable", "premise: the production no-cell exit"
    for source in ("sweep", "regime_a_plateau", "", "bogus"):
        p = ob.bound_provenance(_carried(no_cell, source, mode="value", value=1e-4))
        assert p["floor_source"] == ob.FLOOR_SOURCE_NONE, source
        assert all(p[k] is None for k in _FLOOR_KEYS), source
    # Controls: a lookup impedance alone (the past-ladder exit) or a floor alone is a
    # floor number, and keeps its source.
    for floor in (dict(z_lookup_ohm=1.3e8), dict(floor_tand=2.5e-3)):
        held = dataclasses.replace(no_cell, **floor)
        assert ob.bound_provenance(_carried(held, "sweep", mode="value", value=1e-4))[
            "floor_source"] == "sweep", floor


def test_bound_provenance_headroom_without_source_unlabelled_never_empty():
    """F2: a decision whose source is not named is ``"unlabelled"`` — not ``""`` (a third
    spelling beside NULL and ``"none"``), and not assumed to be the sweep's."""
    from types import SimpleNamespace

    no_attr = SimpleNamespace(headroom=_decision(), sigma=SimpleNamespace(mode="value"))
    for report in (_carried(_decision(), "", mode="value", value=1e-4),
                   _carried(_decision(), "bogus_token", mode="value", value=1e-4),
                   no_attr):
        p = ob.bound_provenance(report)
        assert p["floor_source"] == ob.FLOOR_SOURCE_UNLABELLED
        assert p["tand_floor"] == 2.5e-3          # the floor is still the one carried


def test_bound_provenance_floor_source_values_are_the_closed_set():
    """Every shape a report can take lands in :data:`FLOOR_SOURCES`, and ``""`` is in no
    reachable state. ``None`` (not recorded) is no reading's answer but the unreadable's."""
    from softae.analysis.eis.report import (
        HEADROOM_REGIME_A_PLATEAU,
        HEADROOM_REGIME_B,
        HEADROOM_SWEEP,
    )

    assert set(ob.FLOOR_SOURCES) == {HEADROOM_SWEEP, HEADROOM_REGIME_A_PLATEAU,
                                     HEADROOM_REGIME_B, ob.FLOOR_SOURCE_NONE,
                                     ob.FLOOR_SOURCE_UNLABELLED}
    assert "" not in ob.FLOOR_SOURCES
    seen = set()
    for headroom in (None, _decision()):
        for source in ("", "bogus", *ob.FLOOR_SOURCES):
            seen.add(ob.bound_provenance(_carried(headroom, source, mode="value",
                                                  value=1e-4))["floor_source"])
    assert seen == set(ob.FLOOR_SOURCES)


def test_bound_provenance_without_sigma_keeps_floor_fields_ceiling_none():
    """F1: the parts are read independently; a missing ``sigma`` leaves the ceiling
    *not recorded* (``None``, not ``""`` = "not a bound") and the floor intact, and is
    no error: nothing is logged as unreadable."""
    from types import SimpleNamespace

    from structlog.testing import capture_logs

    with capture_logs() as logs:
        p = ob.bound_provenance(SimpleNamespace(headroom=_decision(),
                                                headroom_source="sweep"))
    assert (p["floor_source"], p["tand_floor"], p["floor_row_ids"]) == (
        "sweep", 2.5e-3, (11, 12))
    assert all(p[k] is None for k in _SIGMA_BORNE)
    assert not [e for e in logs if e["event"].startswith("bound_provenance")], logs


def test_bound_provenance_unreadable_part_logged_other_part_kept():
    """A part that raises is logged and costs only its own fields; both raising is
    ``None``. Positive control for the no-log assertion above."""
    from types import SimpleNamespace

    from structlog.testing import capture_logs

    class _Raises:
        def __getattr__(self, name):
            raise RuntimeError(name)

    with capture_logs() as logs:
        p = ob.bound_provenance(SimpleNamespace(headroom=_decision(),
                                                headroom_source="sweep", sigma=_Raises()))
    assert p["tand_floor"] == 2.5e-3
    assert all(p[k] is None for k in _SIGMA_BORNE)
    assert [e["event"] for e in logs] == ["bound_provenance_unreadable"]


def test_bound_provenance_nan_fields_become_none():
    p = ob.bound_provenance(_carried(
        _decision(z_lookup_ohm=NAN, floor_tand=NAN, floor_z_anchor_ohm=NAN), "sweep",
        mode="bound", upper_bound=NAN, upper_bound_f_hz=NAN, upper_bound_eps_deg=NAN,
        upper_bound_basis="loss_at_numerator"))
    assert list(p) == list(ob.BOUND_PROVENANCE_FIELDS)
    assert not [k for k, v in p.items() if isinstance(v, float) and not math.isfinite(v)]
    assert (p["floor_z_lookup_ohm"], p["tand_floor"], p["ceiling_f_hz"]) == (None,) * 3


def test_bound_provenance_stated_loss_ceiling_carries_basis_frequency_and_eps():
    p = ob.bound_provenance(_carried(
        _decision(), "sweep", mode="bound", upper_bound=3e-7, upper_bound_f_hz=1e3,
        upper_bound_basis="loss_at_numerator", upper_bound_eps_deg=0.14))
    assert (p["ceiling_basis"], p["ceiling_f_hz"], p["ceiling_eps_deg"],
            p["ceiling_reason"]) == ("loss_at_numerator", 1e3, 0.14, "")


def test_sigma_observation_unmeasured_path_keeps_provenance():
    """A ceiling-less bound has no stated number (kind None) and still records why."""
    report = _carried(_decision(floor_row_ids=None, floor_tand=NAN), "sweep",
                      mode="bound_unqualified", upper_bound_reason=PAST_LADDER)
    o = ob.sigma_observation(report)
    assert o.kind is None
    assert dict(o.provenance)["ceiling_reason"] == PAST_LADDER
    assert dict(o.provenance) == ob.bound_provenance(report)
    hash(o)                                                          # stays hashable


def test_sigma_observation_provenance_excluded_from_equality():
    report = _carried(_decision(), "sweep", **A_VALUE)
    assert ob.sigma_observation(report) == dataclasses.replace(
        ob.sigma_observation(report), provenance=None)


# ── Value-admission wave (eis_value_admission_wave_spec.md §5.2, §5.3, §12) ───────


@pytest.mark.parametrize("state", ob.FLOOR_CLASS_UNCHECKED_STATES)
def test_bound_provenance_unresolved_state_provisional_null(state):
    """§5.2: no class comparison was made, so the flag is *not recorded* — ``False``
    would say "checked, agrees" (§3.1(a)). Both stores read it from here."""
    for flag in (True, False):
        h = _decision(floor_class_provisional=flag, floor_class_state=state)
        p = ob.bound_provenance(_carried(h, "sweep", mode="value", value=1e-4))
        assert p["floor_class_provisional"] is None, (state, flag)
        assert p["floor_source"] == "sweep" and p["tand_floor"] == 2.5e-3
    # Controls: a comparison made, or a decision predating the field, keeps the flag.
    for other in ("ok", "provisional", ""):
        h = _decision(floor_class_provisional=True, floor_class_state=other)
        assert ob.bound_provenance(_carried(h, "sweep", mode="value", value=1e-4))[
            "floor_class_provisional"] is True, other
    assert ob.bound_provenance(_carried(_decision(floor_class_provisional=True), "sweep",
                                        mode="value", value=1e-4))[
        "floor_class_provisional"] is True


def test_bound_provenance_admission_fields_not_filed_under_ceiling():
    """§5.3 trap: the groups are named, not sliced. The ten earlier fields keep their
    order and come first, the admission group is appended whole and apart from the
    ceiling group, and setting every admission field moves no floor or ceiling field."""
    assert ob.BOUND_PROVENANCE_FIELDS == (ob.FLOOR_PROVENANCE_FIELDS
                                          + ob.CEILING_PROVENANCE_FIELDS
                                          + ob.ADMISSION_PROVENANCE_FIELDS)
    assert ob.BOUND_PROVENANCE_FIELDS[:10] == (
        "floor_source", "floor_z_lookup_ohm", "tand_floor", "phase_noise_at_ohm",
        "floor_row_ids", "floor_class_provisional", "ceiling_basis", "ceiling_f_hz",
        "ceiling_eps_deg", "ceiling_reason")
    assert ob.CEILING_PROVENANCE_FIELDS == ("ceiling_basis", "ceiling_f_hz",
                                            "ceiling_eps_deg", "ceiling_reason")
    assert not set(ob.ADMISSION_PROVENANCE_FIELDS) & (
        set(ob.FLOOR_PROVENANCE_FIELDS) | set(ob.CEILING_PROVENANCE_FIELDS))
    assert set(ob.ADMISSION_FIELDS) < set(ob.ADMISSION_PROVENANCE_FIELDS)

    def bound():
        return _carried(_decision(), "sweep", mode="bound", upper_bound=3e-7,
                        upper_bound_f_hz=1e3, upper_bound_basis="loss_at_numerator")

    plain = bound()
    b = bound()
    full = dataclasses.replace(
        b, envelope=SimpleNamespace(phase_floor_statistic="stray_corrected"),
        sigma=dataclasses.replace(b.sigma, conductance_check="not_applicable",
                                  conductance_reason="", judgement="judged",
                                  judgement_reason=""),
        headroom=dataclasses.replace(b.headroom, z_lookup_basis="numerator",
                                     floor_class_state="ok"))
    p_full, p_plain = ob.bound_provenance(full), ob.bound_provenance(plain)
    assert list(p_full) == list(p_plain) == list(ob.BOUND_PROVENANCE_FIELDS)
    old = ob.FLOOR_PROVENANCE_FIELDS + ob.CEILING_PROVENANCE_FIELDS
    assert {k: p_full[k] for k in old} == {k: p_plain[k] for k in old}
    assert (p_full["conductance_check"], p_full["conductance_reason"],
            p_full["judgement"], p_full["floor_z_lookup_basis"],
            p_full["phase_floor_statistic"], p_full["floor_class_state"]) == (
        "not_applicable", "", "judged", "numerator", "stray_corrected", "ok")
    # Control: the record without them is all None, so the read above is real.
    assert {k: p_plain[k] for k in ob.ADMISSION_PROVENANCE_FIELDS} == dict.fromkeys(
        ob.ADMISSION_PROVENANCE_FIELDS)


def _not_judged_sigma(**over) -> dict:
    """A not-judged statement as §3.3 builds it, the fit kept — plus a stray ``value``
    and ``upper_bound``, so the mode alone must decide: a leak of ``not_judged`` into the
    value or bound branch would otherwise still end unmeasured on the missing number."""
    return {"mode": "not_judged", "R_reported_ohm": 1e5, "fit_implied_sigma": 2e-5,
            "value": 2e-5, "upper_bound": 3e-7, "upper_bound_basis": REGIME_A_PASSIVE,
            "R_basis": "split_bulk", "regime": "U", "regime_reason": "incoherent",
            **over}


@pytest.mark.parametrize("aware", [True, False])
def test_observation_not_judged_unmeasured_counts_toward_park(aware):
    """§3.3: ``_observe``'s ``else`` branch — kind ``None``, not admitted, not classified,
    so it counts toward the park exactly as today's bad-data-U value and bound do."""
    from structlog.testing import capture_logs

    report = _unstamped_report(**_not_judged_sigma(regime_aware=aware))
    assert not report.sigma.is_value and not report.sigma.is_bound, "premise"
    with capture_logs() as logs:
        o = ob.sigma_observation(report)
    assert o == ob.unmeasured("U", "incoherent", regime_aware=aware)
    assert (o.kind, o.reported, o.admitted, o.classified) == (None, None, False, False)
    assert not o.counts_as_measured
    # It took the branch, not the crash path that also returns an unmeasured row.
    assert not [e for e in logs if e["event"] == "sigma_observation_unreadable"], logs
    # Today's bad-data U, value and bound, park identically.
    for today in (U_VALUE, U_LEGACY_BOUND):
        old = ob.sigma_observation(_unstamped_report(
            **{**today, "regime_reason": "incoherent", "regime_aware": aware}))
        assert (old.admitted, old.classified, old.counts_as_measured) == (
            o.admitted, o.classified, o.counts_as_measured), today
    # POSITIVE CONTROL: the same stand-in stating a value is a value — the unmeasured
    # result above comes from the mode, not from a malformed stand-in.
    told = ob.sigma_observation(_unstamped_report(
        **_not_judged_sigma(mode="value", regime_aware=aware)))
    assert told.kind == ob.VALUE


# ── Calibration on the well record (``mock_store_and_well_calibration_spec.md`` §5) ──


def _calibrated(state="applied", hash_="hw:abc", reason="", **sigma) -> SpectrumReport:
    """A report stating the calibration it was analysed under, as ``analyze_spectrum``
    stamps it; a route-A value unless *sigma* says otherwise."""
    return dataclasses.replace(_report(**(sigma or A_VALUE)), calibration_state=state,
                               calibration_hash=hash_, calibration_stale_reason=reason)


class _CalibrationRaises:
    """A report whose calibration part cannot be read; every other part reads through."""

    def __init__(self, report) -> None:
        self._report = report

    def __getattr__(self, name):
        if name.startswith("calibration"):
            raise RuntimeError(name)
        return getattr(self._report, name)


def test_sigma_observation_calibration_attached_from_report():
    report = _calibrated("stale", "hw:1", "hardware hash moved")
    o = ob.sigma_observation(report)
    assert o.calibration == (("calibration_state", "stale"), ("calibration_hash", "hw:1"),
                             ("calibration_stale_reason", "hardware hash moved"))
    assert dict(o.calibration) == ob.calibration_identity(report)   # one reading
    hash(o)                                                          # stays hashable
    # A kind-None return carries it too: nothing stated is still a read report.
    nothing = ob.sigma_observation(_calibrated("none", "", mode="unavailable"))
    assert nothing.kind is None
    assert dict(nothing.calibration)["calibration_state"] == "none"


def test_sigma_observation_unreadable_calibration_is_none():
    """*Not read* is ``None`` — never the all-null dict that ``calibration_identity``
    turns a read failure into, which would spell *read, no state* instead."""
    from structlog.testing import capture_logs

    broken = _CalibrationRaises(_calibrated())
    with capture_logs() as logs:
        o = ob.sigma_observation(broken)
    assert o.calibration is None
    assert (o.kind, o.admitted) == ("value", True)                   # the value stands
    assert any(e["event"] == "bound_provenance_unreadable"
               and e["part"] == "calibration_state" for e in logs)
    assert ob.calibration_identity(broken) == dict.fromkeys(
        ob.CALIBRATION_IDENTITY_FIELDS)                              # why not that reader


def test_sigma_observation_hand_built_report_dict_of_nulls():
    """A report read that states no calibration: a record of three nulls, not ``None``."""
    o = ob.sigma_observation(_report(**A_VALUE))
    assert o.calibration is not None
    assert dict(o.calibration) == dict.fromkeys(ob.CALIBRATION_IDENTITY_FIELDS)


def test_sigma_observation_calibration_not_compared():
    applied = ob.sigma_observation(_calibrated("applied", "hw:1"))
    none = ob.sigma_observation(_calibrated("none", ""))
    assert applied.calibration != none.calibration                   # premise
    assert applied == none and hash(applied) == hash(none)


def test_merge_calibrations_agree_returns_single():
    a, b = (ob.sigma_observation(_calibrated("applied", "hw:1")) for _ in range(2))
    merged = ob.merge_calibrations([a, b])
    assert merged == a.calibration                                   # reads like one well
    assert ob.calibration_json(merged) == dict(a.calibration)


def test_merge_calibrations_disagree_returns_members():
    """One entry per member in step order, an unread member as ``None``, and a log line;
    a float member (no record) is unread too."""
    from structlog.testing import capture_logs

    applied = ob.sigma_observation(_calibrated("applied", "hw:1"))
    uncommissioned = ob.sigma_observation(_calibrated("none", ""))
    with capture_logs() as logs:
        merged = ob.merge_calibrations([applied, uncommissioned, 2e-5])
    assert merged == (applied.calibration, uncommissioned.calibration, None)
    assert ob.calibration_json(merged) == [dict(applied.calibration),
                                           dict(uncommissioned.calibration), None]
    assert [e["event"] for e in logs] == ["objective_replicate_calibration_mixed"]
    # Agreeing members beside an unread one still disagree: "which?" has two answers.
    assert ob.merge_calibrations([applied, applied, 2e-5]) == (
        applied.calibration, applied.calibration, None)


def test_merge_calibrations_all_unread_returns_none():
    unread = ob.unmeasured("A", regime_aware=True)
    assert unread.calibration is None
    assert ob.merge_calibrations([unread, 2e-5]) is None
    assert ob.calibration_json(None) is None


def _with_calibration(record):
    return dataclasses.replace(ob.sigma_observation(_calibrated()), calibration=record)


def test_merge_calibrations_unhashable_record_compares_by_equality():
    """A hand-built record holding a list cannot be hashed; agreement is equality."""
    record = (("calibration_state", "applied"), ("calibration_hash", ["hw", 1]),
              ("calibration_stale_reason", ""))
    twin = (("calibration_state", "applied"), ("calibration_hash", ["hw", 1]),
            ("calibration_stale_reason", ""))
    other = (("calibration_state", "applied"), ("calibration_hash", ["hw", 2]),
             ("calibration_stale_reason", ""))
    assert ob.merge_calibrations([_with_calibration(record),
                                  _with_calibration(twin)]) == record
    assert ob.merge_calibrations([_with_calibration(record),
                                  _with_calibration(other)]) == (record, other)


def test_calibration_json_mapping_returns_dict():
    """What ``calibration_identity`` returns is already the stored shape: a copy of it."""
    identity = ob.calibration_identity(_calibrated("stale", "hw:1", "moved"))
    out = ob.calibration_json(identity)
    assert out == identity and out is not identity


def test_calibration_json_record_returns_dict():
    record = ob.sigma_observation(_calibrated("applied", "hw:1")).calibration
    assert ob.calibration_json(record) == dict(record)


@pytest.mark.parametrize("container", [tuple, list])
def test_calibration_json_members_returns_list_per_member(container):
    """A disagreeing merge, as tuple or list: one entry per member, each converted once."""
    record = ob.sigma_observation(_calibrated("applied", "hw:1")).calibration
    identity = ob.calibration_identity(_calibrated("none", ""))
    assert ob.calibration_json(container([record, None, identity])) == [
        dict(record), None, identity]


@pytest.mark.parametrize("value", ["applied", 7, 2.5e-5, object()],
                         ids=["str", "int", "float", "object"])
def test_calibration_json_unrecognised_shape_returns_none_and_logs(value):
    """Never a recursion, never an exception: an unreadable calibration is *not read*
    (``None``) after a warning, so the well's ``observation_json`` keeps everything else."""
    from structlog.testing import capture_logs

    with capture_logs() as logs:
        assert ob.calibration_json(value) is None
    assert [e["event"] for e in logs] == ["calibration_json_unrecognised"]


def test_calibration_json_unrecognised_member_is_none_in_list():
    record = ob.sigma_observation(_calibrated("applied", "hw:1")).calibration
    assert ob.calibration_json((record, "applied")) == [dict(record), None]


def test_replicate_mean_is_told_value_with_merged_calibration():
    """The replicate mean as a value observation: the caller's number untouched, the
    members' shared label, and their merged calibration."""
    a = ob.sigma_observation(_calibrated("applied", "hw:1"))
    b = dataclasses.replace(a, reported=4e-4)
    mean = float((a.reported + b.reported) / 2)
    o = ob.replicate_mean([a, b], mean)
    assert (o.kind, o.basis, o.admitted, o.regime) == (
        ob.VALUE, ob.REPLICATE_MEAN, True, "A")
    assert o.reported is mean and o.calibration == a.calibration
    assert o.unrouted is None and o.provenance is None
    assert ob.REPLICATE_MEAN == "replicate_mean"
