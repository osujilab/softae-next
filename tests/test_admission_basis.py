"""Value admission by basis, in both flag states (``trust_wave_spec.md`` §2 item 9, §3 item 10).

Operator rulings 2026-11-17:

* **Q2** — a value on the ``sum`` basis (``R_series + R_bulk``: the split was degenerate, so
  the series element is inside the resistance) is **withheld**: recorded, never told, never
  demoted to a lower bound. Implemented as an allowlist of tellable bases, so an unknown
  token is withheld too (``observation.VALUE_ADMITTED_BASES``).
* **Q3 option B** — withholding (B, both U families, and the basis rule) no longer depends on
  ``[eis] regime_aware``; the flag rolls back only the routes and bound admission.

A withheld value is a measured, untold read (no park) whenever its label classifies, and
says why in ``SigmaObservation.withheld``. The real-data half reads rung 3c well 21 in place
(read-only) and skips where it is absent.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from softae.analysis.eis import observation as ob
from softae.analysis.eis.engine_support import BASIS_SUM_UNQUALIFIED
from softae.analysis.eis.report import (
    REGIME_A_FIT_RB,
    REGIME_B_ARC_LOWER,
    REGIME_B_FILM_ARC,
    REGIME_B_NO_ARC,
    SigmaReport,
    SpectrumReport,
)
from softae.analysis.eis.regime_route import RegimeSettings
from softae.core import autonomous_wiring as aw

FLAG_OFF = RegimeSettings(enabled=False, regime_b=False)
B_OFF = RegimeSettings(enabled=True, regime_b=False)
ON = RegimeSettings(enabled=True, regime_b=True)

#: Rung 3c well 19's told-at-HEAD shape (``trust_wave_spec.md`` §2): regime C, a value on
#: the sum basis.
C_SUM = dict(mode="value", value=1.86e-4, R_reported_ohm=3.4e5, R_basis="sum",
             regime="C", regime_reason="no_plateau")


def _report(*, aware: bool = True, ok: bool = True, **sigma) -> SpectrumReport:
    quality = None if ok else SimpleNamespace(ok=False)
    return SpectrumReport(engine="gated", quality=quality,
                          sigma=SigmaReport(**{**sigma, "regime_aware": aware}))


# ── The rule on constructed reports ─────────────────────────────────────────────────


@pytest.mark.parametrize("aware", [True, False], ids=["flag_on", "flag_off"])
@pytest.mark.parametrize("basis", ["sum", BASIS_SUM_UNQUALIFIED])
def test_sigma_observation_c_value_sum_basis_recorded_not_admitted(aware, basis):
    """Q2: recorded as stated, never told; classified, so measured (no park) — in both
    flag states (Q3 B). The flag-off case is the rule's positive control against the
    pre-ruling ``not aware or ...`` short-circuit."""
    o = ob.sigma_observation(_report(aware=aware, **{**C_SUM, "R_basis": basis}))
    assert (o.kind, o.reported, o.basis, o.regime) == (ob.VALUE, 1.86e-4, basis, "C")
    assert not o.admitted and o.withheld == ob.WITHHELD_BASIS
    assert o.classified and o.counts_as_measured


@pytest.mark.parametrize("aware", [True, False], ids=["flag_on", "flag_off"])
def test_sigma_observation_c_value_split_bulk_admitted(aware):
    """Positive control: the same C value on the split basis is told, nothing withheld."""
    o = ob.sigma_observation(_report(aware=aware, **{**C_SUM, "R_basis": "split_bulk"}))
    assert o.kind == ob.VALUE and o.admitted and o.withheld == ""
    assert o.counts_as_measured


@pytest.mark.parametrize("regime", ["A", "C", ""])
def test_sigma_observation_value_unknown_basis_not_admitted(regime):
    """An allowlist: a token nobody filed is withheld (fail safe). ``""`` (no classifier)
    is unclassified, so that read counts toward a park."""
    o = ob.sigma_observation(_report(**{**C_SUM, "regime": regime,
                                        "R_basis": "a_basis_nobody_filed"}))
    assert not o.admitted and o.withheld == ob.WITHHELD_BASIS
    assert o.counts_as_measured is (regime != "")


def test_value_admitted_bases_allowlist_is_exactly_the_series_free_bases():
    assert ob.VALUE_ADMITTED_BASES == ("split_bulk", REGIME_A_FIT_RB, REGIME_B_FILM_ARC)
    assert "sum" not in ob.VALUE_ADMITTED_BASES
    assert BASIS_SUM_UNQUALIFIED not in ob.VALUE_ADMITTED_BASES


def test_sigma_observation_withheld_reason_first_match_regime_basis_gates():
    """The token names the first rule that refused the value; ``""`` only when told."""
    def withheld(ok=True, **over):
        return ob.sigma_observation(_report(ok=ok, **{**C_SUM, **over})).withheld

    assert withheld(regime="B") == ob.WITHHELD_REGIME             # B on sum: regime first
    assert withheld() == ob.WITHHELD_BASIS
    assert withheld(ok=False, R_basis="split_bulk") == ob.WITHHELD_GATES
    assert withheld(R_basis="split_bulk") == ""
    assert set(ob.WITHHELD_REASONS) == {ob.WITHHELD_REGIME, ob.WITHHELD_BASIS,
                                        ob.WITHHELD_GATES}


def test_sigma_observation_bounds_carry_no_withheld_token():
    bound = ob.sigma_observation(_report(mode="bound", upper_bound=3e-7,
                                         upper_bound_basis="loss_at_numerator",
                                         R_basis="sum", regime="C"))
    assert bound.kind == ob.UPPER_BOUND and bound.withheld == ""


@pytest.mark.parametrize("aware", [True, False], ids=["flag_on", "flag_off"])
def test_sigma_observation_bad_data_u_value_withheld_unclassified_counts_to_park(aware):
    """Q3 B: flag off no longer tells a bad-data U value (the user guide's promise)."""
    o = ob.sigma_observation(_report(aware=aware, **{**C_SUM, "regime": "U",
                                                     "regime_reason": "phase_incoherent",
                                                     "R_basis": "split_bulk"}))
    assert not o.admitted and o.withheld == ob.WITHHELD_REGIME
    assert not o.classified and not o.counts_as_measured


def test_sigma_observation_flag_off_bound_still_unclassified_unadmitted():
    """What the flag still rolls back: a bound is neither admitted nor classified."""
    o = ob.sigma_observation(_report(aware=False, mode="bound", upper_bound=3e-7,
                                     upper_bound_basis="loss_at_numerator", regime="C"))
    assert o.kind == ob.UPPER_BOUND and not o.admitted and not o.classified


# ── regime_b armed: the film-arc value still tells; bounds unchanged ────────────────


B_FILM_VALUE = dict(mode="value", value=4.9e-5, R_reported_ohm=1.26e6,
                    R_basis=REGIME_B_FILM_ARC, regime="B", regime_reason="valley_then_rise",
                    regime_active=True)


def test_sigma_observation_regime_b_film_arc_value_admitted_bounds_unchanged():
    told = ob.sigma_observation(_report(**B_FILM_VALUE))
    assert told.admitted and told.withheld == "" and told.basis == REGIME_B_FILM_ARC
    lower = ob.sigma_observation(_report(
        mode="unavailable", R_basis=REGIME_B_ARC_LOWER, regime="B", regime_active=True,
        regime_sigma_lower=1.7e-4, regime_R_foot_ohm=3.7e5))
    assert lower.kind == ob.LOWER_BOUND and lower.admitted
    upper = ob.sigma_observation(_report(
        mode="bound", upper_bound=2e-7, upper_bound_basis=REGIME_B_NO_ARC,
        R_basis=REGIME_B_NO_ARC, regime="B", regime_active=True))
    assert upper.kind == ob.UPPER_BOUND and not upper.admitted


# ── The unrouted record reads under today's rules ───────────────────────────────────


def test_unrouted_record_admitted_reflects_basis_rule():
    """Route A displaced today's A-labelled sum value: the record says it would not be
    told now, while the routed value is."""
    today = SigmaReport(mode="value", value=5e-4, R_reported_ohm=1e5, R_basis="sum",
                        regime="A", regime_aware=True)
    routed = _report(mode="value", value=6e-4, R_reported_ohm=8e4, R_basis=REGIME_A_FIT_RB,
                     regime="A", regime_reason="arc_then_cpe", regime_active=True,
                     unrouted=today)
    o = ob.sigma_observation(routed)
    assert o.admitted and o.withheld == ""
    record = dict(o.unrouted)
    assert (record["R_basis"], record["kind"], record["admitted"]) == ("sum", ob.VALUE, False)


# ── The wiring: what the loop sees ──────────────────────────────────────────────────


@pytest.mark.parametrize("aware", [True, False], ids=["flag_on", "flag_off"])
def test_sigma_from_eis_raw_c_sum_value_returns_measured_observation_not_float(
        monkeypatch, aware):
    """Same path as the B/U withholding: an untold observation the loop records and does
    not tell, never a float."""
    report = _report(aware=aware, **C_SUM)
    monkeypatch.setattr(aw, "_spectrum_report_from_raw", lambda *a, **k: report)
    out = aw._sigma_from_eis_raw(object(), channel=21, thickness_um=160.4)
    assert isinstance(out, ob.SigmaObservation)
    assert out.kind == ob.VALUE and not out.admitted and out.counts_as_measured
    assert out.withheld == ob.WITHHELD_BASIS and aw._told_sigma(out) is None


@pytest.mark.parametrize("aware", [True, False], ids=["flag_on", "flag_off"])
def test_eis_impedance_objective_two_withheld_replicates_merge_measured(monkeypatch, aware):
    """Two withheld C-sum replicates: one classified, kind-less trial observation — still
    measured with the flag off, which ``unmeasured(regime_aware=False)`` alone would lose."""
    obs = ob.sigma_observation(_report(aware=aware, **C_SUM))
    monkeypatch.setattr(aw, "_scalar_from_eis_raw", lambda raw, **_k: obs)
    steps = {"m1": object(), "m2": object()}
    tags = {"m1": {"channel": "1"}, "m2": {"channel": "2"}}
    out = aw.eis_impedance_objective(steps, {}, kind="sigma", step_tags=tags)
    assert out.kind is None and out.basis == "replicates_not_combined"
    assert out.classified and out.counts_as_measured


# ── §3.2: real data reaches the rule ────────────────────────────────────────────────

#: Rung 3c well 21, measurement 4526: HEAD told 7.54e-5 S/cm on the sum basis
#: (``trust_wave_spec.md`` §2). Read in place, read-only; skips where it is absent.
RUNG3C_WELL21 = Path(r"C:\Users\Osuji\softae_data\runs\20261002T053100Z_rung3c_paa_bench"
                     r"\eis\settle_eis_ch21_r6_ch21.txt")


@pytest.mark.parametrize("flags", [FLAG_OFF, B_OFF, ON], ids=["off", "b_off", "b_on"])
def test_sigma_observation_engine_rung3c_well21_c_sum_value_withheld(flags):
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.geometry import cell_constant_for_sample
    from softae.analysis.eis_data import EISResult

    if not RUNG3C_WELL21.exists():
        pytest.skip(f"real spectrum absent: {RUNG3C_WELL21}")
    report = analyze_spectrum(EISResult.load(RUNG3C_WELL21),
                              cell=cell_constant_for_sample(predicted_um=160.4),
                              regime=flags, cell_capacitance=3.08e-10)
    s = report.sigma
    assert (s.regime, s.mode, s.R_basis) == ("C", "value", "sum")   # the branch is reached
    assert s.value == pytest.approx(7.54e-5, rel=0.02)
    o = ob.sigma_observation(report)
    assert o.kind == ob.VALUE and not o.admitted and o.withheld == ob.WITHHELD_BASIS
    assert o.counts_as_measured
