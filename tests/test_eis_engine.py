"""The engine entry point (E0) — two engines, one return shape, legacy unchanged.

The hard constraint on this whole overhaul was that the existing EIS path stays intact
and stays the default until the gated path is observed on the bench. The *default* half
of that ended with ``744e034`` (2026-09-14), which flipped ``[eis] engine`` to ``gated``.
The *unchanged* half still holds: ``engine="legacy"`` must go on doing bit-for-bit what
the rig always did, and these tests are that constraint made mechanical rather than
asserted in a comment.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from softae.analysis.circuit_fitting import fit_circuit
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.envelope import InstrumentEnvelope
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.policy import reduce_gates
from softae.analysis.eis.regime_route import RegimeSettings
from softae.analysis.eis.report import SigmaReport, SpectrumReport
from softae.analysis.eis.settings import EISSettings, GateSettings, eis_settings
from softae.analysis.quality import Verdict
from tests.eis_synthetic import (
    as_eis_result,
    pure_series_rc,
    reference_spectrum,
    stuck_instrument,
)

CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")


#: Today's route, pinned. ``reference_spectrum`` classifies regime A, and with
#: ``[eis] regime_aware`` armed in the repo config (2026-10-01) the A route replaces
#: today's report and bypasses refusal (a) by design. Tests whose subject is today's
#: route — the refusals, the blind-envelope bound, the failed-fit label — say so here
#: instead of inheriting whatever the config says.
TODAY_ROUTE = RegimeSettings(enabled=False)


def _gated(enabled: bool = True) -> EISSettings:
    return EISSettings(engine="gated", gates=GateSettings(enabled=enabled))


class TestEngineSelection:
    def test_an_unconfigured_rig_selects_the_engine_whose_failure_mode_is_better_understood(self):
        """The shipped default is ``gated``, and this assertion pins what a fresh
        checkout actually gets.

        The flip landed in ``744e034`` on 2026-09-14, discharging the operator's
        2026-09-09 ruling: observe the gated engine on real runs rather than keep
        predicting it.

        **The assertion moves when ``softae_config.toml`` moves, in the same commit.**
        That rule has now been broken in BOTH directions, and this edit is the second
        break being repaired. ``3cece23`` landed this assertion on ``gated`` while the
        config half stayed on ``legacy``, so a fresh checkout of that commit failed
        here; ``744e034`` did the mirror image — the config moved and the pin stayed —
        so tier 3 has been red here since. The coupling is a VALUE, not a symbol: no
        name crosses between the two files, ``eis_settings`` exists on both sides
        either way, and that is exactly why a pre-commit symbol check cannot see it.

        Tier 3 under ``gated``: Run 4 (2026-09-14) 14 failed / 6758 passed in 2:55:55,
        against 32:41 for the same suite on legacy; Run 5, after the fit-once change
        (``05f42c1``), 12 failed / 6767 passed in 45:45, which paid most of that cost
        back. The 12 are fixture-debt pins — synthetic fixtures the gated pipeline
        *correctly* refuses, this assertion among them — routed in
        ``docs/SubAgent docs/TASKS.md`` T11.13.

        The evidence that put the default at ``legacy`` on 2026-08-25 (the ``[a98]``
        revert) is not retracted by the ruling, and is worth keeping in front of
        whoever reads this next: measured against a numpy-only physics anchor (Kása
        circle right-intercept plus low-f Re(Y) plateau, no project analysis code) on
        all ten real probe-3ch-v3 spectra with ``engine`` passed explicitly, legacy was
        closer on 6/10 — median error 5.54× low vs 8.75×, worst case 17.9× vs 224.3× —
        the decisive pair being ch32_002/ch32_003, whose arc sits below the sweep floor,
        where legacy lands 4.06×/4.83× low and gated 224.3×/182.7× ([a97] §1-§2). The
        ruling does not settle the accuracy question above, and ``fit_results.engine``
        records which engine wrote each row, so the comparison stays available and the
        flip stays reversible now that it has landed.

        **The two flags are separate and the second one is the one that refuses.**
        ``[eis.gates] enabled`` stays ``False``, so no spectrum is rejected: a would-be
        REJECT is logged as ``eis_gate_would_reject`` and downgraded to SUSPECT
        (``policy.reduce_gates``), and ``analyze_spectrum``'s R18 early return is behind
        the same flag.

        **"Observing only" does not mean "changing nothing", and the old wording here
        said it did.** ``run_gates`` applies every ``block_point`` mask regardless of
        ``enabled`` — only the REJECT short-circuit reads it — so under this pairing
        points ARE dropped before the fit and R1/σ move accordingly. Measured on 515
        stored spectra across 170 runs before the flip: 66.2 % lose at least one point,
        16.8 % of all points go, and R1 is unchanged on 1. That is the whole reason the
        flip was worth observing rather than assuming.
        """
        assert eis_settings().engine == "gated"
        assert eis_settings().gates.enabled is False

    def test_an_unknown_engine_name_falls_back_to_legacy_rather_than_raising(self):
        # A typo in a config file must not stop a campaign that would otherwise have
        # run exactly as it always has.
        assert eis_settings({"engine": "gatd"}).engine == "legacy"

    def test_both_engines_return_the_same_shape_so_consumers_never_branch_on_engine(self):
        eis = as_eis_result(*reference_spectrum())
        legacy = analyze_spectrum(eis, cell=CELL, engine="legacy")
        gated = analyze_spectrum(eis, cell=CELL, settings=_gated())
        assert isinstance(legacy, SpectrumReport) and isinstance(gated, SpectrumReport)
        assert isinstance(legacy.sigma, SigmaReport)
        assert isinstance(gated.sigma, SigmaReport)


class TestLegacyEngineIsUntouched:
    def test_the_legacy_engine_runs_no_gates_at_all(self):
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, engine="legacy")
        assert report.gate_log == ()
        assert report.mask is None
        assert report.gate_summary() == "—"

    def test_the_legacy_engine_reports_sigma_from_r1_exactly_as_before(self):
        eis = as_eis_result(*reference_spectrum())
        report = analyze_spectrum(eis, cell=CELL, engine="legacy")
        if report.fit.success:
            assert report.sigma.value == pytest.approx(CELL.sigma(report.fit.R1))
            assert report.sigma.R_basis == "split_bulk"

    def test_the_legacy_engine_does_not_reject_a_spectrum_the_gates_would_refuse(self):
        # A series-RC spectrum contains no conductivity, but the legacy path has
        # always fitted it and must keep doing so until the cutover is deliberate.
        eis = as_eis_result(*pure_series_rc())
        report = analyze_spectrum(eis, cell=CELL, engine="legacy")
        assert report.engine == "legacy"
        assert report.gate_log == ()


# ── A fit that railed on its own bound ───────────────────────────────────────

class TestRailedFitsAreNotMeasurements:
    """335 of 1440 fits in run ``20260811T023757Z_equilibration_characterization``
    (23.3 %) came to rest on the ``simpleSalt`` R₁ floor of 100 Ω and stored
    σ = 0.5 S/cm — roughly seawater, from a dry polymer film — with ``success = 1``.
    A series-RC spectrum reproduces it exactly: the optimiser is asked for a bulk
    arc that is not there, and reports where the wall was."""

    def test_engine_railed_fit_does_not_report_success(self):
        report = analyze_spectrum(as_eis_result(*pure_series_rc()),
                                  cell=CELL, engine="legacy")
        assert report.fit.success is False
        assert "railed" in report.fit.error_msg
        # The bound and its value are named on the row, so a railed fit is
        # distinguishable from one that failed to converge without re-deriving it.
        assert "100" in report.fit.error_msg

    def test_engine_railed_fit_yields_no_sigma(self):
        report = analyze_spectrum(as_eis_result(*pure_series_rc()),
                                  cell=CELL, engine="legacy")
        assert report.sigma.mode == "unavailable"
        assert report.sigma.value != report.sigma.value       # NaN, not 0.5 S/cm
        # σ follows from R₁ everywhere it is computed, including inside
        # `record_fit`, which cannot see the demotion — so R₁ has to carry it.
        assert report.fit.R1 != report.fit.R1

    def test_engine_railed_fit_keeps_the_railed_value_as_a_diagnostic(self):
        # Demoted, not erased: the parameter vector still says *where* it railed,
        # and that is what `parameters_json` stores.
        report = analyze_spectrum(as_eis_result(*pure_series_rc()),
                                  cell=CELL, engine="legacy")
        assert report.fit.parameters[3] == pytest.approx(100.0, rel=1e-3)
        assert any("rests on" in issue for issue in report.quality.issues)

    def test_engine_converged_fit_is_unaffected(self):
        # The regression pin: 1381 of those 1440 fits were fine and must report
        # exactly what they reported before.
        eis = as_eis_result(*reference_spectrum())
        report = analyze_spectrum(eis, cell=CELL, engine="legacy")
        raw = fit_circuit(eis, "simpleSalt")

        assert report.fit.success is True
        assert report.fit.error_msg == ""
        assert report.fit.R1 == pytest.approx(raw.R1)
        assert report.fit.R0 == pytest.approx(raw.R0)
        assert report.sigma.mode == "value"
        assert report.sigma.value == pytest.approx(CELL.sigma(raw.R1))

    def test_record_fit_railed_fit_stores_no_conductivity(self, tmp_path):
        # End to end through the surface the campaign actually reads. `record_fit`
        # derives σ from `fit_result.R1` and knows nothing about railing, so this
        # is the assertion that the demotion reaches the database at all.
        from softae.core.data_store import DataStore

        store = DataStore(tmp_path / "project")
        try:
            run_id = store.start_run("railed")
            eis = as_eis_result(*pure_series_rc())
            measurement_id = store.record_measurement(run_id, eis)
            fit = analyze_spectrum(eis, cell=CELL, engine="legacy").fit
            fit_id = store.record_fit(measurement_id, fit,
                                      L_cm=0.2, t_cm=0.015, w_cm=0.2)
            row = dict(store._conn.execute(
                "SELECT success, sigma_S_per_cm, R1, error_msg FROM fit_results "
                "WHERE fit_id = ?", (fit_id,)).fetchone())
        finally:
            store.close()

        assert row["success"] == 0
        assert row["sigma_S_per_cm"] is None, "0.5 S/cm from a dry film"
        assert row["R1"] is None
        assert "railed" in row["error_msg"]


class TestRailedDetectionReadsTheModelsBounds:
    """The bound is never a literal here. It is read from the registry that fitted
    the spectrum, so editing the registry moves what counts as railed."""

    @staticmethod
    def _fit(r1: float):
        return SimpleNamespace(model_name="simpleSalt", R1=r1, covariance=None)

    def test_railed_measurand_follows_the_registry_bound(self, monkeypatch):
        from softae.analysis.circuit_fitting import CIRCUIT_MODELS
        from softae.analysis.eis.models import railed_measurand

        assert railed_measurand(self._fit(100.0))
        assert not railed_measurand(self._fit(5.0e4))

        # Drop the model's own R₁ floor to 1 Ω and 100 Ω stops being a rail — it
        # is two decades clear of the constraint and therefore set by the data.
        # Nothing in the detector had to be edited to follow it.
        lower, upper = CIRCUIT_MODELS["simpleSalt"]["bounds"]
        moved = list(lower)
        moved[CIRCUIT_MODELS["simpleSalt"]["z_indices"][1]] = 1.0
        monkeypatch.setitem(CIRCUIT_MODELS["simpleSalt"], "bounds", (moved, upper))

        assert not railed_measurand(self._fit(100.0))
        assert railed_measurand(self._fit(1.0))

    def test_railed_measurand_unbounded_model_can_never_rail(self):
        from softae.analysis.eis.models import railed_measurand

        # `flexSalt` declares no bounds, so no fit of it rests on one. Reporting a
        # rail there would be inventing a constraint the optimiser never had.
        assert not railed_measurand(
            SimpleNamespace(model_name="flexSalt", R1=100.0, covariance=None))


#: Fit metrics comfortably inside the shipped limits and outside the ones the tests
#: below set. Pinning them is what makes a threshold test turn on the threshold rather
#: than on the optimiser's last digits.
PINNED_METRICS = {"r_squared": 0.97, "residual_rms_pct": 5.0}


@pytest.fixture()
def pinned_fit_quality(monkeypatch):
    """A real fit, with a known ``quality`` dict.

    Both fitters are wrapped because the two engines use different ones — legacy fits
    through ``circuit_fitting.fit_circuit``, gated through ``fitter.fit_spectrum`` with
    ``fit_circuit`` as its fallback — and a pin that covered only one would silently
    stop pinning the moment the other ran.
    """
    from softae.analysis import circuit_fitting
    from softae.analysis.eis import fitter

    def wrap(real):
        def fit_with_pinned_quality(eis_result, model_name="simpleSalt", **kw):
            fit = real(eis_result, model_name, **kw)
            fit.quality = dict(PINNED_METRICS)
            return fit

        return fit_with_pinned_quality

    monkeypatch.setattr(circuit_fitting, "fit_circuit", wrap(circuit_fitting.fit_circuit))
    monkeypatch.setattr(fitter, "fit_spectrum", wrap(fitter.fit_spectrum))


def _quality_overlay(monkeypatch, **keys):
    """Replace ``[quality]`` at the loader, leaving every other section alone.

    The loader is the one parse point ``quality_config`` reads, so patching here
    exercises the real resolution; patching ``grade_fit``'s caller would test the test.
    Every *other* section is carried through from the real file because the gated
    engine also reads ``[eis.instrument]``, ``[eis.pregate]`` and ``[eis.fixture]`` —
    handing it a bare dict would move the gates as well as the thresholds, and the
    comparison would no longer isolate what it claims to.
    """
    from softae.config import loader

    overlaid = dict(loader.load())
    overlaid["quality"] = keys
    monkeypatch.setattr(loader, "load", lambda *a, **k: overlaid)


def _shipped_equals_defaults():
    """The premise the whole no-op property rests on, checked rather than assumed."""
    from softae.analysis.quality import (
        DEFAULT_MAX_RESIDUAL_PCT,
        DEFAULT_MIN_R_SQUARED,
        quality_config,
    )

    cfg = quality_config()
    return (cfg["min_r_squared"] == DEFAULT_MIN_R_SQUARED
            and cfg["max_residual_pct"] == DEFAULT_MAX_RESIDUAL_PCT)


class TestLegacyEngineHonoursTheQualityConfig:
    """``[quality] min_r_squared`` and ``max_residual_pct`` must reach this path.

    They did not. ``_legacy_report`` called ``grade_fit`` with neither threshold, so
    it graded against the module defaults — and the shipped config repeats those
    defaults exactly (0.95 / 15.0), so nothing ever looked wrong. An operator editing
    the file simply saw no effect, on the engine that ran every rig fit until ``744e034``
    moved the default to ``gated`` (2026-09-14) and that ``engine = "legacy"`` still selects.
    """

    @staticmethod
    def _verdict():
        return analyze_spectrum(as_eis_result(*reference_spectrum()),
                                cell=CELL, engine="legacy").quality.verdict

    def test_legacy_engine_configured_min_r_squared_flips_accept_to_reject(
            self, monkeypatch, pinned_fit_quality):
        assert self._verdict() is Verdict.ACCEPT
        _quality_overlay(monkeypatch, min_r_squared=0.99)
        assert self._verdict() is Verdict.REJECT

    def test_legacy_engine_configured_max_residual_pct_flips_accept_to_reject(
            self, monkeypatch, pinned_fit_quality):
        assert self._verdict() is Verdict.ACCEPT
        _quality_overlay(monkeypatch, max_residual_pct=2.0)
        assert self._verdict() is Verdict.REJECT

    def test_legacy_engine_a_loosened_threshold_admits_what_the_default_refuses(
            self, monkeypatch, pinned_fit_quality):
        # The other direction, because a threshold that could only ever tighten would
        # be indistinguishable from a hard-coded floor plus an extra rejection rule.
        _quality_overlay(monkeypatch, min_r_squared=0.99)
        assert self._verdict() is Verdict.REJECT
        _quality_overlay(monkeypatch, min_r_squared=0.5, max_residual_pct=99.0)
        assert self._verdict() is Verdict.ACCEPT

    def test_legacy_engine_shipped_config_leaves_every_verdict_where_it_was(
            self, pinned_fit_quality):
        # The no-op property. Routing the thresholds through config is only safe
        # because the file and the defaults agree today; if someone edits
        # softae_config.toml this fails here rather than at the bench.
        from softae.analysis.quality import grade_fit

        assert _shipped_equals_defaults()
        assert self._verdict() is grade_fit(PINNED_METRICS, success=True).verdict

    def test_legacy_engine_unreadable_config_falls_back_to_the_defaults(
            self, monkeypatch, pinned_fit_quality):
        # `quality_config` already swallows a broken load; the point here is that
        # `_legacy_report` did not acquire a second config read that does not.
        from softae.config import loader

        def boom(*a, **k):
            raise OSError("config unreadable")

        monkeypatch.setattr(loader, "load", boom)
        assert self._verdict() is Verdict.ACCEPT


class TestGatedEngineHonoursTheQualityConfig:
    """The same defect, and the same fix, on the other engine.

    ``analyze_spectrum``'s gated branch graded its fit against ``grade_fit``'s defaults
    too, so the two engines could not have disagreed about a configured threshold —
    they were both ignoring it. One grading standard across both is the premise of
    comparing them at all.

    Scope: these tests pin what ``fit_report`` *says*. Who acts on it — the
    ``and gate_cfg.enabled`` conjunction below the call, a third authority flag
    distinct from ``[quality] enabled`` — is an open design question and is not
    asserted here beyond leaving it visible: the gates are enabled in these runs, which
    is the configuration under which a fit-quality rejection reaches the verdict.
    """

    @staticmethod
    def _verdict():
        return analyze_spectrum(as_eis_result(*reference_spectrum()),
                                cell=CELL, settings=_gated()).quality.verdict

    def test_gated_engine_configured_min_r_squared_flips_an_admitted_spectrum_to_reject(
            self, monkeypatch, pinned_fit_quality):
        # Both runs go through the overlay, so the *only* difference between them is
        # the threshold — the gates, envelope and fixture are identical either side.
        _quality_overlay(monkeypatch, min_r_squared=0.95, max_residual_pct=15.0)
        assert self._verdict() is not Verdict.REJECT
        _quality_overlay(monkeypatch, min_r_squared=0.99, max_residual_pct=15.0)
        assert self._verdict() is Verdict.REJECT

    def test_gated_engine_configured_max_residual_pct_flips_an_admitted_spectrum_to_reject(
            self, monkeypatch, pinned_fit_quality):
        _quality_overlay(monkeypatch, min_r_squared=0.95, max_residual_pct=15.0)
        assert self._verdict() is not Verdict.REJECT
        _quality_overlay(monkeypatch, min_r_squared=0.95, max_residual_pct=2.0)
        assert self._verdict() is Verdict.REJECT

    def test_gated_engine_shipped_config_leaves_the_verdict_where_it_was(
            self, monkeypatch, pinned_fit_quality):
        # The no-op property on this engine. The shipped file and the defaults agree,
        # so overlaying the defaults explicitly must reproduce the file's own verdict
        # exactly — which is what the unfixed code did on every spectrum.
        assert _shipped_equals_defaults()
        shipped = self._verdict()
        _quality_overlay(monkeypatch, min_r_squared=0.95, max_residual_pct=15.0)
        assert self._verdict() is shipped
        assert shipped is not Verdict.REJECT

    def test_gated_engine_the_fit_grade_is_not_the_only_authority_over_the_verdict(
            self, monkeypatch, pinned_fit_quality):
        # The boundary of this change, made mechanical. A configured threshold that
        # rejects the fit does NOT reach the verdict while [eis.gates] enabled is
        # false, because a separate flag governs that write. If someone later unifies
        # the three authority flags, this test is where they will notice.
        _quality_overlay(monkeypatch, min_r_squared=0.99)
        observing = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                     cell=CELL, settings=_gated(enabled=False))
        assert observing.quality.verdict is not Verdict.REJECT
        # …and it is not silent about it: the configured limit is named on the report,
        # which is the whole point of observing-only mode.
        assert any("0.990" in issue for issue in observing.quality.issues)


class TestGatedEngine:
    def test_a_clean_spectrum_is_admitted_and_keeps_every_point(self):
        # Advisories are recorded, not refusals: a clean spectrum can trip
        # flag-severity gates (Front-2, e.g. `arc_closure`) and still be admitted
        # with every point kept, so `gate_summary()` is entitled to read "flagged"
        # here — it must never read the bare "pass" that means no advisories fired.
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        blocking = [e for e in report.gate_log
                    if not e["passed"]
                    and e["severity"] in ("block_spectrum", "block_session")]
        assert blocking == [], "a clean spectrum must not trip a blocking gate"
        assert report.mask.all(), "every point must be kept"
        assert report.n_dropped == 0
        summary = report.gate_summary()
        assert summary != "pass", "advisories are present and must not be hidden"
        assert summary.endswith("flagged")

    def test_the_advisories_a_realistic_spectrum_trips_are_the_plateau_and_the_arc(self):
        # Front-2 flags are diagnostics, not admission criteria. The model-free
        # 1/max(Re Y) estimator disagrees with the fit by ~40%, which is the estimator
        # degrading as the plateau is squeezed between the blocking onset and the
        # relaxation corner — the signal §3.7 asks to be flagged, not a bad fit.
        #
        # "the only advisory" was true until `gate_arc_closure` joined FRONT2_GATES
        # (2026-09-10, [p136] §1) and is not any more: this spectrum reads OPEN —
        # −Z″ peaks at the sweep floor with phase −60.05° there, so R1 is
        # extrapolated rather than measured. That second name is NOT a second
        # complaint about the fit. `arc_closure` RECORDS the arc state — whether the
        # band actually contained the arc — which is a property of the sweep, and it
        # would flag identically on a perfect fit of the same frequencies.
        report = analyze_spectrum(
            as_eis_result(*reference_spectrum(noise_pct=1.0, seed=3)),
            cell=CELL, settings=_gated())
        flagged = {e["gate"] for e in report.gate_log
                   if not e["passed"] and e["severity"] == "flag"}
        assert flagged == {"model_free_crosscheck", "arc_closure"}

    def test_a_noise_free_spectrum_trips_the_runs_test_by_construction(self):
        # Worth pinning rather than working around: with no noise, the residuals are
        # pure systematic fit error and therefore structured by definition — a runs
        # test has nothing random to compare against. The gate is behaving correctly;
        # it is the *input* that is unphysical. Real spectra carry noise, which is why
        # the test above uses some.
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        runs = next(e for e in report.gate_log if e["gate"] == "residual_structure")
        assert not runs["passed"]
        assert runs["severity"] == "flag", "must never reject on this alone"

    def test_the_gated_fitter_recovers_the_series_term_the_legacy_one_absorbs(self):
        # The legacy path returns ~2900 Ω for a true 50 Ω series term, for two
        # compounding reasons: curve_fit runs unscaled and stops at iteration zero,
        # and it is unweighted so the low-frequency end dominates. The gated engine
        # fits through fit_with_covariance, which fixes both.
        from softae.analysis.circuit_fitting import fit_circuit
        from tests.eis_synthetic import DEFAULT_R_BULK, DEFAULT_R_SERIES

        eis = as_eis_result(*reference_spectrum())
        legacy = fit_circuit(eis, "simpleSalt")
        gated = analyze_spectrum(eis, cell=CELL, settings=_gated(enabled=False)).fit

        assert gated is not None and gated.success
        assert gated.R0 == pytest.approx(DEFAULT_R_SERIES, rel=1e-2)
        assert gated.R1 == pytest.approx(DEFAULT_R_BULK, rel=1e-2)
        assert abs(gated.R0 - DEFAULT_R_SERIES) < abs(legacy.R0 - DEFAULT_R_SERIES)
        assert gated.covariance is not None

    def test_an_inadmissible_spectrum_is_not_fitted_at_all(self):
        # R18: a failed gate must surface as a labelled rejection, not as a fit with
        # 1000 % residuals that still reports an R1.
        report = analyze_spectrum(as_eis_result(*pure_series_rc()),
                                  cell=CELL, settings=_gated(enabled=True))
        assert report.fit is None
        assert report.quality.verdict is Verdict.REJECT
        assert report.sigma.mode == "unavailable"
        assert report.gate_summary().startswith("REJECTED:")

    def test_observing_only_mode_still_fits_because_it_must_not_change_behaviour(self):
        # gates.enabled = false exists so thresholds can be watched against real runs.
        # A mode that silently stopped fitting would be enforcement in disguise.
        report = analyze_spectrum(as_eis_result(*pure_series_rc()),
                                  cell=CELL, settings=_gated(enabled=False))
        assert report.fit is not None
        assert report.quality.verdict is not Verdict.REJECT
        assert any("observing only" in i for i in report.quality.issues)

    def test_the_gate_log_survives_onto_the_report_for_every_spectrum(self):
        # The subject is the one in the name: the log reaches the report, entry by
        # entry, for every spectrum. Exhaustiveness was never part of that. This line
        # once read `set(entry) == {...}`, and that closed set — incidental to the
        # subject — made an unrelated field added to `as_log_entry` look like a
        # regression here. The entry is an **open record**: these five keys are the
        # contract every reader relies on, and extra keys are not a breakage.
        # If the "no unexpected keys" property is wanted, it deserves its own named
        # test written against `as_log_entry` in analysis/eis/gates.py, where the
        # shape is actually defined — not a rider on this one.
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        assert report.gate_log
        required = {"gate", "severity", "passed", "detail", "n_dropped"}
        for entry in report.gate_log:
            assert required <= set(entry), f"entry missing {required - set(entry)}"

    def test_a_stuck_instrument_is_rejected_before_anything_is_fitted(self):
        report = analyze_spectrum(as_eis_result(*stuck_instrument()),
                                  cell=CELL, settings=_gated())
        assert report.fit is None
        assert "stuck_instrument" in report.gate_summary()

    def test_without_a_thickness_the_resistance_is_reported_but_sigma_is_not(self):
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=None, settings=_gated())
        assert report.sigma.mode == "unavailable"
        assert np.isnan(report.sigma.value)

    def test_a_model_free_cross_check_accompanies_the_fit(self):
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        assert np.isfinite(report.sigma.model_free_R_ohm)


class TestBoundReporting:
    def test_a_spectrum_far_from_the_phase_calibration_reports_provisionally(self):
        # Phase noise is measured (0.149° at 9.9 kΩ, resistive), so a headroom
        # comparison is possible — but a film four decades higher is outside the band
        # where that number was taken, and carrying an instrument constant that far
        # without saying so is how the withdrawn Z_φ ceiling was born.
        f, Z = reference_spectrum()
        report = analyze_spectrum(as_eis_result(f, Z * 1e4), cell=CELL,
                                  settings=_gated(enabled=False))
        assert report.sigma.provisional

    def test_an_unmeasured_phase_noise_yields_a_bound_never_a_value(self):
        from softae.analysis.eis.envelope import InstrumentEnvelope

        blind = InstrumentEnvelope(phase_noise_measured=False,
                                   phase_noise_deg=float("nan"))
        report = analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL,
                                  settings=_gated(enabled=False), envelope=blind,
                                  regime=TODAY_ROUTE)
        assert report.sigma.mode == "bound_unqualified"
        assert report.sigma.provisional
        assert np.isnan(report.sigma.value)
        assert np.isfinite(report.sigma.upper_bound)
        # T11.34: with ε unmeasured the number is ``K/Z_max`` — a genuine ceiling on σ,
        # and the only branch entitled to the word. The basis says so rather than
        # leaving a reader to infer it from the magnitude.
        assert report.sigma.upper_bound_basis == "magnitude_ceiling"

    def test_a_bound_renders_as_a_ceiling_and_says_it_is_provisional(self):
        """T11.34 rewrote this string: the ceiling now names its frequency and the fit.

        A ceiling is proportional to ω, so without the frequency it is not a statement
        anyone can check — which is how ``sigma_upper_bound`` shipped the detection
        floor at ``min(f)`` for as long as it did. The fit-implied σ rides along so the
        two estimators' disagreement is visible rather than arithmetic to be done.
        """
        text = SigmaReport(mode="bound_unqualified", upper_bound=4e-7,
                           upper_bound_f_hz=1033.0, upper_bound_basis="loss_at_numerator",
                           fit_implied_sigma=4.2e-6, provisional=True).as_text()
        assert "≲" in text and "provisional" in text
        assert "@1.03 kHz" in text and "fit implies 4.2e-06" in text
        assert "loss ceiling below the fit" in text

    def test_a_bound_reduces_to_suspect_because_it_is_a_result_but_not_a_value(self):
        report = reduce_gates([], n_surviving=20, min_fit_pts=8, report_mode="bound")
        assert report.verdict is Verdict.SUSPECT
        assert report.ok


class TestHeadroomNumerator:
    """``decide_report_mode``'s numerator: a WINDOWED minimum ``tan δ`` (T11.31).

    Two rules are at work and they are orthogonal.

    *Direction* — median for the instrument, minimum for the sample. A band median
    over-qualifies the sample: every state in the commissioning figure converges on
    ``tan δ ≈ 5`` at 10⁵ Hz, so it is computed exactly where nothing distinguishes
    anything. That has not changed.

    *Robustness* — a **single-point** minimum is not an understatement of the sample's
    margin, it is a noise statistic. At |phase| → 90°, ``Re Z → 0`` sends ``tan δ`` to
    zero whatever the sample is doing; on rung 3a one such reading per spectrum produced
    11 false bounds and flipped ch11 between value and bound fourteen times while R₁
    moved 1 %. So the numerator is the minimum over running **medians** of a 5-wide
    frequency window — still the most pessimistic *region*, no longer the luckiest
    single reading in it.

    This lives on the gated branch only in production, but ``shadow_rehearse`` forces
    ``engine="gated"``, which is the instrument the arming evidence is meant to come from.
    """

    FREQ = np.logspace(0.0, 5.0, 41)
    FLOOR = 0.0026                    # tan(0.149°), the measured resistive floor

    @classmethod
    def _envelope(cls, *, in_band: bool = True) -> SimpleNamespace:
        return SimpleNamespace(phase_noise_measured=True, tand_floor=cls.FLOOR,
                               phase_noise_valid_at=lambda _z: in_band)

    @classmethod
    def _spectrum(cls, tand: np.ndarray, C: float = 1e-10,
                  freq: np.ndarray | None = None) -> np.ndarray:
        """``Z`` with a prescribed ``tan δ`` per point, built in admittance.

        ``arg Z = −atan2(1, tan δ)``, so a point's phase is fixed by its ``tan δ`` — a
        rail-adjacent phase and a vanishing loss tangent are the *same* fact, which is
        why the flag cannot be a filter.
        """
        f = cls.FREQ if freq is None else freq
        return 1.0 / (tand * 2.0 * np.pi * f * C + 1j * 2.0 * np.pi * f * C)

    @classmethod
    def _capture(cls, fn):
        """Run ``fn`` with ``report.logger.info`` collected rather than emitted."""
        from softae.analysis.eis import report as report_module

        emitted: list[tuple[str, dict]] = []
        original = report_module.logger.info
        report_module.logger.info = lambda ev, **kw: emitted.append((ev, kw))
        try:
            return fn(report_module), emitted
        finally:
            report_module.logger.info = original

    def test_decide_report_mode_three_point_dip_is_the_headroom_numerator(self):
        """The numerator is a *region*, so a dip has to be wide enough to own a median.

        Three adjacent points at 0.05 are the majority of a 5-wide window, so 0.05 is
        that window's median and the spectrum's margin. One point at 0.05 is not — that
        is the next test.
        """
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[9:12] = 0.05
        d = decide_report_mode(
            self.FREQ, self._spectrum(tand), envelope=self._envelope(), cell=CELL)
        assert d.headroom == pytest.approx(0.05 / self.FLOOR, rel=1e-6)
        assert d.window == 5
        assert d.n_tand_used == self.FREQ.size

    def test_decide_report_mode_single_low_point_no_longer_bounds(self):
        """The defect, as behaviour — and its own positive control.

        One point at 0.005 among a band converging on ``tan δ = 5``. The single-point
        minimum gives a headroom of 1.9 and calls this resolution-limited; the 5-wide
        windowed minimum gives 1923 and calls it a measured value. The same input with
        ``headroom_window=1`` still bounds, which is what makes the window — and not
        some other change in this function — the thing that moved the verdict.
        """
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[10] = 0.005
        Z = self._spectrum(tand)

        windowed = decide_report_mode(
            self.FREQ, Z, envelope=self._envelope(), cell=CELL)
        assert windowed.mode == "value"
        assert windowed.headroom == pytest.approx(5.0 / self.FLOOR, rel=1e-6)

        single = decide_report_mode(
            self.FREQ, Z, envelope=self._envelope(), cell=CELL, headroom_window=1)
        assert single.mode == "bound"
        assert single.headroom == pytest.approx(0.005 / self.FLOOR, rel=1e-6)
        assert single.window == 1

    def test_decide_report_mode_two_adjacent_low_points_no_longer_bound(self):
        """ch11 r9/r12's shape: *two* consecutive rail-adjacent points, not one.

        A 3-wide median still lands on one of a pair — which is why k=3 leaves 3 of
        rung 3a's 11 false bounds standing and k=5 leaves none. Five is the smallest
        odd width that tolerates the largest cluster the corpus actually produces.
        """
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[10:12] = 0.005
        Z = self._spectrum(tand)

        assert decide_report_mode(self.FREQ, Z, envelope=self._envelope(),
                                  cell=CELL).mode == "value"
        assert decide_report_mode(self.FREQ, Z, envelope=self._envelope(), cell=CELL,
                                  headroom_window=3).mode == "bound"

    def test_decide_report_mode_broad_low_loss_band_still_bounds(self):
        """**Negative control, and it is mandatory** (spec §2e, ``SUBAGENT_RULES`` §3.2).

        Under the windowed minimum all 84 rung-3a spectra report a value, so that corpus
        can show the false bounds are gone and **cannot** show a true one is still
        reachable. Nine consecutive points genuinely under the floor are a measurement
        that is not there, and must still refuse.
        """
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[10:19] = 0.0005                       # 9 adjacent, well under 3 × floor
        d = decide_report_mode(
            self.FREQ, self._spectrum(tand), envelope=self._envelope(), cell=CELL)
        assert d.mode == "bound"
        assert d.headroom == pytest.approx(0.0005 / self.FLOOR, rel=1e-6)
        assert d.headroom < 3.0
        assert float(np.median(tand)) / self.FLOOR > 3.0      # the median would pass

    def test_decide_report_mode_rail_adjacent_numerator_sets_saturated_flag(self):
        """A margin decided next to the phase rail is still reported — and said so.

        The flag describes the **window** that decided the margin, because the window is
        what decided it. Here the window's median is an honest 0.05 and the verdict is a
        value; one of its five points sits at −89.99°, and that is a fact the operator
        could not otherwise recover without re-reading the raw sweep.
        """
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[9:12] = 0.05
        tand[10] = 1.0e-4                          # arg Z = −89.994°
        d, emitted = self._capture(lambda _m: decide_report_mode(
            self.FREQ, self._spectrum(tand), envelope=self._envelope(), cell=CELL))

        assert d.mode == "value"
        assert d.numerator_phase_saturated is True
        assert d.n_saturated_in_window == 1
        assert d.numerator_f_hz == pytest.approx(self.FREQ[11])
        assert d.numerator_phase_deg == pytest.approx(
            -np.degrees(np.arctan2(1.0, 0.05)), rel=1e-6)
        assert d.window_f_lo_hz == pytest.approx(self.FREQ[7])
        assert d.window_f_hi_hz == pytest.approx(self.FREQ[11])
        # Emitted whatever the mode: a value decided at the rail is exactly as worth
        # seeing as a bound, and only one of the two would ever be looked for.
        flagged = [kw for ev, kw in emitted
                   if ev == "eis_headroom_numerator_phase_saturated"]
        assert len(flagged) == 1
        assert flagged[0]["n_saturated_in_window"] == 1

    def test_decide_report_mode_clean_numerator_leaves_saturated_flag_false(self):
        """Negative control for the flag: a lossy spectrum is nowhere near the rail."""
        from softae.analysis.eis.report import decide_report_mode

        d, emitted = self._capture(lambda _m: decide_report_mode(
            self.FREQ, self._spectrum(np.full(self.FREQ.size, 5.0)),
            envelope=self._envelope(), cell=CELL))

        assert d.numerator_phase_saturated is False
        assert d.n_saturated_in_window == 0
        assert not [ev for ev, _ in emitted
                    if ev == "eis_headroom_numerator_phase_saturated"]

    def test_decide_report_mode_short_spectrum_falls_back_to_single_point_window(self):
        """Too few survivors to window, and the fallback is *recorded*, not implied.

        ``window == 1`` is the difference between "the most pessimistic five-point
        region" and "one reading", and reporting the second with the first's name is
        the failure ``SUBAGENT_RULES`` §3.1(a) is about.
        """
        from softae.analysis.eis.report import decide_report_mode

        f = self.FREQ[:2]
        tand = np.array([5.0, 0.01])
        d = decide_report_mode(f, self._spectrum(tand, freq=f),
                               envelope=self._envelope(), cell=CELL)
        assert d.window == 1
        assert d.n_tand_used == 2
        assert d.headroom == pytest.approx(0.01 / self.FLOOR, rel=1e-6)
        assert d.numerator_f_hz == pytest.approx(f[1])

    def test_decide_report_mode_window_is_taken_in_frequency_order(self):
        """The engine *happens* to hand these over in sweep order; the statistic may
        not depend on that, so the triples are sorted explicitly."""
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[9:12] = 0.05
        Z = self._spectrum(tand)
        shuffle = np.random.default_rng(11).permutation(self.FREQ.size)

        ordered = decide_report_mode(
            self.FREQ, Z, envelope=self._envelope(), cell=CELL)
        shuffled = decide_report_mode(
            self.FREQ[shuffle], Z[shuffle], envelope=self._envelope(), cell=CELL)

        assert shuffled.mode == ordered.mode
        assert shuffled.headroom == pytest.approx(ordered.headroom, rel=1e-12)
        assert shuffled.numerator_f_hz == pytest.approx(ordered.numerator_f_hz)
        assert shuffled.window_f_lo_hz == pytest.approx(ordered.window_f_lo_hz)

    def test_decide_report_mode_bound_log_event_carries_window_and_numerator_phase(self):
        """The refusal has to name what refused, or the next rung re-reads 84 netCDFs."""
        from softae.analysis.eis.report import decide_report_mode

        tand = np.full(self.FREQ.size, 5.0)
        tand[10:19] = 0.0005
        d, emitted = self._capture(lambda _m: decide_report_mode(
            self.FREQ, self._spectrum(tand), envelope=self._envelope(), cell=CELL))

        assert d.mode == "bound"
        bounds = [kw for ev, kw in emitted if ev == "eis_reported_as_bound"]
        assert len(bounds) == 1
        assert bounds[0]["headroom_window"] == 5
        assert bounds[0]["n_tand_used"] == self.FREQ.size
        assert bounds[0]["numerator_f_hz"] == pytest.approx(d.numerator_f_hz)
        assert bounds[0]["numerator_phase_deg"] == pytest.approx(d.numerator_phase_deg)
        assert bounds[0]["numerator_phase_saturated"] is True
        # The event carries the DECISION's counts, not a recount. Several windows
        # over this synthetic plateau have bit-identical medians and ``argmin``
        # deterministically takes the first, so the placement is fixed — the count
        # is pinned as "most of the window" because the plateau's width, not its
        # exact alignment, is what this test is about.
        assert bounds[0]["n_saturated_in_window"] == d.n_saturated_in_window >= 3

    def test_decide_report_mode_extrapolated_value_log_event_carries_the_numerator(self):
        from softae.analysis.eis.report import decide_report_mode

        d, emitted = self._capture(lambda _m: decide_report_mode(
            self.FREQ, self._spectrum(np.full(self.FREQ.size, 5.0)),
            envelope=self._envelope(in_band=False), cell=CELL))

        assert (d.mode, d.provisional) == ("value", True)
        extrapolated = [kw for ev, kw in emitted
                        if ev == "eis_phase_floor_extrapolated"]
        assert len(extrapolated) == 1
        assert extrapolated[0]["headroom_window"] == 5
        assert extrapolated[0]["numerator_phase_saturated"] is False

    def test_a_spectrum_with_real_loss_everywhere_is_still_a_value(self):
        # Negative control: the minimum must not turn every spectrum into a bound.
        from softae.analysis.eis.report import decide_report_mode

        d = decide_report_mode(
            self.FREQ, self._spectrum(np.full(self.FREQ.size, 5.0)),
            envelope=self._envelope(), cell=CELL)
        assert d.mode == "value"
        assert d.headroom == pytest.approx(5.0 / self.FLOOR, rel=1e-6)

    def test_non_positive_loss_tangents_are_excluded_and_the_exclusion_is_logged(self):
        """A negative ``tan δ`` says the passive quadrant failed at that point — not that
        the sample's loss is under the floor. Admitting it would drive the *minimum*
        negative and force a bound for a reason that is not resolution. It is dropped, but
        the drop is announced, because masking these silently is half of what made the
        median look defensible.
        """
        tand = np.full(self.FREQ.size, 5.0)
        tand[:4] = -0.5
        tand[9:12] = 0.05
        d, emitted = self._capture(lambda m: m.decide_report_mode(
            self.FREQ, self._spectrum(tand), envelope=self._envelope(), cell=CELL))

        assert d.headroom == pytest.approx(0.05 / self.FLOOR, rel=1e-6)
        assert d.n_tand_used == self.FREQ.size - 4
        excluded = [kw for ev, kw in emitted if ev == "eis_tand_points_excluded"]
        assert excluded and excluded[0]["n_excluded"] == 4

    def test_a_spectrum_with_no_positive_loss_tangent_is_an_unqualified_bound(self):
        from softae.analysis.eis.report import decide_report_mode

        d = decide_report_mode(
            self.FREQ, self._spectrum(np.full(self.FREQ.size, -0.5)),
            envelope=self._envelope(), cell=CELL)
        assert d.mode == "bound_unqualified"
        assert d.provisional
        assert np.isnan(d.headroom)
        assert d.window == 1                       # nothing was windowed; say so

    def test_decide_report_mode_even_window_is_refused(self):
        """An even width has no median point, and both repairs are guesses.

        Nothing in the tree passes one, which is exactly why substituting silently
        would never be noticed. Refuse at the boundary instead.
        """
        from softae.analysis.eis.report import decide_report_mode

        Z = self._spectrum(np.full(self.FREQ.size, 5.0))
        for bad in (4, 0, -3, 2.5):
            with pytest.raises(ValueError, match="positive odd"):
                decide_report_mode(self.FREQ, Z, envelope=self._envelope(),
                                   cell=CELL, headroom_window=bad)

    def test_a_spectrum_with_no_cell_constant_is_unavailable(self):
        from softae.analysis.eis.report import decide_report_mode

        d = decide_report_mode(
            self.FREQ, self._spectrum(np.full(self.FREQ.size, 5.0)),
            envelope=self._envelope(), cell=None)
        assert d.mode == "unavailable"
        assert not d.provisional
        assert np.isnan(d.headroom)

    def test_the_gated_engine_records_the_numerator_on_the_sigma_report(self):
        """§3.2's fields have to be *reachable*, not merely defined.

        Four defaults on a frozen dataclass are indistinguishable from a seam that never
        fires (``SUBAGENT_RULES`` §3.1(e)), so this asserts the engine's one call site
        actually attaches them to the report the DataStore and the analysis tab read.
        """
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        assert report.sigma.headroom_window == 5
        assert np.isfinite(report.sigma.numerator_f_hz)
        assert np.isfinite(report.sigma.numerator_phase_deg)
        assert report.sigma.numerator_phase_saturated in (True, False)


class TestVocabularyBridge:
    def test_dropped_points_reduce_to_suspect_because_the_spectrum_itself_survived(self):
        from softae.analysis.eis.gates import BLOCK_POINT, GateResult

        dropped = GateResult("quadrant", BLOCK_POINT, False, "3 pts",
                             np.array([False, False, False, True]))
        report = reduce_gates([dropped], n_surviving=20, min_fit_pts=8)
        assert report.verdict is Verdict.SUSPECT

    def test_too_few_survivors_reduce_to_reject_even_when_no_gate_blocked(self):
        report = reduce_gates([], n_surviving=3, min_fit_pts=8)
        assert report.verdict is Verdict.REJECT
        assert not report.ok

    def test_a_blocking_failure_reduces_to_reject_so_the_optimizer_is_told_nothing(self):
        from softae.analysis.eis.gates import BLOCK_SPECTRUM, GateResult

        # `series_rc_topology` rather than `tand_slope`: the latter is a `flag` since
        # the severity downgrade, so that pairing is a shape no gate can now produce
        # and the fixture would be testing a code state that never existed.
        blocked = GateResult("series_rc_topology", BLOCK_SPECTRUM, False, "series",
                             np.ones(4, bool))
        report = reduce_gates([blocked], n_surviving=20, min_fit_pts=8)
        assert report.verdict is Verdict.REJECT

    def test_gate_metrics_are_carried_into_the_report_for_later_calibration(self):
        from softae.analysis.eis.gates import FLAG, GateResult

        flagged = GateResult("cap_flatness", FLAG, False, "dispersive",
                             np.ones(4, bool), {"cap_slope": -1.3})
        report = reduce_gates([flagged], n_surviving=20, min_fit_pts=8)
        assert report.metrics["cap_slope"] == -1.3


# ── T7.1 part A: the pass side of the log ────────────────────────────────────
#
# Every fixture below is module-scoped, and the choice is operational rather than
# stylistic. `analyze_spectrum` in the SHADOW configuration (`engine="gated"`,
# `gates.enabled=False`) is the most expensive setting the rig has: an enforcing gate
# rejects a blocking spectrum before the fitter, an *observing* one does not, so the
# optimiser grinds a parallel-R model onto data with no arc — 78 s on a fully-blocking
# synthetic against 0.07 s on the legacy engine.
#
# So the rejected-spectrum fixture is `stuck_instrument` (2 s) rather than
# `pure_series_rc` (78 s). Both fail a `block_spectrum` gate under observation, which
# is the property every test here needs; only the gate's name differs, and the fits
# that make `pure_series_rc` expensive are already pinned by `TestGatedEngine` above.


def _analyse(eis, **kwargs):
    """One gated analysis, with its ``eis_spectrum_metrics`` event."""
    import structlog

    with structlog.testing.capture_logs() as logs:
        report = analyze_spectrum(eis, cell=CELL, **kwargs)
    events = [e for e in logs if e["event"] == "eis_spectrum_metrics"]
    return report, events


@pytest.fixture(scope="module")
def healthy_analysis():
    """A clean spectrum through the shadow configuration — the case with no log today."""
    return _analyse(as_eis_result(*reference_spectrum()), settings=_gated(enabled=False))


@pytest.fixture(scope="module")
def rejected_analysis():
    """A spectrum a ``block_spectrum`` gate refuses, *observed* rather than enforced.

    The shadow-campaign configuration on the population it exists to watch: the verdict
    reduces to SUSPECT because observing mode downgrades a rejection, and the fit
    happens anyway because observing must not change behaviour.
    """
    return _analyse(as_eis_result(*stuck_instrument()), settings=_gated(enabled=False))


@pytest.fixture(scope="module")
def enforced_analysis():
    """The same spectrum with the gates enforcing — the R18 early return.

    Free by construction: the gate rejects it before the fitter runs, which is the
    whole point of R18 and the reason observing mode is the expensive one.
    """
    return _analyse(as_eis_result(*stuck_instrument()), settings=_gated(enabled=True))


@pytest.fixture(scope="module")
def channel_11_analysis():
    f, Z = reference_spectrum()
    return _analyse(as_eis_result(f, Z, channel=11), settings=_gated(enabled=False))


def _rendered_events(processors):
    """Run one gated analysis through a real renderer and parse the text back.

    ``capture_logs`` short-circuits the processor chain, so it can never prove the
    rendered line is parseable — which is the only property the review tool depends on.
    """
    import io

    import structlog

    from softae.tools.shadow_review import parse_line

    buf = io.StringIO()
    saved = structlog.get_config()
    try:
        structlog.reset_defaults()
        kwargs = {"logger_factory": structlog.PrintLoggerFactory(buf)}
        if processors is not None:
            kwargs["processors"] = processors
        structlog.configure(**kwargs)
        analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL,
                         settings=_gated(enabled=False))
    finally:
        structlog.configure(**saved)

    return [p for p in (parse_line(ln) for ln in buf.getvalue().splitlines())
            if p and p["event"] == "eis_spectrum_metrics"]


@pytest.fixture(scope="module")
def console_events():
    return _rendered_events(None)


@pytest.fixture(scope="module")
def json_events():
    import structlog

    return _rendered_events([structlog.processors.JSONRenderer()])


class TestSpectrumMetricsEvent:
    """``reduce_gates`` logs ``metrics=`` only where a spectrum FAILS.

    So a shadow run records the failing tail and nothing else, and every threshold rule
    worth having needs the shape of the *healthy* population — you cannot place a fence
    when you can only see what is already outside it. These pin that the event exists
    for every spectrum, carries what the recommender needs, survives the reviewer's
    parser, and changes nothing.
    """

    def test_the_metrics_event_is_emitted_once_for_a_clean_accept_spectrum(
            self, healthy_analysis):
        # The case today's log has no record of at all: nothing is emitted for a
        # spectrum that passes, so the pass-side distribution does not exist.
        _, events = healthy_analysis
        assert len(events) == 1
        assert events[0]["verdict"] in ("accept", "suspect")
        assert events[0]["enforced"] is False

    def test_the_metrics_event_is_emitted_for_a_rejected_spectrum_too(
            self, rejected_analysis, enforced_analysis):
        # Both the R18 early return and the terminal return emit, so no path escapes
        # and a spectrum cannot vanish from the population when the flag flips.
        for (_, events), enforced in ((rejected_analysis, False),
                                      (enforced_analysis, True)):
            assert len(events) == 1
            assert events[0]["enforced"] is enforced

    def test_the_r18_early_return_reports_no_report_mode_rather_than_guessing_one(
            self, enforced_analysis):
        # The value-vs-bound decision is taken after the fit, and this spectrum never
        # reached one. Naming a mode here would invent a decision nobody made.
        _, events = enforced_analysis
        assert events[0]["report_mode"] == "not_reached"
        assert events[0]["fit_ok"] is False

    def test_the_metrics_event_carries_r_squared_which_reduce_gates_never_sees(
            self, healthy_analysis):
        # The reason the emit site is engine.py rather than policy.reduce_gates:
        # `quality.metrics.update(fit_report.metrics)` runs AFTER the reduction, so an
        # event raised inside it could never recommend [quality] min_r_squared.
        _, events = healthy_analysis
        assert "r_squared" in events[0]["metrics"]
        assert "residual_rms_pct" in events[0]["metrics"]

    def test_the_metrics_event_carries_its_own_channel_rather_than_relying_on_position(
            self, channel_11_analysis):
        _, events = channel_11_analysis
        assert events[0]["channel"] == 11
        assert events[0]["spectrum_key"].startswith("c11:")

    def test_non_finite_metrics_are_dropped_so_the_mapping_stays_parseable(
            self, healthy_analysis, rejected_analysis):
        # repr(nan) is a bare `nan`, which ast.literal_eval refuses — one NaN would
        # degrade the whole rendered metrics={...} to an unparsed string downstream.
        # The rejected spectrum is the one that produces NaN metrics in quantity.
        for _, events in (healthy_analysis, rejected_analysis):
            assert events[0]["metrics"]
            assert all(np.isfinite(v) for v in events[0]["metrics"].values())

    def test_the_metrics_event_agrees_with_the_report_it_was_emitted_beside(
            self, healthy_analysis, rejected_analysis):
        # Part A is additive logging only. That the verdicts and sigma themselves did
        # not move is pinned by the thirty-odd tests ABOVE this class, which are
        # untouched by T7.1 and would fail first; what is left to check here is that
        # the event describes the same spectrum the report does, rather than a stale
        # interim taken before the Front-2 merge.
        for report, events in (healthy_analysis, rejected_analysis):
            event = events[0]
            assert event["verdict"] == report.quality.verdict.value
            assert report.mask.sum() == event["n_surviving"]
            assert report.mask.size - report.mask.sum() == event["n_dropped"]
            assert report.quality.metrics["n_surviving"] == event["n_surviving"]

    def test_the_metrics_event_names_every_gate_that_ran_and_every_one_that_failed(
            self, healthy_analysis, rejected_analysis):
        for _, events in (healthy_analysis, rejected_analysis):
            assert set(events[0]["gates_failed"]) <= set(events[0]["gates_run"])
        # An admitted spectrum runs the whole Front-1 chain, topology triad included.
        assert "tand_slope" in healthy_analysis[1][0]["gates_run"]
        # A refused one does not, and the event must say so rather than implying the
        # later gates ran and passed. `run_gates` breaks at a blocking failure, so a
        # recommender counting "spectra carrying tand_slope" must see this spectrum
        # absent from that denominator — not present with a silent zero.
        rejected = rejected_analysis[1][0]
        assert "stuck_instrument" in rejected["gates_failed"]
        assert "tand_slope" not in rejected["gates_run"]

    def test_the_metrics_event_is_proof_the_gated_engine_ran(self):
        from softae.tools.shadow_review import GATED_ONLY_EVENTS

        assert "eis_spectrum_metrics" in GATED_ONLY_EVENTS
        _, events = _analyse(as_eis_result(*reference_spectrum()), engine="legacy")
        assert events == []

    def test_two_analyze_calls_on_one_spectrum_share_a_key_and_deduplicate_to_one(
            self, healthy_analysis, console_events):
        # router.py and autonomous_wiring.py both call analyze_spectrum on the same
        # arrays. These two fixtures are genuinely independent invocations — one
        # captured, one rendered and parsed back — so the key is proved stable across
        # the render boundary as well as across calls.
        from softae.analysis.eis.recommend import SpectrumRecord, deduplicate

        captured = SpectrumRecord.from_event(dict(healthy_analysis[1][0],
                                                  event="eis_spectrum_metrics"))
        rendered = SpectrumRecord.from_event(console_events[0])
        assert captured.key == rendered.key
        assert len(deduplicate([captured, rendered])) == 1

    def test_two_different_spectra_on_one_channel_do_not_share_a_key(
            self, healthy_analysis, rejected_analysis):
        # Both are channel 1. A timestamp key would collide here; the fingerprint is
        # taken over the arrays, so it does not.
        keys = {healthy_analysis[1][0]["spectrum_key"],
                rejected_analysis[1][0]["spectrum_key"]}
        assert len(keys) == 2
        assert all(k.startswith("c01:") for k in keys)

    def test_a_console_rendered_metrics_event_round_trips_through_parse_line(
            self, console_events):
        # The reviewer parses text, not objects. The nested metrics={...} mapping rides
        # the existing brace-aware _split_kv, and this is the proof it survives.
        assert len(console_events) == 1
        assert isinstance(console_events[0]["metrics"], dict)
        assert isinstance(console_events[0]["gates_run"], list)
        assert console_events[0]["enforced"] is False
        assert "r_squared" in console_events[0]["metrics"]

    def test_a_json_rendered_metrics_event_round_trips_too(self, json_events):
        assert len(json_events) == 1
        assert isinstance(json_events[0]["metrics"], dict)
        assert "r_squared" in json_events[0]["metrics"]


class TestTelemetryNeverCostsASpectrum:
    """A spectrum came off real hardware, in a well that is now used up.

    Losing one to a defect in its own telemetry would be the mistake ``run_gates``
    already refuses when it says a broken gate must not discard a measurement. The
    "purely additive" claim in ``_log_spectrum_metrics``' docstring is enforced here
    rather than asserted there.
    """

    def test_a_failing_metrics_emit_leaves_the_analysis_untouched(
            self, monkeypatch, healthy_analysis):
        from softae.analysis.eis import engine as engine_mod

        class _Exploding:
            """Fails on the metrics event, records the fallback, passes the rest."""

            def __init__(self):
                self.warnings = []

            def info(self, event, **kw):
                if event == "eis_spectrum_metrics":
                    raise RuntimeError("structlog is on fire")

            def warning(self, event, **kw):
                self.warnings.append(event)

        broken = _Exploding()
        monkeypatch.setattr(engine_mod, "logger", broken)
        report = analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL,
                                  settings=_gated(enabled=False))

        # Byte-for-byte the verdict the healthy fixture got with the event working.
        expected = healthy_analysis[0]
        assert report.quality.verdict is expected.quality.verdict
        assert report.quality.issues == expected.quality.issues
        assert report.sigma.mode == expected.sigma.mode
        assert report.sigma.value == pytest.approx(expected.sigma.value, nan_ok=True)
        assert np.array_equal(report.mask, expected.mask)
        # And it said so, rather than failing silently: a spectrum missing from the
        # population would otherwise bias every later threshold recommendation.
        assert "eis_spectrum_metrics_failed" in broken.warnings

    def test_a_logger_that_also_fails_on_the_warning_still_raises_nothing(
            self, monkeypatch, healthy_analysis):
        # The nested swallow. Called directly rather than through a second full
        # analysis, because the guard is what is under test, not the engine around it.
        from softae.analysis.eis import engine as engine_mod

        class _TotallyBroken:
            def info(self, *a, **kw):
                raise RuntimeError("down")

            def warning(self, *a, **kw):
                raise RuntimeError("also down")

        report = healthy_analysis[0]
        monkeypatch.setattr(engine_mod, "logger", _TotallyBroken())
        freq, Z = engine_mod._physics_complex(as_eis_result(*reference_spectrum()))
        engine_mod._log_spectrum_metrics(
            as_eis_result(*reference_spectrum()), freq=freq, Z=Z,
            quality=report.quality, results=list(report.gate_log), mask=report.mask,
            enforced=False, report_mode="value", fit_ok=True,
        )   # must return normally

    def test_a_poisoned_metric_value_is_dropped_rather_than_raising(self):
        # `_finite_metrics` is the one place a hostile value reaches: a string, a None,
        # an object with no __float__. None of them may reach the renderer.
        from softae.analysis.eis.engine import _finite_metrics

        poisoned = {"good": 1.5, "nan": float("nan"), "inf": float("inf"),
                    "text": "not a number", "none": None, "obj": object()}
        assert _finite_metrics(poisoned) == {"good": 1.5}
        assert _finite_metrics(None) == {}


# ── The legacy dropped-point count ───────────────────────────────────────────

class TestLegacyDroppedPointCountIsNotVacuous:
    """A legacy report must count the points its own fitter withheld.

    :attr:`SpectrumReport.n_dropped` sums ``n_dropped`` over the gate log, and this
    engine runs no gates — so it answered ``0`` for every spectrum. That was
    *vacuously* true only while ``fit_circuit`` fitted every point it was handed.
    Once the finiteness mask landed there the zero became a falsehood: ``ch22_003``
    carries ``fit.n_points_dropped = 1`` against a stored ``n_points_dropped`` of
    ``0`` — a row asserting that nothing was withheld from a fit that withheld a
    point. An absent count reads as absent; a wrong one does not.
    """

    @staticmethod
    def _one_non_finite_point():
        f, Z = reference_spectrum()
        Z = np.asarray(Z, dtype=complex).copy()
        Z[7] = complex(np.nan, Z[7].imag)
        return as_eis_result(f, Z)

    def test_a_clean_legacy_spectrum_still_reports_no_dropped_points(self):
        # The control, and it is not ceremony: without it a hardcoded ``1`` would
        # satisfy the test below. The property is "reads the fit", not "is non-zero".
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, engine="legacy")
        assert report.fit.n_points_dropped == 0
        assert report.n_dropped == 0

    def test_a_legacy_report_counts_the_point_its_fitter_withheld(self):
        report = analyze_spectrum(self._one_non_finite_point(),
                                  cell=CELL, engine="legacy")
        # Precondition, asserted rather than assumed: the finiteness mask really did
        # fire on this fixture. Should it stop firing, both numbers fall to 0 and the
        # test would pass while testing nothing — SUBAGENT_RULES §3's first shape. It
        # fails as a broken fixture instead.
        assert report.fit.n_points_dropped == 1
        # The falsehood itself. A revert to the gate-log sum makes this 0.
        assert report.n_dropped == 1

    def test_the_count_arrives_without_a_gate_entry_that_never_ran(self):
        # The whole reason ``_legacy_report`` returns a subclass rather than
        # synthesising a gate-log record. Carrying the number in a fabricated entry
        # would satisfy the test above and fail this one — it trades a wrong number
        # for a wrong provenance, and every reader of ``gate_log_json`` would then
        # describe a check this engine does not perform.
        report = analyze_spectrum(self._one_non_finite_point(),
                                  cell=CELL, engine="legacy")
        assert report.n_dropped == 1
        assert report.gate_log == ()
        assert report.mask is None
        # And the count stays out of the operator-facing cell, which still says only
        # that no gates ran. A non-zero ``n_dropped`` reaches ``gate_summary``'s
        # second branch on any engine but this one.
        assert report.gate_summary() == "—"


class TestGateSummaryDistinguishesUncheckedFromPassed:
    """A gate that could not run must not render as ``pass``.

    ``GateResult.unchecked`` fails *open* — ``passed=True`` as a placeholder, marked
    ``checked=False`` — and its docstring states that the mark "is what stops that
    posture from being reported as a clean result". ``gate_summary`` read ``passed``
    alone and reported it as a clean result anyway. These pin the repair, and the
    third one pins the judgement that makes it usable on real data.
    """

    @staticmethod
    def _report(gate_log, *, engine="gated"):
        """A report carrying only what ``gate_summary`` reads.

        Built directly rather than driven through ``analyze_spectrum`` because the
        subject is the *rendering* of a log, not the production of one: a synthetic
        log states the three ``checked`` states exactly, where a real sweep would
        leave which-state-occurred to the physics.
        """
        return SpectrumReport(engine=engine, sigma=SigmaReport(),
                              gate_log=tuple(gate_log))

    def _entry(self, name="some_gate", *, passed=True, checked=None,
               severity="advisory", n_dropped=0):
        entry = {"gate": name, "severity": severity, "passed": passed,
                 "n_dropped": n_dropped}
        if checked is not None:          # absent is a THIRD state, not False
            entry["checked"] = checked
        return entry

    def test_an_unchecked_gate_is_not_reported_as_pass(self):
        report = self._report([self._entry(checked=False)])
        assert report.gate_summary() == "1 unchecked"

    def test_a_gate_that_ran_and_passed_still_reports_pass(self):
        # The repair must not cost the ordinary case its rendering.
        report = self._report([self._entry(checked=True)])
        assert report.gate_summary() == "pass"

    def test_a_row_predating_the_field_is_read_by_passed_not_as_unchecked(self):
        # THE JUDGEMENT, and it is the one that decides whether this is usable.
        # Every ``gate_log_json`` in the DataStore today predates ``checked``. Reading
        # absent as unchecked would mark the entire stored corpus "unchecked" and make
        # the distinction worthless on the only data that exists. Matches
        # ``FitRecord.passed_gates``'s `is not False` ruling, deliberately.
        report = self._report([self._entry(checked=None)])
        assert report.gate_summary() == "pass"

    def test_drops_and_unchecked_gates_are_reported_together(self):
        # Independent facts about one sweep. A cell showing only the first would hide
        # the second exactly when both are true, which is when it matters most.
        report = self._report([
            self._entry("dropper", severity="block_point", n_dropped=2),
            self._entry("cannot_run", checked=False),
        ])
        assert report.gate_summary() == "2 dropped, 1 unchecked"

    def test_a_blocking_refusal_still_outranks_both(self):
        # Severity order is unchanged: a spectrum that was refused says so first.
        report = self._report([
            self._entry("cannot_run", checked=False),
            self._entry("refuser", passed=False, severity="block_spectrum",
                        checked=True),
        ])
        assert report.gate_summary() == "REJECTED: refuser"

    def test_the_legacy_engine_is_untouched_by_any_of_this(self):
        # The guard that makes this change zero-blast-radius on what ships.
        report = self._report([self._entry(checked=False)], engine="legacy")
        assert report.gate_summary() == "—"


class TestTheReportSaysWhichFitterProducedTheNumber:
    """``engine="gated"`` names the cascade, not the estimator.

    Four routes can produce ``fit`` and three are not the gated fitter, so a report
    carrying only ``engine`` can describe a check it did not perform. [p92] measured
    that gap at 22 of 54 rows on one sweep — every one of them the legacy fitter
    reporting itself as gated output.
    """

    def test_the_legacy_engine_leaves_it_blank_because_the_question_does_not_arise(self):
        # One fitter, so ``engine`` already answers it. Blank is not "unknown" here.
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, engine="legacy")
        assert report.fitter == ""

    def test_an_ordinary_gated_fit_is_labelled_gated(self):
        report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                  cell=CELL, settings=_gated())
        assert report.fitter == "gated"

    def test_a_gated_fit_that_does_not_converge_is_labelled_as_legacy_output(self):
        # THE 41%. Driven by making the gated fitter fail the way it really fails —
        # returning success=False — rather than by asserting on a hand-built report,
        # so the test exercises the fallback branch itself.
        import softae.analysis.eis.engine as engine_mod

        def _never_converges(*_a, **_k):
            return SimpleNamespace(success=False, R0=float("nan"), R1=float("nan"),
                                   covariance=None, model_name="simpleSalt",
                                   n_points_dropped=0)

        original = engine_mod.fit_spectrum if hasattr(engine_mod, "fit_spectrum") else None
        import softae.analysis.eis.fitter as fitter_mod
        saved = fitter_mod.fit_spectrum
        fitter_mod.fit_spectrum = _never_converges
        try:
            report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                      cell=CELL, settings=_gated())
        finally:
            fitter_mod.fit_spectrum = saved
            if original is not None:
                engine_mod.fit_spectrum = original

        assert report.fitter == "legacy_fit_failed"
        # And the distinction that matters: the row still calls itself gated, which is
        # exactly why the second field has to exist.
        assert report.engine == "gated"

    def test_a_gated_fit_that_converges_then_rails_still_gets_a_legacy_number(self):
        """The ordering defect, and the number it used to lose.

        ``_demote_if_railed`` clears ``success`` to say *this is not a measurement*.
        It used to run only AFTER the branch that fetches a legacy substitute, so a fit
        that **converged and then railed** was stranded: demoted, and never offered the
        fallback that a non-converging fit is offered. It reported nothing at all.

        Measured, not hypothesised — measurement 1400 is exactly this shape: the fit
        converges at ``nfev = 42 924`` (``ftol`` satisfied, ``status = 2``) with
        ``R_series`` railed to 9.5e-40. At the old 20 000 ceiling it never got that far
        and took the ordinary ``legacy_fit_failed`` route, reporting 3.23e7; raising the
        ceiling to 64 000 let it converge and it then reported NaN. So this test guards
        a regression that the cap raise introduces, and it must hold independently of
        the cap.

        The injected shape is one production really makes: a real ``FitCovariance``
        whose ``pegged()`` names ``R0`` against ``simpleSalt``'s own zero lower bound,
        which is what ``railed_measurand`` reads on the gated path.
        """
        import numpy as _np

        from softae.analysis.circuit_fitting import CIRCUIT_MODELS
        from softae.analysis.circuit_fitting import FitResult as _FitResult
        from softae.analysis.eis.engine_support import _demote_if_railed
        from softae.analysis.eis.fitter import FitCovariance
        from softae.analysis.eis.models import parameter_names

        lower, upper = CIRCUIT_MODELS["simpleSalt"]["bounds"]
        names = parameter_names(CIRCUIT_MODELS["simpleSalt"]["circuit"], {})
        collapsed = [4.6e-62, 1e-7, 0.7, 5.0e4, 1e-10]   # R0 on its floor of zero

        def _converges_then_rails(*_a, **_k):
            return _FitResult(
                model_name="simpleSalt",
                parameters=_np.asarray(collapsed, dtype=float),
                R0=collapsed[0], R1=collapsed[3],
                R0_guess=100.0, R1_guess=1.0e4,
                z_indices=[0, 3],
                success=True,          # the optimiser DID converge
                covariance=FitCovariance(
                    names=names,
                    values=_np.asarray(collapsed, dtype=float),
                    pcov=_np.eye(len(collapsed)) * 1e-4,
                    n_points=40,
                    bounds=(_np.asarray(lower, dtype=float),
                            _np.asarray(upper, dtype=float)),
                ),
            )

        # Anti-vacuity: the injected fit must actually rail, or this test proves
        # nothing about the ordering. Checked on a throwaway copy so the demotion
        # below is still the engine's own first one.
        assert _demote_if_railed(_converges_then_rails()), \
            "the fixture does not rail, so the fallback branch is never exercised"

        import softae.analysis.eis.fitter as fitter_mod

        saved = fitter_mod.fit_spectrum
        fitter_mod.fit_spectrum = _converges_then_rails
        try:
            report = analyze_spectrum(as_eis_result(*reference_spectrum()),
                                      cell=CELL, settings=_gated())
        finally:
            fitter_mod.fit_spectrum = saved

        # The defect itself: a number, not nothing.
        assert report.fit is not None
        assert report.fit.R1 == report.fit.R1, \
            "a converged-then-railed fit was stranded with no resistance at all"
        assert np.isfinite(report.fit.R1) and report.fit.R1 > 0

        # And it is labelled for what it is, not merged into the 41 %.
        assert report.fitter == "legacy_fit_railed"
        assert report.engine == "gated"

    def test_a_substituted_number_and_a_missing_one_are_not_collapsed(self):
        """The distinction that survives, and it is the one that changes a reader's job.

        This test previously pinned ``legacy_unknown_model`` against
        ``legacy_fit_failed``. That label was removed on 2026-09-03 as unreachable
        (`[a162]` §3), and the assertion was tautological besides — two different string
        literals comparing unequal. The real distinction is between a row whose number
        came from the legacy fitter and a row that has **no number at all**, because
        only the second leaves the measurand missing.
        """
        substituted = SpectrumReport(engine="gated", sigma=SigmaReport(),
                                     fitter="legacy_fit_failed")
        missing = SpectrumReport(engine="gated", sigma=SigmaReport(),
                                 fitter="gated_no_fallback")

        assert substituted.fitter != missing.fitter
        # Both still call themselves gated -- which is why the second field exists.
        assert substituted.engine == missing.engine == "gated"


class TestGateSummaryShowsAQualityRejection:
    """A rejection the operator cannot see is worse than no column.

    `grade_fit` writes R²/RMS/convergence failures into `quality.issues`, and the
    raw-trace checks write theirs the same way. Neither is a gate, so neither leaves a
    `gate_log` entry — and a cell derived by rescanning `gate_log` alone reported
    "pass" on a spectrum the optimiser was refusing. [p96] §2.
    """

    @staticmethod
    def _report(verdict, issues=(), gate_log=None):
        from softae.analysis.quality import QualityReport

        log = gate_log if gate_log is not None else (
            {"gate": "kk", "severity": "advisory", "passed": True,
             "checked": True, "n_dropped": 0},
        )
        return SpectrumReport(
            engine="gated", sigma=SigmaReport(),
            quality=QualityReport(verdict, list(issues), {}),
            gate_log=tuple(log),
        )

    def test_a_fit_quality_rejection_is_visible_with_its_reason(self):
        report = self._report(Verdict.REJECT, ["R^2 0.41 below 0.95"])
        assert report.ok is False
        assert report.gate_summary() == "REJECTED: R^2 0.41 below 0.95"

    def test_the_defect_this_replaces_is_pinned_so_it_cannot_return(self):
        # Every admission gate ran and passed; only the FIT failed. Rescanning
        # gate_log finds nothing, and the old code said "pass" here while the point
        # was withheld from the campaign objective.
        report = self._report(Verdict.REJECT, ["RMS residual 41.2% above 15.0%"])
        assert all(e["passed"] for e in report.gate_log)
        assert report.gate_summary() != "pass"

    def test_a_rejection_with_no_stated_issue_still_says_so(self):
        assert self._report(Verdict.REJECT).gate_summary() == "REJECTED: quality"

    def test_a_blocking_gate_still_outranks_a_quality_rejection(self):
        # Admission failure is the more fundamental fact and names the gate.
        report = self._report(Verdict.REJECT, ["R^2 too low"], gate_log=[
            {"gate": "quadrant", "severity": "block_spectrum", "passed": False,
             "checked": True, "n_dropped": 0},
        ])
        assert report.gate_summary() == "REJECTED: quadrant"

    def test_suspect_is_not_a_rejection_and_still_renders_normally(self):
        # SUSPECT means "use it, but flagged". `ok` is True, so the cell must not
        # claim a refusal that is not happening.
        report = self._report(Verdict.SUSPECT, ["|Z| median near the open-circuit reading"])
        assert report.ok is True
        assert report.gate_summary() == "pass"

    def test_an_accepted_spectrum_is_unaffected(self):
        assert self._report(Verdict.ACCEPT).gate_summary() == "pass"

    def test_a_report_with_no_quality_object_is_unchanged(self):
        # `quality=None` is the legacy/partial shape; `ok` defaults True there and the
        # branch must not fire on it.
        report = SpectrumReport(engine="gated", sigma=SigmaReport(), quality=None,
                                gate_log=({"gate": "kk", "severity": "advisory",
                                           "passed": True, "checked": True,
                                           "n_dropped": 0},))
        assert report.gate_summary() == "pass"


class TestAGatedModelWithNoLegacyEquivalentDoesNotCrashWhenTheFitFails:
    """`[a162]` §3: the second fallback called `fit_circuit` unguarded.

    The two circuit registries have an EMPTY intersection, so for any gated-registry
    model a non-convergent fit reached `fit_circuit` with a name it does not know and
    raised `ValueError` straight out of `analyze_spectrum`. Latent only because the
    shipped default model is legacy-registry; it detonates on the E6 cutover.
    """

    @staticmethod
    def _failed_fit(*_a, **_k):
        """What `fit_spectrum` returns when the optimiser exhausts its budget."""
        from softae.analysis.circuit_fitting import FitResult

        return FitResult(
            model_name="blocking_coplanar", parameters=np.full(5, np.nan),
            R0=np.nan, R1=np.nan, R0_guess=1.0, R1_guess=1.0,
            z_indices=[0, 0], success=False,
            error_msg="maximum number of function evaluations is exceeded",
        )

    def test_the_two_registries_have_no_model_in_common(self):
        """The premise the fix rests on, pinned so it cannot drift silently.

        If a model is ever added to both, the "no legacy equivalent" branch stops
        being reachable for it and this test is where that surfaces.
        """
        from softae.analysis.circuit_fitting import CIRCUIT_MODELS
        from softae.analysis.eis.models import EIS_CIRCUITS

        assert set(CIRCUIT_MODELS) & set(EIS_CIRCUITS) == set()

    def test_a_non_convergent_gated_model_returns_a_failed_report_instead_of_raising(
            self, monkeypatch):
        from softae.analysis.eis import fitter as fitter_mod

        monkeypatch.setattr(fitter_mod, "fit_spectrum", self._failed_fit)
        spectrum = as_eis_result(*reference_spectrum())

        # Before the fix this raised ValueError("Unknown circuit model
        # 'blocking_coplanar'") out of analyze_spectrum entirely.
        report = analyze_spectrum(spectrum, cell=CELL, engine="gated",
                                  model_name="blocking_coplanar",
                                  settings=_gated(enabled=False))

        assert report is not None
        assert report.fitter == "gated_no_fallback"

    def test_the_failed_fit_is_reported_as_failed_rather_than_dressed_as_a_number(
            self, monkeypatch):
        """No fallback ran, so there is no resistance — and σ must not claim one."""
        from softae.analysis.eis import fitter as fitter_mod

        monkeypatch.setattr(fitter_mod, "fit_spectrum", self._failed_fit)
        report = analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL, engine="gated",
                                  model_name="blocking_coplanar",
                                  settings=_gated(enabled=False), regime=TODAY_ROUTE)

        assert not report.sigma.is_value
        assert not (report.sigma.value == report.sigma.value)  # NaN, not a number

    def test_a_legacy_registry_model_still_falls_back_and_is_labelled_as_legacy(
            self, monkeypatch):
        """The working half of the fallback is untouched: a legacy equivalent exists,
        so it is used, and the label says the number is legacy output."""
        from softae.analysis.eis import fitter as fitter_mod

        monkeypatch.setattr(fitter_mod, "fit_spectrum", self._failed_fit)
        report = analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL, engine="gated",
                                  model_name="simpleSalt",
                                  settings=_gated(enabled=False))

        assert report.fitter == "legacy_fit_failed"

    def test_a_model_in_neither_registry_still_raises_rather_than_failing_quietly(self):
        """An unknown model name is a caller error, not a data condition.

        The removed `except ValueError` never rescued this — `fit_circuit` raised the
        identical error one line later — so the observable behaviour is unchanged.
        What changed is that the code no longer implies a fallback exists.
        """
        with pytest.raises(ValueError, match="Unknown circuit model"):
            analyze_spectrum(as_eis_result(*reference_spectrum()), cell=CELL, engine="gated",
                             model_name="no_such_model",
                             settings=_gated(enabled=False))


# ── The zero-survivor refusal, in BOTH flag states ───────────────────────────

#: An envelope whose ``|Z|`` floor sits an order of magnitude above the spectrum below,
#: so ``gate_magnitude_window`` — a ``block_point`` gate — masks every point.
#:
#: Stated here rather than resolved from the shipped calibration deliberately: the
#: defect is in ``analyze_spectrum``, not in ``mux16.toml``, and a test that reached for
#: the commissioned window would go quiet the day that window moved. The shipped
#: pairing does produce this state on real data — 5 of 515 stored spectra, and every
#: parametrisation of ``test_gui_eis_sigma_source.py``'s missing-thickness test — but
#: what is under test is what the engine does once it is in it.
NARROW_WINDOW = InstrumentEnvelope(z_min_ohm=1.0e4, magnitude_window_measured=True)


def _all_points_masked_spectrum():
    """A clean Debye spectrum: 30 well-formed points, |Z| ≈ 100–150 Ω.

    Monotonic frequency, correct quadrant, finite throughout — nothing an instrument
    would call broken. It simply sits below :data:`NARROW_WINDOW`'s floor, so all
    thirty points are masked and ``min_points`` is left with an empty survivor set.
    """
    f = np.logspace(1, 5, 30)
    tau = 2 * np.pi * f * 1e-6
    return as_eis_result(
        f, (100 + 50 / (1 + tau**2)) - 1j * np.abs(50 * tau / (1 + tau**2)))


def _refused(enabled: bool):
    return analyze_spectrum(_all_points_masked_spectrum(), cell=CELL,
                            envelope=NARROW_WINDOW, settings=_gated(enabled=enabled))


class TestAZeroSurvivorSpectrumIsRefusedInBothFlagStates:
    """``[eis.gates] enabled`` gated the verdict AND, by accident, the emptiness check.

    The two are different questions. A REJECT is a *policy*: an operator may choose to
    observe it rather than enforce it, which is precisely what the flag exists to allow.
    An empty survivor set is *arithmetic*: there is nothing to fit in either flag state,
    and ``np.argmin`` of an empty sequence is a ``ValueError`` rather than an opinion.

    **The inversion is the point.** Before the fix the conservative-looking pairing was
    the dangerous one — ``enabled=True`` returned a clean refusal because R18 caught it,
    ``enabled=False`` raised out of ``extract_features`` — and the shipped config is the
    second one. Four call sites do not absorb that exception, two of them inside a
    ``QThread.run`` where the batch's ``finished`` signal then never emits and the
    window hangs rather than reporting an error.
    """

    def test_the_masks_really_do_empty_this_spectrum_in_both_states(self):
        # The premise, checked rather than assumed. If a threshold change ever let one
        # point survive, every assertion below would pass against a spectrum that no
        # longer visits the branch — SUBAGENT_RULES §3.2, a sound check never reached.
        for enabled in (True, False):
            report = _refused(enabled)
            assert int(np.asarray(report.mask, dtype=bool).sum()) == 0, enabled
            failed = {e["gate"] for e in report.gate_log if not e["passed"]}
            assert {"magnitude_window", "min_points"} <= failed, enabled

    def test_neither_flag_state_raises_and_both_return_the_same_refusal_shape(self):
        for enabled in (True, False):
            report = _refused(enabled)
            assert report.fit is None, enabled
            assert report.sigma.mode == "unavailable", enabled
            assert not report.sigma.is_value, enabled
            assert report.engine == "gated", enabled
            # Provenance survives a refusal: the correction that was in force, the
            # cell, the envelope and the gate log are all still on the report.
            assert report.cell is CELL, enabled
            assert report.envelope is NARROW_WINDOW, enabled
            assert report.correction is not None, enabled
            assert report.gate_log, enabled

    def test_the_verdict_still_obeys_the_flag_even_though_the_refusal_does_not(self):
        """The narrow fix stated as a boundary: emptiness is unconditional, policy isn't.

        Simply dropping ``gate_cfg.enabled`` from the R18 condition would also have
        stopped the crash — and would have made observing-only enforce *every* REJECT,
        a far larger change to what production reports than the bug being fixed. So the
        verdict must still differ across the two states: ``reduce_gates`` downgrades a
        would-be REJECT to SUSPECT under observation, and that is untouched.
        """
        assert _refused(True).quality.verdict is Verdict.REJECT
        observing = _refused(False)
        assert observing.quality.verdict is Verdict.SUSPECT
        assert "gates observing only" in observing.quality.issues

    def test_an_ordinary_policy_reject_is_still_fitted_when_the_gates_only_observe(self):
        """The other side of that boundary — the regression this fix could have caused.

        ``stuck_instrument`` fails a ``block_spectrum`` gate but keeps all 41 of its
        points, so it is a policy REJECT and nothing else. Under observation it must
        still reach the fitter, exactly as before.
        """
        observing = analyze_spectrum(as_eis_result(*stuck_instrument()), cell=CELL,
                                     settings=_gated(enabled=False))
        assert int(np.asarray(observing.mask, dtype=bool).sum()) == 41
        assert observing.fit is not None
        assert observing.quality.verdict is Verdict.SUSPECT

    def test_the_log_says_nothing_survived_rather_than_only_that_it_was_rejected(self):
        """An operator reading "rejected" wants to know which of the two it was.

        And ``enforced`` must not claim an authority the gates did not have: under
        observing-only it is the arithmetic refusing, not the gates.
        """
        import structlog

        for enabled in (True, False):
            with structlog.testing.capture_logs() as logs:
                _refused(enabled)
            events = {e["event"]: e for e in logs}
            assert "eis_spectrum_no_surviving_points" in events, enabled
            assert events["eis_spectrum_no_surviving_points"]["enforcing"] is enabled
            metrics = events["eis_spectrum_metrics"]
            assert metrics["report_mode"] == "no_surviving_points", enabled
            assert metrics["n_surviving"] == 0, enabled
            assert metrics["enforced"] is enabled, enabled
            assert metrics["fit_ok"] is False, enabled


# ── T11.46: two arithmetic refusals for an unclosed / undetermined arc ───────
#
# The gated engine reported ``success=True`` with a resistance wrong by twenty orders
# on a designed 1e7 Ω arc: no gate masked a point (``blocked_pts = 0``,
# ``n_surviving = 27`` on every rung), every Front-2 detector that saw it spent its
# answer on a log line, and ``_resolve_reported_resistance`` correctly reported a *sum*
# that was itself collapsed. Two refusals close it, both arithmetic on quantities
# already in hand, and both **outside** ``[eis.gates] enabled`` on the footing the
# empty-survivor refusal above already occupies.
#
#   (a) the arc did not close in band, severely  → the row reports a **bound**, from
#       ``K·max(Re Y)`` and never from the extrapolated R₁
#   (b) the reported resistance is not determined → ``fit.success`` cleared, R₁ NaN

#: The envelope every test below judges against, **stated rather than resolved**.
#:
#: ``analyze_spectrum`` otherwise resolves the *commissioned* envelope through
#: ``_resolved_calibration``, which depends on a calibration asset and on
#: ``hardware_hash()``. Both of those legitimately move, and neither is what is under
#: test: what is under test is what the engine does with an arc that did not close.
#: Stating the uncommissioned envelope here keeps the phase-headroom half of the
#: report constant so the arc half is the only thing that varies.
UNCOMMISSIONED = InstrumentEnvelope()

#: Stray capacitance of the Debye ladder, matching ``test_eis_validate.py``'s
#: ``_SWEEP_C0_F`` and inside ``simpleSalt``'s own ``C0`` bounds.
_LADDER_C0_F = 1e-9


def _debye_sweep(r_ohms: float):
    """An ideal ``R ∥ C₀`` Debye arc of *r_ohms* on the shipped ``Quick`` grid.

    A local copy of ``test_eis_validate.py``'s ``_sweep_at`` — 27 points,
    200 kHz → 6.475 Hz — rather than an import across test modules, because that file
    installs an autouse canned fitter over ``analyze_spectrum`` and everything here
    must see the real engine.

    **THIS LADDER IS NOW THE ONLY COVERAGE AT OR ABOVE 1e7 Ω, and that is new.**
    ``tests/test_rung3_fake_cast.py``'s mock film used to cross the cliff incidentally;
    T11.45 lowered its R₁ to ≈1.9e6 Ω — *below* it — so nothing else in the suite enters
    the regime where the ``simpleSalt`` split loses identifiability. The relaxation
    corner slides under the sweep floor as R grows (``f_c = 1/(2πRC₀)``:
    22.7 → 15.9 → 7.96 → 1.59 Hz against a 6.475 Hz floor), which is what collapses the
    fit. Delete this helper and the cliff goes untested.
    """
    freq = np.geomspace(200_000.0, 6.475, 27)
    tau = float(r_ohms) * _LADDER_C0_F
    z = float(r_ohms) / (1.0 + 1j * 2.0 * np.pi * freq * tau)
    return SimpleNamespace(frequency=freq, z_real=z.real, z_imag_neg=-z.imag,
                           phase=np.degrees(np.angle(z)), channel=1)


def _refusal_report(eis, *, enabled: bool = False):
    return analyze_spectrum(eis, cell=CELL, envelope=UNCOMMISSIONED,
                            settings=_gated(enabled=enabled), regime=TODAY_ROUTE)


def _ladder(r_ohms: float, *, enabled: bool = False):
    return _refusal_report(_debye_sweep(r_ohms), enabled=enabled)


def _reference(*, enabled: bool = False, **kwargs):
    return _refusal_report(as_eis_result(*reference_spectrum(**kwargs)),
                           enabled=enabled)


class TestAnUndeterminedResistanceIsNotReported:
    """Refusal (b): ``SE ≥ |R|`` means the interval covers zero, so there is no number.

    Not ρ and not r², because both refuse the corpus: ``|ρ| ≥ 0.95`` holds on 215 of
    236 stored rows carrying a ρ — the *good* 7e6 rung included, at +0.9999999 — and
    ``r² < 0.95`` on 207 of 295. ``SE ≥ |R|`` fires on 1 of 236 and separates this
    ladder by twenty-one orders.
    """

    def test_engine_the_resistance_ladder_refuses_where_it_collapses(self):
        good = _ladder(7e6)
        assert good.fit.success is True
        assert good.sigma.R_basis == "sum"
        assert abs(good.sigma.R_reported_ohm - 7e6) / 7e6 < 0.01
        # The good rung's ceiling is the pre-existing loss ceiling, untouched: its arc
        # closed, so refusal (a) never looked at it.
        assert good.sigma.upper_bound_basis == "loss_at_numerator"
        assert "undetermined fit" not in str(getattr(good.fit, "error_msg", "") or "")

        for r_ohms in (1e7, 2e7, 1e8):
            report = _ladder(r_ohms)
            assert report.fit.success is False, r_ohms
            assert report.fit.R1 != report.fit.R1, r_ohms      # NaN, not a small R
            msg = str(report.fit.error_msg)
            assert "undetermined fit" in msg, (r_ohms, msg)
            assert "standard error" in msg, (r_ohms, msg)
            assert any("undetermined fit" in issue
                       for issue in report.quality.issues), r_ohms

    def test_engine_a_nan_r1_never_becomes_a_conductivity(self):
        """The third of ``_demote_if_railed``'s three actions, and why it is required.

        ``DataStore.record_fit`` derives σ from ``fit_result.R1`` and never consults
        ``success``, so a demoted fit that kept its collapsed R₁ would store a
        conductivity twenty orders out beside a row saying the fit had failed.
        """
        report = _ladder(2e7)
        assert report.fit.R1 != report.fit.R1
        assert report.sigma.is_value is False
        assert report.sigma.value != report.sigma.value

    def test_engine_the_refusal_is_logged_with_both_estimators(self):
        import structlog

        with structlog.testing.capture_logs() as logs:
            _ladder(1e7)
        events = [e for e in logs if e["event"] == "eis_split_undetermined"]
        assert len(events) == 1, [e["event"] for e in logs]
        assert events[0]["model_free_R_ohm"] > 1e6
        assert abs(events[0]["r_se_ohm"]) >= abs(events[0]["r_reported_ohm"])


class TestAnUnclosedArcReportsACeilingAndNeverAFittedValue:
    """Refusal (a), and the direction of its ceiling is the whole design.

    ``model_free_r_bulk`` is a LOWER bound on R — ``Re Y`` is non-decreasing in ω, so
    ``max(Re Y) ≥ G_DC`` — hence ``K·max(Re Y)`` is an UPPER bound on σ. The fit cannot
    supply one: on this rig an extrapolated R₁ off an unclosed arc is a median
    **2.752×** over-estimate, so a ceiling built from it would sit *below* the truth.
    """

    def test_engine_an_open_arc_reports_a_ceiling_not_a_fitted_value(self):
        report = _ladder(1e8)
        arc = report.fit.arc_closure
        assert arc.state == "open"
        assert arc.phase_low_deg < -60.0          # not the mild-open exemption
        sigma = report.sigma
        # ``is_bound`` rather than ``== "bound"``: this rung's phase floor is
        # extrapolated, so ``decide_report_mode`` had already said
        # ``bound_unqualified`` and refusal (a) must not overwrite that provenance —
        # it promotes a *value* to a bound and never re-labels a bound. ``is_bound``
        # is what the DataStore's ``sigma_is_bound`` column and every downstream
        # reader actually branch on.
        assert sigma.is_bound is True
        assert sigma.mode in ("bound", "bound_unqualified")
        assert sigma.upper_bound_basis == "admittance_ceiling"
        # (b) also fires here, and the bound survives it: the ceiling never needed
        # the fit, so removing the number does not remove the claim.
        assert report.fit.success is False
        assert sigma.R_reported_ohm != sigma.R_reported_ohm
        # THE DIRECTION. The margin is the measured ~0.01 % overshoot an ideal R∥C
        # produces after fixture correction, not a fudge factor.
        assert CELL.sigma(1e8) <= sigma.upper_bound * (1 + 1e-3)
        assert "arc did not close in band" in " ".join(report.quality.issues)

    def test_engine_the_ceiling_can_be_exceeded(self):
        """Check the check (``SUBAGENT_RULES`` §3.1): the inequality must be able to fail.

        A ceiling of ``inf`` — or a NaN slipping through the comparison — would pass
        the direction assertion above for every σ ever fabricated, so the assertion
        would certify nothing. A film a thousand times more conductive than this
        spectrum's own admittance allows must break it.
        """
        ceiling = _ladder(1e8).sigma.upper_bound
        assert np.isfinite(ceiling) and ceiling > 0
        fabricated = CELL.sigma(1e8 / 1000.0)
        assert not (fabricated <= ceiling * (1 + 1e-3))

    def test_engine_an_unknown_arc_state_is_not_refused(self):
        """*Could not judge* is not *judged open* (``SUBAGENT_RULES`` §3.1(a)).

        ``stuck_instrument`` reports one constant impedance, so ``arc_closure``
        cannot locate a peak and answers ``UNKNOWN`` with the reason "degenerate
        sweep". Refusal (a) must leave it alone — the row is then refused, or not, on
        whatever else the engine finds, and never on a closure verdict that was never
        reached. (``pure_series_rc`` answers the same question and costs 78 s in this
        file by its own note above; this fixture costs ~2 s.)
        """
        import structlog

        with structlog.testing.capture_logs() as logs:
            report = _refusal_report(as_eis_result(*stuck_instrument()))
        assert report.fit.arc_closure.state == "unknown"
        assert report.sigma.upper_bound_basis != "admittance_ceiling"
        # The direct pin: (a) did not run. Asserting only on the basis would stay
        # green if the trigger widened to ``state != CLOSED`` and the loss ceiling
        # happened to win the min() anyway — a check that cannot fail
        # (``SUBAGENT_RULES`` §3.1(e)).
        assert not [e for e in logs if e["event"] == "eis_arc_open_bound"]

    def test_engine_a_closed_arc_still_returns_a_fitted_value(self):
        """Positive control, and deliberately **not** the 7e6 ladder rung.

        With a ``CellConstant`` in hand every rung of that ladder already reports
        ``bound_unqualified`` before any of this lands — that is
        ``decide_report_mode``'s phase-headroom verdict against this rig's floor and
        has nothing to do with the arc, so it cannot discriminate a forced bound from
        an ordinary one. ``reference_spectrum`` carries a CPE limb, closes its arc and
        reports ``value``.
        """
        report = _reference(R_bulk=1e6)
        assert report.fit.arc_closure.state == "closed"
        assert report.fit.success is True
        assert report.sigma.mode == "value"
        assert report.sigma.is_bound is False
        assert report.sigma.upper_bound_basis != "admittance_ceiling"
        assert abs(report.sigma.R_reported_ohm - 1e6) / 1e6 < 0.01

    def test_engine_a_noisy_closed_arc_is_not_refused(self):
        """Negative control: a real-shaped spectrum with a closed arc stays a value.

        Deliberately **not** ``_debye_sweep(1e4)``, which ``gate_valley_feature``
        blocks outright (an ideal single arc has no interior −Z″ minimum), so it could
        not be run in both flag states.
        """
        for enabled in (False, True):
            report = _reference(R_bulk=1e6, noise_pct=2.0, seed=7, enabled=enabled)
            assert report.fit.success is True, enabled
            assert report.fit.R1 == report.fit.R1, enabled
            assert report.sigma.upper_bound_basis != "admittance_ceiling", enabled
            assert "undetermined fit" not in str(
                getattr(report.fit, "error_msg", "") or ""), enabled


class TestBothRefusalsRunOutsideTheGateFlag:
    """``[eis.gates] enabled`` must not reach either refusal.

    Same reasoning as the empty-survivor refusal: an operator may choose to *observe*
    a verdict rather than enforce it, but nobody can choose to report an extrapolation
    as a reading, or a number whose error bar is larger than itself. Neither refusal
    arms the gate stack — the P4 ruling stands — and neither touches the fitter.
    """

    def test_refusal_a_fires_identically_in_both_flag_states(self):
        """``reference_spectrum(R_bulk=2e4)`` is the fixture that can carry this.

        Measured at HEAD: it is admitted in **both** flag states (the CPE limb gives
        ``gate_valley_feature`` its interior minimum), fits ``R₁ = 2.0e4`` with
        ``SE ≪ |R|``, and its arc is open at ``phase_low_deg = −66.9°`` — past the
        −60° mildness exemption. Before this refusal it reported ``mode='value'``.

        The ``_debye_sweep`` ladder **cannot** be used here: with ``enabled=True``
        every rung of it, the good ones included, is refused by ``gate_valley_feature``
        at the R18 early return, so ``fit`` is ``None`` and no post-fit refusal can
        fire at all.
        """
        import structlog

        seen = []
        for enabled in (False, True):
            with structlog.testing.capture_logs() as logs:
                report = _reference(R_bulk=2e4, enabled=enabled)
            assert report.fit is not None, enabled          # the premise, checked
            assert report.fit.arc_closure.state == "open", enabled
            assert report.fit.arc_closure.phase_low_deg < -60.0, enabled
            # ``== "bound"`` and not merely ``is_bound`` here, and that IS the
            # discriminator: this fixture's floor is measured, so before refusal (a)
            # it reported ``mode='value'``. The promotion is the whole observation.
            assert report.sigma.mode == "bound", enabled
            assert report.sigma.is_value is False, enabled
            # (a) alone: it demotes the CLAIM, never the fit.
            assert report.fit.success is True, enabled
            assert report.fit.R1 == report.fit.R1, enabled
            assert [e for e in logs if e["event"] == "eis_arc_open_bound"], enabled
            seen.append((report.sigma.mode, report.sigma.upper_bound,
                         report.sigma.upper_bound_basis, report.fit.R1))
        assert seen[0] == seen[1], seen

    def test_refusal_b_never_comes_back_weaker_when_the_gates_enforce(self):
        """The one-sided pin, and why it is one-sided rather than an equality.

        No synthetic fixture found is *both* gate-admitted under ``enabled=True`` *and*
        collapsed enough to trip ``SE ≥ |R|``: the two come from the same physics — the
        relaxation corner leaving the band — and the Front-1 gates refuse first. So the
        property pinned is the one that would actually be lost if the refusal read the
        flag: enforcing must never turn a refused rung back into a determined value.
        """
        for r_ohms in (1e7, 2e7, 1e8):
            observing, enforcing = _ladder(r_ohms), _ladder(r_ohms, enabled=True)
            assert observing.fit.success is False, r_ohms
            assert observing.sigma.is_value is False, r_ohms
            assert enforcing.fit is None or enforcing.fit.success is False, r_ohms
            assert enforcing.sigma.is_value is False, r_ohms

    def test_the_gate_verdict_still_obeys_the_flag_even_though_the_refusals_do_not(self):
        """The boundary, stated as the empty-survivor section states it.

        Dropping ``enabled`` from the refusals must not drop it from the *policy*:
        ``reduce_gates`` still downgrades a would-be REJECT to SUSPECT under
        observation, and that is untouched.
        """
        observing = _ladder(1e8)
        assert observing.quality.verdict is Verdict.SUSPECT
        assert "gates observing only" in observing.quality.issues
        assert _ladder(1e8, enabled=True).quality.verdict is Verdict.REJECT


# ── Regime-aware σ, slice 1: with ``[eis] regime_aware`` off, nothing reported moves ──
#
# Three layers. The HEAD golden (captured from pre-slice source, pinned inputs) is the
# hard requirement but lives under the gitignored ``tests/data/`` and skips without it;
# the in-process pair below needs nothing on disk — flag-off against classification
# disabled outright, which is the pre-slice engine by construction — and the forced-A
# pair is its positive control.


def _pre_slice(sigma) -> dict:
    """Every field the classifier does not write. ``judgement`` is the classifier's too:
    with classification disabled it reads ``unscreened`` (admission item 2)."""
    import dataclasses

    return {f.name: getattr(sigma, f.name) for f in dataclasses.fields(sigma)
            if not f.name.startswith(("regime", "judgement"))}


def _nan_equal(a: dict, b: dict) -> set:
    def same(x, y):
        return x == y or (isinstance(x, float) and isinstance(y, float)
                          and x != x and y != y)
    return {k for k in a if not same(a[k], b[k])}


def _regime_run(eis, *, flag: bool, ch: int = 15):
    from softae.analysis.eis.regime_route import RegimeSettings
    from tests.eis_regime_golden import golden_inputs

    return analyze_spectrum(eis, **golden_inputs(ch),
                            regime=RegimeSettings(enabled=flag))


@pytest.fixture()
def forced_a(monkeypatch):
    """Every spectrum classifies A — with an A synthetic's own verdict."""
    from softae.analysis.eis import regime as regime_mod
    from tests import eis_regime_synthetic as syn

    Z = syn.regime_a_rs("inband", 3e3, 0.7, 1.0, 1e4, 1e5, 5e-6, False, seed=31)
    verdict = regime_mod.classify_regime(syn.RIG_F, Z)
    assert verdict.is_a
    monkeypatch.setattr(regime_mod, "classify_regime", lambda *_a, **_k: verdict)
    return verdict


def _b_spectrum():
    from tests import eis_regime_synthetic as syn

    return syn.as_eis(syn.RIG_F, next(iter(syn.step1_regime_b()))[1])


def test_analyze_spectrum_regime_flag_off_ignores_verdict(monkeypatch, forced_a):
    eis = _b_spectrum()
    forced = _regime_run(eis, flag=False)
    assert forced.sigma.regime == "A" and forced.sigma.regime_active is False
    _disable_classification(monkeypatch)
    baseline = _regime_run(eis, flag=False)
    assert baseline.sigma.regime == ""
    assert _nan_equal(_pre_slice(forced.sigma), _pre_slice(baseline.sigma)) == set()
    assert forced.fitter == baseline.fitter


def test_analyze_spectrum_regime_flag_on_forced_a_changes_report(forced_a):
    """POSITIVE CONTROL for the test above: the same forced A, flag ON, moves the report."""
    eis = _b_spectrum()
    off, on = _regime_run(eis, flag=False), _regime_run(eis, flag=True)
    assert on.sigma.regime_active is True
    assert _nan_equal(_pre_slice(off.sigma), _pre_slice(on.sigma)) != set()


def _disable_classification(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("classification disabled: the pre-slice engine")

    monkeypatch.setattr("softae.analysis.eis.regime.classify_regime", boom)


def test_analyze_spectrum_regime_flag_off_matches_in_process_baseline(monkeypatch):
    """Fresh-clone protection: real verdicts (A value, A unavailable, B), flag off, against
    the engine with classification disabled — the pre-slice engine by construction."""
    from tests import eis_regime_synthetic as syn

    picks = [syn.regime_a_rs("inband", 3e3, 0.7, 1.0, 0.0, 1e5, 0.0, False, seed=500),
             syn.regime_a_rs("compressed", 1.5e5, 0.6, 0.85, 1e5, 1e5, 20e-6, True,
                             seed=503),
             next(iter(syn.step1_regime_b()))[1]]
    reports = [_regime_run(syn.as_eis(syn.RIG_F, Z), flag=False) for Z in picks]
    assert [r.sigma.regime for r in reports] == ["A", "A", "B"]
    _disable_classification(monkeypatch)
    for Z, rep in zip(picks, reports):
        base = _regime_run(syn.as_eis(syn.RIG_F, Z), flag=False)
        assert base.sigma.regime == ""
        assert _nan_equal(_pre_slice(rep.sigma), _pre_slice(base.sigma)) == set()
        assert (rep.fitter, rep.quality.issues) == (base.fitter, base.quality.issues)


def test_analyze_spectrum_regime_flag_off_matches_head_goldens(monkeypatch):
    """The hard requirement: every pre-slice field byte-identical to the golden (pinned inputs).

    Captured by ``docs/SubAgent docs/evidence_regime_slice1/capture_goldens.py`` against
    pre-slice source; re-captured 2026-12-03 for the ``K·tan(δ*+ε)·ω·C`` loss ceiling
    through this test's own path, the pre-slice field set kept, with only
    ``sigma.upper_bound`` and the ``ceiling_below_fit`` issue text moving (11 of 22 rows).
    Re-running the capture script as-is would record every *current* sigma field.
    Skips on a fresh clone (``tests/data/`` is gitignored).
    """
    import json

    from softae.config import loader
    from tests import eis_regime_golden as golden

    if not golden.OUT.exists():
        pytest.skip(f"HEAD goldens absent: {golden.OUT} (tests/data/ is gitignored)")
    rows = json.loads(golden.OUT.read_text(encoding="utf-8"))["rows"]
    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    from softae.analysis.eis.regime_route import RegimeSettings

    corpus = golden.corpus()
    assert {name for name, _, _ in corpus} == set(rows)
    for name, eis, ch in corpus:
        report = golden.run_one(eis, ch, regime=RegimeSettings(enabled=False))
        assert golden.record(report, list(rows[name]["sigma"])) == rows[name], name


def test_analyze_spectrum_regime_b_armed_flag_off_matches_head_goldens(monkeypatch):
    """Slice 2's rollback, on the same golden: ``regime_aware`` off disarms the regime-B
    route even with ``regime_b`` on and a C_cell passed — every HEAD field byte-identical.
    The B shadow still runs (on the B fixtures), so the route was reached, not skipped."""
    import json

    from softae.config import loader
    from tests import eis_regime_golden as golden

    if not golden.OUT.exists():
        pytest.skip(f"HEAD goldens absent: {golden.OUT} (tests/data/ is gitignored)")
    rows = json.loads(golden.OUT.read_text(encoding="utf-8"))["rows"]
    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    from softae.analysis.eis.regime_route import RegimeSettings

    shadowed = 0
    for name, eis, ch in golden.corpus():
        report = golden.run_one(eis, ch, regime=RegimeSettings(enabled=False, regime_b=True),
                                cell_capacitance=2.5e-10)
        assert golden.record(report, list(rows[name]["sigma"])) == rows[name], name
        assert report.sigma.regime_active is False, name
        shadowed += report.sigma.regime_b_mode not in ("", "unavailable")
    assert shadowed >= 2          # synth_B_0 and rung3b ch1/ch3 run the fit in shadow


# ── The deciding headroom decision rides on the report (floor_provenance_persist) ──
#
# The floor ``data_store`` persists must be the one the label was judged against and the
# one ``sigma.phase_headroom`` was divided by. On a taken regime-A route that is the
# plateau decision, not the sweep's.


def _a_compressed(*, flag: bool):
    """``synth_A_compressed_2`` on the committed per-impedance envelope: the one golden A
    where the plateau and the sweep decisions differ in BOTH halves of the ratio — the
    headroom and the floor (measured 2026-12-03). On the default single-anchor envelope
    every golden A gives the two decisions one headroom, so no test there could tell
    which decision was carried."""
    from pathlib import Path

    from softae.analysis.eis.calibration import load_calibration
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn

    name, f, Z = golden.synthetic_corpus()[2]
    assert name == "synth_A_compressed_2"
    cal = load_calibration("mux16", root=Path(__file__).resolve().parents[1]
                           / "calibration" / "eis")
    return analyze_spectrum(syn.as_eis(f, Z), **{**golden.golden_inputs(15),
                                                 "envelope": cal.envelope()},
                            regime=RegimeSettings(enabled=flag))


def test_analyze_spectrum_regime_a_taken_headroom_is_plateau_decision():
    report = _a_compressed(flag=True)
    s, h = report.sigma, report.headroom

    assert s.regime_active and s.regime == "A", "premise: the A route is taken"
    assert report.headroom_source == "regime_a_plateau"
    assert s.phase_headroom == h.headroom
    assert (s.numerator_f_hz, s.headroom_window) == (h.numerator_f_hz, h.window)
    # POSITIVE CONTROL: the sweep decision (flag off, same survivors) differs in both
    # halves, so carrying it instead would break the equality above.
    sweep = _a_compressed(flag=False).headroom
    assert s.unrouted.phase_headroom == sweep.headroom != h.headroom
    assert sweep.floor_tand != h.floor_tand


def test_analyze_spectrum_regime_a_sweep_decision_carried_breaks_pairing(monkeypatch):
    """The control run live: drop the deciding decision the route hands back and the
    report falls back to the sweep's, whose headroom is NOT the one the label divided by."""
    from softae.analysis.eis import engine as engine_mod

    real = engine_mod._regime_report

    def _no_plateau(*args, **kwargs):
        return (*real(*args, **kwargs)[:3], None)

    monkeypatch.setattr(engine_mod, "_regime_report", _no_plateau)
    report = _a_compressed(flag=True)

    assert report.headroom_source == "sweep" and report.sigma.regime_active
    assert report.sigma.phase_headroom != report.headroom.headroom


def _a_inband():
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn

    name, f, Z = golden.synthetic_corpus()[0]
    assert name == "synth_A_inband_0"
    return syn.as_eis(f, Z)


def test_analyze_spectrum_regime_a_flag_off_headroom_is_sweep():
    report = _regime_run(_a_inband(), flag=False)

    assert report.sigma.regime == "A" and not report.sigma.regime_active
    assert report.headroom_source == "sweep"
    assert report.sigma.phase_headroom == report.headroom.headroom


def _b_two_feature(monkeypatch, *, regime_b: bool):
    """The synthetic two-feature film through the gated engine; ``regime_b`` armed here only."""
    from softae.config import loader
    from tests import eis_regime_golden as golden
    from tests import eis_regime_synthetic as syn
    from tests import eis_two_feature_synthetic as tf

    monkeypatch.setattr(loader, "load", lambda *a, **k: {})
    eis = syn.as_eis(*tf.spectrum(tf.TwoFeature(), seed=1))
    return analyze_spectrum(eis, **golden.golden_inputs(15), cell_capacitance=tf.C_CELL,
                            regime=RegimeSettings(enabled=True, regime_b=regime_b))


def test_analyze_spectrum_regime_b_taken_headroom_none_source_regime_b(monkeypatch):
    """F3: a taken B route's label is ``regime_b_route``'s outcome, which reads no phase
    floor, so the report carries no floor decision and names the route as the source —
    never the sweep's floor beside a label the sweep did not decide."""
    from softae.analysis.eis.observation import FLOOR_PROVENANCE_FIELDS, bound_provenance
    from softae.analysis.eis.report import HEADROOM_REGIME_B, REGIME_B_FILM_ARC

    on = _b_two_feature(monkeypatch, regime_b=True)
    off = _b_two_feature(monkeypatch, regime_b=False)

    assert on.sigma.regime_active and on.sigma.R_basis == REGIME_B_FILM_ARC, "premise"
    assert (on.headroom, on.headroom_source) == (None, HEADROOM_REGIME_B)
    p = bound_provenance(on)
    assert p["floor_source"] == HEADROOM_REGIME_B
    assert all(p[k] is None for k in FLOOR_PROVENANCE_FIELDS if k != "floor_source")
    # CONTROL: the same spectrum, route not taken, still carries the sweep decision.
    assert not off.sigma.regime_active
    assert off.headroom_source == "sweep" and off.headroom is not None
    assert bound_provenance(off)["tand_floor"] == off.headroom.floor_tand


def test_analyze_spectrum_legacy_engine_headroom_none():
    report = analyze_spectrum(_a_inband(), cell=CellConstant(
        L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015, thickness_method="predicted"),
        engine="legacy")

    assert report.engine == "legacy"
    assert (report.headroom, report.headroom_source) == (None, "")


def test_spectrum_report_headroom_excluded_from_equality():
    """``HeadroomDecision`` carries NaNs: report equality must not move with it."""
    from softae.analysis.eis.report import HeadroomDecision

    nan = HeadroomDecision("bound_unqualified", True, float("nan"))
    a = SpectrumReport(engine="gated", headroom=nan)
    assert a == SpectrumReport(engine="gated", headroom=None)
