"""The pre-registered decision rule, verified before any data exists.

Every test here runs against **hand-built records**, which is the point: a
validation whose success criterion is chosen after the data arrives proves
nothing, so the arithmetic that will judge the rig is pinned first.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from softae.tools import eis_validate_report as R
from tests.project_guard import EMPTY_VALUES, exit_code, install_store_guard

# ── Builders ─────────────────────────────────────────────────────────────────

def _record(
    *,
    measurement_id: int = 1,
    channel: int = 18,
    arm: str = R.ARM_REFERENCE,
    cell: str = "18:30:25:1",
    sigma: float | None = 1e-6,
    sigma_is_bound: bool = False,
    r1: float | None = None,
    verdict: str = "",
    arc_state: str = "closed",
    band: float | None = 1.5,
    band_min: float = 1.0,
    apex_hz: float | None = 30.0,
    f_lo_hz: float = 6.475,
    seconds: float = 17.5,
    gate_verdict: str | None = "accept",
    gate_log: list | None = None,
    hold_certified: str = "settled",
    excursion: bool = False,
    mock: bool = False,
    segmented: bool = False,
) -> R.SweepRecord:
    params = {
        "eis_validation_name": "v",
        "eis_validation_arm": arm,
        "eis_validation_cell": cell,
        "eis_validation_hold_epoch": 1,
        "eis_validation_hold_certified": hold_certified,
        "eis_validation_hold_excursion": excursion,
        "eis_validation_arc_state": arc_state,
        "eis_validation_band_below_apex_decades": band,
        "eis_validation_band_min_decades": band_min,
        "eis_validation_apex_hz": apex_hz,
        "eis_validation_f_lo_hz": f_lo_hz,
        "eis_validation_mock": mock,
        "eis_scout_verdict": verdict,
    }
    if segmented:
        params["eis_sweep"] = "segmented"
    return R.SweepRecord(
        measurement_id=measurement_id, run_id="run", channel=channel,
        timestamp="2026-08-19T00:00:00", seconds=seconds, params=params,
        sigma=sigma, sigma_is_bound=sigma_is_bound, r1_ohm=r1,
        gate_verdict=gate_verdict, gate_log=gate_log or [],
        fit_arc_state=arc_state,
    )


def _treatment_cell(
    index: int, *, d_scout: float, d_adaptive: float, **kwargs
) -> list[R.SweepRecord]:
    """One TREATMENT cell whose deviations are exactly as asked, in decades."""
    cell, channel = f"{index}:30:25:1", index
    sigma_ref = 1e-6
    return [
        _record(measurement_id=index * 10, channel=channel, cell=cell,
                arm=R.ARM_REFERENCE, sigma=sigma_ref, seconds=120.42,
                arc_state="closed", band=1.5, apex_hz=30.0, f_lo_hz=1.351),
        _record(measurement_id=index * 10 + 1, channel=channel, cell=cell,
                arm=R.ARM_SCOUT, sigma=sigma_ref * 10 ** d_scout,
                verdict="extend_low", seconds=17.5, arc_state="open",
                band=0.2, f_lo_hz=6.475, **kwargs),
        _record(measurement_id=index * 10 + 2, channel=channel, cell=cell,
                arm=R.ARM_FOLLOW_UP, sigma=sigma_ref * 10 ** d_adaptive,
                seconds=37.19, arc_state="closed", band=1.2, f_lo_hz=3.912),
    ]


def _control_cell(index: int, *, d_scout: float = 0.0) -> list[R.SweepRecord]:
    cell, channel = f"{index}:30:25:1", index
    return [
        _record(measurement_id=index * 10, channel=channel, cell=cell,
                arm=R.ARM_REFERENCE, sigma=1e-6, seconds=120.42, f_lo_hz=1.351),
        _record(measurement_id=index * 10 + 1, channel=channel, cell=cell,
                arm=R.ARM_SCOUT, sigma=1e-6 * 10 ** d_scout, verdict="ok",
                seconds=17.5, f_lo_hz=6.475),
    ]


def _controls(count: int) -> list[R.SweepRecord]:
    return [r for i in range(90, 90 + count)
            for r in _control_cell(i, d_scout=0.01)]


def _cells(records):
    return R.assemble_cells(records)


# ── D1-D2: what "improvement" means ──────────────────────────────────────────

def test_improvement_is_absolute_deviation_reduction():
    cell = _cells(_treatment_cell(1, d_scout=-0.30, d_adaptive=-0.05))[0]
    assert cell.delta_scout() == pytest.approx(-0.30, abs=1e-9)
    assert cell.delta_adaptive() == pytest.approx(-0.05, abs=1e-9)
    # Moving TOWARD the reference is positive, whichever side it started on.
    assert cell.improvement() == pytest.approx(0.25, abs=1e-9)


def test_improvement_is_negative_when_adaptive_moves_further_away():
    cell = _cells(_treatment_cell(1, d_scout=-0.05, d_adaptive=-0.30))[0]
    assert cell.improvement() == pytest.approx(-0.25, abs=1e-9)


def test_control_cells_have_identically_zero_improvement():
    """Not approximately: the adaptive row IS the scout row, the same object."""
    cell = _cells(_control_cell(2, d_scout=0.02))[0]
    assert cell.population == R.CONTROL
    assert cell.adaptive is cell.scout
    assert cell.improvement() == 0.0


# ── Populations ──────────────────────────────────────────────────────────────

def test_population_partition_matches_the_apex_windows():
    records = (
        _control_cell(3)                                        # apex high
        + _treatment_cell(4, d_scout=-0.2, d_adaptive=-0.05)     # ref closed
    )
    # An extend_low cell whose reference did NOT reach a decade past its apex.
    records += [
        _record(measurement_id=500, channel=5, cell="5:30:25:1",
                arm=R.ARM_REFERENCE, arc_state="closed", band=0.6,
                apex_hz=5.34, f_lo_hz=1.351),
        _record(measurement_id=501, channel=5, cell="5:30:25:1",
                arm=R.ARM_SCOUT, verdict="extend_low", arc_state="open",
                band=0.0, f_lo_hz=6.475),
    ]
    populations = {c.channel: c.population for c in _cells(records)}
    assert populations == {3: R.CONTROL, 4: R.TREATMENT, 5: R.UNRESOLVED}


def test_reference_valid_needs_band_not_merely_a_closed_state():
    """`state == closed` is an apex inside the window; it is not a decade of band."""
    closed_but_shallow = _record(arc_state="closed", band=0.6, band_min=1.0)
    assert closed_but_shallow.arc_closed is True
    assert closed_but_shallow.reference_valid is False
    assert _record(arc_state="closed", band=1.2).reference_valid is True
    assert _record(arc_state="open", band=1.2).reference_valid is False


def test_verdicts_adaptive_declines_to_act_on_are_excluded():
    for verdict in ("no_arc", "no_data", "extend_high"):
        records = [
            _record(measurement_id=1, arm=R.ARM_REFERENCE),
            _record(measurement_id=2, arm=R.ARM_SCOUT, verdict=verdict),
        ]
        assert _cells(records)[0].population == R.EXCLUDED


def test_open_arc_reference_never_yields_an_accuracy_number():
    """UNRESOLVED cells carry no deviation into any accuracy table."""
    unresolved = [
        _record(measurement_id=600, channel=6, cell="6:30:25:1",
                arm=R.ARM_REFERENCE, sigma=1e-6, arc_state="closed", band=0.4,
                apex_hz=4.0, f_lo_hz=1.351),
        _record(measurement_id=601, channel=6, cell="6:30:25:1",
                arm=R.ARM_SCOUT, sigma=1e-4, verdict="extend_low",
                arc_state="open", band=0.0, f_lo_hz=6.475),
    ]
    records = unresolved + _treatment_cell(7, d_scout=-0.2, d_adaptive=-0.1)
    payload = R.build_payload(records, _cells(records), {},
                              R.evaluate(_cells(records)))
    # The 2-decade UNRESOLVED deviation would dominate any median it entered.
    assert payload["deviation"]["delta_scout"]["n"] == 1
    assert payload["deviation"]["delta_scout"]["median"] == pytest.approx(-0.2)
    assert payload["populations"][R.UNRESOLVED] == ["6:30:25:1"]


# ── D3-D4 and the thresholds ─────────────────────────────────────────────────

def _nine_treatment(improvements: list[float]) -> list[R.SweepRecord]:
    records: list[R.SweepRecord] = []
    for i, gain in enumerate(improvements, start=10):
        records += _treatment_cell(i, d_scout=-0.40, d_adaptive=-(0.40 - gain))
    return records + _drift_row()


def _drift_row(delta: float = 0.0) -> list[R.SweepRecord]:
    """A held drift check. Without one H3 is UNEVALUABLE and every outcome is
    INSUFFICIENT -- which is the intended routing, pinned separately below."""
    return [_record(measurement_id=999, channel=10, cell="10:30:25:1",
                    arm=R.ARM_REFERENCE_END, sigma=1e-6 * 10 ** delta,
                    seconds=120.42)]


def test_d1_passes_at_the_threshold_and_fails_below_it():
    at = R.evaluate(_cells(_nine_treatment([0.10] * 6)), min_treatment=6)
    below = R.evaluate(_cells(_nine_treatment([0.09] * 6)), min_treatment=6)
    assert _status(at, "D1") == R.PASS
    assert _status(below, "D1") == R.FAIL


def test_d2_sign_consistency_rejects_a_two_cell_median():
    """A large median carried by 2 of 9 cells is a tail, not an offset."""
    gains = [0.60, 0.60] + [-0.01] * 7
    verdict = R.evaluate(_cells(_nine_treatment(gains)), min_treatment=6)
    assert _status(verdict, "D2") == R.FAIL


def test_d3_noise_floor_failure_yields_insufficient_not_no_go():
    records = _nine_treatment([0.30] * 6) + _control_cell(90, d_scout=0.20)
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "D3") == R.FAIL
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_d4_reports_an_inverted_sign_without_auto_failing():
    """A positive median Delta_scout is a flag; D1-D3 still decide the outcome."""
    records = [
        r for i in range(10, 16)
        for r in _treatment_cell(i, d_scout=+0.40, d_adaptive=+0.10)
    ] + _controls(20) + _drift_row()
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "D4") == R.FAIL
    assert _status(verdict, "D1") == R.PASS
    # Not NO-GO: an inverted sign downgrades to CONDITIONAL GO and demands prose.
    assert verdict.outcome == R.OUTCOME_CONDITIONAL_GO
    assert any("INVERTED" in reason for reason in verdict.reasons)


def test_offset_and_scatter_are_reported_separately():
    """No RMS anywhere: a wide-scatter zero median must not look like a small offset."""
    spread = R.describe([-0.5, -0.1, 0.0, 0.1, 0.5])
    assert spread.median == pytest.approx(0.0)
    assert spread.mad == pytest.approx(0.1)
    assert spread.iqr == pytest.approx(0.2)
    assert (spread.minimum, spread.maximum) == (-0.5, 0.5)
    assert (spread.n_positive, spread.n_negative, spread.n_zero) == (2, 2, 1)
    assert not hasattr(spread, "rms")
    assert "rms" not in json.dumps(spread.as_dict()).lower()


# ── Vetoes ───────────────────────────────────────────────────────────────────

def test_gate_regression_vetoes_a_passing_primary():
    records = _nine_treatment([0.30] * 6) + _control_cell(90, d_scout=0.01)
    for row in records:
        if row.arm == R.ARM_FOLLOW_UP and row.channel == 10:
            row.gate_verdict = "reject"
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "D1") == R.PASS
    assert verdict.outcome == R.OUTCOME_NO_GO
    assert any(v.startswith("V1") for v in verdict.vetoes)


def test_segmented_follow_up_failing_a_gate_the_scout_passed_vetoes():
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    records[1].gate_log = [{"gate": "hf_inductive", "passed": True}]
    records[2].gate_log = [{"gate": "hf_inductive", "passed": False}]
    records[2].params["eis_sweep"] = "segmented"
    vetoes = R.evaluate_vetoes(_cells(records))
    assert any(v.startswith("V2") and "hf_inductive" in v for v in vetoes)


# ── Gate log: "passed" is not the whole story ────────────────────────────────
#
# `GateResult.checked` (analysis/eis/gates.py) splits a fail-open placeholder
# from a verdict: a gate that could not evaluate its criterion serialises as
# `passed=True, checked=False`. Reading `passed` alone counts it as a pass.

def _log(gate: str, **fields) -> list[dict]:
    return [{"gate": gate, "severity": "flag", "detail": "", "n_dropped": 0,
             **fields}]


def test_passed_gates_excludes_a_gate_that_could_not_check():
    """The defect itself: fail-open is not a pass."""
    row = _record(gate_log=_log("cap_flatness", passed=True, checked=False))
    assert "cap_flatness" not in row.passed_gates()
    assert row.unchecked_gates() == {"cap_flatness"}
    assert row.failed_gates() == set()


def test_passed_gates_keeps_a_checked_pass():
    row = _record(gate_log=_log("cap_flatness", passed=True, checked=True))
    assert row.passed_gates() == {"cap_flatness"}
    assert row.unchecked_gates() == set()


def test_passed_gates_keeps_a_row_written_before_the_checked_field_existed():
    """The third state, decided rather than defaulted.

    An absent ``checked`` is not ``checked=True``; it is a row whose writer had
    no such concept. Its ``passed=True`` keeps its historical meaning here --
    dropping it would empty the set for the whole stored corpus -- and the
    absence stays visible instead of being folded into the pass.
    """
    row = _record(gate_log=_log("cap_flatness", passed=True))
    assert row.passed_gates() == {"cap_flatness"}
    assert row.unchecked_gates() == set()
    assert not row.gate_log_distinguishes_unchecked


def test_gate_log_distinguishes_unchecked_only_when_every_entry_records_it():
    checked_era = _record(gate_log=_log("a", passed=True, checked=True)
                          + _log("b", passed=False, checked=True))
    mixed = _record(gate_log=_log("a", passed=True, checked=True)
                    + _log("b", passed=True))
    assert checked_era.gate_log_distinguishes_unchecked
    assert not mixed.gate_log_distinguishes_unchecked
    # An empty log reports no unchecked gates because nothing was RECORDED,
    # which must not read like "nothing was unchecked".
    assert not _record(gate_log=[]).gate_log_distinguishes_unchecked


def test_the_three_gate_sets_partition_a_checked_era_log():
    row = _record(gate_log=_log("ran_and_passed", passed=True, checked=True)
                  + _log("ran_and_failed", passed=False, checked=True)
                  + _log("could_not_check", passed=True, checked=False))
    passed, failed, unchecked = (
        row.passed_gates(), row.failed_gates(), row.unchecked_gates())
    assert passed == {"ran_and_passed"}
    assert failed == {"ran_and_failed"}
    assert unchecked == {"could_not_check"}
    assert not (passed & failed) and not (passed & unchecked)
    assert not (failed & unchecked)
    assert passed | failed | unchecked == {
        "ran_and_passed", "ran_and_failed", "could_not_check"}


def test_the_reader_matches_what_the_gate_module_actually_writes():
    """Read the writer's own shape, not a hand-typed guess at it.

    A fixture invented here would test this reader against a dict production
    never emits. ``GateResult.unchecked(...).as_log_entry()`` is the exact
    payload that reaches ``gate_log_json``.
    """
    import numpy as np

    from softae.analysis.eis.gates import FLAG, GateResult

    entry = GateResult.unchecked(
        "relative_standard_error", FLAG, "covariance degenerate",
        np.ones(4, dtype=bool)).as_log_entry()
    assert entry["passed"] is True and entry["checked"] is False

    row = _record(gate_log=[entry])
    assert row.passed_gates() == set()
    assert row.unchecked_gates() == {"relative_standard_error"}


def test_a_gate_the_scout_could_not_check_does_not_veto_the_follow_up():
    """V2's consumer end: a baseline never established cannot be regressed from.

    The mirror of ``test_segmented_follow_up_failing_a_gate_the_scout_passed``:
    same log, same failure downstream, but the scout's entry is a fail-open
    placeholder rather than a verdict, so there is no pass to regress from.
    """
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    records[1].gate_log = _log("hf_inductive", passed=True, checked=False)
    records[2].gate_log = _log("hf_inductive", passed=False, checked=True)
    records[2].params["eis_sweep"] = "segmented"
    vetoes = R.evaluate_vetoes(_cells(records))
    assert not any(v.startswith("V2") for v in vetoes)


def test_a_narrower_follow_up_vetoes():
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    records[2].params["eis_validation_f_lo_hz"] = 20.0   # ABOVE the scout's 6.475
    vetoes = R.evaluate_vetoes(_cells(records))
    assert any(v.startswith("V3") for v in vetoes)


# ── Time budget ──────────────────────────────────────────────────────────────

def test_time_ratio_counts_the_scout_on_accepted_cells():
    """Omitting the accepted cells' scout time changes the ratio -- so it is counted."""
    records = (
        _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1) + _control_cell(2))
    cells = _cells(records)
    payload = R.build_payload(records, cells, {}, R.evaluate(cells))
    budget = payload["time_budget"]
    # scout 17.5 x 2 cells + one 37.19 follow-up, over scout 17.5 x 2.
    assert budget["sum_t_control_s"] == pytest.approx(35.0)
    assert budget["sum_t_adaptive_s"] == pytest.approx(72.19)
    honest = budget["sum_t_adaptive_s"] / budget["sum_t_control_s"]
    dishonest = 72.19 / 17.5          # control cell's scout dropped
    assert honest == pytest.approx(2.0626, abs=1e-3)
    assert dishonest != pytest.approx(honest)


def test_reference_cost_is_excluded_from_the_production_ratio():
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    cells = _cells(records)
    budget = R.build_payload(records, cells, {},
                             R.evaluate(cells))["time_budget"]
    assert budget["sum_t_reference_s"] == pytest.approx(120.42)
    assert budget["sum_t_reference_s"] not in (
        budget["sum_t_adaptive_s"], budget["sum_t_control_s"])
    assert budget["sum_t_adaptive_s"] == pytest.approx(17.5 + 37.19)


# ── Hold integrity ───────────────────────────────────────────────────────────

def test_h3_drift_failure_yields_insufficient():
    records = [r for r in _nine_treatment([0.30] * 6)
               if r.arm != R.ARM_REFERENCE_END]
    records += _control_cell(90, d_scout=0.01) + _drift_row(delta=0.4)
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "H3") == R.FAIL
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_settle_disabled_withholds_the_outcome():
    records = _nine_treatment([0.30] * 6) + _control_cell(90, d_scout=0.01)
    for row in records:
        row.params["eis_validation_hold_certified"] = "disabled"
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "H1") == R.FAIL
    assert verdict.outcome == R.OUTCOME_WITHHELD


def test_settle_ceiling_yields_insufficient_not_withheld():
    records = _nine_treatment([0.30] * 6) + _control_cell(90, d_scout=0.01)
    for row in records:
        row.params["eis_validation_hold_certified"] = "ceiling"
    assert R.evaluate(_cells(records), min_treatment=6).outcome == (
        R.OUTCOME_INSUFFICIENT)


def test_excursion_cells_are_excluded_and_the_count_is_printed():
    records = _nine_treatment([0.30] * 6) + _control_cell(90, d_scout=0.01)
    for row in records:
        if row.channel == 10:
            row.params["eis_validation_hold_excursion"] = True
    cells = _cells(records)
    payload = R.build_payload(records, cells, {}, R.evaluate(cells))
    assert payload["completeness"]["n_excluded_excursion_cells"] == 1
    assert payload["deviation"]["improvement"]["n"] == 5
    assert "EXCLUDED" in R.render(payload)


# ── Hold certification: marking rows without selecting any ───────────────────
#
# Survivor mode drops cells whose stillness could not be established, but D1-D4
# pick their populations by BAND, so a dropped cell's numbers still enter every
# accuracy table. That is the operator's decision and not an oversight: those
# numbers are what the production thresholds will later be calibrated from, and
# a row dropped here is a row that has to be re-earned on the rig. What was
# missing is that a reader could not tell which rows they were. Every test below
# pins a MARK and never a filter -- the anti-regression one pins that most
# directly, by comparing criterion for criterion against the same run certified.


def _stamp(records, word, channels=None):
    """Stamp *word* as the hold certification on every row, or only *channels*'."""
    for row in records:
        if channels is None or row.channel in channels:
            row.params["eis_validation_hold_certified"] = word
    return records


def test_cell_certification_is_read_from_the_rows_it_already_holds():
    """No second query and no new column: `SweepRecord.hold_certified` has always
    read the stamp out of `eis_params_json`; it simply never reached the cell."""
    cell = _cells(_stamp(_treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1),
                         "dropped_unevaluable"))[0]
    assert cell.certifications == ("dropped_unevaluable",)
    assert cell.certification == "dropped_unevaluable"
    assert cell.stillness_certified is False


def test_cell_survivor_stamp_counts_as_certified_and_the_drop_words_do_not():
    """A survivor is a cell the gate COULD speak for; the dropped ones are the
    cells it could not. Folding the two together would mark every row of a
    survivor run and erase the only distinction the mark exists to draw."""
    for word in ("settled", "survivors"):
        cell = _cells(_stamp(_treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1),
                             word))[0]
        assert cell.stillness_certified is True, word
    for word in ("ceiling", "not_evaluable", "disabled", "dropped_moving",
                 "dropped_unevaluable"):
        cell = _cells(_stamp(_treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1),
                             word))[0]
        assert cell.stillness_certified is False, word


def test_cell_with_no_stamp_at_all_is_unstamped_not_certified():
    """`undeclared is unknown, never empty` -- the house rule, applied here."""
    cell = _cells(_stamp(_treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1),
                         ""))[0]
    assert cell.certifications == ()
    assert cell.certification == R.UNSTAMPED
    assert cell.stillness_certified is False


def test_cell_mixed_certifications_within_one_cell_are_not_certified():
    """The stamp is per measurement, so one cell's rows can disagree.

    Every statistic a cell yields is a within-cell ratio ACROSS those rows, so
    one uncertified row is enough to make the ratio a comparison against a hold
    that was not certified: the weaker claim wins. Both words are kept, so the
    report can say which two disagreed rather than only that they did.
    """
    # `_treatment_cell` forwards **kwargs to the SCOUT row alone, so here the
    # reference and the follow-up stay `settled` and the scout does not.
    cell = _cells(_treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1,
                                  hold_certified="dropped_moving"))[0]
    assert cell.certifications == ("settled", "dropped_moving")
    assert cell.certification == "settled + dropped_moving"
    assert cell.stillness_certified is False


def test_uncertified_cells_enter_d1_to_d4_exactly_as_certified_ones_do():
    """**The anti-regression test.** A marker may not move a pre-registered
    verdict, so every criterion's threshold, status and observed value is
    identical with three TREATMENT cells uncertified -- and only H1's
    ``observed``, which merely LISTS the certification words the rows carry,
    differs at all.

    H1's *status* used to differ too, and that was the defect
    ``20260914T132645Z_eis_validate`` found: H1 is a BOARD-level check, so a
    board the settle gate certified ``settled`` outright stays certified when a
    few of its cells also carry a per-cell ``dropped_*`` stamp. Before the fix
    this run reported INSUFFICIENT off H1 alone, on a hold that held.
    """
    settled = _passing_run()
    marked = _stamp(_passing_run(), "dropped_unevaluable",
                    channels={10, 11, 12})
    a = R.evaluate(_cells(settled), min_treatment=6)
    b = R.evaluate(_cells(marked), min_treatment=6)
    assert [c.name for c in a.criteria] == [c.name for c in b.criteria]
    for x, y in zip(a.criteria, b.criteria):
        assert (x.threshold, x.status) == (y.threshold, y.status), x.name
        if not x.name.startswith("H1"):
            assert x.observed == y.observed, x.name
    assert a.vetoes == b.vetoes
    # ...and the numbers themselves: every cell still counted, both populations.
    certified = R.build_payload(settled, _cells(settled), {}, a)
    payload = R.build_payload(marked, _cells(marked), {}, b)
    assert payload["deviation"] == certified["deviation"]
    assert payload["noise_floor"] == certified["noise_floor"]
    assert payload["populations"] == certified["populations"]
    assert payload["deviation"]["improvement"]["n"] == 6
    # The mark reaches the report and nothing else: H1 passes on both runs, and
    # the drop word shows up only where H1 says WHAT the rows carried.
    assert _status(a, "H1") == R.PASS and _status(b, "H1") == R.PASS
    h1_b = next(c for c in b.criteria if c.name.startswith("H1"))
    assert "dropped_unevaluable" in h1_b.observed and "settled" in h1_b.observed
    assert a.outcome == R.OUTCOME_GO
    assert b.outcome == R.OUTCOME_GO


def test_survivor_run_marks_only_the_cells_the_gate_dropped():
    """The case the mark exists for: inside ONE run, survivors and dropped cells
    sit side by side in the same D tables and were indistinguishable."""
    records = _stamp(_passing_run(), "survivors")
    _stamp(records, "dropped_unevaluable", channels={10, 11})
    cells = _cells(records)
    assert [c.key for c in cells if not c.stillness_certified] == [
        "10:30:25:1", "11:30:25:1"]
    verdict = R.evaluate(cells, min_treatment=6)
    # H1 is untouched: `survivors` is not `settled`, so the verdict withholds
    # exactly as it did before any of this existed.
    assert _status(verdict, "H1") == R.FAIL
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT
    payload = R.build_payload(records, cells, {}, verdict)
    assert payload["certification"]["n_uncertified_cells"] == 2


def test_uncertified_rows_are_marked_in_the_report_as_retained_not_failed():
    records = _stamp(_passing_run(), "dropped_unevaluable",
                     channels={10, 11, 12})
    cells = _cells(records)
    report = R.render(R.build_payload(records, cells, {},
                                      R.evaluate(cells, min_treatment=6)))
    assert "3 of 26 cell(s) RETAINED UNCERTIFIED" in report
    assert "ch10   10:30:25:1" in report
    assert "TREATMENT   dropped_unevaluable" in report
    assert "RETAINED UNCERTIFIED: 3 of 6 TREATMENT cell(s) below" in report
    # The vocabulary says retained evidence, never an error or an exclusion.
    # Flattened, because the roster prose is wrapped to the block width.
    prose = " ".join(report.split())
    assert "numbers are KEPT in sections 4-8 ON PURPOSE" in prose
    assert "NOT a failure and NOT an exclusion" in prose
    # ...and the tag rides the printed rows themselves: three rescue-depth rows
    # in section 6 and the one drift-check row in section 2.
    assert report.count(R.UNCERTIFIED_MARK) == 4


def test_uncertified_count_is_stated_next_to_each_d_criterion():
    """`median over 11 cells, 3 of them uncertified` is a different claim from
    `median over 11 certified cells`, and only the count distinguishes them."""
    records = _stamp(_passing_run(), "dropped_unevaluable",
                     channels={10, 11, 12})
    verdict = R.evaluate(_cells(records), min_treatment=6)
    for name in ("D1", "D2", "D4"):
        note = next(c.note for c in verdict.criteria if c.name.startswith(name))
        assert "RETAINED UNCERTIFIED: 3 of 6 cell(s)" in note, name
        assert "dropped_unevaluable" in note, name
    # D3 is the CONTROL noise floor, and none of ITS cells were uncertified.
    d3 = next(c for c in verdict.criteria if c.name.startswith("D3"))
    assert d3.note == "no improvement below this floor can be believed"
    # The count survives the wrap into the rendered criteria block.
    payload = R.build_payload(records, _cells(records), {}, verdict)
    assert "RETAINED UNCERTIFIED: 3 of 6" in _criteria_block(R.render(payload))


def test_uncertified_partition_reaches_the_structured_output():
    """The stated purpose is later threshold calibration, so the partition must
    be recoverable from the JSON artifact without parsing console text."""
    records = _stamp(_passing_run(), "dropped_unevaluable",
                     channels={10, 11, 12})
    cells = _cells(records)
    payload = R.build_payload(records, cells, {},
                              R.evaluate(cells, min_treatment=6))
    block = payload["certification"]
    assert block["n_uncertified_cells"] == 3
    assert block["n_cells"] == 26
    assert block["by_certification"] == {"dropped_unevaluable": 3}
    assert block["uncertified_by_population"] == {R.CONTROL: 0, R.TREATMENT: 3}
    assert [e["channel"] for e in block["uncertified_cells"]] == [10, 11, 12]
    assert block["certified_still"] == ["settled", "survivors"]
    assert "RETAINED, NOT DROPPED" in block["policy"]
    # One bool per cell: what an offline analysis actually filters on.
    assert [c["cell"] for c in payload["cells"]
            if not c["stillness_certified"]] == [
        "10:30:25:1", "11:30:25:1", "12:30:25:1"]
    assert all(c["hold_certification"] == "dropped_unevaluable"
               for c in payload["cells"] if not c["stillness_certified"])
    assert payload["hold"]["uncertified_channels"] == ["10"]
    assert [e["cell"] for e in payload["mechanism"]["rescue_depth"]
            if not e["stillness_certified"]] == [
        "10:30:25:1", "11:30:25:1", "12:30:25:1"]
    # The whole block is JSON, not repr: `--out` writes it verbatim.
    assert json.loads(json.dumps(payload))["certification"] == block


def test_a_fully_certified_run_report_is_unchanged():
    """No marker anywhere, no note grew, and the outcome is the same GO."""
    records = _passing_run()
    cells = _cells(records)
    verdict = R.evaluate(cells, min_treatment=6)
    payload = R.build_payload(records, cells, {}, verdict)
    report = R.render(payload)
    assert "RETAINED UNCERTIFIED" not in report
    assert R.UNCERTIFIED_MARK not in report
    assert payload["certification"]["n_uncertified_cells"] == 0
    assert payload["certification"]["uncertified_cells"] == []
    notes = {c.name[:2]: c.note for c in verdict.criteria}
    assert notes["D1"] == ""
    assert notes["D2"] == "separates a real shift from a tail"
    assert notes["D3"] == "no improvement below this floor can be believed"
    assert notes["D4"].endswith("must be argued in prose.")
    assert verdict.outcome == R.OUTCOME_GO


# ── Mechanism ────────────────────────────────────────────────────────────────

def test_rescue_depth_separates_mechanism_limited_from_no_go():
    # The follow-up reaches barely anywhere against a deep requirement.
    short = _nine_treatment([0.0] * 6)
    for row in short:
        if row.arm == R.ARM_FOLLOW_UP:
            row.params["eis_validation_f_lo_hz"] = 6.0   # ~0.03 dec delivered
        if row.arm == R.ARM_REFERENCE:
            row.params["eis_validation_apex_hz"] = 14.0  # ~0.66 dec required
    limited = R.evaluate(_cells(short + _control_cell(90, d_scout=0.01)),
                         min_treatment=6)
    assert limited.outcome == R.OUTCOME_MECHANISM_LIMITED

    deep = _nine_treatment([0.0] * 6)
    for row in deep:
        if row.arm == R.ARM_FOLLOW_UP:
            row.params["eis_validation_f_lo_hz"] = 0.05  # far past what was asked
    no_go = R.evaluate(_cells(deep + _control_cell(90, d_scout=0.01)),
                       min_treatment=6)
    assert no_go.outcome == R.OUTCOME_NO_GO


def test_closure_discordance_is_reported_on_treatment():
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    cells = _cells(records)
    table = R.build_payload(records, cells, {},
                            R.evaluate(cells))["mechanism"]["closure_discordance"]
    assert table["open_closed"] == 1
    assert sum(table.values()) == 1


# ── sigma_is_bound, and the outcomes ─────────────────────────────────────────

def test_sigma_bound_rows_are_not_treated_as_missing():
    """A bound is informative about closure and uninformative about magnitude."""
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    records[2].sigma, records[2].sigma_is_bound = None, True
    records[2].r1_ohm = 1.0                       # would otherwise fall back to R1
    cell = _cells(records)[0]
    assert cell.delta_adaptive() is None          # excluded, not folded in
    assert cell.delta_scout() is not None
    payload = R.build_payload(records, _cells(records), {},
                              R.evaluate(_cells(records)))
    assert payload["sigma_bound_rows"] == [records[2].measurement_id]


def test_deviation_falls_back_to_r1_when_no_geometry_resolved():
    """sigma = K/R with the same K on both sides, so R1 gives the same decade."""
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    for row in records:
        row.sigma = None
    records[0].r1_ohm = 1.0e8                                  # reference
    records[1].r1_ohm = 1.0e8 * 10 ** 0.3                      # scout reads R high
    records[2].r1_ohm = 1.0e8 * 10 ** 0.1
    cell = _cells(records)[0]
    assert cell.delta_scout() == pytest.approx(-0.3, abs=1e-9)
    assert cell.improvement() == pytest.approx(0.2, abs=1e-9)


def test_a_passing_run_reaches_go():
    # 6 extending cells against 20 accepted ones: ratio = 1 + 2.125 * f, and
    # T1's 1.5x accommodates about a quarter of the strip extending.
    records = [
        r for i in range(10, 16)
        for r in _treatment_cell(i, d_scout=-0.40, d_adaptive=-0.10)
    ] + _controls(20) + _drift_row()
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert [c.status for c in verdict.criteria if c.name.startswith("T1")] == [R.PASS]
    assert verdict.outcome == R.OUTCOME_GO


def test_insufficient_treatment_stops_short_of_a_verdict():
    records = _nine_treatment([0.30] * 2) + _control_cell(90, d_scout=0.01)
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT
    assert any("min-treatment" in reason for reason in verdict.reasons)


def test_mock_report_refuses_a_go():
    records = [
        r for i in range(10, 16)
        for r in _treatment_cell(i, d_scout=-0.40, d_adaptive=-0.10)
    ] + _controls(20) + _drift_row()
    for row in records:
        row.params["eis_validation_mock"] = True
    verdict = R.evaluate(_cells(records), min_treatment=6, mock=True)
    assert verdict.outcome == R.OUTCOME_WITHHELD
    payload = R.build_payload(records, _cells(records), {}, verdict)
    assert payload["mock"] is True
    assert "(MOCK)" in R.render(payload)


# ── Absent data is INSUFFICIENT, and moves nothing ───────────────────────────
#
# The first hardware run (probe-3ch-v3, 3 cells, none resolved) printed
#
#     [PASS] T1 sum(t_adaptive) / sum(t_control)        observed n/a
#
# off two zero sums. A criterion that could not be evaluated must say so rather
# than borrow a verdict -- and, because this is a PRE-REGISTERED rule, saying so
# must not change which runs are declared GO. Every test below therefore pins the
# status AND the outcome together.

def _passing_run() -> list[R.SweepRecord]:
    """D1-D4, H1-H3 and T1 all evaluable and all satisfied: the GO route."""
    return [
        r for i in range(10, 16)
        for r in _treatment_cell(i, d_scout=-0.40, d_adaptive=-0.10)
    ] + _controls(20) + _drift_row()


def _treatment_without_deviations() -> list[R.SweepRecord]:
    """TREATMENT cells carrying no sigma at all.

    D1, D2 and D4 lose their input entirely while D3's CONTROL noise floor and
    H3's drift check stay evaluable -- so the routing reaches the D1 branch and
    the three unevaluable criteria are isolated from the two that are not.
    """
    records = [r for i in range(10, 16)
               for r in _treatment_cell(i, d_scout=-0.40, d_adaptive=-0.10)]
    for row in records:
        if row.arm == R.ARM_SCOUT:
            row.sigma, row.r1_ohm = None, None
    return records + _controls(20) + _drift_row()


def _costing_nothing(records):
    """Every sweep records 0 s, so sum(t_control) is 0 and no ratio exists."""
    for row in records:
        row.seconds = 0.0
    return records


def _unresolved_cell(index: int) -> list[R.SweepRecord]:
    """An extend_low cell whose own reference never closed: no accuracy number."""
    cell, channel = f"{index}:30:25:1", index
    return [
        _record(measurement_id=index * 10, channel=channel, cell=cell,
                arm=R.ARM_REFERENCE, sigma=1e-6, arc_state="closed", band=0.4,
                apex_hz=4.0, f_lo_hz=1.351, seconds=120.42),
        _record(measurement_id=index * 10 + 1, channel=channel, cell=cell,
                arm=R.ARM_SCOUT, sigma=1e-4, verdict="extend_low",
                arc_state="open", band=0.0, f_lo_hz=6.475, seconds=17.5),
    ]


def _probe_3ch_shape() -> list[R.SweepRecord]:
    """The first real run: three cells, not one of them resolved."""
    return [r for i in (1, 2, 3) for r in _unresolved_cell(i)]


def _criteria_block(report: str) -> str:
    """Section 8's criterion rows: past its own heading, short of the banner."""
    body = report.split("-- 8.")[1].split("  " + "=" * 70)[0]
    return body.split("\n", 1)[1]


def test_t1_with_zero_control_time_reports_insufficient_not_pass():
    """0/0 is not 'within budget'. The ratio does not exist, and says so."""
    verdict = R.evaluate(
        _cells(_costing_nothing(_passing_run())), min_treatment=6)
    t1 = next(c for c in verdict.criteria if c.name.startswith("T1"))
    assert t1.status == R.INSUFFICIENT
    assert "sum_control = 0 s" in t1.observed
    # ...and the pre-registered routing is untouched: an absent ratio never
    # vetoed a GO before this change and does not start to now.
    assert verdict.outcome == R.OUTCOME_GO


def test_t1_with_no_ratio_cells_names_the_missing_population():
    records = _probe_3ch_shape()
    verdict = R.evaluate(_cells(records), min_treatment=6)
    t1 = next(c for c in verdict.criteria if c.name.startswith("T1"))
    assert t1.status == R.INSUFFICIENT
    assert t1.observed == "no CONTROL or TREATMENT cells"
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_h3_without_drift_rows_reports_insufficient():
    records = [r for r in _passing_run() if r.arm != R.ARM_REFERENCE_END]
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "H3") == R.INSUFFICIENT
    assert "no drift-check rows" in _observed(verdict, "H3")
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_d3_without_control_cells_reports_insufficient():
    records = [
        r for i in range(10, 16)
        for r in _treatment_cell(i, d_scout=-0.40, d_adaptive=-0.10)
    ] + _drift_row()
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "D3") == R.INSUFFICIENT
    assert _observed(verdict, "D3") == "no CONTROL cells (n=0)"
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_d1_d2_d4_without_deviations_report_insufficient_not_fail():
    """Rounding 'no evidence' to FAIL is the same error as rounding it to PASS."""
    verdict = R.evaluate(
        _cells(_treatment_without_deviations()), min_treatment=6)
    for name in ("D1", "D2", "D4"):
        assert _status(verdict, name) == R.INSUFFICIENT, name
        assert "no TREATMENT" in _observed(verdict, name), name
    # d1_ok stayed False, so the D1-failed branch still routes exactly as before.
    assert verdict.outcome == R.OUTCOME_MECHANISM_LIMITED


def test_h1_without_a_certified_row_reports_insufficient_not_fail():
    records = _passing_run()
    for row in records:
        row.params["eis_validation_hold_certified"] = ""
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "H1") == R.INSUFFICIENT
    assert verdict.outcome == R.OUTCOME_INSUFFICIENT


def test_h2_with_no_cells_at_all_reports_insufficient_not_fail():
    """Nothing was measured, so the absence of a fault grade is not evidence."""
    verdict = R.evaluate([], min_treatment=6)
    assert _status(verdict, "H2") == R.INSUFFICIENT
    assert _observed(verdict, "H2") == "no cells recorded"


def test_h2_with_every_cell_excluded_still_fails():
    """Cells exist and every one sat in a warn-grade window: a finding, not a gap."""
    records = _passing_run()
    for row in records:
        row.params["eis_validation_hold_excursion"] = True
    verdict = R.evaluate(_cells(records), min_treatment=6)
    assert _status(verdict, "H2") == R.FAIL


def test_a_fully_evaluable_run_reports_no_insufficient_criterion():
    """The new status appears only where the input was missing."""
    verdict = R.evaluate(_cells(_passing_run()), min_treatment=6)
    assert [c.status for c in verdict.criteria] == [R.PASS] * 8
    below = R.evaluate(_cells(_nine_treatment([0.09] * 6)), min_treatment=6)
    assert _status(below, "D1") == R.FAIL          # real data still FAILs


#: (name, records, min_treatment, mock) -> outcome, characterised BEFORE the
#: INSUFFICIENT status existed and required to be identical after it. Every
#: absent-data combination the status touches is represented.
def _outcome_matrix():
    veto = _passing_run()
    for row in veto:
        if row.arm == R.ARM_FOLLOW_UP and row.channel == 10:
            row.gate_verdict = "reject"
    disabled = _passing_run()
    for row in disabled:
        row.params["eis_validation_hold_certified"] = "disabled"
    uncertified = _passing_run()
    for row in uncertified:
        row.params["eis_validation_hold_certified"] = ""
    excursion = _passing_run()
    for row in excursion:
        row.params["eis_validation_hold_excursion"] = True
    short_reach = _nine_treatment([0.0] * 6) + _control_cell(90, d_scout=0.01)
    for row in short_reach:
        if row.arm == R.ARM_FOLLOW_UP:
            row.params["eis_validation_f_lo_hz"] = 6.0
        if row.arm == R.ARM_REFERENCE:
            row.params["eis_validation_apex_hz"] = 14.0
    return [
        # -- populated and evaluable ---------------------------------------
        ("go", _passing_run(), 6, False, R.OUTCOME_GO),
        ("t1_fails", _nine_treatment([0.30] * 6) + _controls(1), 6, False,
         R.OUTCOME_CONDITIONAL_GO),
        ("d4_inverted", [r for i in range(10, 16)
                         for r in _treatment_cell(i, d_scout=+0.40,
                                                  d_adaptive=+0.10)]
         + _controls(20) + _drift_row(), 6, False, R.OUTCOME_CONDITIONAL_GO),
        ("veto", veto, 6, False, R.OUTCOME_NO_GO),
        ("short_reach", short_reach, 6, False, R.OUTCOME_MECHANISM_LIMITED),
        ("d3_fails", _nine_treatment([0.30] * 6)
         + _control_cell(90, d_scout=0.20), 6, False, R.OUTCOME_INSUFFICIENT),
        ("h3_fails", [r for r in _nine_treatment([0.30] * 6)
                      if r.arm != R.ARM_REFERENCE_END]
         + _control_cell(90, d_scout=0.01) + _drift_row(delta=0.4), 6, False,
         R.OUTCOME_INSUFFICIENT),
        ("min_treatment", _nine_treatment([0.30] * 2)
         + _control_cell(90, d_scout=0.01), 6, False, R.OUTCOME_INSUFFICIENT),
        ("h1_disabled", disabled, 6, False, R.OUTCOME_WITHHELD),
        ("mock", _passing_run(), 6, True, R.OUTCOME_WITHHELD),
        # -- absent data ----------------------------------------------------
        ("h1_uncertified", uncertified, 6, False, R.OUTCOME_INSUFFICIENT),
        ("no_cells", [], 6, False, R.OUTCOME_INSUFFICIENT),
        ("no_cells_min0", [], 0, False, R.OUTCOME_INSUFFICIENT),
        ("all_unresolved", _probe_3ch_shape(), 6, False,
         R.OUTCOME_INSUFFICIENT),
        ("all_unresolved_min0", _probe_3ch_shape(), 0, False,
         R.OUTCOME_INSUFFICIENT),
        ("h3_absent", [r for r in _passing_run()
                       if r.arm != R.ARM_REFERENCE_END], 6, False,
         R.OUTCOME_INSUFFICIENT),
        ("d3_absent", [r for i in range(10, 16)
                       for r in _treatment_cell(i, d_scout=-0.40,
                                                d_adaptive=-0.10)]
         + _drift_row(), 6, False, R.OUTCOME_INSUFFICIENT),
        ("d1_d2_d4_absent", _treatment_without_deviations(), 6, False,
         R.OUTCOME_MECHANISM_LIMITED),
        ("d1_d2_d4_absent_min0", _treatment_without_deviations(), 0, False,
         R.OUTCOME_MECHANISM_LIMITED),
        ("t1_absent_zero_time", _costing_nothing(_passing_run()), 6, False,
         R.OUTCOME_GO),
        ("t1_absent_no_ratio_cells", _probe_3ch_shape() + _drift_row(), 0,
         False, R.OUTCOME_INSUFFICIENT),
        ("all_cells_excursion", excursion, 6, False, R.OUTCOME_INSUFFICIENT),
    ]


@pytest.mark.parametrize(
    "name,records,min_treatment,mock,expected", _outcome_matrix(),
    ids=lambda v: v if isinstance(v, str) else "")
def test_outcome_routing_is_unchanged_by_the_insufficient_status(
    name, records, min_treatment, mock, expected
):
    """The hard constraint: a display change may not move a pre-registered verdict."""
    verdict = R.evaluate(_cells(records), min_treatment=min_treatment, mock=mock)
    assert verdict.outcome == expected, name


def test_render_aligns_insufficient_with_pass_in_the_status_column():
    """A third status must not shove its own row two characters right."""
    records = _probe_3ch_shape()
    payload = R.build_payload(records, _cells(records), {},
                              R.evaluate(_cells(records), min_treatment=6))
    block = _criteria_block(R.render(payload))
    headers = [ln for ln in block.splitlines() if ln.startswith("  [")]
    assert {ln.index("]") for ln in headers} == {R.STATUS_WIDTH + 3}
    assert any(ln.startswith("  [INSUFFICIENT] ") for ln in headers)
    assert any(ln.startswith(f"  [{R.PASS:<{R.STATUS_WIDTH}}] ") for ln in headers)
    # every detail line hangs from one column, whatever the status above it
    details = [ln for ln in block.splitlines()
               if ln.strip() and not ln.startswith("  [") and ln.startswith(" ")]
    assert {len(ln) - len(ln.lstrip()) for ln in details} == {R.STATUS_WIDTH + 5}
    assert max(len(ln) for ln in block.splitlines()) <= 83


def test_render_states_why_an_insufficient_criterion_could_not_be_evaluated():
    """`n/a` is not a reason. The reader's next question is always 'why'."""
    records = _probe_3ch_shape()
    payload = R.build_payload(records, _cells(records), {},
                              R.evaluate(_cells(records), min_treatment=6))
    block = _criteria_block(R.render(payload))
    assert "n/a" not in block
    for reason in ("no CONTROL or TREATMENT cells", "no CONTROL cells (n=0)",
                   "no drift-check rows (n=0)"):
        assert reason in block, reason
    # the load-bearing operator guidance survives the rewrite
    assert "counts the scout sweep on EVERY cell" in block
    assert "PRE-REGISTERED SIGN" in block


# ── Reading the database ─────────────────────────────────────────────────────

def _seed_db(path, rows):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE measurements (
            measurement_id INTEGER PRIMARY KEY, run_id TEXT, channel INTEGER,
            timestamp TEXT, measurement_time_s REAL, eis_params_json TEXT);
        CREATE TABLE fit_results (
            fit_id INTEGER PRIMARY KEY, measurement_id INTEGER,
            sigma_S_per_cm REAL, sigma_is_bound INTEGER, R1 REAL,
            gate_verdict TEXT, gate_log_json TEXT, arc_state TEXT);
        CREATE TABLE campaign_checkpoints (campaign TEXT PRIMARY KEY, spec_json TEXT);
        """
    )
    for row in rows:
        conn.execute(
            "INSERT INTO measurements VALUES (?,?,?,?,?,?)",
            (row.measurement_id, row.run_id, row.channel, row.timestamp,
             row.seconds, json.dumps(row.params)))
        conn.execute(
            "INSERT INTO fit_results (measurement_id, sigma_S_per_cm, "
            "sigma_is_bound, R1, gate_verdict, gate_log_json, arc_state) "
            "VALUES (?,?,?,?,?,?,?)",
            (row.measurement_id, row.sigma, int(row.sigma_is_bound), row.r1_ohm,
             row.gate_verdict, json.dumps(row.gate_log), row.fit_arc_state))
    conn.commit()
    conn.close()


def test_report_is_read_only(tmp_path):
    db = tmp_path / "softae.db"
    _seed_db(db, _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1))
    conn = R._connect_ro(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO measurements (measurement_id) VALUES (99)")
    conn.close()
    assert R.load_records(db, "v")


def test_provenance_keys_survive_the_json_round_trip(tmp_path):
    db = tmp_path / "softae.db"
    _seed_db(db, _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1))
    row = R.load_records(db, "v")[0]
    for key in ("eis_validation_name", "eis_validation_arm", "eis_validation_cell",
                "eis_validation_hold_epoch", "eis_validation_hold_certified",
                "eis_validation_hold_excursion", "eis_validation_arc_state",
                "eis_validation_apex_hz", "eis_validation_f_lo_hz",
                "eis_validation_band_min_decades"):
        assert key in row.params, key


def test_a_nan_bearing_row_elsewhere_does_not_break_the_query(tmp_path):
    """json.dumps writes bare `NaN`, which SQLite's JSON1 rejects for the WHOLE row.

    A predicate built on `json_extract` would raise `malformed JSON` for the
    entire scan because of one unrelated row, so the query is textual.
    """
    db = tmp_path / "softae.db"
    _seed_db(db, _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1))
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO measurements VALUES (?,?,?,?,?,?)",
        (777, "other", 1, "t", 1.0,
         '{"eis_validation_name": "somebody_else", "x": NaN}'))
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(db).execute(
            "SELECT json_extract(eis_params_json, '$.eis_validation_name') "
            "FROM measurements").fetchall()
    assert len(R.load_records(db, "v")) == 3


def test_report_regenerates_mid_run(tmp_path):
    """A half-complete validation reports its completeness and withholds a verdict."""
    db = tmp_path / "softae.db"
    partial = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)[:1]  # reference only
    _seed_db(db, partial)
    payload = R.generate(db, "v", min_treatment=6)
    assert payload["completeness"]["n_sweeps"] == 1
    assert payload["completeness"]["n_complete_cells"] == 0
    assert payload["outcome"] == R.OUTCOME_INSUFFICIENT
    assert R.render(payload)


def test_checkpoint_spec_is_read_back(tmp_path):
    db = tmp_path / "softae.db"
    _seed_db(db, _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1))
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO campaign_checkpoints VALUES (?,?)",
                 (R.checkpoint_campaign("v"), json.dumps({"fingerprint": "abc"})))
    conn.commit()
    conn.close()
    assert R.load_checkpoint(db, "v")["fingerprint"] == "abc"


def test_report_states_how_long_the_sample_soaked(tmp_path):
    """A reader of the verdict must be able to tell an equilibrated film from
    one measured on the drying transient. The two produce the same-looking
    report, so the soak is stated in the condition header rather than inferred.
    """
    records = _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1)
    payload = R.build_payload(
        records, _cells(records),
        {"rh_setpoint_pct": 30.0, "temp_setpoint_c": 25.0, "soak_s": 14400.0},
        R.evaluate(_cells(records)))
    assert "soak            4.00 h held at condition" in R.render(payload)


def test_report_soak_zero_is_stated_as_none_not_omitted():
    """No soak is itself the finding, so the row appears at zero as well."""
    assert "none" in R._soak_line({"soak_s": 0.0})
    assert "settle gate directly" in R._soak_line({"soak_s": 0})


def test_report_soak_absent_from_the_spec_is_not_stated_never_zero():
    """A validation recorded before `--soak-h` existed made no soak claim at
    all, which is a different assertion from having made one of zero."""
    assert "not stated" in R._soak_line({})
    assert "not stated" in R._soak_line({"soak_s": "nonsense"})


def test_quantiles_and_median_on_small_samples():
    assert R._median([1.0]) == 1.0
    assert R._median([1.0, 3.0]) == 2.0
    assert R._quantile([1.0], 0.25) == 1.0
    assert R._quantile([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(1.5)
    assert R.describe([]).n == 0
    assert R.describe([float("nan"), None]).median is None


# ── --project given but blank: refused, never read as the default ────────────

@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_eis_validate_report_project_empty_refused(tmp_path, monkeypatch, capsys,
                                                   value):
    """``report --project ""`` used to read the production store, and ``"   "`` a
    database under the current directory; both now refuse with one line."""
    from softae.tools import eis_validate as V

    default, paths = install_store_guard(monkeypatch, tmp_path)
    code = exit_code(V.main, ["report", "--validation-name", "blank",
                              "--project", value])

    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert code == V.EXIT_FAILED
    assert len(lines) == 1 and "--project" in lines[0], lines
    assert paths == []
    assert not default.exists()
    assert not (tmp_path / "db").exists()


@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_eis_validate_resolve_project_blank_raises(monkeypatch, value):
    """The backstop for a caller that bypasses ``main``: an exception, never the
    configured default and never the current directory."""
    from softae.config import loader
    from softae.core.project_arg import BlankProjectError

    monkeypatch.setattr(loader, "data_project_dir",
                        lambda: pytest.fail("blank read as absent"))
    with pytest.raises(BlankProjectError, match="--project"):
        R.resolve_project(value)


def test_eis_validate_resolve_project_given_and_absent_unchanged(tmp_path,
                                                                monkeypatch):
    """The control for the backstop: a name is used stripped, absence defaults."""
    from softae.config import loader

    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "dflt"))
    assert R.resolve_project(f"  {tmp_path / 'named'}  ") == tmp_path / "named"
    assert R.resolve_project(None) == tmp_path / "dflt"


def test_eis_validate_resolve_project_absent_mock_returns_mock_subdirectory(
        tmp_path, monkeypatch):
    """Absent under ``--mock`` is the ``mock`` subfolder, where ``run --mock`` writes."""
    from softae.config import loader

    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "dflt"))
    assert R.resolve_project(None, mock=True) == tmp_path / "dflt" / "mock"


def test_eis_validate_resolve_project_given_under_mock_not_redirected(
        tmp_path, monkeypatch):
    """Naming a project under ``--mock`` is the explicit choice: used as given."""
    from softae.config import loader

    monkeypatch.setattr(loader, "data_project_dir",
                        lambda: pytest.fail("a named project read the default"))
    named = tmp_path / "named"
    assert R.resolve_project(f"  {named}  ", mock=True) == named


def _seed_mock_store(default: Path) -> Path:
    """A one-cell validation ``v`` in ``<default>/mock``, as ``run --mock`` leaves it."""
    db = R.resolve_db(default / "mock")
    db.parent.mkdir(parents=True)
    _seed_db(db, _treatment_cell(1, d_scout=-0.3, d_adaptive=-0.1))
    return db


def test_eis_validate_report_mock_flag_reads_mock_store(tmp_path, monkeypatch, capsys):
    """``report --mock`` reads where ``run --mock`` wrote; a bare ``report`` still
    reads production, and nothing under production is created by either."""
    from softae.tools import eis_validate as V

    default, paths = install_store_guard(monkeypatch, tmp_path)
    _seed_mock_store(default)

    assert V.main(["report", "--validation-name", "v", "--mock"]) == 0
    assert "No sweeps recorded" not in capsys.readouterr().out

    assert V.main(["report", "--validation-name", "v"]) == 1
    assert f"No database at {R.resolve_db(default)}" in capsys.readouterr().out
    assert paths == []
    assert sorted(p.name for p in default.iterdir()) == ["mock"]


def test_eis_validate_report_production_empty_names_existing_mock_store(
        tmp_path, monkeypatch, capsys):
    """A bare ``report`` after a mock run finds nothing in production; it says the
    mock store exists rather than leaving the operator to guess where rows went."""
    from softae.tools import eis_validate as V

    default, _ = install_store_guard(monkeypatch, tmp_path)
    _seed_mock_store(default)

    assert V.main(["report", "--validation-name", "v"]) == 1
    out = capsys.readouterr().out
    assert str(default / "mock" / "db") in out
    assert "rerun with --mock" in out                   # says what to do, not only where


def test_eis_validate_report_mock_flag_no_hint(tmp_path, monkeypatch, capsys):
    """Already under ``--mock`` there is no further mock store to point at — not even a
    ``mock/mock/db`` beside the one it read."""
    from softae.tools import eis_validate as V

    default, _ = install_store_guard(monkeypatch, tmp_path)
    (default / "mock" / "mock" / "db").mkdir(parents=True)   # what HEAD's hint looked at

    assert V.main(["report", "--validation-name", "v", "--mock"]) == 1
    out = capsys.readouterr().out
    assert "No database at" in out
    assert "mock store exists" not in out


def test_eis_validate_report_explicit_project_no_hint(tmp_path, monkeypatch, capsys):
    """A named project is the operator's explicit choice: rerunning with ``--mock`` would
    not change where it reads, so no hint says it would."""
    from softae.tools import eis_validate as V

    install_store_guard(monkeypatch, tmp_path)
    named = tmp_path / "named"
    (named / "mock" / "db").mkdir(parents=True)

    assert V.main(["report", "--validation-name", "v", "--project", str(named)]) == 1
    out = capsys.readouterr().out
    assert "No database at" in out
    assert "mock store exists" not in out


def test_eis_validate_report_no_mock_store_no_hint(tmp_path, monkeypatch, capsys):
    """The control: with no mock store there is nothing to point at."""
    from softae.tools import eis_validate as V

    default, _ = install_store_guard(monkeypatch, tmp_path)

    assert V.main(["report", "--validation-name", "v"]) == 1
    out = capsys.readouterr().out
    assert "No database at" in out
    assert str(default / "mock") not in out


def _status(verdict: R.Verdict, prefix: str) -> str:
    return next(c.status for c in verdict.criteria if c.name.startswith(prefix))


def _observed(verdict: R.Verdict, prefix: str) -> str:
    return next(c.observed for c in verdict.criteria if c.name.startswith(prefix))
