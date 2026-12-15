"""F6: wells waiting cannot fix stop holding the settle (rulings 2026-12-15).

``settle_unsettleable_wells_spec.md`` sec. 7: S1 ``above_ceiling``, S2
``fit_failed`` / ``absent`` / ``reference``, S3 per-well words under deviation,
S5 the erratic set-aside, as amended by sec. 8 (E1: a reversal must exceed the
tolerance; E2: two wells must remain deciding). Everything here is reachable only through a
:class:`WellPolicy`; the last section pins that a caller passing none -- the two
tool paths -- gets today's verdicts on windows that trigger every new rule.
Pure functions and fabricated rounds; no rig, no store.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from softae.analysis.equilibration import (
    BASIS_ABSENT,
    BASIS_FIT_FAILED,
    BASIS_FITTED,
    EXCLUDED_ABOVE_CEILING,
    EXCLUDED_ABSENT,
    EXCLUDED_REFERENCE,
    EXCLUDED_SIGMA_NULL,
    SETTLE_SETTLED,
    WELL_DRIFTING,
    WELL_ERRATIC,
    WELL_FIT_FAILED,
    RoundFit,
    SettleTracker,
    WellPolicy,
    rate_check,
    rate_tol_ln_per_hour,
    settle_check,
)
from softae.core import autonomous_wiring as wiring
from softae.core.autonomous_wiring import (
    SettleOutcome,
    drive_settle_phase,
    settle_relay_tags,
    settle_round_fits,
    settle_z_max_ohm,
)
from softae.core.run_plan import SettlePlan
from softae.core.run_summary import _settle_excluded

FLAT = 1e-4
BOUND = 100.0
TOL = 0.2
POLICY = WellPolicy()
TIMES = [1200.0 * i for i in range(7)]
RATE_TOL = rate_tol_ln_per_hour(0.15)
#: A 53-point sweep with 10 points over the ceiling: 18.9 %, over the 10 % share.
OVER = {"n_points_finite": 53, "n_points_above_ceiling": 10}


def ok(ch: int, sigma: float, **kw) -> RoundFit:
    return RoundFit(channel=ch, sigma=sigma, r1_ohms=1.0 / sigma, basis=BASIS_FITTED, **kw)


def failed(ch: int, **kw) -> RoundFit:
    """The campaign feeder's failed fit: a spectrum, no σ, R₁ not finite → ``None``."""
    return RoundFit(channel=ch, sigma=None, r1_ohms=None, basis=BASIS_FIT_FAILED, **kw)


def absent(ch: int) -> RoundFit:
    return RoundFit(channel=ch, basis=BASIS_ABSENT)


def wobble(ch: int, r: int) -> float:
    """σ within ±0.4 % of FLAT, deterministic per (channel, round)."""
    return FLAT * (1 + 0.002 * ((ch * 7 + r * 3) % 5 - 2))


def window(n_wells: int, special: dict[int, list[float]],
           n_rounds: int = 3) -> list[list[RoundFit]]:
    """Flat wells 1..n_wells, except *special* channels with their own σ factors."""
    return [[ok(ch, FLAT * special[ch][r]) if ch in special else ok(ch, wobble(ch, r))
             for ch in range(1, n_wells + 1)] for r in range(n_rounds)]


SPIKE = [1.0, 15.0, 1.0]           # the 2026-12-14 ch32 shape: ×15 and back
DRIFT = [1.0, 1.5, 2.25]           # monotonic, 33 % deviation over 3 rounds


def _check(rounds, **kw):
    return settle_check(rounds, tol_rel=TOL, board_minimum=None, r1_bound_ohms=BOUND,
                        policy=POLICY, **kw)


# ── S1: above_ceiling ────────────────────────────────────────────────────────

def _drifting_over_ceiling(over_on: tuple[int, ...] = (0, 1, 2), counts=OVER):
    rounds = window(4, {4: DRIFT})
    for r in over_on:
        rounds[r][3] = ok(4, FLAT * DRIFT[r], **counts)
    return rounds


def test_settle_check_above_ceiling_every_round_settles_and_names_it():
    check = _check(_drifting_over_ceiling())
    assert check.settled
    assert check.excluded == {4: EXCLUDED_ABOVE_CEILING}
    assert check.by_well[4].word == EXCLUDED_ABOVE_CEILING
    assert check.participating == [1, 2, 3]


def _rate_rounds(special) -> list[list[RoundFit]]:
    """Seven rounds; channels 1-3 quiet, plus *special*: ``{ch: round -> RoundFit}``."""
    return [[ok(ch, wobble(ch, r), sigma_mode="value") for ch in (1, 2, 3)]
            + [make(r) for make in special.values()] for r in range(7)]


def test_rate_check_above_ceiling_every_round_settles_and_names_it():
    rounds = _rate_rounds({4: lambda r: ok(4, FLAT * 1.3 ** r, sigma_mode="value", **OVER)})
    check = rate_check(rounds, TIMES, tol_per_hour=RATE_TOL, tol_rel=TOL, board_minimum=None,
                       r1_bound_ohms=BOUND, policy=POLICY)
    assert check.settled and check.moving == []
    assert check.excluded == {4: EXCLUDED_ABOVE_CEILING}
    assert check.by_well[4].word == EXCLUDED_ABOVE_CEILING


@pytest.mark.parametrize("over, finite, expected", [
    (5, 50, EXCLUDED_ABOVE_CEILING),      # exactly 10 %
    (4, 50, None),                        # just below: the drift is judged and blocks
    (3, 30, EXCLUDED_ABOVE_CEILING),      # 0.1 * 30 is 3.0000000000000004 in floats
    (2, 30, None),
])
def test_round_above_ceiling_share_at_and_below_threshold(over, finite, expected):
    counts = {"n_points_finite": finite, "n_points_above_ceiling": over}
    check = _check(_drifting_over_ceiling(over_on=(1,), counts=counts))
    assert check.excluded.get(4) == expected
    assert check.settled is (expected is not None)


@pytest.mark.parametrize("over, word, excluded", [
    (1, EXCLUDED_ABOVE_CEILING, EXCLUDED_ABOVE_CEILING),
    (0, WELL_FIT_FAILED, EXCLUDED_SIGMA_NULL),
])
def test_settle_check_failed_fit_points_over_ceiling_word(over, word, excluded):
    counts = {"n_points_finite": 53, "n_points_above_ceiling": over}
    rounds = window(3, {})
    for row in rounds:
        row.append(failed(4, **counts))
    check = _check(rounds)
    assert check.excluded == {4: excluded}
    assert check.by_well[4].word == word


def test_settle_check_above_ceiling_beats_absent_round_word():
    rounds = window(3, {})
    rounds[0].append(absent(4))
    rounds[1].append(failed(4, n_points_finite=40, n_points_above_ceiling=1))
    rounds[2].append(failed(4))
    assert _check(rounds).excluded == {4: EXCLUDED_ABOVE_CEILING}


# ── S2: fit_failed / absent / reference ──────────────────────────────────────

@pytest.mark.parametrize("make, excluded, word", [
    (failed, EXCLUDED_SIGMA_NULL, WELL_FIT_FAILED),     # spectrum, no finite R1
    (absent, EXCLUDED_ABSENT, EXCLUDED_ABSENT),         # no sweep
    (lambda ch: RoundFit(channel=ch), EXCLUDED_ABSENT, EXCLUDED_ABSENT),  # never asked
])
def test_settle_check_no_sigma_round_word_by_cause(make, excluded, word):
    rounds = window(3, {})
    for row in rounds:
        row.append(make(4))
    check = _check(rounds)
    assert check.excluded == {4: excluded}
    assert check.by_well[4].word == word


def test_settle_check_caller_removed_well_reports_reference():
    rounds = window(3, {})
    for row in rounds:
        row.append(absent(4))
    check = settle_check(rounds, tol_rel=TOL, board_minimum=None, r1_bound_ohms=BOUND,
                         policy=WellPolicy(reference_channels=frozenset({4})))
    assert check.excluded == {4: EXCLUDED_REFERENCE}
    assert check.by_well[4].word == EXCLUDED_REFERENCE
    assert check.settled


def test_settle_check_reference_well_over_ceiling_reports_reference():
    """``reference`` is asked first: a caller-removed well stays a reference."""
    rounds = _drifting_over_ceiling()
    check = settle_check(rounds, tol_rel=TOL, board_minimum=None, r1_bound_ohms=BOUND,
                         policy=WellPolicy(reference_channels=frozenset({4})))
    assert _check(_drifting_over_ceiling()).excluded == {4: EXCLUDED_ABOVE_CEILING}
    assert check.excluded == {4: EXCLUDED_REFERENCE}
    assert check.by_well[4].word == EXCLUDED_REFERENCE


def test_rate_check_one_failed_fit_round_forgiven_not_absent():
    """Under the policy a failed-fit round is a shape disagreement, not a missing sweep."""
    rounds = _rate_rounds({6: lambda r: (failed(6, sigma_mode="unavailable") if r == 3
                                         else ok(6, wobble(6, r), sigma_mode="value"))})
    check = rate_check(rounds, TIMES, tol_per_hour=RATE_TOL, tol_rel=TOL, board_minimum=None,
                       r1_bound_ohms=BOUND, policy=POLICY)
    assert 6 in check.quiet
    assert [(e.channel, e.round_index) for e in check.excluded_rounds] == [(6, 3)]


# ── S5: the erratic set-aside ────────────────────────────────────────────────

def test_settle_check_sixteen_wells_one_spike_settles_names_erratic():
    check = _check(window(16, {16: SPIKE}))
    assert check.settled
    assert check.set_aside == [16]
    assert check.by_well[16].word == WELL_ERRATIC
    assert 16 in check.participating
    assert check.max_deviation_rel <= TOL      # the worst over the wells that decided
    assert f"set aside as {WELL_ERRATIC}: ch16" in check.reason


@pytest.mark.parametrize("n_erratic, settled", [(2, True), (3, False)])
def test_settle_check_eight_wells_erratic_allowance_two(n_erratic, settled):
    spikes = {ch: SPIKE for ch in range(9 - n_erratic, 9)}
    check = _check(window(8, spikes))
    assert check.settled is settled
    assert check.set_aside == (sorted(spikes) if settled else [])
    assert {check.by_well[ch].word for ch in spikes} == {WELL_ERRATIC}


def test_settle_check_monotonic_drift_blocks_despite_erratic():
    check = _check(window(8, {7: SPIKE, 8: DRIFT}))
    assert not check.settled
    assert check.set_aside == []
    assert check.by_well[7].word == WELL_ERRATIC
    assert check.by_well[8].word == WELL_DRIFTING
    assert f"{WELL_DRIFTING}: ch8" in check.reason


@pytest.mark.parametrize("n_wells, special, settled", [
    (1, {1: SPIKE}, False),          # was the whole of this test before E2
    (2, {2: SPIKE}, False),          # one would be left deciding
    (3, {3: SPIKE}, True),           # two are left deciding
    (1, {}, True),                   # no erratic well: judged alone, as before
])
def test_settle_check_set_aside_leaves_two_deciding_else_not_settled(n_wells, special, settled):
    """Ruling E2: a set-aside must leave at least two wells deciding."""
    check = _check(window(n_wells, special))
    assert check.settled is settled
    assert check.set_aside == (sorted(special) if settled else [])
    assert {check.by_well[ch].word for ch in special} <= {WELL_ERRATIC}


def test_settle_check_flat_step_counts_as_drifting():
    """A zero difference is no move; the doubtful case blocks."""
    check = _check(window(4, {4: [1.0, 1.0, 2.0]}))
    assert check.by_well[4].word == WELL_DRIFTING and not check.settled


# ── E1: a reversal must exceed the tolerance (sec. 8) ────────────────────────

def test_settle_check_drop_that_levels_off_drifting_not_settled():
    """The 2026-12-11 ch10 window: a 1 % reversal after a drop is drift, not scatter."""
    check = _check(window(8, {8: [1.48, 0.75, 0.77]}))
    assert check.by_well[8].word == WELL_DRIFTING
    assert not check.settled and check.set_aside == []
    assert f"{WELL_DRIFTING}: ch8" in check.reason


@pytest.mark.parametrize("factors", [
    [0.59, 1.83, 0.59],              # 2026-12-10 well 4
    [0.37, 1.57, 1.06],              # 2026-12-14 well 32
])
def test_settle_check_reversal_beyond_tolerance_erratic_set_aside(factors):
    check = _check(window(8, {8: factors}))
    assert check.by_well[8].word == WELL_ERRATIC
    assert check.settled and check.set_aside == [8]


#: A dyadic tolerance and a power-of-two σ scale for the E1 boundary: every
#: mean, product and difference below is exact, so float rounding cannot move
#: the boundary to either side of the comparison.
EDGE_TOL = 0.25
EDGE_SCALE = 2.0 ** -13
EDGE_MEAN = 4.0


def _edge_sigmas(over: float) -> list[float]:
    """Three rounds about EDGE_MEAN: a large drop, then a rise of ``(1 + over)``
    times ``EDGE_TOL * mean``. The rise is the smaller move; the sum is fixed."""
    t = EDGE_TOL * EDGE_MEAN
    e = over * t
    return [EDGE_SCALE * f for f in (EDGE_MEAN + 3 * t - e, EDGE_MEAN - 2 * t,
                                     EDGE_MEAN - t + e)]


@pytest.mark.parametrize("over, word, settled", [
    (0.0, WELL_DRIFTING, False),     # smaller move == tol * |mean|: not strictly over
    (0.25, WELL_ERRATIC, True),      # just above
])
def test_settle_check_reversal_at_tolerance_boundary_strictly_greater(over, word, settled):
    sigmas = _edge_sigmas(over)
    smaller = min(abs(float(d)) for d in np.diff(sigmas))
    edge = EDGE_TOL * abs(float(np.mean(sigmas)))
    # The construction itself, checked exactly: equal at 0, over above it.
    assert (smaller == edge) is (over == 0.0) and smaller >= edge
    rounds = [[ok(ch, wobble(ch, r)) for ch in (1, 2, 3)] + [ok(4, sigmas[r])]
              for r in range(3)]
    check = settle_check(rounds, tol_rel=EDGE_TOL, board_minimum=None,
                         r1_bound_ohms=BOUND, policy=POLICY)
    assert check.by_well[4].deviation_rel > EDGE_TOL      # judged as holding
    assert check.by_well[4].word == word
    assert check.settled is settled


def test_settle_check_five_round_drift_with_small_wiggle_drifting():
    check = _check(window(8, {8: [1.0, 1.3, 1.6, 1.58, 1.9]}, n_rounds=5))
    assert check.n_rounds == 5
    assert check.by_well[8].word == WELL_DRIFTING
    assert not check.settled and check.set_aside == []


def test_tracker_rh_clause_after_set_aside_not_settled():
    tracker = SettleTracker(tol_rel=TOL, n_rounds=3, board_minimum=None, r1_bound_ohms=BOUND,
                            rh_stability_pct=1.5, policy=POLICY)
    for rh, row in zip((40.0, 43.0, 46.0), window(16, {16: SPIKE})):
        check = tracker.observe(row, rh_median_pct=rh)
    assert check.set_aside == [16]
    assert not check.settled and not tracker.settled
    assert tracker.rh_blocked_settle


# ── S3: per-well words and deviations, and the relay ─────────────────────────

def test_settle_check_by_well_every_channel_own_deviation():
    rounds = window(4, {3: SPIKE})
    for row in rounds:
        row.append(failed(5))
    check = _check(rounds)
    for ch in (1, 2, 3, 4):
        sigmas = [row[ch - 1].sigma for row in rounds]
        expected = max(abs(s - np.mean(sigmas)) for s in sigmas) / np.mean(sigmas)
        assert check.by_well[ch].deviation_rel == pytest.approx(expected)
    assert {ch: wv.word for ch, wv in check.by_well.items()} == {
        1: SETTLE_SETTLED, 2: SETTLE_SETTLED, 3: WELL_ERRATIC, 4: SETTLE_SETTLED,
        5: WELL_FIT_FAILED}
    assert check.by_well[5].deviation_rel is None


@pytest.mark.asyncio
async def test_drive_settle_phase_deviation_payload_names_every_well(fake_clock):
    plan = SettlePlan(round_period_s=50.0, min_hold_s=0.0, max_hold_s=10_000.0,
                      settle_n_rounds=3, settle_min_channels=3, settle_tol_rel=TOL,
                      rh_stability_pct=None)
    rounds = window(16, {16: SPIKE}) + window(16, {})

    async def measure_round(i):
        return {"round": i}

    outcome, _ = await drive_settle_phase(
        plan, channels=list(range(1, 17)), measure_round=measure_round,
        fits_from=lambda raws: rounds[raws["round"]], r1_bound_ohms=BOUND,
        sleep=fake_clock.sleep, now=fake_clock.now)
    record = outcome.as_dict()
    assert record["settle_outcome"] == SETTLE_SETTLED and record["n_rounds"] == 3
    assert record["set_aside"] == [16]
    assert record["deviation_by_channel"]["16"]["word"] == WELL_ERRATIC
    assert set(record["deviation_by_channel"]) == {str(ch) for ch in range(1, 17)}
    assert all(v["deviation_rel"] is not None for v in record["deviation_by_channel"].values())
    assert record["by_channel"] == {}          # no rate computed: the old key keeps its meaning


def _outcome(**kw) -> SettleOutcome:
    return SettleOutcome(outcome=SETTLE_SETTLED, n_rounds=3, held_s=0.0, **kw)


def test_settle_relay_tags_deviation_word_reaches_well_verdict():
    check = _check(window(4, {4: SPIKE}))
    tags = settle_relay_tags(_outcome(deviation_by_channel=check.by_well), [1, 4, 9],
                             reference_channels=[9])
    assert tags[4] == {"certification": SETTLE_SETTLED, "well_verdict": WELL_ERRATIC}
    assert tags[1]["well_verdict"] == SETTLE_SETTLED
    assert tags[9] == {"certification": SETTLE_SETTLED, "settle_excluded": EXCLUDED_REFERENCE}


def test_settle_relay_tags_rate_word_wins_over_deviation():
    rate = rate_check(_rate_rounds({}), TIMES, tol_per_hour=RATE_TOL, board_minimum=None,
                      r1_bound_ohms=BOUND, policy=POLICY)
    deviation = _check(window(3, {1: SPIKE}))
    tags = settle_relay_tags(_outcome(by_channel=rate.by_well,
                                      deviation_by_channel=deviation.by_well), [1])
    assert tags[1]["well_verdict"] == SETTLE_SETTLED
    assert "rate_per_hour" in tags[1]


def test_run_summary_settle_excluded_includes_set_aside_wells():
    settle = [{"excluded": {"5": EXCLUDED_SIGMA_NULL}, "set_aside": [16]}]
    assert _settle_excluded(settle) == {5: EXCLUDED_SIGMA_NULL, 16: WELL_ERRATIC}


# ── S1 wiring: the counts and the ceiling accessor ───────────────────────────

def _raw(magnitudes) -> np.ndarray:
    """A 5-column mock spectrum, purely real, so |Z| is the magnitude given."""
    z = np.asarray(magnitudes, dtype=float)
    f = np.logspace(5, -1, z.size)
    return np.column_stack([f, z, np.zeros_like(z), z, np.zeros_like(z)])


def test_settle_round_fits_ceiling_counts_finite_points_only():
    raw = _raw([1e3, 2e3, 5e9, 6e9, np.nan])
    fits = settle_round_fits({1: raw, 2: None}, [1, 2], z_max_ohm=1e9)
    assert (fits[0].n_points_finite, fits[0].n_points_above_ceiling) == (4, 2)
    assert (fits[1].n_points_finite, fits[1].n_points_above_ceiling) == (None, None)


def test_settle_round_fits_no_ceiling_counts_unasked():
    fit = settle_round_fits({1: _raw([1e3, 5e9])}, [1])[0]
    assert (fit.n_points_finite, fit.n_points_above_ceiling) == (None, None)


@pytest.mark.parametrize("value, expected", [(2.5e9, 2.5e9), (float("nan"), None), (0.0, None)])
def test_settle_z_max_ohm_reads_the_envelope(monkeypatch, value, expected):
    from softae.analysis.eis import envelope

    stub = replace(envelope.instrument_envelope({}), z_max_ohm=value)
    monkeypatch.setattr(envelope, "instrument_envelope", lambda: stub)
    assert settle_z_max_ohm() == expected


# ── Tool-path invariance: no policy, today's verdicts ────────────────────────
#
# Pinned from the code at HEAD 6db8b9f, before this change, on the same windows
# built without the new RoundFit fields (they did not exist). Each window
# triggers a new rule when a policy is passed -- checked beside the pin, so a
# window that stopped triggering anything could not keep the pin vacuously green.

SETTLE_FIELDS = ("evaluable", "settled", "participating", "excluded", "max_deviation_rel",
                 "n_rounds", "reason")


def _ceiling_window():
    rounds = []
    for r in range(3):
        rounds.append([ok(1, wobble(1, r)), ok(2, wobble(2, r)),
                       ok(3, FLAT * 2.0 ** r, **OVER),
                       failed(4, n_points_finite=40, n_points_above_ceiling=0),
                       failed(5, n_points_finite=40, n_points_above_ceiling=1)])
    return rounds


ERRATIC_PIN = {
    "evaluable": True, "settled": False, "participating": list(range(1, 17)), "excluded": {},
    "max_deviation_rel": 1.6470588235294117, "n_rounds": 3,
    "reason": "3 rounds, 16 channel(s): worst deviation 164.71% is outside 20.00%"}
CEILING_PIN = {
    "evaluable": True, "settled": False, "participating": [1, 2, 3],
    "excluded": {4: EXCLUDED_ABSENT, 5: EXCLUDED_ABSENT},
    "max_deviation_rel": 0.7142857142857142, "n_rounds": 3,
    "reason": "3 rounds, 3 channel(s): worst deviation 71.43% is outside 20.00%"}


@pytest.mark.parametrize("build, pin", [(lambda: window(16, {16: SPIKE}), ERRATIC_PIN),
                                        (_ceiling_window, CEILING_PIN)])
@pytest.mark.parametrize("board", [{"board_minimum": None}, {}])
def test_settle_check_no_policy_new_rule_windows_unchanged(build, pin, board):
    check = settle_check(build(), tol_rel=TOL, r1_bound_ohms=BOUND, **board)
    assert {f: getattr(check, f) for f in SETTLE_FIELDS} == pin
    assert check.by_well == {} and check.set_aside == []
    # Positive control: the same window does trigger a new rule under a policy.
    ruled = settle_check(build(), tol_rel=TOL, r1_bound_ohms=BOUND, policy=POLICY, **board)
    assert {f: getattr(ruled, f) for f in SETTLE_FIELDS} != pin


def _rate_invariance_rounds():
    return _rate_rounds({
        4: lambda r: ok(4, FLAT * 1.3 ** r, sigma_mode="value", **OVER),
        5: lambda r: failed(5, sigma_mode="unavailable"),
        6: lambda r: (failed(6, sigma_mode="unavailable") if r == 3
                      else ok(6, wobble(6, r), sigma_mode="value")),
    })


def test_rate_check_no_policy_new_rule_window_unchanged():
    kw = dict(tol_per_hour=RATE_TOL, tol_rel=TOL, board_minimum=None, r1_bound_ohms=BOUND)
    check = rate_check(_rate_invariance_rounds(), TIMES, **kw)
    assert (check.evaluable, check.settled) == (True, False)
    assert check.participating == [1, 2, 3, 4]
    assert check.excluded == {5: EXCLUDED_ABSENT, 6: EXCLUDED_ABSENT}
    assert (check.quiet, check.moving) == ([1, 2, 3], [4])
    assert check.reason == "1 channel(s) still moving above 0.3454 ln/h: ch4"
    assert {ch: wv.word for ch, wv in check.by_well.items()} == {
        1: SETTLE_SETTLED, 2: SETTLE_SETTLED, 3: SETTLE_SETTLED, 4: "rate_moving",
        5: EXCLUDED_ABSENT, 6: EXCLUDED_ABSENT}
    assert check.excluded_rounds == []
    # Positive control.
    assert rate_check(_rate_invariance_rounds(), TIMES, policy=POLICY, **kw).settled


def test_tracker_no_policy_erratic_window_unchanged():
    tracker = SettleTracker(tol_rel=TOL, n_rounds=3, board_minimum=None, r1_bound_ohms=BOUND,
                            rh_stability_pct=1.5)
    for i, row in enumerate(window(16, {16: SPIKE})):
        check = tracker.observe(row, rh_median_pct=40.0, t_s=600.0 * i)
    assert {f: getattr(check, f) for f in SETTLE_FIELDS} == ERRATIC_PIN
    assert check.by_well == {} and check.set_aside == []


def test_settle_tracker_default_policy_none():
    """The tool paths build trackers without the keyword; the default must be no policy."""
    assert SettleTracker().policy is None
    assert wiring.SettleOutcome(outcome=SETTLE_SETTLED, n_rounds=0,
                                held_s=0.0).as_dict()["set_aside"] == []
