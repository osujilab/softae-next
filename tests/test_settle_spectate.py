"""Spectated wells, engine half: the ``spectated`` policy word and the cadence unit.

Ruling 2026-12-17 (``reread_joint_read_spec.md`` sec. 3.4): re-read wells are
measured on a sparser cadence (round 0 always) and the settle never holds on their
basis. Pure units, no rig and no store.
"""

from __future__ import annotations

import pytest

from softae.analysis.equilibration import (
    EXCLUDED_ABSENT,
    EXCLUDED_REFERENCE,
    EXCLUDED_SPECTATED,
    SETTLE_SETTLED,
    WELL_DRIFTING,
    WELL_ERRATIC,
    RoundFit,
    WellPolicy,
    rate_check,
    settle_check,
)
from softae.analysis.settle_spectate import (
    DEFAULT_SPECTATE_EVERY,
    SPECTATOR_REASON,
    SpectatePlan,
    cadence_words,
    spectator_records,
    spectator_verdicts,
)

TOL = 0.2


def _fit(ch: int, sigma: float, **shape) -> RoundFit:
    return RoundFit(channel=ch, sigma=sigma, r1_ohms=1.0 / sigma, basis="fitted", **shape)


def _window(series: dict[int, list[float]]) -> list[list[RoundFit]]:
    n = len(next(iter(series.values())))
    return [[_fit(ch, values[i]) for ch, values in series.items()] for i in range(n)]


FLAT = [1e-4, 1.01e-4, 1e-4]
DRIFTING = [1e-4, 1.5e-4, 2.25e-4]
ERRATIC = [1e-4, 1.5e-4, 1e-4]


# ── the policy word ──────────────────────────────────────────────────────────

def test_policy_exclusion_spectated_channel_word_spectated():
    window = _window({1: FLAT, 2: FLAT, 7: DRIFTING})
    # A spectated well's unmeasured round is a placeholder; it must not read `absent`.
    window[1] = [fit for fit in window[1] if fit.channel != 7]
    policy = WellPolicy(spectated_channels=frozenset({7}))

    check = settle_check(window, tol_rel=TOL, board_minimum=None, policy=policy)
    rate = rate_check(window * 3, [float(i) * 3600 for i in range(9)],
                      tol_per_hour=0.5, board_minimum=None, policy=policy)

    assert check.excluded[7] == EXCLUDED_SPECTATED != EXCLUDED_ABSENT
    assert check.by_well[7].word == EXCLUDED_SPECTATED
    assert check.participating == [1, 2]
    assert rate.excluded[7] == EXCLUDED_SPECTATED
    assert rate.by_well[7].word == EXCLUDED_SPECTATED


def test_well_policy_reference_spectated_overlap_refused():
    with pytest.raises(ValueError, match="both reference and spectated"):
        WellPolicy(reference_channels=frozenset({4, 5}), spectated_channels=frozenset({5}))
    assert WellPolicy(reference_channels=frozenset({4}),
                      spectated_channels=frozenset({5})).spectated_channels == {5}
    # The reference word still wins its own well.
    check = settle_check(_window({1: FLAT, 4: FLAT, 5: FLAT}), tol_rel=TOL,
                         board_minimum=None,
                         policy=WellPolicy(reference_channels=frozenset({4}),
                                           spectated_channels=frozenset({5})))
    assert check.excluded == {4: EXCLUDED_REFERENCE, 5: EXCLUDED_SPECTATED}


def test_settle_check_spectated_drifting_well_does_not_block_settled():
    window = _window({1: FLAT, 2: FLAT, 3: FLAT, 9: DRIFTING})

    spectated = settle_check(window, tol_rel=TOL, board_minimum=None,
                             policy=WellPolicy(spectated_channels=frozenset({9})))
    # Positive control: the same well, judged, holds the board.
    judged = settle_check(window, tol_rel=TOL, board_minimum=None, policy=WellPolicy())

    assert spectated.settled and spectated.participating == [1, 2, 3]
    assert not judged.settled
    assert judged.by_well[9].word == WELL_DRIFTING


def test_settle_check_spectated_wells_not_counted_in_erratic_allowance():
    gating = {1: FLAT, 2: FLAT, 3: ERRATIC, 4: ERRATIC}       # 2 erratic of 4: allowance 1
    extra = {11: FLAT, 12: FLAT, 13: FLAT, 14: FLAT}
    window = _window({**gating, **extra})

    spectated = settle_check(window, tol_rel=TOL, board_minimum=None,
                             policy=WellPolicy(spectated_channels=frozenset(extra)))
    alone = settle_check(_window(gating), tol_rel=TOL, board_minimum=None,
                         policy=WellPolicy())
    # Positive control: the same four wells judged raise the allowance to 2.
    judged = settle_check(window, tol_rel=TOL, board_minimum=None, policy=WellPolicy())

    assert not spectated.settled
    assert "allowance of 1 for 4 judged" in spectated.reason
    assert (spectated.settled, spectated.reason, spectated.set_aside) == (
        alone.settled, alone.reason, alone.set_aside)
    assert judged.settled and judged.set_aside == [3, 4]
    assert spectated.by_well[3].word == WELL_ERRATIC


def test_rate_check_spectated_shape_does_not_arm_gating_consensus():
    """Gating wells carry no fit shape; spectated wells do. ``consensus_unavailable``
    is the gating wells' answer, so it must not flip because spectated wells exist."""
    times = [float(i) * 3600 for i in range(7)]
    gating = [[RoundFit(channel=ch, sigma=1e-4, r1_ohms=1e4, basis="fitted")
               for ch in (1, 2)] for _ in times]
    shaped = [row + [_fit(9, 1e-4, arc_state="closed", sigma_mode="value")]
              for row in gating]
    kwargs = dict(tol_per_hour=0.5, board_minimum=None)

    alone = rate_check(gating, times, policy=WellPolicy(), **kwargs)
    spectated = rate_check(shaped, times,
                           policy=WellPolicy(spectated_channels=frozenset({9})), **kwargs)
    judged = rate_check(shaped, times, policy=WellPolicy(), **kwargs)   # control

    assert alone.consensus_unavailable is True
    assert spectated.consensus_unavailable is True
    assert judged.consensus_unavailable is False
    assert (spectated.settled, spectated.reason, spectated.participating) == (
        alone.settled, alone.reason, alone.participating)


# ── the cadence ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("every, rounds", [
    (1, [0, 1, 2, 3, 4, 5, 6]),
    (2, [0, 2, 4, 6]),
    (3, [0, 3, 6]),
])
def test_spectate_plan_measures_round_zero_and_every_nth(every, rounds):
    plan = SpectatePlan(frozenset({1}), every)
    assert [i for i in range(7) if plan.measures(i)] == rounds
    assert plan.planned_rounds(7) == rounds


def test_spectate_plan_every_zero_measures_round_zero_only():
    """Ruling 2026-12-17 (later, spec sec. 10): 0 = round 0 only, and it is the default."""
    plan = SpectatePlan(frozenset({1, 2}))
    channels = [1, 17, 2, 18]

    assert DEFAULT_SPECTATE_EVERY == 0 and plan.every == 0
    assert [i for i in range(7) if plan.measures(i)] == [0]
    assert plan.planned_rounds(7) == [0] and plan.planned_rounds(0) == []
    assert plan.round_channels(0, channels) == [17, 18, 1, 2]
    assert all(plan.round_channels(i, channels) == [17, 18] for i in range(1, 7))


@pytest.mark.parametrize("every, words", [
    (0, "at the start of settle and at the production read only"),
    (1, "every round"), (2, "every 2nd round"), (3, "every 3rd round"),
    (11, "every 11th round"), (22, "every 22nd round"),
])
def test_cadence_words_every_phrase_no_zeroth_round(every, words):
    assert cadence_words(every) == words


@pytest.mark.parametrize("every", [-1, -2, 1.5, True, "2", None])
def test_spectate_plan_measures_invalid_every_refused(every):
    with pytest.raises(ValueError, match="spectate_every"):
        SpectatePlan(frozenset({1}), every)


def test_spectate_plan_round_channels_gating_first():
    plan = SpectatePlan(frozenset({1, 2, 3}), 2)
    channels = [1, 17, 2, 18, 3, 32]
    assert plan.round_channels(0, channels) == [17, 18, 32, 1, 2, 3]
    assert plan.round_channels(1, channels) == [17, 18, 32]
    assert plan.round_channels(2, channels) == [17, 18, 32, 1, 2, 3]


# ── the spectator word ───────────────────────────────────────────────────────

def _rounds(n: int, every: int, series: dict[int, list[float | None]]) -> list[list[RoundFit]]:
    """*n* rounds of gating ch1 (flat) plus spectated wells on their planned rounds.

    ``series[ch][k]`` is the k-th planned round's σ; ``None`` = the sweep failed to run.
    """
    plan = SpectatePlan(frozenset(series), every)
    out, k = [], 0
    for i in range(n):
        row = [_fit(1, 1e-4)]
        if plan.measures(i):
            row += [RoundFit(channel=ch) if values[k] is None else _fit(ch, values[k])
                    for ch, values in series.items()]
            k += 1
        out.append(row)
    return out


def test_spectator_verdicts_drifting_series_word_drifting():
    plan = SpectatePlan(frozenset({9, 10}), 2)
    rounds = _rounds(7, 2, {9: [1e-4, 1.5e-4, 2.25e-4, 3.4e-4], 10: [1e-4] * 4})

    verdicts = spectator_verdicts(rounds, plan, n_rounds=3, tol_rel=TOL, r1_bound_ohms=None)

    assert verdicts[9].word == WELL_DRIFTING
    assert verdicts[10].word == SETTLE_SETTLED
    assert set(verdicts) == {9, 10}                     # the gating well is not here
    assert all(v.reason.startswith(SPECTATOR_REASON) for v in verdicts.values())


def test_spectator_verdicts_fewer_than_n_rounds_none():
    plan = SpectatePlan(frozenset({9}), 2)
    rounds = _rounds(4, 2, {9: [1e-4, 1e-4]})          # planned rounds 0 and 2 only
    assert spectator_verdicts(rounds, plan, n_rounds=3, tol_rel=TOL,
                              r1_bound_ohms=None) is None
    assert spectator_verdicts(rounds + _rounds(1, 1, {9: [1e-4]}), plan, n_rounds=3,
                              tol_rel=TOL, r1_bound_ohms=None) is not None


def test_spectator_records_every_zero_no_word_reason_by_design():
    """One settle point by design: no word, and the reason does not read as a
    missed round."""
    plan = SpectatePlan(frozenset({9}), 0)
    rounds = _rounds(7, 0, {9: [1e-4]})

    assert spectator_verdicts(rounds, plan, n_rounds=3, tol_rel=TOL,
                              r1_bound_ohms=None) is None
    record = spectator_records(rounds, plan, {9: (0,)}, n_rounds=3, tol_rel=TOL,
                               r1_bound_ohms=None)[9]
    assert (record.rounds, record.window_rounds) == ((0,), ())
    assert record.spectator_word is None and record.deviation_rel is None
    assert record.reason.startswith(SPECTATOR_REASON)
    assert "one settle point by design" in record.reason
    assert "fewer than" not in record.reason


def test_spectator_verdicts_missed_planned_round_word_absent():
    """Round 4's sweep never ran. The window is the PLANNED rounds 2, 4, 6, so the
    well reads ``absent`` -- not ``settled`` over the measured rounds 0, 2, 6."""
    plan = SpectatePlan(frozenset({9}), 2)
    rounds = _rounds(7, 2, {9: [1e-4, 1e-4, None, 1e-4]})

    verdicts = spectator_verdicts(rounds, plan, n_rounds=3, tol_rel=TOL, r1_bound_ohms=None)

    assert verdicts[9].word == EXCLUDED_ABSENT
