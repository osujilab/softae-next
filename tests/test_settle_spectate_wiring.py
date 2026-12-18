"""Spectated wells, wiring half: ``drive_settle_phase(spectate=)`` and the relay.

The hard requirement (ruling 2026-12-17): the gating wells' verdict is the same
with and without spectated wells beside them, and a spectator word is never
stored where a gate verdict lives. Fabricated rounds on a fake clock.
"""

from __future__ import annotations

import json

import pytest

from softae.analysis.equilibration import (
    EXCLUDED_REFERENCE,
    EXCLUDED_SPECTATED,
    SETTLE_CEILING,
    SETTLE_CRITERION_BOTH,
    SETTLE_CRITERION_DEVIATION,
    SETTLE_CRITERION_RATE,
    SETTLE_SETTLED,
    WELL_DRIFTING,
    RoundFit,
)
from softae.analysis.settle_spectate import SpectatePlan
from softae.core.autonomous_wiring import (
    SettleOutcome,
    drive_settle_phase,
    settle_relay_tags,
)
from softae.core.run_plan import SettlePlan

GATING = (1, 2, 3, 4)
REFERENCE = 5
SPECTATED = (11, 12, 13)
ROUND_S = 1900.0


def _gating_sigma(ch: int, i: int) -> float:
    return {1: 1e-4, 2: 2e-4 * (1 + 0.01 * (-1) ** i),
            3: 1e-4 * 2.0 ** max(0, 3 - i),                 # settles from round 3
            4: 3e-4 * (1 + 0.3 * (-1) ** i) if i < 3 else 3e-4}[ch]


def _spectated_sigma(ch: int, i: int) -> float:
    return {11: 1e-4 * 1.5 ** i, 12: 1e-4, 13: 1e-4 * (1 + 0.5 * (-1) ** i)}[ch]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.t += float(seconds)


async def _drive(*, spectate: SpectatePlan | None, extra: tuple[int, ...] = (),
                 criterion: str = SETTLE_CRITERION_DEVIATION, flat: bool = False,
                 **plan_over):
    """Gating 1-4, reference 5; *extra* wells measured per *spectate* (every round if None)."""
    clock = Clock()
    plan = SettlePlan(**{**dict(round_period_s=240.0, min_hold_s=0.0, max_hold_s=30_000.0,
                                settle_n_rounds=3, settle_min_channels=3,
                                rh_stability_pct=1.5, criterion=criterion,
                                rate_tol_dec_per_h=(None if criterion ==
                                                    SETTLE_CRITERION_DEVIATION else 0.05)),
                         **plan_over})
    channels = [*GATING, REFERENCE, *extra]
    measured: list[list[int]] = []

    async def measure_round(i: int):
        wells = channels if spectate is None else spectate.round_channels(i, channels)
        measured.append(list(wells))
        clock.t += ROUND_S                     # a fixed round length: timing is not under test
        return {ch: ("raw", i, ch) for ch in wells}

    def fits_from(raws):
        fits = []
        for ch in channels:
            raw = raws.get(ch)
            if raw is None or ch == REFERENCE:
                fits.append(RoundFit(channel=ch, basis="absent"))
                continue
            i = raw[1]
            sigma = (_spectated_sigma(ch, i) if ch not in GATING
                     else 1e-4 if flat else _gating_sigma(ch, i))
            fits.append(RoundFit(channel=ch, sigma=sigma, r1_ohms=1.0 / sigma,
                                 basis="fitted", arc_state="closed", sigma_mode="value",
                                 quality_verdict="accept"))
        return fits

    outcome, last_raws = await drive_settle_phase(
        plan, channels=channels, measure_round=measure_round, fits_from=fits_from,
        r1_bound_ohms=1.0, rh_for_round=lambda i: 22.0 + 0.2 * (i % 2),
        sleep=clock.sleep, now=clock.now, reference_channels=[REFERENCE],
        spectate=spectate)
    return outcome, last_raws, measured


def _gating_view(outcome: SettleOutcome) -> dict:
    """Every gate statistic, restricted to the gating and reference wells."""
    keep = set(GATING) | {REFERENCE}
    record = outcome.as_dict()
    for key in ("excluded", "deviation_by_channel", "by_channel"):
        record[key] = {k: v for k, v in record[key].items() if int(k) in keep}
    record.pop("spectate_every", None)
    record.pop("spectated_by_channel", None)
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("criterion", [SETTLE_CRITERION_DEVIATION, SETTLE_CRITERION_BOTH,
                                       SETTLE_CRITERION_RATE])
# every=1 too: every window then holds a spectrum from each spectated well, so the
# policy word -- not an unmeasured round reading `absent` -- is what keeps it out.
# every=0 (the default since spec sec. 10): round 0 only.
@pytest.mark.parametrize("every", [0, 1, 2])
async def test_drive_settle_phase_gating_record_identical_with_and_without_spectated(
        criterion, every):
    alone, _raws, _m = await _drive(spectate=None, criterion=criterion)
    with_spectated, _raws, _m = await _drive(
        spectate=SpectatePlan(frozenset(SPECTATED), every), extra=SPECTATED,
        criterion=criterion)
    # Positive control: the same extra wells fed in as judged wells change the record.
    as_judged, _raws, _m = await _drive(spectate=None, extra=SPECTATED, criterion=criterion)

    assert _gating_view(with_spectated) == _gating_view(alone)
    assert _gating_view(as_judged) != _gating_view(alone)
    assert alone.outcome == SETTLE_SETTLED


@pytest.mark.asyncio
@pytest.mark.parametrize("every", [1, 2])
async def test_drive_settle_phase_spectated_drift_does_not_hold_settle(every):
    outcome, _raws, measured = await _drive(
        spectate=SpectatePlan(frozenset(SPECTATED), every), extra=SPECTATED)
    # Positive control: no `spectate`, and the drifting well 11 holds to the ceiling.
    control, _raws, _m = await _drive(spectate=None, extra=SPECTATED)

    assert outcome.outcome == SETTLE_SETTLED
    assert outcome.spectated[11].spectator_word == WELL_DRIFTING
    assert control.outcome == SETTLE_CEILING
    assert control.deviation_by_channel[11].word == WELL_DRIFTING
    # Spectated wells were read on even rounds only, after the gating wells.
    for i, wells in enumerate(measured):
        assert wells[:5] == [*GATING, REFERENCE]
        assert wells[5:] == (list(SPECTATED) if i % every == 0 else [])


@pytest.mark.asyncio
async def test_drive_settle_phase_spectate_zero_later_rounds_measure_gating_wells_only():
    """Spec sec. 10: with 0 the spectated wells are read in round 0, after the gating
    and reference wells, and in no later round; no spectator word, by design."""
    outcome, last_raws, measured = await _drive(
        spectate=SpectatePlan(frozenset(SPECTATED), 0), extra=SPECTATED)
    alone, _raws, _m = await _drive(spectate=None)

    assert len(measured) == outcome.n_rounds >= 4
    assert measured[0] == [*GATING, REFERENCE, *SPECTATED]
    assert all(wells == [*GATING, REFERENCE] for wells in measured[1:])
    assert _gating_view(outcome) == _gating_view(alone)
    assert outcome.spectate_every == 0
    for ch in SPECTATED:
        assert outcome.spectated[ch].rounds == (0,)
        assert outcome.spectated[ch].spectator_word is None
        assert last_raws[ch] == ("raw", 0, ch)
    assert ", 3 spectated (at the start of settle and at the production read only)," in (
        outcome.describe())


@pytest.mark.asyncio
async def test_drive_settle_phase_early_stop_spectated_have_round_zero():
    """Gating wells flat from round 0 stop the phase at round 2's end; with every
    3rd round the spectated wells were read in round 0 only -- and were read."""
    outcome, last_raws, measured = await _drive(
        spectate=SpectatePlan(frozenset(SPECTATED), 3), extra=SPECTATED, flat=True)

    assert outcome.outcome == SETTLE_SETTLED and outcome.n_rounds == 3
    assert set(SPECTATED) <= set(measured[0])
    for ch in SPECTATED:
        assert outcome.spectated[ch].rounds == (0,)
        assert outcome.spectated[ch].spectator_word is None
        assert last_raws[ch] == ("raw", 0, ch)


@pytest.mark.asyncio
async def test_drive_settle_phase_last_raws_spectated_from_newest_spectated_round():
    # A fixed 4-round trace (rounds 0-3): the last round is odd, so no spectated well in it.
    outcome, last_raws, measured = await _drive(
        spectate=SpectatePlan(frozenset(SPECTATED), 2), extra=SPECTATED,
        min_hold_s=3 * (ROUND_S + 240.0), max_hold_s=3 * (ROUND_S + 240.0))

    assert outcome.n_rounds == 4
    assert not set(SPECTATED) & set(measured[-1])
    for ch in SPECTATED:
        assert last_raws[ch] == ("raw", 2, ch)
        assert outcome.spectated[ch].rounds == (0, 2)
    for ch in GATING:
        assert last_raws[ch] == ("raw", 3, ch)


#: The keys `settle.json` carried before spectated wells existed.
PRE_SPECTATE_KEYS = [
    "settle_outcome", "n_rounds", "held_s", "participating", "excluded",
    "max_deviation_rel", "noise_floor_rel", "tolerance_achievable", "endorsement",
    "rh_spread_pct", "rh_stability_pct", "rh_limited", "rh_unreadable", "by_channel",
    "deviation_by_channel", "set_aside", "min_hold_s", "floor_held_rounds"]


@pytest.mark.asyncio
async def test_settle_outcome_as_dict_without_spectate_keys_unchanged():
    plain, _raws, _m = await _drive(spectate=None)
    spectated, _raws, _m = await _drive(spectate=SpectatePlan(frozenset(SPECTATED), 2),
                                        extra=SPECTATED)

    assert list(plain.as_dict()) == PRE_SPECTATE_KEYS
    assert "spectated" not in plain.describe()
    assert list(spectated.as_dict()) == PRE_SPECTATE_KEYS + [
        "spectate_every", "spectated_by_channel"]
    assert ", 3 spectated (every 2nd round)," in spectated.describe()
    json.dumps(spectated.as_dict())


@pytest.mark.asyncio
@pytest.mark.parametrize("criterion, gate_record", [
    (SETTLE_CRITERION_DEVIATION, "deviation_by_channel"),
    (SETTLE_CRITERION_RATE, "by_channel"),
])
async def test_settle_relay_tags_spectated_well_verdict_spectated(criterion, gate_record):
    outcome, _raws, _m = await _drive(spectate=SpectatePlan(frozenset(SPECTATED), 2),
                                      extra=SPECTATED, criterion=criterion)
    channels = [*GATING, REFERENCE, *SPECTATED]
    tags = settle_relay_tags(outcome, channels, reference_channels=[REFERENCE],
                             spectated_channels=SPECTATED)
    record = outcome.as_dict()

    assert outcome.spectated[11].spectator_word == WELL_DRIFTING
    for ch in SPECTATED:
        assert tags[ch]["settle_excluded"] == EXCLUDED_SPECTATED
        assert tags[ch]["well_verdict"] == EXCLUDED_SPECTATED
        # The gate's records carry the gate word; the spectator word lives apart.
        assert record["excluded"][str(ch)] == EXCLUDED_SPECTATED
        assert record[gate_record][str(ch)]["word"] == EXCLUDED_SPECTATED
        assert "word" not in record["spectated_by_channel"][str(ch)]
    assert tags[REFERENCE]["settle_excluded"] == EXCLUDED_REFERENCE
    assert all("settle_excluded" not in tags[ch] for ch in GATING)
    # Without the keyword the spectated wells carry no settle_excluded tag.
    assert all("settle_excluded" not in tag for ch, tag in settle_relay_tags(
        outcome, channels, reference_channels=[REFERENCE]).items() if ch in SPECTATED)
