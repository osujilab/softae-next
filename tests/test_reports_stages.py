"""Campaign-name parsing and realness (spec §2.3, ruling R10). Pure functions only."""

from __future__ import annotations

import pytest

from softae.reports.stages import batch_label, parse_campaign, realness


@pytest.mark.parametrize("name, stage, system, board, date, suffix", [
    ("fixedcast_peo-licl_NextBoard_2026-12-batch1", "fixedcast", "peo-licl", "NextBoard",
     "2026-12", "-batch1"),
    ("fixedcast_peo-paa_NewBoard1_2026-12b", "fixedcast", "peo-paa", "NewBoard1", "2026-12", "b"),
    ("refcast_peo-paa_NewBoard1_2026-12-14", "refcast", "peo-paa", "NewBoard1", "2026-12-14", ""),
    ("batch2hand_peo-licl_NextBoard_2026-12", "batch2hand", "peo-licl", "NextBoard", "2026-12",
     ""),
])
def test_parse_campaign_ruled_names_split_into_five_parts(name, stage, system, board, date,
                                                          suffix):
    got = parse_campaign(name)
    assert (got.stage, got.system, got.board_token, got.date_token, got.suffix) == \
        (stage, system, board, date, suffix)


@pytest.mark.parametrize("name, stage", [("rung3a_fake_cast", "fakecast"),
                                         ("rung3b_bench", "fixedcast"),
                                         ("rung3c_paa_bench", "fixedcast")])
def test_parse_campaign_legacy_name_maps_through_historical_table(name, stage):
    got = parse_campaign(name)
    assert got.stage == stage and got.legacy


@pytest.mark.parametrize("name", ["manual", "bo_campaign", "eis_validate:probe-3ch", None,
                                  "newstage_peo-licl_NextBoard_2026-12"])
def test_parse_campaign_unknown_token_is_unparsed_never_guessed(name):
    got = parse_campaign(name)
    assert got.stage == "unparsed"


@pytest.mark.parametrize("mode, campaign, expected", [
    ("simulation", "bo_campaign", "simulated"),
    ("campaign_adopt", "sim_peo-licl_X_2026-12", "simulated"),       # stage makes it less real
    ("autonomous", "rung3a_fake_cast", "fake_dispense"),
    ("validation", "eis_validate:probe-3ch", "validation"),
    ("commissioning", "dev", "instrument"),
    ("characterization", "dev", "instrument"),
    ("autonomous", "fixedcast_peo-licl_NextBoard_2026-12-batch1", "real"),
    ("campaign_adopt", "batch1hand_peo-licl_NextBoard_2026-12", "real"),
    ("campaign_handcast", "dev", "real"),
    ("full", "manual", "real_manual"),
    ("Measure Only", "dev", "real_manual"),
    ("autonomous", "newstage_peo-licl_NextBoard_2026-12", "unknown"),
    ("Formulate Only", "dev", "unknown"),
])
def test_realness_table_first_row_wins_least_real(mode, campaign, expected):
    assert realness(mode, parse_campaign(campaign).stage) == expected


@pytest.mark.parametrize("name, label", [
    ("batch1hand_peo-licl_NextBoard_2026-12", "batch1"),
    ("fixedcast_peo-licl_NextBoard_2026-12-batch2", "batch2"),
    ("fixedcast_peo-paa_NewBoard1_2026-12b", None),
])
def test_batch_label_from_stage_or_suffix_else_none(name, label):
    assert batch_label(parse_campaign(name)) == label
