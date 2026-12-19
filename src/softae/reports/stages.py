"""Campaign-name parsing and the realness class (spec §2.3, ruling R10).

No column holds a run's stage, so it is parsed from ``experiments.campaign``. The
vocabulary is an open set: a token not listed here parses as ``unparsed`` and its
realness falls back to ``workflow_mode``. Nothing is guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from softae.reports.contract import UNKNOWN

CAMPAIGN_RE = re.compile(
    r"^(?P<stage>[a-z0-9]+)_(?P<system>[a-z0-9-]+)_(?P<board>[A-Za-z0-9]+)_"
    r"(?P<date>\d{4}-\d{2}(-\d{2})?)(?P<suffix>.*)$")
BATCH_HAND_RE = re.compile(r"^batch(?P<n>\d+)hand$")
BATCH_SUFFIX_RE = re.compile(r"-batch(?P<n>\d+)$")

#: Ruled stages (ACTION_PLAN "Campaign stages", 2026-12-07) plus R10's fixed-design
#: stages; ``batch<N>hand`` is matched by :data:`BATCH_HAND_RE`.
REAL_STAGES = frozenset({"fixedcast", "refcast", "loop1", "auto"})
KNOWN_STAGES = REAL_STAGES | {"sim", "fakecast"}

#: ACTION_PLAN "Historical name" table, as the names appear in ``experiments.campaign``.
LEGACY_STAGES = {
    "rung3a_fake_cast": "fakecast",
    "rung3b_bench": "fixedcast",
    "rung3c_bench": "fixedcast",
    "rung3c_paa_bench": "fixedcast",
}

UNPARSED = "unparsed"
SIMULATION_MODES = frozenset({"simulation"})
INSTRUMENT_MODES = frozenset({"characterization", "commissioning"})
CAMPAIGN_MODES = frozenset({"campaign_adopt", "campaign_handcast"})
MANUAL_MODES = frozenset({"full", "Measure Only", "Full Protocol"})


@dataclass(frozen=True)
class StageParse:
    stage: str
    stage_token: str
    system: str
    board_token: str
    date_token: str
    suffix: str
    legacy: bool = False


def _is_real_stage(stage: str) -> bool:
    return stage in REAL_STAGES or bool(BATCH_HAND_RE.match(stage))


def parse_campaign(name: str | None) -> StageParse:
    """``fixedcast_peo-licl_NextBoard_2026-12-batch1`` → its five parts."""
    text = str(name or "")
    if text in LEGACY_STAGES:
        return StageParse(LEGACY_STAGES[text], text, UNKNOWN, UNKNOWN, UNKNOWN, "",
                          legacy=True)
    match = CAMPAIGN_RE.match(text)
    if match is None:
        return StageParse(UNPARSED, text, UNKNOWN, UNKNOWN, UNKNOWN, "")
    token = match["stage"]
    stage = token if token in KNOWN_STAGES or _is_real_stage(token) else UNPARSED
    return StageParse(stage, token, match["system"], match["board"], match["date"],
                      match["suffix"])


def realness(mode: str | None, stage: str) -> str:
    """§2.3, first row wins; the rows run from least real to most, so either piece of
    evidence can only make a run *less* real."""
    mode = str(mode or "")
    if mode in SIMULATION_MODES or stage == "sim":
        return "simulated"
    if stage == "fakecast":
        return "fake_dispense"
    if mode == "validation":
        return "validation"
    if mode in INSTRUMENT_MODES:
        return "instrument"
    if _is_real_stage(stage) or mode in CAMPAIGN_MODES:
        return "real"
    if mode in MANUAL_MODES:
        return "real_manual"
    return UNKNOWN


def batch_label(parse: StageParse) -> str | None:
    """``batch1`` from ``batch1hand_…`` or a ``…-batch1`` suffix; ``None`` otherwise."""
    for match in (BATCH_HAND_RE.match(parse.stage_token), BATCH_SUFFIX_RE.search(parse.suffix)):
        if match:
            return f"batch{int(match['n'])}"
    return None
