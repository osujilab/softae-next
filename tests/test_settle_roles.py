"""Settle roles, resolver half: one resolution the plan page and the run both use.

Ruling 2026-12-17 (``reread_joint_read_spec.md`` sec. 11): a well's settle role --
gating, reference, spectated -- is a declared per-run choice; with no roles section
the defaults are today's (re-read -> spectated, hand ``role = "reference"`` ->
reference, every other well gates). Pure units plus the engine, no rig.
"""

from __future__ import annotations

import pytest

from softae.analysis.equilibration import SETTLE_CEILING, SETTLE_SETTLED, WELL_DRIFTING
from softae.analysis.settle_spectate import SpectatePlan
from softae.core.campaign_adopt_plan import AdoptedWell
from softae.core.settle_roles import ResolvedRoles, RolesRefused, describe_record, resolve_roles
from tests.test_settle_spectate_wiring import GATING, REFERENCE, SPECTATED, _drive

READ = (1, 2, 3, 4, 5, 6)
REREAD, HAND_REFS = (1, 2), frozenset({6})


def _wells(channels=READ, reread=REREAD) -> tuple[AdoptedWell, ...]:
    return tuple(AdoptedWell(channel=ch, sample_uuid=f"SAM-{ch}", iteration=0, params={},
                             predicted_thickness_um=200.0,
                             reread_of=("first_read",) if ch in reread else ())
                 for ch in channels)


def _resolve(declared=None, **kw) -> ResolvedRoles:
    return resolve_roles(_wells(), declared, hand_references=HAND_REFS, **kw)


def _sets(roles: ResolvedRoles) -> tuple[set, set, set]:
    return set(roles.gating), set(roles.reference), set(roles.spectated)


# ── defaults and overrides ───────────────────────────────────────────────────

def test_resolve_roles_no_section_defaults_reproduce_todays_sets():
    roles = _resolve()
    assert _sets(roles) == ({3, 4, 5}, {6}, {1, 2})
    assert roles.declared is False and roles.listed == frozenset()
    # An empty section declares nothing: the same sets, but it is a declared choice.
    empty = _resolve({})
    assert _sets(empty) == _sets(roles) and empty.declared is True


def test_resolve_roles_listing_overrides_defaults():
    roles = _resolve({"gating": [1], "spectated": [3], "reference": [4]})
    assert _sets(roles) == ({1, 5}, {4, 6}, {2, 3})
    assert roles.listed == frozenset({1, 3, 4})


def test_resolve_roles_hand_reference_listed_as_reference_agrees():
    assert _sets(_resolve({"reference": [6]})) == ({3, 4, 5}, {6}, {1, 2})


def test_resolve_roles_no_section_no_gating_well_not_refused():
    """Today an all-reference/all-spectated read warns on the plan page and runs to
    its ceiling; without a roles section that stays so."""
    roles = resolve_roles(_wells((1, 2, 6)), None, hand_references=HAND_REFS)
    assert _sets(roles) == (set(), {6}, {1, 2})


def test_resolve_roles_no_gating_opt_in_allowed():
    roles = _resolve({"spectated": [3, 4, 5]}, allow_no_gating=True)
    assert _sets(roles) == (set(), {6}, {1, 2, 3, 4, 5})
    assert roles.as_record()["allow_no_gating"] is True


# ── refusals ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("declared, hand_refs, reread, words", [
    ({"gate": [3]}, HAND_REFS, REREAD, ["unknown key", "gate"]),
    ({"gating": [3], "spectated": [3, 4]}, HAND_REFS, REREAD,
     ["more than one", "3 (gating, spectated)"]),
    ({"gating": [9, 12]}, HAND_REFS, REREAD, ["not part of this read", "[9, 12]"]),
    ({"gating": [6]}, HAND_REFS, REREAD, ['role = "reference"', "[6]", "gating"]),
    ({"spectated": [6]}, HAND_REFS, REREAD, ['role = "reference"', "[6]", "spectated"]),
    ({"spectated": [3, 4, 5]}, HAND_REFS, REREAD, ["no well gates", "allow_no_gating"]),
    (None, frozenset({1}), REREAD, ["[1]", "both reference and re-read"]),
    ({"gating": [True]}, HAND_REFS, REREAD, ["gating", "True", "electrode"]),
    ({"gating": [3.0]}, HAND_REFS, REREAD, ["gating", "3.0", "electrode"]),
    ({"gating": [-3]}, HAND_REFS, REREAD, ["gating", "-3", "electrode"]),
    ({"gating": "3"}, HAND_REFS, REREAD, ["gating", "list of electrodes"]),
    ({"gating": 3}, HAND_REFS, REREAD, ["gating", "list of electrodes"]),
])
def test_resolve_roles_bad_section_refused_naming_wells(declared, hand_refs, reread, words):
    with pytest.raises(RolesRefused) as caught:
        resolve_roles(_wells(reread=reread), declared, hand_references=hand_refs)
    assert isinstance(caught.value, ValueError)
    for word in words:
        assert word in str(caught.value), (word, str(caught.value))


def test_resolve_roles_several_problems_named_in_one_refusal():
    with pytest.raises(RolesRefused) as caught:
        _resolve({"gating": [6, 9], "spectated": [3], "reference": [3]})
    text = str(caught.value)
    assert "3 (reference, spectated)" in text and "[9]" in text and "[6]" in text


# ── the record and the page text ─────────────────────────────────────────────

def test_resolved_roles_as_record_keys_and_describe_shape():
    roles = _resolve({"gating": [1], "spectated": [3], "reference": [4]})
    assert roles.as_record() == {"gating": [1, 5], "reference": [4, 6], "spectated": [2, 3],
                                 "listed": [1, 3, 4], "allow_no_gating": False}
    assert roles.describe() == ("gating 1, 5; reference 4, 6; spectated 2-3; "
                                "listed in the roles section: 1, 3-4")
    assert describe_record(roles.as_record()) == roles.describe()
    assert _resolve().describe() == ("gating 3-5; reference 6; spectated 1-2; "
                                     "no roles section, all by default")
    assert _resolve({"spectated": [3, 4, 5]}, allow_no_gating=True).describe() == (
        "gating none; reference 6; spectated 1-5; listed in the roles section: 3-5; "
        "no well gates (allowed): the settle holds to max_hold_s and reports "
        "not_evaluable")


# ── the engine under resolved roles ──────────────────────────────────────────

async def _drive_roles(roles: ResolvedRoles):
    assert roles.reference == frozenset({REFERENCE})
    spectate = SpectatePlan(roles.spectated, 0) if roles.spectated else None
    return await _drive(spectate=spectate, extra=SPECTATED)


@pytest.mark.asyncio
async def test_resolve_roles_reread_well_declared_gating_gates_and_holds():
    """Wells 11-13 are re-reads; 11 drifts. By default it is spectated and the
    settle passes; declared gating, it is judged and holds the settle to its ceiling."""
    wells = _wells((*GATING, REFERENCE, *SPECTATED), reread=SPECTATED)
    default = resolve_roles(wells, None, hand_references={REFERENCE})
    declared = resolve_roles(wells, {"gating": [11]}, hand_references={REFERENCE})

    outcome, _raws, _m = await _drive_roles(default)
    gated, _raws, measured = await _drive_roles(declared)

    assert outcome.outcome == SETTLE_SETTLED
    assert gated.outcome == SETTLE_CEILING
    assert gated.deviation_by_channel[11].word == WELL_DRIFTING
    assert all(11 in wells for wells in measured)


@pytest.mark.asyncio
async def test_resolve_roles_fresh_well_declared_spectated_measured_twice_no_hold():
    """Well 11 is freshly cast and drifts: by default it gates and holds the settle;
    declared spectated, it is read in round 0 only and the settle passes."""
    wells = _wells((*GATING, REFERENCE, *SPECTATED), reread=())
    default = resolve_roles(wells, None, hand_references={REFERENCE})
    declared = resolve_roles(wells, {"spectated": [11, 12, 13]},
                             hand_references={REFERENCE})

    held, _raws, _m = await _drive_roles(default)
    outcome, _raws, measured = await _drive_roles(declared)

    assert default.spectated == frozenset() and held.outcome == SETTLE_CEILING
    assert outcome.outcome == SETTLE_SETTLED
    assert [i for i, wells in enumerate(measured) if 11 in wells] == [0]
    assert outcome.spectated[11].rounds == (0,)
