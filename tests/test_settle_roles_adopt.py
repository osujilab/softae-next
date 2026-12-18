"""Settle roles, run half: ``run_adoption(roles=, allow_no_gating=)`` on the mock rig.

Ruling 2026-12-17 (``reread_joint_read_spec.md`` sec. 11). The hand-cast read of
``test_spectated_read_records``: wells 1-4, 4 the sheet's reference; with
``reread=True`` wells 1-2 are re-reads (2 altered). Mock rig, fake settle clock.
"""

from __future__ import annotations

import pytest

from softae.analysis.equilibration import (
    EXCLUDED_REFERENCE,
    EXCLUDED_SPECTATED,
    SETTLE_NOT_EVALUABLE,
    SETTLE_SETTLED,
)
from softae.core import campaign_adopt as adopt
from tests.test_spectated_read_records import _adopt, _rounds_by_channel


def _production(ns) -> dict[int, dict]:
    rows = [m for m in ns.rows if m.get("certification") is not None]
    assert len(rows) == len({m["channel"] for m in rows})
    return {m["channel"]: m for m in rows}


@pytest.mark.parametrize("every, rounds", [(0, lambda n: [0]),
                                           (2, lambda n: list(range(0, n, 2)))])
def test_run_adoption_roles_fresh_well_spectated_on_cadence_no_hold(tmp_path, every, rounds):
    """A freshly cast well the operator chose to spectate: read on the spectate cadence
    and at the production read, never gating, no thermal stamp (not a re-read)."""
    ns = _adopt(tmp_path, reread=False, roles={"spectated": [3]}, spectate_every=every)
    settle = ns.settle[0]
    n = settle["n_rounds"]

    assert settle["settle_outcome"] == SETTLE_SETTLED and 3 not in settle["participating"]
    assert settle["excluded"]["3"] == EXCLUDED_SPECTATED
    assert _rounds_by_channel(ns.rows)[3] == rounds(n)
    assert _rounds_by_channel(ns.rows)[1] == list(range(n))
    assert _production(ns)[3]["well_verdict"] == EXCLUDED_SPECTATED
    assert ns.read_tags[3]["settle_excluded"] == EXCLUDED_SPECTATED
    assert {m["thermal_history"] for m in ns.rows} == {""}
    assert ns.adoption["settle_spectated"] == {"channels": [3], "every": every}
    assert ns.adoption["settle_roles"] == {"gating": [1, 2], "reference": [4],
                                           "spectated": [3], "listed": [3],
                                           "allow_no_gating": False}


def test_run_adoption_roles_reread_well_declared_gating_measured_every_round(tmp_path):
    ns = _adopt(tmp_path, roles={"gating": [1]})
    settle = ns.settle[0]
    n = settle["n_rounds"]

    assert 1 in settle["participating"] and "1" not in settle["excluded"]
    assert settle["excluded"]["2"] == EXCLUDED_SPECTATED
    assert _rounds_by_channel(ns.rows)[1] == list(range(n))
    assert _rounds_by_channel(ns.rows)[2] == [0]
    assert _production(ns)[1]["well_verdict"] not in (EXCLUDED_SPECTATED, None)
    assert "settle_excluded" not in ns.read_tags[1]
    assert all(m["thermal_history"] for m in ns.rows)        # still a re-read
    assert ns.adoption["settle_roles"]["spectated"] == [2]
    assert set(settle["spectated_by_channel"]) == {"2"}


def test_run_adoption_roles_declared_reference_measured_every_round_never_gates(tmp_path):
    """A well the sheet does not call a reference, declared one: measured every round,
    excluded as ``reference``, relayed as a reference."""
    ns = _adopt(tmp_path, reread=False, roles={"reference": [3]})
    settle = ns.settle[0]

    assert settle["excluded"]["3"] == EXCLUDED_REFERENCE and 3 not in settle["participating"]
    assert settle["settle_excluded_references"] == [3, 4]
    assert _rounds_by_channel(ns.rows)[3] == list(range(settle["n_rounds"]))
    assert ns.read_tags[3]["settle_excluded"] == EXCLUDED_REFERENCE
    assert _production(ns)[3]["well_verdict"] == EXCLUDED_REFERENCE


def test_run_adoption_roles_absent_no_settle_roles_record(tmp_path):
    ns = _adopt(tmp_path)
    assert "settle_roles" not in ns.adoption
    assert ns.adoption["settle_spectated"] == {"channels": [1, 2], "every": 0}


@pytest.mark.parametrize("roles, words", [
    ({"gating": [1], "spectated": [1]}, ["more than one", "1 (gating, spectated)"]),
    ({"spectated": [4]}, ['role = "reference"', "[4]"]),       # settle_exclude = sheet ref 4
    ({"spectated": [3]}, ["no well gates", "allow_no_gating"]),  # 1-2 re-read, 4 reference
    ({"gating": [7]}, ["not part of this read", "[7]"]),
    ({"gatting": [3]}, ["unknown key"]),
])
def test_run_adoption_roles_bad_section_refused_before_write(tmp_path, roles, words):
    ns = _adopt(tmp_path, roles=roles)
    assert isinstance(ns.error, adopt.AdoptionRefused)
    for word in words:
        assert word in str(ns.error), (word, str(ns.error))
    assert ns.run_b is None and ns.events == []


def test_run_adoption_roles_no_gating_opt_in_holds_to_max_not_evaluable(tmp_path):
    """No well gates: the phase holds to max_hold_s (3000 s on this sheet) and, no
    well ever being judged, records not_evaluable; the read still runs."""
    ns = _adopt(tmp_path, roles={"spectated": [3]}, allow_no_gating=True)
    settle = ns.settle[0]

    assert ns.result.status == "done" and ns.result.n_measured == 4
    assert settle["participating"] == [] and settle["settle_outcome"] == SETTLE_NOT_EVALUABLE
    assert settle["held_s"] >= 3000.0
    assert {settle["excluded"][str(ch)] for ch in (1, 2, 3)} == {EXCLUDED_SPECTATED}
    assert settle["excluded"]["4"] == EXCLUDED_REFERENCE
    assert ns.adoption["settle_roles"]["allow_no_gating"] is True
    assert ns.adoption["settle_roles"]["gating"] == []
