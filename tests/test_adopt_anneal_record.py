"""E1: the adopt plan's anneal record reads the operator's sheet and the driver's events.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §5, §9 E1 (ruling Q5, 2026-12-14).
``_anneal_record`` is exercised directly over event lists in the shapes the narrator
writes: the hand-cast sheet event (``campaign_handcast``) and the temperature
driver's ``anneal_hold_started`` / ``anneal_hold_ended``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from softae.core import campaign_adopt_plan as plan

SPEC = SimpleNamespace(run_plan=SimpleNamespace(phases=()))
SHEET = {"type": plan.HANDCAST_ANNEAL_EVENT, "ts": "2026-12-14T19:00:00+00:00",
         "method": "manual GUI", "setpoint_C": 95.0, "rh_pct": 22.0,
         "ramp": "step (GUI Set)", "hold_started_at": "2026-12-14T16:10:00Z",
         "hold_ended_at": "2026-12-14T18:10:00Z", "note": "by hand",
         "source": "operator (sheet)"}
DRIVER_START = {"type": "anneal_hold_started", "ts": "2026-12-10T05:18:06+00:00",
                "target_C": 95.0, "hold_s": 7200.0}
DRIVER_END = {"type": "anneal_hold_ended", "ts": "2026-12-10T07:18:06+00:00",
              "target_C": 95.0, "held_s": 7200.0}


def _record(tmp_path, events, ended=None, note=None):
    return plan._anneal_record(SPEC, events, tmp_path, ended_utc=ended, note=note)


def test_anneal_record_sheet_start_and_end_source_operator(tmp_path):
    record, refusals = _record(tmp_path, [SHEET])
    assert refusals == []
    assert record.source == plan.ANNEAL_SOURCE_OPERATOR
    assert record.reported_via == plan.REPORTED_VIA_SHEET
    assert record.actual_hold_s == pytest.approx(7200.0)
    assert record.target_C == 95.0
    assert "step (GUI Set)" in record.note and "by hand" in record.note


def test_anneal_record_flag_replaces_sheet_end(tmp_path):
    record, refusals = _record(tmp_path, [SHEET], ended="2026-12-14T18:10:30Z")
    assert refusals == []
    assert record.reported_via == plan.REPORTED_VIA_FLAG
    assert record.actual_hold_s == pytest.approx(7230.0)


def test_anneal_record_flag_and_sheet_disagree_refused(tmp_path):
    _record_, refusals = _record(tmp_path, [SHEET], ended="2026-12-14T18:30:00Z")
    assert any("disagrees with the sheet's hold_ended_at" in r for r in refusals)


def test_anneal_record_hold_ended_event_source_run_record(tmp_path):
    record, refusals = _record(tmp_path, [DRIVER_START, DRIVER_END])
    assert refusals == []
    assert record.source == plan.ANNEAL_SOURCE_RUN_RECORD
    assert record.reported_via is None and record.operator_ended_at is None
    assert record.recorded_ended_at == "2026-12-10T07:18:06+00:00"
    assert record.actual_hold_s == pytest.approx(7200.0)


def test_anneal_record_operator_flag_still_wins_over_driver(tmp_path):
    record, refusals = _record(tmp_path, [DRIVER_START, DRIVER_END],
                               ended="2026-12-10T08:18:06Z")
    assert refusals == []
    assert record.source == plan.ANNEAL_SOURCE_OPERATOR
    assert record.reported_via == plan.REPORTED_VIA_FLAG
    assert record.actual_hold_s == pytest.approx(10800.0)


def test_anneal_record_sheet_start_without_driver_event_not_refused(tmp_path):
    """F20, relaxed: the flag no longer needs `anneal_hold_started` when the sheet has a start."""
    sheet = {**SHEET, "hold_ended_at": "unknown"}
    record, refusals = _record(tmp_path, [sheet], ended="2026-12-14T18:10:00Z")
    assert refusals == []
    assert record.actual_hold_s == pytest.approx(7200.0)


def test_anneal_record_flag_without_any_start_refused(tmp_path):
    sheet = {**SHEET, "hold_started_at": "unknown", "hold_ended_at": "unknown"}
    record, refusals = _record(tmp_path, [sheet], ended="2026-12-14T18:10:00Z")
    assert any("no hold start from any source" in r for r in refusals)
    assert record.actual_hold_s is None


def test_anneal_record_sheet_start_unknown_end_known_actual_unknown(tmp_path):
    record, refusals = _record(tmp_path, [{**SHEET, "hold_started_at": "unknown"}])
    assert refusals == []
    assert record.actual_hold_s is None
    assert record.operator_ended_at == "2026-12-14T18:10:00+00:00"
    assert "UNKNOWN" in record.describe()


def test_anneal_record_no_events_unknown(tmp_path):
    record, refusals = _record(tmp_path, [])
    assert refusals == [] and record.source == plan.ANNEAL_SOURCE_UNKNOWN
    assert record.reported_via is None and record.actual_hold_s is None


def _conditions_read(run_dir, completed_at: str) -> None:
    (run_dir / "conditions.json").write_text(json.dumps({
        "completed_at": completed_at, "env": {"stage_temp_pv_C": 30.0}}), encoding="utf-8")


def test_anneal_record_dead_run_read_after_hold_ended_run_record_not_refused(tmp_path):
    """A campaign run that finished its hold and died in cool-down: adopted as at HEAD."""
    _conditions_read(tmp_path, "2026-12-10T09:00:00+00:00")        # after the hold end
    record, refusals = _record(tmp_path, [DRIVER_START, DRIVER_END])
    assert refusals == []
    assert record.source == plan.ANNEAL_SOURCE_RUN_RECORD
    assert record.actual_hold_s == pytest.approx(7200.0)
    assert record.lower_bound_hold_s == pytest.approx(13314.0)


def test_anneal_record_flag_before_last_read_still_refused(tmp_path):
    """The floor stays on the flag: the host died DURING a hold the flag ends."""
    _conditions_read(tmp_path, "2026-12-10T09:00:00+00:00")
    _r, refusals = _record(tmp_path, [DRIVER_START], ended="2026-12-10T08:00:00Z")
    assert any("--anneal-ended-utc" in r and "last in-run read" in r for r in refusals)


def test_anneal_record_handcast_read_after_sheet_end_not_refused(tmp_path):
    """The operator ends the hold before run A exists; a later read is expected."""
    _conditions_read(tmp_path, "2026-12-14T19:30:00+00:00")        # after 18:10Z
    record, refusals = _record(tmp_path, [SHEET])
    assert refusals == []
    assert record.reported_via == plan.REPORTED_VIA_SHEET
    assert record.actual_hold_s == pytest.approx(7200.0)
