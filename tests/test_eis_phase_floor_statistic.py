"""The stray-corrected phase floor: schema, selector, and the default that changes nothing.

``docs/SubAgent docs/stray_corrected_phase_floor_spec.md`` §5 and §6.1. The asset carries
the raw statistic in ``eps_deg`` and, once a derive writes them, five flat parallel lists
beside it. ``[eis] phase_floor_statistic`` (unhashed, default ``raw``) chooses which ε
column the envelope publishes; ruling R8 confines the capacitor resolution rule (3a) to
``stray_corrected``, so the default reproduces today's floor, headline and flags exactly.

**The bit-identical pins** (``COMMITTED_*``) were computed against HEAD's ``envelope.py``
loaded standalone from ``git show HEAD:`` over the committed asset's raw lists — zero
differences at twelve probes, both classes, every selector setting — and each pinned ε is
re-derived below from the asset's own raw lists, so the pins cannot drift from the file
they describe.
"""

from __future__ import annotations

import copy
import math
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import softae.analysis.eis.calibration as calmod
import softae.analysis.eis.calibration_set as calset
import softae.analysis.eis.settings as settings_mod
from softae.analysis.eis.calibration import (
    CalibrationSet,
    PhaseAccuracyTable,
    hardware_hash,
    load_calibration,
    save_calibration,
)
from softae.analysis.eis.envelope import (
    CAPACITIVE_RESOLVED_MIN_POINTS,
    CAPACITIVE_RESOLVED_MIN_STEPS,
    InstrumentEnvelope,
    PhaseFloorAt,
    PhaseFloorRow,
)
from softae.analysis.eis.geometry import CellConstant
from softae.analysis.eis.report import decide_report_mode
from softae.analysis.eis.settings import (
    check_phase_floor_statistic,
    eis_settings,
    phase_floor_statistic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET = REPO_ROOT / "calibration" / "eis" / "mux16.toml"
NAN = float("nan")

# ── A synthetic table carrying every column ─────────────────────────────────
#: ``(z, raw ε, corrected ε, kind, id, status, C_parallel, steps, points)``. The raw
#: and corrected resistive headlines sit on DIFFERENT rows (1e8 raw, 1e6 corrected), so
#: a headline read from the wrong column is visible. Capacitor 12 fails on steps, 13 on
#: points; 11 is resolved.
SYNTH = (
    (1.0e4, 0.20, 0.10, "resistive", 1, "not_applied:window<3", NAN, 2.0e5, 30),
    (1.0e5, 0.90, 0.90, "capacitive", 11, "series_corrected", NAN, 2000.0, 9),
    (1.0e6, 0.50, 0.45, "resistive", 2, "corrected", 8.0e-11, 207.0, 25),
    (1.0e7, 1.50, 1.50, "capacitive", 12, "series_corrected", NAN, 50.0, 9),
    (3.0e7, 1.40, 1.40, "capacitive", 13, "series_corrected", NAN, 500.0, 4),
    (1.0e8, 1.00, 0.40, "resistive", 3, "corrected", 1.26e-11, 22.0, 18),
)


def _table(rows=SYNTH, *, corrected: bool = True, **over) -> PhaseAccuracyTable:
    kw: dict = dict(
        z_ohm=tuple(r[0] for r in rows), eps_deg=tuple(r[1] for r in rows),
        load="capacitive", load_kind=tuple(r[3] for r in rows),
        source_measurement_id=tuple(r[4] for r in rows),
    )
    if corrected:
        kw.update(
            eps_corrected_deg=tuple(r[2] for r in rows),
            correction_status=tuple(r[5] for r in rows),
            c_parallel_F=tuple(r[6] for r in rows),
            current_steps=tuple(r[7] for r in rows),
            n_points=tuple(r[8] for r in rows),
        )
    kw.update(over)
    return PhaseAccuracyTable(**kw)


def _env(statistic: str, table: PhaseAccuracyTable | None = None) -> InstrumentEnvelope:
    cal = CalibrationSet(fixture_id="synth", phase_acc=table or _table())
    return cal.envelope(InstrumentEnvelope(), statistic=statistic)


def _spy(monkeypatch, module) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    real = module.logger.warning

    def spy(event, **kw):
        seen.append((event, kw))
        return real(event, **kw)

    monkeypatch.setattr(module.logger, "warning", spy)
    return seen


# ── Schema ──────────────────────────────────────────────────────────────────

class TestTheCorrectedListsPersist:
    def test_phase_table_corrected_lists_round_trip_through_toml(self, tmp_path):
        save_calibration(CalibrationSet(fixture_id="rt", phase_acc=_table()),
                         root=tmp_path)
        back = load_calibration("rt", root=tmp_path)

        assert back is not None and back.phase_acc.has_corrected is True
        pa = back.phase_acc
        assert pa.eps_corrected_deg == tuple(r[2] for r in SYNTH)
        assert pa.correction_status == tuple(r[5] for r in SYNTH)
        assert pa.current_steps == tuple(r[7] for r in SYNTH)
        assert pa.n_points == tuple(r[8] for r in SYNTH)
        assert all(isinstance(p, int) for p in pa.n_points)
        # The NaN C on a capacitor row is the shape a flat list could quietly drop.
        assert [c != c for c in pa.c_parallel_F] == [r[6] != r[6] for r in SYNTH]
        assert pa.eps_deg == tuple(r[1] for r in SYNTH), "eps_deg stays the raw column"

    def test_phase_table_without_corrected_lists_loads_has_corrected_false(
            self, tmp_path, monkeypatch):
        seen = _spy(monkeypatch, calmod)
        save_calibration(CalibrationSet(fixture_id="old",
                                        phase_acc=_table(corrected=False)), root=tmp_path)
        back = load_calibration("old", root=tmp_path)

        assert back is not None
        assert back.phase_acc.has_load_kinds is True
        assert back.phase_acc.has_corrected is False
        assert back.phase_acc.eps_corrected_deg == ()
        assert not [e for e, _ in seen if e == "phase_table_corrected_ragged"], (
            "an asset that predates the columns is not ragged")

    @pytest.mark.parametrize("over", [
        {"current_steps": tuple(r[7] for r in SYNTH[:-1])},          # one short
        {"eps_corrected_deg": (NAN,) + tuple(r[2] for r in SYNTH[1:])},  # a hole
        {"correction_status": ("",) + tuple(r[5] for r in SYNTH[1:])},   # blank status
    ], ids=["ragged", "hole", "blank_status"])
    def test_phase_table_incomplete_corrected_lists_read_absent_and_log(
            self, monkeypatch, over):
        seen = _spy(monkeypatch, calmod)
        assert _table().has_corrected is True, "control: the complete table qualifies"
        assert not seen

        assert _table(**over).has_corrected is False
        assert [e for e, _ in seen] == ["phase_table_corrected_ragged"]

    def test_phase_table_incomplete_corrected_lists_log_once_per_table(self, monkeypatch):
        """Once per loaded table, not once per ``envelope()`` call (= per spectrum)."""
        seen = _spy(monkeypatch, calmod)
        cal = CalibrationSet(fixture_id="synth",
                             phase_acc=_table(current_steps=(1.0,)))   # ragged
        for _ in range(3):
            assert cal.envelope(InstrumentEnvelope(), statistic="raw") is not None
            assert cal.phase_acc.has_corrected is False
        assert [e for e, _ in seen] == ["phase_table_corrected_ragged"]
        # Control: a second table with the same defect is a second load, logged again.
        assert _table(current_steps=(1.0,)).has_corrected is False
        assert [e for e, _ in seen] == ["phase_table_corrected_ragged"] * 2

    def test_phase_table_corrected_lists_without_load_kinds_are_unusable(self):
        assert _table(load_kind=(), source_measurement_id=()).has_corrected is False


# ── Selector ────────────────────────────────────────────────────────────────

class TestTheSelector:
    def test_selector_absent_defaults_raw(self):
        assert phase_floor_statistic({}) == "raw"
        assert eis_settings({}).phase_floor_statistic == "raw"

    def test_selector_known_values_normalise(self):
        assert phase_floor_statistic({"phase_floor_statistic": " Stray_Corrected "}) == (
            "stray_corrected")
        assert check_phase_floor_statistic("raw") == "raw"

    @pytest.mark.parametrize("bad", ["corrected", "", True, 1])
    def test_selector_unknown_value_strict_check_and_explicit_argument_raise(self, bad):
        """The strict check (what the config loader refuses the file with) and an
        explicit ``statistic=`` argument raise; a mapping that never passed the loader
        falls back to raw — ``tests/test_phase_floor_statistic_refusal.py``."""
        with pytest.raises(ValueError, match="phase_floor_statistic"):
            check_phase_floor_statistic(bad)
        with pytest.raises(ValueError, match="phase_floor_statistic"):
            CalibrationSet(phase_acc=_table()).envelope(InstrumentEnvelope(),
                                                        statistic=bad)

    def test_envelope_reads_selector_from_config_when_not_passed(self, monkeypatch):
        cal = CalibrationSet(fixture_id="synth", phase_acc=_table())
        monkeypatch.setattr(settings_mod, "_eis_section",
                            lambda: {"phase_floor_statistic": "stray_corrected"})
        assert cal.envelope(InstrumentEnvelope()).phase_floor_statistic == (
            "stray_corrected")

        monkeypatch.setattr(settings_mod, "_eis_section", lambda: {})
        assert cal.envelope(InstrumentEnvelope()).phase_floor_statistic == "raw"

        # A section the loader never saw: raw, recorded as raw, and said so.
        seen = _spy(monkeypatch, settings_mod)
        monkeypatch.setattr(settings_mod, "_eis_section",
                            lambda: {"phase_floor_statistic": "strays"})
        env = cal.envelope(InstrumentEnvelope())
        assert env.phase_floor_statistic == "raw"
        assert env.floor_at(2.0e5).statistic == "raw"
        assert [e for e, _ in seen] == ["phase_floor_statistic_unknown"]

    def test_selector_flip_leaves_hardware_hash_unchanged(self):
        from softae.config import loader

        base = copy.deepcopy(loader.load())
        base.setdefault("eis", {}).pop("phase_floor_statistic", None)
        hashes = set()
        for value in (None, "raw", "stray_corrected"):
            cfg = copy.deepcopy(base)
            if value is not None:
                cfg["eis"]["phase_floor_statistic"] = value
            hashes.add(hardware_hash(cfg))
        assert len(hashes) == 1

        # Control: a hashed [eis.instrument] key does move it, so the hash is live.
        moved = copy.deepcopy(base)
        moved["eis"].setdefault("instrument", {})["z_max_ohm"] = 1.2345e9
        assert hardware_hash(moved) not in hashes


# ── What the envelope publishes ─────────────────────────────────────────────

class TestTheEnvelopePublishesTheSelectedColumn:
    @pytest.mark.parametrize("stat, col, head", [
        ("raw", 1, (1.0e8, 1.00)),
        ("stray_corrected", 2, (1.0e6, 0.45)),
    ])
    def test_envelope_rows_and_headline_follow_selector(self, stat, col, head):
        env = _env(stat)

        assert env.phase_floor_statistic == stat
        assert [r.eps_deg for r in env.phase_rows] == [s[col] for s in SYNTH]
        assert [r.eps_raw_deg for r in env.phase_rows] == [s[1] for s in SYNTH]
        # Steps and points ride along under either statistic, as provenance.
        assert [(r.current_steps, r.n_points) for r in env.phase_rows] == [
            (s[7], s[8]) for s in SYNTH]
        assert (env.phase_noise_at_ohm, env.phase_noise_deg) == head
        assert env.floor_at(2.0e5).statistic == stat

    def test_envelope_corrected_requested_absent_uses_raw_and_logs(self, monkeypatch):
        seen = _spy(monkeypatch, calset)
        env = _env("stray_corrected", _table(corrected=False))

        assert env.phase_floor_statistic == "raw"
        assert env.floor_at(2.0e5).statistic == "raw"
        assert [r.eps_deg for r in env.phase_rows] == [s[1] for s in SYNTH]
        assert all(r.n_points == -1 and r.current_steps != r.current_steps
                   for r in env.phase_rows)
        assert [e for e, _ in seen] == ["phase_floor_statistic_unavailable"]
        # Control: the same request on a table WITH the columns neither falls back nor logs.
        seen.clear()
        assert _env("stray_corrected").phase_floor_statistic == "stray_corrected"
        assert not seen


# ── The 3a rule, under stray_corrected only (R8) ────────────────────────────

class TestTheResolutionRuleFollowsTheSelector:
    def test_phase_floor_row_resolved_at_the_thresholds(self):
        row = PhaseFloorRow(1e7, 1.0, "capacitive", 1,
                            current_steps=CAPACITIVE_RESOLVED_MIN_STEPS,
                            n_points=CAPACITIVE_RESOLVED_MIN_POINTS)
        assert row.resolved is True
        assert replace(row, current_steps=99.9).resolved is False
        assert replace(row, n_points=CAPACITIVE_RESOLVED_MIN_POINTS - 1).resolved is False
        assert PhaseFloorRow(1e7, 1.0).resolved is False, "unrecorded is not resolved"

    def test_class_consistency_low_steps_unresolved_only_under_corrected(self):
        raw, corr = _env("raw"), _env("stray_corrected")

        # Raw: today's verdict — capacitor 12 (1.5°) against the 1e6/1e8 pair's 1.0°.
        assert raw.class_consistency_state(1.0e7) == "provisional"
        prov, gap, cap_eps, cap_rows = raw.class_consistency(1.0e7)
        assert (prov, cap_eps, cap_rows) == (True, 1.5, (12,))
        assert gap == pytest.approx(0.5)

        # Corrected: 12 and 13 are set aside; 11 is two decades away → unresolved.
        assert corr.class_consistency_state(1.0e7) == "unresolved"
        prov, gap, cap_eps, cap_rows = corr.class_consistency(1.0e7)
        assert prov is False and gap != gap
        assert (cap_eps, cap_rows) == (1.5, (12,)), "the unresolved coverage is named"

    def test_class_consistency_corrected_brackets_resolved_rows_only(self):
        """Control: the rule removes the unresolved rows, not every row."""
        raw, corr = _env("raw"), _env("stray_corrected")

        assert raw.class_consistency(2.0e5)[2:] == (1.5, (11, 12))
        prov, gap, cap_eps, cap_rows = corr.class_consistency(2.0e5)
        assert (prov, cap_eps, cap_rows) == (True, 0.9, (11,))
        assert gap == pytest.approx(0.9 - 0.45)
        assert corr.class_consistency_state(2.0e5) == "provisional"

    def test_class_consistency_state_raw_never_unresolved(self):
        probes = np.logspace(3.0, 9.0, 61)
        raw = {_env("raw").class_consistency_state(z) for z in probes}
        corr = {_env("stray_corrected").class_consistency_state(z) for z in probes}

        assert "unresolved" not in raw
        assert "unresolved" in corr, "control: the same sweep does reach the rule"

    def test_class_consistency_state_no_coverage_distinct_from_unresolved(self):
        corr = _env("stray_corrected")
        assert corr.class_consistency_state(1.0e3) == "no_coverage"   # no cap row near
        assert corr.class_consistency_state(1.0e7) == "unresolved"
        assert InstrumentEnvelope().class_consistency_state(1.0e7) == "no_coverage"
        resistive_only = _table(SYNTH[0:1] + SYNTH[2:3] + SYNTH[5:6])
        assert _env("stray_corrected", resistive_only).class_consistency_state(
            1.0e7) == "no_coverage"


# ── The committed asset under the default: bit-identical to HEAD ────────────

#: probe |Z| → resistive ``(eps_deg, rows_used, z_anchor_ohm)`` on the committed asset.
COMMITTED_FLOOR = {
    4.3e4: (0.6774691404909332, (3898, 4593), 99514.88044478526),
    1.0e6: (3.7997622552210637, (3896, 3897), 9754010.25751178),
    1.0e7: (3.7997622552210637, (3897, 4670), 9754010.25751178),
    3.0e7: (2.982551469522991, (4670, 4673), 21958066.232299536),
    1.0e8: (19.603704007113674, (4685, 4684), 316990645.7663885),
    3.0e8: (19.603704007113674, (4685, 4684), 316990645.7663885),
}
#: probe |Z| → ``(class_consistency 4-tuple, state)``; spec §4.3's "today" row.
COMMITTED_CLASS = {
    4.3e4: ((True, 1.5329211730086534, 2.2103903134995866, (3492, 3491)), "provisional"),
    1.0e6: ((False, -2.089293882149569, 1.7104683730714947, (3491, 3492)), "ok"),
    1.0e7: ((True, 0.7358504815330247, 4.535612736754088, (4634, 3492)), "provisional"),
    3.0e7: ((True, 1.5530612672310973, 4.535612736754088, (4634, 3492)), "provisional"),
    1.0e8: ((False, -11.377682337663868, 8.226021669449805, (4634, 4634)), "ok"),
    3.0e8: ((False, -11.377682337663868, 8.226021669449805, (4634,)), "ok"),
}
COMMITTED_HEADLINE = (19.603704007113674, 316990645.7663885, "resistive")
CELL = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.015,
                    thickness_method="predicted")


def _committed() -> CalibrationSet:
    cal = load_calibration("mux16", root=ASSET.parent)
    assert cal is not None
    return cal


def _without_corrected(cal: CalibrationSet) -> CalibrationSet:
    """The asset as committed before any derive wrote the corrected lists."""
    return replace(cal, phase_acc=replace(
        cal.phase_acc, eps_corrected_deg=(), correction_status=(), c_parallel_F=(),
        current_steps=(), n_points=()))


def _assert_today(env: InstrumentEnvelope) -> None:
    assert env.phase_floor_statistic == "raw"
    assert (env.phase_noise_deg, env.phase_noise_at_ohm, env.phase_noise_load) == (
        COMMITTED_HEADLINE)
    for z, (eps, rows, anchor) in COMMITTED_FLOOR.items():
        assert env.floor_at(z) == PhaseFloorAt(eps, True, rows, anchor, "raw"), z
    for z, (tup, state) in COMMITTED_CLASS.items():
        assert repr(env.class_consistency(z)) == repr(tup), z
        assert env.class_consistency_state(z) == state, z


class TestTheCommittedAssetUnderTheDefault:
    def test_committed_pins_are_the_assets_own_raw_rows(self):
        """Each pinned ε is the raw ``eps_deg`` of the row the pin names."""
        pa = tomllib.loads(ASSET.read_text(encoding="utf-8"))["phase_acc"]
        by_z = dict(zip(pa["z_ohm"], zip(pa["eps_deg"], pa["load_kind"])))
        for eps, _rows, anchor in COMMITTED_FLOOR.values():
            assert by_z[anchor] == (eps, "resistive")
        for (_p, _gap, cap_eps, _rows), _state in COMMITTED_CLASS.values():
            assert cap_eps in {e for e, kind in by_z.values() if kind == "capacitive"}
        assert by_z[COMMITTED_HEADLINE[1]] == (COMMITTED_HEADLINE[0], "resistive")
        assert COMMITTED_HEADLINE[0] == max(e for e, k in by_z.values() if k == "resistive")

    def test_committed_asset_default_selector_reproduces_today(self, monkeypatch):
        monkeypatch.setattr(settings_mod, "_eis_section", lambda: {})   # key absent
        _assert_today(_committed().envelope(InstrumentEnvelope()))
        _assert_today(_committed().envelope(InstrumentEnvelope(), statistic="raw"))

    def test_committed_asset_corrected_absent_reproduces_today_and_logs(
            self, monkeypatch):
        seen = _spy(monkeypatch, calset)
        env = _without_corrected(_committed()).envelope(
            InstrumentEnvelope(), statistic="stray_corrected")

        _assert_today(env)
        assert "phase_floor_statistic_unavailable" in [e for e, _ in seen]

    def test_committed_asset_raw_envelope_matches_rows_built_as_before(self):
        """The rows and headline ``envelope()`` publishes, against an envelope built
        from the asset's raw lists the way it was built before the selector existed —
        and the consumer's decision on spectra spanning the ladder."""
        cal = _committed()
        env = cal.envelope(InstrumentEnvelope(), statistic="raw")
        pa = tomllib.loads(ASSET.read_text(encoding="utf-8"))["phase_acc"]
        before = replace(
            InstrumentEnvelope(),
            phase_rows=tuple(PhaseFloorRow(z, e, k, m) for z, e, k, m in zip(
                pa["z_ohm"], pa["eps_deg"], pa["load_kind"], pa["source_measurement_id"])),
            phase_noise_deg=COMMITTED_HEADLINE[0], phase_noise_at_ohm=COMMITTED_HEADLINE[1],
            phase_noise_load="resistive", phase_noise_valid_decades=pa["valid_decades"],
            z_min_ohm=cal.z_min_ohm, z_max_ohm=cal.z_max_ohm,
            magnitude_window_measured=True, measured_at=cal.created_at)

        probes = np.logspace(1.5, 9.5, 81)
        for z in probes:
            for kind in ("resistive", "capacitive"):
                assert env.floor_at(z, load_kind=kind) == before.floor_at(z, load_kind=kind)
            assert repr(env.class_consistency(z)) == repr(before.class_consistency(z))
        for z_med in (4.3e4, 1.0e6, 1.0e7, 1.0e8):
            freq = np.logspace(0.0, 5.0, 41)
            w = 2.0 * np.pi * freq
            Z = 1.0 / (0.05 * w * 1e-10 + 1j * w * 1e-10)
            Z = Z * (z_med / float(np.median(np.abs(Z))))
            assert repr(decide_report_mode(freq, Z, envelope=env, cell=CELL)) == repr(
                decide_report_mode(freq, Z, envelope=before, cell=CELL)), z_med

    def test_committed_asset_corrected_column_would_move_the_floor(self):
        """Control for the three tests above: a corrected column, once selected,
        does change the pinned answers — so 'identical' was not vacuous."""
        cal = _committed()
        n = len(cal.phase_acc.z_ohm)
        halved = replace(cal, phase_acc=replace(
            cal.phase_acc,
            eps_corrected_deg=tuple(e / 2 for e in cal.phase_acc.eps_deg),
            correction_status=("corrected",) * n, c_parallel_F=(NAN,) * n,
            current_steps=(1e3,) * n, n_points=(9,) * n))
        assert math.isclose(
            halved.envelope(InstrumentEnvelope(), statistic="raw").floor_at(1e7).eps_deg,
            COMMITTED_FLOOR[1e7][0])
        with pytest.raises(AssertionError):
            _assert_today(halved.envelope(InstrumentEnvelope(),
                                          statistic="stray_corrected"))
