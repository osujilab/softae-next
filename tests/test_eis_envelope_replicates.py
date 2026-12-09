"""Replicate phase-floor rows act as one row carrying the largest ε.

Operator ruling, 2026-12-02: *take the largest of the replicates.* Spec:
``docs/SubAgent docs/replicate_rows_spec.md``.

Four reference-resistor reads of one 100 kΩ nominal sit within 0.26 % of each other in
``mux16.toml``, with ε from 0.167° to 0.677°. Bracketing them row by row made the floor
under a film depend on which replicate happened to read lowest in ``|Z|`` — an accident
of ordering, not a property of the instrument. Rows of one load class within
:data:`PHASE_ROW_REPLICATE_REL_TOL` above a group's lowest member now act as one row that
spans the group and carries its largest ε.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from softae.analysis.eis.calibration import (
    CalibrationSet,
    PhaseAccuracyTable,
    load_calibration,
)
from softae.analysis.eis.envelope import (
    PHASE_ROW_REPLICATE_REL_TOL,
    InstrumentEnvelope,
    PhaseFloorAt,
    PhaseFloorRow,
    replicate_groups,
)
from softae.analysis.eis.report import decide_report_mode
from tests.support.eis_numerator_spectra import numerator_spectrum
from tests.test_eis_phase_floor_rows import (
    CELL,
    COMMITTED_SOURCE_FACTS,
    FILM_Z_OHM,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The live resistive ladder of ``calibration/eis/mux16.toml`` (2026-12-01 re-derive),
#: frozen: ``(z_ohm, eps_deg, load_kind, source_measurement_id)``. The four 100 kΩ rows
#: are separate reads of one nominal value on channels 25, 11, 27 and 19.
LIVE_RESISTIVE: tuple[tuple[float, float, str, int], ...] = (
    (109.60589540190168, 0.2691305583753748, "resistive", 4291),
    (996.3361105779899, 0.1736871026099929, "resistive", 4292),
    (9917.150087272426, 0.21056721494726474, "resistive", 3898),
    (99382.80377590455, 0.5642237315310616, "resistive", 4293),
    (99514.88044478526, 0.6774691404909332, "resistive", 4593),
    (99633.46168083826, 0.16739175842457368, "resistive", 4599),
    (99641.35201820289, 0.38796055184244893, "resistive", 4595),
    (216762.2828598172, 0.602255078866865, "resistive", 3896),
    (9754010.25751178, 3.7997622552210637, "resistive", 3897),
)
Z_4593, EPS_4593 = 99514.88044478526, 0.6774691404909332
Z_4599 = 99633.46168083826


def _envelope(rows=LIVE_RESISTIVE) -> InstrumentEnvelope:
    """An envelope carrying *rows*, built the way ``CalibrationSet.envelope()`` does."""
    table = PhaseAccuracyTable(
        z_ohm=tuple(r[0] for r in rows),
        eps_deg=tuple(r[1] for r in rows),
        load="resistive",
        load_kind=tuple(r[2] for r in rows),
        source_measurement_id=tuple(r[3] for r in rows),
    )
    return CalibrationSet(
        fixture_id="mux16", created_at="2026-12-02", phase_acc=table,
        z_min_ohm=min(r[0] for r in rows), z_max_ohm=max(r[0] for r in rows),
    ).envelope()


def _committed_envelope() -> InstrumentEnvelope:
    """The tracked asset, **by path** — never ``resolve_calibration``, which drops the
    rows when this machine's hardware hash has moved."""
    cal = load_calibration("mux16", root=REPO_ROOT / "calibration" / "eis")
    assert cal is not None, "the committed mux16 calibration must travel with the code"
    return cal.envelope()


def _rows(env: InstrumentEnvelope, kind: str) -> list[PhaseFloorRow]:
    return sorted((r for r in env.phase_rows if r.load_kind == kind), key=lambda r: r.z_ohm)


# ── The rule, on the frozen live ladder ──────────────────────────────────────


def test_floor_at_query_on_a_replicate_row_returns_group_maximum():
    """CONTROL: on row 4599 (ε 0.167°) the floor is its group's largest, 4593's 0.677°.

    Red before the rule existed: an exact hit returned the row alone, ``(4599,)``.
    """
    at = _envelope().floor_at(Z_4599)

    assert at.eps_deg == pytest.approx(EPS_4593, rel=1e-12)
    assert at.rows_used == (4593,)
    assert at.z_anchor_ohm == pytest.approx(Z_4593, rel=1e-12)
    assert at.in_band is True


def test_floor_at_group_above_query_contributes_its_maximum():
    """The film case: 4293 is the group's lowest member, but 4593 carries its ε."""
    at = _envelope().floor_at(FILM_Z_OHM)

    assert at.eps_deg == pytest.approx(EPS_4593, rel=1e-12)
    assert at.rows_used == (3898, 4593)
    assert at.z_anchor_ohm == pytest.approx(Z_4593, rel=1e-12)
    assert at.in_band is True


def test_floor_at_query_inside_group_span_returns_group_alone():
    """Between 4599 and 4595 — inside the group — the group alone decides, count 1."""
    at = _envelope().floor_at(99640.0)

    assert at.eps_deg == pytest.approx(EPS_4593, rel=1e-12)
    assert at.rows_used == (4593,)
    assert at.z_anchor_ohm == pytest.approx(Z_4593, rel=1e-12)


def test_floor_at_group_below_query_contributes_its_maximum():
    """Above the group the bracket is (group, 220 kΩ), and the group's 0.677° wins."""
    for z in (1.0e5, 1.5e5):
        at = _envelope().floor_at(z)
        assert at.eps_deg == pytest.approx(EPS_4593, rel=1e-12)
        assert at.rows_used == (4593, 3896)
        assert at.z_anchor_ohm == pytest.approx(Z_4593, rel=1e-12)


def test_floor_at_rows_beyond_tolerance_stay_distinct():
    """NEGATIVE CONTROL: 4 % apart is two parts, not one — no over-merging."""
    rows = (
        (1.0e4, 0.1, "resistive", 1),
        (1.00e5, 0.2, "resistive", 2),
        (1.04e5, 0.9, "resistive", 3),
    )
    env = _envelope(rows)

    assert len(replicate_groups(_rows(env, "resistive"))) == 3
    below = env.floor_at(5.0e4)
    assert below.eps_deg == pytest.approx(0.2)
    assert below.rows_used == (1, 2)
    between = env.floor_at(1.02e5)
    assert between.eps_deg == pytest.approx(0.9)
    assert between.rows_used == (2, 3)


def test_replicate_groups_anchor_at_lowest_member_without_chaining():
    """1.000 / 1.025 / 1.050 × 10⁵: pairwise linkage would join all three (5 % span)."""
    a, b, c = (PhaseFloorRow(z, 0.1, "resistive", i)
               for i, z in enumerate((1.000e5, 1.025e5, 1.050e5)))

    assert PHASE_ROW_REPLICATE_REL_TOL == 0.03
    assert replicate_groups((a, b, c)) == ((a, b), (c,))
    # POSITIVE CONTROL: the tolerance is what splits them, not the anchoring alone.
    assert replicate_groups((a, b, c), rel_tol=0.06) == ((a, b, c),)
    assert replicate_groups(()) == ()


def test_floor_at_band_edges_unmoved_by_grouping():
    """The band is measured from the group's OUTER member, never from its winner.

    Low group: the winner (102 Ω) is the inner member, so 10.1 Ω is in band from 100 Ω
    but 1.004 decades from the winner. High group mirrors it: the winner is 1e7 Ω, the
    outer member 1.02e7 Ω. Probes avoid exactly one decade, which is a float tie.
    """
    rows = (
        (100.0, 0.1, "resistive", 1),
        (102.0, 0.5, "resistive", 2),
        (1.0e7, 0.5, "resistive", 3),
        (1.02e7, 0.1, "resistive", 4),
    )
    env = _envelope(rows)
    assert env.phase_noise_valid_decades == 1.0, "premise: probes are placed for 1 decade"

    low = env.floor_at(10.1)
    assert low.in_band is True
    assert low.eps_deg == pytest.approx(0.5)
    assert low.rows_used == (2,)
    assert low.z_anchor_ohm == pytest.approx(102.0)
    assert env.floor_at(9.9).in_band is False
    assert math.isnan(env.floor_at(9.9).eps_deg)

    high = env.floor_at(1.019e8)
    assert high.in_band is True
    assert high.eps_deg == pytest.approx(0.5)
    assert high.rows_used == (3,)
    assert high.z_anchor_ohm == pytest.approx(1.0e7)
    assert env.floor_at(1.03e8).in_band is False


def test_floor_at_replicate_tie_resolves_to_lowest_impedance_member():
    rows = (
        (1.0e4, 0.1, "resistive", 10),
        (1.00e5, 0.5, "resistive", 1),
        (1.01e5, 0.5, "resistive", 2),
    )
    env = _envelope(rows)

    assert env.floor_at(5.0e4).rows_used == (10, 1)
    assert env.floor_at(5.0e4).z_anchor_ohm == pytest.approx(1.0e5)
    assert env.floor_at(1.005e5).rows_used == (1,)


# ── Both load classes, one rule ──────────────────────────────────────────────

#: Capacitive 2357 Ω (C, 0.5°), and a replicate pair 7273 / 7324 Ω (A 1.0°, B 3.0°).
CAP_ROWS = (
    (2357.0, 0.5, "capacitive", 3493),
    (7273.0, 1.0, "capacitive", 3491),
    (7324.0, 3.0, "capacitive", 3492),
)
#: Resistive 1 kΩ, and a replicate pair at 9.9 / 10.1 kΩ (0.2°, 0.9°).
RES_ROWS = (
    (1000.0, 0.1, "resistive", 1),
    (9900.0, 0.2, "resistive", 2),
    (10100.0, 0.9, "resistive", 3),
)


def test_floor_at_capacitive_replicates_group_by_the_same_rule():
    at = _envelope(CAP_ROWS + RES_ROWS).floor_at(5000.0, load_kind="capacitive")

    assert at.eps_deg == pytest.approx(3.0)
    assert at.rows_used == (3493, 3492)
    assert at.z_anchor_ohm == pytest.approx(7324.0)


def test_class_consistency_compares_grouped_capacitive_against_grouped_resistive():
    """The gap is group max against group max: 3.0 − 0.9, not 1.0 − 0.2."""
    env = _envelope(CAP_ROWS + RES_ROWS)

    provisional, gap, cap_eps, cap_rows = env.class_consistency(5000.0)

    assert env.floor_at(5000.0).eps_deg == pytest.approx(0.9)
    assert provisional is True
    assert gap == pytest.approx(3.0 - 0.9)
    assert cap_eps == pytest.approx(3.0)
    assert cap_rows == (3493, 3492)

    # NaN cases are unchanged: no capacitive coverage is no comparison, not a zero gap.
    provisional, gap, cap_eps, cap_rows = _envelope(RES_ROWS).class_consistency(5000.0)
    assert provisional is False
    assert math.isnan(gap) and math.isnan(cap_eps)
    assert cap_rows == ()


# ── The committed asset ──────────────────────────────────────────────────────


def test_replicate_tolerance_partitions_the_committed_table_by_nominal():
    """The tolerance must fit real data (``SUBAGENT_RULES`` §3.2), not only fixtures.

    The nominal map is literal, transcribed from the DataStore's ``nominal_value``
    (``COMMITTED_SOURCE_FACTS``) — the test never reads the store. Two directions:
    no group spans two nominals (no over-merging), and a resistor — whose |Z| is its
    nominal at every frequency — forms exactly one group per nominal however many
    channels read it (no under-merging). A capacitor's |Z| moves with frequency, so for
    capacitive rows only the first direction is a prediction: on 2026-12-02 the 100 pF
    reads 3491/3492 (ch25) merge at three decades, and 4634 (ch27) joins them at two.
    """
    env = _committed_envelope()
    ids = {r.source_measurement_id for r in env.phase_rows}
    unknown = ids - COMMITTED_SOURCE_FACTS.keys()
    assert not unknown, f"transcribe nominal_value for {sorted(unknown)}"
    nominal = {mid: facts[1] for mid, facts in COMMITTED_SOURCE_FACTS.items()}
    groups = {kind: replicate_groups(_rows(env, kind))
              for kind in ("resistive", "capacitive")}

    # Premise (§3.2): real data reaches the merging branch at all.
    assert any(len(g) > 1 for gs in groups.values() for g in gs)
    for kind, gs in groups.items():
        for g in gs:
            parts = {nominal[r.source_measurement_id] for r in g}
            assert len(parts) == 1, f"{kind} group spans nominals {sorted(parts)}"

    resistive = {frozenset(r.source_measurement_id for r in g) for g in groups["resistive"]}
    by_nominal: dict[float, set[int]] = {}
    for r in _rows(env, "resistive"):
        by_nominal.setdefault(nominal[r.source_measurement_id], set()).add(
            r.source_measurement_id)
    assert len(groups["resistive"]) == len(by_nominal)
    assert resistive == {frozenset(mids) for mids in by_nominal.values()}


def test_floor_at_committed_film_floor_is_the_100k_group_maximum():
    """Expected value recomputed from the rows by the rule, not copied from the code."""
    env = _committed_envelope()
    rows = _rows(env, "resistive")
    z0 = next(r.z_ohm for r in rows if r.z_ohm >= FILM_Z_OHM)
    group = [r for r in rows if z0 <= r.z_ohm <= z0 * (1.0 + PHASE_ROW_REPLICATE_REL_TOL)]
    assert len(group) == 4, "premise: the four 100 kΩ replicates"
    winner = max(group, key=lambda r: r.eps_deg)

    at = env.floor_at(FILM_Z_OHM)

    assert at.eps_deg == pytest.approx(winner.eps_deg, rel=1e-12)
    assert at.rows_used == (3898, winner.source_measurement_id)
    assert env.tand_floor_at(FILM_Z_OHM) == pytest.approx(
        math.tan(math.radians(winner.eps_deg)), rel=1e-12)


def test_gate_and_report_inside_replicate_group_agree():
    """The seam: inside the group the gate and the report name the same row and count."""
    from softae.analysis.eis.gates import gate_phase_noise_extrapolated
    from softae.analysis.eis.policy import build_context

    env = _envelope()
    freq, Z = numerator_spectrum(99600.0, 0.05)
    ctx = build_context()
    ctx["envelope"] = env

    r = gate_phase_noise_extrapolated(freq, Z, ctx)
    decision = decide_report_mode(freq, Z, envelope=env, cell=CELL)

    assert r.passed is True and decision.provisional is False
    assert r.metrics["floor_rows_used"] == float(decision.floor_rows_used) == 1.0
    assert r.metrics["floor_z_anchor_ohm"] == pytest.approx(decision.floor_z_anchor_ohm)
    assert decision.floor_z_anchor_ohm == pytest.approx(Z_4593, rel=1e-12)


def test_floor_at_single_row_and_no_rows_unchanged_by_grouping():
    one = _envelope(((1.0e4, 0.2, "resistive", 7),))
    assert one.floor_at(1.0e4) == PhaseFloorAt(0.2, True, (7,), 1.0e4)
    assert one.floor_at(5.0e4) == PhaseFloorAt(0.2, True, (7,), 1.0e4)
    assert one.floor_at(2.0e5).in_band is False

    legacy = InstrumentEnvelope()
    assert legacy.phase_rows == ()
    assert legacy.floor_at(1.0e4) == PhaseFloorAt(
        legacy.phase_noise_deg, True, (), legacy.phase_noise_at_ohm)
