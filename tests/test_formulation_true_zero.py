"""A structurally-zero stock solves to exactly 0.0 (spec: solver_true_zero_spec §3.1).

``np.linalg.lstsq`` returns ~1e-14 for a stock a zero target pins to zero; with
dead-volume correction on, that residue earns a full 7 µL line dead volume.  The
solver snaps such stocks (structure, guarded by ``tol``) and leaves every other
component bit-identical.  Each "returns zero" test is paired with a positive
control proving the raw ``lstsq`` residue on the same fixture is non-zero, so the
assertion cannot pass vacuously.  Stocks are built inline from the catalog
numbers; ``data/`` is gitignored and never read.
"""

from __future__ import annotations

import numpy as np
import pytest
from structlog.testing import capture_logs

from softae.core.formulation import (
    Basis,
    Chemical,
    ChemicalCatalog,
    DriedFractionTarget,
    FormulationContext,
    MolarRatioTarget,
    Solution,
    SolutionComponent,
    TotalDepositTarget,
    plan_formulation,
    solve_formulation,
    species_concentration,
)
from softae.drivers import contracts

EO, LI, AA, SIL = "Ethylene oxide", "Lithium chloride", "Acrylic acid", "Fumed silica"
PEO, PAA, LICL = "PEO+LiCl", "PAA+LiCl", "LiCl 0.5M"
PUMPS = {PEO: 0, PAA: 1, LICL: 2}
#: The fixedcast PEO/PAA anchor's measured residue on pump 1 (spec §1.1).
ANCHOR_RESIDUE_UL = 8.881784197001252e-15


def _catalog() -> ChemicalCatalog:
    cat = ChemicalCatalog()
    cat.add(Chemical(EO, density_g_per_mL=1.1, molar_mass_g_per_mol=44.05))
    cat.add(Chemical(LI, density_g_per_mL=2.068, molar_mass_g_per_mol=42.394))
    cat.add(Chemical(AA, density_g_per_mL=1.25, molar_mass_g_per_mol=72.02))
    cat.add(Chemical("Water", density_g_per_mL=1.001, molar_mass_g_per_mol=18.015))
    cat.add(Chemical("Isopropanol", density_g_per_mL=0.786, molar_mass_g_per_mol=60.096))
    cat.add(Chemical(SIL, density_g_per_mL=2.65, molar_mass_g_per_mol=60.08,
                     is_particulate=True))
    return cat


def _c(name: str, role: str, qty: float, unit: str, **kw) -> SolutionComponent:
    mode = "Mass-based" if unit == "g" else "Volume-based"
    return SolutionComponent(name, role, qty, unit, mode, **kw)


def _peo_licl() -> Solution:
    """The fixedcast stock "5wt% 20kDa PEO + 11.35mM LiCl (100:1 EO:Li)"."""
    return Solution(PEO, [_c(EO, "dep", 0.702, "g"), _c("Water", "carrier", 13.0, "g"),
                          _c("Isopropanol", "carrier", 0.16, "g"),
                          _c(LI, "dep", 0.00633, "g")])


def _paa_stocks() -> dict[str, Solution]:
    """The three stocks of fixedcast_peo-paa_NewBoard1_2026-12, inline."""
    paa = Solution(PAA, [_c(AA, "dep", 1.5, "g"), _c(LI, "dep", 0.0481, "g"),
                         _c("Water", "carrier", 98.4619, "g")])
    licl = Solution(LICL, [_c(LI, "dep", 21.197, "g"),
                           _c("Water", "carrier", 989.75, "mL")])
    return {PEO: _peo_licl(), PAA: paa, LICL: licl}


def _paa_targets(paa_frac: float, eo_li: float = 18.0) -> list:
    return [MolarRatioTarget(EO, LI, eo_li), DriedFractionTarget(AA, paa_frac, Basis.VOLUME),
            TotalDepositTarget(3.0)]


@pytest.fixture
def raw_lstsq(monkeypatch) -> list[np.ndarray]:
    """Every ``lstsq`` solution the solver computed, captured before any snap."""
    seen: list[np.ndarray] = []
    real = np.linalg.lstsq

    def spy(a, b, rcond=None):
        out = real(a, b, rcond=rcond)
        seen.append(np.array(out[0], dtype=float, copy=True))
        return out

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    return seen


def _solve_paa(paa_frac: float, eo_li: float = 18.0):
    return solve_formulation(_paa_stocks(), _catalog(), _paa_targets(paa_frac, eo_li),
                             pump_assignment=PUMPS, budget_uL=118.0)


def test_solve_formulation_anchor_fixture_lstsq_residue_is_nonzero(raw_lstsq):
    _solve_paa(0.0)
    assert len(raw_lstsq) == 1
    assert raw_lstsq[0][1] != 0.0
    assert raw_lstsq[0][1] == ANCHOR_RESIDUE_UL  # the field value, reproduced inline


def test_solve_formulation_anchor_paa_pump_returns_exact_zero(raw_lstsq):
    plan = _solve_paa(0.0)
    assert raw_lstsq[0][1] != 0.0  # positive control on this very solve
    assert plan.per_pump_uL[1] == 0.0
    assert plan.per_stock_uL[PAA] == 0.0
    assert plan.feasible


@pytest.mark.parametrize("paa_frac", [0.0, 0.017, 0.08, 0.20])
def test_solve_formulation_nonzero_components_bit_identical(raw_lstsq, paa_frac):
    plan = _solve_paa(paa_frac)
    raw = raw_lstsq[0]
    kept = [0, 2] if paa_frac == 0.0 else [0, 1, 2]
    for p in kept:
        assert raw[p] > 0.0
        assert plan.per_pump_uL[p] == float(raw[p])
    if paa_frac:
        assert plan.snapped_uL == {}


def test_solve_formulation_structural_snap_recorded_not_noted():
    with capture_logs() as logs:
        plan = _solve_paa(0.0)
    assert plan.snapped_uL == {PAA: ANCHOR_RESIDUE_UL}
    assert plan.notes == []
    events = [e for e in logs if e["event"] == "formulation_residue_snapped"]
    assert len(events) == 1
    assert events[0]["log_level"] == "info"
    assert events[0]["stock"] == PAA
    assert events[0]["residue_uL"] == ANCHOR_RESIDUE_UL
    assert events[0]["target_index"] == 1  # the DriedFractionTarget row


def test_solve_formulation_small_intended_component_not_zeroed(raw_lstsq):
    plan = _solve_paa(1e-5)
    raw_paa = float(raw_lstsq[0][1])
    assert 0.0 < raw_paa <= contracts.PUMP_NOOP_VOLUME_UL
    assert plan.per_pump_uL[1] == raw_paa == pytest.approx(2.49e-3, rel=1e-2)
    assert plan.snapped_uL == {}
    assert plan.feasible
    assert len(plan.notes) == 1
    assert PAA in plan.notes[-1] and "below the 0.01 µL pump floor" in plan.notes[-1]


def test_solve_formulation_coincidental_zero_not_snapped(raw_lstsq):
    """EO:Li at the PEO stock's own ratio makes LiCl zero by cancellation, not structure.

    Which value lstsq returns depends on the ratio's last ulp, so walk down from
    the stock's ratio (where the ratio row's PEO coefficient is >= 0, i.e. the row
    is mixed-sign and so not structural) to the first ulp that leaves a positive
    LiCl residue.  The PAA stock is still pinned structurally by its own row.
    """
    sc = species_concentration(_peo_licl(), _catalog())
    ratio = sc[EO] / sc[LI]
    for _ in range(8):
        ratio = float(np.nextafter(ratio, -np.inf))
        assert sc[EO] - ratio * sc[LI] > 0.0  # mixed-sign ratio row
        raw_lstsq.clear()
        plan = _solve_paa(0.0, eo_li=ratio)
        if raw_lstsq[0][2] > 0.0:
            break
    residue = float(raw_lstsq[0][2])
    assert 0.0 < residue < 1e-9, "no ulp below the stock ratio left a LiCl residue"
    assert plan.per_stock_uL[LICL] == residue
    assert plan.per_pump_uL[2] == residue
    assert LICL not in plan.snapped_uL
    assert PAA in plan.snapped_uL  # the structural row still snaps
    assert plan.feasible
    assert any(LICL in n and "pump floor" in n for n in plan.notes)


def test_solve_formulation_structural_member_beyond_tol_not_snapped(raw_lstsq):
    """Two dried-fraction targets on one component (0 and 0.08) cannot both hold.

    The zero row is structural, but lstsq's compromise puts PAA far beyond
    ``tol``, so the guard leaves it as solved and the residual note reports it.
    """
    targets = [*_paa_targets(0.0), DriedFractionTarget(AA, 0.08, Basis.VOLUME)]
    plan = solve_formulation(_paa_stocks(), _catalog(), targets, pump_assignment=PUMPS)
    raw = raw_lstsq[0]
    assert abs(raw[1]) > 1e-6
    assert plan.per_stock_uL[PAA] == max(0.0, float(raw[1]))
    assert plan.snapped_uL == {}
    assert any("targets not exactly met" in n for n in plan.notes)


def _silica_stocks():
    """Single-solute stocks the ternary preset accepts (PEO, LiCl 1M, 2 wt% silica)."""
    peo = Solution("PEO", [_c(EO, "dep", 0.702, "g"), _c("Water", "carrier", 13.0, "g"),
                           _c("Isopropanol", "carrier", 0.16, "g")])
    licl = Solution("LiCl", [_c(LI, "dep", 42.39, "g"), _c("Water", "carrier", 1000.0, "g")])
    sil = Solution("Silica", [_c(SIL, "dep", 0.2, "g", counts_as_deposit=True),
                              _c("Isopropanol", "carrier", 9.8, "mL",
                                 counts_as_deposit=False)])
    return peo, licl, sil


def test_plan_formulation_silica_zero_returns_exact_zero(raw_lstsq):
    peo, licl, sil = _silica_stocks()
    ctx = FormulationContext(
        peo_stock=peo, licl_stock=licl, silica_stock=sil, catalog=_catalog(),
        pump_assignment={"PEO": 0, "Silica": 1, "LiCl": 2}, target_deposition_uL=3.0,
    )
    plan = plan_formulation({"eo_li_ratio": 12.0, "silica_vol_frac": 0.0}, ctx)
    raw_silica = float(raw_lstsq[0][2])  # solve order: PEO, LiCl, Silica
    assert raw_silica > 0.0  # positive control: unsnapped, this would be cast
    assert plan.per_pump_uL[1] == 0.0
    assert plan.per_stock_uL["Silica"] == 0.0
    assert plan.snapped_uL == {"Silica": raw_silica}


def test_solve_formulation_rung3c_silica_zero_returns_exact_zero(raw_lstsq):
    """The 2026-09-24 incident value, 1.42e-13 on the silica pump (general path)."""
    peo, licl1m, sil = _silica_stocks()
    stocks = {PEO: _peo_licl(), "Silica": sil, "LiCl 1M": licl1m}
    targets = [MolarRatioTarget(EO, LI, 15.0), DriedFractionTarget(SIL, 0.0),
               TotalDepositTarget(3.0)]
    plan = solve_formulation(stocks, _catalog(), targets)
    assert raw_lstsq[0][1] == 1.4210854715202004e-13  # positive control
    assert plan.per_pump_uL[1] == 0.0
    assert plan.per_pump_uL[0] == float(raw_lstsq[0][0])
    assert plan.per_pump_uL[2] == float(raw_lstsq[0][2])
