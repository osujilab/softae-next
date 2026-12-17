"""Hand-cast sheets, chemistry and stores for the ``softae-campaign-handcast`` tests.

The chemistry is written here rather than read from the instance's ``data/`` (which
is gitignored and per-machine): the three stocks of the operator's 2026-12-14 cast,
row for row as ``data/solutions.csv`` / ``data/chemicals.csv`` carried them that day.
It reaches the code through the documented seam ``campaign_spec_fields.catalogs``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

PEO = "5wt% 20kDa PEO + 11.35mM LiCl (100:1 EO:Li)"
PAA = "5wt% 5kDa PAA + 11.5 mM LiCl"
LICL = "LiCl 1M"
BOARD, LABEL = 3, "NewBoard1"

CHEMICALS_CSV = """\
name,formula,density_g_per_mL,molar_mass_g_per_mol,viscosity_mPa_s,is_particulate,provides,notes
Acrylic acid,C=CC(=O)O,1.25,72.02,,0,,
Ethylene oxide,[H]OCCO,1.1,44.05,,0,,
Isopropanol,CC(O)C,0.786,60.096,2.0,0,,
Lithium chloride,[Li]Cl,2.068,42.394,,0,,
Water,O,1.001,18.015,1.0021,0,,
"""

SOLUTIONS_CSV = f"""solution_name,component_name,role,quantity,unit,calc_mode,counts_as_deposit
{PEO},Ethylene oxide,dep,0.702,g,Mass-based,
{PEO},Water,carrier,13.0,g,Mass-based,
{PEO},Isopropanol,carrier,0.16,g,Mass-based,
{PEO},Lithium chloride,dep,0.00633,g,Mass-based,
{PAA},Acrylic acid,dep,5.0,g,Mass-based,
{PAA},Lithium chloride,dep,0.0481,g,Mass-based,
{PAA},Water,carrier,94.9619,g,Mass-based,
{LICL},Lithium chloride,dep,42.39,g,Mass-based,
{LICL},Water,carrier,1000.0,g,Mass-based,
"""

#: The operator's 2026-12-14 map: (electrode, solution, uL, target um, role).
OPERATOR_WELLS = [
    (17, "P", 33.2, 80), (18, "P", 99.6, 240), (19, "P", 66.4, 160),
    (20, "A", 73.6, 160, "reference"), (21, "P", 49.8, 120), (22, "P", 99.6, 240),
    (23, "P", 33.2, 80), (24, "P", 66.4, 160), (25, "P", 99.6, 240), (26, "P", 49.8, 120),
    (27, "P", 33.2, 80), (28, "P", 66.4, 160), (29, "A", 73.6, 160, "reference"),
    (30, "P", 33.2, 80), (31, "P", 99.6, 240), (32, "P", 49.8, 120),
]
#: A small board for the mock-rig tests: three PEO levels and one PAA reference.
SMALL_WELLS = [(1, "P", 33.2, 80), (2, "P", 66.4, 160), (3, "P", 99.6, 240),
               (4, "A", 73.6, 160, "reference")]
#: The small board with no reference well.
PLAIN_WELLS = [(1, "P", 33.2, 80), (2, "P", 66.4, 160), (3, "P", 99.6, 240),
               (4, "P", 49.8, 120)]

ANNEAL = """
[handcast.anneal]
method = "manual GUI"
setpoint_C = 95.0
rh_pct = 22.0
ramp = "step (GUI Set)"
hold_started_at = "{hold_start}"
hold_ended_at = "{hold_end}"
note = "test"
"""

GENERAL_FORMULATION = f"""
[spec.general_formulation]
stocks = ["{PEO}", "{PAA}", "{LICL}"]
target_deposition_uL = 3.0
budget_uL = 118.0
[spec.general_formulation.pump_assignment]
"{PEO}" = 0
"{PAA}" = 1
"{LICL}" = 2
[[spec.general_formulation.axes]]
kind = "molar_ratio"
a = "Ethylene oxide"
b = "Lithium chloride"
low = 18.0
high = 18.0
basis = "volume"
[[spec.general_formulation.axes]]
kind = "dried_fraction"
a = "Acrylic acid"
b = ""
low = 0.0
high = 0.0
basis = "volume"
"""


def _well_block(well: tuple) -> str:
    ch, sol, vol, target, *role = well
    extra = f'role = "{role[0]}"\n' if role else ""
    return (f"[[wells]]\nelectrode = {ch}\nsolution = \"{sol}\"\nvolume_uL = {vol}\n"
            f"target_thickness_um = {target}\n{extra}")


def sheet_text(wells: list[tuple] = SMALL_WELLS, *, anneal: bool = True,
               hold_start: str = "2026-12-13T20:10:00Z",
               hold_end: str = "2026-12-13T22:10:00Z",
               cast_start: str = "2026-12-13T14:05:00-05:00",
               cast_end: str = "2026-12-13T14:40:00-05:00",
               composition: bool = True, licl_uL: float = 81.4,
               production_preset: str | None = "Long", extra_param: str = "",
               board_label: str = LABEL, name: str = "handcast_test",
               min_hold_s: float = 480.0, rh_band_pct: float | None = None) -> str:
    """A complete sheet. Every keyword is one thing a test may want to break.

    ``min_hold_s`` defaults to 480 s (two 240 s gaps), not the ~1500 s a real
    first setpoint wants: no fixture read is about the floor except the tests that
    pin it, and 1500 cost every hand-cast read about five extra settle rounds
    (fix wave 2026-12, item 14). ``rh_band_pct`` writes the settle's
    ``rh_stability_pct``; ``None`` leaves the key out, so the shipped band applies
    (it does NOT switch the gate off).
    """
    channels = sorted(w[0] for w in wells)
    rh_band = f"  rh_stability_pct = {float(rh_band_pct)!r}\n" if rh_band_pct is not None else ""
    measure = (f'  [spec.run_plan.phases.measurement]\n  preset = "{production_preset}"\n'
               if production_preset else "")
    extra = (f"[spec.parameter_space.{extra_param}]\ntype = \"float\"\nlow = 0.0\n"
             f"high = 1.0\n") if extra_param else ""
    return f"""
[handcast]
board_id = {BOARD}
board_label = "{board_label}"
operator = "TST"
cast_started_at = "{cast_start}"
cast_ended_at = "{cast_end}"
target_tolerance_pct = 2.0
{ANNEAL.format(hold_start=hold_start, hold_end=hold_end) if anneal else ""}
[solutions.P]
label = "PEO premix"
parts_uL = {{ "{PEO}" = 1500.0, "{LICL}" = {licl_uL} }}
expect = {{ ratio_Ethylene_oxide_Lithium_chloride = 18.0 }}
[solutions.A]
label = "PAA reference"
parts_uL = {{ "{PAA}" = 1.0 }}

{"".join(_well_block(w) for w in wells)}
[spec]
name = "{name}"
pcb_name = "SoftAE_EIS_4Stripe"
objective = "auto"
optimizer = "grid"
channels = {channels}
batch = true
electrode_capacity = 32
electrode_start = {channels[0]}
budget = {len(channels)}
pump_ids = [0, 1, 2]
time_scale = 0.0
[spec.parameter_space.driedfrac_Acrylic_acid]
type = "float"
low = 0.0
high = 1.0
[spec.parameter_space.ratio_Ethylene_oxide_Lithium_chloride]
type = "float"
low = 0.0
high = 1000.0
[spec.parameter_space.ratio_Acrylic_acid_Lithium_chloride]
type = "float"
low = 0.0
high = 1000.0
[spec.parameter_space.target_thickness_um]
type = "categorical"
choices = [80.0, 120.0, 160.0, 240.0]
{extra}{GENERAL_FORMULATION if composition else ""}
[spec.measurement]
modality = "eis"
enabled = true
preset = "Extended"
[spec.conditions]
name = "baseline"
temp_setpoint_C = 27.0
rh_setpoint_pct = 22.0
[[spec.run_plan.phases]]
kind = "formulate"
scope = "per_sample"
[[spec.run_plan.phases]]
kind = "anneal"
scope = "per_batch"
anneal_task = "anneal_95C_2h"
hold_s = 7200.0
  [spec.run_plan.phases.conditions]
  name = "anneal"
  temp_setpoint_C = 27.0
  rh_setpoint_pct = 22.0
[[spec.run_plan.phases]]
kind = "equilibrate"
scope = "per_batch"
  [spec.run_plan.phases.settle]
  round_period_s = 240.0
  min_hold_s = {float(min_hold_s)!r}
  max_hold_s = 3000.0
  settle_tol_rel = 0.2
{rh_band}  [spec.run_plan.phases.conditions]
  name = "equilibrate"
  temp_setpoint_C = 27.0
  rh_setpoint_pct = 22.0
  approach_timeout_s = 10800.0
[[spec.run_plan.phases]]
kind = "measure"
scope = "per_batch"
{measure}"""


def handcast_chemistry(root: Path) -> tuple[Any, Any]:
    """``(ChemicalCatalog, SolutionCatalog)`` holding the cast's three stocks."""
    from softae.core.formulation import ChemicalCatalog, SolutionCatalog

    root.mkdir(parents=True, exist_ok=True)
    (root / "chemicals.csv").write_text(CHEMICALS_CSV, encoding="utf-8")
    (root / "solutions.csv").write_text(SOLUTIONS_CSV, encoding="utf-8")
    return (ChemicalCatalog.load_csv(root / "chemicals.csv"),
            SolutionCatalog.load_csv(root / "solutions.csv"))


def use_handcast_chemistry(monkeypatch: Any, root: Path) -> tuple[Any, Any]:
    """Point the chemistry seam at :func:`handcast_chemistry` for one test."""
    from softae.core import campaign_spec_fields

    chem, sols = handcast_chemistry(root)
    monkeypatch.setattr(campaign_spec_fields, "catalogs", lambda: (chem, sols))
    return chem, sols


def write_sheet(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def make_board(store: Any, *, board_id: int = BOARD, label: str = LABEL) -> int:
    """Move a fresh store's pointer to *board_id* and name it *label*."""
    from softae.core.board_registry import advance_and_assign, claim_label

    claim_label(store._conn, label, "SoftAE_EIS_4Stripe")
    store._conn.commit()
    return advance_and_assign(store, label, board_id)


def anneal_task_catalog() -> Any:
    """A task catalog holding the sheet's cure (``anneal_95C_2h``, as data/tasks.toml
    carried it on 2026-12-14) and a short task whose hand-set ceiling a long hold outgrows."""
    from softae.core.task_catalog import Task, TaskCatalog

    cat = TaskCatalog()
    cat.add(Task(name="anneal_95C_2h", instrument="temp_controller", method="anneal",
                 timeout_s=10200.0,
                 params={"target_temp_C": 95, "hold_time_s": 7200,
                         "ramp_rate_C_per_min": 4, "tolerance": 1.0}))
    cat.add(Task(name="anneal_150C_5min", instrument="temp_controller", method="anneal",
                 timeout_s=600.0,
                 params={"target_temp_C": 150, "hold_time_s": 300,
                         "ramp_rate_C_per_min": 300, "tolerance": 1.0}))
    return cat


def pin_rest_head(monkeypatch: Any, value: str) -> None:
    """Make ``loader.load()`` report ``[purge] rest_head = value`` for one test, so a
    compile asserts the pose it names rather than inheriting the shipped one."""
    import copy

    from softae.config import loader

    cfg = copy.deepcopy(loader.load())
    cfg.setdefault("purge", {})["rest_head"] = value
    monkeypatch.setattr(loader, "load", lambda *a, **k: cfg)
