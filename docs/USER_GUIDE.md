# SoftAE User Guide

Soft-matter Autonomous Experimentation Platform · v0.1.0 · Python ≥ 3.11 · PySide6

**Before you start.** The repository ships no process catalog: `data/` (`tasks.toml`,
`recipes.toml`, `chemicals.csv`, `solutions.csv`) is gitignored by policy. Build one in Process
Studio (Tab 13, writes the TOMLs) and Catalogs (Tab 11, writes the CSVs), or by hand against
`core/task_catalog.py`, `core/recipe_registry.py` and `core/formulation.py`. A missing catalog
file loads as an empty catalog rather than raising, so catalog-loading tests are red on a fresh
clone by construction.

`softae-catalog init` seeds `data/` with a **placeholder** catalog — the four files, generic
chemistry, illustrative numbers — so the specs under `examples/` compile and each file's shape
is visible. It is a demonstration, **not a configuration for any rig**: no ports, no calibrated
volumes, no cure recipe of anyone's, and no guarantee it runs on your hardware as shipped. It
refuses to overwrite an existing catalog, naming the file and writing nothing. Copy it, then
edit your own copy under `data/`. `--dest DIR` seeds somewhere other than the configured data
root.

## Contents

1 [Installation](#1-installation) · 2 [Configuration](#2-configuration) · 3 [Launching the GUI](#3-launching-the-gui) ·
4 [Tab reference](#4-tab-reference) · 5 [Command-line tools](#5-command-line-tools) ·
6 [`softae-run` and workflow YAML](#6-softae-run-and-workflow-yaml) · 7 [EIS analysis API](#7-eis-analysis-api) ·
8 [Stopping, safe exit, interlock, head state](#8-stopping-safe-exit-interlock-head-state) ·
9 [Errors and troubleshooting](#9-errors-and-troubleshooting) · 10 [DataStore](#10-datastore) ·
11 [Deposition twin and catalogs](#11-deposition-twin-and-catalogs) · 12 [`softae-campaign`](#12-softae-campaign) ·
13 [`softae-commission`](#13-softae-commission) · 14 [EIS engine, gates, cell constant, fixture correction](#14-eis-engine-gates-cell-constant-fixture-correction) ·
15 [`softae-shadow`](#15-softae-shadow) · 16 [`softae-thickness`](#16-softae-thickness) ·
17 [`softae-equilibration`](#17-softae-equilibration) · 18 [`softae-env`](#18-softae-env) ·
19 [`softae-eis-validate`](#19-softae-eis-validate) · 20 [Adding a measurement modality](#20-adding-a-measurement-modality) ·
21 [Documentation site](#21-documentation-site)

---

## 1. Installation

Python 3.11+, Git. Optional for hardware: NI-DAQmx runtime, ThorLabs TSI SDK, PalmSens SDK.

```powershell
cd softae-next
python -m venv .venv
.venv\Scripts\activate

pip install -e .              # core: the 13 headless console scripts + analysis + DataStore
pip install -e ".[gui]"       # + PySide6, opencv, qasync — required for the desktop GUI
pip install -e ".[dev]"       # + test/lint tools (self-references [gui])
pip install -e ".[hardware]"  # + NI-DAQ, Blinka, HID for real instruments
pip install -e ".[web]"       # + Dash/Plotly for softae-web
pip install -e ".[docs]"      # + mkdocs, mkdocs-material, mkdocstrings[python]
```

Only `softae-gui`, `softae-deposition` and `softae` (the `gui_scripts` launcher) need `[gui]`. An
existing venv keeps its PySide6 until it is rebuilt, so verify the headless path in a new venv.

Verify with `softae-gui --help` (needs `[gui]`), `softae-run --help`, `pytest tests/ -v` (needs
`[dev]`).

---

## 2. Configuration

Everything configurable lives in `softae_config.toml` at the repository root. The loader searches:

1. Explicit path passed to `config.load(path=...)`
2. `SOFTAE_CONFIG` environment variable
3. `softae_config.toml` in the current working directory
4. `softae_config.toml` in the package install root — under an editable install, the repo root

### Sections

| Section | Purpose | Keys |
|---|---|---|
| `[paths]` | SDK/DLL locations, catalog root | `thorlabs_dll`, `palmsens_sdk`, `data_root` |
| `[data]` | Project store | `project_dir`, `db_filename`, `auto_save_eis` |
| `[instruments.*]` | Per-instrument connection | `driver`, `port`, `baud`, address |
| `[pcb.*]` | Board layouts | `channels`, grid, spacing, electrode dims |
| `[eis_presets.*]` | EIS sweep presets | `npts`, `f_hi`, `f_lo_mHz`, `mv_ac` |
| `[channel_routing]` | Channel → potentiostat | `pico1_range = [1,16]`, `pico2_range = [17,32]` |
| `[piezo]`, `[piezo.liquid_events]` | Piezo defaults, event profile | `enabled`, `frequency_hz`, `sweep_on_s`, `sweep_rest_s`, `channel_a`, `settings_source` |
| `[safety]` | Limits, timeouts, watchdogs | see below |
| `[deposition]`, `[dropcast]` | Cast engine defaults | `evaporation_pct`, flush + proportional rate, precondition timing (`preload_wait_scale`, `precondition_wick_dwell_s`) |
| `[liquid_handling]`, `[liquid_handling.line.<id>]` | Volume correction | `enabled`, `beta`, `eta_ref_mpas`, `cracking_kpa_per_valve`, `compliance_uL_per_kpa`, `alpha_base`, `viscosity_mpas` |
| `[quality]` | Measurement grading | `enabled`, `max_residual_pct`, `max_abs_z`, `min_r_squared` |
| `[purge]` | Anti-clog purge | `actuate`, cadence, particulate pump, `rest_head` |
| `[eis]` | Analysis engine + campaign objective | `engine`, `objective`, `phase_floor_statistic` |
| `[eis.gates]` | Admission-gate thresholds | `enabled`, `min_fit_pts`, `kk_resid_pct`, `kk_c`, `rho_degenerate` |
| `[eis.instrument]` | Measured instrument envelope | `phase_noise_deg`, `z_max_ohm`, `max_amplitude_mV` |
| `[eis.cell]` | Geometry + electrode config | `L_gap_cm`, `dead_height_um`, `electrode_configuration`, `k_config_verified`, `blocking` |
| `[eis.fixture]` | Fixture correction | `mode`, `fixture_id`, `load_tolerance_pct` |
| `[stage_calibration]` | Stage origin / skew | persisted by Tab 1 |
| `[logging]`, `[web]`, `[webcam]` | Log level, optional services | `level`, `port` |

`[quality] enabled`, `[purge] actuate` and `[eis.gates] enabled` all ship **false**: each removes
or reshapes data and waits on thresholds reviewed against this rig's runs.
`[eis] phase_floor_statistic` ships `"raw"` ([§13](#the-phase-floor-raw-and-stray-corrected)); it
is the one key whose unrecognised value stops the program at start instead of falling back to a
default.

### Instruments

| Config key | Instrument | Default port | Methods |
|---|---|---|---|
| `instruments.stage` | Newport ESP301 stage | `ASRL7::INSTR` | `stage_init`, `move_to`, `move_by`, `home_stage`, `live_position`, `stage_end` |
| `instruments.syringe` | Harvard Apparatus pump | `ASRL4::INSTR` | `single_pump`, `head_flip`, `head_retract`, `head_descend`, `head_check`, `syr_end` |
| `instruments.temp_controller` | Novus N1040 | `com6` | `write_sp`, `get_sp`, `get_pv`, `get_pv_surf`, `wait`, `ramp_linear`, `anneal` |
| `instruments.pico1` / `pico2` | PalmSens EmStat Pico (×2) | `auto` | `sendscript_getdata`, `eis_extractdata`, `eis_plotdata` |
| `instruments.piezo` | Trinket M0 piezo controller | `COM16` | `set_channel`, `set_frequency`, `set_sweep`, `apply_profile`, `standby`, `reset_config` |
| `instruments.camera` | ThorLabs Zelux | SDK discovery | `snap`, `acquire_n_frames`, `save_image` |
| `instruments.lamp` | MCP4728 quad-DAC via MCP2221 | ch `A` @ `0x60` | `on`, `off`, `set_eeprom_defaults` |
| `instruments.keithley` | Keithley DAQ6510 — **mock driver only** | USB VISA | `singleCh_measure(ch, nplc)`, `multi_measure(ch_start, ch_end, nplc)` |
| `instruments.ht_sensor` | SHT31-D | MCP2221 HID | `get_T`, `get_H` |
| `instruments.rh_controller` | Trinket M0 RH PID | `COM11` | `set_setpoint`, `start`, `stop`, `get_H`, `wait` |

With `port = "auto"`, `pico1` binds to the first enumerated EmStat Pico and `pico2` to the
second, so unstable COM enumeration puts channels 17–32 on the wrong device. Pin them with
explicit `port = "COM5"` / `"COM7"` entries.

### EIS presets

| Preset | Points | f_hi | f_lo | AC amplitude |
|---|---|---|---|---|
| Standard | 34 | 200 kHz | 3.912 Hz | 10 mV |
| Quick (`DEFAULT_PRESET`) | 27 | 200 kHz | 6.475 Hz | 10 mV |
| Extended | 53 | 200 kHz | 1.351 Hz | 10 mV |
| Long | 37 | 200 kHz | 500 mHz | 10 mV |
| Longest | 39 | 200 kHz | 228 mHz | 10 mV |

`f_lo` is a conductivity floor: the −Z″ apex sits at `f = 1/(2πRC_cell)`, so a preset that does
not reach the apex extrapolates `R1` instead of measuring it. Editing a preset retires its
stopwatch anchor in `core/preflight.py`, and durations then report as extrapolated.

**Long** is the production-read preset. Its duration is modelled at about 231 s per channel and has
not yet been timed on the rig, so it reports as extrapolated. Its points below 1.35 Hz are below
anything commissioned and below `[eis.instrument] f_verified_lo_hz`; treat them as unverified until
a reference-resistor sweep at Long has been read.

When the adaptive-acquisition scout ([§19](#19-softae-eis-validate)) widens an inadequate sweep, it
steps one rung to the configured preset with the next lower `f_lo`, so from `Extended` it now steps
to `Long`, and from `Long` to `Longest`. `softae-eis-validate` prices its follow-up sweep on the
same ladder.

**Preset names are matched without regard to case** (`long` finds `Long`). A name that matches no
preset logs `eis_preset_unknown` and the sweep falls back to a built-in default grid (20 points,
100 kHz to 100 mHz) that is not any configured preset.

### `[safety]`

| Key | Value | Governs |
|---|---|---|
| `temp_min_C` / `temp_max_C` | 5.0 / 200.0 °C | Heater setpoint band |
| `pump_rate_min` / `pump_rate_max` | 0.05 / 2120.0 µL/min | Syringe rate (14.4 mm syringe) |
| `reservoir_soft_warn_uL` | 1000.0 | Alert; run continues |
| `reservoir_hard_stop_uL` | 250.0 | Dispense refused |
| `step_timeout_s` | 900 | Ceiling for a step declaring no `timeout_s`; `0` = unbounded |
| `stage_x_min_mm` / `x_max` / `y_min` / `y_max` | −100 / 100 / −50 / 50 mm | Stage travel |
| `anneal_deviation_warn_C` | 2.0 | Anneal watchdog: report |
| `anneal_deviation_fault_C` | 5.0 | Anneal watchdog: abort after the grace period |
| `anneal_deviation_grace_s` | 120.0 | Continuous fault time before abort |
| `anneal_poll_interval_s` | 30.0 | Watchdog poll cadence |

Reservoir levels are declared by the operator through Refill, never inferred from `single_pump`'s
`res_vol` (that is syringe volume declared to the pump firmware, not stock).

### Piezo

Disabled by default; enable explicitly.

```toml
[instruments.piezo]
driver = "piezo"
port = "COM16"
baud = 115200
enabled = false

[piezo]
enabled = false
channel = "A"
frequency_hz = 500
sweep_on_s = 2.0
sweep_rest_s = 3.0

[piezo.liquid_events]
enabled = false
settings_source = "manual_profile"   # manual_profile | liquid_event_profile
channel_a = true
frequency_hz = 500
sweep_on_s = 2.0
sweep_rest_s = 3.0
```

Event profile values are validated against protocol limits: frequency `10..5000` Hz, sweep timings
`0.01..120.0` s. CFG commands need firmware capability `CAPS PIEZO_CFG_V1`; legacy firmware still
supports channel on/off. Real hardware needs `pyserial` and a reachable COM port.

---

## 3. Launching the GUI

```powershell
softae-gui              # auto-detects real hardware, falls back to mocks per instrument
python -m softae.gui    # equivalent
```

The window is titled "SoftAE — Soft-matter Autonomous Experimentation" (1200×800 minimum),
carries **13 tabs**, and has emergency-stop and safe-exit buttons in the toolbar.

| Mode | Behaviour |
|---|---|
| Auto-detect (default) | Tries each real driver; falls back to mock per instrument |
| Mock (`mock=True`) | Every configured instrument uses a simulated driver |
| Real (`mock=False`) | Demands real hardware; raises if unavailable |

---

## 4. Tab reference

**Tab 1 — Init & Calibration.** Instrument table (name, type, state, details; 2 s refresh).
Connect/Disconnect All or Selected. Stage calibration: Home and Dep-1, "Set Current →" captures
live position, "Go Home"/"Go Dep-1" move on a background thread. Syringe config: per-pump
`parallel_syringes` (1 or 2), **Apply + Save** persists to `softae_config.toml`. PCB selector.
Position map: click an electrode to move there.

**Edit Well Occupancy…** (under the position map) pops out a per-well editor for the current board:
mark a well cast or free by hand, or swap to a fresh board from the same place (a swap asks for the
new board's name, [§13](#bare-board-baseline-softae-board)). Nothing is written until **OK** —
Cancel means nothing happened — and every override records an `occupancy_override` alert carrying
the well, the direction, whatever row it displaced and your free-text reason. The editor **refuses
to open while a campaign holds the rig**, because a running campaign froze its copy of occupancy at
launch and would not see the edit. If the store cannot delete a well, recorded wells
are read-only rather than silently unchanged; if it cannot read row detail, the free-confirmation
says the sample identities could not be read rather than reporting none.

**Tab 2 — Liquid Model.** System parameters (`beta`, `eta_ref_mpas`, `alpha_growth_per_run`) and
three line panels (0/1/2) with per-line physics and a live prime-volume estimate. **Apply + Save**
writes `[liquid_handling]`, `[liquid_handling.line.<id>]` and `[piezo.liquid_events]`. Piezo event
settings: enable, source (`manual_profile` uses the Manual tab's active profile;
`liquid_event_profile` injects one `piezo.apply_profile(...)` step), channel A, freq/ON/REST
(editable only under `liquid_event_profile`).

**Tab 3 — Manual Control.**
- *Stage*: X/Y "Go To" or jog arrows, step 0.01–50 mm, position polled every 2 s.
- *Temperature*: setpoint (5–200 °C); ramp (target + °C/min); **Anneal** (target + hold seconds,
  optional ramp rate and tolerance) restores the original setpoint via `finally`.
- *Relative humidity*: target 0–95 %, Set / Start PID / Stop PID.
- *Syringe pumps*: three rows, rate µL/min + volume µL → Infuse. Each row shows
  `Syringes loaded: N`. The rate box is the channel rate: the syringe driver divides both the volume
  and the rate by N before sending, and the `[instruments.syringe]` `max_rate`/`min_rate` limits
  apply to that per-syringe rate. `Apply liquid correction` toggles correction. Retract/Descend with
  a head indicator (green = retracted, orange = descended).
- *Piezo (channel A)*: ON/OFF via `set_channel`; Freq/ON/REST + **Apply Settings** via
  `apply_profile`. Read-only when `[piezo] enabled = false`.
- *Camera*: exposure 0.001–10 s, Snap, Live Preview (1 FPS), Lamp On/Off, 320×240.
- *EIS quick run*: channel 1–32, pico auto-routed. A preset populates `f_hi`, `f_lo` (mHz),
  `npts`, `mVac`, `mVdc`; edits apply to this run only and are never written back to the preset.
  Optional auto-save to the DataStore run directory and fit overlay; Nyquist + Bode popup.

**Tab 4 — Monitoring.** Rolling 10-min temperature (PV+SP) and humidity (RH+SP) plots; numeric
readouts (temp PV/SP, RH, RH SP, stage X/Y); ThorLabs camera feed at 1 FPS; USB webcam panel
(exposure slider −1..−9, timestamp overlay, click-drag zoom, single click resets); workflow
progress bar; instrument log (last 500 lines).

**Tab 5 — HT Experiment.** Mode (**Full Protocol** = flush + deposit + EIS, or **Measure Only**) →
PCB layout and EIS preset → formulation matrix, or **Formulation Manager…** to define stocks and
compute per-channel volumes → channel selection → **Generate Workflow** to preview → **▶ Start**,
**⏸ Pause**, **⏹ Abort** → **Save CSV** / **Save EIS Data** / **Fit All EIS** / **Save PDF
Report**. The preview reports `liquid_correction: enabled|disabled`, prime estimates, and
per-channel target vs commanded dispense for `p0`/`p1`.

Channel specs everywhere (HT, Arrhenius, Live BO) parse through `core/channel_spec.py`:
comma-separated channels, `lo-hi` inclusive ranges, whitespace ignored. The HT tab drops a bad
token silently; the others raise, and Live BO also rejects a channel beyond the selected board's
electrode count.

Piezo liquid events during Full Protocol need all of `[piezo] enabled`,
`[piezo.liquid_events] enabled` and `channel_a = true`; the workflow then inserts `piezo_on_chN`
before each channel's dispense/EIS block, `piezo_off_chN` after it, and `piezo_standby` in
teardown. Measure-only adds none.

**Tab 6 — Arrhenius Sweep.** Temperature profile (T start, T stop, T step °C, dwell) → channels →
instrument names (`pico1`, `temp_controller`) → electrode geometry L, t, w in cm (blank gives NaN
σ) → EIS preset → **▶ Start Sweep** (builds per-channel `.mscr` files first). The Arrhenius panel
plots ln(σ) vs 1/T with a linear fit and reports E_a and σ₀; **Export CSV** saves per-temperature
σ and fit parameters. Pico routing as Tab 5.

**Tab 7 — Autonomous.** Placeholder scaffolding, retained deliberately for a future
multi-objective front end. Closed-loop campaigns run from Tab 10 or `softae-campaign`. Do not
remove it.

**Tab 8 — Analysis.** *Fit & Export*: **Load File(s)…** (`.txt`, `.csv`, `.dat`) → Nyquist + Bode
→ circuit model → **Fit All** → L, t, w in cm → results table of R₀, R₁, σ per channel →
**Save to Database** / **Browse Database** / **Export CSV**. *EIS Browser*: three-pane viewer
(Overview / Inspection / Conductivity); **↻ Reload from DataStore** opens a dialog with
run/channel/limit filters and loads or imports selected rows; **⤢ Pop Out Window** detaches it.
Reload and import never auto-fit. Standalone:

```python
from softae.gui.widgets.eis_visualizer_widget import EISVisualizerWindow, ListEISSource
EISVisualizerWindow.open(ListEISSource(entries))   # blocks until the window closes
```

**Tab 9 — BO Simulator.** Offline Bayesian-optimization sandbox against a simulated conductivity
landscape; needs no `InstrumentManager`. Acquisition (`ucb`/`ei`) and κ, batch size and strategy,
seed, budget; optional temperature axis folded into an Arrhenius/VFT parameter; σ map vs
derived-objective map, convergence trace, suggested-point scatter; JSON export.

**Tab 10 — Live BO Campaign.** The hardware-in-the-loop optimizer.

| Search-over mode | Searched | Objective |
|---|---|---|
| Raw volumes | Per-pump µL directly | mean \|Z\|, minimised |
| Composition targets | Molar ratio / dried fraction / concentration, each Low→High | σ, maximised |

Raw volumes has no stock identity, hence no dry thickness and no σ; composition targets give every
trial a predicted thickness. Stocks and pump assignment come from the persisted pump loadout, so
declare it in **Instruments → Syringe Stock…** first ([§12](#12-softae-campaign)). A target row with
`Low == High` is pinned: held constant, kept out of the optimizer. **Direction** defaults to `auto`
and should stay there ([§12](#12-softae-campaign)). Also here: the single-use-electrodes switch and
electrode capacity, seed observations, an optional prior mean, a pre-run overflow scan, and a
projected duration plus stock-runway preflight. **Starting a campaign shows the Final-Check digest
as a dialog before anything is spawned**; on a block, **Proceed** is disabled
([§12](#12-softae-campaign)). Between the head check and the digest the tab asks **Is RE tied to CE
(jumper on)?** with nothing pre-selected; cancelling it starts nothing, writes nothing, releases
nothing and leaves the log and plots as they were (one `Not started` line is added), and the answer
reaches the child as `--re-tied` or `--re-untied`. A window opened under an
older version passes neither flag, so its child refuses (exit 3) after the rig has been released:
restart the GUI after updating. A campaign started here runs as a separate `softae-campaign` process;
when it fills its board the exchange is cancelled, stopping the run with everything already
measured kept.

**On mock drivers the campaign runs in `<store>/mock`.** The tab launches `softae-campaign run` as a
separate process, and on mock drivers it passes `--mock --project <store>/mock`, because the CLI
refuses a simulated run into the production store ([§12](#12-softae-campaign)). The GUI's own
occupancy map, consumables and reservoir panels and Analysis tab read the production store, so they
do not show the simulated run's rows. The Final-Check digest you approve in the GUI is built
against the production store; the child's own digest, approved by its `--yes`, reads `mock`. The
launch spec and the log still go under the GUI's store (`launched/`, `logs/`). A simulated run takes
no rig lock, so the attached view cannot follow it. When a refused launch is saved to
`<store>/rejected/`, its terminal command on mock drivers keeps `--mock` and names `<store>/mock`;
it never carries `--head-up`/`--head-down` or `--re-tied`/`--re-untied`, so add one of each.

**Tab 11 — Catalogs.** Read-only browser over the chemical and solution catalogs with an **Edit**
button opening the Catalog Manager ([§11](#11-deposition-twin-and-catalogs)).

**Tab 12 — Deposition.** The deposition twin embedded in the main window
([§11](#11-deposition-twin-and-catalogs)).

**Tab 13 — Process Studio.** Browse the task catalog and deposition recipes from `tasks.toml` /
`recipes.toml`, see each method's maturity level, and build, preview and run workflows against
connected instruments. Maturity is warn-and-proceed: a campaign running a method below its
expected maturity emits `method_below_maturity` and continues.

The `dropcast_sweep` recipe's **`wells`** and **`pumps`** fields take the list grammar of
[§5](#channel-and-id-lists). Wells run from 1 to the number of electrodes on the chosen PCB layout;
pump ids start at 0. A reversed range, a non-number, an out-of-range value or an empty field is
refused when the workflow is built, with a message naming the field; before 2026-12-04 these were
dropped silently or crashed. Wells are cast in the order you write them. A well or pump index
written twice, including through overlapping ranges such as `1-3,3-5`, is **refused**, with a
message naming the field, the text and the repeated value; a non-whole number or a true/false
value in a list is refused too. It is not collapsed because, in the previously committed code, a
repeated pump index sent that pump two dispense commands per cast with nothing flagging it.

---

## 5. Command-line tools

| Command | Purpose | Section |
|---|---|---|
| `softae-gui` | Launch the desktop application | [§3](#3-launching-the-gui) |
| `softae-run` | Execute a workflow YAML headlessly | [§6](#6-softae-run-and-workflow-yaml) |
| `softae-campaign` | Run / resume / control an autonomous campaign | [§12](#12-softae-campaign) |
| `softae-commission` | Acquire and derive the EIS fixture calibration | [§13](#13-softae-commission) |
| `python -m softae.tools.board_baseline` | Register plates and record bare-board baselines (`softae-board` after reinstall) | [§13](#bare-board-baseline-softae-board) |
| `softae-deposition` | Standalone deposition-twin GUI | [§11](#11-deposition-twin-and-catalogs) |
| `softae-method` | Method maturity (`status`, `test`, `promote`, `sign-off`, `versions`) | `docs/METHOD_MATURITY_PIPELINE.md` |
| `softae-catalog` | `init` — seed `data/` with the placeholder catalog, never overwriting | *Before you start*, above |
| `softae-web` | EIS web visualizer over the DataStore; needs `[web]` | `python -m softae.web --help` |
| `softae-shadow` | Arm, rehearse and review a shadow campaign | [§15](#15-softae-shadow) |
| `softae-thickness` | Plan and record an unconfounded thickness series | [§16](#16-softae-thickness) |
| `softae-equilibration` | Measure σ(t) and derive the conditioning hold | [§17](#17-softae-equilibration) |
| `softae-env` | Hold the chamber at a humidity and measure nothing | [§18](#18-softae-env) |
| `softae-eis-timing` | Time EIS acquisition grids | `python -m softae.tools.eis_timing --help` |
| `softae-eis-validate` | Validate the adaptive-acquisition path | [§19](#19-softae-eis-validate) |
| `python -m softae.tools.c_cell` | Measure, preview and record the cell capacitance per channel group (module form only) | [§14](#regime-b-film-arc-route-eis-regime_b) |
| `python -m softae.tools.regime_b_replay` | Replay stored spectra with `regime_b` off and on; read-only (module form only) | [§14](#regime-b-film-arc-route-eis-regime_b) |

`softae` is an additional `gui_scripts` launcher for the GUI.

**Install state in this venv (2026-09-21).** `softae-env`, `softae-eis-timing`,
`softae-eis-validate` and `softae-catalog` are registered in `pyproject.toml` but have **no
generated `.exe` here**; they were added after the last editable install. Re-run
`pip install -e .`, or use the module form, which resolves either way:

```bash
python -m softae.tools.env_hold --help        # softae-env
python -m softae.tools.eis_timing --help      # softae-eis-timing
python -m softae.tools.eis_validate --help    # softae-eis-validate
python -m softae.tools.catalog_init --help    # softae-catalog
python -m softae.tools.shadow_review --help   # softae-shadow — module is shadow_review, not shadow
```

Console scripts are generated at install time, so "command not recognized" on a documented command
is almost always a stale install. A missing **extra** is a different failure: `softae-web` without
`[web]` names the missing package, prints `pip install "softae[web]"` and exits **1** (argparse
owns 2 for usage errors); `softae-web --help` still works without it.

**Interlock.** Any command that drives real motion hardware also requires
`SOFTAE_ALLOW_HARDWARE=1` — see [§8](#8-stopping-safe-exit-interlock-head-state).

### Channel and id lists

Every option that takes a list of channels (`--channels`) or of measurement ids (`--ids`,
`--declare-ids`) reads one grammar: whole numbers and inclusive `low-high` ranges, separated by
commas. Spaces are ignored, and a number given twice counts once. Channels run from 1 to 32.
Measurement ids may not exceed 2**63 - 1, and one range may cover at most 100,000 ids, so a typo such as
`1-99999999` is refused instead of building a huge list. Numbers are plain ASCII digits only.

| You type | Result |
|---|---|
| `1-4,9` | 1, 2, 3, 4, 9 |
| `9,1-4` | 9, 1, 2, 3, 4: the order you wrote (see below) |
| `3,1,3` | 3, 1 |
| `2,,4,` | 2, 4: empty entries are skipped |
| `8-5` | Refused: reversed range |
| `0` or `33` as a channel | Refused: out of range [1, 32] |
| `a` or `1.5` | Refused: not a whole number |
| `1_0` or `+3` | Refused: digits must be plain ASCII digits |
| An id above 9223372036854775807 (2**63 - 1) | Refused: out of range |
| nothing | Refused: no channels given |

A refusal is one line that names the option, what you typed and why, for example
`--channels '0': channel 0 out of range [1, 32]`, and nothing is measured or written. The
commissioning, board and thickness tools then exit 1; `c_cell` and `regime_b_replay` refuse
through the argument parser, which adds a usage line and exits 2. Before 2026-12-03 a reversed
range or a non-number was dropped silently by some tools and ended in a traceback in others.

The order you wrote is kept by `softae-commission` (`run`, `derive`, `invalidate`,
`declare-re-connection`), `softae-board run`, `softae-thickness plan`, `c_cell` and
`regime_b_replay`; `run` measures channels in that order. `softae-equilibration` and
`softae-eis-validate` use the same grammar but sort the channels.

### Empty values and the project directory

**An empty value is refused, not defaulted.** An option typed with nothing in it, such as
`--declare-ids ""` or `--project "$P"` when `P` is unset, is refused in one line that names the
option and says what leaving it out would do, for example
`--project '': given but empty; name a project directory, or leave --project out (the store is then [data] project_dir).`
Nothing is opened, prompted, claimed or connected first, on every subcommand, previews included
(`plan`, `--dry-run`, `softae-campaign check`). A value of only spaces counts as empty; a real path
with stray spaces around it is used with the spaces removed. Leaving the option out still gives its
default. For lists the rule covers `--channels` and `--declare-ids` on `softae-commission derive`
(exit 1): an empty `--declare-ids` used to declare **every** unknown-mode row.

Every tool that takes a project directory follows it:

| Tool | Option | Exit on an empty value | Left out |
|---|---|---|---|
| `softae-commission` (every subcommand), `softae-board` | `--project` | 1 | `[data] project_dir`; its `mock` subfolder under `--mock` |
| `softae-env`, `softae-equilibration` | `--project` | 1 | `[data] project_dir`; its `mock` subfolder under `--mock` |
| `softae-thickness` | `--project` | 1 | `[data] project_dir` |
| `python -m softae.tools.c_cell`, `python -m softae.tools.regime_b_replay` | `--project` | 1 | `[data] project_dir` |
| `softae-eis-validate` (`run`, `report`) | `--project` | 1 | `[data] project_dir`; its `mock` subfolder under `--mock` (`run --mock` writes there, `report --mock` reads it) |
| `softae-shadow rehearse` | `--project` | 1 | `[data] project_dir` |
| `softae-shadow review` | `--project` | 1 | No store is read; the review covers the log only |
| `python -m softae.tools.measurability_sweep` | `--project-dir` | 2 | `[data] project_dir` |
| `softae-campaign check` | `--project` | 2 | No store is read; board occupancy is reported unchecked |
| `softae-campaign run`, `resume` | `--project` | 2 | Not allowed: the option is required (exit 2). Under `--mock`, naming `[data] project_dir` itself is refused (exit 2); name its `mock` subfolder ([§12](#12-softae-campaign)) |
| `py -m softae.core.final_check` | `--project` | 2 | No store is read; board occupancy is reported unchecked |

Exit 2 is the code those three already give any bad argument; Final-Check keeps 3 for "do not
proceed". Before 2026-12-04 only `softae-commission` and `softae-board` refused: elsewhere an empty
value fell back to the production store or was read as left out, `softae-campaign run --project ""`
recorded the campaign into a new store in the current folder, and in several tools a value of only
spaces did the same.

---

## 6. `softae-run` and workflow YAML

```
softae-run <workflow.yaml> [OPTIONS]
```

| Flag | Description |
|---|---|
| `--mock` | Force mock instruments |
| `--real` | Require real instruments; fail if unavailable |
| `--dry-run` | Parse and validate only; print resolved steps |
| `--validate` | Check instrument/method names against the driver registry (exit 3 on failure) |
| `--log-dir DIR` | JSON-lines log directory (default `./logs`) |
| `--verbose` / `-v` | Step-by-step progress to stdout |

`--mock` and `--real` are mutually exclusive; omit both for auto-detect.

**Rig claim.** Before it opens a port, creates its log file or starts the run, `softae-run`
checks the rig lock and claims the rig as `workflow:<name>`, and it holds the claim until the
instruments are disconnected. If another process holds the rig, it prints who holds it and what to
do, and exits **4** having opened, logged and run nothing. A fully simulated session (`--mock`, or
auto-detect that found only mock drivers) claims nothing and is never refused; a session with any
real driver claims. `--dry-run` and `--validate` stop before this step. If `--real` cannot build a
driver, the command prints `Could not open the instruments: <reason>` and exits 1, where it used to
end in a traceback. If `--log-dir` cannot be created, it prints one line and exits 1. Ctrl-C at any
point, including during connect, disconnects what was opened and exits 130. On every exit the
instruments are disconnected before the rig claim is released.

| Exit | Meaning |
|---|---|
| 0 | Success |
| 1 | Workflow error, instrument failure, `--real` could not build a driver, or `--log-dir` could not be created |
| 2 | Bad arguments / parse error |
| 3 | `--validate` found errors |
| 4 | Another process holds the rig; nothing opened, logged or run |
| 130 | Interrupted (Ctrl-C) |

Each run writes `logs/<name>_<UTC>.jsonl`, one JSON object per step with `timestamp`, `workflow`,
`step`, `instrument`, `method`, `params`, `tags`, `duration_s` and `result`.

### Schema

```yaml
name: "experiment_name"              # REQUIRED
description: "What this does"        # optional
variables:                           # optional — $var references
  my_list: [1, 2, 3]
  my_value: 42
metadata: {}                         # optional — logged for provenance

setup:                               # at least one phase section is needed
  - name: step_name                  # REQUIRED
    instrument: instrument_name      # REQUIRED — must match InstrumentManager
    method: method_name              # REQUIRED — must be callable on the driver
    params: { key: "$my_value" }     # optional — kwargs passed to the method
    timeout_s: 120                   # optional
    retry: 1                         # optional (default 0)
    depends_on: []                   # optional — see below
    tags: {}                         # optional

loop:                                # optional — a dict, not a list
  iterate_over: my_list              # list → len(list); int → that count; omitted → 1
  steps: [...]

teardown:                            # optional — always runs, even on error or abort
  - ...
```

| Interpolation | Behaviour |
|---|---|
| `"$var"` (exact match) | Replaced with the value, type preserved (`"$my_value"` → `42`) |
| `"prefix_$var_suffix"` | String substitution only |
| Nested | Works inside dicts and lists in `params` |

Loop steps get `__iter0`, `__iter1`, … suffixes and `{"iteration": "N"}` tags.

| `depends_on` | Behaviour |
|---|---|
| Field absent | Implicitly depends on the previous step — sequential |
| `depends_on: []` | No dependencies; may run in parallel with other independent steps |
| `depends_on: ["a", "b"]` | Waits for both |

The executor topologically sorts steps into tiers and runs each tier concurrently via
`asyncio.gather`. Circular dependencies and references to non-existent step names are rejected at
parse time; dependencies must stay inside one phase. Inside a loop, names resolve within the same
iteration (`measure__iter2` waits for `deposit__iter2`). If a dependency fails, its dependents are
skipped and other steps in the tier still complete.

### Driver parameter names

`params` keys are passed as `**kwargs`, so they must match the driver method's signature exactly.
Check the driver signature before relying on a row.

| Instrument | Method | Params |
|---|---|---|
| `stage` | `move_to` / `move_by` | `x, y` / `dx, dy` |
| `syringe` | `single_pump` | `res_vol`, `ID`, `rate`, `dispense_vol` |
| `piezo` | `set_channel` / `apply_profile` / `standby` | `channel, enabled` / `frequency_hz, on_s, rest_s` / — |
| `temp_controller` | `write_sp` | `T_SP`, `print_flag` |
| `temp_controller` | `wait` | `within`, `equilibration_time`, `timeout` |
| `temp_controller` | `ramp_linear` | `start`, `end`, `rate`, `step` |
| `temp_controller` | `anneal` | `target_temp_C`, `hold_time_s`, `ramp_rate_C_per_min` (opt, °C/min; the retired `ramp_rate` is refused), `tolerance` (opt, 1.0), `approach_timeout_s` / `descent_timeout_s` (opt) |
| `pico1` / `pico2` | `sendscript_getdata` | `mscrpath`, `outdir`, `chan` |
| `rh_controller` | `set_setpoint` | `sp` |
| `camera` | `snap` | — |
| `lamp` | `on` / `off` | — |

### Bundled templates

| File | Description |
|---|---|
| `workflows/standard_eis_sweep.yaml` | 16-channel EIS sweep with formulation |
| `workflows/single_drop_and_measure.yaml` | Single-channel deposit + EIS |
| `workflows/temp_ramp_eis.yaml` | Temperature ramp with EIS at each point |
| `workflows/examples/piezo_assisted_dispense.yaml` | Piezo around dispense, optional profile apply |
| `workflows/examples/01_hello_stage.yaml` | Stage movement test |
| `workflows/examples/02_temp_setpoint.yaml` | Temperature set/read |
| `workflows/examples/03_three_channel_eis.yaml` | 3-channel deposit + EIS loop |

---

## 7. EIS analysis API

```python
from softae.analysis.eis_data import EISResult

result = EISResult.load("path/to/eisdata.txt")
result = EISResult.from_arrays(channel=1, f=freqs, z_real=z_prime, z_imag_neg=neg_z_dd)
result.save("output/E1_eisdata.txt", study_name="my_study")
```

File format is 5-column text with a `#`-prefixed metadata header
(`f(Hz) Z_total(Ohm) phase(deg) Z'(Ohm) -Z''(Ohm)`).

```python
from softae.analysis.eis.engine import analyze_spectrum
from softae.analysis.eis.geometry import CellConstant

# Per-sample geometry in cm: electrode gap L, film thickness t, stripe length w.
cell = CellConstant.from_legacy(0.2, 0.175, 0.2)

# `engine` is deliberately not passed — `[eis] engine` decides, for every call site at once.
report = analyze_spectrum(eis_result, cell=cell, model_name="simpleSalt")
print(report.fit.R0, report.fit.R1, report.fit.success)

if report.sigma.mode == "value":
    print(report.sigma.value)                     # S/cm
elif report.sigma.mode in ("bound", "bound_unqualified"):
    print(report.sigma.upper_bound)               # σ ≤ this; NaN = no ceiling stated
elif report.sigma.mode == "not_judged":
    print(report.sigma.as_text())                 # bad-data spectrum: no value, no bound
else:                                             # "unavailable"
    print("no thickness, rejected, or (regime A) only a lower bound")

# The store's and the campaign's reading of the same report — one mapping, never re-derived:
from softae.analysis.eis.observation import sigma_observation
obs = sigma_observation(report)   # obs.kind: "value" | "upper_bound" | "lower_bound" | None
print(obs.kind, obs.reported, obs.lower, obs.regime, obs.admitted, obs.classified)
```

Always check `report.sigma.mode` before reading `.value`: of the five modes only `value` fills it,
and `not_judged` states neither a value nor a bound. What the three kinds mean, and which
are admitted, is in [§14 *Regime-aware sigma*](#regime-aware-sigma-and-bounds); how to read a
bound, in [§14 *Reading a sigma upper bound*](#reading-a-sigma-upper-bound).

| Registry | Engine | Models |
|---|---|---|
| `analysis/circuit_fitting.CIRCUIT_MODELS` | `legacy` | `simpleSalt` (R₀-CPE₀-p(R₁,C₀), 5 free), `flexSalt` (same with fixed C₀, 4 free) |
| `analysis/eis/models.EIS_CIRCUITS` | `gated` | `blocking_coplanar` (R0-CPE0-p(R1,C0)), `blocking_coplanar_L` (adds L0; ships unused — L must be pinned from a short blank, not fitted) |

The two key spaces deliberately do not collide, so a name cannot be resolved by the wrong engine.
`simpleSaltMembrane` is retired and `fit_circuit` raises on the name; use `simpleSalt` for membrane
samples.

`circuit_fitting.z_to_sigma(L, t, w, R1)` and `FitResult.sigma(L, t, w)` are **deprecated**, emit a
`DeprecationWarning`, and have no callers: they divide by a geometry with no provenance and bypass
`[eis] engine`. They survive only as the oracle the parity tests check `CellConstant.sigma` against.

---

## 8. Stopping, safe exit, interlock, head state

| Toolbar position | Control | When |
|---|---|---|
| Left | red **⛔ EMERGENCY STOP** | Something is going wrong now |
| Right | amber **⏻ SAFE EXIT** | You are finished and leaving |

Both drive the same park sequence; there is no second path to the hardware.

1. Retract dispenser head
2. Stop syringe pumps 0, 1, 2
3. Set temperature to 10 °C
4. Leave the humidifier **purging dry** — PID stopped, setpoint 0, duty held at `out_min` (0.01)
5. Lamp off

Each step is attempted even if others fail, and a dialog reports successes and errors. The
humidifier step is graded *commanded, never verified*: an absent or disconnected RH controller is
skipped, while a driver exposing no `safe_dry()` or a failed duty write is reported as an error.

**After an emergency stop the two Aalborg PSVs stay open with dry gas flowing for about 25 s**,
closing when the Trinket's deadman fires. Heater, pumps and lamp act immediately; only the RH axis
has this window. The dialog reports `DRY-PURGED … Leaving it commanded is DELIBERATE` — a success,
not a softened failure. Every route behaves this way: E-Stop, Safe Exit, the window's X, a
fault-class campaign park, crash and signal recovery (Ctrl-C, `SIGTERM`), and the unclean-shutdown
recovery park at next launch. No caller can ask for the other end state.

**Safe Exit and the head.** If the head is down, Safe Exit asks: **Raise head, then exit** (the
default, selected by Enter); **Leave head down, then exit** (for a head holding a position — an
anneal hold in the flush basin under `rest_head = "down"`, a paused cast, a drop it is sitting
in); or **Cancel** (nothing is touched, the window stays open). A raised head, an absent or
disconnected syringe, or a driver that does not track head state all exit without the prompt.
Every other route out, including the window's X, raises the head. Pumps, temperature, humidifier
and lamp are parked unconditionally in both modes. If any subsystem fails to park, Safe Exit reports what failed and asks before closing.

**Closing mid-run** cooperatively aborts a running experiment, BO campaign or Arrhenius sweep —
the same effect as its Abort/Stop button — before the window finishes closing.

**Hardware interlock.** With a real stage, syringe or piezo present, a headless workflow refuses to
execute unless the rig is armed for the session:

```bash
export SOFTAE_ALLOW_HARDWARE=1        # bash
$env:SOFTAE_ALLOW_HARDWARE = "1"      # PowerShell
```

Launching the GUI arms its own process. Mock managers never trip the interlock.

**Dispenser head state.** The up/down state cannot be read back from hardware, so it is asked at
startup and gates stage motion. The answer is authoritative and is not overwritten by connecting or
reconnecting instruments; both `softae-campaign` and the GUI re-confirm it before a run that moves
the stage.

**The head line is driven low before the question.** The head toggles on a pulse written to the DAQ
line `[instruments.syringe] head_channel`. After a PC restart or a DAQ re-plug that line is
suspected (not proven) to idle high, so the first flip would move the head twice and leave the
software believing the opposite of the truth. Before the head question at GUI startup, at the GUI's
run start gates and at the `softae-campaign` terminal prompt, the software therefore drives the line
low once and waits one second (the *prime*). When the line was high, the prime can itself move the
head once, so **look at the head when the question appears, not before.** The prime never changes
what the software believes about the head; your answer does. On a real rig it is skipped, and
recorded as skipped, when hardware is not armed or when another process holds the rig. The E-Stop
dialog's head question is not preceded by a prime. The GUI logs the outcome (at WARNING unless the line was driven
low) and asks the question either way.

**Faults, consumables, purge, alerts.** A failing trial is retried; a systematic-looking fault parks
the run, keeping its checkpoint. **A safety refusal is never retried:** a limit or reservoir hard
stop, a rig that was never armed, an anneal that never reached its band, or a run plan that cannot
compile parks the run on the first attempt, even when it is raised inside a workflow step. The
executor neither re-runs the step nor replays the channel (that would cast and anneal again), and
the park reason names the refusal first and the step it came from second. Only a value is told to the optimizer, never a `0.0` stand-in;
a well that was measured but gave only a bound is recorded and not told, and what counts as
*measured* for the park rule is in [§14](#regime-aware-sigma-and-bounds). Stock levels are
tracked in a ledger and projected before a run alongside projected duration and waste accrual; undeclared stock is "unknown", never "empty". `[purge]` ships `actuate = false`,
so windows are planned and logged without moving a pump. `[purge] rest_head` sets where the
dispenser head rests during an anneal hold and after a GUI run: `"down"` (shipped) lowers it into
the flush basin, so the tip sits in flush and a purge there needs no motion; `"up"` leaves it raised
where the run left it, with no stage travel. With `"up"` the tip sits in air for the whole anneal,
and an armed purge during the anneal costs a stage move and two head flips (a purge always lowers
into the basin to dispense, then raises the head again). Any other value is refused. Parks, gate timeouts, board exchanges,
bound streaks and stock warnings are written to the DataStore as alerts.

---

## 9. Errors and troubleshooting

Error classes live in `softae.errors`:

```
SoftAEError
├── InstrumentError (message, instrument)
│   ├── ConnectionError_      — failed to open port
│   ├── CommunicationError    — timeout / no response
│   └── SafetyError           — value exceeds a configured limit (requested, limit)
├── WorkflowError
│   ├── StepTimeoutError      — step exceeded timeout_s (step name, timeout)
│   ├── AbortedError          — user or agent aborted
│   └── ValidationError_      — bad YAML / missing field
├── AnalysisError             — fit failure / data mismatch
├── OptimizerError
└── CampaignError
```

| Symptom | Cause | Fix |
|---|---|---|
| `softae-gui` not found | Not installed editable | `pip install -e .` from `softae-next/` |
| A documented command not found | Entry point added after the last install | `pip install -e .`, or `python -m softae.tools.<module>` |
| All instruments DISCONNECTED | Hardware absent, or auto-detect fell back | Check cables and ports, or run `--mock` |
| `SafetyError: requested 250.0 exceeds limit 200.0` | Setpoint above the configured max | Edit `[safety] temp_max_C` |
| Camera preview freezes the GUI | Not using `CameraWorker` | Report as a bug — the SDK needs its own thread |
| RH shows `nan %` | PID not started and no sensor connected | Start the PID loop or connect the SHT31-D |
| Workflow step raises `TypeError` | YAML param names do not match the driver signature | See the table in [§6](#6-softae-run-and-workflow-yaml) |
| `No module named 'hid'` | Hardware extras absent | `pip install -e ".[hardware]"` |
| Config not found | TOML not in CWD and no env var | Set `SOFTAE_CONFIG`, or copy `softae_config.toml` to CWD |
| EIS fit returns `success=False` | Bad initial guess or wrong circuit model | Try another model; check data quality |
| `ModuleNotFoundError` from `softae-web` | `[web]` extra absent | `pip install "softae[web]"` |

### Device firmware

`rh_controller` and `piezo` each talk to an Adafruit Trinket M0 running its own CircuitPython
program, versioned at `scripts/trinket_firmware/` with SHA-256 per file and each device's protocol.

| Directory | Volume | Role | Firmware deadman |
|---|---|---|---|
| `dac0_rh/` | `DAC0` | RH controller — two Aalborg PSV valves, wet/dry mix | ≈ 25 s, self-recovering |
| `pwm0_piezo/` | `PWM0` | Piezo driver — two duty-cycled channels | 600 s, needs a fresh command to clear |

The device is the truth; the directory is a record. Nothing there is imported, executed or synced,
and the two boards run different CircuitPython builds (`DAC0` 9.2.7, `PWM0` 10.2.1). If the repo
copy and the `CIRCUITPY` volume disagree, the volume is right — re-copy and re-hash.

**Redeploying firmware is hardware actuation**: an operator copies `code.py` onto the volume and
CircuitPython restarts the program mid-loop, dropping valve or piezo drive at an arbitrary moment.
Never redeploy while a campaign, hold or experiment is running.

---

## 10. DataStore

Every run is persisted in a project-scoped SQLite database in WAL mode.

```toml
[data]
project_dir   = "~/softae_data"   # default; auto-created on first use
db_filename   = "softae.db"       # default; the SQLite file sits in project_dir/db/
auto_save_eis = true
```

| Table | Content |
|---|---|
| `experiments` | Run lifecycle — name, start/end, status, config hash, notes |
| `measurements` | Per-channel raw-data paths, `modality`, `payload_path`/`payload_format`, `sample_uuid` |
| `conditions` | Environmental snapshots (formulation, processing, measurement, anneal) |
| `fit_results` | Fit parameters, plus `arc_state`, `arc_f_peak_hz`, `arc_f_low_hz`, `arc_phase_low_deg`; the stated σ claim (`sigma_kind` and its siblings); which phase floor decided the label (`floor_source`: `sweep`, `regime_a_plateau`, `regime_b`, `none`, `unlabelled`; NULL = not recorded) and, for a bound, its ceiling ([§14](#which-floor-decided-the-label)); which fixture calibration the analysis used (`calibration_state`, below); the value-admission record (`judgement`, the record-only `conductance_check`, the floor's lookup basis and statistic, [§14](#which-floor-decided-the-label)) |
| `formulations` | Dispense volumes, deposit area + thickness provenance, `sample_uuid` |
| `electrode_occupancy` | Spent wells per `(board_id, electrode)`, `sample_uuid` |
| `arrhenius_results` | Per-series E_a and σ₀ |
| `board_state`, `rig_state` | Board and rig-claim state |
| `campaign_checkpoints` | Resume checkpoints |
| `alerts` | Parks, gate timeouts, exchanges, stock warnings |
| `reservoir_levels` | Declared stock ledger |
| `eis_calibrations` | Append-only calibration history |
| `fixture_corrections` | One row per analysed spectrum, including declined ones |
| `thickness_plans`, `measured_thickness` | Thickness plans and profilometer readings |
| `schema_version` | Append-only epoch ledger — schema shape and changes of meaning |
| `doe_parameters` | One row per campaign well and iteration: its parameters, the admitted objective, and `observation_json`, what the engine stated ([§14](#which-floor-decided-the-label)) and the calibration it was read under (below) |

**Which calibration a fit row was read under.** The fixture calibration ([§13](#13-softae-commission))
sets the instrument envelope and the lead correction an analysis uses. `fit_results.calibration_state`
records what the analysis did with it, and says how to read the two columns beside it,
`calibration_hash` and `calibration_stale_reason`:

| `calibration_state` | Meaning | `calibration_hash` | `calibration_stale_reason` |
|---|---|---|---|
| `applied` | A current calibration was on file and the analysis used it | Its hardware hash | Empty |
| `stale` | One is on file, but the hardware has changed since it was derived, so its constants were dropped, not used | The dropped set's hash | Why it is stale |
| `none` | One was looked for and none is on file | Empty | Empty |
| `not_consulted` | None was looked for: the legacy engine, or a caller that supplied the envelope and the correction itself | Empty | Empty |
| NULL | Not recorded: no analysis report reached the store, or the row was written before 2026-12-04 | NULL | NULL |

`applied` means the calibration fed the result (the phase floor and/or the lead correction); it
does not by itself mean the lead correction ran on that channel.

NULL never means "no calibration"; that is `none`. The column is added to an existing store the
first time the new code opens it, and old rows are not backfilled. Which save paths carry it is in
[§14](#which-floor-decided-the-label).

**Which calibration a campaign well was read under.** A campaign writes no fit rows, so each
well's `doe_parameters.observation_json` carries the same three fields under one key,
`"calibration"`:

| `"calibration"` holds | Means |
|---|---|
| Key absent | The row was written before 2026-12-05 |
| `null` | Not read: no report reached the record, its calibration part could not be read, or no replicate's was |
| A dict, all three fields `null` | The report was read and stated no known calibration state |
| A dict with `calibration_state`, `calibration_hash`, `calibration_stale_reason` | The calibration, read as in the table above |
| A list | Replicates recorded as one well did not all carry the same calibration (or one was not read): one entry, a dict or `null`, per replicate in step order. Replicates that agree give their one shared dict |

A simulated campaign's wells show the calibration on file for the real fixture (`applied`, for
example): the calibration file is read whatever the drivers are. Only the run's `provenance.json`
says the run was simulated ([§12](#declaring-stock-and-what-a-run-records)).

**Payloads.** Alongside the transitional `runs/<run_id>/data/eis/<stem>.txt`, every routed
measurement writes `runs/<run_id>/data/<modality>/<stem>.nc` — a self-describing xarray Dataset
whose `attrs` carry `run_id`, `measurement_id`, `channel`, electrode geometry and `sample_uuid`.
The sibling tree per modality means retiring the `.txt` files is not a payload migration. Writing a
payload is best-effort: on failure the measurement row is still written and `payload_path` /
`payload_format` stay NULL. A NULL path means *no payload*, never a path to a missing file.

**`sample_uuid`** is minted when a well is consumed, one per `(trial, channel)`, and stamped into
`formulations`, `electrode_occupancy` and `measurements`, into workflow step tags, and into the
payload `attrs`. It is a **grouping key, not a unique one**: a three-temperature sweep off one film
is one identity and three rows. A batch round of q wells mints q identities. Rows recorded before
2026-08-08 carry NULL and are not backfilled; a resumed campaign mints for new trials only.

The HT tab calls `start_run()` / `record_measurement()` / `finish_run()`; the Manual tab records EIS
snapshots to a daily pseudo-run (`manual_YYYYMMDD`); the CLI runner logs the config hash as its
first provenance event.

```python
from softae.core.data_store import DataStore

ds = DataStore("~/softae_data")
runs  = ds.query_runs()
meas  = ds.query_measurements(run_id)
conds = ds.query_conditions(run_id)
fits  = ds.query_fits(run_id)
```

---

## 11. Deposition twin and catalogs

The deposition twin (`softae.core.deposition`) casts an `ElutionResult` into cylindrical wells,
evaporates the carrier at a tunable percentage while retaining all dep volume, and reports
flat-disc thickness plus a mass balance. Pure math, no hardware.

```python
from softae.core.formulation import (
    Chemical, ChemicalCatalog, Solution, SolutionComponent, compute_elution_volumes,
)
from softae.core.deposition import WellGeometry, simulate_plate_deposition

catalog = ChemicalCatalog()
catalog.add(Chemical("PEO", density_g_per_mL=1.2))
catalog.add(Chemical("Water", density_g_per_mL=1.0))

solutions = {"stock": Solution("stock", [
    SolutionComponent("PEO", "dep", 1.0, "mL"),       # solute — retained
    SolutionComponent("Water", "carrier", 3.0, "mL"), # solvent — evaporates
])}

elution = compute_elution_volumes(solutions, catalog, target_deposition_uL=20.0)
well    = WellGeometry(diameter_mm=5.0, depth_mm=2.0)   # capacity_uL ~= 39.3
summary = simulate_plate_deposition(elution, well, evaporation_pct=95.0, n_wells=4)

w = summary.wells[0]
print(w.wet_thickness_um, w.final_thickness_um, w.overflows)
print(summary.total_eluted_uL, summary.total_dispensed_uL, summary.undeposited_uL,
      summary.total_evaporated_uL, summary.total_final_uL)
print("\n".join(summary.summary_lines()))
```

- `dispense_uL` may be `None` (equal split of `grand_total_uL`), one float per well, or a per-well
  list. Total dispensed can never exceed total eluted; the remainder is `undeposited_uL`.
- `simulate_well_deposition(...)` is the single-well equivalent, returning one
  `WellDepositionResult`.
- `carrier_keys=carrier_component_keys(solutions)` adds per-component final volumes
  (`component_final_uL`).
- Overflow (wet volume above capacity) is a flag, not an error.

**Standalone GUI:** `softae-deposition`, or `python -m softae.gui.deposition_app`.

Stock table columns: **Use**, **Auto**, **Solution**, **Fraction**, and read-only **Eluted µL /
Dep µL / Carrier µL**. **Auto ON** absorbs the remainder so fractions sum to 1; **Auto OFF** takes
an exact share, with `0` honoured literally. The default is Auto OFF at Fraction 0.00.
**Auto-balance all** sets Auto ON for every checked stock; **Normalize** rescales explicit
fractions to sum to 1.00. The Σ-fractions indicator warns without blocking: green Σ = 1; amber
Σ < 1, Σ > 1 or all-zero; red when explicit fractions exceed 1 while Auto rows are present (those
get clamped to 0). Carrier-only stocks (`dep_fraction` 0) are excluded from Σ. Equal *dep* share is
not equal *eluted* volume, because `eluted = dep / dep_fraction`; **Show component breakdown**
traces each chemical's role and eluted µL.

**Near-zero volumes.** A stock whose target is zero is dispensed as exactly zero, never as a
rounding remainder. A component that solves to 0.01 µL or less is not dispensed; the plan keeps the
solved value and adds a note saying so. With liquid correction on (**Apply liquid correction** on
Tab 3, or `[liquid_handling] enabled` for HT and campaign dispenses), a target at or below 0.01 µL
commands 0 µL, with no dead volume added.

Other inputs: target deposition µL; well diameter and depth (mm); well count and dispense mode;
evaporation slider (0–100 %, 0.5 % steps). Outputs: per-well table, mass-balance strip, red
overflow banner, an animated `WellSketch` cross-section, and **Export CSV…** writing `#CONFIG`,
`#STOCKS`, `#MASS_BALANCE` and `#WELLS` blocks.

**Catalogs.** `chemicals.csv` and `solutions.csv` load from `[paths] data_root`, resolved
**relative to the config file's directory** (absolute paths and `~` honoured); with no config it
falls back to `./data`, then to empty catalogs with a status message.

Routes to the slim Catalog Manager (catalog CRUD only): the main window's **Catalogs → Edit
Catalogs…** menu or toolbar button, the **Edit** button on Tab 11, or **Manage Catalogs…** in the
deposition panel. The full Formulation Manager (catalog editing plus the elution calculator and
pump controls) opens from Tab 5. Editing anywhere refreshes Tabs 11 and 12 live.

- **Save** writes back to the canonical `data_root` location; **Save As… / Load From…** handle
  ad-hoc files. **Reload catalogs** re-reads from disk.
- A component's **Chemical** field is a dropdown of current catalog chemicals; an unknown reference
  loaded from disk is preserved and selectable.
- **Renaming a chemical cascades** to every referencing component. A colliding rename is blocked
  and reverted; clearing a name is flagged by validation instead.
- **Save** and **Calculate** both validate first: a blank or non-positive density, a blank or
  non-positive component quantity, an unknown-chemical reference, or a data-bearing row with a
  blank name produces a Proceed/Cancel prompt and tints the offending cells. Blank molar mass or
  viscosity are legitimate and are not flagged.
- Every chemical field round-trips, including viscosity and the particulate flag, as does each
  component's calc mode. Fields the table does not show (such as `provides`) are kept on Save and on
  Copy to New.
- **Label** (optional last column of `chemicals.csv`, shown in the editor and the read-only catalog
  browser): a short display name. Blank means the chemical's name. Run summaries use it as the
  composition column header, so `Acrylic acid` with label `PAA` reads `PAA (dried vol. fraction)`.
  It is display only and never changes a calculation. A file without the column loads with blank
  labels; add one through the editor, not by hand-editing the CSV.

---

## 12. `softae-campaign`

A campaign is a closed loop: suggest → cast → measure → tell. Run it from Tab 10 or headlessly.

**Campaign stages** (operator ruling 2026-12-07). New specs are named by stage, not "rung N":

| Stage | What runs |
|---|---|
| `sim` | The software path on mock drivers |
| `fakecast` | Real chamber and reads; dispensing mocked |
| `fixedcast` | Real casting of a fixed design |
| `loop1` | One optimiser-chosen round |
| `auto` | Several rounds, unattended |

Spec files are named `<stage>_<system>_<board>_<date>.toml` under `data/campaigns/`. The existing
`rung3*.toml` files keep their names as records.

```bash
softae-campaign check   my_campaign.toml                                       # validate; no hardware
softae-campaign run     my_campaign.toml --project ./runs/aug --yes --head-up --re-untied
softae-campaign resume  my_campaign.toml --project ./runs/aug --yes --head-up --re-untied  # = run --resume
softae-campaign run     my_campaign.toml --project ./runs/aug --yes --mock --head-up --re-untied
softae-campaign control pause|resume|abort [--run-dir DIR] [--reason TEXT]
```

| Flag | Applies to | Meaning |
|---|---|---|
| `--yes` / `-y` | run, resume | Answers the launch prompts, Final Check included, but not the head, measurement-temperature or RE-jumper questions at a terminal. **Never overrides a block** |
| `--resume` | run | Continue a saved checkpoint; off by default |
| `--mock` | run, resume | Mock instruments for a full dry rehearsal. **Refused (exit 2) when `--project` is the production store** (`[data] project_dir`, compared after resolving `~`, `.` and case), and when that path cannot be read; use `<project_dir>/mock` or any other directory. A simulated run writes rows tagged like real ones, so nothing in the production store would mark them as simulated |
| `--project DIR` | check, run, resume | The project store. **Required** for `run`/`resume`, where it also decides where the resume checkpoint lives; optional for `check`. Empty is refused ([§5](#empty-values-and-the-project-directory)) |
| `--head-up` / `--head-down` | run, resume | Mutually exclusive. At a terminal the head question is still asked, with the flag as the default answer, and `--yes` does not skip it. Without a terminal the flag is taken as given and the head line is not primed. With neither flag, a terminal asks and a launch without one is declined (see **Head state** below) |
| `--re-tied` / `--re-untied` | run, resume | Mutually exclusive: RE tied to CE (jumper on), or not (jumper off, the film closes the loop). At a terminal the question is still asked, with the flag as the default answer. Without a terminal the flag is taken as given, and a launch with neither is declined (see **Reference-electrode jumper** below) |
| `--measure-temp-c C` | check, run, resume | The measurement temperature: replaces every stage setpoint in the file, never the cure. At a terminal it is the prompt's default; `check` applies it without asking. Refused (exit 2) when out of limits, equal to the cure, or when the file has no single setpoint (see **Measurement temperature** below) |
| `--verbose` / `-v` | all | DEBUG logging. Accepted before *or* after the verb |

Campaigns filter their log stream at `[logging] level` (INFO by default), which keeps the milestones,
hold verdicts and status line and drops the RH controller's per-update `rh_duty_sent`. `-v` restores
DEBUG, `rh_duty_sent` included — useful on a misbehaving approach, noisy over a six-hour run.

`control` reaches a campaign already running; `--run-dir` defaults to reading the rig lock, and
`--reason` is recorded verbatim in the transcript and, for `abort`, in the park alert.

| Exit | Meaning |
|---|---|
| 0 | OK |
| 1 | Campaign parked or failed |
| 2 | Usage or spec error |
| 3 | Declined — a gate answered no, a projected shortfall not accepted, head state not stated, the head line could not be driven low, the RE jumper not stated (no terminal and no flag, end of input, or five unanswered prompts), the measurement temperature not answered (end of input, or five refused answers), or `check` found a block |
| 4 | Rig busy — another process holds it; retrying later is correct |

`check` prints name, parameters, budget, channels, the preflight projection, the EIS calibration
advisory, any checkpoint summary, and the Final-Check digest below — the same page `run` shows, with
no prompt, since `check` connects nothing and moves nothing. The digest's Sequence section lists the
run-plan phases in order, each anneal with its effective cure ([Final Check](#final-check)). It does
**not** emit the rest-equals-cure warning: that is raised during `run`, after hardware connect, when
the deposition recipe is built.

`check` exits **3** when the Final Check holds a block, the same code `run` returns when it refuses
that launch. It still prints the whole page first, then one line on stderr saying the check is
blocked and how many blocks there are. Warnings never change the exit code, and neither does
leaving out `--project`: the board is then reported as unchecked, which is a warning.

**Head state.** The loop drives the head with conditional commands (raise if down, lower if up), so
a wrong belief costs one wrong flip. The flag records what is true *now*; an aborted run, a manual
jog or a power cycle all break inference from the last run.

At a terminal, `run` and `resume` prime the head line
([§8](#8-stopping-safe-exit-interlock-head-state)) and then ask `Is the dispenser head raised?`,
even when a flag was given: the flag is the default answer, a different answer wins, and `--yes`
does not skip the question. This happens before the stock projection and the Final Check, so a
launch declined at either may already have moved the head; the next launch asks again. Without a
terminal a launch with neither flag is declined (exit 3), so cron and scheduler invocations must
state the flag alongside `--yes`. Every other headless gate has a safe default, except the RE
jumper below; head position has none. A flag given without a terminal is taken as given and the line is **not** primed, since a
write after the answer could move the head behind it. A campaign started from Tab 10 is covered by
the GUI's own head check, which primes before it asks; a plain headless launch is not. **After a PC
restart or a DAQ re-plug, flip the head down and up once from the GUI and check it by eye before an
unattended launch.**

The outcome is printed as `head line primed: <outcome>` and stored as `line_prime` in the run's
`head_registered` event in `events.jsonl`, beside the registered head and its `source`.

| `line_prime` | Meaning |
|---|---|
| `driven_low` | The line was driven low |
| `mock` | Mock syringe; the line is simulated |
| `skipped_not_armed` | Real rig, hardware not armed; nothing was driven |
| `skipped_foreign_holder` | Another process holds the rig; nothing was driven |
| `skipped_answer_precedes_prime` | A flag was taken without asking; nothing was driven |
| `no_channel` | No `head_channel` is configured; nothing was driven |
| `no_nidaqmx` | The `nidaqmx` package is not installed; nothing was driven |
| `failed:<reason>` | The DAQ write raised. On a real rig at the terminal prompt the launch is declined (exit 3): a line that cannot be driven low cannot flip the head either |
| `unsupported` | No syringe, or a syringe driver that cannot prime |

**Reference-electrode jumper.** Directly after the head question, `run` and `resume` ask `Is RE
tied to CE (jumper on)?`. Look at the connector: a jumper left on after a reference session is
otherwise invisible to the run.

- **Answers:** `y` records `tied_to_ce` (a two-electrode read), `n` records `bridged_by_sample` (the
  cast film closes the loop), the same `re_connection` values commissioning records
  ([§13](#13-softae-commission)). With no flag there is no default (`[y/n]`) and an empty answer
  asks again; with a flag it is the default. Five unanswered prompts, or end of input, decline the
  launch (exit 3).
- **When it is asked:** like the head, at a terminal even under `--yes`, and under `--mock` too.
  Without a terminal the flag is taken; with neither flag the launch is declined (exit 3) before
  anything connects.
- **Resume:** the earlier run's answer is never the default. A different answer prints one line
  naming both, and both are recorded.
- **Record:** the answer is printed as `RE jumper: … [<source>]`, stored in the run's
  `events.jsonl` as `re_connection_declared`, and stamped as `re_connection` on every spectrum
  the run takes. Under the shipped configuration it changes the stored label, not the computed
  conductivity: the label reaches the cell constant only once a `k_config_factor` other than 1 is
  set and the sample's RE contact is verified
  ([§14](#14-eis-engine-gates-cell-constant-fixture-correction)).
- **Adopt and hand-cast:** adopt's `run` and the hand-cast tool's `measure` and `read` ask it after
  their head question and take the same flags, adopt and `read` treating the earlier run's answer
  as `resume` does; adopt under `--mock` does not ask and records
  untied (or the flag) as `mock (not asked)`.

**Measurement temperature.** After the RE-jumper question, `run` and `resume` read the stage (read-only)
and print the live reading, the controller setpoint, the file's value, the cure temperature and the
setpoint limits, then ask `Measurement temperature in C [<default>, <source>]:`. Enter keeps the
default. The value replaces every `temp_setpoint_C` in the file — the top-level `conditions` and
every phase's, an anneal phase's rest temperature included — and never the cure, so the projection,
the Final Check and the temperature waits all use it.

- **Default:** `--measure-temp-c` if given; on `resume`, the value the earlier run was pinned at;
  otherwise the file's value.
- **Refused:** not a finite number, outside the setpoint limits (the same limits as `cure_temp_C`),
  or equal to the cure. Five refused answers, or end of input, decline the launch (exit 3).
- **When it is asked:** like the head, at a terminal even under `--yes`. Without a terminal nothing
  is asked and the default is used and printed, so a campaign started from Tab 10 runs at the file's
  value. `check` never asks and never reads the stage.
- **Not offered** when the file sets no stage temperature or its setpoints differ: the run goes as
  written, and `--measure-temp-c` is refused.
- **Stage read:** skipped on a real rig when hardware is not armed or another process holds the rig.
  A controller that does not answer costs up to ~10 s and reads `unavailable`. A value below the
  current reading prints a note: the stage cools passively, so that approach is slow.
- **Record:** the choice is stored in the run's `events.jsonl` as `measurement_temp_pinned` (file
  value, value used, stage reading, controller setpoint, source).

### Final Check

Every launch is preceded by a digest that puts what the file intends beside what the bench holds:
the stocks on each pump, the measurement block, the run-plan sequence, board occupancy, EIS
calibration coverage, purge state, and the duration and stock projection. Each finding is `ok`, a
`warn` or a **`BLOCK`**.

| Surface | Behaviour |
|---|---|
| `softae-campaign run` / `resume` | Prints the digest, then asks `Proceed? [y/N]`. Declining exits **3** |
| Tab 10 | Shows the digest as a dialog before the campaign is spawned; on a block, **Proceed** is disabled |
| `softae-campaign check` | Prints the digest and stops, with no prompt. Exits **3** if the digest holds a block, otherwise 0 |
| `py -m softae.core.final_check <spec.toml> [--project DIR] [--yes]` | The same digest, standalone, against any spec |

**Reference electrode.** On `run`, `resume` and Tab 10 the digest adds a section putting the RE
jumper declared at launch beside the board's last recorded state in the store. It warns when the
two differ tied-versus-untied (the jumper moved, or the answer is wrong) and when RE is declared
tied on a campaign that casts; it never blocks, since a two-electrode read is legitimate. A board
baseline read is shown as the last state but not compared, since baselines are read with RE tied to
CE by construction; a store that cannot be read shows `NOT CHECKED`, never "nothing recorded". `check`
and the standalone digest have no launch answer and show no such section.

**A block is not overridable.** `--yes` answers warnings; it cannot answer a block, and neither can a
typed `y`. A block means the spec and the bench declaration contradict each other — a pump loaded
with one solution and assigned another in the file — which is precisely the case that used to load
clean and cast the wrong chemistry. Fix the spec or re-declare the loadout.

**A missing calibration is also a block.** If `[eis.fixture] fixture_id` names a fixture (anything
but `default`, the uncommissioned state) and no calibration loads for it, the digest names the
absolute path it looked in and blocks the launch: every channel would be corrected with configured
estimates instead of the commissioned constants, and σ was measured moving by up to 41× (slice-1 spec D4). Restore the file or fix the fixture name. **The calibration directory is
`calibration/eis` beside the config file**, whatever directory you launch from. It used to be
relative to the current directory, so a launch from elsewhere silently fitted uncorrected. If the
config's location is unknowable the lookup falls back to the current directory and logs
`eis_calibration_dir_cwd_fallback` at WARNING; a named fixture whose file is absent logs
`eis_calibration_configured_but_absent` at WARNING. The digest also warns when `[eis] regime_aware`
is off ([§14](#regime-aware-sigma-and-bounds)).

**The effective cure.** In the Sequence section, every anneal phase gets a second row giving the
cure the compiled step will run, overridden or not:

```
cure 95 °C (run; task 110 °C) · hold 2h (task) · ramp 4 °C/min (task) · ceiling 5.75h
```

`(run; task N)` means the spec overrides that value and the catalog task's own was N; `(task)` means
the value is the task's. A temperature-only override therefore still shows the hold and ramp it
inherits. `ceiling` is the step's time limit. With no task catalog, or a task the catalog does not
hold, the run's own values are shown, every other value reads `unknown`, and the row says why. The
row is information only: it adds no warning or block. `provenance.json` records the same values
([below](#declaring-stock-and-what-a-run-records)).

Without `--project` there is no store, so the digest reports board occupancy as **unchecked** rather
than clean. *Unknown* is never printed as *fine*. An empty `--project` is refused, not read as left
out ([§5](#empty-values-and-the-project-directory)).

### Declaring stock, and what a run records

Declare what is physically loaded in **Instruments → Syringe Stock…**. Each pump's solution is picked
from the project's solution catalog. Opened without a project store, the stock combos are **disabled**
with a visible notice — a pick that could not be persisted is worse than no pick — so open a project
first. Every re-declaration writes an INFO `stock_declared` alert, giving the loadout a history
instead of a silent overwrite.

Each run's `provenance.json` then records `stocks` **both ways**: `by_pump` (the physical fact) and
`by_name` (its interpretation), with `source` saying which record won — `spec` when the file's
`pump_assignment` was authoritative, `declared` when the bench loadout was — plus the catalog rows
and any disagreement. A wrong name is therefore checkable afterwards against the pump the volume
actually left, from the run directory alone.

Its `extra` block also records `rig`: `simulated` is `true` when every instrument that opens a port
is a shipped mock driver. `false` means **not confirmed simulated**: one real instrument, or any failure of the check,
gives `false`. Nothing else in a run says it was simulated; the wells' calibration record does not
([§10](#10-datastore)).

**The cure (schema version 3).** `provenance.json` is now `schema_version` 3. When the run plan has
an anneal phase it carries an `anneal` list, one entry per anneal phase: `phase` (its position),
`task`, `task_resolved` (whether the catalog held the task), `effective` (`target_temp_C`,
`hold_time_s`, `ramp_rate_C_per_min` as the step runs them; `null` when unknown or unstated),
`overridden` (the spec keys the run set, such as `["cure_temp_C"]`) and `timeout_s` (the step's time
limit; `null` when the task is unknown). With no anneal phase the key is absent. This is the same
calculation as the Final-Check cure row.

### Spec file

```toml
name      = "peo_licl_scan"
channels  = [21, 22, 23, 24]
pcb_name  = "SoftAE_EIS_4Stripe"
budget    = 40
optimizer   = "bayesian"
recipe_name = "two_phase"

[parameter_space.vol_p0]
type = "float"
low  = 5.0
high = 30.0
```

An unknown key is an error. Fields carrying live Python objects (`prior_mean`, `formulation`,
`piezo`, `seed_observations`) cannot be set from a file at all; those campaigns are built in Python
or from Tab 10. `general_formulation` is loadable (only the `formulation` key is refused), and so
is `run_plan` in the `[[run_plan.phases]]` form below.

**The cast recipe, and preconditioning.** A campaign compiles **`single_drop`** — one simultaneous
drop-cast per channel, then a wick — unless the spec sets `recipe_name = "two_phase"` (the older
`two_phase = true` selects the same recipe). Two-phase adds a per-channel **precondition** before
each cast: wick, push a rinsing-agent plug at the flush basin, pre-load the next composition, wick
again, so the lines hold the formulation about to be cast rather than the previous one.
**Preconditioning is not the default** — a spec naming neither key casts straight from whatever the
lines already hold, and `check` does not say which recipe it resolved.

| Key | Default | Meaning |
|---|---|---|
| `flush_factor` | `3.0` | Pre-load volume as a multiple of the cast volume |
| `line_flush_rate` | `500.0` | Total pre-load rate in µL/min, split across the pumps |
| `preload_wait_scale` | `[dropcast]` value | Multiplies the wait after the pre-load (60 s plus twice the pre-load pump time) |
| `precondition_wick_dwell_s` | `[dropcast]` value | Seconds at each of the precondition's two wick visits; the cast's own wick is unchanged |

All four are read only on the two-phase path. Where the HT tab's process is the reference, set the
first two to match the bench's `[dropcast]` values (`flush_factor`, `line_flush_rate_uL_min`) — the
spec defaults are not those values, so the two surfaces otherwise precondition differently while
naming the same recipe. The two timings, unlike `flush_factor`, default to the bench's `[dropcast]`
values when the file leaves them out; the HT tab always uses those. A negative or non-finite value
is refused, and so is a plan whose precondition would not finish inside its step's time limit. The
values are fixed at launch for the whole run and recorded in a `precondition_timing` event; a
resume takes them afresh from the file and config. The in-well settle time is unchanged.

**Casting one fixed recipe N times.** Pin a composition by writing it as a `[general_formulation]`
axis with `low == high`; a pinned axis is left out of the optimizer's parameter space. Add one
`int` axis to `[parameter_space]` (the shipped example calls it `replicate`) with `low = 1`,
`high = N`, set `optimizer = "grid"` and `budget = N`. Write every axis out in full — all six
required keys (`kind`, `a`, `b`, `low`, `high`, `basis`), including `b = ""` on a `dried_fraction`
axis — because an omitted key takes a default and casts a different composition. Any axis left
searched (`low != high`) must also be named in `[parameter_space]`, or `check` refuses the spec.
`examples/bench_instance.toml` is the worked example.

**Sampling an axis logarithmically.** A `[[general_formulation.axes]]` entry also takes an optional
`scale`: `"linear"` (the default, and what every spec written before the key means) or `"log"`,
which searches `log10` of the span so a 5 → 50 ratio axis spends as many draws in the low decade as
the high one. The bounds are published to the optimizer's parameter space in log10 units; nothing
else changes. A **pinned** axis ignores `scale` — its fixed value is used directly, never
exponentiated — so a pinned axis may sit at zero while a searched log axis may not (`low > 0`, or
the spec is refused).

**The deposit scale, and thickness per well.** Every composition campaign states its scale exactly
once in `[general_formulation]`:

| Write | Every well is cast at |
|---|---|
| `target_deposition_uL = 3.0` | The same deposit volume |
| `thickness_um = 150.0` with `thickness_basis = "dry"` (or `"wet"`) | The same film thickness; the volume is worked out from the board's well area |
| `thickness_basis` alone, plus a `thickness_um` parameter | The thickness its own suggestion carries |

To vary thickness from well to well, leave out both `target_deposition_uL` and `thickness_um` in
`[general_formulation]`, keep `thickness_basis`, and add a parameter named `thickness_um`:

```toml
[general_formulation]
thickness_basis = "dry"   # beside stocks, pump_assignment and axes as usual

[parameter_space.thickness_um]
type    = "categorical"
choices = [150.0, 225.0]
```

Each well is then solved at the thickness its suggestion carries; that thickness is recorded with the
well and used for its conductivity. The drying assumption (`[deposition] evaporation_pct`) is read
once when the run starts and used for every well, so editing it mid-run does not change later
wells. A resumed run keeps the value it started with and warns if the setting has changed since.
The deposit scale itself cannot change across a resume
([`--resume`](#rounds-boards-budget-resume)).

With a categorical `thickness_um`, `softae-campaign check` prices stock for the mix of thicknesses a
grid actually casts; under other optimizers it prices the most expensive level on every well and
says that this is an upper bound. A float range is priced at its midpoint, like any other float
parameter.

Refused when the file loads, so `check` catches it:

- the scale stated twice (`target_deposition_uL` beside `thickness_um`) or not at all;
- `thickness_basis` beside `target_deposition_uL`;
- `thickness_basis` alone with no `thickness_um` parameter;
- a `thickness_um` parameter beside a fixed scale, or on a ternary-preset or raw-volume campaign;
- a `thickness_um` parameter that is not positive, or not of type `categorical` or `float` (`int`
  is refused);
- `optimizer = "bayesian"` with a `thickness_um` parameter; use `grid` or `random`.

A thickness whose solved volume would overflow the well budget is refused for that well rather than
cast; levels that fit are not affected.

Do not use `softae-equilibration --electrode-t-cm` ([§17](#17-softae-equilibration)) or the
regime-B replay's `--thickness-um` ([§14](#regime-b-film-arc-route-eis-regime_b)) on a board cast at
several thicknesses: each applies one thickness to every channel it reads.

### `[measurement]`

```toml
[measurement]
modality = "eis"      # the only modality a campaign can run today
preset   = "Quick"    # an [eis_presets.*] section name
enabled  = true       # false = formulate and cast, but do not measure

[measurement.overrides]
n_points = 40         # modality settings layered over the preset
```

| Legacy spelling (deprecated) | Block spelling |
|---|---|
| `eis_preset = "Quick"` | `[measurement] preset` |
| `eis_overrides = { n_points = 40 }` | `[measurement.overrides]` |
| `measure_eis = false` | `[measurement] enabled = false` |

Legacy fields still load, raise a `DeprecationWarning` and fold into the block. Both spellings
together are allowed **only when they agree**; a disagreement is refused rather than resolved by
precedence, and `check` surfaces it before hardware moves. Naming an unbuilt modality refuses to
start, listing the registered ones, before an instrument connects or a run row is written. Resume
is unaffected: only `modality` is identity-bearing.

### `[[run_plan.phases]]`

Array order is execution order.

```toml
[[run_plan.phases]]
kind  = "formulate"
scope = "per_sample"
  [run_plan.phases.conditions]
  name            = "casting"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind        = "anneal"
scope       = "per_batch"
anneal_task = "anneal_85C_8h"    # the task sets the cure unless the phase overrides it
  [run_plan.phases.conditions]
  name            = "anneal"
  temp_setpoint_C = 25.0         # the RESTORE target after the hold, not the cure temperature
  rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind  = "equilibrate"
scope = "per_batch"
  [run_plan.phases.settle]
  round_period_s = 240.0
  min_hold_s     = 1500.0
  max_hold_s     = 14400.0
  [run_plan.phases.conditions]
  name            = "equilibrate"
  temp_setpoint_C = 25.0
  rh_setpoint_pct = 22.0

[[run_plan.phases]]
kind  = "measure"
scope = "per_batch"
  [run_plan.phases.measurement]
  preset = "Long"
```

| Key | Where | Required | Meaning |
|---|---|---|---|
| `kind` | every phase | yes | `formulate` · `anneal` · `equilibrate` · `measure` |
| `scope` | every phase | yes | `per_sample` (once per well) or `per_batch` (once for the round) |
| `anneal_task` | anneal | no | Task name from `data/tasks.toml`; this sets the cure |
| `hold_s` | anneal | no | Cure duration in seconds; omitted means the task's `hold_time_s` |
| `cure_temp_C` | anneal | no | Cure temperature in °C; omitted means the task's `target_temp_C` |
| `ramp_C_per_min` | anneal | no | Heating rate to the cure in °C/min; omitted means the task's `ramp_rate_C_per_min` |
| `[…conditions]` | any phase | no | Chamber setpoints established at the phase boundary |
| `[…settle]` | equilibrate | no | Settle loop timing; the three keys are required together |
| `[…measurement]` | measure only | no | A `[measurement]`-shaped block for a denser read |

- **`scope` is never inferred.** `per_sample` casts and anneals each well on its own; `per_batch`
  casts all of them and cures once. A batch instance is
  `formulate ×N → anneal (all) → equilibrate (all) → measure (all)`.
- **`conditions` drives only the axes you name.** An omitted axis is not driven — leaving out
  `rh_setpoint_pct` does not mean 0 %RH. Tolerances and approach timeouts default to the
  *ascending* allowance (1 800 s); set them explicitly wherever the approach is passive, since this
  stage has no active cooling. `check` reports that as an advisory, never a refusal.
- **A phase's temperature wait judges the setpoint the run commanded.** The band sits around the
  phase's `temp_setpoint_C`, not whatever the controller shows; a setpoint changed by hand during
  the wait does not move the band, and one `temp_wait_setpoint_changed` event is recorded. A
  heat-up that times out, or a cool-down still more than 5 °C above the target, is an ordinary
  `temp_wait_timeout`: no hold, and the campaign carries on with the stage still heading for the
  setpoint.
- **A cool-down that times out within 5 °C above its target is held there.** The run writes the
  setpoint to the temperature the stage reached (to 0.1 °C), records `temp_wait_cooldown_held`
  (nominal setpoint, held setpoint, reading, time waited), and goes on to settle and measure, so
  the stage stays at the held temperature instead of drifting on toward the nominal one. The hold
  is declined, leaving an ordinary timeout, if anything else wrote the setpoint during the wait: a
  safe park or a hand edit is never overwritten. Every conditions record stored while the held
  setpoint is in force carries a note naming the nominal setpoint, so off-nominal reads can be told
  apart; any later setpoint change ends it. The adopt command (`python -m
  softae.tools.campaign_adopt`) follows the same rule: it proceeds on a held cool-down and still
  parks on any other temperature timeout. Its `run`, and the hand-cast tool's `measure` and `read`
  (`python -m softae.tools.campaign_handcast`), ask the measurement temperature too
  ([above](#12-softae-campaign)), with `--measure-temp-c`, but before printing their plan and so
  before the head question; adopt and `read` default to the earlier run's pinned value.
- **An anneal that cannot reach its target parks; it does not start the hold off-target.** This is
  the anneal task's own approach, which never holds a cool-down as a phase's wait does. After any
  ramp the driver waits for the temperature to enter the tolerance band: **900 s when heating**, **10 800 s
  when the target is below the starting temperature** (the rig has no active cooling, so the two
  are deliberately different; the longer figure is the example budgets' cool-down and is
  unmeasured). On a timeout it raises a safety refusal before the hold, so off-target time is
  never counted as cure; the setpoint is still restored, and the run parks on the first attempt.
  The anneal task's parameters may set `approach_timeout_s` and `descent_timeout_s`. The compiled
  step's own ceiling is raised by the longer of the two so it cannot fire first and be retried.
  An abort during the approach is not a timeout and proceeds as before.
- **`conditions` on an ANNEAL phase is the rest state after the hold**, not the cure. The
  conditions setpoint is written first, the anneal ramps to the cure temperature, and on the way out
  it restores what conditions left. **Equal values are the trap**: `temp_setpoint_C = 85.0` beside
  `anneal_85C_8h` leaves the chamber at 85 °C after the cure, and a MEASURE phase with no
  conditions of its own then reads a hot board. Give the phase after an anneal its own
  `conditions`.
- **`settle` is all-or-nothing**; a partial block is refused rather than half-defaulted. How the
  phase decides a board, and the word it records for each well, is
  [below](#settle-verdicts-and-well-words).
- **`measurement` is legal only on a MEASURE phase**, and optional there. The production read after
  settling is authoritative because of its role; this block only makes it denser. `Long` is the
  intended production preset, with `[measurement] preset = "Quick"` for the settle rounds. The block
  is read only by that post-settle production read, so it takes effect only when the campaign settles
  (an `equilibrate` phase, as above, or `equilibration_method = "settle"`); without one it is
  ignored and every sweep uses `[measurement] preset`.

**Overriding the cure for one run.** `hold_s`, `cure_temp_C` and `ramp_C_per_min` replace the named
task's values for this spec only; the catalog is not changed. Each is refused when the file is
loaded, so `softae-campaign check` catches it before anything is cast, if it is:

- on a phase that is not an anneal;
- not a finite positive number (`0`, `nan` and `inf` are refused; omit the key to use the task's value);
- said twice (also set through `anneal_params`, which Python callers can still pass);
- for `cure_temp_C`, outside the rig's setpoint limits: the narrower of `[safety]`
  `temp_min_C`/`temp_max_C` and `[instruments.temp_controller]` `min_temp`/`max_temp`, or 5–200 °C
  when neither is set. The limits are read from config; no instrument is opened.

```toml
[[run_plan.phases]]
kind           = "anneal"
scope          = "per_batch"
anneal_task    = "anneal_110C_2h"   # catalog: 110 °C, 2 h, 4 °C/min
cure_temp_C    = 95.0               # this run cures at 95 °C
ramp_C_per_min = 2.0                # and heats at 2 °C/min; the 2 h hold is the task's
  [run_plan.phases.conditions]
  name            = "anneal"
  temp_setpoint_C = 25.0            # still the REST temperature after the hold, not the cure
```

The `conditions` temperature on an anneal phase stays the rest temperature, whatever the overrides
say. The phase label then reads `Anneal (anneal_110C_2h: 95°C @2°C/min) → rests at 25 °C`.

**Known limits.**

- The ramp time is not counted in the step's time limit or in the launch duration estimate. The
  time limit's fixed allowances absorb ordinary ramps (4 °C/min is covered), but a slow ramp
  combined with a large temperature change can exceed it.
- On resume, a changed override gives a warning that the run plan differs, not a refusal.
- An edit to a catalog task between launch and resume is not detected.

### Changing the cure

| To | Do this | Scope |
|---|---|---|
| Use another catalogued cure | Name a different `anneal_task` in the anneal phase | This spec |
| Change temperature, hold or ramp for one run | Set `cure_temp_C`, `hold_s` or `ramp_C_per_min` on the phase ([above](#run_planphases)) | This spec |
| Add a reusable cure | Add a `[tasks.<name>]` entry to `data/tasks.toml` (in Process Studio, Tab 13, or by hand) and name it | This machine: `data/` is not tracked |

The shipped default catalog (`src/softae/catalog_defaults/tasks.toml`, seeded by
`softae-catalog init`) holds one anneal task, `anneal_85C_8h`; any other cure you name must exist in
your own `data/tasks.toml`. The **Insert anneal** box and its T and Hold fields under Tab 5's Run
Sequence are a separate path: they set the cure for an HT run only and never touch a campaign spec.
A Live BO (Tab 10) **Run conditions** panel for setting the cure is *(coming soon)*; until then, set
it in the spec file.

### Settle verdicts and well words

An `equilibrate` phase measures every well each round and stops early only when the board is
settled; otherwise it runs to `max_hold_s` and records `ceiling` (or `not_evaluable` if no window
could ever be judged). On a campaign run, an adoption (`softae.tools.campaign_adopt`) and a
hand-cast read (`softae.tools.campaign_handcast`), the phase gives **every well its own word** and
records which wells decided the board. The settle inside `softae-equilibration` and
`softae-eis-validate` is unchanged.

**What decides the board is unchanged.** Under the default `criterion = "deviation"`, a well's
*deviation* is the largest distance of its σ from its own mean across the judged window (the last
few rounds), as a fraction of that mean. The board is settled when every deciding well is within the
tolerance (`settle_tol_rel`); the humidity check still applies after that. What changed is which
wells decide. A well that is not excluded is *judged*:

| Word | Meaning | Effect on the board (deviation) |
|---|---|---|
| `settled` | Judged; deviation within the tolerance | Decides, and certifies |
| `drifting` | Judged; over the tolerance and not erratic | **Blocks**, always |
| `erratic` | Judged; over the tolerance, swinging both up and down by more than it | Set aside within the allowance below; otherwise blocks |
| `reference` | A hand-cast reference well, removed from the settle on purpose | Excluded: neither blocks nor certifies |
| `above_ceiling` | The spectrum ran into the instrument ceiling (rule below) | Excluded |
| `absent` | No sweep ran for this well in a round of the window | Excluded |
| `fit_failed` | A sweep ran but gave no usable σ in a round of the window | Excluded |
| `railed_R1` | The fit came to rest on the model's R₁ floor rather than on the data | Excluded |
| `mixed_basis` | σ was computed on different bases within the window | Excluded |
| `zero_mean` | The window's mean σ was zero or not a number | Excluded |

An excluded well carries one word; where several apply, `reference` wins, then `above_ceiling`. A
failed fit now reads `fit_failed`, not `absent`, and a reference well reads `reference`; earlier
runs could record either as `absent`. If every well is excluded, the window cannot be judged and
the phase does not stop early.

**Above the ceiling.** A well is `above_ceiling` when, in any round of the window, at least 10 % of
its finite |Z| points lie above `[eis.instrument] z_max_ohm`, or its fit failed with any point
above. The 10 % share is fixed in the code, not a config key. If a spectrum cannot be read, or the
configured ceiling is not a positive number, the rule cannot fire for that round.

**Erratic or drifting.** A judged well over the tolerance is `erratic` only when, between
successive rounds, its σ both rose and fell by more than the tolerance (taken as a fraction of the
well's window mean). Anything else over the tolerance (a one-way move, a drop that levels off, a
reversal smaller than the tolerance) is `drifting`. Erratic wells are set aside, and the board
decided on the rest, only if no well is `drifting`, the erratic wells number no more than one per
four judged wells (rounded down, at least one), and at least two wells are left deciding.
Otherwise nothing is set aside and the window is not settled. Both limits are code constants.

**Caution.** A well that is both drifting and scattering by more than the tolerance can read as
`erratic` and be set aside. The verdict record gives every judged well's own deviation, so read
those values before relying on a board settled with a set-aside.

**Where to see it.** Excluded and set-aside wells still get their production read.

| Record | Carries |
|---|---|
| `settle_verdict` event; `settle.json` in the run directory (a list, one entry per settle phase) | `settle_outcome` (the board), `participating`, `excluded` (well → word), `max_deviation_rel` (worst over the deciding wells), `deviation_by_channel` (each well's `word` and `deviation_rel`), `set_aside`; under `rate` or `both`, `by_channel` (the rate words); on a hand-cast read with reference wells, `settle_excluded_references` |
| Each production row in the DataStore | `certification` (the board's word) and `well_verdict` (this well's own word) |
| Run summary | A note per excluded or set-aside well, `Well <n> excluded from settle (<word>)`, naming the read's certification if it has one; a set-aside well shows as `erratic`. The CSV's `settle_excluded` column carries the same word |

**Under `criterion = "both"`** the deviation still decides, but the stored `well_verdict` is the
rate criterion's word (`rate_moving` and the like) wherever the rate criterion reached a verdict in
the phase's last round. Its window is longer, so a phase that settles sooner has none, and the
deviation word is stored instead. When the rate word is stored, the deviation words appear only in
`deviation_by_channel` and, for excluded or set-aside wells, in the run summary. Under `rate`, the
`reference` and `above_ceiling` exclusions still apply, but there is no erratic set-aside. A well
has no `well_verdict` if the phase ended before any window was judged.

### Objective and engine

`[eis] objective` and `[eis] engine` are different keys: the first chooses which metric, the second
which physics computes it. With `objective = "auto"` (the default) the metric resolves from what
the campaign can measure, and the direction follows the metric:

| Campaign mode | Twin predicts thickness? | Metric | Direction |
|---|---|---|---|
| composition — carries a formulation | yes | σ | maximise |
| volume — raw `vol_params` | no (no stock identity ⇒ no elution ⇒ no dry thickness) | mean \|Z\| | minimise |

Neither is a fallback for the other. An explicit `maximize`/`minimize` on `CampaignSpec.objective`
is honoured only when it agrees with the resolved metric and refused when it does not. The
conductivity the GUI shows and the conductivity the objective optimises are the same number,
produced by the engine named in `[eis] engine`; no surface names its own engine.

### Rounds, boards, budget, resume

A round is sized before anything is suggested, to the smallest of the requested batch size, the
electrodes still free on the plate, and the unspent budget.

- A full board is exchanged **before** the round, so no round is split across a plate swap.
- The final round narrows to the budget: budget 5 with q=4 spends exactly 5 electrodes
  (`replicates = 1`; see below for what `budget` counts when it is not).
- A campaign, including one started from the GUI (it runs as a separate `softae-campaign`
  process), has nobody to answer a board exchange: when it fills its board the exchange is
  cancelled, stopping the run while keeping everything already measured, rather than assuming a
  fresh plate.
- Drop-cast wells are single-use, so occupancy is persisted per `(board_id, electrode)` and
  survives a restart. Starting into recorded occupancy resumes past the wells already cast; when
  every well is cast the campaign moves to the next board number itself and raises a warning that
  the board has no name ([§13](#bare-board-baseline-softae-board)). Wells can also be set by hand
  between runs, from Tab 1 ([§4](#4-tab-reference)).
- `--resume` is off by default. The checkpoint is fingerprinted against the spec; a changed
  parameter space, objective or optimizer setting is refused rather than continued into. So is a
  changed deposit scale (`thickness_um`, `thickness_basis` or `target_deposition_uL`), and the
  message says what the scale was and what it is now. A checkpoint written before the scale joined
  the fingerprint still resumes, with one warning that its deposit scale could not be verified.
  `[deposition] evaporation_pct` does not block a resume; it is pinned at launch
  ([*The deposit scale*](#spec-file)).
- Every proposal is checked against the deposition twin before anything is cast — a draw that
  would overflow the well is redrawn, never cast. Random draws are filtered the same way as
  Bayesian ones. After 200 refused redraws the optimizer stops suggesting and logs
  `search_space_infeasible` — a space the filter rejected is reported as that, not as a search
  that finished.

**Replicated casts.** `replicates = k` (default 1) casts each suggestion on `k` wells, and the
optimizer is told once per **well** — k observations at the same point, which is the whole purpose
and is never de-duplicated. `budget` then counts **distinct compositions**, so the loop ceiling is
`budget × replicates` wells: `budget = 4, replicates = 2` searches four points and consumes eight.
Replication is a batch-shape transform, so it requires `batch = true`; `replicates > 1` beside
`batch = false` is refused rather than silently ignored.

`replicate_layout` decides where a composition's wells land within the round. `"adjacent"` (the
default) puts a pair on neighbouring channels; `"interleaved"` separates them — 4 compositions × 2
across 8 channels gives 1 & 5, 2 & 6, 3 & 7, 4 & 8 — so a pair does not share a board
neighbourhood. Both fields enter the resume fingerprint **only when set**, so a checkpoint written
before they existed still resumes; once set, a run cannot be resumed under a different replicate
count or layout, because the layout decides which physical well holds which composition.

**The projection counts rounds, not wells.** Time-to-budget, stock draw and runway in `check` and
in the Final-Check digest are all per **round** — one full-channel cast — since that is the unit a
projected trial prices. On a batched campaign a round is `len(channels)` wells, so reading those
figures as per-well overstates the run by that factor.

### Run summary

When a campaign run or an adoption finishes (any status, including an error), the run directory gains
two files beside the raw data: `run_summary.md`, a per-well conductivity table with notes and
sources, and `run_summary.csv`, the same wells at full precision with the per-well details. Nothing
in the DataStore is written or changed.

| Column | Meaning |
|---|---|
| Well | The channel the well was cast on. A pointwise trial shows as `trial <n>` |
| Composition columns | One per composition axis, headed with the chemical's label (see Catalogs in section 11); a pinned axis is named in the notes instead |
| Conductivity (S/cm) | `4.95 ×10⁻⁶` for a value (3 figures); `≤ 8.1 ×10⁻⁶` or `≥ 3.0 ×10⁻⁶` for a bound (2 figures); `—` when nothing was measured |
| Kind | `Value`, `Upper bound`, `Lower bound`, or `Not measured` |
| Above instrument ceiling? | `No`, or `Yes (k of n points)`: how many stored points have \|Z\| above the instrument ceiling (`[eis.instrument] z_max_ohm`) recorded in **that run's** `config_snapshot.toml`, never today's config. `Unknown` means the spectrum or the threshold could not be read; it never means `No` |

A line under the table gives the stage temperature and humidity at the reads (range, with setpoints),
taken from the per-well conditions rows. The summary reports what the run stored; it never re-fits a
spectrum.

**Never overwritten.** If either file already exists, the pair is refused and neither is written; a
leftover `.tmp` from an interrupted write is named and left in place. To regenerate, remove the old
pair by hand first.

**Regenerating from the command line** (also covers a run that was interrupted):

```bash
softae-run-summary <run_id> --project <dir> [--out DIR | --stdout]
```

`--out` writes into another directory; `--stdout` prints without writing (the only way to preview a run
that is still running). The store is opened read-only. Run `pip install -e .` once so the console
script exists; `python -m softae.tools.run_summary` works without it.

| Exit | Meaning |
|---|---|
| 0 | Written (paths printed) or printed |
| 1 | A stored record could not be read; the message names the row or file |
| 2 | Usage: unknown `run_id`, or no `--project` |
| 3 | Refused, with the reason on the line (see below) |

**Refused runs.** Not a campaign or adoption run; objective is not conductivity; the run predates
per-well observation records (2026-10-02), so no summary is possible or back-filled; no wells were cast;
still running (CLI, without `--stdout`); or the pair already exists. The finish hook applies the same
rules and logs the reason instead of failing the run. Runs scored on a non-conductivity metric are not
covered.

### `SOFTAE_SEED_DATASET`

Points at a historical aggregated-conductivity **file** (not a directory), used as a stand-in
oracle so a BO run can be exercised off the rig.

```bash
export SOFTAE_SEED_DATASET=/path/to/aggregated_conductivity.txt
python examples/bo_campaign_demo.py          # or pass the path as argv[1]
```

`examples/bo_campaign_demo.py` prints what to set and exits 1 when it is unset or missing (an
explicit `argv[1]` wins over the variable); the seeded tests in `tests/campaign_helpers.py` skip.
Neither invents data — the dataset is a lab record and is not in the repository.

---

## 13. `softae-commission`

Commissioning measures the **fixture** rather than a sample: what the leads and multiplexer
contribute, and what the instrument can resolve. Fixture drift is minimal, so a calibration is a
durable asset reused across campaigns.

```bash
softae-commission status
softae-commission run blank_short --channels 1-32 --fixture mux16 --electrode-mode two --yes
softae-commission derive --fixture mux16
softae-commission history --fixture mux16
```

`run` acquires and tags; `derive` reads the tagged spectra back from the database. Each `derive`
produces the best calibration the artifacts so far support. `derive` (and `status`'s invalid-row list) reads only the five commissioning roles in the Artifact table below; `drift_repeat` and quarantined `reference_r_misplaced_lead` rows are never read, listed or declared.

| Subcommand | Flags |
|---|---|
| `status` | `--fixture`, `--project` |
| `run` | role positional, `--channels`, `--fixture`, `--project`, `--nominal`, `--nominal-uncertainty-pct PCT`, `--electrode-mode {two,three}`, `--re-connection {…}` (default: the jumper answer), `--preset NAME` (default `Extended`; unknown names refused), `--yes`/`-y`, `--mock` |
| `import` | role positional, `--file` (req), `--electrode-mode` (req), `--channel`, `--nominal`, `--nominal-uncertainty-pct PCT`, `--re-connection {unverified,tied_to_ce,bridged_by_sample,open_by_geometry,connected}`, `--fixture`, `--project` |
| `derive` | `--channels`, `--representative N`, `--declare-electrode-mode`, `--declare-ids`, `--nominal-load`, `--nominal-cap`, `--nominal-r`, `--fixture`, `--project` |
| `history` | `--fixture`, `--project` |
| `invalidate` | `--ids "4583,3487-3488"` (req), `--reason TEXT` or `--undo` (one required), `--project` |
| `declare-re-connection` | `--ids "4600-4631"` (req), `--re-connection {tied_to_ce,…}` (req; not `unverified`), `--reason TEXT` (req), `--project` |

`--channels`, `--ids` and `--declare-ids` take the list grammar in
[§5](#channel-and-id-lists); a bad list is refused before anything is measured or written. An
empty `--declare-ids`, `--channels` or `--project` is refused too
([§5](#empty-values-and-the-project-directory)); leave the option out to get its default.

`invalidate` marks commissioning rows that were recorded with the part not in circuit (a "short"
that is really an open), so `derive` skips them and prints their ids; `status` lists them per role
and `--undo` restores them. It changes nothing else about the row, refuses `sample` and
`drift_repeat` ids, and writes nothing if any id in the call is refused.

`declare-re-connection` corrects `re_connection` on stored open blanks whose jumper was fitted but
recorded `unverified` (opens taken by `run` before 2026-12-02). It first prints the store it acts
on (`store: <project dir>`; without `--project` that is the `[data] project_dir` default). It
changes only valid `blank_open` rows still `unverified`, writes nothing if any id fails that, prints
each row's transition, and re-derives nothing. The reason is recorded as a `commissioning` run whose annotation names the ids,
the states and the reason. There is no `--undo`.

`--fixture` and `--project` must match across `run`, `import` and `derive`, or `derive` looks for
spectra where none were written. On `run`, `--yes` skips the hardware-in-place prompt and `--mock`
measures a simulated fixture. `run` writes its own sweep scripts from `--preset` for every requested
channel (overwriting `%TEMP%\softae_ch{N}.mscr`), prints the sweep, and records the preset on the run.
`run --re-connection` records what closed the RE loop. Left out, it records what the jumper answer
implies (`tied_to_ce`, from `--electrode-mode two` or the prompt) and prints the recorded state, e.g.
`RE connection:  tied_to_ce (from the jumper prompt)`. A contrary value on `blank_open` is warned
before the hardware prompt and recorded as typed.

**A busy rig.** `run` checks the rig lock before it asks any question, checks again after the
interlock, and claims the rig before it writes the sweep scripts, opens the store or connects. If
another process holds the rig it prints who (PID, what it is running, since when) and what to do,
and exits with code **4** having written and measured nothing. `--mock` takes no claim and is never
refused for a busy rig.

| `run` exit | Meaning |
|---|---|
| 0 | Done; the run is recorded |
| 1 | Refused or failed: a refused `--channels` list, a missing `--nominal`, a refused `--nominal-uncertainty-pct`, an unknown preset, an unrecordable electrode mode, instruments that would not open, or an interrupted sweep (its partial spectra are recorded) |
| 2 | Declined at a prompt, rig not armed, or a rejected command line; nothing measured |
| 4 | Another process holds the rig; nothing written or measured |

**From the GUI.** Tab 1's **Calibration & Bench Sequences…** runs the same `run` command as a
detached child that survives closing the app. Before any commissioning run it asks two required
questions: the jumper question (`--electrode-mode`) and what closes the RE loop
(`--re-connection`). Nothing is pre-selected and confirm stays disabled until both are answered;
Cancel releases and launches nothing. `three` is refused in the dialog, since every commissioning
role is two-terminal. An open blank declared anything but `tied_to_ce` gets the R19 warning there
(warn only: Yes launches with that answer recorded, Cancel goes back). A rig held by another
process is refused before the questions and again after them. For 30 s after the spawn the dialog
watches the child, and an exit inside that window is reported with its exit code, elapsed time and
log path (`<project>/logs/`). The child inherits the GUI's environment, so a GUI-launched run still
needs `SOFTAE_ALLOW_HARDWARE=1` set in the shell the GUI was started from; without it the child
exits with code 2, which the dialog labels as returned before any channel is measured (declined,
rig not armed, or a rejected command line), and the log names the interlock. A child that exits
with code 4 is labelled as refused because another process holds the rig, with nothing written or
measured.

| Artifact | Install | Gives you |
|---|---|---|
| `blank_short` | Jumpered channel (CE–WE shorted) | `R_fixture`, `L_lead` → unlocks series correction |
| `blank_load` | Precision resistor, `--nominal <ohms>` | End-to-end correction error |
| `reference_cap` | Low-loss C0G/NP0, `--nominal <farads>` | Cross-check of the phase floor (flags a disagreement, never sets it) |
| `reference_r` | Reference resistor, ≥1 per decade | True \|Z\| window, and the per-\|Z\| phase floor → qualified upper bounds |
| `blank_open` | Bare, uncast board | Whether OSL correction is legitimate at all |

The phase floor at a spectrum's |Z| is the larger phase figure of the nearest `reference_r` rows
below and above it. Reference reads of one nominal value (within 3 % in |Z|) act as one row carrying
the largest phase figure among them; a running GUI picks this rule up on restart. Each row carries
two phase figures, the raw one and one with the board's stray removed, and
`[eis] phase_floor_statistic` chooses which one analysis reads; it ships `"raw"`
([below](#the-phase-floor-raw-and-stray-corrected)).

A short blank reading outside **6–9 Ω** (the seated-jumper band measured on mux16) is warned about,
never refused: `run blank_short` names each short it just recorded that falls outside the band, or
that `derive` will refuse, and `derive` names each applied short outside it and leaves the derived
constants unchanged. High usually means contact resistance at the jumper: re-seat it and re-run
`blank_short`, since the newer short on a channel replaces the older one (or `invalidate` the row).

An open blank is judged only on its points at or above 100 Hz, the band its stray capacitance is read from, so a correct open that goes over range at the bottom of a long preset (Extended, Longest) is still usable, while one over range inside that band, or one with fewer than two points in it, is refused.

`status` names the next artifact; `derive` reports which single artifact would unblock each
remaining capability.

**Two-electrode mode is mandatory for every reference.** Tie RE to CE at the connector before
measuring any two-terminal reference — short, load resistor, capacitor or bare board — because a
two-terminal load gives the reference stripe no ionic path and RE then floats onto a capacitive
divider whose ratio is not reproducible even at fixed load. A value taken any other way is refused
at derive time. `derive --declare-electrode-mode` persists a mode and touches only rows recorded as
`unknown`; a spectrum explicitly recorded as three-electrode stays refused.

**`--re-connection`** says what physically closed the potentiostat's control loop, which is a
different question from how the cell was sensed.

| Value | Means | Loop closed? |
|---|---|---|
| `unverified` | Nobody recorded it (default for `import`) | unknown |
| `tied_to_ce` | RE jumpered to CE at the connector | yes |
| `bridged_by_sample` | The cast film spans RE to the electrodes | yes |
| `open_by_geometry` | Nothing spans the gap to the RE stripe | no |
| `connected` | The wire is on; says nothing about what spans the gap | yes |

Use `tied_to_ce` for any two-terminal reference and for open blanks: it closes the loop while
making RE read the counter electrode, so the measurement is two-electrode by construction and its
configuration factor is 1, not 2. Recording it as `connected` or `bridged_by_sample` earns the
spectrum a K = 2 it has not established — a clean 2× error with a perfect-looking fit.
Campaign launches store the same values, `tied_to_ce` or `bridged_by_sample`, from their own jumper
question ([§12](#12-softae-campaign)).

**R19 warns, never refuses.** `derive` and `status` name each open blank in use (the newest valid
one per channel) that is not recorded `tied_to_ce`; the derived constants do not change. Opens from
`run` before 2026-12-02 were stored `unverified` beside `electrode_mode = two`, so for those the
warning most likely means unrecorded, not unjumpered.

```bash
softae-commission import blank_short --file ch1_short.csv \
    --electrode-mode two --re-connection tied_to_ce --channel 1 --fixture mux16
```

`import` saves its own copy of the file under the project's `eis/` folder, named by the run id, and the row records that copy, so moving or deleting the source afterwards loses nothing and a second import of the same role and channel does not overwrite the first.

**`import` copies; it does not re-tag.** It starts a new `import_<role>` run and records a **new
row with its own number**. The read you imported stays as it was: a manual-tab read remains a
`sample` row. The number `import` prints (and the one `derive` and the marking check name) is
therefore not the number of the read you chose: on 2026-12-08, reference row 4684 is the copy of
manual read 4680. Quote the import's number when reporting a reference read.

**`--nominal`** is always in **base SI units** with no suffix: `470e-12` for 470 pF, `1e-9` for
1 nF, `1e6` for 1 MΩ. Supply it for any marked part; it is recorded with the measurement and is not
recoverable later. A mis-keyed exponent shows up in the marking check below, as a bad part would.
Same rule for `--nominal-cap` / `--nominal-load` / `--nominal-r`.

**`--nominal-uncertainty-pct PCT`** (on `run` and `import`) records how far the entered value may
be off, as a ± in percent: the part's marked tolerance, or the meter's accuracy when you entered a
meter reading as `--nominal`. It is stored on the row beside the value. Leave it out when you do not
know it: the row then records *unknown*, never zero. It changes no derived number; only the marking
check reads it. It is refused (exit 1, one line, before any store, prompt or instrument opens) when
the role takes no reference value (`blank_short`, `blank_open`), or when the value is not a finite
number above 0 and below 100 (`0`, negatives, `100` and up, `nan`, `inf`). It also needs
`--nominal`, but a reference role with no `--nominal` is already refused for that. `run` prints
`reference value: 4.7e+07 ohms ±1 % (entered)` under the RE connection line, or `…, uncertainty
unknown (not entered)`; `import` adds the same text to its success line. The GUI's Calibration
launcher has no field for it, so a launcher run records unknown.

**The marking check.** After a successful derive, and before the calibration summary, `derive`
prints one line per `blank_load`, `reference_r` and `reference_cap` read: what the part measured
against what was entered. It is a **report**: it runs before the asset is saved, changes no number
in it, and a failure in it prints one line and never stops the derive. Illustrative lines:

```
Marking check (measured vs entered reference value; informational — derives nothing):
  reference_r #1234 ch3: 4.69e+07 ohms parallel (21 of 53 points, 1.35-310 Hz, scatter 1.0 %, about 43 current steps assuming 10 mV) vs 4.7e+07 entered, -0.21 % — inside the entered ±1 %; series median 1.2e+07 ohms (stray-shunted)
  reference_r #1235 ch3: 3.37e+08 ohms parallel (18 of 53 points, 1.35-50 Hz, scatter 0.4 %, about 6 current steps assuming 10 mV) vs 3e+08 entered, +12.33 % — not judged to ±1 %: the reading rests on about 6 current steps, about 17 % each; series median 4.1e+06 ohms (stray-shunted)
```

*What "measured" is.* For a resistor (`reference_r`, `blank_load`) it is the **parallel
resistance**, `1 / median(Re(1/Z))` over the points within 45° of resistive: the part with the
board's stray capacitance taken off. It is **not** the median of Re Z that derive uses for its own
numbers. Above about 100 kΩ the board's 10–25 pF stray shunts the part and pulls that median far
low, so every high-value resistor would read OUTSIDE for a reason unrelated to its marking. When the
two differ by more than 2 % the line adds `; series median … (stray-shunted)`. For a capacitor it is
the stray-corrected capacitance when the channel has an open blank, and the raw one otherwise (the
line says which).

*Outcomes.* A line ends in one of three ways: **inside** the entered ±, **OUTSIDE** it (the part,
its contact or the entry is off by more than you said it could be), or **not judged**:

| Line ends | Why |
|---|---|
| `inside the entered ±U %` | \|measured − entered\| ≤ U |
| `OUTSIDE the entered ±U %; the reference value does not explain it` | Off by more than U |
| `reference uncertainty unknown (…)` | No ± to judge against: not entered, value overridden by `--nominal-r` / `--nominal-load` / `--nominal-cap`, or a role fallback value borrowed from another row |
| `not judged: the points disagree (scatter S, limit 10 %); check contact and re-read` | Scatter guard: the points' scatter is over 10 %, so their median can land anywhere (a no-contact 47 MΩ read landed 1.9 % from its marking) |
| `not judged to ±U %: the reading rests on about N current steps, about P % each` | The reading cannot resolve U (current step, below) |
| `no parallel value (n of N points near-resistive) — not judged; …` | Fewer than 3 points within 45° of resistive |
| `no entered value — nothing to compare` | No `--nominal` and no fallback |
| `not judged — refused by derive (electrode mode '…')` | derive did not use the row |

*The current step.* At 10 mV the potentiostat reports current in whole steps of about **4.94 pA**
(measured on this rig, ch3, 2026-12-08). Every resistance it can report at 10 mV is therefore about
**2023 MΩ divided by a whole number**, and a high-value part rests on few steps:

| Part | Steps at 10 mV | One step is about |
|---|---|---|
| 22 MΩ | 92 | 1.1 % |
| 47 MΩ | 43 | 2.3 % |
| 94 MΩ | 22 | 4.6 % |
| 300 MΩ | 6–7 (reads landed on 337 and 289 MΩ) | 15–17 % |
| 1 GΩ | 2 | unreadable: open circuit and 1 GΩ both read about ±2 GΩ, one step |

Below 50 steps the line says how many. With a ± entered, the reading's resolution is one full step
when every point sits on the same step (scatter under a quarter step), or one step over √(points
used) when the points spread across steps; if that is coarser than the ±, the line is **not
judged** rather than inside or OUTSIDE. A 300 MΩ part entered at ±1 % is never judged at 10 mV. The
check reads the row's recorded excitation; a row without one (imported rows carry none) is assumed
to be at 10 mV, and the line says `assuming 10 mV`.

**High-value reads.** Every read of a high-value part is two-electrode with RE tied to CE, manual
reads you mean to import included (`--electrode-mode two --re-connection tied_to_ce` on the
import). Do not commission a 1 GΩ part: it is unreadable at 10 mV. Stay at 10 mV for now: the one
50 mV read on 2026-12-08 failed, cause not yet found.

**Deriving from a partial channel set.**

```bash
softae-commission derive --fixture mux16 \
    --channels 1-32 \        # the FULL channel set the calibration must cover
    --representative 3 \     # the MEASURED channel whose constants the rest inherit
    --nominal-load 1e6
```

`--representative N` names one measured channel whose `R_short`, `L_lead` and `C_stray` the
unmeasured channels inherit; pick an unremarkable one, since an outlier exports its defect to every
inheritor. `--channels` is the full covered set, not the measured set — without it there is no set
to inherit into. Inheritance is recorded: inheriting channels are marked `channels_assumed`, later
corrections carry `inherited = True`, and each logs `eis_calibration_channel_assumed` with the
measured channel-to-channel spread. Skip both flags and a channel with no constant of its own gets
**no correction**; `derive` declines it and names this pair as the remedy.

| Destination | Contents |
|---|---|
| `measurements` table, `role != 'sample'` | Raw spectra, queryable like any other |
| `calibration/eis/<fixture_id>.toml` | Derived constants — **commit this file** |
| `eis_calibrations` table | Append-only history; successive sets are a drift measurement |

Staleness is by **hardware identity, not clock**: a `hardware_hash` over the board, channel-routing
and instrument-envelope config. A mismatch means the constants are dropped, not applied. There is
no expiry. `[eis.instrument] z_max_ohm` is part of that fingerprint: it is set to
316990645.7663885 Ω (3.17e8, the |Z| of the 300 MΩ reference row) and moves only together with a
derive, since editing it alone makes the calibration stale.

### The phase floor: raw and stray-corrected

*Added 2026-12-08.*

A reference resistor on this fixture is not a pure resistance: the board's **stray capacitance**
(the unintended capacitance of the traces and leads, 12–80 pF across the current reference reads)
sits in parallel with it. The raw phase figure keeps points up to where that stray turns the phase
by about 45°, so it counts the part's own, known phase as instrument error: on the current file, where
the correction applies (100 kΩ and up) the raw figure is 2.6–10× the corrected one. `derive` therefore stores two figures for every phase row, side by side in the
calibration file: the raw one (`eps_deg`, unchanged in meaning, so older readers see the same
numbers) and a stray-corrected one (`eps_corrected_deg`, with `correction_status`, `c_parallel_F`,
`current_steps` and `n_points` beside it).

**How the corrected figure is made.**

- *Resistor rows.* For each read, the part's resistance and a parallel stray capacitance are fitted
  from the impedance **magnitude** alone, so the fit cannot absorb the instrument's own phase error.
  The phase that resistor-plus-stray model predicts is subtracted from each measured phase, and the
  same point selection and median as the raw figure are applied to what remains. The fitted
  capacitance is varied by its own scatter and the largest result kept, so the figure errs high.
  The corrected figure never exceeds the raw one.
- *Capacitor rows* get a series correction only: the channel's short-blank resistance and lead
  inductance from the same derive are removed, nothing else. Each capacitor bin also records its
  current-step count (whole steps of about 4.94 pA, [above](#13-softae-commission)) and its number
  of points. Capacitor rows still never set the floor; they only cross-check it. Removing the
  stray's own loss from capacitor rows has been examined as a preview only and is never stored or
  used.
- *Film spectra* are never stray-corrected. The stray is documented here as a property of the
  fixture; it is not subtracted from any film's spectrum.

| `correction_status` | Meaning |
|---|---|
| `corrected` | Resistor row: the stray was fitted and removed |
| `not_applied:window<3` | Fewer than 3 points where the stray shows (every part of 10 kΩ and below, and one 100 kΩ read); the raw figure is kept |
| `not_applied:worse_than_raw` | The model made the row worse, so it does not fit this read; the raw figure is kept |
| `not_applied:G<=0`, `not_applied:no_raw` | No resistance could be read, or the raw row is empty; the raw figure is kept |
| `series_corrected` | Capacitor bin: the short blank's series pair was removed |
| `not_applied:no_short` | Capacitor bin on a channel with no short blank in the derive; the raw figure is kept |

**Choosing which figure analysis uses.** `[eis] phase_floor_statistic` in `softae_config.toml`:

| Value | Analysis reads |
|---|---|
| `"raw"` (**shipped**; also the default when the line is absent) | The raw figures. Behaviour is exactly as before the corrected column existed |
| `"stray_corrected"` | The corrected figures, for the floor that decides value versus bound, the ceiling and the headline. In the capacitor cross-check, a capacitor bin under **100 current steps or 5 points** is **unresolved** and takes no part (at 100 steps one step is already 0.57° of phase, coarser than the 0.06° budget). Where no resolved capacitor bin covers a \|Z\|, the cross-check reads unresolved rather than agree or flagged |

- **No re-derive needed.** The key is not part of the hardware fingerprint, so switching it does
  not make the calibration stale. A running GUI does not reliably see an edit to the file: restart
  it after editing the key.
- **Older calibration files.** One derived before 2026-12-08 has no corrected column;
  `"stray_corrected"` then uses the raw figures, logs `phase_floor_statistic_unavailable`, and
  records raw as the statistic used.
- **Any other value is refused** when the config loads, with one line and exit code 2, at GUI start
  and in `softae-commission`, `softae-campaign`, `softae-board`, `softae-eis-validate`,
  `softae-equilibration`, `softae-shadow` and `py -m softae.core.final_check`. For a value `x`:

  ```
  softae: configuration refused: [eis] phase_floor_statistic = 'x' is not one of 'raw' or 'stray_corrected' (in …\softae_config.toml). Correct it, or delete the line for the default 'raw'.
  ```
- **Not yet reached by the setting:** the campaign measurability preflight reads the raw figures
  under either value. Fit rows record the statistic in force in `phase_floor_statistic`
  ([§14](#which-floor-decided-the-label)); it is empty on rows written before 2026-12-09, on the
  legacy engine, and where no report was saved with the fit.

**The shipped setting stays `raw`.** A replay of the stored spectra under both settings
(2026-12-08/09) showed that `stray_corrected` turns many σ bounds into values, and that some of
those values are not supported by their spectra. Keep `raw` unless told otherwise.

**Resistor rows on the mux16 asset re-derived 2026-12-08:**

| Row | \|Z\| | Raw ε | Corrected ε | Fitted stray | Current steps |
|---|---|---|---|---|---|
| 4291, 4292, 3898 | 110 Ω, 996 Ω, 9.92 kΩ | 0.269°, 0.174°, 0.211° | unchanged (`window<3`) | — | ≥ 2e5 |
| 4293 | 99.4 kΩ | 0.564° | 0.165° | 50.3 pF | 2.0e4 |
| 4593 | 99.5 kΩ | 0.677° | 0.102° | 27.7 pF | 2.0e4 |
| 4599 | 99.6 kΩ | 0.167° | unchanged (`window<3`) | — | 2.0e4 |
| 4595 | 99.6 kΩ | 0.388° | 0.081° | 24.6 pF | 2.0e4 |
| 3896 | 217 kΩ | 0.602° | 0.234° | 74.7 pF | 9.3e3 |
| 3897 | 9.75 MΩ | 3.800° | 0.452° | 80.2 pF | 207 |
| 4670 | 22.0 MΩ | 2.983° | 0.515° | 12.0 pF | 91 |
| 4673 | 47.0 MΩ | 2.490° | 0.627° | 12.5 pF | 43 |
| 4685 | 91.2 MΩ | 10.481° | 1.050° | 12.6 pF | 22 |
| 4684 | 317 MΩ | 19.604° | 5.048° | 13.7 pF | 6 (12 points) |

The 317 MΩ row is kept although one current step there is worth about 9.4° of phase: a floor must
not be understated, so a coarse row stays and is marked by its step count. The floor these rows give
at each film |Z| is in [§14](#reading-a-sigma-upper-bound).

**What `derive` prints.** Two blocks follow the marking check, before the calibration is saved.
Both are informational: they change no stored number, flag or verdict, and print under either
setting. The first lists every phase row, raw against corrected, then names the capacitor bins under
the 100-step or 5-point threshold (excerpt):

```
Phase floor rows, raw -> stray-corrected (spec §3; informational — eps_deg stays raw):
  class         |Z| ohm  raw deg corr deg    C pF     steps  pts  status                 read
  resistive   1.096e+02    0.269    0.269     n/a  1.85e+07   27  not_applied:window<3   #4291
  capacitive  3.540e+06    0.475    0.475     n/a       572    9  series_corrected       #4634
  resistive   9.754e+06    3.800    0.452   80.21       207   21  corrected              #3897
  resistive   3.170e+08   19.604    5.048   13.67      6.03   12  corrected              #4684
```

The second compares each capacitor read on its own with the resistor floor, at half-decade probe
impedances from 1e4 to 3e8 Ω, under both settings, then gives the pooled result and, on the
`as used` line, what analysis sees under the configured setting (excerpt, one probe):

```
    read          cap raw  cap ser   raw: gap state bin                          stray_corrected: gap state bin
  probe 1e+06 ohm — resistive floor: raw 3.800, stray_corrected 0.452 deg
    #3492 ch25      1.710    1.710    -2.089 agree      @2.1e+06 953st/5pt        +1.258 flagged    @2.1e+06 953st/5pt
    #4634 ch27      0.475    0.475    -3.325 agree      @3.5e+06 572st/9pt        +0.023 agree      @3.5e+06 572st/9pt
    POOLED          1.710    1.710    -2.089 agree      @2.1e+06 953st/5pt        +1.258 flagged    @2.1e+06 953st/5pt
    as used (raw): provisional=False, gap -2.089, cap 1.710; state ok
```

The gap is the capacitor figure minus the resistor floor; `flagged` means it exceeds 0.06°. Here the
December ch27 read agrees with the corrected floor to 0.02°, while the August ch25 reads (taken on a
setup with more lead capacitance) would flag it. From 3e7 Ω up, a read covered only by bins under
the threshold prints `unresolved` in the stray-corrected column, and from 1e8 Ω up so does the
pooled result. The report exists so you can see what each capacitor read contributes before
deciding anything; it retires, invalidates or reweights no read, and retiring one is the operator's
decision.

### Bare-board baseline (`softae-board`)

A per-board record of the **empty** wells of one physical plate, taken before it is cast, and
compared with the fixture's own per-channel stray. It is a reference for that plate, not a fixture
calibration: `derive` never reads it (`board_open` is not a commissioning role), and it never
feeds `C_cell`, the regime classifier or σ. **Report only; nothing is gated.**

```bash
python -m softae.tools.board_baseline register --board B7 --note "batch 3"
python -m softae.tools.board_baseline run --board B7 --channels 1-32
python -m softae.tools.board_baseline report --board B7
```

It runs as `python -m softae.tools.board_baseline` until the package is reinstalled
(`pip install -e .`), then as `softae-board`.

| Subcommand | Flags | Does |
|---|---|---|
| `register` | `--board` (req), `--pcb` (default `default_pcb`; must be a `[pcb.*]` type), `--note` | Registers a plate's label. A separate step, so a typo cannot mint a board |
| `list` | — | Every board, in service or retired, with its baseline count and date |
| `run` | `--board` (req), `--channels` (default `1-32`; grammar in [§5](#channel-and-id-lists)), `--fixture`, `--preset` (default `Quick`), `--electrode-mode two`, `--yes`/`-y`, `--mock` | Sweeps the bare board and records one baseline row per channel |
| `report` | `--board` (req), `--history` | The pre-cast report; `--history` also lists superseded rows |
| `adopt` | `--board`, `--run`, `--reason` (all req), `--fixture` | Records an existing finished open-blank run as this board's baseline |
| `retire` | `--board` (req), `--reason` | Takes a plate out of service; its baselines are kept |
| `assign` | `--board` (req), `--board-id` (req) | Names a board number the project has already reached, without moving the board counter. The label must be registered, in service and not already naming another board |

Every subcommand also takes `--project` (an empty value is refused, [§5](#empty-values-and-the-project-directory))
and prints `store: <project dir>` first. Labels are free
text, the label written on the plate, stored as typed and unique ignoring case (`B7` and `b7` are
one board). `run` and `adopt` refuse an unregistered or retired board.

**`run`** follows `softae-commission run`'s prompt rules: it needs the RE–CE jumper (the jumper
question, or `--electrode-mode two`, which `--yes` requires) and the hardware interlock
(`SOFTAE_ALLOW_HARDWARE=1`). It refuses with exit code **4** when another process holds the rig,
before writing anything; `--mock` claims nothing and records to the mock store. The preset must put
at least 3 points in 100 Hz–10 kHz. A re-run supersedes a channel's earlier row, which is kept as a
drift record.

**The report.** Per channel, `C_bare` is the open's stray read over 100 Hz–10 kHz;
`r = C_bare − C_stray` against the fixture calibration's stray for **that** channel; the board
offset `m` is the median of `r` (taken over at least 3 referenced channels, always printed); the
departure is `d = r − m`. A well `departs` when |d| > **2 pF**, a threshold that is
**provisional**: it was set from the only two known-good 32-channel open sets, so it bounds false
alarms, and no defective plate has yet been measured. The other verdicts are `ok`,
`unusable_open`, `no_reference` (no usable fixture stray for the channel) and `uncentred` (too few
referenced channels for an offset); none of those reads as `ok`. A requested channel with no
baseline row is named `NOT RECORDED` and counted on the verdict line, and makes `run` and `adopt`
exit 1. `report` exits 0 even with holes.

**A bad sweep** is marked with `softae-commission invalidate --ids … --reason …`; `report` names it
and leaves it out.

**`adopt`** re-tags the rows of a finished `blank_open` run, taken under a fixture label other than
the configured one (an open under the configured fixture is a fixture open that `derive` reads), as
this board's `board_open` baseline. Every row must be valid and two-electrode, or nothing changes.
The reason is recorded on an `adopt_board_open` audit run, and anything but `tied_to_ce` gets an
R19 warning. It is also the **rescue path**: if a finished `run` fails to write its baseline rows,
it prints the exact `adopt --run <run_id>` command, which records the rows already tagged
`board_open` without re-tagging them.

| Exit | Meaning |
|---|---|
| 0 | Done (for `run` and `adopt`: with every requested channel recorded) |
| 1 | Refused or failed, or `run`/`adopt` done with channels NOT RECORDED |
| 2 | Declined at a prompt, rig not armed, or a rejected command line |
| 4 | Another process holds the rig; nothing written |

**Naming a board at a swap.** **Instruments → Log Board Swap…**, and a swap staged in **Edit Well
Occupancy…** when you press **OK**, ask for the board's name (the label written on the plate) and
cannot be confirmed until one is entered. The board type defaults to the configured one, with a
choice only when several are configured; the note is optional. A new name is registered exactly as
`register` registers it; a name registered earlier and not yet in use is adopted. A name already
used for another board, or a retired plate, is refused with a message saying which; the dialog
stays open and the board does not advance. On the HT Experiment and Manual Control tabs, answering
**Board replaced** to the occupied-well prompt asks for the new board's name the same way, and
cancelling it cancels the cast.

When a campaign moves to a new board with nobody there to name it, for example when it starts on a
board whose wells are all cast, it carries on and raises a warning alert naming the board number.
To name that board later, register the plate if it is not registered yet, then run
`softae-board assign --board <label> --board-id <n>`. `softae-campaign check --project …` shows the
board's name in its Board section: `unnamed` when it has none, `unknown` when the project has no
board registry.

A GUI for `run`, `report`, `adopt` and `retire` is not built yet.

---

## 14. EIS engine, gates, cell constant, fixture correction

| `[eis] engine` | What it does |
|---|---|
| `gated` (**shipped**) | Admission gates, covariance, per-sample cell constant, upper bounds where the measurement is resolution-limited; with `[eis] regime_aware`, a separate route for regime-A spectra ([below](#regime-aware-sigma-and-bounds)) |
| `legacy` | Fit `R0-CPE0-p(R1,C0)`, take `R1`, divide |

Both return the same report shape, so flipping the key is the whole cutover and it is reversible
per run.

`engine` and `[eis.gates] enabled` are deliberately separate. `engine = "gated"` with
`enabled = false` runs every check and logs every verdict, and **failing points are still
dropped**: the flag withholds the refusal, not the removal, so a would-be REJECT is recorded as
SUSPECT. Shipped gate thresholds are engineering defaults from the specification, chosen without
reference to this rig's spectra; `softae-shadow review` section 7 derives candidates from real
spectra ([§15](#15-softae-shadow)).

**What the gates catch.** Admission gates run before any fit, because the expensive failure is a
fit that *succeeds* on a spectrum containing none of the physics being extracted. Every removed
point is recorded with a named gate and a reason.

- *Valley feature* — `R_sol` must come from the interior local minimum of `−Z″`, never the `|Z|`
  minimum (the high-frequency intercept ≈ `R_series`). The two can differ by more than 10× on one
  spectrum, and taking the wrong one has no other symptom.
- *Cross-spectrum duplicates* — bitwise-identical `|Z|` between independently measured spectra
  proves an instrument rail. The remedy is a **higher current range, not a lower amplitude**.
- *Kramers–Kronig* — tests whether the response could have come from any linear, causal, stable,
  finite system, without assuming a circuit. It fits a K–K-compliant Voigt ladder (log-spaced
  `R‖C` elements plus explicit `R`, `L` and, for a blocking cell, `C`) and reads the residuals, so
  nothing outside the measured band is referenced. `add_cap` follows `[eis.cell] blocking`. K–K is
  necessary, not sufficient, and cannot separate drift from nonlinearity.

| K–K key | Shipped | Meaning |
|---|---|---|
| `kk_resid_pct` | `3.0` | Residual percentage above which a point is inadmissible; tuned on this rig, not an engineering default |
| `kk_c` | `0.30` | μ-criterion for ladder order selection; tuned on this rig, not an engineering default |
| `kk_max_M` | `50` | Ceiling on the Voigt ladder's order. Lower it to buy back fitter time, at the price of ladder flexibility |
| `kk_max_truncate_frac` | `0.5` | Fraction of the band the low-f truncation may remove before the spectrum is rejected instead of cut |

**Cell constant.** `K = L_gap / ((t − h) · L_stripe)`, computed per sample from that sample's own
thickness. A single nominal thickness applied across a series is a defect.
`[eis.cell] electrode_configuration` records the wiring; this rig is 3-electrode, so in principle
σ = K_geom / (`k_config_factor` · R) with a factor of 2. **The factor ships unarmed
(`k_config_verified = false`, factor 1.0), which changes no number.** Arming needs two checks:

| Check | Scope | Recorded as |
|---|---|---|
| Stripe symmetry + RE centring | Per board, once | `[eis.cell] k_config_verified = true` |
| An ionic path from film to RE stripe | **Per sample** | `re_contact_verified=True` passed to `cell_constant_for_sample` |

There is deliberately no `re_contact_verified` config key: a board-level key would assert contact
for exactly the samples where it fails. Unsupplied means unverified, holding the factor at 1.0.
Until armed, absolute σ reports as *scale unqualified*; relative trends are unaffected, so
campaigns ranking formulations are valid now. `RE_IONIC_CONTACT = {bridged_by_sample}` is strictly
smaller than `RE_CLOSED_LOOP = {bridged_by_sample, tied_to_ce, connected}`. If contact is asserted
alongside `open_by_geometry`, resolution fails closed and logs.

**`[eis.fixture]`** subtracts the mux, ribbon and trace from the measurement. Gated engine only.

| `mode` | Behaviour |
|---|---|
| `auto` (default) | `none` until this fixture has a short blank, `series` the moment it does |
| `series` | Subtract `R_short + jωL_lead`; refuses with a reason if no short blank exists |
| `none` | Subtract nothing |

`auto` switches correction on after commissioning and off after a board swap, because a
`hardware_hash` mismatch has already dropped the constants. **OSL is not implemented**, and `auto`
declines it even when the artifacts would license it, saying so in the log. The open blank is still
worth measuring: an *unusable* open is positive evidence that shunt admittance is negligible, which
is exactly when short-only correction is exact.

| Gates on the raw instrument record | Gates on corrected data |
|---|---|
| Finiteness, monotonic-f, quadrant, magnitude window, phase noise, stuck instrument | HF inductive truncation, min-points, topology triad, valley feature, and the fit |

A correction must never rescue a failed measurement, so admission runs first; a spectrum rejected
at admission is never corrected at all.

A wrong constant announces itself two ways: any point the correction drives to `Re Z ≤ 0` that was
physical beforehand marks the spectrum SUSPECT, and `validate_load_blank` pushes a resistor of
known value through the correction end to end — pick that load comparable to the fixture, since a
6 Ω correction validated against 1 MΩ passes no matter what. Every analysed spectrum gets a
`fixture_corrections` row, including a declined one with its reason; an absent row means
uncorrected. Set `fixture_id` to match what you commission, since `softae-commission` takes its
`--fixture` default from the same key.

### Reading a sigma upper bound

*Operator rulings O1, O3 and O5 of 2026-12-03; landed in `c5c3b2e`.*

Where σ cannot be resolved (the loss tangent is too close to the phase floor, or the arc does not
close in band) the gated engine states a ceiling instead of a value:

```
σ ≲ 5.3e-07 S/cm @4.22 kHz (loss as read + 3.80° floor); fit implies 4.3e-06 — loss ceiling below the fit
```

| Part | Means |
|---|---|
| `σ ≲ X S/cm` | The loss ceiling `K·tan(δ*+ε)·ω·C`: the loss the spectrum read at `f`, widened by one phase floor |
| `@f` | The headroom numerator: the measured point whose loss tangent the value-versus-bound decision compared with the floor. The ceiling scales with ω, so it means nothing without `f` |
| `(loss as read + ε floor)` | ε, the floor added to the angle read there (δ*). Shown only on this basis (`upper_bound_basis = "loss_at_numerator"`) |
| `; fit implies Y` | σ from the fitted resistance: a different estimator, shown for comparison |
| `— loss ceiling below the fit` | X < Y. A flag (`ceiling_below_fit` in the issues), never a refusal |
| `(provisional)` | Appended last whenever it applies |

**The ceiling never sits below the spectrum's own reading** `K·tan δ*·ω·C`. The formula before
this change, `K·ε·ω·C`, did, on any spectrum read more than one floor deep: on every one of the 11
bounds in the engine's regression corpus, by 18–221×. Bounds stored before the change carry the
old number.

**ε is the floor that decided the label.** It is looked up on the resistor ladder (the bracketing
rule in [§13](#13-softae-commission)) at |Z| of the reading point `@f`, the headroom numerator whose
loss tangent it divides; the film's median |Z| is used only when no point has a positive loss
tangent. It is the same number the value-versus-bound decision divided by. On the mux16 asset
re-derived 2026-12-08, by setting of `[eis] phase_floor_statistic`
([§13](#the-phase-floor-raw-and-stray-corrected); the shipped setting is `raw`):

| \|Z\| at `@f` | Bracketing resistor rows | ε, `raw` | ε, `stray_corrected` |
|---|---|---|---|
| below 9.9 kΩ | 110 Ω, 1 kΩ, 9.9 kΩ | 0.21–0.27° | 0.21–0.27° (no correction at these values) |
| 9.9 – 100 kΩ | 9.9 kΩ and the 100 kΩ replicate group | 0.68° (row 4593) | 0.21° (row 3898) |
| 100 – 217 kΩ | the 100 kΩ group and 217 kΩ | 0.68° (row 4593) | 0.23° (row 3896) |
| 217 kΩ – 9.75 MΩ | 217 kΩ and the 10 MΩ resistor (row 3897) | 3.80° (row 3897) | 0.45° (row 3897) |
| 9.75 – 22.0 MΩ | 10 MΩ and 22 MΩ (row 4670) | 3.80° (row 3897) | 0.52° (row 4670) |
| 22.0 – 47.0 MΩ | 22 MΩ and 47 MΩ (row 4673) | 2.98° (row 4670) | 0.63° (row 4673) |
| 47.0 – 91.2 MΩ | 47 MΩ and the 94 MΩ pair (row 4685, read at 91.2 MΩ) | 10.48° (row 4685) | 1.05° (row 4685) |
| 91.2 – 317 MΩ | 94 MΩ and 300 MΩ (row 4684, read at 317 MΩ) | 19.60° (row 4684) | 5.05° (row 4684) |
| above 317 MΩ | — | past the asset's 317 MΩ magnitude limit, which no surviving point exceeds | same |

The larger figure of the two bracketing groups decides, so the deciding row can change with the
setting. A re-derive moves these; `derive` and the asset's `[phase_acc]` rows are the source.

**Past the ladder there is no loss ceiling.** More than one decade above the top reference
resistor no floor applies. On the 2026-12-08 asset the top resistor row (317 MΩ) is also the
magnitude limit, so no film reaches this case; until then the ladder stopped at the 10 MΩ row
(floor valid to 97.5 MΩ) below a 187 MΩ limit, and the example below is from that asset. Here the row is a
provisional `bound_unqualified` with `upper_bound_basis = "unavailable"`, never the magnitude
ceiling `K/Z_max`. The `phase_noise_extrapolated` issue names the impedance it looked the floor up
at by the same rule, `|Z| at the numerator (f Hz)`, or `median |Z| (no positive tan δ)` on the
fallback. That gate reads the points before fixture correction, so its reading point can differ
from the label's. If the arc did not
close, the row still carries the admittance ceiling `K·max(Re Y)` (basis `admittance_ceiling`),
which has no floor in it and prints neither `@f` nor a floor. With neither ceiling, the line says
so in words, with the reason, and the same reason is in the issues as `ceiling_unstated`:

```
σ: bound, no ceiling stated — no phase floor at |Z| 1.29e+08 Ω: past the resistor ladder, whose top row is 9.75e+06 Ω (floor valid to 9.75e+07 Ω); fit implies 5.2e-07 (provisional)
```

Any other bound that cannot state a ceiling (no numerator frequency, no capacitance there, the
reading plus one floor reaching 90°) renders the same way with its own reason.

**The headline is a resistor row.** The calibration's single phase-noise figure (the envelope's
`phase_noise_deg` at `phase_noise_at_ohm`, and the impedance `phase_noise_extrapolated` names when
no row brackets a spectrum) is the largest-ε **resistor** row: on mux16 since the 2026-12-08
re-derive, row 4684, 19.60° at 317 MΩ (5.05° under `stray_corrected`; before that re-derive, row
3897, 3.80° at 9.75 MΩ). It was the largest ε
of any row, which after the 2026-12-02 re-derive was capacitor row 4634 (8.23° at 187 MΩ). Neither
the label nor the ceiling reads the headline.

### Regime-aware sigma and bounds

***Armed** 2026-10-01: `softae_config.toml` ships `[eis] regime_aware = true`. The route landed in
`9e586d8`, the observation mapping and tell path in `5234d37`.*

Every gated spectrum is first classified by shape; the classification is always logged
(`sigma_regime_shadow`), whether or not the flag is on.

| Regime | Shape | σ route |
|---|---|---|
| **A** | Bulk arc (or a compressed plateau), then the electrode's CPE spike | Flag on: the regime-A route below. Flag off: today's route |
| **B** | HF feature, a capacitive valley, then a closed LF arc (rung 3b; board-2 PAA wells) | Today's route; its value is recorded and **withheld**. The film-arc route ([below](#regime-b-film-arc-route-eis-regime_b)) is built but **off** |
| **C** | Genuinely open arc; the −60° gate applies here | Today's route. A value on the `sum` basis is withheld |
| **U** | *Bad data* (`incoherent`, `too_many_nonphysical`, `too_few_points`, `a_too_many_nonphysical`, `phase_incoherent`; e.g. the empty well, jagged phase) or *unrecognised shape* (`non_monotone`, `floor_phase_ambiguous`, `no_cpe_drop`). An unknown reason counts as bad data | Bad-data U is **not judged** ([below](#not-judged)): no value or bound, unmeasured. Unrecognised-shape U takes today's route, counts as measured, and its value is withheld |

The regime-A route reports the film only, σ = K/R_b with every series element excluded, from a
small fit checked against a model-free partner (R_foot − R_HF) within ×1.5. The result is one of
three claims:

| Kind | Means | Admitted (may become the objective) |
|---|---|---|
| `value` | σ resolved in band; the pair agrees and the arc spans ≥ 1.5 dec | Only if it passes the gates, is not B or U, and its basis is allowlisted ([below](#what-reaches-the-optimiser)) |
| `upper_bound` | σ ≤ the stated number. Route A's comes with its other side, so it is an interval [K/R_foot, K/R_b,min] | Route A's (`regime_a_passive`) only. Today's loss-ceiling bounds ([above](#reading-a-sigma-upper-bound)) are recorded, never admitted: on A films the earlier `K·ε·ω·C` form sat 0.5–3.5 dec below the truth, and the current form is not yet re-measured against it |
| `lower_bound` | σ ≥ K/R_foot (basis `regime_a_foot_lower`): a compressed plateau, where R_s and R_b cannot be separated in band | Yes (route A only) |

**In a campaign.** An admitted value is told to the optimizer. An admitted bound is written to
`doe_parameters` (`objective_reported`, `objective_kind`, `objective_lower`; `objective_value` stays
value-only) and is **not told** — telling bounds needs a censored model, approved and deferred until
a BO campaign is scheduled. Bounds from distinct wells are never averaged. Every well's DOE row is
written before a round parks or converges. `DataStore.objective_observations(campaign_id)` reads
them back.

| Outcome per well | Park counter | Alert |
|---|---|---|
| Value told | Resets | — |
| Measured, not told: any bound, a withheld value, or an A/B/C or unrecognised-shape-U spectrum with no admitted σ | Resets; the well is labelled feasible | 3 in a row → one `bound_streak` alert. **Never parks** |
| Unmeasured: acquisition failure, unreadable report, bad-data U | Counts | 3 in a row → park |

A bad-data-U spectrum is unmeasured in either flag state: the gated engine states no value or bound
for it ([below](#not-judged)), and the log line `objective_declined_bound` names
`mode=not_judged` (or `objective_rejected_by_gates` is logged when the gates failed). The well counts as
a failed trial: nothing is told and no objective column is written, but its observation is
recorded, calibration included ([which wells get one](#which-floor-decided-the-label)). Its
`trial_unmeasured` event carries the spectrum's regime, reason and kind, with the `why` text
"observation does not count as measured". An unrecognised-shape U is handled like B: it counts as
measured, and its value is recorded and withheld.

#### Not judged

*Added 2026-12-09 (operator ruling F3 of 2026-10-01).* A spectrum the classifier labels bad-data U
(the bad-data reasons in the table above, or any reason it does not recognise) is not a
measurement: the points are too few, too jagged or too non-physical to be screened as a film
response. The gated engine therefore states **neither a value nor a bound**:

- `sigma.mode = "not_judged"`, shown as `σ not judged — <reason> (regime U)`, for example
  `σ not judged — incoherent (regime U)`. The issues gain `not_judged: <reason>`; the gate verdict
  is unchanged. No headroom, ceiling or route is computed.
- **The fit still runs** and stays on the report as evidence (`R_reported_ohm`, `fit_implied_sigma`).
- It does not depend on `[eis] regime_aware`. If the classifier itself fails, the spectrum is
  `unscreened` and analysed as before.
- **Stored:** a fit row saved with the report (`softae-eis-validate`) has `report_mode = not_judged`
  and an empty `sigma_S_per_cm`. Every save path records `judgement = not_judged` and its reason
  ([below](#which-floor-decided-the-label)); on the paths that save the report as provenance only,
  `sigma_S_per_cm` stays the fit's, as for a bound, so read `judgement`.
- **In a campaign** the well is unmeasured, as above: nothing is told, it counts toward the park.

#### What reaches the optimiser

*Operator rulings 2026-10-02 and 2026-11-17. Uncommitted as of 2026-11-17 for the basis rule and
the flag-off behaviour; the B/U withholding itself landed in `f8b08b7`.* A σ **value** is told only
when **all** of these hold, in **both** states of `[eis] regime_aware`:

| Test | Withheld when | Reason token |
|---|---|---|
| Regime | The spectrum is B or U (either family). The one exception is a taken regime-B film-arc value | `withheld_regime` |
| Basis | `R_basis` is not one of `split_bulk` (the fit's bulk resistance), `regime_a_fit_rb` (route A's film resistance) or `regime_b_film_arc` (route B's). `sum` and `sum_unqualified` are R_series + R_bulk, reported when the split is degenerate, so the series element sits inside the number σ divides by | `withheld_basis` |
| Gates | The report did not pass the gates | `withheld_gates` |

It is an **allowlist**: a new or unknown basis is withheld until someone files it. A withheld value
is never demoted to a bound; it is recorded with its label, and it stays *classified*, so it counts
as measured and does not move the park counter. With the flag **off** no bound is admitted and
nothing new is classified, but the withholding above is unchanged. (This replaces the earlier
reading that switching the flag off re-admitted B and U values.) The reason token is in memory and
in the `result_untold` event; it is not a `doe_parameters` column.

#### The `"unrouted"` record

When a regime route (A, or B under `[eis] regime_b`) replaces what the engine would have stated, the
displaced statement is kept rather than lost. `SigmaReport.unrouted` carries it, and the campaign
writes it into `doe_parameters.observation_json` under one extra key, `"unrouted"`: the displaced
kind, number, basis, film resistance, whether it would be told under today's rules, and the report
fields behind it (mode, value, bound and its frequency, `R_basis`, ρ, `cross_check_pct`,
`rel_uncertainty`, `provisional`). The key is **present only when a route replaced the report**,
after the observation's fixed fields and before `"calibration"` and `"bound_provenance"`, which
every record carries, in that order, last ([below](#which-floor-decided-the-label)). Nothing decides
on it. When several replicates are averaged into one told mean, their `"unrouted"` records are not
persisted and a `objective_unrouted_not_recorded` warning says so.

**Reading a route-A report.** `regime_route_detail` names why the route chose its claim
(`resolved_in_band`, `pair_disagrees`, `plateau_headroom_bound`, …); it reads `pair_unavailable`
when the model-free partner could not be formed (no interior foot, so no circle), which is *could
not compare*, not a disagreement. On a route-A value, `cross_check_pct` is the spread between the
fit and that partner.

**Where σ is stored.** A campaign writes **no `fit_results` rows**: the router auto-fits only a
step that declares `circuit_model`, and the campaign's measure step declares none. A campaign's σ
record is therefore `doe_parameters` plus the raw spectra. Workflows that do declare a model
(equilibration rounds, the temperature sweep) write `fit_results` with the new columns
`sigma_reported_S_per_cm`, `sigma_kind`, `sigma_lower_S_per_cm`, `R_film_ohm`, `R_film_basis`;
there `R1` and `sigma_S_per_cm` remain the engine fit's, and can disagree with `sigma_kind` on a
compressed A row. Read `sigma_kind` for the claim.

**What the live store holds (checked 2026-12-03).** No stored fit row is marked as a bound: none of
the 3,918 `fit_results` rows carries a `sigma_kind` yet. And 747 of the 4,665 measurements have no
fit row at all, including all 104 rung 3c spectra; their σ exists only when the spectra are
replayed (for example with `regime_b_replay`, below).

#### Which floor decided the label

*Added 2026-12-03, landed in `2a56b53`. The calibration identity, the GUI save paths and the
regime-B headroom rule were added 2026-12-04, landed in `2047c59`.* Whether a σ is a value or a bound depends on the
**phase floor**: the smallest loss angle the instrument can resolve at the film's impedance, read
from the reference resistors ([above](#reading-a-sigma-upper-bound)), raw or with the board's stray
removed as `[eis] phase_floor_statistic` selects ([§13](#the-phase-floor-raw-and-stray-corrected)).
Each fit row now records
which floor decided its label and, for a bound, the ceiling it states or why it states none. Since
2026-12-09 it also records the value-admission columns (the last seven rows below, and
`floor_z_lookup_basis`, `floor_class_state`, `phase_floor_statistic`).

| Column | Holds |
|---|---|
| `floor_source` | Which decision set the label; one of the five values in the table below |
| `floor_z_lookup_ohm` | The impedance \|Z\| the floor was looked up at: the reading point's (`@f`), or the median on the fallback; `floor_z_lookup_basis` says which |
| `floor_z_lookup_basis` | `numerator` (\|Z\| of the headroom numerator) or `median_fallback` (no point had a positive loss tangent). NULL on rows written before 2026-12-09, whose lookup was at the film's median \|Z\| |
| `tand_floor`, `phase_noise_at_ohm`, `floor_row_ids`, `floor_class_provisional` | The floor itself (as tan δ), the deciding resistor's own \|Z\|, the deciding rows' measurement ids, and whether the capacitor rows disagree with it there. These four columns existed before and were always empty; they are now filled. `floor_class_provisional` is NULL when `floor_class_state` is `unresolved` or `no_coverage`, because no comparison was made; rows written before 2026-12-09 store false there |
| `floor_class_state` | The capacitor cross-check at that \|Z\|: `ok` (agrees), `provisional` (the capacitor rows disagree), `unresolved` (only under `stray_corrected`: capacitor rows cover it but none is resolved) or `no_coverage` (no resistor or no capacitor row covers it) |
| `phase_floor_statistic` | The floor statistic the calibration supplied: `raw` or `stray_corrected` (`raw` when `stray_corrected` was asked for and the calibration has no corrected column). NULL on the legacy engine |
| `ceiling_basis` | For a bound: how its ceiling was formed (`loss_at_numerator`, `admittance_ceiling`, `magnitude_ceiling`, `regime_a_passive`, `regime_b_no_arc`), or `unavailable` when it states none. Empty text when the row is not a bound |
| `ceiling_f_hz`, `ceiling_eps_deg` | The frequency the ceiling was evaluated at, and the floor ε (degrees) that went into it |
| `ceiling_reason` | Why a bound states no ceiling; empty text otherwise |
| `judgement` | `judged`, `not_judged` (bad-data regime U, [above](#not-judged)) or `unscreened` (the classifier failed) |
| `judgement_reason` | The classifier's reason beside `not_judged`; empty text otherwise |
| `conductance_check` | **A recorded comparison only: it changes no stated value, bound or verdict.** For a stated value, the fit's chain conductance 1/(R0+R1) against the conductance at the lowest frequencies: `passed` (at most 2×), `would_refuse` (more than 2×), `unchecked` (see the reason). `not_applicable` when no value is stated (a bound, unavailable, not judged) or the regime-B route stated it |
| `conductance_reason` | Why `unchecked`: `fewer_than_3_finite`, `nonpositive_conductance`, `capacitive_window` (the three points' median \|phase\| is 80° or more), `no_chain_resistance`, `route_a_unvalidated` (a regime-A route value: computed over its foot window and recorded, not judged), or `error:<name>` (the check failed; the analysis is unaffected). Empty text when no reason was needed |
| `conductance_ratio` | Chain conductance divided by `conductance_g_lo_S` |
| `conductance_g_lo_S` | Median Re Y (siemens, before the cell constant) of the three lowest-frequency points the label used |
| `conductance_f_hz` | The frequency of that median point |

`floor_source` is always one of a closed set; NULL (or the key absent) is outside it and means not
recorded.

| `floor_source` | Meaning |
|---|---|
| `sweep` | The label was judged against the floor over all surviving points |
| `regime_a_plateau` | A taken regime-A route decided it, using points at and above its foot |
| `regime_b` | The regime-B route decided it; no phase floor is used there, so the floor fields are empty |
| `none` | A report was read and carried no floor decision or no floor numbers (legacy engine, a rejected or not-judged spectrum, or a Manual-tab fit, which has no cell geometry); every floor field is stored empty, the provisional flag, lookup basis and class state included |
| `unlabelled` | A decision was carried without saying which floor it came from; never presumed to be the sweep's |
| NULL / key absent | Not recorded: no report, or a row written before this change |

**An empty value means "not recorded", never "no floor".** A NULL `floor_source` means the row was
written before this change or without a report; old rows are not backfilled. With `floor_source`
set, an empty `tand_floor` beside a `floor_z_lookup_ohm` means the floor was looked up at that |Z|
and none applied (past the resistor ladder). In `floor_row_ids`, `[]` is the legacy single anchor
and NULL is "no floor looked up". The same holds for the admission columns: NULL is not recorded
(a row written before 2026-12-09, no report, or the legacy engine), and an empty reason beside a
recorded `judgement` or `conductance_check` means no reason was needed. The columns are added to an
existing store automatically the first time the new code opens it.

**Regime-B rows store no headroom.** When the regime-B route decided the label
(`floor_source = regime_b`), no phase floor was used, so `phase_headroom` is stored empty rather
than beside floor columns it was never divided by. Regime B is unarmed, so no row is affected today.

**The calibration it was read under.** Each row that records the floor also records the fixture
calibration in force: `calibration_state`, `calibration_hash` and `calibration_stale_reason`
([§10](#10-datastore)).

**Which save paths record it.**

| Where the fit is saved | Floor, ceiling, admission and calibration | Engine name, gate verdict, gate log |
|---|---|---|
| A workflow step that declares `circuit_model` (router auto-fit: equilibration rounds, the temperature sweep) | Yes | No |
| Manual tab, auto-fit on | Yes (`floor_source = none`, no cell geometry) | No |
| Analysis tab, EIS browser, after a fit in this session | Yes | No |
| Analysis tab, EIS browser, an entry loaded from history and not re-fitted | No (NULL, not recorded) | No |
| `softae-eis-validate` | Yes | Yes |

**Campaigns write no fit rows.** A campaign's measure step requests no fit, so it writes no
per-spectrum `fit_results` row: rungs 3a, 3b and 3c hold 292 measurements and no fit row (store
checked 2026-12-04). Per well it writes one `doe_parameters` row with the objective and
`observation_json`, which holds, in order: `kind`, `reported`, `lower`, `regime`, `regime_reason`,
`basis`, `admitted`, `classified`, `regime_aware`, `R_film_ohm`, `R_film_basis`; `"unrouted"` only
when a route replaced the report ([above](#the-unrouted-record)); `"calibration"` (read as in
[§10](#10-datastore)); and, last, `"bound_provenance"`, the record with the same twenty fields as
the floor, ceiling and admission columns above. In `"bound_provenance"`, a missing key means the
row predates that field (the ten admission fields arrived 2026-12-09); `null` means no single
report stands behind the record (replicates recorded as one well); a `floor_source` of `"none"`
means a report was read and carried no floor decision.

| Well | `observation_json` |
|---|---|
| A told value; two or more replicate values are averaged into the told mean and recorded as one value with `basis = replicate_mean` | Written |
| Measured, nothing told: a bound, a withheld value, a classified spectrum; replicates with no value are recorded as one, `basis = replicates_not_combined` | Written |
| Analysed but not counted as measured (bad-data U, unclassified, or no thickness: `basis = thickness_missing`, never classified). A failed trial: nothing told, no objective column. Several such replicates are recorded as one, `basis = replicates_not_combined` | Written, with `"calibration"` |
| No analysis at all: no result, unreadable data, or rejected by the `[quality]` gate | Empty |
| Every well of a volume-mode (mean \|Z\|) campaign | Empty |

A measurement that returned zero data points is read as an empty spectrum, not as unreadable data,
whether or not the PalmSens SDK is importable: analysis reports no surviving points
(`report_mode = no_surviving_points`), and in a σ campaign the well is a failed trial that gets a
record with its calibration (third row above). With `[quality] enabled = true` the gate rejects it
first as an `empty trace`, and the record stays empty (fourth row).

No campaign has run since this
record was added (all 863 stored `doe_parameters` rows have an empty `observation_json`), so this
path is tested but not yet exercised on a live run.

**The flag.**

- `[eis] regime_aware = true` must be a TOML **boolean**. The string `"true"` stays off and logs
  `eis_regime_aware_unparseable`.
- **To turn it off**, set `regime_aware = false` or remove the key. Every regime-A spectrum then
  takes today's route, no bound is admitted, and the regime-B route does not run even with
  `regime_b` on. **B, U and non-allowlisted-basis values are still withheld**
  ([above](#what-reaches-the-optimiser)). Final-Check shows a WARN while the flag is off.
- **Restart the GUI after any edit.** The config is cached per process, and a hand edit is
  invisible to a running GUI.
- A campaign reads the flag **once**, at build, and logs `campaign_regime_settings
  regime_aware=True` (event `regime_settings`); `False` there means the run is unarmed. Check that
  line at launch: Final-Check shows the config digest, which moves when the key changes, and warns
  while the flag is off.
- The flag is **global**. On regime-A spectra it changes the Analysis and HT tabs, router
  auto-fit, the temperature sweep, equilibration and `eis_validate`. The Manual tab (which stores
  the fit with no cell) and the campaign's settle (legacy engine) are unaffected.

### Regime-B film-arc route (`[eis] regime_b`)

***Built, tested and OFF. Do not arm it.*** *Landed in `3090af2`, `646543f` and `fd643cf`
(2026-10-04). The 2026-11-17 ruling keeps it off until the ceiling conflict below is understood.*

A regime-B spectrum has a high-frequency series element (about 1e5 Ω on every film measured so far,
insulators included, so it is not the film), a film arc, and a blocking double layer. The route
identifies the film arc by its capacitance, which must equal the cell's own measured capacitance
(**C_cell**), and states σ from that arc's resistance. With no C_cell for the channel there is **no
value**, never a default: the configured `[eis.instrument] c_cell_F` is 3–6× the measured one.
Outcomes are a value, a lower bound, an upper bound, or unavailable, with a detail token that says
which.

| Setting | Effect |
|---|---|
| `[eis] regime_b` absent or not `true` | **Off** (the shipped state: `softae_config.toml` has no such key). Nothing in the engine or the campaign moves |
| `[eis] regime_b = true` | The route runs, but **only with `regime_aware = true` as well**. A told film-arc value is admitted (basis `regime_b_film_arc`); the settle can track the film arc (`film_arc` basis) and refuses a window that mixes σ bases. The displaced statement is kept in the `"unrouted"` record |

**Why it is off.** Replaying the rung 3b and 3c spectra offline, the route raises the number of told
values from 5 to 104, but 39 of 99 new values sit 1.0–5.7× above the engine's own σ ceiling for the
same spectrum. The ruling out of a series element as the cause (`evidence_regime_b/arming/ceiling_r_test.md`)
leaves a stray capacitance in parallel with the cell, or a two-arc model that misdescribes the
spectrum near the loss minimum, both untested.

**The C_cell table.** `cell_capacitance` in the DataStore is append-only: a new accepted value for a
(board, channel group) supersedes the old one and keeps it, so successive rows are a drift record.
A channel row, when one exists, beats its group row. Board 2 has rows for wells 1–8, 9–16 and
17–24 (none for 25–32), accepted `operator-delegated:afl-session`; the operator has yet to
countersign them. A campaign checkpoint records the row ids its values were told under, and a
resume warns (never refuses) if one has since been superseded.

**`python -m softae.tools.c_cell`** measures C_cell from insulating films. Preview is the default
and read-only (the store opens `mode=ro`): every spectrum is listed with its value and each rule it
failed, then each group's C_cell with its sources and spread. A group with no qualifying spectrum
shows *unavailable*.

| Flag | Meaning |
|---|---|
| `--board N` | **Required.** The board the reads were taken on; your statement, since measurements do not record one. Each read is checked against the board's `electrode_occupancy` |
| `--run ID` | A run id; repeatable. Takes each channel's latest read in the run |
| `--measurement N` | An exact measurement id; repeatable |
| `--channels "1-8,20"` | Restrict the channels (grammar in [§5](#channel-and-id-lists)) |
| `--all-reads` | Every read per channel, not only the latest |
| `--project DIR` | Data project directory (default from config; empty is refused, [§5](#empty-values-and-the-project-directory)) |
| `--write` | Append the groups. Needs `--accepted-by` and a typed `yes` |
| `--accepted-by NAME` | Operator initials, with `--write` |

Only `role='sample'` rows are used, so a commissioning capacitor cannot pass as an insulator.

**`python -m softae.tools.regime_b_replay`** runs stored spectra through the engine twice, with
`regime_aware` on both times: *before* with `regime_b` off, *after* with it on. It writes nothing
anywhere (the store opens `mode=ro`; the table goes to stdout). One row per spectrum shows what each
run states (mode, σ, basis), the route's outcome and detail, the C_x source and the film resistance;
`*` marks a row whose stated claim changes.

| Flag | Meaning |
|---|---|
| `--run ID`, `--measurement N`, `--channels`, `--all-reads`, `--project` | As for `c_cell` |
| `--board N` | Board whose C_cell rows to use (default: the one `electrode_occupancy` names for the runs) |
| `--c-cell LO-HI=F` or `CH=F` | Override C_cell for a group or a channel; repeatable; a channel beats a group, and either beats the store |
| `--thickness-um X` | Film thickness for K (default: the newest stored fit geometry for the measurement) |
| `--wide` | Add columns for the "told value above the legacy ceiling" question: C_f/C_cell, n_f, the pair ratio, and the before-run's loss ceiling, its frequency, tan δ there, the floor and ε it used |
| `-v` / `--verbose` | Keep the engine's logs |

Example: `python -m softae.tools.regime_b_replay --run 20261002T053100Z_rung3c_paa_bench --wide`.

---

## 15. `softae-shadow`

A shadow campaign runs the gated engine with every data-quality gate observing rather than
enforcing: nothing is rejected, everything that would have been is recorded.

```bash
softae-shadow status
softae-shadow rehearse --dry-run --run-id <film-run>
softae-shadow rehearse --run-id <film-run>                  # → logs/rehearsal_<UTC>.log
softae-shadow review shadow_run.log --project ./runs/aug --run-id run_20260810T1400Z
softae-shadow review shadow_run.log --project ./runs/aug --emit-toml proposed.toml
```

Module form: `python -m softae.tools.shadow_review`. An empty `--project` is refused on `rehearse`
and `review` ([§5](#empty-values-and-the-project-directory)).

### `status`

Read-only. Prints five keys — `[eis] engine`, `[eis] objective`, `[eis.gates] enabled`,
`[quality] enabled`, `[eis.fixture] mode` (with its `fixture_id`) — plus one verdict.

| Verdict | Config state | Exit |
|---|---|---|
| ARMED FOR A SHADOW RUN | `engine = "gated"`, `gates.enabled = false`, `quality.enabled = false` | 0 |
| GATED AND ENFORCING | Engine gated but a gate is enforcing — a cutover, not a shadow run | 1 |
| NOT ARMED | The legacy engine | 2 |

Ask it twice: before the run and after the revert. When armed it also prints a wall-time advisory,
because observe-only is the slowest analysis setting the rig has — a spectrum the gates would have
rejected pre-fit still reaches the fitter, and a fit with no arc to find takes the long way to
failing. Cost is set by **arc closure**, not by the gate verdict, so size the run by the clock
rather than the well count and run `rehearse` first.

### `rehearse`

Replays stored spectra through the same gated observe-only engine, so its log is one `review` reads
with no special case.

| Flag | Default | Behaviour |
|---|---|---|
| `--project DIR` | `[data] project_dir` | Where the corpus lives |
| `--run-id ID` | Most recent run with spectra | Which run to replay; the plan line names it |
| `--rounds N` | `2` | Rounds per `(leg, setpoint, channel)` cell |
| `--all` | off | Every spectrum in the run |
| `--limit N` | none | Hard cap applied **after** stratification; the summary reports dropped cells |
| `--seed S` | deterministic | Randomise the round picks for a sensitivity check |
| `--out PATH` | `logs/rehearsal_<UTC>.log` | The log; refuses to overwrite |
| `--tee` | off | Mirror to stdout |
| `--model NAME` | The fit row's `model_name` | Override |
| `--enforced` | off | Replay with gates enforcing, to measure what observing costs |
| `--dry-run` | off | Print the plan and projected duration; analyse nothing |

**Pass `--run-id`**, or the pre-flight rehearses whatever landed last — often a one-spectrum
reference-resistor import, which returns in seconds and tells you nothing. Read the plan line and
the spectrum count before the duration beside them. Selection is stratified and deterministic, so
the open-arc mix is a measured quantity.

| Guarantee | How |
|---|---|
| No database write | Corpus opened `sqlite3.connect("file:…?mode=ro", uri=True)`; `DataStore` is never constructed and `record_fit` never called |
| No config edit | The gated engine is chosen by a `settings=` argument; `[eis] engine` is never read or written |
| No rig | Analysis modules only; no instrument opened, no pose read, no stage moved |

Under `--enforced` a rejected spectrum never reaches the fit that would annotate its arc, so
`arc_state` stays NULL for what it rejects.

Two outputs: the **log** (engine events interleaved with `rehearsal_started`,
`rehearsal_spectrum_done`, `rehearsal_summary`; opened `utf-8`/`errors="replace"` by the tool
itself, so a gate detail containing `tan δ` does not kill the run on a cp1252 console) and a
**timing CSV** at `<out>.timing.csv` with `seconds`, `verdict`, `arc_state`, `sigma_mode` and
provenance per spectrum, written incrementally.

Run it before any bench shadow run and again after a recalibration. A rehearsal's section 7 is
evidence about the recommender, not thresholds for the rig — nothing from a rehearsal is pasted
into `softae_config.toml`.

### `review`

| Flag | Default | What it adds |
|---|---|---|
| `log` (positional) | required | The redirected run log, or `-` for stdin |
| `--project DIR` | log only | The DataStore half: section 5 (per-channel σ) and 5b |
| `--run-id ID` | Most recent run | Which run in that project to read |
| `--min-evidence N` | `20` | Spectra a metric must be observed on before section 7 may propose a value |
| `--emit-toml PATH` | not written | Write the paste-ready `[eis.gates]` / `[quality]` block to a **new** file |

**Gate verdicts are not persisted.** A gated campaign writes `gate_verdict = NULL` to
`fit_results`, so the only record of a would-reject is the structlog stream on the console:
`... | tee shadow_run.log` is a required step of the run.

Per-*gate* counts are exact (the gate name heads every issue string). Per-*channel* counts are
positional and sound only for verdicts emitted during the workflow's auto-fit; verdicts from
objective extraction land on whichever channel was routed last and are counted separately as
unattributed. The `eis_spectrum_metrics` event behind section 7 carries `channel` and a content
fingerprint outright, so its population is attributed and de-duplicated.

**Section 5b** (with `--project`) prints railed fits per channel — rows since the railed-fit
demotion carry `success = 0` and an `error_msg` naming the bound, earlier rows carry `success = 1`
with `R1` exactly on it — and arc-closure state counts, read column first with a `gate_log_json`
fallback. `sigma_is_bound` is labelled a stamped default (0 on every row, not an observation);
rows written since `5234d37` carry the claim in `sigma_kind` instead ([§14](#regime-aware-sigma-and-bounds)).

**Section 7** computes where each threshold would sit given the decision to arm, and never decides.

| Column / marker | Means |
|---|---|
| `!` before a key | Behavioural: changing it moves a stored *number*, not only a verdict. Re-fit before trusting any σ produced under it |
| `fired@def` / `rej@rec` | Spectra the gate fired on at its default, and how many the proposal would reject |
| `hold (unexercised)` | 0 spectra failed at the default; untested is not validated, so the default stands |
| `hold (unimodal)` | A gap rule found no two populations to separate |
| `recommended (measures-the-rig)` | The gate fired on ≥90 % of spectra: at its default it is measuring the rig, not the sample |

Act on the final **joint** count; per-key counts do not add, because one bad spectrum routinely
fails several gates. Two further blocks follow: *not recommendable from a shadow run* (`kk_c`,
`bound_tol`, the `blank_*` and `geom_*` keys) and *observed but unconfigurable* (hardcoded
constants such as `cross_check_pct` and `runs_z`). A proposed value admitting many open-arc
spectra deserves suspicion, since `R1` recovered past the apex is systematically biased high.

### `--emit-toml`

Four steps; the tool performs the first three.

1. `softae-shadow review shadow_run.log --project <dir>` — read sections 1–6 gate by gate.
2. Read section 7 for where each threshold would sit and what it would cost.
3. `--emit-toml proposed_thresholds.toml` writes the paste-ready block.
4. **You** paste what you accept into `softae_config.toml`, and **you** decide arming.

Every emitted value carries its rule, `n`, and fired → rejected counts as a trailing comment;
refused and held keys are emitted commented out with their reason. `enabled` is written `false` in
both sections and is never written otherwise. Two absolute refusals: `--emit-toml` will not write
to the live config, and will not overwrite an existing path. Either prints the reason and exits 1.

**Evidence floor.** `--min-evidence` defaults to 20 spectra per metric: at n = 20 the empirical P95
is the second-largest observation, so a fence rests on two points rather than the single worst
spectrum. Below the floor a key is refused by name with a reason. The packaged shadow spec
(`examples/shadow_campaign.toml`) ships `budget = 16`, deliberately below the floor, so a 16-well
run recommends nothing. **Raise `budget` to 32** if you want thresholds. Lowering `--min-evidence`
is possible and visible in the output, but buys a number the sample does not support.

The full bench procedure — which keys to flip, in what order, how to revert — is
`docs/SHADOW_CAMPAIGN.md`.

---

## 16. `softae-thickness`

Film thickness can be confounded: assign levels in channel order at cast time and a channel
artifact becomes mathematically indistinguishable from a thickness effect. **Plan before you cast;
confounding cannot be undone afterwards.**

```bash
softae-thickness plan --levels 100,150,200,250 --channels 1-32
softae-thickness cast --plan geo-2026-08-06                 # DRY RUN
softae-thickness cast --plan geo-2026-08-06 --execute       # drives hardware
softae-thickness record --channel 7 --um 148.2 --uncertainty 3.0
softae-thickness check --plan geo-2026-08-06
softae-thickness fit  --plan geo-2026-08-06
softae-thickness list --plan geo-2026-08-06
```

Module form: `python -m softae.tools.thickness`. `--project` (default `[data] project_dir`; empty
is refused, [§5](#empty-values-and-the-project-directory)) is accepted by every subcommand.

| Subcommand | Flags | When |
|---|---|---|
| `plan` | `--levels` (req), `--channels` (req; grammar in [§5](#channel-and-id-lists)), `--id`, `--seed`, `--max-correlation`, `--notes` | Before casting; assigns levels so level and channel index are uncorrelated |
| `cast` | `--plan` (req), `--board`, `--execute`, `--no-drift-control` | At the rig; resolves a plan into a cast order and checks the board |
| `record` | `--channel` (req), `--um` (req), `--uncertainty`, `--plan`, `--run`, `--level`, `--instrument`, `--operator`, `--notes` | At the profilometer, one channel at a time |
| `check` | `--plan`, `--run`, `--max-correlation` | After casting; compares cast against planned |
| `fit` | `--plan`, `--run`, `--fixture` | σ from the slope, and *h* if `G_fixture` exists |
| `list` | `--plan`, `--run`, `--plans` | Show measurements, or list the plans |

- **`cast --execute` drives real hardware.** Without it `cast` is a dry run that resolves the
  order, checks the board and touches nothing. See
  [§8](#8-stopping-safe-exit-interlock-head-state) for the interlock every real-motion command also
  needs.
- **`--no-drift-control`** omits the end-of-session repeat cast, which is what separates a genuine
  thickness trend from session drift.
- **`--seed`** (default 0) makes the assignment reproducible.
- **`--max-correlation`** is the |r| ceiling between level and channel index that `plan` designs
  under and `check` tests against. A confounded series exits **3**, distinct from a plain failure
  (1), so a script can branch on it.

Run `check` after casting, while a re-cast is still cheap.

---

## 17. `softae-equilibration`

Records σ(t) while the chamber is brought to condition, fits the relaxation, and derives the
conditioning hold time from the fit. This is an overnight bench run.

```bash
softae-equilibration plan --save plan.toml
softae-equilibration run --from-plan plan.toml --channels 1-16 --execute
softae-equilibration fit    --run <run_id>
softae-equilibration report --run <run_id> --tol-rel 0.02
```

`python -m softae.tools.equilibration` is the exact equivalent and is what the tool prints in its
own suggested commands. (Its `--help` epilog still says the console script is not installed in this
venv; it is. The recommendation to use the module form is unaffected.)

**`plan` and `run` share no state**, so **every design flag not repeated on `run` reverts to its
default.** Two answers: `plan --save plan.toml` writes the fully resolved design, defaults
included, and `run --from-plan plan.toml` executes it verbatim (a flag typed alongside
`--from-plan` still wins, but as a printed diff against the file, repeated in the thermal
confirmation); and `run --channels` is **mandatory** with no default, because a defaulted channel
set would energise exactly the channels a subset was chosen to exclude. `--from-plan` supplies it.
The list grammar is the one in [§5](#channel-and-id-lists); this tool sorts the channels.

Design flags appear on both `plan` and `run`, which is what makes a plan file replayable.
`--project` and `--mock` are available throughout; an empty `--project` is refused
([§5](#empty-values-and-the-project-directory)).

| Group | Flags | Decides |
|---|---|---|
| Design (`plan` + `run`) | `--channels`, `--temperatures`, `--legs`, `--rh`, `--rounds`, `--preset`, `--round-period-s`, `--measured-per-channel-s`, `--circuit-model`, `--electrode-l-cm` / `-t-cm` / `-w-cm`, `--thickness-method`, `--fixture` (plan only) | Which channels, which setpoints, how spectra become σ |
| Settling (`plan` + `run`) | `--settle on\|off`, `--settle-tol-rel`, `--settle-n-rounds`, `--settle-min-channels`, `--min-hold-first-s`, `--min-hold-s` | When a setpoint has been held long enough to stop |
| Execution (`run`) | `--from-plan`, `--execute`, `--yes`/`-y`, `--quiet`, `--telemetry-interval-s` | Whether hardware moves, and how loudly |
| Analysis (`fit`, `report`) | `--run` (req), `--relaxation-model`, `--tol-rel`, `--n-settle` | How σ(t) is fitted offline and which tolerance the verdict uses |

- **`--rounds` is a ceiling, not a count.** A setpoint stops as soon as σ has settled, the hold
  floor has elapsed, and the fitter's minimum rounds have run.
- **`--settle-tol-rel` must exceed the run's own noise floor**, or no hold length satisfies it and
  every setpoint runs to its ceiling. The run says so, per setpoint, when the criterion is
  unsatisfiable.
- **`--settle on|off`** rather than `--no-settle`, because a `store_true` cannot be written into a
  plan file and retyped from it. `off` restores fixed-count behaviour exactly.
- **`--execute` is what makes anything real.** Without it `run` opens nothing. `--yes` skips the
  thermal confirmation; `--quiet` drops only the live status line.
- **`--circuit-model` vs `--relaxation-model`.** The circuit model (e.g. `simpleSalt`) is fitted to
  each *spectrum* on `plan`/`run`; the relaxation model (e.g. `exponential`, or `none` for t_tol
  only) is fitted to *σ(t)* on `fit`/`report`. `--model` is a working alias on both, meaning
  whichever is right for that subcommand.
- **`-v` / `--verbose`** works on the top-level parser and on every subcommand, so `... -v run …`
  and `... run -v …` both take. It is genuinely noisy.

**Rig claim.** `run --execute` checks the rig lock **before its first prompt**, so you are never
asked to confirm a nine-hour heat on a rig someone else holds. It checks again after the thermal
confirmation (a prompt can stay open for minutes), then claims the rig before it opens the store,
so a refused run leaves no run row behind. The claim reads `tool:equilibration`, gains the run id
(`tool:equilibration:<run_id>`) once the run row exists, and is held for the whole run, from
connect to disconnect. If the claim cannot be renamed with the run id, one line says so and the run
proceeds under the bare `tool:equilibration` claim. If another process holds the rig, the tool prints who holds it and what to
do and exits **4**. `--mock` claims nothing and is never refused; a dry run (no `--execute`) opens
nothing and does not check.

| `run` exit | Meaning |
|---|---|
| 0 | Done, or a dry run |
| 1 | Failed: a bad design or plan file, instruments that would not open, an aborted or interrupted run |
| 2 | Declined at a prompt, or the rig not armed |
| 4 | Another process holds the rig; nothing written |

---

## 18. `softae-env`

A chamber hold that measures nothing: conditions a board at one humidity for a stated duration,
with a rig claim, a watchdog and a defined teardown. **One axis, deliberately** — there is no
`--temp` and no heater is driven; `softae-equilibration run` owns the temperature hold. Chamber
temperature is reported beside the humidity because one `get_TH` transaction returns both.

```bash
softae-env plan --rh 45 --duration-h 4                        # prints; opens nothing
softae-env hold --rh 45 --duration-h 4 --execute
softae-env hold --rh 45 --execute --yes --quiet > hold.log    # unattended, until signalled
softae-env hold --rh 45 --duration-s 600 --execute --mock
```

`python -m softae.tools.env_hold` is the exact equivalent and is currently the form that resolves
here — see the install-state note in [§5](#5-command-line-tools). `plan` and `hold` take the same
flags, so a plan becomes a run by changing one word and adding `--execute`.

| Flag | Default | Decides |
|---|---|---|
| `--rh PCT` | **required** | The setpoint; validated against the driver's own cap at `set_setpoint` time |
| `--duration-s S` / `--duration-h H` | Mutually exclusive; **both omitted ⇒ hold until signalled** | How long |
| `--execute` | off | **Without it nothing is opened** |
| `--yes` / `-y` | off | Skips the typed confirmation, with a printed acknowledgement |
| `--mock` | off | Simulated drivers recording to an isolated `<project>/mock` store; claims no rig |
| `--project PATH` | `[data] project_dir` | Where the run is recorded; empty is refused ([§5](#empty-values-and-the-project-directory)) |
| `--quiet` | off | Drops the heartbeat line only; plan, milestones and verdict still print |
| `--heartbeat-s S` | 300 | Seconds between heartbeat lines; watchdog sampling is independent of this |

**Three separate acts before anything actuates.** `hold` is a dry run unless `--execute` (without
it the tool prints the plan, says so, opens no instrument and creates no run row); then a typed
confirmation — the literal word `yes`, not `y` — stating the setpoint, the duration (or "until
interrupted") and that the humidifier will actuate unattended; and `--yes` for scripts, since on a
non-TTY the prompt reads end-of-input as a **decline** and exits 2.

**Rig claim.** A real hold claims the rig as `tool:env-hold:<run_id>`. If someone else holds it,
the tool refuses **before it opens anything** — the lock is checked before the store exists, so a
refusal leaves no run row behind — prints who holds it, and exits **4**. The usual holder is the
GUI, which claims the rig for its entire connected life, not only while a run executes: disconnect
in the GUI (or close it), then run the tool. `--mock` claims nothing and can neither be refused nor
lock out a real run.

**Watchdog.** The RH watchdog from `[safety]` is attached with the same thresholds every other
RH-watched run uses and writes durable alert rows to the DataStore. A sustained excursion, or a
sensor unreadable for the whole window, raises at CRITICAL on the console. **It does not stop the
hold.** Unreadable values render as `--` on the heartbeat line, never as `0.0` and never as a stale
number.

### Stopping a hold

Ctrl-C (and `SIGBREAK`) triggers the teardown:

1. The PID loop is stopped and the humidifier is left **purging dry** — duty at `out_min`, the same
   end state as the GUI park, so the chamber keeps its dry state over the ≈25 s until the Trinket's
   deadman shuts both valves. If the driver exposes no `safe_dry()`, the fallback zeroes the duty
   instead and says so.
2. The verdict prints **to stderr**, so `--quiet > hold.log` still shows on the terminal whether
   the humidifier came off:
   - `Humidifier DRY-PURGED: PID stopped, setpoint 0, duty held at <d> = dry air.` — success; gas
     is still flowing and that is deliberate.
   - `!! NO DRY PURGE -- THE HUMIDIFIER WAS ZEROED INSTEAD:` — hardware safe (PID stopped, duty 0,
     both valves shut), but the chamber collapses to room RH within tens of seconds.
   - `!!!! NO DRY PURGE WAS CONFIRMED, AND THE HUMIDIFIER'S STATE IS UNKNOWN:` — it may still be
     driving the setpoint. Check it at the rig.
3. The run row is finalized, the rig claim released, the instruments disconnected — in that order,
   because a disconnected driver can no longer be written to.

A **second** Ctrl-C during teardown reaches the default handler, because the handler uninstalls
itself.

| Exit | Meaning |
|---|---|
| 0 | A bounded hold reached its duration, or an until-signal hold was signalled |
| 1 | A bounded hold was interrupted early; or the driver refused (setpoint cap, comms, instrument error) |
| 2 | The confirmation was declined, including end-of-input on a non-TTY without `--yes` |
| 4 | The rig is held by someone else; nothing was opened |

Every path finalizes the run row as `done`, `interrupted`, `aborted` or `error`. An interrupted
until-signal hold exits 0 and still records `interrupted`. A hard-killed host (`SIGKILL`, End Task,
power cut, blue screen) runs no teardown, so the humidifier latches its last duty for the ≈25 s
deadman, not for hours.

---

## 19. `softae-eis-validate`

Adaptive EIS acquisition ships inert behind `[eis.scout] actuate`. It works scout-then-measure: the
configured baseline sweep runs first and *is* the measurement whenever the verdict is `ok`; only an
inadequate spectrum earns a second, wider sweep. This tool takes both arms on the same cell seconds
apart at one held condition, and is the only shipped route that can say GO or NO-GO on the adaptive
path.

```bash
softae-eis-validate run \
  --channels 18-32 \
  --rh-setpoint-pct 20 --temp-setpoint-c 25 \
  --validation-name adaptive-2026-09 \
  --settle-criterion both --settle-rate-tol-dec-per-h 0.05

softae-eis-validate report --validation-name adaptive-2026-09
```

`--channels`, `--rh-setpoint-pct`, `--temp-setpoint-c` and `--validation-name` are **required with
no defaults**. `python -m softae.tools.eis_validate` is the exact equivalent — see the install-state
note in [§5](#5-command-line-tools). `--dry-run` prints the plan and projection and runs nothing;
`--mock` uses a grid-aware synthetic backend that never prompts, never arms and never emits a GO.
Without `--project`, `run --mock` writes to the `mock` subfolder of `[data] project_dir`, never to
the production store, and `--resume` and the closing report read the same place; `report --mock`
reads it afterwards. A named `--project` is used as given, `--mock` or not. `--project` on `run`
and `report` follows [§5](#empty-values-and-the-project-directory).

**Resolving window.** `Extended`, the default reference, reaches 1.351 Hz, so its arc closes only
for an apex above ~13.5 Hz; below that its `R1` is an extrapolation. `Long` (0.5 Hz) lowers that
edge to ~5 Hz and `Longest` (228 mHz) to ~2.3 Hz. The baseline grid (6.475 Hz on the shipped
`Quick` preset) returns `ok` for any apex above 64.75 Hz, and on `ok` the two arms are
byte-identical. So with the defaults the experiment resolves **only apexes in 13.5–65 Hz**: above
it a cell is CONTROL, below it UNRESOLVED, and neither carries information about the decision. The
**setpoint** is the lever that decides how many cells land in that window; the channel count is
not. The run prints its own apex histogram before every refusal.

**End state and unheated running.** A park drives the heater to its safe setpoint and suspends
anti-clog purging, so `--resume` **always** re-runs the full approach and settle gate before a
single sweep; no flag skips it. `--end-state hold` holds temperature and **cannot** hold humidity
(the Trinket wants a continuous heartbeat with a ≈25 s deadman), so the run prints the exact
`softae-env` command that takes the axis over, and it must be started inside that window.
**A `--temp-setpoint-c` at or below 10 °C is a condition, not a target**: this rig has a heater and
no chiller, so 10 °C means *stop heating* — the temperature approach is skipped and the hold watch
grades against where the board started. Do **not** widen `--tolerance-c` to get past an unreachable
setpoint; that loosens the over-temperature gate for the whole run.

| Group | Flags | Decides |
|---|---|---|
| Condition | `--rh-setpoint-pct`, `--temp-setpoint-c`, `--rh-tolerance-pct`, `--tolerance-c`, `--rh-approach-timeout-s`, `--temp-approach-timeout-s`, `--approach-dwell-s` | Where the chamber goes, and when it counts as arrived |
| Settling | `--settle`, `--settle-tol-rel`, `--settle-criterion`, `--settle-rate-tol-dec-per-h`, `--settle-max-rounds`, `--settle-max-hold-s`, `--rh-stability-pct`, `--soak-h` | When the board has stopped moving, and what to do if it has not |
| Survivors | `--survivors`, `--min-treatment`, `--max-consecutive-failures` | Whether a partial board may proceed, and what it may conclude |
| Measurement | `--channels`, `--baseline`, `--reference-preset`, `--order`, `--max-follow-ups`, `--drift-check`, `--retries` | Which cells, which grids, how pairs are sequenced |
| End state | `--end-state`, `--resume`, `--yes`, `--project`, `--out`, `--dry-run`, `--mock` | Whether hardware moves, and what is left behind |
| `report` | `--validation-name`, `--project`, `--mock`, `--out`, `--min-treatment` | Which store is read (`--mock`: the mock subfolder) and what is concluded |

| Flag | Default | Note |
|---|---|---|
| `--settle-criterion` | `deviation` | `both` routes on deviation and reports the rate beside it |
| `--settle-tol-rel` | `0.10` | Relative deviation of σ from its own window mean; dimensionless, **not** %RH. The run refuses above `0.50` |
| `--settle-rate-tol-dec-per-h` | `0.05` | Decades of σ per hour. Required by `--settle-criterion rate` and `both`; the run refuses above `0.5` |
| `--settle-max-rounds` | `14` | The ceiling in **rounds**, the unit every criterion reads |
| `--settle-max-hold-s` | derived | From `--settle-max-rounds` × the **achieved** round period (sweep block plus sleep). A typed value wins and is announced as an override |
| `--rh-stability-pct` | `1.5` | How far per-round RH **medians** may span across the judged window. `0` or `off` disables the gate. Not `--rh-tolerance-pct`, which judges only the approach |
| `--survivors` | `off` | Needs `--settle-criterion rate` or `both` |
| `--max-consecutive-failures` | derived | `3` under `--survivors off`; the board size under `--survivors on`, where a dropped cell's failures stop counting |
| `--approach-dwell-s` | `600` | Seconds each axis must stay in band before it counts as arrived; `0` restores first-in-band-poll behaviour |
| `--rh-approach-timeout-s` / `--temp-approach-timeout-s` | `5400` / `1800` | Ceilings, not expected durations |
| `--soak-h` | `0` | **Hours**, not seconds. The settle gate proves the rig stopped moving; the soak is the sample's own equilibration. Settle time counts against it |
| `--reference-preset` | `Extended` | Pass **`Long`** or **`Longest`** to widen the resolving window, at a longer reference sweep. Preset lookup ignores case (`longest` works); a name matching no preset logs `eis_preset_unknown` and falls back to built-in defaults |
| `--baseline` | the modality's configured preset | Not a literal |
| `--order` | `ref-first` | `alternate` is a diagnostic, not a design element |
| `--max-follow-ups` | `1` | 1 validates what ships; >1 is exploratory |
| `--min-treatment` / `--drift-check` | `6` / `3` | Cells that must land in the resolving window; cells re-measured at the end of the block |
| `--end-state` | `park` | `hold` keeps temperature only |

**`--survivors on` changes what the run may conclude**, not how long it waits. At the ceiling it
partitions instead of refusing: cells the rate criterion certified quiet proceed, cells that could
not be *judged* are dropped with a recorded reason, and cells **proven** to be moving still refuse.
Every number a survivor run produces is conditional on settling — fine for "does the scout resolve
the arc?", wrong for any hold-time or objective number. Two details trip people up: the RH preroll
runs under `--settle-criterion rate` and under `both --survivors on`, but **not** under plain
`both`; and under `both --survivors on` the detection-floor refusal fires only when *no* cell
certified quiet.

**Watching a run.** It publishes `events.jsonl` and `conditions.json` in
`<project>/runs/<run_id>/`, and the rig claim's `log_path` names that directory. The per-round
`settle_round` record carries per-channel deviations, participating cells, the achieved RH spread,
and under a rate criterion the per-channel standard error, relative residual, upper bound and the
window's detection floor. **σ itself is deliberately absent from the stream.** Raw settle sweeps
are persisted under `eis/` tagged as the `settle` arm and excluded from every reader unless asked
for.

**Reading the report.** `report --validation-name <name>` re-evaluates the pre-registered rule over
whatever has been persisted. Every measurement row carries a `hold_certified` stamp:

| Value | Meaning |
|---|---|
| `settled` | The whole board was certified quiet before the arms ran |
| `survivors` | A partitioned settle phase certified this cell quiet; others were dropped |
| `dropped_moving` | Dropped: proven to be still moving |
| `dropped_unevaluable` | Dropped: could not be judged either way |
| `disabled` | `--settle off` — no gate ran |
| `pre_settle` | A settle sweep taken before the gate spoke; never an experiment arm |

Only a board-level `settled` licenses a verdict. A survivor run is not `settled` at board level.
Under `--settle off` every row is stamped `disabled` and the outcome is **WITHHELD**, announced in
the projection before the run starts; a `--mock` run is WITHHELD for the same reason. Uncertified
rows keep their numbers in every accuracy table but lose their anonymity: marked `(uncertified)`
wherever they print, counted beside every criterion computed over them, and partitionable offline
off `payload["cells"][*]["stillness_certified"]`.

**A run that ends in `ceiling` has measured nothing.** Read the per-round table and the apex
histogram before changing any flag; both print on every refusal and both are built from sweeps that
were taken anyway.

---

## 20. Adding a measurement modality

The campaign path performs exactly one lookup (`get_modality(spec.measurement.modality)`), so a new
stream registers in one place.

```python
from softae.core.modality_registry import Modality, ModalityDisplay, register_modality

register_modality(Modality(
    name="my_stream",
    build_measure_step=...,  # (channel, spec) -> the per-channel step, or None
    router_factory=...,      # () -> the router that persists what comes back
    objectives={},           # what the optimizer may be told; may be empty
    prepare_run=...,         # runs once before any measure step (EIS writes .mscr here)
    display=ModalityDisplay(display_name="My Stream"),
))
```

- **Registration is an explicit call, never an import side effect**, so the set of available
  modalities does not depend on import order.
- **An analysis-only stream is first-class.** `objectives = {}` is legitimate. Tagging its steps
  `measurement = "image"` (anything but `primary`) keeps it out of the loop-closure predicate.
- **The sample spine comes for free.** Any step carrying `tags["channel"]` inherits its
  `sample_uuid`.

A worked example ships in `src/softae/analysis/image/`, built with no edit to `core/`,
`workflows/`, `analysis/eis/` or `drivers/`.

*(coming soon)* Three edges are built but not reachable from a shipped campaign:

| Not yet | Why |
|---|---|
| Running the `image` modality | `register_image_modality()` is deliberately not called at startup; one line of `core/` wiring is left open |
| A `measurements` row for a non-EIS capture | The write path is still EIS-typed and readers do not filter on `modality`, so an image row would surface to the Analysis browser as a spectrum with NULL fields. The payload self-links via its `attrs` meanwhile |
| A modality-neutral router contract | `ResultRouter` / `RouterContext` still live inside `analysis/eis/`; a second modality duck-types rather than importing the EIS package |

---

## 21. Documentation site

```powershell
pip install -e ".[docs]"    # mkdocs-material + mkdocstrings
mkdocs serve                # live preview at http://127.0.0.1:8000
mkdocs build                # static site in site/
```

API reference pages are auto-generated from docstrings by `mkdocstrings[python]`. Adding or
renaming a public module requires a corresponding stub in `docs/api/`.

---

*Revised 2026-09-21 against the working tree at 7e445f5 (audit: docs/SubAgent docs/user_guide_rev1_audit.md).*
