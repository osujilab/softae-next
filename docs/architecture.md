# Architecture

This page provides a compact structural view of `softae-next` module relationships and workflow execution control flow.

## Module Dependency Diagram

```mermaid
graph TD
    CFG[config.loader]
    ERR[errors]
    SRV[server.manager]
    DRV[drivers.*]
    PIEZO_DRV[drivers.async_piezo / drivers.mock_piezo]
    PIEZO_PROTO[core.piezo_protocol]
    CORE[core.data_store]
    FORM[core.formulation]
    DEP[core.deposition]
    WF_MODEL[workflows.workflow_model]
    WF_PARSE[workflows.workflow_parser]
    WF_EXEC[workflows.workflow_executor]
    LOOP[core.autonomous_loop]
    OPT[optimizers.*]
    ANL_EIS[analysis.eis_data]
    ANL_FIT[analysis.circuit_fitting]
    GUI_APP[gui.app]
    GUI_MAIN[gui.main_window]
    GUI_TABS[gui.tabs.*]
    GUI_WIDGETS[gui.widgets.*]
    DEP_APP[gui.deposition_app]
    DEP_PANEL[gui.widgets.deposition_panel]
    DEP_FRAC[gui.widgets.deposition_fractions]
    FORM_PANEL[gui.widgets.formulation_panel]
    FORM_IO[gui.widgets.formulation_io]
    CAT_BASE[gui.widgets.catalog_editor_base]
    CAT_MGR[gui.widgets.catalog_manager]
    CAT_BROWSE[gui.widgets.catalog_browser]
    WORKER[gui.widgets.worker_thread]
    DAEMON[gui.daemon_runner]
    DATA_CSV[(data/*.csv catalogs)]

    COMM[tools.commission hub]
    COMM_COMMON[tools.commission_common]
    COMM_ROWS[tools.commission_rows]
    COMM_RUN[tools.commission_run]
    COMM_REC[tools.commission_records]
    TOOLS_PKG[tools helpers: run_finalizer, logging flags]
    BB_CLI[tools.board_baseline]
    BB_RPT[tools.board_baseline_report]
    BREG[core.board_registry]
    BB_ANL[analysis.eis.board_baseline]
    BB_WF[workflows.board_baseline]
    WF_COMM[workflows.commissioning]
    CAL[analysis.eis.calibration]
    CAL_DERIVE[analysis.eis.calibration_derive]
    POLICY[analysis.eis.policy]
    CHSPEC[core.channel_spec]
    PROJARG[core.project_arg]
    HW[core.hardware_safety]
    RIG[core.run_lock / core.rig_session]
    DEP_STEPS[core.deposition_steps]
    LAUNCH[gui.widgets.calibration_launcher]
    JQ[gui.widgets.jumper_question]
    WF_CLI["workflows.__main__ (softae-run)"]
    CCELL[tools.c_cell]
    REGB[tools.regime_b_replay]
    THICK[tools.thickness]
    OBS[analysis.eis.observation]
    REPORT[analysis.eis.report]
    ADMIT[analysis.eis.admission]
    ENGINE[analysis.eis.engine]
    DROPCAST[core.dropcast]

    CFG --> DRV
    CFG --> PIEZO_DRV
    CFG --> GUI_APP
    ERR --> SRV
    ERR --> DRV
    PIEZO_PROTO --> PIEZO_DRV
    ERR --> WF_EXEC
    SRV --> DRV
    SRV --> PIEZO_DRV

    WF_PARSE --> WF_MODEL
    WF_EXEC --> WF_MODEL
    WF_EXEC --> SRV
    WF_EXEC --> CORE
    WF_EXEC --> PIEZO_DRV
    WF_EXEC --> ANL_EIS
    WF_EXEC --> ANL_FIT

    FORM -- ElutionResult --> DEP

    LOOP --> OPT
    LOOP --> WF_EXEC
    LOOP --> CORE

    GUI_APP --> SRV
    GUI_APP --> GUI_MAIN
    GUI_MAIN --> GUI_TABS
    GUI_MAIN --> GUI_WIDGETS
    GUI_TABS --> SRV
    GUI_TABS --> CORE
    GUI_TABS --> WF_EXEC
    GUI_TABS --> ANL_EIS
    GUI_TABS --> ANL_FIT
    GUI_WIDGETS --> FORM

    DEP_APP --> DEP_PANEL
    DEP_FRAC -. helper .-> DEP_PANEL
    DEP_PANEL --> FORM
    DEP_PANEL --> DEP

    CFG -- data_root --> FORM_PANEL
    GUI_TABS -- catalog edit --> FORM_PANEL
    FORM_IO -. helper .-> FORM_PANEL
    CAT_BASE -- mixin --> FORM_PANEL
    CAT_BASE -- mixin --> CAT_MGR
    FORM_IO -. helper .-> CAT_BASE
    CAT_MGR --> FORM
    CAT_MGR -- save --> DATA_CSV
    FORM_PANEL --> FORM
    FORM_PANEL -- save --> DATA_CSV
    CFG -- data_root --> DEP_APP
    DATA_CSV -- load --> DEP_APP

    GUI_MAIN -- "11. Catalogs tab" --> CAT_BROWSE
    GUI_MAIN -- "12. Deposition tab" --> DEP_PANEL
    GUI_MAIN -- "Catalogs menu / Edit" --> CAT_MGR
    CAT_BROWSE -- reload --> DATA_CSV
    CAT_MGR -- catalogs_changed --> GUI_MAIN

    WORKER -- base of pollers --> GUI_WIDGETS
    DAEMON -- mixin --> GUI_TABS

    COMM --> COMM_COMMON
    COMM --> COMM_ROWS
    COMM --> COMM_RUN
    COMM --> COMM_REC
    COMM --> CAL
    COMM --> POLICY
    COMM --> WF_COMM
    COMM --> CHSPEC
    COMM --> TOOLS_PKG
    COMM_ROWS --> COMM_COMMON
    COMM_ROWS --> CAL
    COMM_ROWS --> CHSPEC
    COMM_RUN --> COMM_COMMON
    COMM_RUN --> CAL
    COMM_RUN --> WF_COMM
    COMM_RUN --> HW
    COMM_RUN --> TOOLS_PKG
    COMM_REC --> COMM_COMMON
    COMM_REC --> CAL
    COMM_REC --> CHSPEC
    COMM_REC --> TOOLS_PKG
    COMM_COMMON --> CHSPEC
    COMM_COMMON --> PROJARG
    COMM_COMMON -. lazy .-> CFG
    COMM_COMMON -. lazy .-> CORE

    BB_CLI -- re-exported helpers --> COMM
    BB_CLI --> BREG
    BB_CLI --> BB_RPT
    BB_CLI --> BB_WF
    BB_CLI --> HW
    BB_CLI --> CHSPEC
    BB_CLI --> TOOLS_PKG
    BB_CLI -. lazy .-> RIG
    BB_CLI -. lazy .-> WF_EXEC
    BB_RPT --> BB_ANL
    BB_RPT --> BREG
    BB_RPT --> CHSPEC
    BB_WF --> BB_ANL
    BB_WF --> BREG
    BB_WF --> CAL_DERIVE
    BB_WF --> DEP_STEPS
    BB_WF --> WF_MODEL
    BB_ANL --> CAL_DERIVE

    LAUNCH --> JQ
    LAUNCH -- EXIT_DECLINED, _r19_warning --> COMM
    LAUNCH --> CAL
    LAUNCH --> RIG
    JQ --> POLICY
    GUI_WIDGETS -. includes .-> LAUNCH
    GUI_WIDGETS -. includes .-> JQ

    WF_CLI --> WF_PARSE
    WF_CLI --> WF_EXEC
    WF_CLI -. lazy .-> RIG
    CCELL --> CHSPEC
    THICK --> CHSPEC
    REGB -- _parse_channels --> CCELL
    CCELL --> PROJARG
    THICK --> PROJARG
    REGB --> PROJARG
    PROJARG -. lazy .-> CFG
    CORE -- sigma_observation, bound_provenance, calibration_identity, calibration_json --> OBS
    CORE -- HEADROOM_REGIME_B --> REPORT
    OBS -- CALIBRATION_STATES, headroom sources --> REPORT
    ENGINE -- apply_conductance_check, judgement_of, not_judged_sigma --> ADMIT
    ADMIT -- SigmaReport, NOT_JUDGED, headroom sources --> REPORT
    ADMIT -. lazy U_SHAPE_REASONS .-> OBS
    DROPCAST --> CHSPEC

    AUTOWIRE[core.autonomous_wiring]
    ADOPT[core.campaign_adopt]
    RSUM[core.run_summary]
    RSUM_RENDER[core.run_summary_render]
    RSUM_SRC[core.run_summary_sources]
    RSUM_CLI["tools.run_summary (softae-run-summary)"]
    AUTOWIRE -- write_run_summary_safely --> RSUM
    ADOPT -- write_run_summary_safely --> RSUM
    RSUM --> RSUM_RENDER
    RSUM --> RSUM_SRC
    RSUM_CLI --> RSUM

    CAMP_CLI["tools.campaign (softae-campaign)"]
    ADOPT_PLAN[core.campaign_adopt_plan]
    ADOPT_CLI["tools.campaign_adopt (python -m)"]
    HC[core.campaign_handcast]
    HC_PLAN[core.campaign_handcast_plan]
    HC_ANNEAL[core.campaign_handcast_anneal]
    HC_SHEET[core.handcast_sheet]
    HC_COMP[core.handcast_composition]
    HC_CLI["tools.campaign_handcast (softae-campaign-handcast)"]
    LTEMP[core.launch_temperature]
    HEADLINE[core.head_line]
    LJUMP[core.launch_jumper]
    RSUM_CLI -- exit codes --> CAMP_CLI
    ADOPT --> AUTOWIRE
    ADOPT --> ADOPT_PLAN
    ADOPT_PLAN --> AUTOWIRE
    ADOPT_CLI --> ADOPT
    ADOPT_CLI -- exit codes, head and temperature prompts --> CAMP_CLI
    HC --> ADOPT
    HC --> ADOPT_PLAN
    HC --> HC_PLAN
    HC --> HC_ANNEAL
    HC --> HC_SHEET
    HC_ANNEAL --> ADOPT
    HC_ANNEAL --> HC_PLAN
    HC_PLAN --> HC_SHEET
    HC_PLAN -. lazy .-> ADOPT_PLAN
    HC_SHEET --> HC_COMP
    HC_CLI --> HC
    HC_CLI --> HC_PLAN
    HC_CLI --> HC_SHEET
    HC_CLI --> ADOPT
    HC_CLI --> ADOPT_CLI
    HC_CLI --> CAMP_CLI
    CAMP_CLI --> HEADLINE
    CAMP_CLI -. lazy .-> LTEMP
    ADOPT_CLI -. lazy .-> LTEMP
    DRV -- PRIME_EVENT --> HEADLINE
    GUI_WIDGETS -- head_check_dialog --> HEADLINE
    GUI_APP -. lazy .-> HEADLINE
    HEADLINE -. lazy .-> HW
    HEADLINE -. lazy .-> RIG
    LTEMP -. lazy .-> HW
    LTEMP -. lazy .-> RIG
    AUTOWIRE --> LJUMP
    ADOPT --> LJUMP
    CAMP_CLI -. lazy .-> LJUMP
    ADOPT_CLI -. lazy .-> LJUMP
    JQ -. lazy .-> LJUMP
    GUI_TABS -. lazy .-> LJUMP
    LJUMP --> POLICY
    LJUMP -. lazy .-> BB_WF
```

**Commissioning and board baseline (added 2026-12-03).** The diagram's other nodes are package families; this cluster goes down to individual modules because the 2026-12-03 split (`76c3d56`) is a module-level structure. Edges come from the `import` statements. Notes:

- `tools.commission` is the hub and the `softae-commission` entry point; the four siblings never import it (a sibling importing the hub under `python -m softae.tools.commission` would see the hub as `__main__`), so every edge between them runs hub to sibling, or sibling to `commission_common`. The hub also re-exports sibling names that tests and `tools.board_baseline` import or patch through it.
- `core.board_registry` has **no** `softae` imports (standard library `sqlite3` only), so it is a leaf; `analysis.eis.board_baseline` depends only on `calibration_derive`.
- Dotted `lazy` edges are imports inside function bodies, not at module load.
- Further lazy imports are omitted for readability: `analysis.eis_data` from `commission_common` and `commission_records`, `workflows.commissioning` from `commission_rows`, `core.eis_scripts`, `config.loader`, `drivers.factory` and `workflows.workflow_executor` from `commission_run`, and `config.loader`, `drivers.factory` from `board_baseline`.

**Channel lists, the rig claim and floor provenance (added 2026-12-03, landed in `2a56b53`; the 2026-12-04 additions are marked and landed in `2047c59` and `c07b94e`; the 2026-12-05 addition is marked and landed in `3ff994c`).** Edges checked against the `import` statements in the working tree:

- **One list parser.** `core.channel_spec.parse_channel_spec` now serves every command-line `--channels`, `--ids` and `--declare-ids`: `commission_common` (whose `_parse_or_refuse` the commission siblings and `tools.board_baseline` use), `tools.c_cell` (whose `_parse_channels` `tools.regime_b_replay` imports) and `tools.thickness`. `max_ch=None` serves measurement ids. `tools.equilibration` and `tools.eis_validate` already used it and are not drawn. *2026-12-04:* `core.dropcast.parse_int_spec` (the `dropcast_sweep` recipe's `wells` and `pumps`) now wraps it too, in written order, wells bounded by the PCB's electrode count; no private copy remains. A repeated well or pump index (including overlapping ranges such as `1-3,3-5`) is refused, not collapsed: a repeated pump index used to send that pump two dispense commands per cast unflagged.
- **Empty values (2026-12-04).** `commission._cmd_derive` refuses an empty `--declare-ids` or `--channels` through `commission_common._given_but_empty`.
- **One project-directory rule (2026-12-04, second wave, landed in `c07b94e`).** `core.project_arg` holds the rule for `--project` / `--project-dir`: absent takes the tool's default, a given value is used stripped, a blank one raises `BlankProjectError` (a `ValueError`). `given` applies the rule; `resolve` adds the default (`[data] project_dir`, its `mock` subfolder under `mock=True`; `config.loader` imported lazily, after the blank check); `given_or_exit` prints the one stderr line and raises `SystemExit(code)`. *2026-12-07 (landed in `98c3154`):* `mock_subdir` (`<project>/mock`, which `default_project(mock=True)` now calls) is used by `tools.campaign._refuse_mock_into_production`, `gui.campaign_launch.campaign_run_argv` and `core.rejected_launch`; `same_project` (one directory after `~`, `.`, case and `samefile`) by the refusal only. No new node-level edge is drawn. Two layers: each tool's `main` calls `given_or_exit` first after `parse_args` (exit 1, or 2 in `tools.campaign`, `tools.measurability_sweep` and `core.final_check`), and the store site calls `resolve` or `given`, so a direct caller gets the exception, never a store in the current directory. `commission_common` (`_project_given_but_empty`, `_open_store`, `_default_project`) delegates to it with its messages unchanged. Drawn: `commission_common`, `tools.c_cell`, `tools.thickness`, `tools.regime_b_replay`. Not drawn, importing it at module load: `tools.campaign`, `tools.eis_validate`, `tools.equilibration`, `tools.measurability_sweep`, `tools.shadow_review`, `core.rejected_launch`; inside functions: `tools.env_hold`, `tools.eis_validate_report`, `tools.shadow_rehearse`, `core.final_check`, `gui.campaign_launch`. No `args.project or <default>` resolution remains in these tools.
- **Rig claim coverage.** `tests/test_rig_claim_coverage.py` scans every `create_manager(` call site under `src/softae/`: 12 sites, 3 mock-only and 9 claimed, and its known-gap list is empty. `workflows.__main__` claims through `core.rig_session.held_rig_session` (lazy import) before `connect_all`, before the experiment log file exists, and exits 4 when the rig is held; `tools.equilibration` peeks before its first prompt and claims before `_open_store`.
- **Floor provenance.** `core.data_store` imports `bound_provenance` from `analysis.eis.observation`, the same reader that fills `SigmaObservation.provenance`, so a `fit_results` row and a campaign's `observation_json` record one reading. `SpectrumReport` gained `headroom` and `headroom_source` (`analysis.eis.report`), set by `engine.analyze_spectrum` to the decision that set the label. Six nullable `fit_results` columns (`floor_source`, `floor_z_lookup_ohm`, `ceiling_basis`, `ceiling_f_hz`, `ceiling_eps_deg`, `ceiling_reason`) are added by `_migrate_bound_provenance_columns` on first open; no backfill and no new schema epoch. `floor_source` takes one of `observation.FLOOR_SOURCES`: `sweep` (all surviving points), `regime_a_plateau` (taken regime-A route), `regime_b` (regime-B route decided; no phase floor, floor fields empty), `none` (report read, no floor decision), `unlabelled` (decision carried without a source); NULL or an absent key is not recorded.
- **Calibration identity (2026-12-04).** `engine.analyze_spectrum` resolves the fixture calibration once (`_calibration_in_force`), hands that one set to both the envelope and the fixture correction, and stamps the report with `calibration_state`, `calibration_hash` and `calibration_stale_reason`. `calibration_state` takes one of `report.CALIBRATION_STATES`: `applied` (a current set was used; the hash is its `hardware_hash`), `stale` (a set is on file but its hardware hash moved, so its constants were dropped; the hash is the dropped set's and the reason says why), `none` (looked for, none on file), `not_consulted` (legacy engine, or a caller supplying both envelope and correction). `observation.calibration_identity` is the single reader; it returns all three NULL (not recorded) unless the state is in that set, and `core.data_store` writes the three into `fit_results` (`calibration_state` added by `_migrate_calibration_state_column`; nullable, no backfill, no new schema epoch). `phase_headroom` is stored NULL when `floor_source = regime_b`, and a decision holding no floor number (gated engine with no cell) reads `floor_source = none`. GUI save paths (`gui.tabs.tab_manual`, `gui.tabs.tab_analysis` through `gui.widgets.eis_visualizer_widget.fit_entry`, which parks the report on the entry) pass the report as `provenance=`, as the router does; no new import edge. *2026-12-05:* `SigmaObservation` carries the same identity as `calibration` (`observation.sigma_observation`; `merge_calibrations` and `replicate_mean` for replicates, imported lazily by `core.autonomous_wiring`), and `core.data_store` writes it into each campaign well's `observation_json` through `calibration_json`, the one new name on the drawn edge. `core.autonomous_wiring` also imports `core.rig_session` lazily to stamp `provenance.json` with `rig.simulated`; it already imported `core.run_lock`, so no new node-level edge.

**Per-run anneal override (2026-12-07, landed in `d9707ca`).** Not drawn: none of the modules involved is a node in the diagram. New module `core.anneal_override` is the one calculation of an anneal phase's effective cure (`effective_cure`, `anneal_record`) and the load-time setpoint check (`cure_setpoint_limits`, `cure_limit_problems`). Edges checked against the `import` statements in the working tree:

| Direction | Module | Imported | When |
|---|---|---|---|
| It imports | `core.run_plan` | `CURE_OVERRIDE_PARAMS`, `PhaseKind`, `RunPhase`, `_minutes` | Module load |
| It imports | `core.deposition_recipe` | `anneal_timeout_s` | Lazy, in `effective_cure` |
| It imports | `config.loader`, `drivers.contracts` | `safety()`, `instruments()`; `temp_setpoint_limits` | Lazy, in `cure_setpoint_limits` |
| Imported by | `core.final_check` | `effective_cure` (the Sequence section's cure row) | Lazy |
| Imported by | `core.run_provenance` | `anneal_record` (the `anneal` block, schema 3) | Lazy |
| Imported by | `core.campaign_spec_io` | `cure_limit_problems` (`spec_from_dict`) | Lazy |

`core.run_plan` gains `CURE_OVERRIDE_PARAMS` (file key to driver key) and `RunPhase.cure_overrides()`, which `core.deposition_recipe` writes over the task's params before deriving the step's time limit, and which `effective_cure` repeats on the same objects; `core.campaign_spec_run_plan` decodes and encodes the two new keys from the same table. No new node-level edge.

**Value admission (2026-12-09).** New module `analysis.eis.admission`: the record-only lowest-frequency conductance check (`apply_conductance_check`) and the "not judged" outcome for bad-data regime U (`judgement_of`, `not_judged_sigma`, `note_not_judged`). `analysis.eis.engine` is drawn as a node for this edge only; its other imports are not drawn. Edges checked against the `import` statements, 2026-12-09:

| Direction | Module | Imported | When |
|---|---|---|---|
| It imports | `analysis.eis.report` | `HEADROOM_REGIME_A_PLATEAU`, `HEADROOM_SWEEP`, `NOT_JUDGED`, `SigmaReport` | Module load |
| It imports | `analysis.eis.regime_route` | `regime_a_estimates` | Lazy, in `_check_for` (route-A value) |
| It imports | `analysis.eis.observation`, `analysis.eis.regime` | `U_SHAPE_REASONS`; `U` | Lazy, in `is_not_judged` |
| Imported by | `analysis.eis.engine` | `CHECK_NOT_APPLICABLE`, `apply_conductance_check`, `judgement_of`, `not_judged_sigma`, `note_not_judged` | Module load |

`analysis.eis.gates` now imports `headroom_numerator`, `DEFAULT_HEADROOM_WINDOW` and the `Z_LOOKUP_*` tokens from `analysis.eis.report` lazily, so the `phase_noise_extrapolated` gate looks the floor up at the same reading point as the label. `core.data_store` gains no import edge: it reads the new columns through `observation.bound_provenance`, already drawn.

**Run summary (2026-12-11, landed in `39fade9`).** Reads a finished campaign run's stored records and writes `run_summary.md` / `run_summary.csv` beside the raw data; no DataStore write. `core.run_summary` collects and writes (`write_run_summary_safely` is the hook entry, never raises `Exception`), `core.run_summary_sources` holds the read-only readers, `core.run_summary_render` the Markdown/CSV formatting. Both campaign finish paths call it as the last statement of their outer `finally`, after the rig claim is released; `tools.run_summary` is the regeneration CLI and shares the exit codes of `tools.campaign`. The catalog gains an optional `Chemical.label` (`core.formulation`), which the render step reads for composition column headers. Edges checked against the `import` statements in the working tree: the two finish paths import `write_run_summary_safely` at module load and call it from the `finally`; `run_summary_render` imports `RunSummary` / `WellSummary` for type checking only (no runtime edge back) and `core.composition_axes._slug`; `core.formulation` is imported lazily.

**Campaign launch, adoption and hand cast (2026-12-10 to 2026-12-16; landed in `7041d77`, `24b81a6`, `fe1f700`, `f1305ec`, `71f0ebf` and `01aef8c`).** Edges checked against the `import` statements at `01aef8c`; solid edges are module-load imports, dotted `lazy` edges imports inside functions.

- `core.campaign_adopt` settles and reads the cast wells of an interrupted run on `core.autonomous_wiring`'s settle machinery; `core.campaign_adopt_plan` is its planning half (`plan_adoption`). `tools.campaign_adopt` is the command line (`plan`, `run`; no console script, run as `python -m softae.tools.campaign_adopt`) and reuses `tools.campaign`'s exit codes, head registration and `--measure-temp-c` flag rather than repeating them.
- Hand cast: `core.handcast_sheet` loads and validates a cast sheet, with compositions from `core.handcast_composition`; `core.campaign_handcast_plan` plans the registration run and its Final Check; `core.campaign_handcast` registers the wells and reads them through `core.campaign_adopt`; `core.campaign_handcast_anneal` holds the anneal core. `tools.campaign_handcast` imports helpers from both `tools.campaign_adopt` and `tools.campaign`, so the three command-line modules form a one-way chain: `campaign_handcast` to `campaign_adopt` to `campaign`.
- `core.head_line` (drive the dispenser-head line low before the head question) and `core.launch_temperature` (read the stage and choose the measurement setpoint) import `core.hardware_safety` and `core.run_lock` lazily, which skip them on a real rig that is not armed or is held by another process. `drivers.async_syringe` imports only the event name `PRIME_EVENT` from `core.head_line`; `gui.app` (lazily) and `gui.widgets.head_check_dialog` call the prime.
- `core.launch_jumper` (`01aef8c`) asks whether RE is tied to CE, takes `--re-tied` / `--re-untied` in place of the prompt, records the answer as the `re_connection_declared` event and supplies the `re_connection` label stamped on every spectrum. `core.autonomous_wiring` and `core.campaign_adopt` import it at module load; `tools.campaign`, `tools.campaign_adopt`, `gui.widgets.jumper_question` and `gui.tabs._campaign_handover` lazily, as do `core.final_check` (the Reference electrode section) and `gui.campaign_launch`, which are not nodes. It imports `analysis.eis.policy` (`RE_STATES`) at module load and `workflows.board_baseline` lazily.
- Not drawn: imports of modules that are not nodes (for example `core.campaign_events`, `core.campaign_spec_io`, `core.run_plan`, `core.anneal_override`); the command-line modules' `core.project_arg` imports (as for `tools.campaign` above); and the remaining lazy imports of these modules (for example `core.run_lock`, `core.shutdown`, `core.data_store`, `drivers.factory`, `workflows.*`, `core.formulation`).

## Workflow Execution Flowchart (DAG-Tier Executor)

```mermaid
flowchart TD
    A[Load Workflow YAML or JSON] --> B[Parse into Workflow model]
    B --> C[Build DAG from steps and dependencies]
    C --> D[Topologically group into tiers]
    D --> E[For each tier: dispatch eligible steps]
    E --> F{Step success?}
    F -->|Yes| G[Record result and provenance]
    F -->|No| H{Retries left?}
    H -->|Yes| I[Retry step with timeout]
    I --> F
    H -->|No| J[Mark failed and apply failure policy]
    G --> K{More tiers?}
    J --> K
    K -->|Yes| E
    K -->|No| L[Run teardown and finalize run]
    L --> M[Optional EIS auto-route to DataStore]
    M --> N[Emit completion state]
```

## EIS gate cascade — Front 1 / Front 2

`analysis.eis.gates` decides whether an impedance spectrum is admissible *before* a conductivity is extracted from it. The cascade runs in three stages, with fixture correction and the circuit fit interleaved between them, because each stage asks a question the previous stage's data could not answer.

```mermaid
flowchart TD
    A[Raw instrument record: f, Z] --> B["FRONT1_PRE_CORRECTION — 6 gates"]
    B --> C{block_spectrum?}
    C -->|Yes| R[Reject: correction and fit both skipped]
    C -->|No| D[Apply fixture correction]
    D --> E["FRONT1_POST_CORRECTION — 8 gates, incl. topology triad"]
    E --> F{block_spectrum?}
    F -->|Yes| R
    F -->|No| G[Circuit fit on surviving points]
    G --> H["FRONT2_GATES — 7 gates, post-fit"]
    H --> I[SpectrumReport: verdict, gate log, surviving mask]
```

| Stage | Constant | Gates | Runs on, and asks |
|---|---|---|---|
| 1 | `FRONT1_PRE_CORRECTION` | 6 | The raw instrument record — *did the instrument record something real?* Correcting first would let a subtraction rescue a spectrum the measurement itself failed. |
| 2 | `FRONT1_POST_CORRECTION` | 8, including the 3-member `TOPOLOGY_TRIAD` | Fixture-corrected data — *does this spectrum contain the physics being extracted?* Only answerable once the fixture's own contribution is gone. |
| 3 | `FRONT2_GATES` | 7 | The fitted model — *is the fit trustworthy?* |

A 21st gate, `gate_cross_spectrum_duplicates`, is defined and covered by tests but is called from no production path: it is series-level, needing two or more independent spectra, and `run_gates` sees one spectrum at a time.

### The organising result: Front 1 discriminates, Front 2 does not

Measured over 40 magnitude-matched spectra from `20260825T154521Z_arrhenius_sweep` — median `|Z|` held to 5×10⁵–2×10⁶ Ω, so scale cannot be what separates them; 21 operator-valid, 10 transitional, 9 dead — with each gate evaluated in isolation at its own cascade stage. `sep` is the true-positive rate minus the false-positive rate against the operator's labels.

| Gate | Stage | `sep` | Judges |
|---|---|---|---|
| `residual_norm` | Front 2 | **+0.81** | the fit's failure to describe the data |
| `tand_slope` | Front 1 post | +0.52 | data |
| `kk_truncation` | Front 1 post | +0.30 | data |
| `finiteness` | Front 1 pre | +0.22 | data |
| `magnitude` | Front 1 pre | +0.22 | data |
| `min_points` | Front 1 post | +0.11 | data |
| `series_rc` | Front 1 post | +0.11 | data |
| `valley_feature` | Front 1 post | +0.11 | data |
| `quadrant` | Front 1 pre | +0.04 | data |
| `residual_structure` | Front 2 | +0.03 | fit |
| `phase_noise_extrapolated` | Front 1 pre | 0.00 | fires on 40/40 — no discrimination |
| `monotonic_frequency` | Front 1 pre | 0.00 | silent on this corpus |
| `stuck_instrument` | Front 1 pre | 0.00 | silent on this corpus |
| `hf_inductive` | Front 1 post | 0.00 | silent on this corpus |
| `plateau_in_band` | Front 1 post | 0.00 | silent on this corpus |
| `pegged_parameters` | Front 2 | 0.00 | silent on this corpus |
| `relative_standard_error` | Front 2 | 0.00 | silent on this corpus |
| `cap_flatness` | Front 1 post | −0.11 | a dispersion exponent, not an admissibility verdict |
| `degeneracy` | Front 2 | −0.65 | fit |
| `model_free_crosscheck` | Front 2 | −0.97 | fit — a near-perfect inversion |

Every gate with positive separation judges the **data**; every gate at zero or below judges the **fit**. There are two named exceptions, one in each direction. `residual_norm` judges the fit's *failure to describe* the data and is therefore a data statement wearing a fit statement's clothes — which is why it is both the strongest gate here and the only blocking Front-2 gate. `cap_flatness` is a Front-1 gate that computes a dispersion exponent rather than an admissibility verdict, and so sits on the Front-2 side of the dichotomy despite its stage.

### Why this is structural, not a fact about one corpus

The 5-parameter covariance is rank-deficient on every spectrum that fits. Over all 54 spectra, 30 produce a covariance at all and **30 of 30 are rank-deficient** — 29 at rank 2 of 5, one at rank 3 — at condition numbers from 5.7×10²⁴ to 1.3×10²⁶. The other 24 produce no covariance at all, and the covariance gates then pass by fail-open. **So there are zero spectra on which those gates do what they were written to do.** Every post-fit statistic is taken along the optimiser's ridge rather than across the sample; `ρ(R_series, R_bulk) = ±1.000000` exactly is the R0/R1 block of that ridge.

**Rank here is threshold-dependent, and the threshold must be named wherever the number is quoted.** `np.linalg.matrix_rank`'s default tolerance is `rcond·max(σ)`. At a condition number near 10²⁵ the three missing singular directions are not merely poorly determined — they are beyond float64's ability to represent *as determined* relative to the largest. "Rank 2 of 5" is therefore a true and useful statement **about a chosen threshold**, and quoting it without the threshold overstates it.

### What ships

`[eis] engine = "legacy"` and `[eis.gates] enabled = false`, so the gated engine is not entered on the shipped path and no gate executes there. Inside the gated engine, `enabled` gates **spectrum-level rejection only**: `run_gates` applies `block_point` masks unconditionally, so points are dropped from the fit whether or not the flag is set.

> **This section describes the cascade as it currently stands and is expected to be revised.** A consolidation is approved in direction and is pending re-measurement; the resulting gate count is a hypothesis, not a plan. The long-form treatment — all 21 gates, their thresholds, and the framework sections each implements — is `docs/EIS_GATE_FRAMEWORK_new.md`, which is untracked and cannot survive a fresh checkout, so the summary above is the committed record.

## Notes

- The workflow executor is async and tier-based for parallelizable steps.
- GUI tabs trigger execution through shared manager/executor plumbing and consume signal-based updates.
- Autonomous logic composes optimizer suggestions with workflow execution and DataStore feedback.
- Piezo integration uses `config.loader.piezo_config()` defaults merged from `[piezo]` and `[piezo.liquid_events]`.
- Manual tab sends direct piezo calls through the manager (`set_channel`, `apply_profile`, `standby`) via non-blocking command workers.
- HT Experiment injects optional piezo workflow steps around liquid handling when piezo liquid events are enabled; `settings_source` selects manual profile reuse vs explicit event profile apply.
- Worker-thread lifecycle: every polling worker QThread exposes an idempotent `stop_worker()`, each thread-owning tab an idempotent `cleanup()`, and `MainWindow.closeEvent` stops all workers (tab `cleanup()`s → own `_poller`/`_cam_worker`/`_webcam_worker` → defensive `findChildren(QThread)` sweep) so closing the window leaves no running QThread. The `stop_worker()` contract is now codified in a shared `StoppableWorker(QThread)` base (`gui/widgets/worker_thread.py`): a template `stop_worker(timeout_ms)` (isRunning guard → `_request_stop()` → `wait()`) that the 9 polling workers inherit, replacing their bespoke copies (per-worker timeouts preserved). The transient analysis fit workers (`_FitAllWorker`/`_ArrhFitWorker`) are parented to the Analysis tab so the `closeEvent` sweep reaches them too.
- Daemon-runner cooperative abort: the tabs that run long operations on `threading.Thread(daemon=True)` (`ExperimentBuilderTab`, Process Studio's embedded builder, `BOSimulatorTab`, `LiveBOCampaignTab`, `ArrheniusTab` — the standalone `SandboxTab` having been retired into Process Studio, and the single BO tab having split into an offline simulator and a live campaign) each add an idempotent `abort_run()` (signal-only, reusing the tab's Stop-button abort path) + `cleanup()` (abort-then-bounded-join with shared `DAEMON_JOIN_TIMEOUT` in `gui/_shutdown.py`). This contract is codified in a `DaemonRunnerMixin` (`gui/daemon_runner.py`, plain-object mixin) that implements `abort_run()`/`cleanup()` over per-tab hooks `_abort_run_impl()`/`_runner_thread()`. `MainWindow.closeEvent` signals `abort_run()` on all four **first** (so hardware sweeps stop issuing commands ASAP and wind down in parallel), then joins each via `cleanup()` — so closing mid-run cooperatively aborts the in-progress experiment/campaign/sweep instead of leaving it issuing commands.
