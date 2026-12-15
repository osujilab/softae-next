"""Project-scoped data directory and SQLite backend.

Implements the ``DataStore`` class per the specification in
``docs/SubAgent docs/data_directory_spec.md`` — task d-ii.

The DataStore manages:

* A canonical project directory with ``db/``, ``runs/``, and
  ``formulations/`` subdirectories.
* A single SQLite database (WAL mode) containing six tables:
  ``experiments``, ``measurements``, ``conditions``, ``fit_results``,
  ``formulations``, and ``doe_parameters``.
* Run lifecycle (``start_run`` / ``finish_run``).
* Measurement, condition-snapshot, fit, and formulation persistence.
* Filtered queries for downstream analysis and GUI display.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import structlog

# `observation`'s value / lower-bound / upper-bound vocabulary is IMPORTED below, not
# re-spelled: the store's `sigma_kind` / `objective_kind` columns and the loop that tells
# the optimizer key on one set of tokens ([e150]). Not a new upward dependency — this
# module already imports `softae.analysis.eis`, which loads `observation`'s only import.
from softae.analysis.conditions import resolve_temperature_C
from softae.analysis.eis.calibration import (
    MEASUREMENT_ROLES,
    TWO_TERMINAL_ROLES,
    electrode_mode_ok,
)

# C_cell's preference order (own channel row, else the covering group row) is
# IMPORTED, not re-spelled: `tools/c_cell.py`'s fake store and this reader must
# answer "which row speaks for channel N?" identically, and a second copy is free
# to disagree. Same dependency shape as `observation` below -- its imports are
# `observation` and `regime`, both already loaded by this module.
from softae.analysis.eis.cell_capacitance import preferred_record
from softae.analysis.eis.geometry import THICKNESS_METHODS, CellConstant
from softae.analysis.eis.observation import KINDS as OBSERVATION_KINDS
from softae.analysis.eis.observation import (
    VALUE,
    SigmaObservation,
    bound_provenance,
    calibration_identity,
    calibration_json,
    sigma_observation,
)
from softae.analysis.eis.report import HEADROOM_REGIME_B, NOT_JUDGED
from softae.analysis.eis_data import EISResult

# The liveness predicate is IMPORTED, not re-implemented. `softae.core.run_lock`
# owns "is this process still alive?" — it already handles the Windows
# `OpenProcess`/`GetExitCodeProcess` path, the unreadable-answer case, and the
# PID-reuse caveat, all argued in its own docstrings. A second copy here would be
# free to disagree with the one the rig lock uses, and the two answers are read
# side by side by `gui/widgets/unclean_shutdown` and `tools/campaign`. The
# underscore is kept rather than promoted: it says this predicate is borrowed
# from its owning module, not published as a second public API — and run_lock.py
# is another session's in-flight file, so this costs it no edit.
from softae.core.run_lock import _pid_alive

logger = structlog.get_logger(__name__)

#: Vocabulary for ``formulations.thickness_method`` (P.7) — the analysis-side ladder
#: :data:`~softae.analysis.eis.geometry.THICKNESS_METHODS` **verbatim**, plus the
#: ``'unavailable'`` that :func:`~softae.analysis.eis.geometry.resolve_thickness_cm`
#: returns when no tier could speak. It is derived from that tuple rather than
#: re-spelled, so the tier a row *offers* and the tier a fit *used* cannot drift into
#: two vocabularies. ``'unavailable'`` is absent from the analysis tuple because it is
#: a result, not a tier.
#:
#: ``NULL`` is deliberately **not** a member: it means *never recorded* (a row written
#: before this column existed, or by a writer that has no twin), which is a different
#: fact from ``'unavailable'`` meaning *recorded as absent*.
FORMULATION_THICKNESS_METHODS = THICKNESS_METHODS + ("unavailable",)

#: What ``fit_results.engine`` holds when the writer was never told which engine ran.
#:
#: The column is the only thing that separates gated-engine fits from legacy-engine
#: ones, and the two are not comparable: the same spectrum fitted both ways has been
#: measured at R₁ = 3.758e7 Ω against 6.802e5 Ω, a factor of 55, and σ = K/R inverts
#: that. A row whose label is wrong is worse than a row with no label, because only
#: the second one can be excluded.
#:
#: ``record_fit`` learns the engine from the ``SpectrumReport`` it is handed, and
#: three of its four call sites hand it none (``analysis/eis/router.py`` deliberately —
#: P.18 — plus both GUI fit paths). Stamping ``'legacy'`` on those rows was correct
#: only for as long as ``[eis] engine`` *was* ``legacy``; the moment the operator sets
#: it to ``gated`` the literal becomes an assertion the writer had no evidence for, in
#: the exact column a reader would use to split the two populations. "Undeclared is
#: unknown, never empty" — so an undeclared row says so.
#:
#: **Not resolved from ``[eis] engine`` at write time**, which would look like the
#: honest fix and is not the same claim. ``analyze_spectrum`` takes both an ``engine=``
#: override and a whole ``settings=`` override (``tools/shadow_rehearse.py`` uses the
#: second to run gated against a legacy config), and ``record_fit`` can be called for a
#: fit produced minutes earlier or by a path that never consulted the config at all.
#: "What the config said when the row was INSERTed" would be a fact about the process,
#: dressed as a fact about the fit — and, unlike this sentinel, undetectable when wrong.
#:
#: **``'unknown'`` rather than NULL.** NULL would need the column to stop being
#: ``NOT NULL``, which in SQLite is a twelve-step table rebuild rather than an
#: ``ALTER``, on the one table that holds every fit this rig has ever recorded — a
#: large price for a distinction the value already carries. It is also this schema's
#: established spelling for *looked, and cannot tell*: ``arc_state`` reserves NULL for
#: *never annotated* and spends ``'unknown'`` on exactly this state, three columns to
#: the right in the same row, and ``measurements.electrode_mode`` does the same.
#: ``record_fit`` did look — it was simply not told — so it is the ``'unknown'`` case.
#:
#: **Nothing is backfilled.** Rows already stored under ``engine = 'legacy'`` were
#: legacy, and a sweep that rewrote them to ``'unknown'`` would destroy a true label to
#: make a point about a false one.
FIT_ENGINE_UNKNOWN = "unknown"

#: Seed rows for the ``schema_version`` epoch ledger, ``(version, kind, note)``.
#:
#: Append-only and **never rewritten**: a row already in a database is a statement
#: about data that was written under it, so editing one would retroactively change
#: what historical rows claim. Add a new version instead.
#:
#: The ledger is seeded on every open (``INSERT OR IGNORE``), including into a
#: brand-new database, because it describes the epochs *this code* knows about —
#: not the update history of one file. A fresh database still needs the 2026-08-07
#: row to explain any pre-correction rows later imported into it.
SCHEMA_EPOCHS: tuple[tuple[int, str, str], ...] = (
    (1, "schema", "baseline: consolidates the pre-existing in-line migrations"),
    (2, "data-epoch",
     "2026-08-07 deposit_area_mm2 derivation corrected 4.0 -> 18.704 mm2 "
     "(4-stripe, 4.676x); thickness-derived values written before this date are "
     "comparable only among themselves; IDE board sessile, area unavailable"),
    (3, "schema",
     "2026-08-11 conditions temperature columns renamed for instrument "
     "provenance: temp_pv_C -> chamber_air_C (the I2C humidity sensor's chamber "
     "AIR, never the sample) and temp_sp_C -> stage_temp_sp_C (the Modbus stage "
     "setpoint). Values, units and row meaning are UNCHANGED - only the labels. "
     "Contrast version 2, a 'data-epoch': there the name held still and the "
     "numbers changed meaning; here the numbers held still and the names "
     "changed. That is what the kind column is for. Pre-rename readers that "
     "took temp_pv_C for 'the temperature' were reading air up to 42 C below "
     "the stage; see softae.analysis.conditions"),
    (4, "schema",
     "2026-08-12 conditions gains temperature_C + temperature_source: the "
     "answer resolve_temperature_C() would give for a row, computed once at "
     "record time and stored, instead of re-derived by every consumer (and "
     "restated as a COALESCE inside query_measurements(temp_range=...)). "
     "softae.analysis.conditions called this end state 'data-epoch-grade' - "
     "that phrase measures how significant the change is, not what kind it is. "
     "The kind column asks only whether stored numbers changed meaning, and "
     "none did: every source column keeps its value, and the new columns are a "
     "deterministic function of columns already in the same row. So: 'schema'. "
     "Backfilled across all historical rows, unlike the deliberately "
     "NULL-for-historical columns of T2.6 / T3.1b - see "
     "_migrate_conditions_resolved_temperature for why a derivation differs "
     "from a fact the past failed to record. temperature_source is never NULL "
     "after this epoch; 'unavailable' means no thermometer spoke. The "
     "per-database distribution is not recorded here - it is a fact about one "
     "file, not about the epoch, and this tuple is a per-code constant - so it "
     "is obtained with SELECT temperature_source, COUNT(*) FROM conditions "
     "GROUP BY temperature_source. The migration that wrote it logs the same "
     "counts once, per database, as it goes"),
    (5, "data-epoch",
     "2026-08-18 fit_results.R1 may be produced by the TWO-POINT DEBYE READ instead "
     "of the CPE circuit fit, on OPEN-ARC spectra only, when [eis.pregate] "
     "two_point_open is armed. Column, units and type are unchanged - R1 is still a "
     "REAL in ohms - and that is exactly why this is an epoch and not a schema note: "
     "it is version 2's situation, where deposit_area_mm2 changed DERIVATION while "
     "the column held still, and not version 3's, where the numbers held still and "
     "the names moved. Operator-authorized by name, on the rationale that the "
     "deliberate change is acceptable 'given that the raw data will be better "
     "represented': on truncated arcs the CPE fitter's median R_est/R_true is 2.752 "
     "(175.2% over) against the two-point read's 1.598 (60.9%), p16 = 0.031, and all "
     "80 fits reported success while none declined - so the cheaper estimator is the "
     "less biased one precisely where it is used. SCOPE, and it is narrow: arcs that "
     "CLOSED are untouched and provably so; only spectra whose arc did not close AND "
     "whose phase at the sweep floor is still essentially capacitive are diverted. "
     "COMPARABILITY: rows either side of this date are comparable only among "
     "themselves ON THE OPEN POPULATION; the closed population is continuous across "
     "it. NO BACKFILL - historical rows keep their CPE-fit values, because "
     "recomputing them would manufacture the false comparability this ledger exists "
     "to prevent, the same argument _migrate_experiment_skipped_channels makes for "
     "leaving NULL alone. A row does not have to be dated to be read: "
     "fit_results.engine carries 'gated_two_point' on exactly the diverted rows, so "
     "the population is SELECT-able rather than inferred from this timestamp - which "
     "is the whole point, since [a53] records that the failure mode on this rig is "
     "biased R1 flowing through UNLABELLED. Shipped DISABLED; the epoch begins for a "
     "given database when someone arms the flag, not when this row was seeded"),
    (6, "data-epoch",
     "2026-08-26 fit_results.arc_state and arc_f_peak_hz may now carry a real verdict "
     "on a spectrum the previous rule refused. arc_closure() returned UNKNOWN if ANY "
     "point in the sweep was non-finite - all or nothing; it now masks the unusable "
     "points and judges the remnant whenever the remnant clears [quality] min_points. "
     "Column, type and units are unchanged - arc_state is still the same TEXT verdict "
     "- and that is precisely why this is an epoch and not a schema note: it is "
     "version 2's and version 5's situation, where the name held still and the "
     "meaning moved, and not version 3's, where the numbers held still and the names "
     "moved. SCOPE, and it is narrow: the divergence is ONE-DIRECTIONAL (UNKNOWN -> a "
     "verdict, never the reverse) and CONFINED to spectra carrying unusable points; a "
     "spectrum whose sweep was fully finite is untouched, and provably so. Measured "
     "over the 1440-spectrum characterisation run: 33 carry at least one unusable "
     "point, and the smallest remnant is 9 of 25, so every one of them clears "
     "min_points=5 and is judged rather than refused. THERE IS NO PER-ROW "
     "DISCRIMINATOR, and that is the whole reason this row has to exist. Version 5 "
     "could point at fit_results.engine, which carries 'gated_two_point' on exactly "
     "the diverted rows, so that population is SELECT-able rather than inferred from "
     "a timestamp; arc_state has no column recording which rule produced it, so a "
     "post-change reader CANNOT tell 'genuinely unjudgeable' from 'refused by the old "
     "rule on a sweep that was 90% fine'. This date is the only thing that separates "
     "them. ArcClosure.n_dropped now travels in gate_log_json, which fixes that "
     "forward and says nothing whatever about the rows already stored. NO BACKFILL - "
     "the stored 'unknown' rows genuinely were computed under the old rule and are "
     "the only record of what it did, and recomputing them would manufacture the "
     "false comparability this ledger exists to prevent, the same argument "
     "_migrate_experiment_skipped_channels makes for leaving NULL alone. "
     "COMPARABILITY: rows either side of this date are comparable only among "
     "themselves ON THE POPULATION THAT CARRIES UNUSABLE POINTS; the fully-finite "
     "population is continuous across it"),
)

# ---------------------------------------------------------------------------
# DDL — executed once at DataStore construction
# ---------------------------------------------------------------------------

_DDL = """\
CREATE TABLE IF NOT EXISTS experiments (
    run_id              TEXT    PRIMARY KEY,
    started_at          TEXT    NOT NULL,
    finished_at         TEXT,
    workflow_name       TEXT    NOT NULL,
    workflow_mode       TEXT    NOT NULL DEFAULT 'unknown',
    campaign            TEXT    NOT NULL DEFAULT 'dev',
    quality             TEXT    NOT NULL DEFAULT 'explore',
    pcb_name            TEXT,
    eis_preset          TEXT,
    config_snapshot_json TEXT   NOT NULL DEFAULT '{}',
    config_hash         TEXT    NOT NULL DEFAULT '',
    annotation          TEXT    NOT NULL DEFAULT '',
    status              TEXT    NOT NULL DEFAULT 'running',
    -- Which channels the graceful-recovery path abandoned, as a JSON array.
    -- Declared here as well as in `_migrate_experiment_skipped_channels`, with
    -- that migration's declaration verbatim, so a fresh install and an upgraded
    -- one hold the same table (see the `fit_results` block for the same pairing).
    --
    -- NO DEFAULT, deliberately, and the three states are the whole point:
    -- NULL means *never recorded* (the run predates this column, or its host
    -- does not track skips), '[]' means *recorded as none skipped*, and a
    -- populated array means *these wells are not real*. A DEFAULT '[]' would
    -- stamp "nothing was skipped" onto every historical row, which is the exact
    -- false claim this column exists to stop the store making.
    skipped_channels    TEXT,
    -- The OS process id that opened this run, so `unfinished_runs()` can tell a
    -- *live* run from a *crashed* one. Declared here as well as in
    -- `_migrate_experiment_owner_pid`, with that migration's declaration
    -- verbatim, for the reason the block above gives.
    --
    -- NO DEFAULT, deliberately, and for the same reason as `skipped_channels`:
    -- an absent owner is a FACT (this row predates the column, or its writer
    -- does not declare one), not a value. NULL is read as *unknown*, and unknown
    -- keeps the pre-column behaviour — the row counts as unfinished. Unknown
    -- must never resolve to "alive", because that would silently stop reporting
    -- real crashes, which is the one thing this table is the durable evidence
    -- for.
    owner_pid           INTEGER
);

CREATE INDEX IF NOT EXISTS idx_experiments_started_at ON experiments(started_at);
CREATE INDEX IF NOT EXISTS idx_experiments_campaign   ON experiments(campaign);
CREATE INDEX IF NOT EXISTS idx_experiments_quality    ON experiments(quality);

CREATE TABLE IF NOT EXISTS measurements (
    measurement_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    channel             INTEGER NOT NULL,
    electrode_x_mm      REAL,
    electrode_y_mm      REAL,
    timestamp           TEXT    NOT NULL,
    npts                INTEGER,
    f_min_hz            REAL,
    f_max_hz            REAL,
    measurement_time_s  REAL,
    eis_file_path       TEXT,
    eis_params_json     TEXT    NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_measurements_run_id    ON measurements(run_id);
CREATE INDEX IF NOT EXISTS idx_measurements_channel   ON measurements(channel);
CREATE INDEX IF NOT EXISTS idx_measurements_timestamp ON measurements(timestamp);

CREATE TABLE IF NOT EXISTS conditions (
    condition_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    measurement_id      INTEGER NOT NULL REFERENCES measurements(measurement_id) ON DELETE CASCADE,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    stage               TEXT    NOT NULL,
    timestamp           TEXT    NOT NULL,
    stage_temp_sp_C     REAL,
    chamber_air_C       REAL,
    stage_temp_pv_C     REAL,
    rh_sp_pct           REAL,
    rh_pv_pct           REAL,
    -- The temperature this row means, and which thermometer said so: what
    -- `softae.analysis.conditions.resolve_temperature_C` returns for the three
    -- columns above, written once at record time (schema epoch 4). NULL
    -- `temperature_C` means no thermometer spoke; `temperature_source` is then
    -- 'unavailable' and is never NULL on a row any writer since epoch 4 wrote.
    --
    -- The stored pair is a RECORD, NOT A VIEW: it is what `resolve_temperature_C`
    -- concluded from this row's source columns *at write time*. Editing
    -- `TEMPERATURE_SOURCES` changes what future writes conclude and does not move a
    -- single stored row. `softae.analysis.conditions` remains the authority for
    -- re-analysis -- a consumer that wants today's precedence over yesterday's rows
    -- must call the resolver on the source columns, which are all still here.
    temperature_C       REAL,
    temperature_source  TEXT,
    notes               TEXT    NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_conditions_measurement_id ON conditions(measurement_id);
CREATE INDEX IF NOT EXISTS idx_conditions_run_id         ON conditions(run_id);
CREATE INDEX IF NOT EXISTS idx_conditions_stage          ON conditions(stage);
-- NO temperature index is declared here — neither on the source columns nor on
-- the derived `temperature_C` this DDL does declare. This script runs before the
-- migrations, so on a legacy database `conditions` still carries whichever
-- columns it was created with (the CREATE above is a no-op there), and indexing
-- a column this DDL has not been able to add yet fails the whole open.
-- `_migrate_conditions_temp_names` creates `idx_conditions_stage_temp_pv` once
-- the column names are settled; `_migrate_conditions_resolved_temperature`
-- creates `idx_conditions_temperature_C` once the derived column exists
-- everywhere. Migrations own every conditions temperature index, on both paths.

CREATE TABLE IF NOT EXISTS fit_results (
    fit_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    measurement_id      INTEGER NOT NULL REFERENCES measurements(measurement_id) ON DELETE CASCADE,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    model_name          TEXT    NOT NULL,
    R0                  REAL,
    R1                  REAL,
    sigma_S_per_cm      REAL,
    electrode_L_cm      REAL,
    electrode_t_cm      REAL,
    electrode_w_cm      REAL,
    success             INTEGER NOT NULL DEFAULT 1,
    error_msg           TEXT    NOT NULL DEFAULT '',
    parameters_json     TEXT    NOT NULL DEFAULT '{}',
    fitted_at           TEXT    NOT NULL,
    -- The gated engine's provenance columns (E0/E1). Declared here as well as in
    -- `_migrate_fit_gate_columns`, in that migration's order and with its
    -- declarations verbatim, so a fresh install and an upgraded one hold the same
    -- table rather than two shapes that only a `SELECT *` reader can survive. The
    -- pair is idempotent by construction: on a fresh database the CREATE supplies
    -- these and every `if name not in cols` is false; on a legacy one the CREATE is
    -- a no-op and the ALTERs supply them.
    -- `engine` holds 'legacy', 'gated', either of those refined by `_engine_label`
    -- ('gated_two_point', 'two_point'), or 'unknown' -- see FIT_ENGINE_UNKNOWN. It
    -- is never NULL, and the NOT NULL is deliberate rather than inherited: NULL is
    -- spent three columns down (`arc_state`) on *never annotated*, and every
    -- `fit_results` row was annotated -- by a writer that either knew the engine or
    -- said it did not.
    --
    -- The SQL DEFAULT is a MIGRATION ARTEFACT and no longer a writer's default.
    -- `record_fit` names this column in every INSERT, and it is the only INSERT into
    -- this table, so the literal below is reached by exactly one thing: the
    -- `ALTER TABLE ADD COLUMN` in `_migrate_fit_gate_columns` backfilling rows that
    -- predate the column. 'legacy' is the right answer THERE and only there -- those
    -- rows were written before a gated engine existed to run. It stays, verbatim in
    -- both places per the note above; changing it would demand a table rebuild and
    -- would retroactively unlabel a population that is correctly labelled.
    engine              TEXT    NOT NULL DEFAULT 'legacy',
    gate_verdict        TEXT,
    gate_log_json       TEXT    NOT NULL DEFAULT '[]',
    n_points_used       INTEGER,
    n_points_dropped    INTEGER,
    report_mode         TEXT    NOT NULL DEFAULT 'split',
    R_sum_ohm           REAL,
    R_sum_se_ohm        REAL,
    rho_series_bulk     REAL,
    sigma_is_bound      INTEGER NOT NULL DEFAULT 0,
    sigma_rel_unc       REAL,
    phase_headroom      REAL,
    model_free_R_ohm    REAL,
    K_per_cm            REAL,
    K_route             TEXT,
    dead_height_cm      REAL    NOT NULL DEFAULT 0.0,
    thickness_method    TEXT,
    thickness_unc_cm    REAL,
    -- Arc closure (T7.7): did the impedance semicircle peak inside the swept
    -- window, or is R1 reached by extrapolating off the high-frequency side?
    -- NOT ONE of these carries a NOT NULL DEFAULT, and that is binding rather than
    -- stylistic. `arc.UNKNOWN` means *the annotator looked and could not tell* --
    -- an answer, and one that carries a reason. A DEFAULT 'unknown' would stamp
    -- that answer onto every historical row nobody ever inspected. NULL here means
    -- never annotated, and on a row written before this column it is the only
    -- honest statement available.
    arc_state           TEXT,
    arc_f_peak_hz       REAL,
    arc_f_low_hz        REAL,
    arc_phase_low_deg   REAL,
    -- Goodness of fit (P4.1), computed at fit time by `compute_fit_quality` and,
    -- until now, discarded at this boundary. A non-converged fit still reports an
    -- `R1`, and the sigma derived from it is indistinguishable from a good one
    -- without these -- which is the whole reason `FitResult.quality` exists.
    -- Measured on two stored spectra, legacy fitter, against the numpy Kasa
    -- anchor: ch25_001 (1.5x off) scores r_squared 0.948 / residual_rms_pct 38.6,
    -- ch32_004 (271x off) scores 0.521 / 1297.4. `residual_rms_pct` separates the
    -- two by 34x where `r_squared` separates them by 1.8x. Both are
    -- DIMENSIONLESS, which is the property that matters here: this formulation
    -- space spans ~10 decades of conductivity, so no absolute threshold on `R1`
    -- or `sigma_S_per_cm` can be written down at all.
    --
    -- Sourced from the FIT, never from the report, the same deviation
    -- `_arc_columns` makes and for the same reason -- see `_fit_quality_columns`.
    --
    -- NOT ONE carries a NOT NULL DEFAULT, and that is binding rather than
    -- stylistic. NULL means *the fit recorded no metrics* -- it failed, or it
    -- produced no `z_fit` to compare against -- and 0.0 is a real, and terrible,
    -- `r_squared`. A DEFAULT would make absence structurally unobservable, which
    -- is exactly the shape `gate_log_json TEXT NOT NULL DEFAULT '[]'` has: 100%
    -- "coverage" by null-check, 99.4% empty in fact.
    chi2                REAL,
    chi2_reduced        REAL,
    r_squared           REAL,
    residual_rms_pct    REAL,
    residual_max_pct    REAL,
    -- The σ the engine STATED and what kind of claim it is ([e150], R3), from
    -- `observation.sigma_observation(report)`. Declared here as well as in
    -- `_migrate_censored_observation_columns`, verbatim, for the reason the gate
    -- columns above give. `sigma_S_per_cm` keeps its meaning (a value or NULL, never
    -- a bound); these hold EVERY kind, admitted or not, because this table is the full
    -- record. All nullable with no default: NULL means *no report was passed*, or the
    -- report stated nothing, which is not any of the three kinds.
    sigma_reported_S_per_cm REAL,
    sigma_kind              TEXT,
    sigma_lower_S_per_cm    REAL,
    R_film_ohm              REAL,
    R_film_basis            TEXT,
    -- T11.43: the calibration and phase floor this row's verdicts were read against,
    -- from `_fit_provenance_columns`. Declared here as well as in
    -- `_migrate_fit_provenance_columns`, verbatim, for the reason the gate columns
    -- give. All nullable, no default: NULL means *not stated* (no report passed, or
    -- one predating the field). The calibration pair is read under `calibration_state`
    -- (end of table): '' is never coerced to NULL, and a '' reason means not stale,
    -- which is "applied" only where the state says so. `floor_row_ids` is a
    -- JSON list of calibration row ids, named for its source field
    -- `HeadroomDecision.floor_row_ids`; `HeadroomDecision.floor_rows_used` is a
    -- separate COUNT and is not stored here. '[]' says no rows backed the floor,
    -- NULL says nobody said which.
    calibration_hash        TEXT,
    calibration_stale_reason TEXT,
    tand_floor              REAL,
    phase_noise_at_ohm      REAL,
    floor_row_ids           TEXT,
    floor_class_provisional INTEGER,
    regime_aware            INTEGER,
    -- Floor and ceiling provenance (floor_provenance_persist_spec.md), from
    -- `observation.bound_provenance(report)` via `_fit_provenance_columns`. Declared
    -- here as well as in `_migrate_bound_provenance_columns`, verbatim. All nullable,
    -- no default. `floor_source` is the discriminator for the floor group: NULL means
    -- NOT RECORDED (no report passed, or the row predates it), never "no floor";
    -- 'none' means a report was read and carried no deciding decision. With it set, a
    -- NULL `tand_floor` beside a `floor_z_lookup_ohm` means the floor was looked up at
    -- that |Z| and none applied. `ceiling_basis` '' = not a bound, 'unavailable' = a
    -- bound with no ceiling, whose `ceiling_reason` says why; '' is never coerced to
    -- NULL in either.
    floor_source            TEXT,
    floor_z_lookup_ohm      REAL,
    ceiling_basis           TEXT,
    ceiling_f_hz            REAL,
    ceiling_eps_deg         REAL,
    ceiling_reason          TEXT,
    -- Which calibration the analysis applied: one of `report.CALIBRATION_STATES`
    -- (applied / stale / none / not_consulted), from `observation.calibration_identity`.
    -- Declared here as well as in `_migrate_calibration_state_column`, verbatim. It is
    -- the discriminator for `calibration_hash` and `calibration_stale_reason`: NULL
    -- means NOT RECORDED (no report, or the row predates it) and then both are NULL;
    -- 'none' means a calibration was looked for and none was on file.
    calibration_state       TEXT,
    -- Value-admission wave (eis_value_admission_wave_spec.md §5.3, §12), from
    -- `observation.bound_provenance` via `_fit_provenance_columns`. Declared here as
    -- well as in `_migrate_admission_wave_columns`, verbatim. All nullable, no default:
    -- NULL means NOT RECORDED. The two reasons are '' beside a recorded check with
    -- nothing to say, NULL beside a NULL check. `conductance_check` is record-only.
    conductance_check       TEXT,
    conductance_reason      TEXT,
    conductance_ratio       REAL,
    conductance_g_lo_S      REAL,
    conductance_f_hz        REAL,
    judgement               TEXT,
    judgement_reason        TEXT,
    floor_z_lookup_basis    TEXT,
    phase_floor_statistic   TEXT,
    floor_class_state       TEXT
);

CREATE INDEX IF NOT EXISTS idx_fit_results_measurement_id ON fit_results(measurement_id);
CREATE INDEX IF NOT EXISTS idx_fit_results_run_id         ON fit_results(run_id);
CREATE INDEX IF NOT EXISTS idx_fit_results_model_name     ON fit_results(model_name);
-- NO `arc_state` index is declared here, for the reason the conditions block
-- above spells out: this script runs before the migrations, so on a legacy
-- database `fit_results` is still whatever it was created with (the CREATE above
-- is a no-op there), and `CREATE INDEX ... ON fit_results(arc_state)` would raise
-- `no such column` inside `executescript` and fail the open of every existing
-- project. `_migrate_fit_gate_columns` owns that index, on both paths.

CREATE TABLE IF NOT EXISTS formulations (
    formulation_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    channel             INTEGER NOT NULL,
    pump0_uL            REAL    NOT NULL DEFAULT 0.0,
    pump1_uL            REAL    NOT NULL DEFAULT 0.0,
    pump2_uL            REAL    NOT NULL DEFAULT 0.0,
    total_uL            REAL    NOT NULL DEFAULT 0.0,
    solution_name       TEXT,
    dep_fraction        REAL,
    dispense_rate_uL_min REAL,
    predicted_thickness_um REAL,
    deposit_area_mm2    REAL,
    thickness_method    TEXT,
    sample_uuid         TEXT,
    notes               TEXT    NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_formulations_run_id  ON formulations(run_id);
CREATE INDEX IF NOT EXISTS idx_formulations_channel ON formulations(channel);

CREATE TABLE IF NOT EXISTS doe_parameters (
    doe_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    channel             INTEGER NOT NULL,
    iteration           INTEGER NOT NULL DEFAULT 0,
    parameters_json     TEXT    NOT NULL DEFAULT '{}',
    objective_value     REAL,
    acquisition_fn      TEXT,
    outcome             TEXT,
    failure_reason      TEXT,
    -- [e150] / R3: `objective_value` stays value-only; a bound's number goes here
    -- with its kind, so a reader that never learned about kinds sees today's
    -- behaviour rather than a bound read as a value. Mirrored in
    -- `_migrate_censored_observation_columns`. Read back through
    -- `DataStore.objective_observations`, which also interprets pre-feature rows.
    objective_reported  REAL,
    objective_kind      TEXT,
    objective_lower     REAL,
    -- D2 (rung 3c): what the engine STATED for this well, admitted or not, as
    -- JSON. Never an objective: the three columns above stay admitted-only
    -- (R3a). NULL = no observation object reached the loop. Mirrored in
    -- `_migrate_doe_observation_column`.
    observation_json    TEXT
);

CREATE INDEX IF NOT EXISTS idx_doe_run_id ON doe_parameters(run_id);

CREATE TABLE IF NOT EXISTS arrhenius_results (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT    NOT NULL REFERENCES experiments(run_id) ON DELETE CASCADE,
    channel             INTEGER NOT NULL,
    model               TEXT    NOT NULL DEFAULT 'arrhenius',
    Ea_eV               REAL,
    Ea_kJ_per_mol       REAL,
    ln_A                REAL,
    A                   REAL,
    B                   REAL,
    T0_K                REAL,
    T0_C                REAL,
    R_squared           REAL,
    T_min_C             REAL,
    T_max_C             REAL,
    n_points            INTEGER,
    fit_success         INTEGER NOT NULL DEFAULT 0,
    error_msg           TEXT    NOT NULL DEFAULT '',
    conductivities_json TEXT    NOT NULL DEFAULT '[]',
    temperatures_json   TEXT    NOT NULL DEFAULT '[]',
    created_at          TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_arrhenius_run_id  ON arrhenius_results(run_id);
CREATE INDEX IF NOT EXISTS idx_arrhenius_channel ON arrhenius_results(channel);

-- Persistent electrode-well occupancy (drop-cast wells are single-use). Keyed
-- by a monotonic per-project board_id + electrode, so it survives GUI restarts:
-- a resumed campaign can detect that a well was already cast and warn before
-- re-casting. A physical board replacement advances board_id (fresh + empty).
CREATE TABLE IF NOT EXISTS electrode_occupancy (
    board_id    INTEGER NOT NULL,
    electrode   INTEGER NOT NULL,
    run_id      TEXT,
    iteration   INTEGER,
    cast_at     TEXT    NOT NULL DEFAULT (datetime('now')),
    sample_uuid TEXT,
    PRIMARY KEY (board_id, electrode)
);
CREATE INDEX IF NOT EXISTS idx_occupancy_board ON electrode_occupancy(board_id);

-- The *active* board pointer, persisted independently of occupancy rows. A
-- confirmed board replacement advances it immediately, so a swap survives even
-- when no cast lands on the fresh plate before shutdown. Without this the id
-- could only be inferred as MAX(board_id) over occupancy, which silently
-- "forgets" a swap and makes a resumed campaign skip physically-free wells.
-- Single row (id = 1); absent in pre-existing projects, hence the MAX fallback
-- in current_board_id().
CREATE TABLE IF NOT EXISTS board_state (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    board_id   INTEGER NOT NULL,
    updated_at TEXT    NOT NULL
);

-- Small durable rig-level scalars that are properties of the *bench*, not of any
-- run: waste accumulated since the container was emptied, spare plates on hand.
-- Both outlive sessions and both cap how long a campaign can go unattended.
CREATE TABLE IF NOT EXISTS rig_state (
    key        TEXT PRIMARY KEY,
    value      REAL NOT NULL,
    updated_at TEXT NOT NULL
);

-- Campaign resume checkpoint (P3.2). One row per campaign, replaced after every
-- completed iteration, so the newest row is always the resume point and the
-- table cannot grow without bound. Written AFTER the observation is told to the
-- optimizer: a crash between casting a well and checkpointing then costs one
-- data point, whereas the reverse ordering would claim an observation for a well
-- that was never actually cast. Losing data is recoverable; fabricating it is not.
-- `rh_ceiling_streak` and `consecutive_failures` are the per-campaign escalation
-- counters that must survive a restart: neither parks anything until it reaches
-- its limit, so a restart can land mid-streak for reasons unrelated to it, and
-- zeroing there would hand a chronic fault a fresh allowance of trials. They are
-- separate columns rather than one `{reason: streak}` blob because each is read
-- by exactly one owner at a different layer, and a blob would need parsing before
-- either could be queried. Legacy stores gain both through
-- `_migrate_campaign_checkpoint_counters` — this CREATE is a no-op on them, so
-- the DDL alone would be correct on a fresh store and silently broken on every
-- store that already exists.
CREATE TABLE IF NOT EXISTS campaign_checkpoints (
    campaign             TEXT PRIMARY KEY,
    run_id               TEXT,
    iteration            INTEGER NOT NULL,
    loop_state           TEXT,
    board_id             INTEGER,
    spec_json            TEXT,
    optimizer_json       TEXT,
    rh_ceiling_streak    INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    updated_at           TEXT    NOT NULL
);

-- Durable operator-facing alerts (a parked campaign, a depleted reservoir, a
-- gate timeout). An unattended run's event stream dies with its process/GUI, so
-- without this the *reason* a campaign stopped overnight is unrecoverable in the
-- morning. Queryable so a future notifier can drain unsent alerts.
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    raised_at  TEXT    NOT NULL,
    run_id     TEXT,
    kind       TEXT    NOT NULL,
    severity   TEXT    NOT NULL,
    message    TEXT    NOT NULL,
    details    TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_run ON alerts(run_id);

-- Remaining stock per pump. `res_vol` was only ever a per-call argument that was
-- never decremented, so nothing knew how much was actually left; running dry
-- drives the plunger into a mechanical stop, so this is a safety interlock and
-- must survive restarts like any other physical state.
CREATE TABLE IF NOT EXISTS reservoir_levels (
    pump_id      INTEGER PRIMARY KEY,
    remaining_uL REAL    NOT NULL,
    updated_at   TEXT    NOT NULL
);

-- Epoch ledger (Tier 2 component 3). Deliberately NOT a single version integer:
-- the event that forced this table into existence was not a schema change at all.
-- On 2026-08-07 `deposit_area_mm2` changed *derivation*, so stored thickness
-- values changed meaning by a factor of 4.676 while the column, its units and its
-- type all stayed identical. A version number records that the schema moved; only
-- a ledger row can record that the DATA did, and say what a reader must do about
-- it. Hence `kind`: 'schema' rows describe shape, 'data-epoch' rows describe
-- meaning, and a reader comparing rows across an epoch boundary needs the latter.
CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER PRIMARY KEY,
    applied_at TEXT    NOT NULL,
    kind       TEXT    NOT NULL CHECK (kind IN ('schema', 'data-epoch')),
    note       TEXT    NOT NULL DEFAULT ''
);
"""


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(tz=timezone.utc).isoformat()


def _owner_is_gone(owner_pid: Any) -> bool:
    """Whether an ``experiments.owner_pid`` no longer names a running process.

    ``True`` for the two cases that mean *this row is evidence of a crash*: a
    PID the OS no longer knows, and a value that names no PID at all — ``NULL``
    on every row written before the column existed, and anything uncoercible
    that reached the column some other way. Both are *unknown*, and unknown
    keeps the pre-column reading rather than resolving to "alive": a row wrongly
    read as live is a crash that is never reported, and this table is its only
    durable record.
    """
    try:
        pid = int(owner_pid)
    except (TypeError, ValueError):
        return True
    return not _pid_alive(pid)


def _as_channel(value: Any) -> Any:
    """Normalise a channel identifier to ``int`` where it truly is one.

    Workflow steps carry the channel as a *tag*, so it arrives as ``"7"``. A
    reader asking "which wells are real?" wants ``7``. Anything not purely
    numeric is passed through as a string rather than coerced or dropped — the
    column records what was skipped, and a name it does not recognise is still
    the honest answer.
    """
    text = str(value)
    return int(text) if text.isdigit() else text


def _json_finite(obj: Any) -> Any:
    """Recursively replace non-finite floats with ``None``, in place of NaN.

    ``arc.py``'s boundary rule, applied to every JSON column this module writes:
    *JSON has no NaN, and a NaN read back as a number is worse than a null.*

    **The blast radius is the table, not the row.** ``json.dumps`` emits the bare
    token ``NaN`` (and ``Infinity``) for a non-finite float. Python's own loader
    accepts both; SQLite's JSON1 accepts neither, and it rejects the *whole
    document* rather than the offending key. Because the predicate is evaluated
    per row, **one** NaN-bearing row anywhere in ``measurements`` makes every
    ``json_extract`` query over the table raise ``malformed JSON`` — every row,
    every key, for every reader. That is reachable in ordinary operation:
    ``arc_closure`` returns NaN for an apex it did not find, which is the common
    case on an open-arc sweep, and the scout stamps it into ``eis_params``.

    Scrubbing here rather than at each stamper is deliberate. This is the single
    write boundary — there is exactly one INSERT into ``eis_params_json`` and no
    UPDATE — so no upstream module can defeat it by forgetting.

    ``None`` and not the string ``"NaN"``: a reader that gets a string back has to
    know to parse it, and one that does not silently treats "no apex" as a value.
    ``None`` and not omission: for keys whose absence means "this run predates the
    field", a missing key and a null are different facts.
    """
    if isinstance(obj, np.ndarray):
        return _json_finite(obj.tolist())
    if isinstance(obj, dict):
        return {k: _json_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if value == value and np.isfinite(value) else None
    return obj


def _safe_json(obj: Any) -> str:
    """Serialise *obj* to JSON, handling numpy arrays and other types.

    Non-finite floats become JSON ``null`` at this boundary — see
    :func:`_json_finite` for why one un-scrubbed row would cost the whole table.
    """
    if isinstance(obj, np.ndarray):
        return json.dumps(_json_finite(obj.tolist()))
    return json.dumps(_json_finite(obj), default=str)


def _f_or_none(value: Any) -> float | None:
    """A finite float, or ``None`` — so NaN never reaches a REAL column.

    SQLite stores NaN as NULL on the way in but not reliably on the way out through
    every driver, and a NaN that survives reads as a number to anything that only
    checks for ``None``. Normalising here keeps "absent" a single state.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _is_int(value: Any) -> bool:
    """An integer that is not a ``bool`` -- ``True`` is not channel 1."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _spread_or_none(spread: Any) -> float | None:
    """``CellCapacitance.spread_dec``: ``None``/NaN -> NULL, else finite and >= 0.

    The one field allowed to be absent -- *not stated* -- because a one-channel
    group has no spread to report, and a 0.0 there would claim agreement.
    """
    if spread is None:
        return None
    try:
        value = float(spread)
    except (TypeError, ValueError):
        raise ValueError(f"spread must be a number or None, got {spread!r}") from None
    if np.isnan(value):
        return None
    if not (np.isfinite(value) and value >= 0.0):
        raise ValueError(f"spread must be finite and >= 0, got {spread!r}")
    return value


def _cell_capacitance_values(
    group: Any, c_cell_F: Any, spread: Any, method: Any,
    source_measurement_ids: Any, accepted_by: Any,
) -> tuple[int, int, float, float | None, str, list[int], str]:
    """Validate one C_cell row, or raise ``ValueError`` before anything is written.

    Every refusal is a row that would read as a measurement and is not one: a
    C_cell with no supporting spectrum, an inverted group, a spread that is not a
    spread, an acceptance nobody signed.
    """
    try:
        c = float(c_cell_F)
    except (TypeError, ValueError):
        raise ValueError(f"c_cell_F must be a number, got {c_cell_F!r}") from None
    if not (np.isfinite(c) and c > 0.0):
        raise ValueError(f"c_cell_F must be finite and > 0, got {c_cell_F!r}")
    pair = tuple(group) if isinstance(group, (tuple, list)) else ()
    if len(pair) != 2 or not all(_is_int(v) for v in pair) or pair[0] > pair[1]:
        raise ValueError(f"group must be two ints (lo, hi) with lo <= hi, got {group!r}")
    if not (isinstance(method, str) and method.strip()):
        raise ValueError("method must be a non-empty string")
    if not (isinstance(accepted_by, str) and accepted_by.strip()):
        raise ValueError("accepted_by must be a non-empty string")
    ids = (list(source_measurement_ids)
           if isinstance(source_measurement_ids, Sequence)
           and not isinstance(source_measurement_ids, (str, bytes)) else [])
    if not ids or not all(_is_int(i) for i in ids):
        raise ValueError("source_measurement_ids must be a non-empty sequence of "
                         "ints; a C_cell with no support is not a measurement, "
                         f"got {source_measurement_ids!r}")
    spread_dec = _spread_or_none(spread)
    return (int(pair[0]), int(pair[1]), c, spread_dec, method.strip(),
            [int(i) for i in ids], accepted_by.strip())


def _finite_or_none(value: Any) -> float | None:
    """:func:`_f_or_none`, also refusing ±inf — for a number that must be a measurement."""
    f = _f_or_none(value)
    return f if f is not None and np.isfinite(f) else None


def _fit_report_columns(report: Any | None) -> dict[str, Any]:
    """Gate/covariance columns for one ``fit_results`` row.

    Without a *report* every gate column falls to the value that says *this row has
    nothing to report* — a NULL ``gate_verdict``, an empty ``gate_log_json``, the
    ``'split'`` report mode the legacy path has always implied. Those are absences,
    and they read as absences.

    ``engine`` is the exception, because it is the one column here that is not an
    absence but a **claim**, and the claim it used to make was ``'legacy'``. That was
    true only by coincidence of configuration: see :data:`FIT_ENGINE_UNKNOWN` for why
    the coincidence ends the moment ``[eis] engine`` is set to ``gated``, and why
    resolving the setting here would substitute one unfalsifiable claim for another.
    An undeclared row now says :data:`FIT_ENGINE_UNKNOWN`.

    The same sentinel backs the ``getattr`` below: a *report* that carries no
    ``engine`` attribute has not declared one either, and a real
    :class:`~softae.analysis.eis.report.SpectrumReport` cannot be built without it, so
    the fallback is only ever reached by something duck-typed that genuinely does not
    know.
    """
    defaults: dict[str, Any] = {
        "engine": FIT_ENGINE_UNKNOWN,
        "gate_verdict": None,
        "gate_log_json": "[]",
        "n_points_used": None,
        "n_points_dropped": None,
        "report_mode": "split",
        "R_sum_ohm": None,
        "R_sum_se_ohm": None,
        "rho_series_bulk": None,
        "sigma_is_bound": 0,
        "sigma_rel_unc": None,
        "phase_headroom": None,
        "model_free_R_ohm": None,
        "K_per_cm": None,
        "K_route": None,
        "dead_height_cm": 0.0,
        "thickness_method": None,
        "thickness_unc_cm": None,
    }
    if report is None:
        return defaults

    sigma = getattr(report, "sigma", None)
    cell = getattr(report, "cell", None)
    quality = getattr(report, "quality", None)
    verdict = getattr(quality, "verdict", None)
    mask = getattr(report, "mask", None)

    n_used = int(np.asarray(mask, dtype=bool).sum()) if mask is not None else None
    n_dropped = getattr(report, "n_dropped", None)

    defaults.update(
        engine=str(getattr(report, "engine", None) or FIT_ENGINE_UNKNOWN),
        gate_verdict=getattr(verdict, "value", None) or (
            str(verdict) if verdict is not None else None),
        gate_log_json=_safe_json(list(getattr(report, "gate_log", ()) or [])),
        n_points_used=n_used,
        n_points_dropped=int(n_dropped) if n_dropped is not None else None,
        report_mode=str(getattr(sigma, "mode", "split")),
        R_sum_ohm=(
            # ``sum_unqualified`` is a sum too — reported with no covariance to judge
            # the split, rather than with a rho that found it unidentifiable. Storing
            # NULL here spelled "split" for a row that is not one (engine_support.py).
            _f_or_none(getattr(sigma, "R_reported_ohm", None))
            if getattr(sigma, "R_basis", "") in ("sum", "sum_unqualified") else None
        ),
        R_sum_se_ohm=_f_or_none(getattr(sigma, "R_reported_se_ohm", None)),
        rho_series_bulk=_f_or_none(getattr(sigma, "rho", None)),
        sigma_is_bound=1 if getattr(sigma, "is_bound", False) else 0,
        sigma_rel_unc=_f_or_none(getattr(sigma, "rel_uncertainty", None)),
        phase_headroom=_f_or_none(getattr(sigma, "phase_headroom", None)),
        model_free_R_ohm=_f_or_none(getattr(sigma, "model_free_R_ohm", None)),
        K_per_cm=_f_or_none(getattr(sigma, "K_per_cm", None)),
        K_route=getattr(sigma, "K_route", None),
        dead_height_cm=float(getattr(cell, "dead_height_cm", 0.0) or 0.0),
        thickness_method=getattr(cell, "thickness_method", None),
        thickness_unc_cm=_f_or_none(getattr(cell, "thickness_unc_cm", None)),
    )
    return defaults


def _arc_columns(fit_result: Any) -> dict[str, Any]:
    """The arc-closure columns for one row — read off the FIT, not the report.

    **This deviates from :func:`_fit_report_columns`' report-only convention, and
    the deviation is the point.** A real
    :class:`~softae.analysis.eis.report.SpectrumReport` carries ``run_gates``' log,
    and that log has **no** ``arc_closure`` entry:
    :func:`~softae.analysis.eis.arc.annotate_arc_closure` writes to the *fit*, and
    nothing copies the record into a ``gate_log`` — the shim that once did was
    retired the moment these columns existed. A report-scanning implementation
    would therefore find nothing to read — a column that empties itself is worse
    than no column at all.

    Reading the fit also reaches further: ``annotate_arc_closure`` runs on every
    ``analyze_spectrum`` call on both engines, so ``fit.arc_closure`` is present for
    every fit that came through analysis, including the ``report=None`` callers —
    which, since the shim went, is all of them.

    All four are ``None`` when nothing annotated the fit, which is a different fact
    from ``'unknown'`` — see the DDL. The three REALs go through :func:`_f_or_none`,
    the file's NaN→NULL boundary, so an ``unknown`` state and a phase-less spectrum
    both arrive as NaN and both land as NULL with no special-casing here.
    """
    arc = getattr(fit_result, "arc_closure", None)
    if arc is None:
        return {"arc_state": None, "arc_f_peak_hz": None,
                "arc_f_low_hz": None, "arc_phase_low_deg": None}
    return {"arc_state": str(arc.state),
            "arc_f_peak_hz": _f_or_none(arc.f_peak_hz),
            "arc_f_low_hz": _f_or_none(arc.f_low_hz),
            "arc_phase_low_deg": _f_or_none(arc.phase_low_deg)}


#: The goodness-of-fit keys :func:`softae.analysis.quality.compute_fit_quality`
#: returns, which are also the column names. Spelled once, and NOT translated on
#: the way in: a rename between the metric and its column is how a reader ends up
#: querying a number that is no longer the one the fitter computed.
FIT_QUALITY_COLUMNS: tuple[str, ...] = (
    "chi2", "chi2_reduced", "r_squared", "residual_rms_pct", "residual_max_pct",
)


def _fit_quality_columns(fit_result: Any) -> dict[str, Any]:
    """The goodness-of-fit columns for one row — read off the FIT, not the report.

    **This makes the same deviation from :func:`_fit_report_columns`' report-only
    convention that :func:`_arc_columns` makes, and for the same reason.**
    ``record_fit`` is handed a *fit* at all four of its call sites and a *report* at
    exactly one (``tools/eis_validate.py``); ``analysis/eis/router.py``,
    ``gui/tabs/tab_analysis.py`` and ``gui/tabs/tab_manual.py`` pass none. Sourcing
    these from ``report.quality`` would leave the columns as empty as ``gate_verdict``
    is today — 126 populated rows in 3619 — and a column that empties itself is worse
    than no column at all.

    ``FitResult.quality`` is populated at fit time by
    :func:`~softae.analysis.quality.compute_fit_quality`, inside ``fit_circuit``
    itself, so it is present for every fit that came through either engine including
    the report-less callers.

    **Nothing is passed through that is not one of** :data:`FIT_QUALITY_COLUMNS`, so
    a new key appearing in the quality dict cannot silently become an unbound INSERT
    parameter. Every value goes through :func:`_f_or_none`, the file's NaN→NULL
    boundary, and a metric the fit did not record lands as NULL — which is a
    different fact from a metric that came out zero, and the DDL says why that
    distinction is not allowed to collapse.
    """
    quality = getattr(fit_result, "quality", None) or {}
    return {name: _f_or_none(quality.get(name)) for name in FIT_QUALITY_COLUMNS}


#: The ``fit_results`` columns :func:`_sigma_observation_columns` fills ([e150], R3).
SIGMA_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "sigma_reported_S_per_cm", "sigma_kind", "sigma_lower_S_per_cm",
    "R_film_ohm", "R_film_basis",
)


def _sigma_observation_columns(
    report: Any | None, observation: SigmaObservation | None = None
) -> dict[str, Any]:
    """The stated σ and its kind for one ``fit_results`` row.

    From the *report* when one is given (it wins), else from a ready-made
    *observation* — the route the campaign router takes, because passing it the whole
    report would also move the gate columns, which is P.18 and operator-held.

    One reading of the report — :func:`~softae.analysis.eis.observation.sigma_observation`
    — so the row and the optimizer cannot classify the same spectrum differently.
    Every kind is written, **admitted or not**: an old-route upper bound is never the
    campaign objective, but it is what the engine said, and this table is the full
    record. ``sigma_S_per_cm`` is not touched here and keeps its value-only meaning.

    All NULL with neither, or when nothing was stated (kind ``None``): *nothing
    stated* is not one of the three kinds.
    """
    obs = sigma_observation(report) if report is not None else observation
    if obs is None or obs.kind is None:
        return dict.fromkeys(SIGMA_OBSERVATION_COLUMNS)
    return {
        "sigma_reported_S_per_cm": _f_or_none(obs.reported),
        "sigma_kind": obs.kind,
        "sigma_lower_S_per_cm": _f_or_none(obs.lower),
        "R_film_ohm": _f_or_none(obs.R_film_ohm),
        # NULL rather than a basis for a resistance that is not there.
        "R_film_basis": (obs.R_film_basis or None) if obs.R_film_ohm is not None else None,
    }


#: The ``fit_results`` columns :func:`_fit_provenance_columns` fills (T11.43).
FIT_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "calibration_hash", "calibration_stale_reason", "tand_floor",
    "phase_noise_at_ohm", "floor_row_ids", "floor_class_provisional",
    "regime_aware",
)
#: The ``fit_results`` columns :func:`_fit_provenance_columns` adds for floor and
#: ceiling provenance (``floor_provenance_persist_spec.md`` §3.3).
BOUND_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "floor_source", "floor_z_lookup_ohm", "ceiling_basis", "ceiling_f_hz",
    "ceiling_eps_deg", "ceiling_reason",
)
#: The column naming which calibration state the hash and reason above belong to.
CALIBRATION_STATE_COLUMN = "calibration_state"
#: The value-admission wave's columns and types (``eis_value_admission_wave_spec.md``
#: §5.3), named as :data:`~softae.analysis.eis.observation.ADMISSION_PROVENANCE_FIELDS`.
ADMISSION_COLUMN_TYPES: tuple[tuple[str, str], ...] = (
    ("conductance_check", "TEXT"), ("conductance_reason", "TEXT"),
    ("conductance_ratio", "REAL"), ("conductance_g_lo_S", "REAL"),
    ("conductance_f_hz", "REAL"), ("judgement", "TEXT"), ("judgement_reason", "TEXT"),
    ("floor_z_lookup_basis", "TEXT"), ("phase_floor_statistic", "TEXT"),
    ("floor_class_state", "TEXT"),
)
ADMISSION_COLUMNS: tuple[str, ...] = tuple(name for name, _ in ADMISSION_COLUMN_TYPES)
_ALL_PROVENANCE_COLUMNS = (FIT_PROVENANCE_COLUMNS + BOUND_PROVENANCE_COLUMNS
                           + (CALIBRATION_STATE_COLUMN,) + ADMISSION_COLUMNS)


def _str_or_none(value: Any) -> str | None:
    """A real ``str`` (``""`` included), else ``None`` — a Mock is not a hash."""
    return value if isinstance(value, str) else None


def _flag_or_none(value: Any) -> int | None:
    """``1``/``0`` for a real bool or int 0/1, else ``None``.

    ``None`` is *not stated*; folding it into ``0`` would spell an unknown like a
    checked "no" (``SUBAGENT_RULES`` §3.1(a)).
    """
    if isinstance(value, (bool, int)) and value in (0, 1):
        return int(value)
    return None


def _floor_row_ids_json(ids: Any) -> str | None:
    """``floor_row_ids`` as a JSON list, or ``None`` when the decision names none.

    ``None`` stays ``None``, never ``"[]"``: a decision that looked up no floor did not
    say *which* rows, and ``"[]"`` (the legacy single anchor) would claim none did.
    """
    if ids is None:
        return None
    try:
        return _safe_json([int(i) for i in ids])
    except (TypeError, ValueError):
        return None


def _fit_provenance_columns(source: Any | None) -> dict[str, Any]:
    """Calibration, phase-floor and ceiling provenance for one ``fit_results`` row.

    *source* is report-shaped — the ``report=`` or ``provenance=`` handed to
    ``record_fit``. The floor, ceiling and :data:`ADMISSION_COLUMNS` come from
    :func:`~softae.analysis.eis.observation.bound_provenance`, the one reading
    ``observation_json`` also takes, which reads its parts independently: a *source*
    without ``sigma`` keeps its floor columns and leaves the ceiling's NULL. Reading
    the admission columns here puts them on the ``provenance=`` route too (spec §1).
    The calibration columns come from
    :func:`~softae.analysis.eis.observation.calibration_identity`, NULL all three unless
    the source names a known state; ``regime_aware`` is read by ``getattr`` with a
    default (T11.43). **Never raises**: the router's
    fit row is worth more than its provenance. All NULL with no *source* —
    ``floor_source`` NULL is *not recorded*, which is what a row with no report honestly
    is; the values it takes otherwise are
    :data:`~softae.analysis.eis.observation.FLOOR_SOURCES`.
    """
    if source is None:
        return dict.fromkeys(_ALL_PROVENANCE_COLUMNS)
    bp = bound_provenance(source) or {}
    return {
        # '' survives `_str_or_none`: only the two reasons carry it (§12).
        **{name: (_f_or_none if sql == "REAL" else _str_or_none)(bp.get(name))
           for name, sql in ADMISSION_COLUMN_TYPES},
        **calibration_identity(source),
        "tand_floor": _f_or_none(bp.get("tand_floor")),
        "phase_noise_at_ohm": _f_or_none(bp.get("phase_noise_at_ohm")),
        "floor_row_ids": _floor_row_ids_json(bp.get("floor_row_ids")),
        "floor_class_provisional": _flag_or_none(bp.get("floor_class_provisional")),
        "regime_aware": _flag_or_none(
            getattr(getattr(source, "sigma", None), "regime_aware", None)),
        "floor_source": _str_or_none(bp.get("floor_source")),
        "floor_z_lookup_ohm": _f_or_none(bp.get("floor_z_lookup_ohm")),
        "ceiling_basis": _str_or_none(bp.get("ceiling_basis")),
        "ceiling_f_hz": _f_or_none(bp.get("ceiling_f_hz")),
        "ceiling_eps_deg": _f_or_none(bp.get("ceiling_eps_deg")),
        "ceiling_reason": _str_or_none(bp.get("ceiling_reason")),
    }


def _stored_phase_headroom(extra: dict[str, Any], report: Any | None,
                           provenance: Any | None) -> float | None:
    """``phase_headroom`` for one row: the report's, else the ``provenance=`` route's.

    NULL on a taken regime-B route (``floor_source = 'regime_b'``; operator ruling
    2026-12-04). No phase floor decided that label, so its floor columns are stored
    empty, and the whole-sweep headroom still riding on ``sigma`` would be one half of
    a ratio stored without the other. Only the column changes: the in-memory report,
    and every number computed from it, keep the value.
    """
    if extra.get("floor_source") == HEADROOM_REGIME_B:
        return None
    if report is None and provenance is not None:
        # `_fit_report_columns` fills this from a report; the provenance route carries
        # the same margin, and it is the number the floor columns divide.
        return _f_or_none(getattr(getattr(provenance, "sigma", None), "phase_headroom",
                                  None))
    return extra["phase_headroom"]


def _engine_label(engine: str, fit_result: Any) -> str:
    """Name the estimator that produced this row's ``R1``, not just the engine.

    Schema epoch 5. ``R1`` stays a REAL in ohms whichever route produced it, so
    nothing about the row's *shape* says whether it came from the CPE circuit fit or
    from the two-point Debye read — and [a53] records that the failure mode on this
    rig is precisely a biased ``R1`` flowing through **unlabelled**. A date in the
    epoch ledger cannot answer it either: the flag is per-configuration, so a database
    can hold both kinds written the same afternoon.

    ``engine`` is refined rather than joined by a second column, because that column
    already answers *what produced this number* — ``'legacy'``, ``'gated'``,
    ``'gated_two_point'``, and :data:`FIT_ENGINE_UNKNOWN` — and a parallel
    ``estimator`` column would be a second spelling of one fact, which is how two
    columns start disagreeing.

    Read off the **fit**, the same deviation :func:`_arc_columns` makes and for the
    same reason: a fit reaches this table from callers that pass no report at all, and
    a label that only survives on reported rows is a label that goes missing exactly
    where the epoch matters. Anything unlabelled is left exactly as it was.

    **The composition is what makes an undeclared row still useful.** The estimator is
    read off the fit, so it is known even when the engine is not: an undeclared
    two-point row lands as ``'unknown_two_point'``, which states the half that is
    evidenced and withholds the half that is not. That is also the row this function
    used to get most wrong — pre-gate diversion only happens on the gated path, so
    under ``[eis] engine = "gated"`` a report-less two-point fit was labelled bare
    ``'two_point'``, spelling *legacy* into the one population epoch 5 exists to keep
    separable. The ``!= "legacy"`` test below is unchanged and still means what it
    said; only its input stopped lying.
    """
    from softae.analysis.eis.engine import TWO_POINT

    if getattr(fit_result, "estimator", None) != TWO_POINT:
        return engine
    return f"{engine}_two_point" if engine != "legacy" else "two_point"


@dataclass(frozen=True)
class PredictedThicknessRecord:
    """A recorded thickness **and the basis it was computed on** (P.11).

    What :meth:`DataStore.predicted_thickness_record` returns. A thickness is
    ``final_volume_uL / area_mm2 * 1000``, so the quotient alone does not say what
    it means: the same column holds rows divided by 4.0 mm² and by 18.704 mm².

    ``area_mm2 is None`` means the denominator was **never recorded** — not that it
    was wrong, and emphatically not that it was 4.0. Such a thickness has an unknown
    basis and must read as unavailable to anything that divides by it. It is never
    rescaled: we cannot tell whether the row predates the 2026-08-07 area correction
    or ran on a board the correction never touched, and a rescale would manufacture
    a number for the rows that never needed one.

    ``method`` is the row's :data:`FORMULATION_THICKNESS_METHODS` tag, or ``None``
    when the row predates the column.
    """

    um: float
    area_mm2: float | None
    method: str | None


@dataclass(frozen=True)
class ObjectiveObservation:
    """One trial's stated objective and its kind ([e150]).

    What :meth:`DataStore.objective_observations` returns.

    ``kind`` is one of :data:`~softae.analysis.eis.observation.KINDS`. ``reported`` is
    the value, or the bound; ``lower`` is the interval's other side when the row has
    one (``None`` otherwise).
    """

    doe_id: int
    reported: float
    kind: str
    lower: float | None


# ---------------------------------------------------------------------------
# DataStore
# ---------------------------------------------------------------------------


class DataStore:
    """Project-scoped SQLite data store.

    Parameters
    ----------
    project_dir : str or Path
        Root of the project data directory.  Created if it does not
        exist, along with ``db/``, ``runs/``, and ``formulations/``
        subdirectories.
    db_filename : str
        Name of the SQLite file inside ``project_dir/db/``.
    """

    def __init__(
        self,
        project_dir: str | Path,
        db_filename: str = "softae.db",
    ) -> None:
        self.project_dir = Path(project_dir).expanduser().resolve()

        # Ensure canonical subdirectories exist.
        (self.project_dir / "db").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "runs").mkdir(exist_ok=True)
        (self.project_dir / "formulations").mkdir(exist_ok=True)

        db_path = self.project_dir / "db" / db_filename
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = sqlite3.Row

        # Create tables (idempotent).
        self._conn.executescript(_DDL)
        self._conn.commit()

        # Migrate existing databases: add config_hash column if missing.
        self._migrate_config_hash()
        # Migrate existing databases: add VFT/model columns to the thermal-fit table.
        self._migrate_thermal_columns()
        # Migrate existing databases: add annotation column if missing.
        self._migrate_annotation()
        # Migrate existing databases: record which channels a run abandoned.
        self._migrate_experiment_skipped_channels()
        # Migrate existing databases: record which process owns a run, so an
        # unfinished row can say whether it is live or crashed.
        self._migrate_experiment_owner_pid()
        # Migrate existing databases: add pump2_uL to formulations if missing.
        self._migrate_formulation_pump2()
        # Migrate existing databases: add stage_temp_pv_C to conditions if missing.
        self._migrate_conditions_stage_temp()
        # ...then rename the other two temperature columns after their instruments.
        # Must follow the line above: it can only rename a table that already has
        # all three columns, and it owns the temperature index for every database.
        self._migrate_conditions_temp_names()
        # ...and only then derive the resolved temperature from them: this one
        # reads all three source columns by their settled names, so it cannot run
        # before the rename above has given them those names.
        self._migrate_conditions_resolved_temperature()
        self._migrate_formulation_thickness()
        # Migrate existing databases: record the area a thickness was divided by.
        self._migrate_formulation_area()
        self._migrate_measurement_role()
        self._migrate_eis_calibrations()
        self._migrate_fixture_corrections()
        self._migrate_thickness()
        self._migrate_fit_gate_columns()
        # Tier 2 component 3: the modality/payload contract on `measurements`.
        self._migrate_modality()
        # Tier 2 component 6: the sample-identity spine's other two anchors.
        self._migrate_formulation_sample_uuid()
        self._migrate_doe_outcome()
        # T11.33: the settle evidence a measurement was taken under, board-level
        # and per-well, so a stored row says how strong its own claim is.
        self._migrate_measurement_settle_verdict()
        # The per-campaign escalation counters, which the resume path reads by name.
        self._migrate_campaign_checkpoint_counters()
        # [e150] / R3: a stated σ or objective, and what kind of claim it is.
        self._migrate_censored_observation_columns()
        # T11.43: which calibration and phase floor a fit was read against.
        self._migrate_fit_provenance_columns()
        # D2 (rung 3c): every well's stated observation, admitted or not.
        self._migrate_doe_observation_column()
        # Slice 2 (L3): the empty-electrode capacitance a regime-B arc is read against.
        self._migrate_cell_capacitance()
        # A commissioning read recorded with the part out of circuit, marked unusable.
        self._migrate_measurement_invalid_reason()
        # Which floor a label was judged against, and a bound's ceiling or its absence.
        self._migrate_bound_provenance_columns()
        # Which calibration state the stored calibration hash and reason belong to.
        self._migrate_calibration_state_column()
        # The ± the operator stated on a reference part's entered value, NULL if not.
        self._migrate_nominal_uncertainty()
        # The value-admission wave: conductance test, judgement, floor lookup basis.
        self._migrate_admission_wave_columns()
        # LAST, always: the ledger records the epochs every migration above has
        # just finished establishing, so it must not claim them before they hold.
        self._migrate_schema_version()

        logger.info(
            "data_store_opened",
            project_dir=str(self.project_dir),
            db=str(db_path),
        )

    # ── Run lifecycle ───────────────────────────────────────────────────

    def _run_id_taken(self, run_id: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM experiments WHERE run_id = ? LIMIT 1", (run_id,)
        ).fetchone() is not None

    def start_run(
        self,
        workflow_name: str,
        config_snapshot: str = "{}",
        *,
        mode: str = "full",
        pcb_name: str | None = None,
        eis_preset: str | None = None,
        campaign: str = "dev",
        quality: str = "explore",
        config_hash: str = "",
        annotation: str = "",
    ) -> str:
        """Begin a new experiment run.

        Returns the generated ``run_id`` string, which also serves as
        the filesystem directory name under ``runs/``.
        """
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_name = workflow_name.replace(" ", "_")
        run_id = f"{ts}_{safe_name}"

        # The stamp has one-second resolution, which is ample for a rig run and not
        # ample for a batch of imports: seven `softae-commission import` calls in a
        # loop collide and all but the first raise
        # `UNIQUE constraint failed: experiments.run_id`, mid-batch, having already
        # written their EIS file to disk. Suffix rather than widen the stamp, so every
        # historical run_id keeps its exact spelling and the format stays sortable.
        if self._run_id_taken(run_id):
            base = run_id
            for n in range(2, 1000):
                run_id = f"{base}_{n}"
                if not self._run_id_taken(run_id):
                    break
            else:
                raise RuntimeError(
                    f"could not allocate a run_id from {base} after 999 attempts")
            logger.debug("run_id_deduplicated", base=base, run_id=run_id)

        # Create run directories.
        run_dir = self.project_dir / "runs" / run_id
        (run_dir / "eis").mkdir(parents=True, exist_ok=True)
        (run_dir / "images").mkdir(exist_ok=True)

        # Persist config snapshot to disk — verbatim (``newline=""``), so a
        # snapshot of the config file still hashes to the run's ``config_hash``
        # rather than having its line endings rewritten on Windows.
        (run_dir / "config_snapshot.toml").write_text(
            config_snapshot, encoding="utf-8", newline=""
        )

        # Write annotation as a plain-text notes file for quick identification.
        if annotation:
            notes_path = run_dir / f"{run_id}_notes.txt"
            notes_path.write_text(annotation, encoding="utf-8")

        self._conn.execute(
            """INSERT INTO experiments
               (run_id, started_at, workflow_name, workflow_mode,
                campaign, quality, pcb_name, eis_preset,
                config_snapshot_json, config_hash, annotation, status,
                owner_pid)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)""",
            (
                run_id,
                _now_iso(),
                workflow_name,
                mode,
                campaign,
                quality,
                pcb_name,
                eis_preset,
                config_snapshot,
                config_hash,
                annotation,
                # Who to ask, later, whether this run is still going. Stamped at
                # the one place a run row is created, so no writer has to
                # remember: the row itself carries the answer that
                # `unfinished_runs()` otherwise has to get from the rig lock —
                # an external oracle that several tools never populate.
                os.getpid(),
            ),
        )
        self._conn.commit()

        logger.info("run_started", run_id=run_id)
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str = "done",
        *,
        skipped_channels: Sequence[Any] | None = None,
    ) -> None:
        """Mark *run_id* as finished with the given *status*.

        ``skipped_channels`` is three-valued, and the caller decides which of the
        three it is entitled to:

        ``None`` (default)
            Leave the column alone. A caller that does not track skips must not
            claim there were none — every existing caller lands here.
        ``[]``
            Recorded as none skipped. Only a caller that *counted* may say this.
        ``[3, 7]``
            These channels were abandoned; the wells are not real.

        The status vocabulary in use is ``running`` / ``done`` / ``partial`` /
        ``aborted`` / ``error`` / ``interrupted`` (plus the campaign loop's
        ``converged`` / ``stopped``). ``partial`` is what a plate that finished
        every step it attempted but abandoned channels along the way is entitled
        to: ``done`` overstates it and ``error`` understates it, and the run
        genuinely produced usable wells.
        """
        if skipped_channels is None:
            self._conn.execute(
                "UPDATE experiments SET finished_at = ?, status = ? WHERE run_id = ?",
                (_now_iso(), status, run_id),
            )
        else:
            self._conn.execute(
                "UPDATE experiments SET finished_at = ?, status = ?, "
                "skipped_channels = ? WHERE run_id = ?",
                (_now_iso(), status,
                 json.dumps([_as_channel(c) for c in skipped_channels]), run_id),
            )
        self._conn.commit()
        logger.info("run_finished", run_id=run_id, status=status,
                    skipped_channels=skipped_channels)

    def run_skipped_channels(self, run_id: str) -> list[Any] | None:
        """Channels abandoned during *run_id* — ``None`` when never recorded.

        The read side of :meth:`finish_run`'s three states, kept here rather than
        left to every caller's own ``json.loads``: an empty list and a NULL mean
        different things, and a decoder written per-caller is where that
        distinction gets flattened.
        """
        row = self._conn.execute(
            "SELECT skipped_channels FROM experiments WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None or row[0] is None:
            return None
        return json.loads(row[0])

    def run_outcome(self, run_id: str) -> dict[str, Any] | None:
        """How *run_id* ended — ``None`` when there is no such row.

        Returns ``{"status": str, "finished": bool}``. Both halves are needed and
        neither substitutes for the other:

        ``status``
            The vocabulary :meth:`finish_run` documents. It says which *exit
            path* closed the row.
        ``finished``
            ``finished_at IS NOT NULL`` — whether anything closed the row **at
            all**. A hard kill leaves ``status`` at its ``'running'`` default
            with ``finished_at`` NULL, and the next launch's recovery sweep
            (:func:`softae.core.shutdown.record_unclean_shutdown`) only later
            rewrites it to ``'interrupted'``. A reader that asked for the status
            alone, before that sweep ran, would see ``'running'`` and have no way
            to tell "died mid-run" from "running right now".

        Read-only, and the read side of :meth:`finish_run` in the same way
        :meth:`run_skipped_channels` is: the ``finished_at``-NULL convention is
        stated once here rather than re-derived by every caller that needs it.
        """
        row = self._conn.execute(
            "SELECT status, finished_at FROM experiments WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return {"status": row[0], "finished": row[1] is not None}

    # ── Path helpers ────────────────────────────────────────────────────

    def eis_dir(self, run_id: str) -> Path:
        """Return the EIS data directory for a run."""
        return self.project_dir / "runs" / run_id / "eis"

    def run_dir(self, run_id: str) -> Path:
        """Return the top-level directory for a run."""
        return self.project_dir / "runs" / run_id

    def payload_dir(self, run_id: str, modality: str) -> Path:
        """Directory for a modality's scientific payloads (spec §7a).

        ``runs/<run_id>/data/<modality>/`` — partitioned by modality rather than
        pooled, so a new modality adds a directory instead of colliding with EIS
        filenames, and so a reader can enumerate one modality without opening
        files to discover their kind. Deliberately a sibling of ``eis/`` rather
        than inside it: the ``.txt`` tree is transitional and will retire, and
        nesting the durable format under the doomed one would make that removal a
        migration.
        """
        return self.run_dir(run_id) / "data" / str(modality or "eis")

    # ── Measurement recording ───────────────────────────────────────────

    def record_measurement(
        self,
        run_id: str,
        eis_result: EISResult,
        *,
        electrode_x_mm: float | None = None,
        electrode_y_mm: float | None = None,
        role: str = "sample",
        fixture_id: str | None = None,
        nominal_value: float | None = None,
        electrode_mode: str = "unknown",
        thermal_history: str = "",
        sweep_order: int | None = None,
        re_connection: str = "unverified",
        re_contact_verified: bool = False,
        modality: str = "eis",
        payload_path: str | None = None,
        payload_format: str | None = None,
        sample_uuid: str | None = None,
        certification: str | None = None,
        well_verdict: str | None = None,
        rate_per_hour: float | None = None,
        upper_bound_per_hour: float | None = None,
        nominal_uncertainty_pct: float | None = None,
    ) -> int:
        """Persist one EIS measurement row.

        The caller must save the EIS file to disk (via
        ``eis_result.save()``) **before** calling this method.
        Returns the new ``measurement_id``.

        *role* is what makes commissioning cost almost no new code (E2): a blank is
        an EIS spectrum with the same columns, the same file format and the same
        conditions row as a sample, so it takes this identical path and only the tag
        differs. ``sample`` is the default, so every existing caller is unchanged and
        every pre-existing row is already correct.

        *fixture_id* ties a commissioning artifact to the hardware it was taken on —
        a short blank measured before a board swap must not be silently applied after
        one (framework §8.5).

        *nominal_value* is the reference part's **marked** value. It is recorded here
        rather than asked for again at derivation time because it is not recoverable
        later: nobody remembers which resistor was in the socket weeks ago, and the
        marking disagreeing with the measurement is the check that catches an
        unusable part (overhaul §3.7).

        The last four are overhaul §6's remaining mandatory-at-ingest fields. All
        default to *unrecorded* rather than to a plausible value, for the same reason
        ``electrode_mode`` defaults to ``'unknown'``: a default that looks like an
        answer destroys the distinction the column exists to make. ``sweep_order`` in
        particular is ``None``, not ``0`` — zero would make every legacy row claim to
        be the first measurement of its sweep, which is exactly the drift signal it is
        meant to support.

        The last four are the Tier-2 modality contract (see :meth:`_migrate_modality`
        for why ``modality`` alone carries a non-absent default). ``payload_path`` and
        ``payload_format`` stay ``None`` here on every current call: the payload is
        written *after* this row exists, so that the file can name the row it belongs
        to, and :meth:`set_measurement_payload` attaches it. ``sample_uuid`` is
        accepted now and minted in T2.6.

        The final four are T11.33's settle annotation (see
        :meth:`_migrate_measurement_settle_verdict`). *certification* is the
        **board's** ``SETTLE_*`` word and *well_verdict* **this well's own**
        ``WellVerdict.word``; they are separate parameters because they answer
        different questions and routinely disagree. *well_verdict* is filled under
        either settle criterion — the deviation criterion names each well too
        since F6 S3 — and its vocabulary lives in
        :mod:`softae.analysis.equilibration` (see ``WellVerdict``), not here.
        *rate_per_hour* and *upper_bound_per_hour* come only from the rate
        criterion and are stored exactly as ``WellVerdict`` carries them —
        ln-units per hour — with no rescaling.

        All four default to ``None`` and are stored as NULL, which means *this
        read was not annotated*: a caller with no settle phase behind it (a manual
        sweep, a commissioning blank) passes nothing and the row says so, rather
        than claiming a verdict nobody reached. There is no sentinel; ``None`` in
        is NULL out, including for the two floats, where ``0.0`` would be a
        perfectly settled sample.

        *nominal_uncertainty_pct* is the ± half-width, in percent, of *nominal_value*
        (part tolerance or meter accuracy). ``None`` is stored as NULL and means *not
        stated*; zero is refused rather than stored, so unknown can never read as exact.

        :raises ValueError: if *nominal_uncertainty_pct* is given without a
            *nominal_value*, or is not finite, or is not in ``0 < u < 100``. **No row
            is written.**
        :raises ValueError: if *role* is one of
            :data:`~softae.analysis.eis.calibration.TWO_TERMINAL_ROLES` and
            *electrode_mode* is not ``'two'``. Such a row is uncalibratable in
            principle rather than merely uncalibrated (R24/F17), so it is refused at
            the boundary instead of being stored and discovered later. **No row is
            written.** A *sample* is unconstrained and keeps the ``'unknown'``
            default. Historical rows are untouched — the sanctioned way to rescue one
            stays ``commission.py --declare-electrode-mode``, which records the
            operator's assertion *as* an assertion.
        """
        role = str(role or "sample")
        if role not in MEASUREMENT_ROLES:
            logger.warning(
                "measurement_role_unknown", role=role, known=MEASUREMENT_ROLES,
                msg="recording as 'sample' — an unknown role must not silently "
                    "become a calibration artifact",
            )
            role = "sample"

        # R24/F17 write boundary. `electrode_mode_ok` already computes exactly this
        # answer, but until now only at *derive* time (workflows/commissioning.py) and
        # at *import* time (tools/commission.py) — nothing asked it at write time, so a
        # two-terminal role could commit with mode 'unknown' and become permanently
        # uncalibratable, needing an operator's memory of the bench state to rescue it
        # (measurement_id 1931, ch32's 2026-08-05 short). This is the convergence point
        # of all three write paths, and the ONLY one `reference_r_misplaced_lead` ever
        # passes through — it is not in COMMISSIONING_ROLES, so it has no CLI path at
        # all and no guard upstream of here could reach it.
        #
        # The predicate is REUSED rather than restated: two functions computing the same
        # fact would be free to drift, and this one carries the F17 reasoning in the
        # refusal text the caller sees.
        #
        # Deliberately placed *after* the coercion above, not before: the check must
        # judge the role that will actually be stored. A typo'd role has already become
        # 'sample' by here and so cannot trip this guard — which is right, since it is
        # not being filed as a calibration artifact either.
        mode = str(electrode_mode or "unknown")
        if role in TWO_TERMINAL_ROLES:
            ok, why = electrode_mode_ok(role, mode)
            if not ok:
                raise ValueError(
                    f"cannot record a '{role}' measurement with "
                    f"electrode_mode={mode!r}: {why}"
                )

        # Checked here for the R24 guard's reason: both write paths (the router and
        # `import`) converge on this INSERT, so one refusal covers them both.
        if nominal_uncertainty_pct is not None:
            u = float(nominal_uncertainty_pct)
            if nominal_value is None:
                raise ValueError(
                    f"nominal_uncertainty_pct={u!r} given without a nominal_value; "
                    "it is the uncertainty of that value")
            if not (math.isfinite(u) and 0.0 < u < 100.0):
                raise ValueError(
                    f"nominal_uncertainty_pct={u!r} must be finite and in 0 < u < 100; "
                    "pass None when not known")
            nominal_uncertainty_pct = u

        # Make file path relative to project_dir for portability.
        rel_path: str | None = None
        if eis_result.raw_file_path:
            try:
                rel_path = str(
                    Path(eis_result.raw_file_path).relative_to(self.project_dir)
                )
            except ValueError:
                rel_path = eis_result.raw_file_path

        freq = eis_result.frequency
        cur = self._conn.execute(
            """INSERT INTO measurements
               (run_id, channel, electrode_x_mm, electrode_y_mm,
                timestamp, npts, f_min_hz, f_max_hz,
                measurement_time_s, eis_file_path, eis_params_json,
                role, fixture_id, nominal_value, electrode_mode,
                thermal_history, sweep_order, re_connection, re_contact_verified,
                modality, payload_path, payload_format, sample_uuid,
                certification, well_verdict, rate_per_hour,
                upper_bound_per_hour, nominal_uncertainty_pct)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                eis_result.channel,
                electrode_x_mm,
                electrode_y_mm,
                eis_result.timestamp.isoformat()
                if isinstance(eis_result.timestamp, datetime)
                else str(eis_result.timestamp),
                eis_result.npts,
                float(freq.min()) if len(freq) else None,
                float(freq.max()) if len(freq) else None,
                eis_result.measurement_time_s,
                rel_path,
                _safe_json(eis_result.eis_params),
                role,
                fixture_id,
                float(nominal_value) if nominal_value is not None else None,
                str(electrode_mode or "unknown"),
                str(thermal_history or ""),
                int(sweep_order) if sweep_order is not None else None,
                str(re_connection or "unverified"),
                1 if re_contact_verified else 0,
                str(modality or "eis"),
                # Normalised to None, never '': an empty string would be a path
                # that has been recorded, and every reader that only checks for
                # None would then try to open it.
                payload_path or None,
                payload_format or None,
                sample_uuid or None,
                # T11.33. `or None` on the two words, matching the three lines
                # above: '' is not a verdict, and a reader checking `is None`
                # must not be handed one. The two floats take an explicit
                # `is not None` instead — 0.0 is a real rate (a sample that did
                # not move at all), and `or None` would silently erase it.
                certification or None,
                well_verdict or None,
                float(rate_per_hour) if rate_per_hour is not None else None,
                float(upper_bound_per_hour)
                if upper_bound_per_hour is not None else None,
                nominal_uncertainty_pct,
            ),
        )
        self._conn.commit()
        mid = cur.lastrowid
        logger.debug("measurement_recorded", measurement_id=mid,
                     channel=eis_result.channel, role=role,
                     electrode_mode=electrode_mode, modality=modality)
        return mid  # type: ignore[return-value]

    def set_measurement_payload(
        self,
        measurement_id: int,
        payload_path: str | Path | None,
        payload_format: str | None = "netcdf4",
    ) -> None:
        """Attach a written payload file to an existing measurement row.

        Separate from :meth:`record_measurement` because of an ordering the
        payload itself imposes: the file's ``attrs`` carry ``measurement_id`` so a
        file on disk points back at its row, which means the row must exist first.
        The alternative — writing the file before the INSERT — costs either that
        backlink or a second write of the whole payload.

        The consequence is that the columns are only ever set for a file that is
        already on disk. A failed write simply never calls this, and the row keeps
        its NULLs, which is the honest record: **there is no payload.** A path
        written ahead of the file would be a row asserting a file that does not
        exist.

        *payload_path* is stored **relative to** ``project_dir`` when it lies
        inside it, matching ``eis_file_path`` — a project directory must survive
        being moved or copied to another machine.
        """
        rel: str | None = None
        if payload_path:
            rel = str(payload_path)
            try:
                rel = str(Path(payload_path).relative_to(self.project_dir))
            except ValueError:
                pass

        self._conn.execute(
            "UPDATE measurements SET payload_path = ?, payload_format = ? "
            "WHERE measurement_id = ?",
            (rel, (payload_format or None) if rel else None, int(measurement_id)),
        )
        self._conn.commit()
        logger.debug("measurement_payload_recorded",
                     measurement_id=measurement_id, payload_path=rel,
                     payload_format=payload_format)

    def measurement_invalid_reason(self, measurement_id: int) -> str | None:
        """Why *measurement_id* is marked unusable, ``None`` if it is not.

        Raises ``ValueError`` for an id with no row, so "not marked" is never the
        answer to a mistyped id.
        """
        row = self._conn.execute(
            "SELECT invalid_reason FROM measurements WHERE measurement_id = ?",
            (int(measurement_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"No measurement with id {measurement_id}")
        return row["invalid_reason"]

    def set_measurement_invalid(self, measurement_id: int, reason: str) -> str | None:
        """Mark a row unusable; returns the reason it replaced, ``None`` if it was valid.

        Only ``invalid_reason`` changes. Role, nominal, files and fits stay, so the row
        still says what was attempted and an undo restores it exactly.
        """
        text = str(reason or "").strip()
        if not text:
            raise ValueError("marking a measurement invalid needs a reason")
        previous = self.measurement_invalid_reason(measurement_id)
        self._write_invalid_reason(measurement_id, text)
        return previous

    def clear_measurement_invalid(self, measurement_id: int) -> str | None:
        """Undo :meth:`set_measurement_invalid`; returns the reason that was cleared."""
        previous = self.measurement_invalid_reason(measurement_id)
        self._write_invalid_reason(measurement_id, None)
        return previous

    def _write_invalid_reason(self, measurement_id: int, reason: str | None) -> None:
        self._conn.execute(
            "UPDATE measurements SET invalid_reason = ? WHERE measurement_id = ?",
            (reason, int(measurement_id)),
        )
        self._conn.commit()
        logger.info("measurement_invalid_reason_set",
                    measurement_id=int(measurement_id), reason=reason)

    # ── Conditions recording ────────────────────────────────────────────

    def record_conditions(
        self,
        measurement_id: int,
        stage: str,
        *,
        stage_temp_sp_C: float | None = None,
        chamber_air_C: float | None = None,
        stage_temp_pv_C: float | None = None,
        rh_sp_pct: float | None = None,
        rh_pv_pct: float | None = None,
        notes: str = "",
    ) -> int:
        """Record an environmental-conditions snapshot for a measurement.

        Multiple snapshots per measurement are expected — one per
        experimental stage (``"formulation"``, ``"processing"``,
        ``"measurement"``, ``"anneal"``, etc.).

        **Three temperatures, two instruments.** Each column names the
        instrument that wrote it, because the earlier names (``temp_sp_C`` /
        ``temp_pv_C``) read as one controller's SP/PV pair and were not:

        ===================  ==================================  ================
        Column               Instrument                          What it is
        ===================  ==================================  ================
        ``stage_temp_sp_C``  temperature controller (Modbus)     stage setpoint
        ``stage_temp_pv_C``  temperature controller (Modbus)     stage PV — sample
        ``chamber_air_C``    humidity controller (I²C sensor)    chamber air
        ===================  ==================================  ================

        Only the first two are a pair. Nothing sets ``chamber_air_C``; it is air
        in the enclosure and ran up to 42 °C below the stage on run
        ``20260811T023757Z``.

        **The choice between them is made here, once** (schema epoch 4). Every
        row also stores what
        :func:`softae.analysis.conditions.resolve_temperature_C` says about it:
        ``temperature_C`` — the sample's temperature, ``NULL`` when no
        thermometer spoke — and ``temperature_source``, one of
        :data:`~softae.analysis.conditions.TEMPERATURE_SOURCES` or
        ``'unavailable'``, never ``NULL``. Consumers read those two columns
        rather than re-deriving the precedence; the resolver remains the only
        place the precedence is written down.

        Returns the new ``condition_id``.
        """
        run_id = self._run_id_for_measurement(measurement_id)
        temperature_C, temperature_source = resolve_temperature_C(
            stage_pv_C=stage_temp_pv_C,
            stage_sp_C=stage_temp_sp_C,
            chamber_air_C=chamber_air_C,
        )
        cur = self._conn.execute(
            """INSERT INTO conditions
               (measurement_id, run_id, stage, timestamp,
                stage_temp_sp_C, chamber_air_C, stage_temp_pv_C,
                temperature_C, temperature_source,
                rh_sp_pct, rh_pv_pct, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                measurement_id,
                run_id,
                stage,
                _now_iso(),
                stage_temp_sp_C,
                chamber_air_C,
                stage_temp_pv_C,
                # NaN never reaches the REAL column: 'no thermometer spoke' is
                # NULL + 'unavailable', one state with one spelling.
                _f_or_none(temperature_C),
                temperature_source,
                rh_sp_pct,
                rh_pv_pct,
                notes,
            ),
        )
        self._conn.commit()
        cid = cur.lastrowid
        logger.debug(
            "conditions_recorded",
            condition_id=cid,
            measurement_id=measurement_id,
            stage=stage,
        )
        return cid  # type: ignore[return-value]

    # ── Fit recording ───────────────────────────────────────────────────

    def record_fit(
        self,
        measurement_id: int,
        fit_result: Any,
        *,
        L_cm: float | None = None,
        t_cm: float | None = None,
        w_cm: float | None = None,
        report: Any | None = None,
        observation: SigmaObservation | None = None,
        provenance: Any | None = None,
    ) -> int:
        """Persist a circuit-fit result linked to a measurement.

        *fit_result* is expected to be a
        :class:`~softae.analysis.circuit_fitting.FitResult` instance.

        *report* is an optional
        :class:`~softae.analysis.eis.report.SpectrumReport` from either engine, and it
        is **the only thing that tells this method which engine ran**. When absent the
        gate columns take their defaults and ``engine`` records
        :data:`FIT_ENGINE_UNKNOWN` — not ``'legacy'``, which would be a claim about
        physics made by a method that was handed no evidence for it, and which
        silently inverts as soon as ``[eis] engine`` is ``gated``. Pass *report* to
        get a labelled row; of the four call sites only ``eis-validate`` does. The
        router, the Manual tab and the Analysis browser pass ``provenance=report``.

        The four ``arc_*`` columns and the five goodness-of-fit columns are the
        exceptions to that split: they come from *fit_result*, never from *report*,
        so they populate whether or not a report is passed. :func:`_arc_columns` and
        :func:`_fit_quality_columns` say why.

        :data:`SIGMA_OBSERVATION_COLUMNS` record the σ the engine stated and its kind
        — value, lower or upper bound — for every kind, admitted or not, from *report*
        or, failing that, from *observation* (a
        :class:`~softae.analysis.eis.observation.SigmaObservation`). *observation*
        fills **those five columns and nothing else**: every other column is exactly
        what the same call without it writes. ``sigma_S_per_cm`` is untouched either
        way: still ``K/R1`` from the legacy geometry, and NULL on a reported bound.

        :data:`FIT_PROVENANCE_COLUMNS` (T11.43), :data:`BOUND_PROVENANCE_COLUMNS` and
        :data:`CALIBRATION_STATE_COLUMN` record the calibration and phase floor the row
        was read against and the ceiling a bound states (or why none), from *report*
        or, failing that, from *provenance* — a report-shaped object consulted for
        **those fourteen columns plus** ``phase_headroom`` **and nothing else**, so a
        caller can record what the report was read against without passing
        ``report=`` and moving the gate columns (P.18); :data:`ADMISSION_COLUMNS` ride
        the same route, so there are twenty-four. ``calibration_state`` (one of
        ``CALIBRATION_STATES``) is what tells an applied, stale, absent or unconsulted
        calibration apart; NULL is *not recorded*.
        ``phase_headroom`` is NULL on a taken regime-B route
        (:func:`_stored_phase_headroom`).

        Returns the new ``fit_id``.
        """
        sigma: float | None = None
        if (
            L_cm is not None
            and t_cm is not None
            and w_cm is not None
            and fit_result.R1
            and fit_result.R1 > 0
        ):
            # P.20 site 10. This was a *third* independent spelling of the σ formula
            # — not ``z_to_sigma``, not ``CellConstant.sigma``, living in the
            # persistence layer — so a correction to the physics could reach every
            # display and still miss the column readers actually query. The guards
            # above are unchanged; only the arithmetic moved onto the one
            # implementation intended to survive. ``K/R`` associates differently from
            # ``L/((R·t)·w)``, so a stored σ can differ from the old value in its
            # last bit and in no other way.
            sigma = CellConstant.from_legacy(L_cm, t_cm, w_cm).sigma(fit_result.R1)

        extra = _fit_report_columns(report)
        # DELIBERATE DEVIATION from the report-only convention one line above: the
        # arc columns are sourced from the *fit*, because the arc record is not in
        # any real report's gate log — `annotate_arc_closure` writes it to the fit
        # and nowhere else, so scanning `report` would silently NULL these columns.
        # See `_arc_columns`. `gate_log_json` is untouched by this and stays byte
        # for byte what `_fit_report_columns` produced; rows written since these
        # columns landed carry the literal "[]" there, and the older rows that
        # carried the record in the JSON are still read by `shadow_db`'s fallback.
        extra.update(_arc_columns(fit_result))
        # Same deviation, same reason: the goodness-of-fit metrics are computed
        # inside `fit_circuit` and hang on the fit, so they reach this table from the
        # three call sites that pass no report at all. See `_fit_quality_columns`.
        extra.update(_fit_quality_columns(fit_result))
        extra.update(_sigma_observation_columns(report, observation))
        # Same precedence as the observation columns: the report wins.
        extra.update(_fit_provenance_columns(report if report is not None else provenance))
        extra["phase_headroom"] = _stored_phase_headroom(extra, report, provenance)
        extra["engine"] = _engine_label(extra["engine"], fit_result)
        # A bounded σ is not a value.  Storing it in ``sigma_S_per_cm`` would let any
        # reader that does not check ``sigma_is_bound`` treat a ceiling as a
        # measurement, so the column is cleared and the bound travels separately. A
        # spectrum not judged states neither, so K/R1 must not survive here either (§3.3).
        if extra["sigma_is_bound"] or extra["report_mode"] == NOT_JUDGED:
            sigma = None

        run_id = self._run_id_for_measurement(measurement_id)
        cur = self._conn.execute(
            """INSERT INTO fit_results
               (measurement_id, run_id, model_name, R0, R1,
                sigma_S_per_cm, electrode_L_cm, electrode_t_cm, electrode_w_cm,
                success, error_msg, parameters_json, fitted_at,
                engine, gate_verdict, gate_log_json, n_points_used,
                n_points_dropped, report_mode, R_sum_ohm, R_sum_se_ohm,
                rho_series_bulk, sigma_is_bound, sigma_rel_unc, phase_headroom,
                model_free_R_ohm, K_per_cm, K_route, dead_height_cm,
                thickness_method, thickness_unc_cm,
                arc_state, arc_f_peak_hz, arc_f_low_hz, arc_phase_low_deg,
                chi2, chi2_reduced, r_squared, residual_rms_pct,
                residual_max_pct,
                sigma_reported_S_per_cm, sigma_kind, sigma_lower_S_per_cm,
                R_film_ohm, R_film_basis,
                calibration_hash, calibration_stale_reason, tand_floor,
                phase_noise_at_ohm, floor_row_ids, floor_class_provisional,
                regime_aware,
                floor_source, floor_z_lookup_ohm, ceiling_basis, ceiling_f_hz,
                ceiling_eps_deg, ceiling_reason, calibration_state,
                conductance_check, conductance_reason, conductance_ratio,
                conductance_g_lo_S, conductance_f_hz, judgement, judgement_reason,
                floor_z_lookup_basis, phase_floor_statistic, floor_class_state)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?,
                       ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                measurement_id,
                run_id,
                fit_result.model_name,
                fit_result.R0,
                fit_result.R1,
                sigma,
                L_cm,
                t_cm,
                w_cm,
                1 if fit_result.success else 0,
                fit_result.error_msg,
                _safe_json(
                    fit_result.parameters.tolist()
                    if isinstance(fit_result.parameters, np.ndarray)
                    else fit_result.parameters
                ),
                _now_iso(),
                extra["engine"],
                extra["gate_verdict"],
                extra["gate_log_json"],
                extra["n_points_used"],
                extra["n_points_dropped"],
                extra["report_mode"],
                extra["R_sum_ohm"],
                extra["R_sum_se_ohm"],
                extra["rho_series_bulk"],
                extra["sigma_is_bound"],
                extra["sigma_rel_unc"],
                extra["phase_headroom"],
                extra["model_free_R_ohm"],
                extra["K_per_cm"],
                extra["K_route"],
                extra["dead_height_cm"],
                extra["thickness_method"],
                extra["thickness_unc_cm"],
                extra["arc_state"],
                extra["arc_f_peak_hz"],
                extra["arc_f_low_hz"],
                extra["arc_phase_low_deg"],
                extra["chi2"],
                extra["chi2_reduced"],
                extra["r_squared"],
                extra["residual_rms_pct"],
                extra["residual_max_pct"],
                *(extra[name] for name in SIGMA_OBSERVATION_COLUMNS),
                *(extra[name] for name in FIT_PROVENANCE_COLUMNS),
                *(extra[name] for name in BOUND_PROVENANCE_COLUMNS),
                extra[CALIBRATION_STATE_COLUMN],
                *(extra[name] for name in ADMISSION_COLUMNS),
            ),
        )
        self._conn.commit()
        fid = cur.lastrowid
        logger.debug("fit_recorded", fit_id=fid, measurement_id=measurement_id)
        return fid  # type: ignore[return-value]

    # ── Formulation recording ───────────────────────────────────────────

    def record_formulation(
        self,
        run_id: str,
        channel: int,
        *,
        pump0_uL: float = 0.0,
        pump1_uL: float = 0.0,
        pump2_uL: float = 0.0,
        total_uL: float = 0.0,
        solution_name: str | None = None,
        dep_fraction: float | None = None,
        dispense_rate_uL_min: float | None = None,
        predicted_thickness_um: float | None = None,
        deposit_area_mm2: float | None = None,
        thickness_method: str | None = None,
        sample_uuid: str | None = None,
        notes: str = "",
    ) -> int:
        """Persist a formulation (dispense volumes) for one channel.

        ``predicted_thickness_um`` is the deposition twin's dry-film
        thickness (P7.6), or ``None`` when the twin could not speak. It is
        what lets the conductivity path use a *computed* ``t`` instead of a
        hand-typed one.

        ``deposit_area_mm2`` is the area that thickness was divided by, and
        ``thickness_method`` — one of :data:`FORMULATION_THICKNESS_METHODS` — which
        tier it came from (P.7). Both default to ``None``, so a caller with no twin
        writes ``NULL`` meaning *never recorded*, which stays distinct from an
        explicit ``'unavailable'`` meaning *recorded as absent*.

        ``sample_uuid`` (T2.6) is the identity of the physical sample this cast
        creates, minted by the caller at the moment a well is consumed. ``None``
        for every writer that has no well-consumption event to mint at — the row
        is then honestly anonymous rather than carrying an identity nothing else
        shares.
        """
        cur = self._conn.execute(
            """INSERT INTO formulations
               (run_id, channel, pump0_uL, pump1_uL, pump2_uL, total_uL,
                solution_name, dep_fraction, dispense_rate_uL_min,
                predicted_thickness_um, deposit_area_mm2, thickness_method,
                sample_uuid, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                channel,
                pump0_uL,
                pump1_uL,
                pump2_uL,
                total_uL,
                solution_name,
                dep_fraction,
                dispense_rate_uL_min,
                predicted_thickness_um,
                deposit_area_mm2,
                thickness_method,
                # Normalised to None, never '': an empty string is an identity
                # that has been recorded, and would join to every other row that
                # also failed to mint one.
                sample_uuid or None,
                notes,
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def predicted_thickness_um(self, run_id: str, channel: int) -> float | None:
        """The twin's dry-film thickness for a channel's cast (µm), or ``None``.

        ``None`` means *not available* — no formulation recorded, or the twin
        could not speak for it — and must never be silently read as zero: the
        conductivity path divides by ``t``.

        The most recent row wins if a channel was cast more than once, which
        matches how re-casting a well works elsewhere in the system.
        """
        row = self._conn.execute(
            """SELECT predicted_thickness_um FROM formulations
               WHERE run_id = ? AND channel = ?
               ORDER BY formulation_id DESC LIMIT 1""",
            (str(run_id), int(channel)),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            return float(row[0])
        except (TypeError, ValueError):
            return None

    def predicted_thickness_record(
        self, run_id: str, channel: int
    ) -> PredictedThicknessRecord | None:
        """The twin's thickness **with the area it was divided by** (P.11).

        :meth:`predicted_thickness_um` returns a quotient with no denominator, and
        a caller cannot tell a row cast against 4.0 mm² from one cast against
        18.704 mm² — a factor of 4.676 in the same column with the same units.
        This returns the pair, so a consumer can decide whether the number means
        anything before dividing σ by it.

        ``None`` when no formulation row exists for the channel, or the row records
        no thickness — the same absence :meth:`predicted_thickness_um` reports. A
        row that *has* a thickness always yields a record, even when its
        ``area_mm2`` is ``None``: **"the basis was never recorded" is a fact the
        caller needs**, and collapsing it into a plain ``None`` here would hide
        which of the two absences occurred.

        The most recent row wins, matching :meth:`predicted_thickness_um`.
        """
        row = self._conn.execute(
            """SELECT predicted_thickness_um, deposit_area_mm2, thickness_method
               FROM formulations
               WHERE run_id = ? AND channel = ?
               ORDER BY formulation_id DESC LIMIT 1""",
            (str(run_id), int(channel)),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            um = float(row[0])
        except (TypeError, ValueError):
            return None
        try:
            area = None if row[1] is None else float(row[1])
        except (TypeError, ValueError):
            area = None
        method = None if row[2] is None else str(row[2])
        return PredictedThicknessRecord(um=um, area_mm2=area, method=method)

    # ── DOE parameter recording ─────────────────────────────────────────

    def record_doe_parameter(
        self,
        run_id: str,
        channel: int,
        iteration: int,
        parameters: dict[str, Any],
        *,
        objective_value: float | None = None,
        acquisition_fn: str | None = None,
    ) -> int:
        """Persist one DOE / optimizer observation row.

        Returns the new ``doe_id``.
        """
        cur = self._conn.execute(
            """INSERT INTO doe_parameters
               (run_id, channel, iteration, parameters_json,
                objective_value, acquisition_fn)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                channel,
                iteration,
                _safe_json(parameters),
                objective_value,
                acquisition_fn,
            ),
        )
        self._conn.commit()
        doe_id = cur.lastrowid
        logger.debug(
            "doe_parameter_recorded",
            doe_id=doe_id,
            run_id=run_id,
            iteration=iteration,
        )
        return doe_id  # type: ignore[return-value]

    def update_doe_objective(
        self,
        doe_id: int,
        objective_value: float | None,
        *,
        kind: str = VALUE,
        reported: float | None = None,
        lower: float | None = None,
    ) -> None:
        """Set the objective for an existing DOE row: a value, or a bound ([e150]).

        ``kind="value"`` (the default, so positional callers are unchanged):
        ``objective_value`` is written exactly as before, and ``objective_reported``
        mirrors it with ``objective_kind='value'`` — or NULL kind when there is no
        finite number, which is *unmeasured*, not a value. *reported* and *lower* are
        ignored.

        ``kind="lower_bound"`` / ``"upper_bound"``: ``objective_value`` is written
        NULL **whatever was passed** — the column never holds a bound — and the bound
        goes to ``objective_reported`` with its kind; *lower* is the interval's other
        side, if any. Raises :class:`ValueError` for an unknown kind, or for a bound
        whose *reported* is missing or non-finite: a bound with no number is not an
        observation.

        **Which bounds to write is the caller's decision, not this method's:** R3(a)
        says only ADMITTED observations reach this table
        (``SigmaObservation.admitted``); an old-route bound belongs in ``fit_results``.
        """
        if kind not in OBSERVATION_KINDS:
            raise ValueError(
                f"unknown objective kind {kind!r}; expected one of {OBSERVATION_KINDS}")
        if kind == VALUE:
            stated = _finite_or_none(objective_value)
            row = (objective_value, stated, VALUE if stated is not None else None, None)
        else:
            bound = _finite_or_none(reported)
            if bound is None:
                raise ValueError(
                    f"a {kind} needs a finite reported number, got {reported!r}")
            row = (None, bound, kind, _finite_or_none(lower))
        self._conn.execute(
            "UPDATE doe_parameters SET objective_value = ?, objective_reported = ?, "
            "objective_kind = ?, objective_lower = ? WHERE doe_id = ?",
            (*row, doe_id),
        )
        self._conn.commit()

    #: The fields of a stated observation that :meth:`record_doe_observation`
    #: keeps — :class:`SigmaObservation`'s, read by name so any observation of
    #: that shape is accepted.
    DOE_OBSERVATION_FIELDS = ("kind", "reported", "lower", "regime", "regime_reason",
                              "basis", "admitted", "classified", "regime_aware",
                              "R_film_ohm", "R_film_basis")

    def record_doe_observation(self, doe_id: int, observation: Any) -> None:
        """Write what the engine stated for this well to ``observation_json`` (D2).

        Every observation the loop closes is recorded here — a told value, an
        admitted bound, an UNADMITTED bound, a classified spectrum with nothing
        stateable — because R3a keeps the objective columns admitted-only, and
        before this an unadmitted bound reached no table at all (rung 3c wells
        17, 20, 21: only ``events.jsonl`` held them). It is a record, never an
        objective: :meth:`objective_observations` does not read it.

        Every key in :attr:`DOE_OBSERVATION_FIELDS` is always written (``null``
        when the observation lacks it), so the record has one fixed shape apart from
        one conditional key: ``"unrouted"``, present only when a regime route replaced
        the report, holding the statement it displaced (the observation's ``unrouted``
        record). Non-finite numbers become ``null`` at the JSON boundary
        (:func:`_safe_json`).

        ``"calibration"`` is always written, immediately before ``"bound_provenance"``:
        the observation's
        :attr:`~softae.analysis.eis.observation.SigmaObservation.calibration` through
        ``calibration_json`` — a dict keyed by ``CALIBRATION_IDENTITY_FIELDS`` (all three
        ``null`` when the report states no calibration), ``null`` when not read, or a
        list of one per member when replicates disagreed. A row **without** the key
        predates it.

        ``"bound_provenance"`` is always written, last: the observation's
        :attr:`~softae.analysis.eis.observation.SigmaObservation.provenance` as a dict
        keyed by ``BOUND_PROVENANCE_FIELDS``, or ``null`` when it carries none (built
        by ``unmeasured`` alone, a replicate merge). A row **without** the key predates
        it — not recorded, which is a different fact from ``null`` and from a dict whose
        ``floor_source`` is ``"none"`` (read, no deciding floor).
        """
        record = {name: getattr(observation, name, None)
                  for name in self.DOE_OBSERVATION_FIELDS}
        unrouted = getattr(observation, "unrouted", None)
        if unrouted is not None:
            record["unrouted"] = dict(unrouted)
        record["calibration"] = calibration_json(getattr(observation, "calibration", None))
        provenance = getattr(observation, "provenance", None)
        record["bound_provenance"] = None if provenance is None else dict(provenance)
        self._conn.execute(
            "UPDATE doe_parameters SET observation_json = ? WHERE doe_id = ?",
            (_safe_json(record), int(doe_id)),
        )
        self._conn.commit()

    def objective_observations(
        self, campaign: str, *, run_id: str | None = None
    ) -> list[ObjectiveObservation]:
        """Every stated objective of *campaign*, values and bounds, in ``doe_id`` order.

        The one sanctioned way to read bounds back (e.g. on resume): ``objective_value``
        alone never holds one. *campaign* is ``experiments.campaign`` — the spec name
        the resume checkpoint is keyed by — so the result spans every run the campaign
        was started or resumed under. That includes a fresh restart under the same
        name after a cleared checkpoint; pass *run_id* to narrow to one run.

        A pre-feature row (NULL kind) with a non-NULL ``objective_value`` reads as a
        value, which is what it was. Rows that state nothing are omitted.
        """
        sql = ("SELECT d.doe_id, d.objective_value, d.objective_reported, "
               "d.objective_kind, d.objective_lower FROM doe_parameters d "
               "JOIN experiments e ON e.run_id = d.run_id WHERE e.campaign = ?")
        params: list[Any] = [str(campaign)]
        if run_id is not None:
            sql += " AND d.run_id = ?"
            params.append(str(run_id))
        out: list[ObjectiveObservation] = []
        for doe_id, value, reported, kind, lower in self._conn.execute(
                sql + " ORDER BY d.doe_id", params).fetchall():
            if kind is None:
                if value is None:
                    continue
                kind, reported = VALUE, value
            elif reported is None:
                reported = value
            if reported is None:
                continue
            out.append(ObjectiveObservation(
                doe_id=int(doe_id), reported=float(reported), kind=str(kind),
                lower=None if lower is None else float(lower)))
        return out

    def update_doe_outcome(
        self,
        *,
        outcome: str,
        run_id: str | None = None,
        channel: int | None = None,
        doe_id: int | None = None,
        failure_reason: str | None = None,
    ) -> int | None:
        """Record *why* a trial ended as it did (T3.1b). Returns the row updated.

        ``doe_id`` addresses a row exactly. Without one, the **most recent row for
        ``(run_id, channel)``** is updated — within a trial that is this trial's
        row, because the DOE row is written before the workflow runs.

        **The channel match falls back to the run's most recent row**, and that is
        not laziness: the three campaign paths do not agree on what ``channel``
        means here. The batched and placement paths tag each row with its real
        electrode, but the single-point path records ``channel=0`` — a trial-grain
        sentinel, because one suggestion cast across several replicate electrodes
        has no single channel. A strict channel match would therefore silently
        write nothing for every single-point campaign, which is the default one.
        The fallback keeps the precise case precise and the trial-grain case
        correct instead of quietly empty.

        Returns ``None`` — and writes nothing — when no row matches at all. A
        missing row means the caller is describing a trial this store never
        recorded, and inventing one would put a reason in the database with no
        experiment attached to it.
        """
        if doe_id is None:
            if run_id is None:
                return None
            row = None
            if channel is not None:
                row = self._conn.execute(
                    "SELECT doe_id FROM doe_parameters "
                    "WHERE run_id = ? AND channel = ? ORDER BY doe_id DESC LIMIT 1",
                    (run_id, int(channel)),
                ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT doe_id FROM doe_parameters "
                    "WHERE run_id = ? ORDER BY doe_id DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
            if row is None:
                return None
            doe_id = int(row[0])

        cur = self._conn.execute(
            "UPDATE doe_parameters SET outcome = ?, failure_reason = ? "
            "WHERE doe_id = ?",
            (str(outcome), failure_reason, int(doe_id)),
        )
        self._conn.commit()
        return int(doe_id) if cur.rowcount else None

    # ── Electrode occupancy (single-use wells, persistent across sessions) ──

    def record_electrode_cast(
        self,
        board_id: int,
        electrode: int,
        *,
        run_id: str | None = None,
        iteration: int | None = None,
        sample_uuid: str | None = None,
    ) -> None:
        """Mark ``(board_id, electrode)`` as cast (idempotent per well).

        ``sample_uuid`` (T2.6) names the sample now occupying the well, tying it
        to the ``formulations`` row that describes the cast and the
        ``measurements`` rows taken off it. ``None`` for callers with nothing to
        mint — the well is still recorded as occupied, which is what this table
        exists to say; only the identity is absent.

        The ``INSERT OR REPLACE`` means a re-cast *replaces* the identity rather
        than accumulating one, which is correct: a re-cast well holds a new
        physical sample, and the previous one's rows keep the old uuid, so the
        two remain distinguishable in exactly the case ``(run_id, channel)``
        cannot separate them.
        """
        self._conn.execute(
            "INSERT OR REPLACE INTO electrode_occupancy "
            "(board_id, electrode, run_id, iteration, cast_at, sample_uuid) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (int(board_id), int(electrode), run_id, iteration, _now_iso(),
             sample_uuid or None),
        )
        self._conn.commit()

    def occupied_electrodes(self, board_id: int) -> set[int]:
        """Electrodes already cast on ``board_id`` (empty for a fresh board)."""
        rows = self._conn.execute(
            "SELECT electrode FROM electrode_occupancy WHERE board_id = ?",
            (int(board_id),),
        ).fetchall()
        return {int(r[0]) for r in rows}

    def set_active_board(self, board_id: int, *, commit: bool = True) -> int:
        """Persist the active board pointer (call on a confirmed replacement).

        Durable immediately, so a swap is not lost when the session ends before
        any cast reaches the fresh plate.  Never moves the pointer backwards —
        board ids are monotonic per project. Returns the pointer as written.

        ``commit=False`` leaves the write in the caller's transaction, so a board
        swap that names its plate commits the pointer and the name together
        (``board_registry.advance_and_assign``).
        """
        board_id = max(int(board_id), self.current_board_id())
        self._conn.execute(
            "INSERT OR REPLACE INTO board_state (id, board_id, updated_at) "
            "VALUES (1, ?, ?)",
            (board_id, _now_iso()),
        )
        if commit:
            self._conn.commit()
        return board_id

    # ── Waste + board inventory (physical limits; see core/consumables.py) ────

    def _kv_get(self, key: str) -> float | None:
        row = self._conn.execute(
            "SELECT value FROM rig_state WHERE key = ?", (str(key),)
        ).fetchone()
        return None if row is None else float(row[0])

    def _kv_set(self, key: str, value: float) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO rig_state (key, value, updated_at) "
            "VALUES (?, ?, ?)",
            (str(key), float(value), _now_iso()),
        )
        self._conn.commit()

    # Text-valued rig state. `rig_state.value` is declared REAL, but SQLite's
    # typing is per-value rather than per-column, so a TEXT value stores and
    # round-trips faithfully. Kept as a separate accessor pair rather than
    # loosening `_kv_get`, whose float contract every numeric caller relies on.
    def _kv_get_text(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM rig_state WHERE key = ?", (str(key),)
        ).fetchone()
        return None if row is None else str(row[0])

    def _kv_set_text(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO rig_state (key, value, updated_at) "
            "VALUES (?, ?, ?)",
            (str(key), str(value), _now_iso()),
        )
        self._conn.commit()

    def waste_level_uL(self) -> float | None:
        """Waste accumulated since the container was last emptied (µL)."""
        return self._kv_get("waste_level_uL")

    def set_waste_level(self, level_uL: float) -> None:
        self._kv_set("waste_level_uL", max(0.0, float(level_uL)))

    def spare_boards(self) -> int | None:
        """Fresh electrode plates on hand, or ``None`` when undeclared."""
        value = self._kv_get("spare_boards")
        return None if value is None else int(value)

    def set_spare_boards(self, n: int) -> None:
        self._kv_set("spare_boards", max(0, int(n)))

    # ── Campaign checkpoints (resume durability; see core/campaign_resume.py) ──

    def save_campaign_checkpoint(
        self,
        campaign: str,
        *,
        iteration: int,
        run_id: str | None = None,
        loop_state: str | None = None,
        board_id: int | None = None,
        spec_json: str | None = None,
        optimizer_json: str | None = None,
        rh_ceiling_streak: int = 0,
        consecutive_failures: int = 0,
    ) -> None:
        """Record (or replace) the resume point for *campaign*.

        A single ``INSERT OR REPLACE`` so the write is atomic: a crash mid-write
        leaves the previous checkpoint intact rather than a half-updated one.
        Call it **after** the iteration's observation has been told to the
        optimizer — see the schema note on ordering.

        ``rh_ceiling_streak`` (consecutive RH-decided equilibrate phases) and
        ``consecutive_failures`` (consecutive failed/unmeasured trials) are the
        two escalation counters. Both default to ``0`` and the write replaces the
        whole row, so a caller that tracks either must pass it on **every** call
        or the count is lost — which is the same contract every other column here
        already has.
        """
        self._conn.execute(
            "INSERT OR REPLACE INTO campaign_checkpoints "
            "(campaign, run_id, iteration, loop_state, board_id, spec_json, "
            " optimizer_json, rh_ceiling_streak, consecutive_failures, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(campaign), run_id, int(iteration), loop_state,
             None if board_id is None else int(board_id),
             spec_json, optimizer_json, max(0, int(rh_ceiling_streak)),
             max(0, int(consecutive_failures)), _now_iso()),
        )
        self._conn.commit()

    def campaign_checkpoint(self, campaign: str) -> dict[str, Any] | None:
        """The saved resume point for *campaign*, or ``None``."""
        row = self._conn.execute(
            "SELECT campaign, run_id, iteration, loop_state, board_id, "
            "spec_json, optimizer_json, rh_ceiling_streak, consecutive_failures, "
            "updated_at "
            "FROM campaign_checkpoints WHERE campaign = ?",
            (str(campaign),),
        ).fetchone()
        if row is None:
            return None
        keys = ("campaign", "run_id", "iteration", "loop_state", "board_id",
                "spec_json", "optimizer_json", "rh_ceiling_streak",
                "consecutive_failures", "updated_at")
        return dict(zip(keys, row))

    def campaign_checkpoints(self) -> list[dict[str, Any]]:
        """All saved resume points, newest first (for a resume picker)."""
        rows = self._conn.execute(
            "SELECT campaign, run_id, iteration, loop_state, board_id, updated_at "
            "FROM campaign_checkpoints ORDER BY updated_at DESC"
        ).fetchall()
        keys = ("campaign", "run_id", "iteration", "loop_state", "board_id",
                "updated_at")
        return [dict(zip(keys, r)) for r in rows]

    def clear_campaign_checkpoint(self, campaign: str) -> None:
        """Drop the resume point once a campaign ends on purpose.

        Only for *intentional* terminal states (converged, budget exhausted,
        operator stop). A parked or crashed campaign must keep its checkpoint —
        that is the whole point of having one.
        """
        self._conn.execute(
            "DELETE FROM campaign_checkpoints WHERE campaign = ?", (str(campaign),)
        )
        self._conn.commit()

    def advance_board(self) -> int:
        """Log a board replacement and return the new board id.

        Occupancy is keyed by board id, so moving the pointer forward is what
        "resets the electrode positions": the fresh board starts with nothing
        occupied while every prior board's casts stay queryable. **No occupancy
        row is ever deleted** — the reset is a new namespace, not erased
        history, which keeps past runs interpretable.
        """
        new_id = self.current_board_id() + 1
        self.set_active_board(new_id)
        return new_id

    def current_board_id(self) -> int:
        """The active board id (0 when nothing has been used yet).

        Takes the greater of the persisted pointer and the highest board with
        recorded casts.  The MAX fallback keeps projects created before
        ``board_state`` existed working, and the ``max`` keeps the id monotonic
        if a cast were ever recorded under a higher board than the pointer.
        """
        row = self._conn.execute(
            "SELECT COALESCE(MAX(board_id), 0) FROM electrode_occupancy"
        ).fetchone()
        from_casts = int(row[0]) if row else 0
        row = self._conn.execute(
            "SELECT board_id FROM board_state WHERE id = 1"
        ).fetchone()
        persisted = int(row[0]) if row else 0
        return max(from_casts, persisted)

    # ── Reservoir levels (safety interlock; see core/reservoir.py) ──────

    def reservoir_level_uL(self, pump_id: int) -> float | None:
        """Remaining stock on *pump_id*, or ``None`` if the pump is unmanaged.

        ``None`` means *unknown*, never *empty* — an undeclared reservoir must
        not be mistaken for a depleted one.
        """
        row = self._conn.execute(
            "SELECT remaining_uL FROM reservoir_levels WHERE pump_id = ?",
            (int(pump_id),),
        ).fetchone()
        return float(row[0]) if row else None

    def set_reservoir_level(self, pump_id: int, remaining_uL: float) -> None:
        """Persist the remaining stock for *pump_id*."""
        self._conn.execute(
            "INSERT OR REPLACE INTO reservoir_levels (pump_id, remaining_uL, updated_at) "
            "VALUES (?, ?, ?)",
            (int(pump_id), float(remaining_uL), _now_iso()),
        )
        self._conn.commit()

    def reservoir_levels(self) -> dict[int, float]:
        """All managed pumps → remaining µL."""
        rows = self._conn.execute(
            "SELECT pump_id, remaining_uL FROM reservoir_levels"
        ).fetchall()
        return {int(r[0]): float(r[1]) for r in rows}

    # ── Unclean-shutdown detection ──────────────────────────────────────

    def unfinished_runs(self) -> list[dict]:
        """Runs that stopped without finalizing — evidence of an unclean stop.

        Every terminal path finalizes its run row (the campaign's
        ``_finalize_run``, and the three rig CLIs' shared ``run_finalizer``), so
        a row left with ``finished_at`` NULL means the process did not unwind: a
        crash, a power cut, or an OS-forced restart. On the next start-up this
        is the durable signal that the rig may have been left mid-experiment.

        **A row whose owner is still running is not that.** ``finished_at IS
        NULL`` alone cannot tell a *crashed* run from a *live* one — they are
        byte-for-byte identical — and every caller of this query goes on to
        relabel what it gets ``interrupted`` and offer to park the rig. Asked by
        a second process while the first is mid-experiment, the bare query
        therefore consumed the running run's row and parked the rig underneath
        it. So the owner recorded by :meth:`start_run` is asked whether it still
        exists, and rows whose owner does are not returned.

        Three values of ``owner_pid`` and three answers:

        ``NULL``
            Unknown — the row predates the column, or its writer declared no
            owner. **Returned**, which is the pre-column behaviour exactly.
            Unknown must not become "alive": that would silently stop reporting
            real crashes, and this table is the only durable record of them.
        a dead PID
            Returned. The run's process is gone and its row was never closed,
            which is the definition of the thing being detected.
        a live PID
            **Not returned**, including this process's own. A run this process
            is itself driving is not a crashed one, and no reader here is ever
            asking about a run it is currently performing (both call it before
            starting theirs).

        The liveness limit is the rig lock's, inherited with the predicate: if
        the OS has reissued a dead run's PID, its row reads as live and is
        skipped. That **defers rather than discards** — the row is durable and
        never clears itself, so the next launch that does not collide reports
        it. Guessing the other way would park a rig that is working.
        """
        rows = self._conn.execute(
            "SELECT run_id, workflow_name, started_at, status, owner_pid "
            "FROM experiments WHERE finished_at IS NULL ORDER BY started_at DESC"
        ).fetchall()
        # Filtered in Python, not SQL: `_pid_alive` is a Python predicate, and
        # keeping the SQL a plain SELECT keeps the liveness rule in the one
        # module that owns it.
        return [dict(r) for r in rows if _owner_is_gone(r["owner_pid"])]

    # ── Alerts (durable operator-facing notifications) ──────────────────

    def record_alert(
        self,
        kind: str,
        message: str,
        *,
        severity: str = "warning",
        run_id: str | None = None,
        details: dict | None = None,
    ) -> int:
        """Persist an operator-facing alert; returns its row id."""
        cur = self._conn.execute(
            "INSERT INTO alerts (raised_at, run_id, kind, severity, message, details) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                _now_iso(), run_id, str(kind), str(severity), str(message),
                json.dumps(details, default=str) if details else None,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def query_alerts(
        self, *, run_id: str | None = None, limit: int = 100
    ) -> list[dict]:
        """Most-recent alerts first, optionally scoped to one run."""
        if run_id is None:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM alerts WHERE run_id = ? ORDER BY id DESC LIMIT ?",
                (run_id, int(limit)),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("details"):
                try:
                    d["details"] = json.loads(d["details"])
                except Exception:
                    pass
            out.append(d)
        return out

    def clear_board(self, board_id: int) -> None:
        """Forget occupancy for ``board_id`` (e.g. a board re-used as fresh)."""
        self._conn.execute(
            "DELETE FROM electrode_occupancy WHERE board_id = ?", (int(board_id),)
        )
        self._conn.commit()

    def release_electrode(self, board_id: int, electrode: int) -> dict | None:
        """Forget one well's cast on ``board_id``; return the row it held, or ``None``."""
        row = self._conn.execute(
            "SELECT board_id, electrode, run_id, iteration, cast_at, sample_uuid "
            "FROM electrode_occupancy WHERE board_id = ? AND electrode = ?",
            (int(board_id), int(electrode)),
        ).fetchone()
        if row is None:
            return None
        self._conn.execute(
            "DELETE FROM electrode_occupancy WHERE board_id = ? AND electrode = ?",
            (int(board_id), int(electrode)),
        )
        self._conn.commit()
        return dict(row)

    def electrode_occupancy_rows(self, board_id: int) -> list[dict]:
        """Every recorded cast on ``board_id``, one dict per well, ordered by electrode."""
        rows = self._conn.execute(
            "SELECT board_id, electrode, run_id, iteration, cast_at, sample_uuid "
            "FROM electrode_occupancy WHERE board_id = ? ORDER BY electrode",
            (int(board_id),),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Queries ─────────────────────────────────────────────────────────

    def query_measurements(
        self,
        *,
        run_id: str | None = None,
        channel: int | None = None,
        temp_range: tuple[float, float] | None = None,
        since: str | None = None,
        condition_stage: str = "measurement",
        limit: int | None = None,
        descending: bool = False,
    ) -> list[dict[str, Any]]:
        """Retrieve measurement rows with optional filters.

        When *temp_range* is provided the query joins the ``conditions``
        table filtered by *condition_stage* and applies a temperature
        range filter.
        """
        params: list[Any] = []
        clauses: list[str] = []

        if temp_range is not None:
            base = (
                "SELECT m.*, e.workflow_name, e.pcb_name "
                "FROM measurements m "
                "JOIN experiments e ON m.run_id = e.run_id "
                "JOIN conditions c ON c.measurement_id = m.measurement_id"
            )
            clauses.append("c.stage = ?")
            params.append(condition_stage)
            # The mirror of the source precedence that used to sit here — a
            # COALESCE restating `TEMPERATURE_SOURCES` because SQL cannot call
            # the resolver — is RETIRED as of schema epoch 4. `temperature_C`
            # *is* the resolver's answer, written at record time, so this filter
            # names one column and holds no copy of the precedence. Rows where
            # no thermometer spoke are NULL and drop out of the range, which is
            # correct: they have no temperature to be in range of.
            #
            # Accepted edge: a row written by a stale pre-epoch-4 process against
            # an already-migrated database lands with NULL and is invisible here
            # until the next open re-resolves it (the backfill targets exactly
            # those rows) — a single-machine, single-upgrade window.
            clauses.append("c.temperature_C BETWEEN ? AND ?")
            params.extend(temp_range)
        else:
            base = (
                "SELECT m.*, e.workflow_name, e.pcb_name "
                "FROM measurements m "
                "JOIN experiments e ON m.run_id = e.run_id"
            )

        if run_id is not None:
            clauses.append("m.run_id = ?")
            params.append(run_id)
        if channel is not None:
            clauses.append("m.channel = ?")
            params.append(channel)
        if since is not None:
            clauses.append("m.timestamp >= ?")
            params.append(since)

        sql = base
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY m.timestamp DESC" if descending else " ORDER BY m.timestamp"
        if limit is not None and int(limit) > 0:
            sql += " LIMIT ?"
            params.append(int(limit))

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_conditions(
        self,
        *,
        measurement_id: int | None = None,
        run_id: str | None = None,
        stage: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve condition snapshots with optional filters."""
        params: list[Any] = []
        clauses: list[str] = []

        if measurement_id is not None:
            clauses.append("measurement_id = ?")
            params.append(measurement_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if stage is not None:
            clauses.append("stage = ?")
            params.append(stage)

        sql = "SELECT * FROM conditions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_fits(
        self,
        *,
        run_id: str | None = None,
        measurement_id: int | None = None,
        model_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve fit-result rows with optional filters."""
        params: list[Any] = []
        clauses: list[str] = []

        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if measurement_id is not None:
            clauses.append("measurement_id = ?")
            params.append(measurement_id)
        if model_name is not None:
            clauses.append("model_name = ?")
            params.append(model_name)

        sql = "SELECT * FROM fit_results"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY fitted_at"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_formulations(
        self,
        *,
        run_id: str | None = None,
        channel: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve formulation rows with optional filters."""
        params: list[Any] = []
        clauses: list[str] = []

        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if channel is not None:
            clauses.append("channel = ?")
            params.append(channel)

        sql = "SELECT * FROM formulations"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY channel"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_doe_parameters(
        self,
        *,
        run_id: str | None = None,
        channel: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve DOE / optimizer observation rows with optional filters."""
        params: list[Any] = []
        clauses: list[str] = []

        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if channel is not None:
            clauses.append("channel = ?")
            params.append(channel)

        sql = "SELECT * FROM doe_parameters"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY iteration"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_runs(
        self,
        *,
        campaign: str | None = None,
        quality: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve experiment-run rows with optional filters."""
        params: list[Any] = []
        clauses: list[str] = []

        if campaign is not None:
            clauses.append("campaign = ?")
            params.append(campaign)
        if quality is not None:
            clauses.append("quality = ?")
            params.append(quality)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        sql = "SELECT * FROM experiments"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY started_at DESC"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ── Cleanup ─────────────────────────────────────────────────────────

    def close(self) -> None:
        """Commit and close the database connection."""
        self._conn.commit()
        self._conn.close()
        logger.info("data_store_closed")

    def __enter__(self) -> DataStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── Internal helpers ────────────────────────────────────────────────

    def _migrate_config_hash(self) -> None:
        """Add ``config_hash`` column to ``experiments`` if it is missing."""
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(experiments)").fetchall()
        }
        if "config_hash" not in cols:
            self._conn.execute(
                "ALTER TABLE experiments ADD COLUMN config_hash TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()

    def _migrate_experiment_skipped_channels(self) -> None:
        """Add ``skipped_channels`` to ``experiments`` if it is missing (P4).

        The table's DDL is a bare ``CREATE TABLE IF NOT EXISTS``, so the operator's
        existing store — which is every store that already exists — never gains
        the column from it. Without this, :meth:`finish_run` would fail with
        ``no such column`` on the first HT plate that finished.

        **No backfill and no new ``SCHEMA_EPOCHS`` row**, following
        :meth:`_migrate_doe_outcome`. Historical rows keep ``NULL``, meaning *we
        do not know which channels on this plate were real* — which is the exact
        truth about them, and the reason this column exists. Every one of them was
        written ``status='done'`` whether it skipped 0 channels or 31, and nothing
        recoverable after the fact distinguishes the two. Writing ``'[]'`` into
        them would manufacture the certainty the fix is meant to stop
        manufacturing. This is a shape change, not a change of meaning, which is
        the condition T2.3 set for skipping an epoch row.
        """
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(experiments)").fetchall()
        }
        if "skipped_channels" not in cols:
            self._conn.execute(
                "ALTER TABLE experiments ADD COLUMN skipped_channels TEXT"
            )
            self._conn.commit()

    def _migrate_experiment_owner_pid(self) -> None:
        """Add ``owner_pid`` to ``experiments`` if it is missing.

        Same shape as :meth:`_migrate_experiment_skipped_channels`, on the same
        table, for the same reason: the DDL is a bare ``CREATE TABLE IF NOT
        EXISTS``, so no store that already exists gains the column from it, and
        :meth:`start_run` would fail with ``no such column`` on the first run
        after the upgrade.

        **NO DEFAULT.** ``NULL`` means *this row's writer declared no owner* —
        the exact truth about every historical row — and
        :meth:`unfinished_runs` reads it as *unknown*, which keeps the
        pre-column behaviour of counting the row as unfinished. A default would
        assert an owner nobody recorded; and the direction that matters is that
        unknown must never resolve to "alive", because that turns a real crash
        into silence.

        **No backfill.** Nothing recoverable after the fact says which process
        wrote a 2026-05 row, and the process it named is long gone in any case.

        **No new ``SCHEMA_EPOCHS`` row**, following
        :meth:`_migrate_experiment_skipped_channels`: this changes the table's
        *shape*, not the meaning of any recorded measurement — no stored value's
        interpretation moves — which is the condition T2.3 set for skipping an
        epoch row.
        """
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(experiments)").fetchall()
        }
        if "owner_pid" not in cols:
            self._conn.execute(
                "ALTER TABLE experiments ADD COLUMN owner_pid INTEGER"
            )
            self._conn.commit()

    def _migrate_annotation(self) -> None:
        """Add ``annotation`` column to ``experiments`` if it is missing."""
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(experiments)").fetchall()
        }
        if "annotation" not in cols:
            self._conn.execute(
                "ALTER TABLE experiments ADD COLUMN annotation TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()

    def _migrate_formulation_pump2(self) -> None:
        """Add ``pump2_uL`` column to ``formulations`` if it is missing (legacy DBs).

        The HT tab dispenses from three pumps; older databases predate the third
        pump and default it to 0.0, which is correct for those 2-pump runs.
        """
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(formulations)").fetchall()
        }
        if "pump2_uL" not in cols:
            self._conn.execute(
                "ALTER TABLE formulations ADD COLUMN pump2_uL REAL NOT NULL DEFAULT 0.0"
            )
            self._conn.commit()

    def _migrate_formulation_thickness(self) -> None:
        """Add ``predicted_thickness_um`` to ``formulations`` (P7.6).

        The deposition twin's dry-film thickness for this channel's cast.
        Nullable on purpose: it is ``NULL`` whenever the twin could not speak —
        a raw per-pump spec with no composition, or a board declaring neither a
        deposit area nor a capacity. A default of 0.0 would be a *claim* that
        the film is zero thick, which the conductivity path would then divide
        by; absent must stay distinguishable from zero.
        """
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(formulations)").fetchall()
        }
        if "predicted_thickness_um" not in cols:
            self._conn.execute(
                "ALTER TABLE formulations ADD COLUMN predicted_thickness_um REAL"
            )
            self._conn.commit()

    def _migrate_formulation_area(self) -> None:
        """Add ``deposit_area_mm2`` and ``thickness_method`` to ``formulations`` (P.7).

        ``predicted_thickness_um`` stores a thickness but not the area it was divided
        by, and that area is board-dependent: on the 4-stripe board it moved from
        4.0 mm² (the inter-electrode rectangle) to 18.704 mm² (the well) when P7.2
        made the well authoritative. Rows written either side of that differ by a
        factor of 4.676 **in the same column, with the same units**, and a row does
        not record which board it was cast on — so the ambiguity is unrecoverable
        after the fact. Recording the denominator beside the quotient is the only
        thing that stops it deepening.

        ``thickness_method`` says which tier the thickness came from, in the
        vocabulary of :data:`FORMULATION_THICKNESS_METHODS`. On this table it is
        near-constant (``'predicted'`` when the twin spoke), and earns its place
        purely on the third state: ``NULL`` means *never recorded*, ``'unavailable'``
        means *recorded as absent*. Collapsing those two would lose exactly the
        distinction the column exists to make.

        **No backfill.** Legacy rows keep ``NULL`` on both columns. Writing 4.0 mm²
        into them would manufacture the false comparability this migration exists to
        prevent — we do not know which board each of them was cast on.
        """
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(formulations)").fetchall()
        }
        additions = {
            "deposit_area_mm2": "REAL",
            "thickness_method": "TEXT",
        }
        changed = False
        for name, decl in additions.items():
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE formulations ADD COLUMN {name} {decl}"
                )
                changed = True
        if changed:
            self._conn.commit()

    def _migrate_thermal_columns(self) -> None:
        """Add VFT/model columns to ``arrhenius_results`` if missing (legacy DBs).

        The table is the unified thermal-fit store; older databases predate VFT
        support and lack these columns.  Existing rows are Arrhenius fits, so the
        ``model`` default of ``'arrhenius'`` is correct for them.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(arrhenius_results)"
            ).fetchall()
        }
        additions = {
            "model": "TEXT NOT NULL DEFAULT 'arrhenius'",
            "A": "REAL",
            "B": "REAL",
            "T0_K": "REAL",
            "T0_C": "REAL",
        }
        changed = False
        for name, decl in additions.items():
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE arrhenius_results ADD COLUMN {name} {decl}"
                )
                changed = True
        if changed:
            self._conn.commit()

    def _migrate_conditions_stage_temp(self) -> None:
        """Add ``stage_temp_pv_C`` to ``conditions`` if missing (legacy DBs).

        Older databases have only a single temperature PV column — the one now
        called ``chamber_air_C``, which is the humidity sensor's air reading and
        not the sample's temperature at all.  The **stage** PV, read from the
        Modbus temperature controller, is stored separately so both can be
        surfaced; existing rows get ``NULL``.  (There is no thermocouple in this
        path: the NI-DAQ surface thermocouple is unwired on this rig — see
        :mod:`softae.core.conditions_capture`.)
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(conditions)"
            ).fetchall()
        }
        if "stage_temp_pv_C" not in cols:
            self._conn.execute(
                "ALTER TABLE conditions ADD COLUMN stage_temp_pv_C REAL"
            )
            self._conn.commit()

    #: Per-campaign escalation counters the resume path reads by name. Additive
    #: only, and each defaults to ``0`` — the honest value for a checkpoint
    #: written before the counter existed, which had never counted anything.
    _CHECKPOINT_COUNTER_COLUMNS: tuple[str, ...] = (
        "rh_ceiling_streak",
        "consecutive_failures",
    )

    def _migrate_campaign_checkpoint_counters(self) -> None:
        """Add the escalation-counter columns to ``campaign_checkpoints``.

        The table's DDL is a bare ``CREATE TABLE IF NOT EXISTS``, so an existing
        database never gains a column from it. Without this every real store —
        which is every store that already exists — would fail the resume read
        with ``no such column``.

        **No backfill and no new ``SCHEMA_EPOCHS`` row**: nothing already stored
        changes meaning, and ``0`` is what every pre-existing checkpoint honestly
        held.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(campaign_checkpoints)"
            ).fetchall()
        }
        missing = [c for c in self._CHECKPOINT_COUNTER_COLUMNS if c not in cols]
        for name in missing:
            self._conn.execute(
                f"ALTER TABLE campaign_checkpoints "
                f"ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0"
            )
        if missing:
            self._conn.commit()

    #: Legacy ``conditions`` temperature column → the instrument-named column it
    #: becomes.  Old names are quoted here **by design**: naming what it renames
    #: is the whole job of a rename guard.
    _CONDITIONS_TEMP_RENAMES: tuple[tuple[str, str], ...] = (
        ("temp_pv_C", "chamber_air_C"),
        ("temp_sp_C", "stage_temp_sp_C"),
    )

    def _migrate_conditions_temp_names(self) -> None:
        """Rename the ``conditions`` temperature columns after their instruments.

        ``temp_sp_C`` / ``temp_pv_C`` read as one controller's SP/PV pair. They
        were two different instruments — the Modbus stage controller and the
        humidity sensor's onboard air probe — with the stage's own PV sitting in
        a third column under a different prefix, so the obvious join selected the
        air. Schema epoch 3; **labels only**, every stored value is untouched.

        ``ALTER TABLE … RENAME COLUMN`` moves the data in place: no rebuild, no
        copy, no window in which a row exists twice. Each rename is guarded
        independently, so a database interrupted between the two finishes on the
        next open, and a database that never had the old names is a no-op.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(conditions)"
            ).fetchall()
        }
        pending = [
            (old, new)
            for old, new in self._CONDITIONS_TEMP_RENAMES
            if old in cols and new not in cols
        ]
        if pending:
            if sqlite3.sqlite_version_info < (3, 25):
                raise RuntimeError(
                    "conditions temperature rename needs SQLite >= 3.25 "
                    "(RENAME COLUMN); this interpreter bundles "
                    f"{sqlite3.sqlite_version}"
                )
            for old, new in pending:
                self._conn.execute(
                    f"ALTER TABLE conditions RENAME COLUMN {old} TO {new}"
                )

        # The index moves with the column, and moves *onto a different column*.
        # It existed only to serve `query_measurements(temp_range=…)`, which used
        # to filter the air probe; the sample's temperature is `stage_temp_pv_C`,
        # so an index on the air was making the wrong answer fast.
        #
        # Assessed and NOT chosen: an index on the COALESCE expression itself,
        # which is the only thing the filter could actually use. It would put a
        # third copy of the source precedence in the schema — after the resolver
        # and the SQL — and a copy inside an index definition is the one nobody
        # greps. `conditions` holds ~1.4k rows per characterization run; the scan
        # is not the problem here.
        #
        # Epoch 4 settled that differently, and better: the precedence is applied
        # once at record time and the filter now names `temperature_C`, which
        # `_migrate_conditions_resolved_temperature` indexes. This index no
        # longer serves that query — it stays because ad-hoc and analysis
        # queries do select on the stage PV directly, which is a different
        # question ("what did the stage read") from the one the filter asks
        # ("what temperature was this sample at").
        indexes = {
            row[0]
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'index' AND tbl_name = 'conditions'"
            ).fetchall()
        }
        reindex = (
            "idx_conditions_temp_pv" in indexes
            or "idx_conditions_stage_temp_pv" not in indexes
        )
        if reindex:
            self._conn.execute("DROP INDEX IF EXISTS idx_conditions_temp_pv")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conditions_stage_temp_pv "
                "ON conditions(stage_temp_pv_C)"
            )
        if pending or reindex:
            self._conn.commit()

    def _migrate_conditions_resolved_temperature(self) -> None:
        """Add ``temperature_C`` / ``temperature_source`` to ``conditions`` (epoch 4).

        These are :func:`~softae.analysis.conditions.resolve_temperature_C`'s
        answer for a row, stored. The resolver stays the only authority for the
        precedence; what changes is that the answer is computed once, at record
        time, instead of being re-derived by every consumer — and, worse,
        restated as a ``COALESCE`` inside ``query_measurements(temp_range=…)``
        because SQL cannot call Python. That mirror is what this migration
        retires.

        **This is the first backfilling migration in this codebase, and the
        divergence is deliberate.** :meth:`_migrate_formulation_sample_uuid` and
        :meth:`_migrate_doe_outcome` both chose NULL-for-historical, and were
        right to: a sample uuid and a trial outcome are *facts the past failed to
        record*, and no amount of inspection recovers them — inventing values
        would fabricate exactly the fact the column exists to state honestly.
        A resolved temperature is not that. It is a deterministic function of
        three columns **already present in the same row**, so backfilling asserts
        nothing the row did not already say; it only spells the answer out. A
        NULL here would be the strictly worse choice, because it would mean every
        historical row silently drops out of temperature filtering.

        **SQL ``CASE`` was assessed and rejected**, on the same ground
        :meth:`_migrate_conditions_temp_names` rejected an index over the
        ``COALESCE`` expression: it would put a third copy of the source
        precedence into the schema — after the resolver and the query — and this
        one would additionally have to re-implement the resolver's *validity*
        rules (non-finite, at-or-below absolute zero) in SQL, where they would
        drift unnoticed. The rows go through the real function instead. There are
        a few thousand of them per database; a one-time Python pass is not the
        expensive part of an open.

        The backfill targets ``temperature_source IS NULL``, which is every row
        immediately after the ``ALTER``, nothing on a settled database, and
        exactly the right set after an open interrupted between the ``ALTER`` and
        the ``UPDATE``.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(conditions)"
            ).fetchall()
        }
        added = False
        for column, decl in (("temperature_C", "REAL"),
                             ("temperature_source", "TEXT")):
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE conditions ADD COLUMN {column} {decl}"
                )
                added = True
        if added:
            self._conn.commit()

        stale = self._conn.execute(
            "SELECT condition_id, stage_temp_pv_C, stage_temp_sp_C, chamber_air_C "
            "FROM conditions WHERE temperature_source IS NULL"
        ).fetchall()
        if stale:
            resolved = []
            for condition_id, stage_pv, stage_sp, air in stale:
                celsius, source = resolve_temperature_C(
                    stage_pv_C=stage_pv, stage_sp_C=stage_sp, chamber_air_C=air
                )
                resolved.append((_f_or_none(celsius), source, condition_id))
            self._conn.executemany(
                "UPDATE conditions SET temperature_C = ?, temperature_source = ? "
                "WHERE condition_id = ?",
                resolved,
            )
            self._conn.commit()
            # The per-source distribution belongs here and not in the epoch note:
            # it is a fact about *this* file, and `SCHEMA_EPOCHS` is a per-code
            # constant seeded INSERT OR IGNORE, so a count baked into the note
            # would be false for every other database and would never reach the
            # ones that actually hold the backfilled rows. The backfill targets
            # `temperature_source IS NULL`, so this fires once per database and
            # counts exactly the rows it wrote -- not the whole table, which is
            # the wrong denominator.
            logger.info("conditions_temperature_backfilled", rows=len(resolved),
                        sources=dict(Counter(source for _, source, _ in resolved)))

        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conditions_temperature_C "
            "ON conditions(temperature_C)"
        )
        self._conn.commit()

    def _migrate_measurement_role(self) -> None:
        """Add ``role`` and ``fixture_id`` to ``measurements`` (E2 calibration).

        A blank **is** an EIS spectrum — same columns, same file format, same
        conditions row — so it lives in ``measurements`` rather than a parallel table
        that would duplicate eleven columns and fork the loader.  ``role`` says which
        kind: ``sample`` (the default, so every existing row is already correct with
        no backfill), ``blank_open``, ``blank_short``, ``blank_load``,
        ``reference_cap``, ``reference_r``.

        ``fixture_id`` exists because commissioning data must be invalidated by a
        hardware change (framework §8.5): a short blank taken before a board swap
        must not be silently applied after one.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(measurements)"
            ).fetchall()
        }
        changed = False
        if "role" not in cols:
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN role TEXT NOT NULL "
                "DEFAULT 'sample'"
            )
            changed = True
        if "fixture_id" not in cols:
            self._conn.execute("ALTER TABLE measurements ADD COLUMN fixture_id TEXT")
            changed = True
        if "nominal_value" not in cols:
            # The reference part's *marked* value (ohms / farads), recorded at
            # acquisition. Without it the derivation cannot compute a load error or
            # check a capacitor against its code — and it is not recoverable later,
            # because nobody remembers which resistor was in the socket three weeks
            # ago. Supplying it at `run` time and needing it again at `derive` time
            # was a silent no-op that left the load validation permanently unmet.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN nominal_value REAL")
            changed = True
        if "electrode_mode" not in cols:
            # How the cell was *sensed* when this spectrum was taken (E1.7 / F17).
            #
            # Overhaul §3.10: three-electrode sensing of a load with no ionic path to
            # the reference stripe puts RE on a floating capacitive divider whose ratio
            # depends on the load — measured between 2.2 and 23 on one instrument in a
            # single session. Every two-terminal commissioning reference is such a load,
            # so a value obtained that way is not merely uncalibrated but
            # *uncalibratable*, and R24 forbids it entering the instrument envelope.
            #
            # Recording the mode is what makes that enforceable after the fact. Existing
            # rows default to 'unknown' rather than to a mode, because they were taken
            # before anyone was asked — and claiming they were two-electrode would be
            # inventing the one fact this column exists to establish.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN electrode_mode TEXT "
                "NOT NULL DEFAULT 'unknown'")
            changed = True

        # ── E6: overhaul §6's mandatory-at-ingest fields ─────────────────────
        #
        # Only the ones that are genuinely absent. §6 lists fourteen; most are already
        # here under other names, and adding a synonym would create two columns that
        # can disagree:
        #
        #   electrode_configuration -> `electrode_mode` (E1.7) is exactly this
        #   excitation_amplitude    -> `eis_params_json.eis_mv_ac`
        #   temperature / humidity  -> the `conditions` rows (5 values, SP and PV)
        #   thickness + method + unc-> `measured_thickness` / the twin's prediction
        #   fixture_blank_ids       -> `fixture_corrections` (E3)
        #   channel_id, fixture_id  -> already columns here
        #   cycles_per_point        -> deliberately absent: `eis_run_mscrbuild` exposes
        #                              no averaging parameter and `meas_loop_eis` passes
        #                              none, so a column would record a number nobody
        #                              commanded. Record what was commanded — nothing.
        #
        # What remains is unrecoverable after the fact, which is the test for whether
        # it belongs on the acquisition row at all.
        if "thermal_history" not in cols:
            # Overhaul §3.6: the as-cast and annealed states differ *systematically*,
            # so a spectrum without its pre-conditioning is not comparable to one with
            # a different history — and the difference is invisible in the spectrum.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN thermal_history TEXT "
                "NOT NULL DEFAULT ''")
            changed = True
        if "sweep_order" not in cols:
            # Position within the acquisition sequence, for drift detection. NULL
            # means unrecorded rather than first: a default of 0 would make every
            # legacy row claim to be the opening measurement of its sweep.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN sweep_order INTEGER")
            changed = True
        if "re_connection" not in cols:
            # F13 — the dominant source of quadrant violations to date. The analysis
            # path has consumed this since E0 and nothing ever stored it, so a stored
            # spectrum could not say whether its control loop was closed.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN re_connection TEXT "
                "NOT NULL DEFAULT 'unverified'")
            changed = True
        if "re_contact_verified" not in cols:
            # R26 — whether an ionic path to the reference stripe was confirmed for
            # this sample. Stored as 0/1 with 0 meaning *not verified*, which is the
            # honest reading of every row written before anyone was asked.
            #
            # This is what lets a stored σ explain its own scale. Without it the
            # K_config_factor applied to a measurement is only reconstructible from
            # whatever `[eis.cell]` happened to say at analysis time, which is not a
            # property of the measurement at all.
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN re_contact_verified INTEGER "
                "NOT NULL DEFAULT 0")
            changed = True
        if changed:
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_measurements_role "
                "ON measurements(role)"
            )
            self._conn.commit()

    def _migrate_measurement_settle_verdict(self) -> None:
        """Annotate ``measurements`` with the settle evidence a read was taken under (T11.33).

        A σ taken at ``ceiling`` is a weaker claim than one taken at ``settled``,
        and until now that distinction lived only in the run's sidecar events —
        so a reader holding a row could not tell which. Four columns, and the
        first two are **deliberately not one**:

        ``certification``
            The **board-level** outcome word, verbatim one of
            :mod:`softae.analysis.equilibration`'s ``SETTLE_*`` constants
            (``'settled'``, ``'ceiling'``, ``'unsettleable'``, …). What the
            phase concluded about the board this well sat on.
        ``well_verdict``
            **This well's own** word, verbatim from ``WellVerdict.word``. Written
            under either criterion: the rate criterion's per-well verdict where
            it ran, otherwise the deviation criterion's (F6 S3, rulings
            2026-12-15). The vocabulary is defined, and tabled, in
            :mod:`softae.analysis.equilibration` (``WellVerdict``); it is not
            restated here so the two cannot drift apart.

        The pair is the whole point of the T11.33 ruling: a board may be
        ``certification='ceiling'`` while *this* well was quiet the entire time,
        or ``'settled'`` while this one was excluded as absent. Collapsing them
        into a single column would discard exactly the per-well evidence the
        optimizer is now being given.

        ``rate_per_hour`` / ``upper_bound_per_hour``
            The well's own fitted rate and its one-sided 95 % upper bound
            (T11.17) — rate criterion only, so NULL under deviation — stored **verbatim from the** ``WellVerdict`` **pair and
            therefore in ln-units per hour**, not decades — the gate's unit, not
            the operator's. No conversion happens here on purpose: a column that
            rescaled on the way in would disagree with the sidecar it was copied
            from, and ``_rate_tol_ln_per_hour`` is the one place that translation
            belongs.

        **All four nullable with NO DEFAULT**, following ``sweep_order`` and
        :meth:`_migrate_doe_outcome`: NULL means *this row was never annotated* —
        it predates the column, or its writer ran no settle phase — which is not
        the same fact as any word in either vocabulary. A default of
        ``'not_evaluable'`` or ``0.0`` would stamp a verdict onto rows nobody
        ever judged, which is the one claim this annotation exists to stop the
        store making.

        **No backfill and no new** ``SCHEMA_EPOCHS`` **row**, for
        :meth:`_migrate_doe_outcome`'s reason: this is a shape change, and no
        stored number changes meaning. The verdicts are unrecoverable after the
        event anyway — the window they were fitted over is gone.

        A sibling of :meth:`_migrate_measurement_role` rather than four more
        branches inside it: that method's trailing ``if changed`` block creates
        ``idx_measurements_role``, so adding an unrelated column there would make
        a settle annotation trigger a role index, and its ``changed`` flag would
        stop meaning what its name says. No index here — nothing queries by
        verdict; these columns are read off a row already selected by run.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(measurements)"
            ).fetchall()
        }
        for column, sql_type in (
            ("certification", "TEXT"),
            ("well_verdict", "TEXT"),
            ("rate_per_hour", "REAL"),
            ("upper_bound_per_hour", "REAL"),
        ):
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE measurements ADD COLUMN {column} {sql_type}"
                )
        self._conn.commit()

    def _migrate_eis_calibrations(self) -> None:
        """Append-only calibration history (E2).

        Two persistence layers, different jobs. The canonical set is a
        version-controlled ``calibration/eis/<fixture_id>.toml`` beside the code,
        because framework §8.5 requires commissioning data to travel with the
        software. *This* table is the history, and it appends rather than overwrites
        for a reason worth stating: **comparing successive calibrations of the same
        fixture is itself an instrument-drift measurement**, obtained from hardware
        repeats rather than from sample replicates. That is a large part of what P4.4
        wanted, for free, from work that has to happen anyway.
        """
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS eis_calibrations (
                   calibration_id INTEGER PRIMARY KEY AUTOINCREMENT,
                   fixture_id     TEXT NOT NULL,
                   hardware_hash  TEXT NOT NULL,
                   created_at     TEXT NOT NULL,
                   json           TEXT NOT NULL,
                   superseded_at  TEXT
               )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_eis_calibrations_fixture "
            "ON eis_calibrations(fixture_id, created_at)"
        )
        self._conn.commit()

    def record_calibration(self, calibration: Any) -> int:
        """Append a calibration set to the history. Returns its ``calibration_id``.

        Supersedes any earlier live row for the same fixture — marking, not deleting,
        so the drift comparison stays possible.
        """
        import json as _json
        from datetime import datetime as _dt

        data = calibration.to_dict()
        now = _dt.now().isoformat(timespec="seconds")
        self._conn.execute(
            "UPDATE eis_calibrations SET superseded_at = ? "
            "WHERE fixture_id = ? AND superseded_at IS NULL",
            (now, data.get("fixture_id", "default")),
        )
        cur = self._conn.execute(
            "INSERT INTO eis_calibrations "
            "(fixture_id, hardware_hash, created_at, json) VALUES (?, ?, ?, ?)",
            (
                str(data.get("fixture_id", "default")),
                str(data.get("hardware_hash", "")),
                str(data.get("created_at", "") or now),
                _json.dumps(data, default=str),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def calibration_history(self, fixture_id: str = "default") -> list[dict[str, Any]]:
        """Every calibration recorded for *fixture_id*, oldest first.

        Successive rows are the drift record. Returned as raw dicts so a caller can
        rebuild :class:`CalibrationSet` objects without this module importing them.
        """
        import json as _json

        rows = self._conn.execute(
            "SELECT calibration_id, fixture_id, hardware_hash, created_at, json, "
            "superseded_at FROM eis_calibrations WHERE fixture_id = ? "
            "ORDER BY created_at, calibration_id",
            (fixture_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = _json.loads(row[4])
            except Exception:
                payload = {}
            out.append({
                "calibration_id": row[0], "fixture_id": row[1],
                "hardware_hash": row[2], "created_at": row[3],
                "superseded_at": row[5], "calibration": payload,
            })
        return out

    def _migrate_cell_capacitance(self) -> None:
        """Append-only C_cell history (slice 2, L3; ``regime_b_slice2_spec.md`` §2.3).

        A new table, created on open, so an existing project gains it with no
        change to any row it already holds. It follows :meth:`_migrate_eis_calibrations`
        for the same reason that table appends: successive accepted values for one
        (board, group) are a drift record, and an overwrite would erase it.

        ``channel`` is NULL on a **group** row -- the only kind
        ``tools/c_cell.py`` writes today -- and a channel row, when one exists,
        is preferred over its group by :func:`preferred_record`. **No new**
        :data:`SCHEMA_EPOCHS` **row**: a new table, and no stored number changes
        meaning.
        """
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS cell_capacitance (
                   id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                   created_at             TEXT    NOT NULL,
                   superseded_at          TEXT,
                   board_id               INTEGER NOT NULL,
                   channel                INTEGER,
                   group_lo               INTEGER,
                   group_hi               INTEGER,
                   c_cell_F               REAL    NOT NULL,
                   n_spectra              INTEGER NOT NULL,
                   spread_dec             REAL,
                   method                 TEXT    NOT NULL,
                   source_measurement_ids TEXT    NOT NULL,
                   accepted_by            TEXT    NOT NULL
               )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cell_capacitance_board "
            "ON cell_capacitance(board_id, superseded_at)"
        )
        self._conn.commit()

    def record_cell_capacitance(
        self, board_id: int, group: tuple[int, int], c_cell_F: float,
        spread: float | None, method: str, source_measurement_ids: Sequence[int],
        accepted_by: str,
    ) -> int:
        """Append one accepted group C_cell; supersede, never overwrite. Returns its id.

        The contract ``tools/c_cell.py``'s ``write_groups`` calls by keyword.
        *spread* is ``CellCapacitance.spread_dec`` and lands in ``spread_dec``;
        ``n_spectra`` is ``len(source_measurement_ids)`` because the contract does
        not pass it and a second count would be free to disagree with the list.

        Validated first (:func:`_cell_capacitance_values`), so a refusal writes
        nothing. The supersede and the insert share one transaction: a crash
        between them must not leave a group with no current row, which a reader
        would report as *unmeasured*.
        """
        lo, hi, c, spread_dec, method_, ids, who = _cell_capacitance_values(
            group, c_cell_F, spread, method, source_measurement_ids, accepted_by)
        board = int(board_id)
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE cell_capacitance SET superseded_at = ? "
                "WHERE board_id = ? AND channel IS NULL AND group_lo = ? "
                "AND group_hi = ? AND superseded_at IS NULL",
                (now, board, lo, hi))
            cur = self._conn.execute(
                "INSERT INTO cell_capacitance (created_at, board_id, channel, "
                "group_lo, group_hi, c_cell_F, n_spectra, spread_dec, method, "
                "source_measurement_ids, accepted_by) "
                "VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now, board, lo, hi, c, len(ids), spread_dec, method_,
                 json.dumps(ids), who))
        return int(cur.lastrowid)

    def cell_capacitance(self, board_id: int, channel: int) -> dict[str, Any] | None:
        """The C_cell row that speaks for *channel* on *board_id*, or ``None``.

        The board's **current** rows, oldest first, handed to
        :func:`preferred_record` -- the one preference order (own channel row,
        else the covering group row, newest last). ``None`` means *unmeasured*
        and is never replaced by a default: ``[eis.instrument] c_cell_F`` is
        3-6x the measured value, which is why this table exists.
        """
        rows = []
        for row in self._conn.execute(
            "SELECT * FROM cell_capacitance WHERE board_id = ? "
            "AND superseded_at IS NULL ORDER BY id", (int(board_id),)
        ).fetchall():
            record = dict(row)
            record["source_measurement_ids"] = json.loads(
                record["source_measurement_ids"])
            rows.append(record)
        return preferred_record(int(channel), rows)

    def _migrate_thickness(self) -> None:
        """Planned and measured film thickness (E5 harness).

        Two tables because they answer two questions asked at two different times.
        ``thickness_plans`` records what *should* be cast, before casting — that is the
        only moment at which overhaul F12's confounding can still be prevented.
        ``measured_thickness`` records what a profilometer later found, which is the
        top tier of :func:`~softae.analysis.eis.geometry.resolve_thickness_cm` and,
        until now, a tier nothing could reach.

        ``level_um`` is stored alongside the measured value on purpose: the planned
        level is what the design was balanced on, and the measured value is what
        actually happened. Keeping both is what makes "was this cast as planned?"
        answerable at analysis time rather than a matter of recollection.
        """
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS thickness_plans (
                   plan_id     TEXT PRIMARY KEY,
                   created_at  TEXT,
                   json        TEXT NOT NULL,
                   notes       TEXT
               )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS measured_thickness (
                   thickness_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                   plan_id        TEXT,
                   run_id         TEXT,
                   channel        INTEGER NOT NULL,
                   level_um       REAL,
                   thickness_um   REAL NOT NULL,
                   uncertainty_um REAL,
                   instrument     TEXT,
                   operator       TEXT,
                   measured_at    TEXT,
                   notes          TEXT
               )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_measured_thickness_lookup "
            "ON measured_thickness(plan_id, channel)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_measured_thickness_run "
            "ON measured_thickness(run_id, channel)"
        )
        self._conn.commit()

    def record_thickness_plan(self, plan: Any) -> str:
        """Store a :class:`ThicknessPlan`. Returns its ``plan_id``.

        Replaces an existing plan with the same id — a plan is a statement of intent
        and re-planning before casting is legitimate. Once thicknesses are recorded
        against it, ``check`` compares the two, so a late edit cannot hide a deviation.
        """
        from datetime import datetime as _dt

        plan_id = str(getattr(plan, "plan_id", "") or "")
        if not plan_id:
            raise ValueError("a thickness plan needs a plan_id")
        self._conn.execute(
            "INSERT OR REPLACE INTO thickness_plans (plan_id, created_at, json, notes) "
            "VALUES (?, ?, ?, ?)",
            (plan_id,
             str(getattr(plan, "created_at", "") or _dt.now().isoformat(
                 timespec="seconds")),
             plan.to_json(),
             str(getattr(plan, "notes", "") or "") or None),
        )
        self._conn.commit()
        return plan_id

    def thickness_plan(self, plan_id: str) -> Any | None:
        """Load a stored plan, or ``None``."""
        from softae.core.thickness_series import ThicknessPlan

        row = self._conn.execute(
            "SELECT json FROM thickness_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        if row is None:
            return None
        try:
            return ThicknessPlan.from_json(row[0])
        except Exception:
            logger.warning("thickness_plan_unreadable", plan_id=plan_id, exc_info=True)
            return None

    def thickness_plans(self) -> list[dict[str, Any]]:
        """Every stored plan, newest first."""
        rows = self._conn.execute(
            "SELECT plan_id, created_at, notes FROM thickness_plans "
            "ORDER BY created_at DESC, plan_id DESC"
        ).fetchall()
        return [{"plan_id": r[0], "created_at": r[1], "notes": r[2]} for r in rows]

    def record_thickness(
        self,
        channel: int,
        thickness_um: float,
        *,
        plan_id: str | None = None,
        run_id: str | None = None,
        level_um: float | None = None,
        uncertainty_um: float | None = None,
        instrument: str | None = None,
        operator: str | None = None,
        notes: str | None = None,
    ) -> int:
        """Record one measured film thickness. Returns its row id.

        Appends rather than replaces: re-measuring a channel is a second observation,
        not a correction, and two measurements disagreeing is information worth keeping.
        :meth:`thickness_for` takes the most recent.
        """
        from datetime import datetime as _dt

        cur = self._conn.execute(
            "INSERT INTO measured_thickness "
            "(plan_id, run_id, channel, level_um, thickness_um, uncertainty_um, "
            " instrument, operator, measured_at, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (plan_id, run_id, int(channel), _f_or_none(level_um),
             float(thickness_um), _f_or_none(uncertainty_um),
             instrument, operator, _dt.now().isoformat(timespec="seconds"), notes),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def thickness_for(
        self, channel: int, *, plan_id: str | None = None, run_id: str | None = None
    ) -> float | None:
        """The most recent measured thickness (µm) for a channel, or ``None``.

        ``None`` is a legitimate answer and callers must treat it as *σ unavailable*
        rather than substituting a nominal — the same posture the rest of the thickness
        ladder takes.
        """
        sql = "SELECT thickness_um FROM measured_thickness WHERE channel = ?"
        args: list[Any] = [int(channel)]
        if plan_id:
            sql += " AND plan_id = ?"
            args.append(plan_id)
        if run_id:
            sql += " AND run_id = ?"
            args.append(run_id)
        sql += " ORDER BY thickness_id DESC LIMIT 1"
        row = self._conn.execute(sql, args).fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def measured_thickness(
        self, *, plan_id: str | None = None, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Every recorded thickness, oldest first, optionally filtered."""
        sql = ("SELECT thickness_id, plan_id, run_id, channel, level_um, "
               "thickness_um, uncertainty_um, instrument, operator, measured_at, notes "
               "FROM measured_thickness")
        where, args = [], []
        if plan_id:
            where.append("plan_id = ?")
            args.append(plan_id)
        if run_id:
            where.append("run_id = ?")
            args.append(run_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY thickness_id"
        keys = ("thickness_id", "plan_id", "run_id", "channel", "level_um",
                "thickness_um", "uncertainty_um", "instrument", "operator",
                "measured_at", "notes")
        return [dict(zip(keys, r)) for r in self._conn.execute(sql, args).fetchall()]

    def _migrate_fixture_corrections(self) -> None:
        """Which fixture blanks were subtracted from which measurement (E3, R17/§7.5).

        **An absent row means uncorrected**, and that is the honest reading for every
        row written before this table existed — which is why the correction is recorded
        here rather than as a nullable column with a default. A default would have to
        claim something about the past; a missing row claims nothing.
        """
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS fixture_corrections (
                   correction_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                   measurement_id INTEGER NOT NULL,
                   channel        INTEGER,
                   fixture_id     TEXT,
                   mode           TEXT NOT NULL,
                   R_short_ohm    REAL,
                   L_lead_H       REAL,
                   inherited      INTEGER NOT NULL DEFAULT 0,
                   declined       TEXT,
                   max_shift_pct  REAL,
                   induced_nonphysical INTEGER NOT NULL DEFAULT 0,
                   source_measurement_id INTEGER,
                   created_at     TEXT
               )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fixture_corrections_measurement "
            "ON fixture_corrections(measurement_id)"
        )
        self._conn.commit()

    def record_fixture_correction(
        self, measurement_id: int, correction: Any, outcome: Any = None
    ) -> int:
        """Record what was subtracted from *measurement_id*. Returns its row id.

        Records a declined correction too — ``mode = 'none'`` with the reason — because
        "no short blank existed yet" is a fact about the measurement worth keeping, and
        it is the difference between a spectrum nobody corrected and one nobody *could*.
        """
        from datetime import datetime as _dt

        cur = self._conn.execute(
            "INSERT INTO fixture_corrections "
            "(measurement_id, channel, fixture_id, mode, R_short_ohm, L_lead_H, "
            " inherited, declined, max_shift_pct, induced_nonphysical, "
            " source_measurement_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                int(measurement_id),
                int(getattr(correction, "channel", -1)),
                str(getattr(correction, "fixture_id", "") or ""),
                str(getattr(correction, "mode", "none")),
                _f_or_none(getattr(correction, "R_short_ohm", None)),
                _f_or_none(getattr(correction, "L_lead_H", None)),
                1 if getattr(correction, "inherited", False) else 0,
                str(getattr(correction, "declined", "") or "") or None,
                _f_or_none(getattr(outcome, "max_shift_pct", None)),
                int(getattr(outcome, "induced_nonphysical", 0) or 0),
                getattr(correction, "source_measurement_id", None),
                _dt.now().isoformat(timespec="seconds"),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def fixture_correction_for(self, measurement_id: int) -> dict[str, Any] | None:
        """The correction applied to *measurement_id*, or ``None`` if uncorrected."""
        row = self._conn.execute(
            "SELECT channel, fixture_id, mode, R_short_ohm, L_lead_H, inherited, "
            "declined, max_shift_pct, induced_nonphysical, source_measurement_id, "
            "created_at FROM fixture_corrections WHERE measurement_id = ? "
            "ORDER BY correction_id DESC LIMIT 1",
            (int(measurement_id),),
        ).fetchone()
        if row is None:
            return None
        keys = ("channel", "fixture_id", "mode", "R_short_ohm", "L_lead_H",
                "inherited", "declined", "max_shift_pct", "induced_nonphysical",
                "source_measurement_id", "created_at")
        out = dict(zip(keys, row))
        out["inherited"] = bool(out["inherited"])
        return out

    def _migrate_fit_gate_columns(self) -> None:
        """Add the gated engine's provenance columns to ``fit_results`` (E0/E1).

        Every one is nullable or defaults to what the legacy path already does, so an
        existing row keeps meaning exactly what it meant: ``engine='legacy'``,
        ``report_mode='split'``, ``dead_height_cm=0.0``, ``sigma_is_bound=0``.

        The ``engine`` backfill is the **only** surviving use of that literal, and it
        is still correct: a row this ALTER reaches predates the gated engine, so
        ``'legacy'`` is a fact about it and not a guess. New rows no longer take the
        SQL default at all — :func:`_fit_report_columns` supplies
        :data:`FIT_ENGINE_UNKNOWN` when nothing declared an engine. **No backfill in
        the other direction**: rewriting these rows to ``'unknown'`` would spend a
        true label to make a point about a false one.

        ``gate_log_json`` holds ``run_gates``' log verbatim — R17's "named gate and
        reason" with no translation layer between the check and the record.

        **The four ``arc_*`` columns (T7.7) ride along here** rather than in a
        migration of their own: they are four more nullable additions to the same
        table, and a second PRAGMA pass over ``fit_results`` would buy nothing. They
        take no ``NOT NULL DEFAULT`` — ``'unknown'`` is an *answer* the annotator can
        give, so defaulting to it would put that answer in the mouth of every row
        written before anything looked. NULL means never annotated, and there is
        nothing to prove otherwise for a row written in July.

        **The five goodness-of-fit columns ride along here too**, for the same
        reason the ``arc_*`` four do: five more nullable additions to the same table,
        and a third PRAGMA pass over ``fit_results`` would buy nothing.

        **No backfill and no new** :data:`SCHEMA_EPOCHS` **row**, following
        :meth:`_migrate_experiment_skipped_channels` and, more directly, the ``arc_*``
        columns above — which took no epoch row either; epoch 6 records a change to
        the arc *rule*, not the arrival of the columns. Historical rows keep NULL,
        meaning *no goodness-of-fit metric was recorded for this fit*, which is the
        exact truth about them: ``compute_fit_quality`` ran, its answer was handed to
        ``FitResult.quality``, and this method dropped it on the floor. Nothing
        recoverable after the fact reconstructs it — the residual needs the spectrum
        *and* the fitted trace, and ``z_fit`` was never stored. Recomputing from the
        stored parameters would manufacture a metric under today's fitter for a row
        fitted by an older one, which is the false comparability the ledger exists to
        prevent. This is a change of *shape*, not of meaning: no stored value's
        interpretation moves, which is the condition T2.3 set for skipping an epoch
        row.

        **The ``arc_state`` index is created here and cannot be created in ``_DDL``.**
        That script runs at ``__init__`` before any migration, where a legacy
        ``fit_results`` still lacks the column and ``CREATE INDEX`` would raise
        ``no such column`` inside ``executescript``, failing the open of every
        existing project — the same trap the conditions DDL documents, resolved the
        same way. Creating it unconditionally after the ALTER loop covers both
        paths, because this migration runs on every open.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(fit_results)"
            ).fetchall()
        }
        additions = {
            "engine": "TEXT NOT NULL DEFAULT 'legacy'",
            "gate_verdict": "TEXT",
            "gate_log_json": "TEXT NOT NULL DEFAULT '[]'",
            "n_points_used": "INTEGER",
            "n_points_dropped": "INTEGER",
            "report_mode": "TEXT NOT NULL DEFAULT 'split'",
            "R_sum_ohm": "REAL",
            "R_sum_se_ohm": "REAL",
            "rho_series_bulk": "REAL",
            "sigma_is_bound": "INTEGER NOT NULL DEFAULT 0",
            "sigma_rel_unc": "REAL",
            "phase_headroom": "REAL",
            "model_free_R_ohm": "REAL",
            "K_per_cm": "REAL",
            "K_route": "TEXT",
            "dead_height_cm": "REAL NOT NULL DEFAULT 0.0",
            "thickness_method": "TEXT",
            "thickness_unc_cm": "REAL",
            "arc_state": "TEXT",
            "arc_f_peak_hz": "REAL",
            "arc_f_low_hz": "REAL",
            "arc_phase_low_deg": "REAL",
            "chi2": "REAL",
            "chi2_reduced": "REAL",
            "r_squared": "REAL",
            "residual_rms_pct": "REAL",
            "residual_max_pct": "REAL",
        }
        changed = False
        for name, decl in additions.items():
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE fit_results ADD COLUMN {name} {decl}"
                )
                changed = True
        if changed:
            self._conn.commit()

        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fit_results_arc_state "
            "ON fit_results(arc_state)"
        )
        self._conn.commit()

    def _migrate_modality(self) -> None:
        """Add the modality/payload contract to ``measurements`` (Tier 2 comp. 3).

        Four columns that let a row describe a measurement of *any* kind, so a
        camera frame or a profilometry trace attaches to the same table instead of
        forcing a parallel one. The existing EIS columns stay put as the de-facto
        EIS side table during the transition (spec §4 component 3).

        ``modality TEXT NOT NULL DEFAULT 'eis'`` **knowingly bends** this file's
        defaults-record-absence convention, which everywhere else insists a default
        must not look like an answer (``electrode_mode='unknown'``, ``sweep_order``
        NULL rather than 0). It is justified here, and only here, because the
        default is not a guess about an unrecorded fact — it is a *known* one.
        Until this migration runs, ``record_measurement`` takes an ``EISResult``
        and nothing else can reach the table: every pre-existing row is an EIS
        spectrum, provably, by construction. ``'unknown'`` would therefore be the
        false statement, discarding a fact we hold with certainty and forcing every
        reader to special-case a NULL that never meant anything. The convention
        exists to stop defaults inventing facts; it is not violated by a default
        that records one.

        The other three follow the convention unbent:

        * ``payload_path`` — NULL means *no payload was written* (the write failed,
          or the row predates payloads). Never ``''``: an empty string is a path
          that has been recorded, and ``os.path.join`` would happily build from it.
        * ``payload_format`` — NULL alongside a NULL path; ``'netcdf4'`` when one
          was written. Stored beside the path rather than inferred from the suffix
          so a re-encoding is a data change, not a filename convention.
        * ``sample_uuid`` — column only. Minting belongs to T2.6, which assigns it
          at cast time; every row written before then is honestly NULL rather than
          carrying a uuid invented at measurement time, which would attach distinct
          identities to what may be one physical sample.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(measurements)"
            ).fetchall()
        }
        additions = {
            "modality": "TEXT NOT NULL DEFAULT 'eis'",
            "payload_path": "TEXT",
            "payload_format": "TEXT",
            "sample_uuid": "TEXT",
        }
        changed = False
        for name, decl in additions.items():
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE measurements ADD COLUMN {name} {decl}"
                )
                changed = True
        if changed:
            self._conn.commit()

    def _migrate_formulation_sample_uuid(self) -> None:
        """Add ``sample_uuid`` to ``formulations`` and ``electrode_occupancy`` (T2.6).

        :meth:`_migrate_modality` put the column on ``measurements`` only, which
        gives a spectrum an identity but nothing to join it *to*. The spine needs
        three anchors, because a physical sample is described by three rows that
        share nothing else reliable:

        * ``formulations`` — what was cast (volumes, thickness, the area it was
          divided by),
        * ``electrode_occupancy`` — which well it went into, on which board,
        * ``measurements`` — what was measured off it afterwards.

        ``(run_id, channel)`` almost joins them and is exactly wrong at the seam
        that matters: an electrode is board-relative and re-used across boards, a
        run casts the same channel numbers repeatedly, and a re-cast well produces
        a second formulation row that the first one's spectra would silently join
        to. A minted uuid is the only key that survives all three.

        Two separate tables in one migration because they are one fact. Splitting
        them would allow a database where a cast has an identity and the well it
        occupies does not — the halfway state this column exists to prevent.

        **No backfill**, following ``_migrate_formulation_area``: every historical
        row keeps ``NULL``, meaning *this row predates sample identity*. Inventing
        uuids for them would be worse than useless — a fresh uuid per row would
        assert that three rows describing one physical sample are three different
        samples, which is precisely the false statement the spine exists to
        refute. A resumed campaign therefore mints for new trials only.
        """
        for table in ("formulations", "electrode_occupancy"):
            cols = {
                row[1]
                for row in self._conn.execute(
                    f"PRAGMA table_info({table})"
                ).fetchall()
            }
            if "sample_uuid" not in cols:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN sample_uuid TEXT"
                )
        self._conn.commit()

    def _migrate_doe_outcome(self) -> None:
        """Add ``outcome`` + ``failure_reason`` to ``doe_parameters`` (T3.1b).

        Why this table rather than a new one: the DOE row already exists at
        exactly the right grain, is created *before* execution, and is already the
        row that carries the NULL objective. A second table would be a second
        definition of "a trial".

        Why it is needed at all: before this, only *one* failure signal was
        persisted at trial grain — ``objective_value`` being NULL — and it carried
        no reason. Every distinction the feasibility labels depend on (a rig
        timeout vs a film that never formed; an open circuit vs a short) existed
        **only in the log stream**, which dies with the process. So the reason had
        to become a column before a classifier could be trained on it.

        ``outcome`` vocabulary — ``'measured'`` | ``'infeasible'`` | ``'unknown'``,
        with NULL meaning *this row predates the feature*. There is deliberately
        **no ``'hardware_suspect'`` value**: a channel-reject pattern is a
        statement about a *channel across runs*, not about this trial, and this
        trial's own honest outcome is ``'unknown'``. Encoding a channel-level
        suspicion in a trial-level column would put two different subjects in one
        field — and a retraction would then have to rewrite history rather than
        simply stop counting the row.

        **No backfill and no new ``SCHEMA_EPOCHS`` row**, following
        :meth:`_migrate_formulation_sample_uuid`: historical rows keep NULL, which
        is *unknown*, never *empty*. Inventing an outcome for them would fabricate
        exactly the fact this column exists to record honestly — we cannot tell,
        after the event, whether a legacy NULL objective was a stage timeout or a
        film that never formed, and that distinction is the whole feature. This is
        a shape change rather than a change of meaning, which is the condition
        T2.3 set for skipping an epoch row.
        """
        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(doe_parameters)"
            ).fetchall()
        }
        for column in ("outcome", "failure_reason"):
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE doe_parameters ADD COLUMN {column} TEXT"
                )
        self._conn.commit()

    def _migrate_censored_observation_columns(self) -> None:
        """A stated number and its kind, on ``doe_parameters`` and ``fit_results`` ([e150], R3).

        A bound is a successful measurement with less nominal power than a value
        (operator, O2), so it has to be stored — but **not** in ``objective_value`` or
        ``sigma_S_per_cm``, whose every existing reader assumes a value. A reader that
        forgets to check a kind column would then read a bound as a measurement and
        raise nothing. Kept apart, the same omission only means that reader does not
        see bounds, which is today's behaviour.

        * ``doe_parameters``: ``objective_reported`` / ``objective_kind`` /
          ``objective_lower`` — written by :meth:`DataStore.update_doe_objective`.
        * ``fit_results``: ``sigma_reported_S_per_cm`` / ``sigma_kind`` /
          ``sigma_lower_S_per_cm`` / ``R_film_ohm`` / ``R_film_basis`` — written by
          :meth:`DataStore.record_fit` from the report.

        One migration for both tables because they are one vocabulary. **All nullable,
        no default, no backfill and no new** :data:`SCHEMA_EPOCHS` **row**, following
        :meth:`_migrate_doe_outcome`: a shape change, and no stored number changes
        meaning. A pre-feature ``doe_parameters`` row keeps NULL here and is read as a
        value by :meth:`DataStore.objective_observations` when it holds one — that is
        what it was. ``fit_results`` rows keep NULL, meaning *never classified*; their
        report is gone, so a classification now would be invented.
        """
        additions = {
            "doe_parameters": (("objective_reported", "REAL"),
                               ("objective_kind", "TEXT"),
                               ("objective_lower", "REAL")),
            "fit_results": (("sigma_reported_S_per_cm", "REAL"),
                            ("sigma_kind", "TEXT"),
                            ("sigma_lower_S_per_cm", "REAL"),
                            ("R_film_ohm", "REAL"),
                            ("R_film_basis", "TEXT")),
        }
        for table, columns in additions.items():
            cols = {row[1] for row in
                    self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for column, sql_type in columns:
                if column not in cols:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"
                    )
        self._conn.commit()

    def _migrate_fit_provenance_columns(self) -> None:
        """Calibration + phase-floor provenance on ``fit_results`` (T11.43).

        Written by :meth:`DataStore.record_fit` through
        :func:`_fit_provenance_columns`. **All nullable, no default, no backfill and
        no new** :data:`SCHEMA_EPOCHS` **row**, for the reason
        :meth:`_migrate_censored_observation_columns` gives: a shape change, and no
        stored number changes meaning. A pre-feature row keeps NULL — *not stated* —
        because the calibration it was read against was never recorded, and naming
        one now would be invented.
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(fit_results)").fetchall()}
        for column, sql_type in (("calibration_hash", "TEXT"),
                                 ("calibration_stale_reason", "TEXT"),
                                 ("tand_floor", "REAL"),
                                 ("phase_noise_at_ohm", "REAL"),
                                 ("floor_row_ids", "TEXT"),
                                 ("floor_class_provisional", "INTEGER"),
                                 ("regime_aware", "INTEGER")):
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE fit_results ADD COLUMN {column} {sql_type}")
        self._conn.commit()

    def _migrate_doe_observation_column(self) -> None:
        """``doe_parameters.observation_json`` (D2, rung 3c).

        Nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row,
        for :meth:`_migrate_censored_observation_columns`' reason: a shape change,
        and no stored number changes meaning. A pre-feature row keeps NULL —
        *not recorded* — because its observation object is gone.
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(doe_parameters)").fetchall()}
        if "observation_json" not in cols:
            self._conn.execute(
                "ALTER TABLE doe_parameters ADD COLUMN observation_json TEXT")
        self._conn.commit()

    def _migrate_measurement_invalid_reason(self) -> None:
        """``measurements.invalid_reason`` — why a row must not be used, NULL if usable.

        Nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row, for
        :meth:`_migrate_censored_observation_columns`' reason: a shape change, and no
        stored number changes meaning. Additive only, so a process still running older
        code keeps reading and writing the store — its INSERTs name their columns and
        leave this one NULL. Written only by :meth:`set_measurement_invalid`.
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(measurements)").fetchall()}
        if "invalid_reason" not in cols:
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN invalid_reason TEXT")
        self._conn.commit()

    def _migrate_bound_provenance_columns(self) -> None:
        """Floor and ceiling provenance on ``fit_results`` (``BOUND_PROVENANCE_COLUMNS``).

        All nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row, for
        :meth:`_migrate_fit_provenance_columns`' reason: a shape change, and no stored
        number changes meaning. A pre-feature row reads ``floor_source IS NULL`` — *not
        recorded* — which is the discriminator that keeps it from reading as "no floor".
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(fit_results)").fetchall()}
        for column, sql_type in (("floor_source", "TEXT"),
                                 ("floor_z_lookup_ohm", "REAL"),
                                 ("ceiling_basis", "TEXT"),
                                 ("ceiling_f_hz", "REAL"),
                                 ("ceiling_eps_deg", "REAL"),
                                 ("ceiling_reason", "TEXT")):
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE fit_results ADD COLUMN {column} {sql_type}")
        self._conn.commit()

    def _migrate_calibration_state_column(self) -> None:
        """``fit_results.calibration_state`` (:data:`CALIBRATION_STATE_COLUMN`).

        Nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row, for
        :meth:`_migrate_fit_provenance_columns`' reason: a shape change, and no stored
        number changes meaning. A pre-feature row reads NULL — *not recorded* — which
        is what keeps its NULL hash from reading as "no calibration".
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(fit_results)").fetchall()}
        if CALIBRATION_STATE_COLUMN not in cols:
            self._conn.execute(
                f"ALTER TABLE fit_results ADD COLUMN {CALIBRATION_STATE_COLUMN} TEXT")
        self._conn.commit()

    def _migrate_admission_wave_columns(self) -> None:
        """The value-admission wave's columns on ``fit_results`` (:data:`ADMISSION_COLUMNS`).

        All nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row, for
        :meth:`_migrate_bound_provenance_columns`' reason: a shape change, and no stored
        number changes meaning. A pre-wave row reads NULL — *not recorded*.
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(fit_results)").fetchall()}
        for column, sql_type in ADMISSION_COLUMN_TYPES:
            if column not in cols:
                self._conn.execute(
                    f"ALTER TABLE fit_results ADD COLUMN {column} {sql_type}")
        self._conn.commit()

    def _migrate_nominal_uncertainty(self) -> None:
        """``measurements.nominal_uncertainty_pct`` — the ± on ``nominal_value``, NULL if unstated.

        Nullable, no default, no backfill and no new :data:`SCHEMA_EPOCHS` row, for
        :meth:`_migrate_measurement_invalid_reason`'s reason: a shape change, and no
        stored number changes meaning. A sibling rather than a branch of
        :meth:`_migrate_measurement_role`, whose ``changed`` flag builds
        ``idx_measurements_role``. Written only by :meth:`record_measurement`.
        """
        cols = {row[1] for row in
                self._conn.execute("PRAGMA table_info(measurements)").fetchall()}
        if "nominal_uncertainty_pct" not in cols:
            self._conn.execute(
                "ALTER TABLE measurements ADD COLUMN nominal_uncertainty_pct REAL")
        self._conn.commit()

    def _migrate_schema_version(self) -> None:
        """Create and seed the ``schema_version`` epoch ledger (Tier 2 comp. 3).

        ``INSERT OR IGNORE`` on the primary key makes this idempotent *and*
        append-only in one stroke: re-opening a store is a no-op, and a row already
        present is never overwritten even if :data:`SCHEMA_EPOCHS` is later edited.
        That is deliberate — ``applied_at`` records when this database first learned
        of an epoch, which a rewriting seeder would destroy.

        The ``CREATE TABLE IF NOT EXISTS`` is repeated from the DDL so the function
        stands alone: a legacy database that has never run the DDL still gets the
        ledger, and the seed below has somewhere to land.
        """
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_version (
                   version    INTEGER PRIMARY KEY,
                   applied_at TEXT    NOT NULL,
                   kind       TEXT    NOT NULL
                              CHECK (kind IN ('schema', 'data-epoch')),
                   note       TEXT    NOT NULL DEFAULT ''
               )"""
        )
        now = _now_iso()
        for version, kind, note in SCHEMA_EPOCHS:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_version "
                "(version, applied_at, kind, note) VALUES (?, ?, ?, ?)",
                (version, now, kind, note),
            )
        self._conn.commit()

    # ── Schema / data epochs ────────────────────────────────────────────

    def schema_epochs(self) -> list[dict[str, Any]]:
        """Every ledger row, oldest first.

        Both kinds are returned together because a reader interpreting a stored
        value needs them together: ``'schema'`` rows say what shape the row has,
        ``'data-epoch'`` rows say what its numbers mean. Filtering is the caller's
        business — splitting them here would invite reading only one.
        """
        return [
            dict(r) for r in self._conn.execute(
                "SELECT version, applied_at, kind, note FROM schema_version "
                "ORDER BY version"
            ).fetchall()
        ]

    def current_schema_version(self) -> int:
        """The highest ledger version, or ``0`` if the ledger is empty.

        ``0`` is unambiguous: version numbering starts at 1, so it can only mean
        *no epoch has been recorded* — a database opened by code that predates the
        ledger. It never collides with a real epoch.
        """
        row = self._conn.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    # ── Thermal fits (Arrhenius / VFT) ──────────────────────────────────

    def record_thermal_fit(self, run_id: str, result: Any) -> int:
        """Insert one thermal-fit row (Arrhenius **or** VFT) into the unified table.

        The model is taken from ``result.model``.  Parameters absent from a given
        model (e.g. ``Ea_eV`` for a VFT fit, or ``B``/``T0`` for Arrhenius) are
        stored as ``NULL`` via ``getattr(..., None)``.

        Parameters
        ----------
        run_id : str
            Experiment run identifier.
        result : ArrheniusResult | VftResult
            Fitted output for a single channel.

        Returns
        -------
        int
            The ``id`` of the newly inserted row.
        """
        import json as _json

        cur = self._conn.execute(
            """
            INSERT INTO arrhenius_results (
                run_id, channel, model,
                Ea_eV, Ea_kJ_per_mol, ln_A, A, B, T0_K, T0_C,
                R_squared, T_min_C, T_max_C, n_points,
                fit_success, error_msg,
                conductivities_json, temperatures_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                result.channel,
                getattr(result, "model", "arrhenius"),
                getattr(result, "Ea_eV", None),
                getattr(result, "Ea_kJ_per_mol", None),
                getattr(result, "ln_A", None),
                getattr(result, "A", None),
                getattr(result, "B", None),
                getattr(result, "T0_K", None),
                getattr(result, "T0_C", None),
                result.R_squared,
                getattr(result, "T_min_C", None),
                getattr(result, "T_max_C", None),
                result.n_points,
                int(result.fit_success),
                result.error_msg,
                _json.dumps(result.conductivities),
                _json.dumps(result.temperatures_C),
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def record_arrhenius(self, run_id: str, result: Any) -> int:
        """Back-compat alias for :meth:`record_thermal_fit`."""
        return self.record_thermal_fit(run_id, result)

    def query_arrhenius(
        self,
        *,
        run_id: str | None = None,
        channel: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve Arrhenius result rows with optional filters.

        Parameters
        ----------
        run_id : str or None
            Filter to a specific experiment.
        channel : int or None
            Filter to a specific channel.

        Returns
        -------
        list[dict]
            Each dict matches one ``arrhenius_results`` row; ``conductivities``
            and ``temperatures_C`` are decoded from JSON into Python lists.
        """
        import json as _json

        params: list[Any] = []
        clauses: list[str] = []

        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if channel is not None:
            clauses.append("channel = ?")
            params.append(channel)

        sql = "SELECT * FROM arrhenius_results"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at, channel"

        rows = self._conn.execute(sql, params).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["conductivities"] = _json.loads(d.pop("conductivities_json", "[]"))
            d["temperatures_C"] = _json.loads(d.pop("temperatures_json", "[]"))
            results.append(d)
        return results

    def query_thermal_fits(
        self, *, run_id: str | None = None, channel: int | None = None
    ) -> list[dict[str, Any]]:
        """Alias for :meth:`query_arrhenius` — returns Arrhenius and VFT rows.

        Each row includes ``model`` and the model-specific columns
        (``Ea_eV``/… for Arrhenius, ``A``/``B``/``T0_K``/``T0_C`` for VFT).
        """
        return self.query_arrhenius(run_id=run_id, channel=channel)

    def _run_id_for_measurement(self, measurement_id: int) -> str:
        """Look up the run_id that owns *measurement_id*."""
        row = self._conn.execute(
            "SELECT run_id FROM measurements WHERE measurement_id = ?",
            (measurement_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"No measurement with id {measurement_id}")
        return row["run_id"]
