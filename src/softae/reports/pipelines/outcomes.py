"""Pipeline C, Wave 1: the composition map C2 and the regime/admission table C4 (§6).

Input is real sample reads with a stored σ. The default view is "recorded" (R5): every
classified, non-invalid, non-not-poolable read, admitted or not. Each sample counts once,
at its latest certified read (R9). Statistics are geometric means and a log-log trend of
**values only**, and every one goes through :func:`softae.reports.flags.pool`.

``sum``-basis values are never pooled with film-only ones (R8), so by default the
statistics split by ``basis_class``. ``--mix basis_class`` pools them on purpose (the
seed figure did) and says so in the footer and the manifest.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from softae.config import loader as config_loader
from softae.core.formulation import ChemicalCatalog
from softae.core.run_summary_render import composition_header
from softae.reports import composition, report_dir
from softae.reports.contract import NA
from softae.reports.flags import ALWAYS_EXCLUDED, Pool, flag_hits, pool, set_aside
from softae.reports.loader import load

#: Set aside from C statistics by default (§2.4 column C), after the always-excluded two.
C2_EXCLUDE = ("flag_settle_round", "flag_unmeasured", "flag_reference", "flag_verdict")
#: Cannot be re-included: ruled out by the operator, or carrying no σ to plot.
NOT_INCLUDABLE = frozenset({*ALWAYS_EXCLUDED, "flag_settle_round", "flag_unmeasured"})
BOUND_KINDS = ("upper_bound", "lower_bound")
READ_CHOICES = ("latest", "first", "all")
#: The only cross-key pooling ruled: sum with film-only bases, as the seed figure did (R8).
MIX_CHOICES = ("basis_class",)


@dataclass(frozen=True)
class C2Options:
    x: str | None = None
    series: str = "cast_batch"
    keep: tuple[tuple[tuple[str, str], ...], ...] = ()
    read: str = "latest"
    mix: tuple[str, ...] = ()
    include_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.read not in READ_CHOICES:
            raise ValueError(f"--read must be one of {READ_CHOICES}")
        if bad := [f for f in self.mix if f not in MIX_CHOICES]:
            raise ValueError(f"--mix accepts only {', '.join(MIX_CHOICES)}, the only mix "
                             f"ruled; refused: {bad}")
        if bad := [f for f in self.include_flags if f in NOT_INCLUDABLE]:
            raise ValueError(f"--include-flag cannot re-include {bad}")

    @property
    def exclude(self) -> tuple[str, ...]:
        return tuple(f for f in C2_EXCLUDE if f not in self.include_flags)


def parse_keep(text: str) -> tuple[tuple[str, str], ...]:
    """``cast_batch=batch1,cast_method=hand`` → one AND-clause; clauses OR together."""
    pairs = [part.split("=", 1) for part in text.split(",") if part.strip()]
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError(f"--keep wants field=value[,field=value]: {text!r}")
    return tuple((k.strip(), v.strip()) for k, v in pairs)


@dataclass
class Trend:
    n: int
    slope: float
    slope_se: float
    resid_dec: float
    spearman: float


@dataclass
class Level:
    level: float
    n: int
    n_values: int
    gm: float | None
    max_over_min: float | None
    wells: list[Any]


@dataclass
class C2Group:
    series: str
    basis: str
    pool: Pool
    trend: Trend | None
    levels: list[Level]


@dataclass
class C2Result:
    x_key: str
    x_kind: str
    axis: dict | None
    points: pd.DataFrame
    groups: list[C2Group]
    steps: list[tuple[str, int]]
    flagged: Counter
    options: C2Options
    pooled_ids: set[str] = field(default_factory=set)

    @property
    def inverse(self) -> bool:
        return self.x_kind == "molar_ratio"


def _step(rows: pd.DataFrame, mask: pd.Series, label: str,
          steps: list[tuple[str, int]]) -> pd.DataFrame:
    steps.append((label, int((~mask).sum())))
    return rows[mask]


def _keep_mask(rows: pd.DataFrame, clauses: tuple) -> pd.Series:
    mask = pd.Series(False, index=rows.index)
    for clause in clauses:
        hit = pd.Series(True, index=rows.index)
        for name, value in clause:
            if name not in rows:
                raise ValueError(f"--keep names no record field {name!r}")
            hit &= rows[name].astype(str) == value
        mask |= hit
    return mask


def _read_mask(rows: pd.DataFrame, read: str) -> pd.Series:
    """R9: one stated read per sample; reads without a σ or a sample id are untouched."""
    mask = pd.Series(True, index=rows.index)
    if read == "all":
        return mask
    stated = rows[(rows["sigma_source"] == "stored_observation")
                  & (rows["sample_uuid"] != "unknown")]
    ordered = stated.sort_values("measured_at_utc", ascending=(read == "first"))
    mask[ordered.index[ordered.duplicated("sample_uuid", keep="first")]] = False
    return mask


def candidates(frame: pd.DataFrame, opts: C2Options) -> tuple[pd.DataFrame, list]:
    """The rows C2 considers, and how many each selection step removed (none are flags)."""
    steps: list[tuple[str, int]] = []
    rows = _step(frame, frame["realness"] == "real", "realness other than real", steps)
    rows = _step(rows, rows["role"].isin(["sample", "reference"]), "calibration role", steps)
    if opts.keep:
        rows = _step(rows, _keep_mask(rows, opts.keep), "outside --keep", steps)
    rows = _step(rows, _read_mask(rows, opts.read), f"other read of the same sample "
                 f"(--read {opts.read})", steps)
    return rows, steps


def choose_x(rows: pd.DataFrame, x: str | None) -> str:
    """``--x``, else the one composition axis that varies across the rows."""
    if x is not None:
        if f"comp.{x}" not in rows:
            raise ValueError(f"--x {x!r} is not a composition axis of the selection")
        return x
    varying = [c[5:] for c in rows if c.startswith("comp.") and rows[c].nunique() > 1]
    if len(varying) != 1:
        raise ValueError(f"name the x axis with --x; varying axes: {varying or 'none'}")
    return varying[0]


def _plot_x(values: pd.Series, inverse: bool) -> pd.Series:
    return 1.0 / values if inverse else values


def trend(points: pd.DataFrame, inverse: bool) -> Trend | None:
    """Log-log OLS of σ on x (Li per EO for a molar ratio), as the seed computes it."""
    x = _plot_x(points["x_value"], inverse).astype(float)
    if len(points) < 3 or x.nunique() < 2 or (x <= 0).any():
        return None
    lx, ly = np.log10(x.to_numpy()), np.log10(points["reported"].astype(float).to_numpy())
    sxx = float(((lx - lx.mean()) ** 2).sum())
    slope = float(((lx - lx.mean()) * (ly - ly.mean())).sum() / sxx)
    resid = ly - (slope * lx + (ly.mean() - slope * lx.mean()))
    s = math.sqrt(float((resid ** 2).sum()) / (len(lx) - 2))
    return Trend(len(lx), slope, s / math.sqrt(sxx), s, float(spearmanr(lx, ly).statistic))


def levels(pooled: pd.DataFrame, series_rows: pd.DataFrame) -> list[Level]:
    out = []
    for level in sorted(series_rows["x_value"].unique()):
        values = pooled[pooled["x_value"] == level]["reported"].astype(float)
        here = series_rows[series_rows["x_value"] == level]
        gm = float(10 ** np.log10(values).mean()) if len(values) else None
        spread = float(values.max() / values.min()) if len(values) > 1 else None
        out.append(Level(float(level), len(here), len(values), gm, spread,
                         sorted(here["well"].tolist(), key=str)))
    return out


def _status(rows: pd.DataFrame, exclude: tuple[str, ...]) -> pd.Series:
    status = pd.Series(np.where(rows["kind"].isin(BOUND_KINDS), "bound", "value"),
                       index=rows.index)
    for flag in reversed((*ALWAYS_EXCLUDED, *exclude)):
        status[flag_hits(rows, flag)] = f"set_aside:{flag}"
    return status


def compute_c2(frame: pd.DataFrame, opts: C2Options) -> C2Result:
    rows, steps = candidates(frame, opts)
    kept, flagged = set_aside(rows, opts.exclude)
    x_key = choose_x(kept, opts.x)
    axis = (frame.attrs.get("axes") or {}).get(x_key)
    x_kind = composition.axis_kind(x_key, axis)
    no_x = rows[f"comp.{x_key}"].isna()      # flagged rows too: none of them is drawn
    steps.append((f"no value on the x axis ({x_key})", int(no_x.sum())))
    drawn = rows[rows["kind"].isin(("value", *BOUND_KINDS)) & rows[f"comp.{x_key}"].notna()]
    points = drawn.assign(x_value=drawn[f"comp.{x_key}"], status=_status(drawn, opts.exclude),
                          series=drawn[opts.series].astype(str))
    groups, pooled_ids = [], set()
    split = "basis_class" not in opts.mix
    for series in sorted(points["series"].unique()):
        mine = points[points["series"] == series]
        live = mine[~mine["status"].str.startswith("set_aside")]
        values = mine[mine["kind"] == "value"]
        by_basis = values.groupby("basis_class") if split else [("mixed", values)]
        for basis, group in by_basis:
            pooled = pool(group, facets=opts.mix, exclude=opts.exclude)
            if pooled.n == 0:
                continue
            pooled_ids |= set(pooled.frame["record_id"])
            groups.append(C2Group(series, str(basis), pooled,
                                  trend(pooled.frame, x_kind == "molar_ratio"),
                                  levels(pooled.frame, live)))
    return C2Result(x_key, x_kind, axis, points, groups, steps, flagged, opts, pooled_ids)


def c4_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regime × kind × admitted, and withheld reasons, per read run (C4, table only)."""
    claims = frame[frame["doe_id"] != NA]
    if claims.empty:
        empty = pd.DataFrame(columns=["read_run_id", "n"])
        return empty, empty
    mix = (claims.astype({"regime": str, "kind": str, "admitted": str})
           .groupby(["read_run_id", "regime", "kind", "admitted"]).size()
           .rename("n").reset_index())
    withheld = (claims.groupby(["read_run_id", "withheld_reason"]).size()
                .rename("n").reset_index())
    return mix, withheld


# ── command line (``softae-analyze outcomes``) ─────────────────────────────────

HELP = "pipeline C: the composition map C2 and the regime/admission table C4"


def add_arguments(p: Any) -> None:
    p.add_argument("--x", default=None, help="composition axis for x (default: the one "
                   "that varies), e.g. ratio_Ethylene_oxide_Lithium_chloride")
    p.add_argument("--series", default="cast_batch",
                   help="record field that colours the series (default cast_batch)")
    p.add_argument("--keep", action="append", default=[], metavar="FIELD=V[,FIELD=V]",
                   help="keep only reads matching this AND-clause; repeat to OR clauses")
    p.add_argument("--read", choices=READ_CHOICES, default="latest",
                   help="which read of a re-read sample counts (R9; default latest)")
    p.add_argument("--mix", action="append", default=[], metavar="KEY_FIELD",
                   help="let a statistic pool across this poolability-key field; only "
                        "basis_class is ruled. Recorded in the footer and manifest")
    p.add_argument("--include-flag", action="append", default=[], dest="include_flags",
                   metavar="FLAG", help="re-include reads carrying this flag in statistics")


def _catalog() -> tuple[ChemicalCatalog | None, str]:
    """The chemical catalog for axis labels, and a manifest note saying where they came from."""
    path = config_loader.data_root() / "chemicals.csv"
    if not path.is_file():
        return None, f"No chemical catalog at {path}; axis labels use the key's own names."
    try:
        return ChemicalCatalog.load_csv(path), f"Axis labels from the chemical catalog at {path}."
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        return None, (f"Chemical catalog at {path} unreadable ({type(exc).__name__}: {exc}); "
                      "axis labels use the key's own names.")


def _print_summary(result: C2Result) -> None:
    print(f"C2 x = {result.x_key}; {len(result.points)} reads drawn")
    for g in result.groups:
        t = g.trend
        line = f"  {g.series} [{g.basis}] values n={g.pool.n}"
        if t:
            line += (f" slope={t.slope:.2f}+-{t.slope_se:.2f} resid={t.resid_dec:.2f} dec "
                     f"spearman={t.spearman:.2f}")
        print(line)
        for lv in g.levels:
            if lv.gm is not None:
                print(f"    level {lv.level:g}: values {lv.n_values} of {lv.n}, "
                      f"geometric mean {lv.gm:.2e}")


def run(args: Any, conn: Any, project_dir: Any, selection: Any) -> int:
    # Local: outcomes_figs imports C2Result from here, and matplotlib loads only to draw.
    from softae.reports.pipelines.outcomes_figs import write_report

    opts = C2Options(x=args.x, series=args.series,
                     keep=tuple(parse_keep(k) for k in args.keep), read=args.read,
                     mix=tuple(args.mix), include_flags=tuple(args.include_flags))
    frame, manifest = load(conn, project_dir, selection, pipeline="outcomes")
    result = compute_c2(frame, opts)
    manifest.selection.update(x=result.x_key, series=opts.series, keep=list(args.keep),
                              read=opts.read)
    manifest.overrides.update({k: v for k, v in (("mix", list(opts.mix)),
                               ("include_flags", list(opts.include_flags))) if v})
    words = selection.describe() + "".join(f"; keep {k}" for k in args.keep) \
        + f"; read {opts.read}"
    catalog, catalog_note = _catalog()
    manifest.notes.append(catalog_note)
    header = composition_header(result.x_key, result.axis, catalog)
    out = Path(args.out) if args.out else report_dir.default_report_dir(
        project_dir, "outcomes", selection.describe())
    mix, withheld = c4_tables(frame)
    paths = write_report(out, frame, result, mix, withheld, manifest, words,
                         f"Recorded conductivity against {header}")
    _print_summary(result)
    print(f"report: {out}")
    for path in paths:
        print(f"  wrote {path.relative_to(out)}")
    return 0
