"""Pipeline C presentation: the C2 figure in the house encoding, and the report files.

Encodings (§6.1): colour = series (Okabe–Ito order); shape = cast method (○ rig, □ hand,
◇ reference); filled = value, hollow + arrow = bound, bar = interval; thin black ring =
admitted; grey × = set aside by a flag, drawn and counted, never omitted. The legend sits
outside the axes and keys each encoding once, for what is drawn: colour by patch, shape
and mark in neutral ink, and the well-label glyphs.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from softae.reports import composition, report_dir, style
from softae.reports.contract import SIGMA_STORED, T_BASIS_WORDS
from softae.reports.manifest import Manifest, record_entries
from softae.reports.pipelines.outcomes import C2Result

FIGURE = "figures/c2_composition_map.png"
FIG_SIZE = (11.0, 6.0)          # wide enough for the legend beside the axes
#: Provisional footer room for laying out before the labels are placed; save_figure
#: re-lays the figure for the real footer, which moves the axes by a pixel or two.
_FOOTER_RESERVE = 0.17
MARKER_PT, RING_PT, LABEL_PT = 8.5, 12.0, 7.5
_PX_PER_PT = style.DPI / 72
SHAPE_WORDS = {"rig": "rig cast", "hand": "hand cast", "reference": "reference"}

Box = tuple[float, float, float, float]


class LabelSpot(NamedTuple):
    side: str
    dx: float
    dy: float
    ha: str
    va: str


#: Label sides in preference order: (side, x sign, y sign, ha, va).
_SIDES = (("right", 1, 0, "left", "center"), ("left", -1, 0, "right", "center"),
          ("above", 0, 1, "center", "bottom"), ("below", 0, -1, "center", "top"))


def _flag(value: Any) -> bool:
    return bool(value) if pd.notna(value) else False


def _ratio_words(result: C2Result) -> tuple[str, str]:
    names = composition.ratio_names(result.x_key, result.axis)
    if names is None:
        return result.x_key, result.x_key
    return composition.short_name(names[0]), composition.short_name(names[1])


def _offsets(points: pd.DataFrame, series_order: list[str], log_x: bool) -> pd.Series:
    """Replicates fan out by 0.022 dec per well; each series shifts a little further."""
    factor = pd.Series(1.0, index=points.index)
    if not log_x:
        return factor
    for (series, _level), group in points.groupby(["series", "x_value"]):
        ordered = sorted(group.index, key=lambda i: str(points.at[i, "well"]))
        shift = 10 ** (0.05 * series_order.index(series))
        for i, idx in enumerate(ordered):
            factor[idx] = shift * 10 ** (style.REPLICATE_STEP_DEC * (i - (len(ordered) - 1) / 2))
    return factor


def _overlap(a: Box, b: Box) -> float:
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def _side_box(x: float, y: float, w: float, h: float, gap: float, sx: int, sy: int) -> Box:
    left = x + sx * gap - (w if sx < 0 else w / 2 if sx == 0 else 0.0)
    bottom = y + sy * gap - (h if sy < 0 else h / 2 if sy == 0 else 0.0)
    return left, bottom, left + w, bottom + h


def place_labels(points: Sequence[tuple[float, float]], sizes: Sequence[tuple[float, float]],
                 radii: Sequence[float], segments: Sequence[tuple[float, float, float]],
                 bounds: Box, pad: float = 2.0) -> list[LabelSpot]:
    """Where each point's label goes, in pixels from the point (display coordinates).

    Greedy and deterministic, in the order given: a label takes the first of right, left,
    above, below whose box clears every marker, every arrow or bar (*segments*, each
    ``(x, y0, y1)``), every label already placed and the axes edge (*bounds*); if none is
    clear, the side overlapping least. A point's own arrow therefore pushes its label off
    that side, and a close neighbour pushes it to the far side.
    """
    obstacles = [(x - r, y - r, x + r, y + r) for (x, y), r in zip(points, radii)]
    obstacles += [(x - 1.5, min(a, b), x + 1.5, max(a, b)) for x, a, b in segments]
    placed: list[Box] = []
    spots = []
    for (x, y), (w, h), r in zip(points, sizes, radii):
        gap = r + pad
        best: tuple[float, Box, LabelSpot] | None = None
        for side, sx, sy, ha, va in _SIDES:
            box = _side_box(x, y, w, h, gap, sx, sy)
            cost = w * h - _overlap(box, bounds) + sum(_overlap(box, o)
                                                       for o in (*obstacles, *placed))
            if best is None or cost < best[0]:
                best = (cost, box, LabelSpot(side, sx * gap, sy * gap, ha, va))
            if cost == 0:
                break
        placed.append(best[1])
        spots.append(best[2])
    return spots


def _shape_key(row: pd.Series) -> str:
    return "reference" if row["role"] == "reference" else str(row["cast_method"])


def _draw_point(ax: Any, x: float, row: pd.Series,
                colour: str) -> tuple[set[str], list[tuple[float, float, float]]]:
    """Draw one read; return the marks it used and any arrow or bar (data coordinates)."""
    y = float(row["reported"])
    if str(row["status"]).startswith("set_aside"):
        ax.plot(x, y, marker="x", ms=MARKER_PT, mew=1.6, color=style.FLAGGED, ls="none",
                zorder=3)
        return {"set_aside"}, []
    marker = style.MARKERS.get(_shape_key(row), style.UNKNOWN_MARKER)
    bound = row["kind"] != "value"
    ax.plot(x, y, marker=marker, ms=MARKER_PT, mew=1.8, mec=colour,
            mfc="white" if bound else colour, ls="none", zorder=3)
    marks = {"bound" if bound else "value"}
    if _flag(row["admitted"]):
        ax.plot(x, y, marker=marker, ms=RING_PT, mew=0.8, mec=style.INK, mfc="none",
                ls="none", zorder=4)
        marks.add("admitted")
    lower = row.get("lower")
    if row["kind"] == "upper_bound" and isinstance(lower, float) and np.isfinite(lower):
        ax.plot([x, x], [lower, y], color=colour, lw=1.2, zorder=2)
        return marks | {"interval"}, [(x, lower, y)]
    if not bound:
        return marks, []
    tip = y / 1.9 if row["kind"] == "upper_bound" else y * 1.9
    start = y / 1.12 if tip < y else y * 1.12
    ax.annotate("", xy=(x, tip), xytext=(x, start),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.3), zorder=2)
    return marks, [(x, start, tip)]


def _label(row: pd.Series) -> str:
    text = str(row["well"]) + style.BASIS_GLYPHS.get(str(row["basis"]), "")
    return text + ("ˢ" if _flag(row.get("flag_spectated")) else "")


def _label_points(fig: Any, ax: Any, pts: pd.DataFrame, xs: pd.Series,
                  segments: list[tuple[float, float, float]]) -> None:
    """Annotate every point with its well label, placed clear of its neighbours."""
    fig.canvas.draw()                      # final limits and layout before measuring
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    anchors = [(float(xs[i]), float(row["reported"])) for i, row in pts.iterrows()]
    texts = [ax.annotate(_label(row), xy, xytext=(0, 0), textcoords="offset pixels",
                         fontsize=LABEL_PT, color=style.MUTED)
             for xy, (_, row) in zip(anchors, pts.iterrows())]
    sizes = [(b.width, b.height) for b in (t.get_window_extent(renderer) for t in texts)]
    radii = [(RING_PT if _flag(row["admitted"]) and not str(row["status"]).startswith(
              "set_aside") else MARKER_PT) / 2 * _PX_PER_PT for _, row in pts.iterrows()]
    seg_px = [(to_px((x, a))[0], to_px((x, a))[1], to_px((x, b))[1]) for x, a, b in segments]
    spots = place_labels([tuple(to_px(xy)) for xy in anchors], sizes, radii, seg_px,
                         tuple(ax.get_window_extent(renderer).extents))
    for text, spot in zip(texts, spots):
        text.set_position((spot.dx, spot.dy))
        text.set_ha(spot.ha)
        text.set_va(spot.va)


def _ticks(ax: Any, result: C2Result) -> None:
    levels = sorted(result.points["x_value"].unique())
    a, b = _ratio_words(result)
    if result.inverse:
        ax.set_xticks([1 / v for v in levels])
        ax.set_xticklabels([f"{1 / v:.3f}\n({a}:{b} {v:g})" for v in levels], fontsize=9)
        ax.set_xlabel(f"Salt content, {b} per {a} (molar)", color=style.INK, fontsize=10)
    else:
        ax.set_xlabel(result.x_key, color=style.INK, fontsize=10)


def _draw_means(ax: Any, result: C2Result, colours: dict[str, str]) -> list[Line2D]:
    """Values-only geometric mean per level, one line per group; their legend handles."""
    handles = []
    for group in result.groups:
        lv = [lv for lv in group.levels if lv.gm is not None]
        if len(lv) < 2:
            continue
        style_kw = dict(color=colours[group.series], lw=1.3, alpha=0.75,
                        ls="--" if group.basis == "film_only" else "-")
        ax.plot([1 / v.level if result.inverse else v.level for v in lv],
                [v.gm for v in lv], zorder=1, **style_kw)
        basis = "" if group.basis == "mixed" else f", {group.basis}"
        n_all = sum(v.n for v in group.levels)
        handles.append(Line2D([], [], **style_kw, label=f"{group.series} geo. mean{basis} "
                                                         f"(values, n={group.pool.n}/{n_all})"))
    return handles


def _header(text: str) -> Line2D:
    return Line2D([], [], ls="none", label=text)


def _ink(marker: str, label: str, **kw: Any) -> Line2D:
    base = dict(marker=marker, ls="none", ms=7, mew=1.4, color=style.INK)
    return Line2D([], [], **{**base, **kw}, label=label)


_MARK_KEY = (("value", lambda: _ink("o", "value")),
             ("bound", lambda: _ink("o", "bound (arrow = direction)", mfc="white")),
             ("interval", lambda: _ink("|", "interval (bar to lower)", ms=10)),
             ("admitted", lambda: _ink("o", "admitted (ring)", ms=10, mew=0.8, mfc="none")),
             ("set_aside", lambda: _ink("x", "set aside by a flag", color=style.FLAGGED)))


def _legend_handles(result: C2Result, colours: dict[str, str], marks: set[str],
                    means: list[Line2D]) -> tuple[list, list[str]]:
    """Each encoding keyed once, for what is drawn; and the section headers' labels."""
    pts = result.points
    drawn = pts[~pts["status"].str.startswith("set_aside")]
    shapes = sorted({_shape_key(r) for _, r in drawn.iterrows()},
                    key=lambda k: (list(SHAPE_WORDS).index(k) if k in SHAPE_WORDS else 9, k))
    bases = set(pts["basis"].astype(str))
    glyphs = [f"{g}  {b}" for b, g in style.BASIS_GLYPHS.items() if b in bases]
    if unmarked := sorted(bases - set(style.BASIS_GLYPHS)):
        glyphs.append(f"no mark: {', '.join(unmarked)}")
    if pts.get("flag_spectated", pd.Series(dtype=object)).map(_flag).any():
        glyphs.append("ˢ  spectated well")
    sections = [
        (f"Colour: {result.options.series}",
         [Patch(facecolor=colours[s], edgecolor="none", label=s) for s in colours]),
        ("Shape", [_ink(style.MARKERS.get(k, style.UNKNOWN_MARKER),
                        SHAPE_WORDS.get(k, f"cast method {k}")) for k in shapes]),
        ("Mark", [make() for name, make in _MARK_KEY if name in marks]),
        ("Line", means),
        ("Well label", [_header(g) for g in glyphs])]
    handles, headers = [], []
    for title, entries in sections:
        if entries:
            handles += [_header(title), *entries]
            headers.append(title)
    return handles, headers


def draw_c2(result: C2Result, title: str) -> style.HouseFigure:
    fig = style.new_figure(*FIG_SIZE)
    ax = fig.add_subplot()
    pts = result.points
    order = sorted(pts["series"].unique())
    colours = {s: style.series_colour(i) for i, s in enumerate(order)}
    xs = (1 / pts["x_value"] if result.inverse else pts["x_value"]) \
        * _offsets(pts, order, result.inverse)
    marks: set[str] = set()
    segments: list[tuple[float, float, float]] = []
    for idx, row in pts.iterrows():
        drawn, segs = _draw_point(ax, float(xs[idx]), row, colours[row["series"]])
        marks |= drawn
        segments += segs
    means = _draw_means(ax, result, colours)
    style.style_axes(ax, log_x=result.inverse, log_y=True)
    _ticks(ax, result)
    ax.set_ylabel("Recorded conductivity (S/cm), relative scale", color=style.INK, fontsize=10)
    handles, headers = _legend_handles(result, colours, marks, means)
    legend = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                       borderaxespad=0.0, fontsize=7.5, frameon=False, labelcolor=style.INK)
    for text in legend.get_texts():
        if text.get_text() in headers:
            text.set_fontweight("bold")
    style.title(ax, title)
    fig.tight_layout(rect=(0, _FOOTER_RESERVE, 1, 1))
    _label_points(fig, ax, pts, xs, segments)
    return fig


def figure_notes(result: C2Result, selection: str) -> style.FigureNotes:
    pts = result.points
    aside = {k: v for k, v in result.flagged.items() if v}
    aside.update({label: n for label, n in result.steps if n})
    extra = ["Replicates offset sideways for legibility; each tick is the level."]
    if result.options.mix:
        extra.append(f"Statistics pool across {', '.join(result.options.mix)} by request "
                     "(--mix); R8 keeps them apart by default.")
    hashes = sorted({str(h) for h in pts["cal_hash"] if str(h) not in ("NA", "")})
    return style.FigureNotes(selection=selection, n_shown=len(pts), set_aside=aside,
                             sigma_sources=sorted(pts["sigma_source"].unique()) or [SIGMA_STORED],
                             cal_hashes=hashes or ["none recorded"], film_sigma=True,
                             temperature_basis=T_BASIS_WORDS, extra=extra)


def _fmt(value: Any, spec: str = ".3g") -> str:
    return "—" if value is None else format(value, spec)


def group_rows(result: C2Result) -> list[dict]:
    return [{"series": g.series, "basis_class": g.basis, "n_values": g.pool.n,
             "slope": g.trend.slope if g.trend else None,
             "slope_se": g.trend.slope_se if g.trend else None,
             "resid_dec": g.trend.resid_dec if g.trend else None,
             "spearman": g.trend.spearman if g.trend else None,
             "pool_keys": "; ".join(g.pool.keys), "facets": ",".join(g.pool.facets) or "none"}
            for g in result.groups]


def level_rows(result: C2Result) -> list[dict]:
    return [{"series": g.series, "basis_class": g.basis, "level": lv.level, "n": lv.n,
             "n_values": lv.n_values, "geometric_mean": lv.gm, "max_over_min": lv.max_over_min,
             "wells": " ".join(map(str, lv.wells))}
            for g in result.groups for lv in g.levels]


def _md_table(rows: list[dict]) -> list[str]:
    if not rows:
        return ["None."]
    heads = list(rows[0])
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(v) if isinstance(v, float) or v is None else str(v)
                                     for v in r.values()) + " |")
    return out


def render_report(result: C2Result, mix: pd.DataFrame, withheld: pd.DataFrame,
                  notes: style.FigureNotes, manifest: Manifest) -> str:
    groups = group_rows(result)
    bluf = [f"- {g['series']} ({g['basis_class']}): {g['n_values']} values"
            + (f", slope {g['slope']:.2f} ± {g['slope_se']:.2f}, residual "
               f"{g['resid_dec']:.2f} dec, Spearman {g['spearman']:.2f}"
               if g["slope"] is not None else "") for g in groups]
    aside = Counter(dict(result.flagged))
    lines = ["# Campaign outcomes: C2 composition map, C4 table", "",
             f"Selection: {notes.selection}. Manifest `{manifest.id}`, git {manifest.git_short}.",
             "", "## Bottom line", "", f"- {notes.n_shown} reads shown on x = `{result.x_key}`.",
             *bluf, "", "## Selection and set-aside", "",
             *_md_table([{"step": s, "n": n} for s, n in result.steps]), "",
             *_md_table([{"flag": f, "n set aside": n} for f, n in aside.items()]), "",
             "## Basis of every number", "",
             f"- σ source: {', '.join(notes.sigma_sources)}.",
             f"- Calibration hash(es): {', '.join(notes.cal_hashes)}.",
             "- Scale class: relative_unqualified_geometry. " + style.SCALE_WORDS + ".",
             f"- Temperature basis: {notes.temperature_basis}.",
             "- Statistics use values only; bounds are drawn, never averaged.", *(
                 f"- {e}" for e in notes.extra), "",
             "## C2 composition map", "", f"![C2]({FIGURE})", "", *_md_table(groups), "",
             *_md_table(level_rows(result)), "", "## C4 regime and admission", "",
             *_md_table(mix.to_dict("records")), "", *_md_table(withheld.to_dict("records")),
             "", "## Notes", "", *(f"- {n}" for n in manifest.notes or ["None."]), ""]
    return "\n".join(lines)


def write_report(out: Path, frame: pd.DataFrame, result: C2Result, mix: pd.DataFrame,
                 withheld: pd.DataFrame, manifest: Manifest, selection: str,
                 title: str) -> list[Path]:
    """Every file of one outcomes report, each created exclusively."""
    report_dir.create_report_dir(out)
    csv = {"observations.csv": frame, "tables/c2_points.csv": result.points,
           "tables/c2_groups.csv": pd.DataFrame(group_rows(result)),
           "tables/c2_levels.csv": pd.DataFrame(level_rows(result)),
           "tables/c2_set_aside.csv": pd.DataFrame(
               [*({"reason": s, "n": n} for s, n in result.steps),
                *({"reason": f, "n": n} for f, n in result.flagged.items())]),
           "tables/c4_regime_kind.csv": mix, "tables/c4_withheld.csv": withheld}
    paths = [report_dir.write_text(out, name, df.to_csv(index=False, na_rep="NA"))
             for name, df in csv.items()]
    notes = figure_notes(result, selection)
    paths.append(style.save_figure(draw_c2(result, title), out / FIGURE, manifest, notes))
    manifest.records = record_entries(frame, result.pooled_ids)
    paths.append(report_dir.write_text(out, "report.md",
                                       render_report(result, mix, withheld, notes, manifest)))
    paths.append(report_dir.write_text(out, "manifest.json", manifest.to_json()))
    return paths
