"""House figure style (spec §7), derived from the 2026-12-18 salt-trend seed figure.

:func:`save_figure` is the only save path. Figures come from :func:`new_figure`, whose
``savefig`` refuses to run until :func:`save_figure` has attached the footer, so a bare
``fig.savefig(...)`` is a refusal rather than an unlabelled PNG (H28). The footer names
the selection, the counts shown and set aside, the σ source, the calibration hashes,
the scale caveat, the temperature basis, and the manifest id with the git short hash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from softae.reports.contract import SCALE_WORDS, T_BASIS_WORDS
from softae.reports.manifest import Manifest
from softae.reports.report_dir import open_binary

INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
FLAGGED = "#8c959f"
OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7")
DPI = 170
#: Shape = cast method (○ rig, □ hand); ◇ = reference role.
MARKERS = {"rig": "o", "hand": "s", "reference": "D"}
UNKNOWN_MARKER = "^"
BASIS_GLYPHS = {"split_bulk": "*", "regime_a_fit_rb": "ᴬ", "regime_b_film_arc": "ᵇ"}
REPLICATE_STEP_DEC = 0.022


class FooterRefused(RuntimeError):
    """A figure was saved without the mandatory footer, or with a part of it missing."""


@dataclass
class FigureNotes:
    """What the footer must state; every field is required and checked."""

    selection: str
    n_shown: int
    set_aside: dict[str, int]
    sigma_sources: list[str]
    cal_hashes: list[str]
    film_sigma: bool
    temperature_basis: str = T_BASIS_WORDS
    extra: list[str] = field(default_factory=list)

    def missing(self) -> list[str]:
        gaps = [name for name, ok in (
            ("selection", bool(str(self.selection).strip())),
            ("n_shown", isinstance(self.n_shown, int)),
            ("set_aside", isinstance(self.set_aside, dict)),
            ("sigma_sources", bool(self.sigma_sources)),
            ("cal_hashes", bool(self.cal_hashes)),
            ("temperature_basis", bool(str(self.temperature_basis).strip()))) if not ok]
        return gaps


class HouseFigure(Figure):
    """A figure that will not save without its footer."""

    _softae_footer: str | None = None

    def savefig(self, *args: Any, **kwargs: Any) -> None:  # noqa: D102 - see class doc
        if not self._softae_footer:
            raise FooterRefused("figure has no footer; save it through "
                                "softae.reports.style.save_figure")
        super().savefig(*args, **kwargs)


def new_figure(width: float = 8.4, height: float = 5.6) -> HouseFigure:
    fig = HouseFigure(figsize=(width, height), dpi=DPI)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    return fig


def style_axes(ax: Any, *, log_x: bool = False, log_y: bool = True) -> None:
    """Seed encodings: plain spines, log axes without minor ticks, major grid only."""
    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def title(ax: Any, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10.5, color=INK, pad=12)


def series_colour(index: int) -> str:
    return OKABE_ITO[index % len(OKABE_ITO)]


def footer_lines(notes: FigureNotes, manifest: Manifest) -> list[str]:
    missing = notes.missing()
    if missing:
        raise FooterRefused("footer incomplete: " + ", ".join(missing))
    aside = ", ".join(f"{k} {v}" for k, v in notes.set_aside.items() if v) or "none"
    lines = [f"Selection: {notes.selection}.",
             f"Shown {notes.n_shown}; set aside: {aside}.",
             f"σ source: {', '.join(notes.sigma_sources)}. Calibration: "
             f"{', '.join(notes.cal_hashes)}. Temperature: {notes.temperature_basis}."]
    if notes.film_sigma:
        lines.append(SCALE_WORDS + ".")
    lines += notes.extra
    lines.append(f"Manifest {manifest.id} · git {manifest.git_short}")
    return lines


def save_figure(fig: Figure, path: Path, manifest: Manifest, notes: FigureNotes) -> Path:
    """Attach the footer and write the PNG to *path*, which must not exist yet."""
    lines = footer_lines(notes, manifest)
    fig.text(0.01, 0.01, "\n".join(lines), fontsize=6.6, color=MUTED, va="bottom",
             ha="left", wrap=True)
    line_height = 6.6 * 1.3 / 72 / fig.get_figheight()        # points → figure fraction
    fig.tight_layout(rect=(0, line_height * (len(lines) + 1.5), 1, 1))
    fig._softae_footer = "\n".join(lines)
    path = Path(path)
    with open_binary(path.parent, path.name) as fh:
        fig.savefig(fh, format="png", facecolor="white", dpi=DPI)
    return path
