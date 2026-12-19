"""Per-axis composition with its source (spec §2.2, hazards H6, H7).

A pinned axis (``low == high``) is never searched, so it is absent from
``parameters_json``; it lives only in the *cast* run's ``provenance.json``. Resolution
therefore reads, per axis and in order: the DOE row's params, the adoption record's
params, then the pinned axes of the run that cast *this* well. Never the union of an
adoption's sources: a hand well and a rig well of one read can have different pins.

A ``null`` in params stays ``NA`` and falls through to the next source; it is never 0.
"""

from __future__ import annotations

from typing import Any

from softae.core.run_summary import THICKNESS_KEYS
from softae.reports.contract import NA

COMPOSITION_PREFIXES = ("ratio_", "driedfrac_", "conc_")
UNRESOLVED = "unresolved"
EO_LI = "ratio_Ethylene_oxide_Lithium_chloride"
PAA = "driedfrac_Acrylic_acid"

#: Short names for tick labels; anything else is abbreviated by initials.
SHORT_NAMES = {"Ethylene oxide": "EO", "Lithium chloride": "Li", "Acrylic acid": "PAA"}


def is_composition_key(key: str) -> bool:
    return key.startswith(COMPOSITION_PREFIXES)


def pinned_values(axes: list[dict] | None) -> dict[str, float]:
    """``axis name → value`` for every pinned axis of a run's spec."""
    out = {}
    for a in axes or []:
        try:
            if float(a["high"]) <= float(a["low"]):
                out[a["name"]] = float(a["low"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def resolve(doe_params: dict | None, adoption_params: dict | None,
            pinned: dict[str, float]) -> dict[str, tuple[Any, str]]:
    """``axis → (value or NA, source)`` over every composition key any source names."""
    layers = (("doe", doe_params or {}), ("adoption", adoption_params or {}),
              ("pinned", pinned))
    keys = [k for _, layer in layers for k in layer if is_composition_key(k)]
    out: dict[str, tuple[Any, str]] = {}
    for key in dict.fromkeys(keys):
        found = next(((v, name) for name, layer in layers
                      if (v := _number(layer.get(key))) is not None), None)
        out[key] = found if found is not None else (NA, UNRESOLVED)
    return out


def thickness_target(params: dict | None) -> Any:
    """The target thickness under either key a source writes it as (Q7 alias)."""
    for key in THICKNESS_KEYS:
        value = _number((params or {}).get(key))
        if value is not None:
            return value
    return NA


def material_class(comp: dict[str, Any]) -> str:
    """Ruling R2: the named standards, else ``unclassified``."""
    eo, paa = _number(comp.get(EO_LI)), _number(comp.get(PAA))
    others = [k for k, v in comp.items() if k not in (EO_LI, PAA) and _number(v)]
    if others:
        return "unclassified"
    if eo == 18.0 and (paa is None or paa == 0.0):
        return "std_peo_licl_18"
    if eo is None and paa == 1.0:
        return "ref_paa_salt_free"
    return "unclassified"


def short_name(name: str) -> str:
    return SHORT_NAMES.get(name) or "".join(w[0].upper() for w in name.split() if w)


def ratio_names(key: str, axis: dict | None) -> tuple[str, str] | None:
    """``(a, b)`` chemical names of a molar-ratio axis, when the axis or key says."""
    if axis is not None and axis.get("kind") == "molar_ratio":
        return str(axis.get("a")), str(axis.get("b"))
    if key == EO_LI:
        return "Ethylene oxide", "Lithium chloride"
    return None


def axis_kind(key: str, axis: dict | None) -> str:
    if axis is not None and axis.get("kind"):
        return str(axis["kind"])
    for prefix, kind in (("ratio_", "molar_ratio"), ("driedfrac_", "dried_fraction"),
                         ("conc_", "concentration")):
        if key.startswith(prefix):
            return kind
    return "unknown"
