"""A hand-cast well's parameters, read from the catalog stocks it holds.

``docs/SubAgent docs/handcast_adopt_spec.md`` §4.3 (ruling Q3: a ratio with an absent
numerator or denominator is ``None``, never 0). Split from
:mod:`softae.core.handcast_sheet`, which resolves wells through the twin and calls
these for their parameters, their ``expect`` check and the page's column labels.
"""

from __future__ import annotations

from typing import Any, Mapping

#: ``expect`` ratios are checked at this relative tolerance (spec §4.2).
EXPECT_TOLERANCE_REL = 0.05
#: The one parameter key that is the sheet's own level rather than a composition.
TARGET_KEY = "target_thickness_um"
#: Short names for the page's composition columns; anything else shows its slug.
_ABBREV = {"Ethylene_oxide": "EO", "Lithium_chloride": "Li", "Acrylic_acid": "AA"}


def _slug(text: str) -> str:
    from softae.core.composition_axes import _slug as slug

    return slug(text)


def composition_params(per_stock_uL: Mapping[str, float], stocks: Mapping[str, Any],
                       chem: Any, keys: list[str], target_um: float,
                       space: set[str]) -> dict[str, Any]:
    """The spec's parameter values for one well, from the stocks it holds (§4.3).

    ``driedfrac_<c>`` is *c*'s share of the dried (non-carrier) component volume;
    ``ratio_<a>_<b>`` is Σv·c[a] / Σv·c[b] over the species concentrations. A ratio
    whose numerator or denominator is absent from the well is ``None`` (ruling Q3),
    never 0. Rounded to 4 significant figures.
    """
    from softae.core.deposition import carrier_component_keys
    from softae.core.formulation import elution_from_stock_volumes, species_concentration

    elution = elution_from_stock_volumes(dict(per_stock_uL), dict(stocks), chem)
    carriers = carrier_component_keys(dict(stocks))
    dried: dict[str, float] = {}
    for (stock, name), vol in elution.component_vol_uL.items():
        if (stock, name) not in carriers:
            dried[_slug(name)] = dried.get(_slug(name), 0.0) + float(vol)
    moles: dict[str, float] = {}
    for stock, vol in per_stock_uL.items():
        for sp, conc in species_concentration(stocks[stock], chem).items():
            moles[_slug(sp)] = moles.get(_slug(sp), 0.0) + float(vol) * conc
    total = sum(dried.values())
    table: dict[str, Any] = {TARGET_KEY: float(target_um)}
    for a in space:
        table[f"driedfrac_{a}"] = _sig4(dried.get(a, 0.0) / total) if total > 0 else None
        for b in space:
            if a != b:
                na, nb = moles.get(a, 0.0), moles.get(b, 0.0)
                table[f"ratio_{a}_{b}"] = _sig4(na / nb) if na > 0 and nb > 0 else None
    return {k: table[k] for k in keys}


def _sig4(value: float) -> float:
    return float(f"{value:.4g}")


def param_label(key: str) -> str:
    """A short column header: ``ratio_Ethylene_oxide_Lithium_chloride`` -> ``EO:Li``."""
    if key == TARGET_KEY:
        return "target"
    for prefix, joiner in (("ratio_", ":"), ("driedfrac_", "")):
        if key.startswith(prefix):
            rest = key[len(prefix):]
            for long, short in _ABBREV.items():
                rest = rest.replace(long, short)
            return (rest.replace("_", joiner) if prefix == "ratio_"
                    else f"{rest} frac")
    return key


def universe(stocks: Mapping[str, Any], chem: Any) -> set[str]:
    """Every dried component and species the sheet's stocks can contribute, as slugs."""
    from softae.core.deposition import carrier_component_keys
    from softae.core.formulation import species_concentration

    carriers = carrier_component_keys(dict(stocks))
    out = {_slug(c.chemical_name) for n, s in stocks.items() for c in s.components
           if (n, c.chemical_name) not in carriers}
    return out | {_slug(sp) for s in stocks.values() for sp in species_concentration(s, chem)}


def expect_refusals(sol: Any, known: set[str], stocks: Mapping[str, Any],
                     chem: Any, space: set[str]) -> list[str]:
    """A solution's ``expect`` ratios against what its parts actually give (scale-free)."""
    unknown = sorted(set(sol.expect) - known)
    if unknown:
        return [f"solution {sol.key}: expect key(s) {unknown} cannot be derived"]
    got = composition_params(sol.parts_uL, stocks, chem, list(sol.expect), 0.0, space)
    return [f"solution {sol.key}: {key} = {got.get(key)} vs expected {want:g} "
            f"(beyond {EXPECT_TOLERANCE_REL:.0%})"
            for key, want in sol.expect.items()
            if got.get(key) is None or abs(got[key] - want) > abs(want) * EXPECT_TOLERANCE_REL]
