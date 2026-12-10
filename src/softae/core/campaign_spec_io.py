"""Load a :class:`CampaignSpec` from TOML (P6.1).

The spec has been Python-only, which meant a headless run had no way to say what
it was running. This reads one from a file — and, importantly, **refuses what it
cannot represent faithfully** rather than loading a partial spec that looks
complete.

That refusal is the whole design. A spec carries live Python objects
(``formulation`` is a rich object), and a loader that quietly dropped them would
hand back a spec that runs a *different experiment* from the one the file
describes — the same failure the resume path refuses by fingerprint. An unknown
key is an error for the same reason: a typo'd field name would otherwise
silently take its default.

**Refusing is not free, though, and four fields were being refused wrongly.**
Since a campaign runs in a detached child started *from a file*, a field a file
cannot carry is a field that cannot be run at all — and ``general_formulation``,
``prior_mean`` and ``seed_observations`` are exactly what the Live BO tab's
composition mode and its Prior-informed group box set. Each of those turned out
to be representable once asked the right question (declared axes rather than a
callable; a registry *name* rather than a function object; primitives already),
so they now cross the boundary through :mod:`softae.core.campaign_spec_fields`.

``run_plan`` was the fourth and the costliest, because the refusal was
load-bearing in a way nothing said out loud: a file could not describe an
anneal or an equilibrate phase, so **every TOML campaign ran pointwise
formulate→measure**. It crosses through
:mod:`softae.core.campaign_spec_run_plan`.

``piezo`` was the fifth and the last, in the same shape: the plan is wired
end-to-end in Python and built from config by the HT tab, so a file was the only
surface that could not ask for it — and **no file-driven campaign ever actuated
the piezo**. It crosses through :mod:`softae.core.campaign_spec_fields` beside
``general_formulation``. Everything genuinely unrepresentable still raises.

Example::

    name = "peo_licl_scan"
    channels = [21, 22, 23, 24]
    pcb_name = "SoftAE_EIS_4Stripe"
    budget = 40
    optimizer = "bayesian"
    two_phase = true

    [parameter_space.vol_p0]
    type = "float"
    low  = 5.0
    high = 30.0

    [measurement]
    modality = "eis"
    preset   = "Quick"
    enabled  = true

    [measurement.overrides]
    npts = 41

The deprecated top-level ``eis_preset`` / ``eis_overrides`` / ``measure_eis``
keys still load (T2.4) and are folded into the same block. Supplying both
spellings with *different* values is an error, not a precedence question.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import structlog

from softae.core.campaign_spec_fields import OBJECT_FIELDS, UNREPRESENTABLE
from softae.core.pinned_recipe import (
    PinnedRecipeError,
    check_pinning,
    is_pinned_recipe,
    searched_axes,
)

logger = structlog.get_logger(__name__)


class SpecLoadError(Exception):
    """The file does not describe a runnable campaign."""


#: Fields that cannot round-trip through a file **at all**. Naming them
#: explicitly (rather than skipping unknown types) means a file that sets one
#: gets a clear error instead of a spec that silently differs from what it says.
#:
#: Contrast :data:`~softae.core.campaign_spec_fields.OBJECT_FIELDS`, which are
#: *conditionally* representable: those load, and are reported field-by-field by
#: :func:`spec_toml_completeness` when a particular value cannot be written.
#:
#: ``run_plan`` sat here until its codec existed, and the consequence was
#: structural rather than cosmetic: **no file-driven campaign could carry a run
#: plan, so every TOML campaign ran pointwise formulate→measure with no anneal
#: phase at all.** It is an ``OBJECT_FIELDS`` entry now
#: (:mod:`softae.core.campaign_spec_run_plan`). ``piezo`` left for the same
#: reason and with the same shape of consequence — a plan wired end-to-end in
#: Python that no file could ask for, so **no file-driven campaign ever actuated
#: the piezo** — and is an ``OBJECT_FIELDS`` entry now too
#: (:mod:`softae.core.campaign_spec_fields`).
_UNSUPPORTED = {
    "formulation": "a FormulationContext object",
}

#: Top-level array naming fields the file sets to **nothing**.
#:
#: TOML has no null, and absence already means "take the default" — which for
#: ``rh_stability_pct`` is the *opposite* of what ``None`` means (``None``
#: switches the RH gate off; the default switches it back on) and for ``seed``
#: turns an unseeded campaign into a seeded one. Dropping a ``None`` on the way
#: out was therefore a gate silently re-enabling itself across a round trip, so
#: an explicit nothing is written down rather than omitted.
_EXPLICIT_NONE_KEY = "explicit_none"

#: Fields the dataclass declares as tuples; TOML gives lists.
_TUPLE_FIELDS = {
    "channels", "vol_params", "pump_ids", "deadvols", "start_flush_uL",
}

#: DEPRECATED spellings of the ``[measurement]`` table (T2.4). Still accepted on
#: read — a file written before the block existed must keep loading — but never
#: *written*, since they are derivable from the canonical block and emitting
#: both would make every round-trip re-raise the deprecation warning.
_LEGACY_MEASUREMENT_FIELDS = ("eis_preset", "eis_overrides", "measure_eis")


def load_campaign_spec(path: "str | Path") -> Any:
    """Read a :class:`CampaignSpec` from a TOML file."""

    p = Path(path)
    if not p.exists():
        raise SpecLoadError(f"No such campaign file: {p}")

    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        import tomli as tomllib  # type: ignore

    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except Exception as exc:
        raise SpecLoadError(f"Could not parse {p}: {exc}") from exc

    return spec_from_dict(data, source=str(p))


def spec_from_dict(data: dict[str, Any], *, source: str = "<dict>") -> Any:
    """Build a spec from an already-parsed mapping."""
    from softae.core.autonomous_wiring import CampaignSpec

    if not isinstance(data, dict):
        raise SpecLoadError(f"{source}: expected a table at the top level")

    known = {f.name for f in dataclass_fields(CampaignSpec)}
    supplied = dict(data)
    nulls = _pop_explicit_none(supplied, known, source)

    for key, what in _UNSUPPORTED.items():
        if key in supplied:
            raise SpecLoadError(
                f"{source}: '{key}' cannot be set from a file — it is {what}. "
                f"Build the spec in Python, or omit it and accept the default; "
                f"loading it partially would run a different experiment from the "
                f"one this file describes."
            )

    unknown = sorted(set(supplied) - known)
    if unknown:
        raise SpecLoadError(
            f"{source}: unknown field(s) {unknown}. A misspelled field would "
            f"silently take its default, so this is refused rather than ignored. "
            f"Valid fields: {sorted(known)}"
        )

    if "name" not in supplied:
        raise SpecLoadError(f"{source}: 'name' is required")
    if not supplied.get("parameter_space"):
        raise SpecLoadError(
            f"{source}: 'parameter_space' is required — a campaign with nothing "
            f"to search has nothing to optimize."
        )

    for key in _TUPLE_FIELDS:
        if key in supplied and isinstance(supplied[key], list):
            supplied[key] = tuple(supplied[key])

    # Named condition sets (T11.28b) resolve BEFORE the loop below, and that
    # ordering is the whole cost of the operator's top-level placement ruling:
    # the loop decodes each field as `codec.decode(supplied[key])` -- one
    # argument -- so the `run_plan` codec never sees a sibling top-level key.
    # A reference is therefore rewritten into the inline table it stands for
    # here, where both keys are visible, and `decode_run_plan` below goes on
    # seeing nothing but tables.
    _resolve_condition_sets(supplied, source)

    # Live objects rebuilt from what the file *names* (S5.K). A decode that
    # cannot mean what the file says raises here rather than substituting a
    # default, for the reason the unknown-key check exists one block above.
    for key, codec in OBJECT_FIELDS.items():
        if key in supplied:
            try:
                supplied[key] = codec.decode(supplied[key])
            except (TypeError, ValueError) as exc:
                raise SpecLoadError(f"{source}: '{key}': {exc}") from exc

    # `[measurement]` (T2.4). The legacy `eis_*` keys keep working alongside it;
    # the conflict rule lives in CampaignSpec.__post_init__ and surfaces here as
    # the ValueError branch below, so both spellings disagreeing is a spec error
    # rather than a silently-preferred one.
    if "measurement" in supplied:
        from softae.core.measurement_spec import MeasurementSpec

        try:
            supplied["measurement"] = MeasurementSpec.from_dict(
                supplied["measurement"])
        except (TypeError, ValueError) as exc:
            raise SpecLoadError(f"{source}: [measurement]: {exc}") from exc

    # Applied last: a name in `explicit_none` means the field is set to nothing,
    # so it must not then be handed to a decoder or a tuple coercion.
    for key in nulls:
        supplied[key] = None

    try:
        spec = CampaignSpec(**supplied)
    except TypeError as exc:
        raise SpecLoadError(f"{source}: {exc}") from exc
    except ValueError as exc:
        raise SpecLoadError(f"{source}: {exc}") from exc

    _validate_parameter_space(spec.parameter_space, source)
    # A decoder never guesses: an axis the file declares *searched* but never
    # lists in `parameter_space` is not refused anywhere downstream — it casts
    # every trial at the axis's lower bound on a warning, a fixed recipe wearing
    # a search's clothes. The GUI editor refuses that shape through
    # `validate_axes`; until this call, no file-loaded campaign ever reached a
    # check at all.
    try:
        check_pinning(spec)
        check_thickness_binding(spec)
    except (PinnedRecipeError, ThicknessBindingError) as exc:
        raise SpecLoadError(f"{source}: {exc}") from exc
    _check_cure_limits(spec, source)
    # `campaign=` rather than `name=`: the key states what kind of identifier it
    # is, matching every other campaign log line in the codebase (T1.7).
    # `recipe_pinned` / `n_searched_axes` so a DataStore reader can tell a
    # deliberate replay from a search after the fact.
    logger.info(
        "campaign_spec_loaded", source=source, campaign=spec.name,
        n_params=len(spec.parameter_space), budget=spec.budget,
        modality=spec.measurement.modality,
        recipe_pinned=is_pinned_recipe(spec),
        n_searched_axes=len(searched_axes(spec)),
    )
    return spec


class ThicknessBindingError(ValueError):
    """A per-trial thickness that binds to nothing, or a searched scale with none.

    A :class:`ValueError` for the reason :class:`PinnedRecipeError` is one: the
    loaders that funnel ``ValueError`` into their own error type keep working.
    """


#: The parameter types a searched thickness may take (spec row 5). ``int`` is
#: refused rather than admitted: µm levels are not counts, and a grid would
#: round them.
_THICKNESS_PARAM_TYPES = ("categorical", "float")


def check_thickness_binding(spec: Any) -> None:
    """Raise unless the reserved thickness parameter and the scale agree.

    ``check_pinning``'s sibling (``per_well_thickness_spec.md`` rows 7 and 9).
    ``check_pinning`` refuses a searched axis the optimizer is never asked about;
    this refuses the converse, a parameter that binds to nothing — which nothing
    else catches, because ``build_targets`` reads only the axis names and every
    other key in a suggestion is ignored. Five shapes, each refused:

    * the scale is declared searched (``thickness_basis`` alone) but
      ``parameter_space`` has no ``thickness_um`` — every trial would raise;
    * a ``thickness_um`` parameter on a spec with no composition solve, or with
      the ternary preset — nothing would read it;
    * a ``thickness_um`` parameter beside a fixed scale key — the fixed scale
      would be cast and the DOE would record a thickness no well received;
    * a ``thickness_um`` parameter that is not a positive float range or a list
      of positive levels;
    * ``optimizer = "bayesian"`` with a thickness parameter: σ is normalised by
      thickness, so the model would be handed a nuisance input bounded by the
      overflow limit. Grid and random are allowed.
    """
    from softae.core.autonomous_wiring import THICKNESS_PARAM

    space = getattr(spec, "parameter_space", None) or {}
    gf = getattr(spec, "general_formulation", None)
    searched = bool(getattr(gf, "scale_searched", False))
    if THICKNESS_PARAM not in space:
        if searched:
            raise ThicknessBindingError(
                f"[general_formulation] declares 'thickness_basis' with no scale key, "
                f"which means the thickness is searched per well — but "
                f"parameter_space has no '{THICKNESS_PARAM}', so no trial carries one. "
                f"Add [parameter_space.{THICKNESS_PARAM}], or fix the scale with "
                f"'thickness_um' / 'target_deposition_uL'.")
        return

    if gf is None:
        what = ("the ternary [formulation] preset fixes its own scale"
                if getattr(spec, "formulation", None) is not None
                else "this spec has no composition solve (its parameters are raw "
                     "pump volumes), so there is no dried fraction to scale")
        raise ThicknessBindingError(
            f"parameter '{THICKNESS_PARAM}' binds to nothing: {what}. A per-well "
            f"thickness needs [general_formulation] with 'thickness_basis' and no "
            f"scale key.")
    if not searched:
        raise ThicknessBindingError(
            f"parameter '{THICKNESS_PARAM}' sits beside a fixed scale "
            f"('thickness_um' or 'target_deposition_uL' in [general_formulation]), "
            f"so every well would be cast at the fixed scale while the DOE records "
            f"the searched value. Remove the scale key and keep 'thickness_basis' "
            f"to search the thickness, or drop the parameter.")
    _check_thickness_levels(space[THICKNESS_PARAM])
    if str(getattr(spec, "optimizer", "")).lower() == "bayesian":
        raise ThicknessBindingError(
            f"optimizer = \"bayesian\" with a '{THICKNESS_PARAM}' parameter is "
            f"refused: σ is normalised by thickness, so the model would be given a "
            f"nuisance input whose upper bound is the overflow limit. Use \"grid\" "
            f"or \"random\", or fix the thickness.")


def _check_thickness_levels(param: Any) -> None:
    """A searched thickness is a positive float range or positive levels."""
    from softae.core.autonomous_wiring import THICKNESS_PARAM

    ptype = param.get("type") if isinstance(param, dict) else None
    if ptype not in _THICKNESS_PARAM_TYPES:
        raise ThicknessBindingError(
            f"parameter '{THICKNESS_PARAM}' must be of type "
            f"{' or '.join(_THICKNESS_PARAM_TYPES)}, got {ptype!r}")
    levels = (param.get("choices") or []) if ptype == "categorical" else [
        param.get("low"), param.get("high")]
    try:
        ok = bool(levels) and all(float(v) > 0.0 for v in levels)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ThicknessBindingError(
            f"parameter '{THICKNESS_PARAM}' must name positive thicknesses in µm, "
            f"got {levels!r}")


def _check_cure_limits(spec: Any, source: str) -> None:
    """Refuse a ``cure_temp_C`` the heater would refuse — now, not after the cast.

    The driver checks a setpoint only when it writes one, which for an anneal is
    after the board has been cast. Here rather than in the run-plan codec so
    ``decode_run_plan`` stays free of config; and it acts only on a phase that
    sets ``cure_temp_C`` (the limits are not even read otherwise), so no spec
    without that override is affected. The limits are config reads, never an
    instrument (:func:`~softae.core.anneal_override.cure_setpoint_limits`).
    """
    from softae.core.anneal_override import cure_limit_problems

    problems = cure_limit_problems(getattr(spec, "run_plan", None))
    if problems:
        raise SpecLoadError(f"{source}: " + "; ".join(problems))


def _pop_explicit_none(
    supplied: dict[str, Any], known: set[str], source: str
) -> tuple[str, ...]:
    """Take :data:`_EXPLICIT_NONE_KEY` off *supplied* and validate it.

    Popped before the unknown-field check, since it is a directive about fields
    rather than a field itself. A name that is both listed here and given a value
    is refused rather than resolved by precedence: the file says two things about
    one field, and picking either would be a guess.
    """
    raw = supplied.pop(_EXPLICIT_NONE_KEY, None)
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
        raise SpecLoadError(
            f"{source}: '{_EXPLICIT_NONE_KEY}' must be an array of field names")
    unknown = sorted(set(raw) - known)
    if unknown:
        raise SpecLoadError(
            f"{source}: '{_EXPLICIT_NONE_KEY}' names unknown field(s) {unknown}")
    both = sorted(set(raw) & set(supplied))
    if both:
        raise SpecLoadError(
            f"{source}: {both} are given a value *and* listed in "
            f"'{_EXPLICIT_NONE_KEY}' — the file says two things about the same "
            f"field, and neither can be preferred silently")
    return tuple(raw)


def _resolve_condition_sets(supplied: dict[str, Any], source: str) -> None:
    """Rewrite each ``conditions = "<name>"`` reference into that set's table.

    In place, on *supplied*, before :data:`OBJECT_FIELDS` decodes ``run_plan``.

    **Omission is untouched by all of this**, which is the property the design
    was chosen for: a phase acquires conditions only by *naming* a set, so a file
    with no ``[condition_sets]`` table and a phase with no ``conditions`` key
    reach this function and leave it byte-identical. Absence keeps its single
    meaning -- *do not drive that axis* -- rather than acquiring a second one.

    A declared set nothing references is **warned about, not refused**: keeping
    one around while A/B-ing which set a phase points at is a real workflow, and
    an unused set emits no steps and runs no experiment. But it is not ignored
    either -- an unused set is usually one half of a typo -- so the two counts
    are logged **even when they agree**, because "declared and never used" must
    not be spelled the same way as "everything is wired"
    (``SUBAGENT_RULES.md`` section 3.1(a)).
    """
    from softae.core.campaign_spec_run_plan import (
        decode_condition_sets,
        resolve_condition_references,
    )

    raw_sets = supplied.get("condition_sets")
    if raw_sets is None and "run_plan" not in supplied:
        return

    try:
        sets = decode_condition_sets(raw_sets) if raw_sets is not None else {}
    except (TypeError, ValueError) as exc:
        raise SpecLoadError(f"{source}: 'condition_sets': {exc}") from exc

    if "run_plan" not in supplied:
        referenced: frozenset[str] = frozenset()
    else:
        try:
            supplied["run_plan"], referenced = resolve_condition_references(
                supplied["run_plan"], sets)
        except (TypeError, ValueError) as exc:
            raise SpecLoadError(f"{source}: 'run_plan': {exc}") from exc

    if not sets:
        return
    unreferenced = sorted(set(sets) - referenced)
    logger.info(
        "condition_sets_resolved", source=source, n_declared=len(sets),
        n_referenced=len(referenced), unreferenced=unreferenced,
    )
    if unreferenced:
        logger.warning(
            "condition_sets_unreferenced", source=source,
            unreferenced=unreferenced,
        )


def _validate_parameter_space(space: dict[str, Any], source: str) -> None:
    """Fail here rather than inside the optimizer, where the error is opaque."""
    for pname, p in (space or {}).items():
        if not isinstance(p, dict) or "type" not in p:
            raise SpecLoadError(
                f"{source}: parameter '{pname}' needs a 'type' "
                f"('float', 'int', or 'categorical')")
        ptype = p["type"]
        if ptype in ("float", "int"):
            if "low" not in p or "high" not in p:
                raise SpecLoadError(
                    f"{source}: numeric parameter '{pname}' needs 'low' and 'high'")
            if float(p["low"]) >= float(p["high"]):
                raise SpecLoadError(
                    f"{source}: parameter '{pname}' has low >= high")
        elif ptype == "categorical":
            if not p.get("choices"):
                raise SpecLoadError(
                    f"{source}: categorical parameter '{pname}' needs 'choices'")
        else:
            raise SpecLoadError(
                f"{source}: parameter '{pname}' has unknown type '{ptype}'")


def spec_to_dict(spec: Any) -> dict[str, Any]:
    """Serialize the file-representable subset of a spec.

    Round-trips through :func:`spec_from_dict`. Fields that cannot be
    represented are **omitted**, so a written file is honest about being the
    representable part rather than pretending to be the whole spec.

    Measurement settings are written **only** as the ``[measurement]`` block
    (T2.4). The deprecated ``eis_*`` mirrors are skipped rather than written
    alongside it: they carry no information the block does not, and a file
    holding both would deprecation-warn on every reload of something this
    function itself produced.

    An **explicit** ``None`` on a field whose default is not ``None`` is written
    to :data:`_EXPLICIT_NONE_KEY` rather than dropped. Dropping it (which this
    used to do, by testing for ``None`` *before* comparing against the default)
    meant ``seed = None`` reloaded as ``42`` and a deliberately disabled RH gate
    reloaded enabled — a gate silently re-enabling itself across a round trip.
    """
    from softae.core.autonomous_wiring import CampaignSpec

    out: dict[str, Any] = {}
    nulls: list[str] = []
    defaults = _default_spec()
    for f in dataclass_fields(CampaignSpec):
        if f.name in _UNSUPPORTED or f.name in _LEGACY_MEASUREMENT_FIELDS:
            continue
        value = getattr(spec, f.name)
        if f.name in ("name", "parameter_space"):
            out[f.name] = _writable(value)      # always written
            continue
        if _is_default(value, getattr(defaults, f.name, object())):
            continue      # keep written files to what was actually chosen
        if value is None:
            nulls.append(f.name)                # and the default is not None
            continue
        encoded = _encode(f.name, value)
        if encoded is not UNREPRESENTABLE:
            out[f.name] = encoded
    if nulls:
        out[_EXPLICIT_NONE_KEY] = sorted(nulls)
    return out


# ── Is the written part the whole spec? ──────────────────────────────────────
#
# `spec_to_dict` is honest about being *a* part of the spec, and the loader is
# loud about what it refuses — but the two are asymmetric, and dangerously so:
# *reading* a file that sets `run_plan` raises by explicit design
# (`_UNSUPPORTED`), while *writing* a spec that has one omits it in silence. A
# caller that writes a file and then hands back the command to run it would hand
# back a command that runs a **different experiment** and raises nothing.
#
# The asymmetry survives `general_formulation` becoming representable, and is if
# anything sharper for it: a composition context is now written *when it declares
# its axes* and omitted when it carries only a callable — so "did the write keep
# it?" is a per-value question, not a per-field one, and only this check answers
# it. A spec whose axes went unwritten reloads with neither `general_formulation`
# nor `vol_params`, and `resolved_vol_params()` reads its axes as raw µL volumes.
#
# So a file may only stand in for a spec once something has *proved* it carries
# the whole thing. That proof is here, next to the writer it checks, rather than
# in each caller.


@dataclass(frozen=True)
class SpecCompleteness:
    """Whether a TOML file could stand in for a spec, and what it would drop."""

    complete: bool
    #: Fields this spec sets that a written file would not carry.
    missing: tuple[str, ...] = ()
    #: One operator-facing sentence per defect, naming the field and the reason.
    reasons: tuple[str, ...] = ()

    def explain(self) -> str:
        """The reasons as prose, or a statement that there are none."""
        if self.complete:
            return "Every setting this campaign uses can be written to a spec file."
        return "\n".join(f"  - {r}" for r in self.reasons)


def _default_spec() -> Any:
    """A spec holding nothing but the shipped defaults, to compare against."""
    from softae.core.autonomous_wiring import CampaignSpec

    return CampaignSpec(name="_", parameter_space={"_": {"type": "float",
                                                         "low": 0, "high": 1}})


def _writable(value: Any) -> Any:
    """*value* in the shape :func:`spec_to_dict` would write it.

    Normalising here rather than at each comparison is what makes "was it
    written?" and "is it non-default?" answers to the same question; comparing a
    tuple against the list the writer emits would report every tuple field as a
    silent loss.
    """
    from softae.core.measurement_spec import MeasurementSpec

    if isinstance(value, MeasurementSpec):
        return value.as_dict()
    if isinstance(value, tuple):
        return list(value)
    return value


def _encode(name: str, value: Any) -> Any:
    """*value* as the file carries it, or :data:`UNREPRESENTABLE`."""
    codec = OBJECT_FIELDS.get(name)
    return codec.encode(value) if codec is not None else _writable(value)


def _is_default(value: Any, default: Any) -> bool:
    """Whether the spec left this field alone. An unanswerable compare is *not*."""
    try:
        return bool(_writable(value) == _writable(default))
    except Exception:
        return False      # an answer we cannot get is not "unchanged"


def _chosen_fields(spec: Any) -> tuple[str, ...]:
    """Fields set to something other than the shipped default.

    ``name`` and ``parameter_space`` are excluded because the writer emits them
    unconditionally — there is nothing to prove about a field that is always
    written.
    """
    from softae.core.autonomous_wiring import CampaignSpec

    defaults = _default_spec()
    return tuple(
        f.name for f in dataclass_fields(CampaignSpec)
        if f.name not in _LEGACY_MEASUREMENT_FIELDS
        and f.name not in ("name", "parameter_space")
        and not _is_default(getattr(spec, f.name),
                            getattr(defaults, f.name, object()))
    )


def _written_fields(written: dict[str, Any]) -> set[str]:
    """Which spec fields *written* actually carries.

    A field set to an explicit nothing is carried by name inside
    :data:`_EXPLICIT_NONE_KEY` rather than as a key of its own, so reading the
    top-level keys alone would report every deliberate ``None`` as a silent loss
    — the very thing that key exists to stop being one.
    """
    names = set(written) - {_EXPLICIT_NONE_KEY}
    return names | set(written.get(_EXPLICIT_NONE_KEY, ()))


def _why_missing(spec: Any, name: str) -> str:
    """One sentence naming why a chosen field would not survive a write."""
    if name in _UNSUPPORTED:
        return (f"{name} is {_UNSUPPORTED[name]} and cannot be written to a "
                f"file at all")
    if name in OBJECT_FIELDS:
        return f"{name} is {OBJECT_FIELDS[name].why_not}"
    return f"{name} would not be written"


def spec_toml_completeness(spec: Any) -> SpecCompleteness:
    """Whether ``spec_to_dict(spec)`` is the *whole* spec rather than part of it.

    Three questions, and a file has to pass all three before anything may offer
    it as a stand-in for what is on screen:

    1. **Coverage** — is every field this spec chose actually written? This is
       what catches a value none of the codecs can name: a ``general_formulation``
       carrying a ``build_targets`` callable instead of declared axes, a
       ``prior_mean`` that is not a built-in, a ``run_plan``.
    2. **Encodability** — is the written part valid TOML? Nothing else checks
       this, so an unencodable value would surface as a traceback at write time.
    3. **Round trip** — does reloading the file write the same file back? That
       is the end-to-end statement, and the only one that survives a future
       change to either half.

    Never raises: every failure is a reason, because the caller is usually on a
    path where something has already gone wrong.
    """
    written = spec_to_dict(spec)
    carried = _written_fields(written)
    missing = tuple(f for f in _chosen_fields(spec) if f not in carried)
    reasons = [_why_missing(spec, f) for f in missing]

    text: str | None = None
    try:
        import tomli_w

        text = tomli_w.dumps(written)
    except Exception as exc:
        reasons.append(f"the representable part is not valid TOML: {exc}")

    if text is not None:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
            import tomli as tomllib  # type: ignore
        try:
            if spec_to_dict(spec_from_dict(tomllib.loads(text))) != written:
                reasons.append("the file does not reload to what was written")
        except Exception as exc:
            reasons.append(f"the file would not reload: {exc}")

    return SpecCompleteness(complete=not reasons, missing=missing,
                            reasons=tuple(reasons))


def write_campaign_spec_toml(spec: Any, path: "str | Path") -> Path:
    """Write the representable part of *spec* to *path*.

    **Not a substitute for :func:`spec_toml_completeness`.** This writes what
    can be written; only the check knows whether that is everything. Callers
    that offer the file as a way to re-run the campaign must ask first.
    """
    import tomli_w

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        tomli_w.dump(spec_to_dict(spec), fh)
    logger.info("campaign_spec_written", path=str(p), campaign=spec.name)
    return p
