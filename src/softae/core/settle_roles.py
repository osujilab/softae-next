"""Settle roles: which wells of a read gate, which are references, which are spectated.

Operator ruling 2026-12-17 (``reread_joint_read_spec.md`` sec. 11): a well's settle
role is a declared per-run choice. ONE resolver serves the plan page and the run, so
the two cannot disagree. With no roles section the defaults are exactly the roles a
read had before the ruling. A well the roles section does not list is

- ``reference`` if the hand sheet gives it ``role = "reference"``;
- ``spectated`` if it is a re-read (``reread_of`` non-empty);
- ``gating`` otherwise.

A listing overrides the default, with one exception: a hand well whose own
``role = "reference"`` must agree with the section (the sheet would otherwise say
two things about one well). The engine takes the sets as they are
(``WellPolicy.reference_channels`` / ``spectated_channels``, ``SpectatePlan``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

GATING, REFERENCE, SPECTATED = "gating", "reference", "spectated"
GROUPS = (GATING, REFERENCE, SPECTATED)


class RolesRefused(ValueError):
    """The roles cannot be resolved; the message names every offending well.

    ``run_adoption`` turns it into ``AdoptionRefused``; the plan page into a refusal.
    """


@dataclass(frozen=True)
class ResolvedRoles:
    """Each well of the read in exactly one group."""

    gating: frozenset[int]
    reference: frozenset[int]
    spectated: frozenset[int]
    #: The wells the roles section named (the rest took their default).
    listed: frozenset[int] = frozenset()
    #: ``True`` when a roles section was given at all, even an empty one.
    declared: bool = False
    allow_no_gating: bool = False

    def as_record(self) -> dict[str, Any]:
        """``adoption.json["settle_roles"]`` (written only when :attr:`declared`)."""
        return {GATING: sorted(self.gating), REFERENCE: sorted(self.reference),
                SPECTATED: sorted(self.spectated), "listed": sorted(self.listed),
                "allow_no_gating": self.allow_no_gating}

    def describe(self) -> str:
        """One line for the plan page: ``gating 3-5; reference 6; spectated 1-2; ...``."""
        record = self.as_record()
        if not self.declared:
            record.pop("listed")
        return describe_record(record)


def describe_record(record: Mapping[str, Any]) -> str:
    """The :meth:`ResolvedRoles.describe` line, from an ``as_record()`` dict.

    A record without ``listed`` is the no-section default.
    """
    from softae.core.run_summary_render import well_ranges

    parts = [f"{group} {well_ranges(record.get(group) or []) or 'none'}" for group in GROUPS]
    if "listed" not in record:
        parts.append("no roles section, all by default")
    elif record["listed"]:
        parts.append(f"listed in the roles section: {well_ranges(record['listed'])}")
    else:
        parts.append("the roles section lists no well, all by default")
    if not record.get(GATING) and record.get("allow_no_gating"):
        parts.append("no well gates (allowed): the settle holds to max_hold_s and "
                     "reports not_evaluable")
    return "; ".join(parts)


def _electrodes(group: str, values: Any) -> set[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise RolesRefused(f"roles.{group} must be a list of electrodes, not {values!r}")
    bad = [v for v in values if isinstance(v, bool) or not isinstance(v, int) or v < 0]
    if bad:
        raise RolesRefused(f"roles.{group}: {', '.join(map(repr, bad))} is not an "
                           f"electrode number")
    return {int(v) for v in values}


def _listing(declared: Mapping[str, Sequence[int]]) -> dict[str, set[int]]:
    unknown = sorted(set(declared) - set(GROUPS))
    if unknown:
        raise RolesRefused(f"roles section: unknown key(s) {unknown}; the groups are "
                           f"{', '.join(GROUPS)}")
    return {group: _electrodes(group, declared.get(group, ())) for group in GROUPS}


def _listing_problems(listing: dict[str, set[int]], read: set[int],
                      hand_references: frozenset[int]) -> list[str]:
    problems = []
    groups_of: dict[int, list[str]] = {}
    for group in GROUPS:
        for ch in listing[group]:
            groups_of.setdefault(ch, []).append(group)
    twice = sorted(ch for ch, groups in groups_of.items() if len(groups) > 1)
    if twice:
        problems.append("well(s) listed in more than one roles group: " + ", ".join(
            f"{ch} ({', '.join(groups_of[ch])})" for ch in twice))
    outside = sorted(set(groups_of) - read)
    if outside:
        problems.append(f"the roles section lists well(s) {outside} that are not part of "
                        f"this read")
    for group in (GATING, SPECTATED):
        clash = sorted(listing[group] & hand_references)
        if clash:
            problems.append(f'well(s) {clash} have role = "reference" on the hand sheet but '
                            f"the roles section lists them under {group}; the two must agree")
    return problems


def resolve_roles(wells: Iterable[Any], declared: Mapping[str, Sequence[int]] | None, *,
                  hand_references: Iterable[int] = (),
                  allow_no_gating: bool = False) -> ResolvedRoles:
    """Resolve every well of the read to one settle role.

    *wells*: the plan's wells, every source (``.channel``, ``.reread_of``).
    *declared*: the sheet's roles section, keys ``gating`` / ``reference`` /
    ``spectated``, each a list of electrodes and each optional; ``None`` = no section.
    *hand_references*: the hand sheet's ``role = "reference"`` wells (what
    ``run_adoption`` receives as ``settle_exclude``).
    *allow_no_gating*: the section's explicit opt-in to a read no well gates.

    Raises :class:`RolesRefused` naming every offending well. Without a section a
    read no well gates is not refused (it was not before the ruling).
    """
    wells = list(wells)
    read = {int(w.channel) for w in wells}
    refs = frozenset(int(ch) for ch in hand_references)
    listing = {group: set() for group in GROUPS} if declared is None else _listing(declared)
    problems = _listing_problems(listing, read, refs)
    listed = set().union(*listing.values())
    reread = {int(w.channel) for w in wells if getattr(w, "reread_of", ())}
    both = sorted((refs & reread) - listed)
    if both:            # the text run_adoption gave before the ruling
        problems.append(f"well(s) {both} are both reference and re-read; a well has one "
                        "settle role")
    if problems:
        raise RolesRefused("; ".join(problems))
    reference = frozenset(listing[REFERENCE] | (refs - listed))
    spectated = frozenset(listing[SPECTATED] | (reread - listed - refs))
    gating = frozenset(read - reference - spectated)
    if declared is not None and not gating and not allow_no_gating:
        raise RolesRefused(
            f"no well gates the settle: wells {sorted(reference)} are references and "
            f"wells {sorted(spectated)} are spectated; list one under gating, or set "
            f"allow_no_gating to hold the settle to max_hold_s (not_evaluable)")
    return ResolvedRoles(gating=gating, reference=reference, spectated=spectated,
                         listed=frozenset(listed), declared=declared is not None,
                         allow_no_gating=bool(allow_no_gating))
