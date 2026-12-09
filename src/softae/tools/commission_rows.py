"""What the store holds for a commissioning fixture, as ``status`` and ``derive`` read it.

Loading the tagged spectra back, naming the rows skipped as invalid, the R19 judgement
of the open blanks in use, the operator's electrode-mode declaration, and the
provenance pointers. Imports only :mod:`softae.tools.commission_common`, never the hub.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from softae.analysis.eis.calibration import ARTIFACT_NOMINAL_UNITS, COMMISSIONING_ROLES
from softae.core.channel_spec import format_channel_spec
from softae.tools.commission_common import _read_spectrum, logger

#: The rows ``derive`` considers for a fixture. One fragment, so the load and the
#: skipped-as-invalid report cannot select different populations. Roles are named from
#: ``COMMISSIONING_ROLES``, not as "everything except sample": that subtraction
#: admitted ``drift_repeat`` and ``reference_r_misplaced_lead``. Inlined rather than
#: bound because they are module constants, so every call site keeps its one parameter.
_FIXTURE_ROWS = (
    f"role IN ({', '.join(repr(r) for r in COMMISSIONING_ROLES)}) "
    "AND (fixture_id = ? OR fixture_id IS NULL)"
)


def _invalid_rows(store: Any, fixture_id: str) -> dict[str, list[int]]:
    """role → ids of this fixture's rows marked by ``invalidate``, oldest first."""
    out: dict[str, list[int]] = {}
    for mid, role in store._conn.execute(
            f"SELECT measurement_id, role FROM measurements WHERE {_FIXTURE_ROWS} "
            "AND invalid_reason IS NOT NULL ORDER BY measurement_id",
            (fixture_id,)):
        out.setdefault(str(role), []).append(int(mid))
    return out


def _print_invalid_lines(skipped: dict[str, list[int]]) -> None:
    for role, ids in sorted(skipped.items()):
        print(f"  {role}: {len(ids)} row(s) — "
              f"{', '.join(f'#{mid}' for mid in ids)}")


def _report_skipped_invalid(store: Any, fixture_id: str) -> None:
    """Name every row the load below leaves out, so an exclusion is never silent."""
    skipped = _invalid_rows(store, fixture_id)
    if not skipped:
        return
    print("Skipped as invalid (softae-commission invalidate --undo to restore):")
    _print_invalid_lines(skipped)
    logger.warning("commissioning_invalid_rows_skipped", fixture=fixture_id,
                   ids={role: ids for role, ids in sorted(skipped.items())})


def _open_re_in_use(
    store: Any, fixture_id: str, loaded: Iterable[Any] | None = None,
) -> tuple[dict[int, tuple[int, str, str]], int]:
    """channel → ``(measurement_id, re_connection, electrode_mode)`` of the open in use.

    "In use" is the open ``derive_calibration``'s loop applies last per channel: among
    the opens that loaded, oldest first, the last one R24 admits. One it judges unusable
    still counts — it clears the older constants. *loaded* is ``derive``'s
    ``artifacts["blank_open"]``; without it (``status``) each row goes through
    :func:`_read_spectrum`, the loader's own skip, so a missing or unreadable file hides
    the same open in both. Also returns how many valid opens not in use are not tied,
    so a row this selection passes over is counted rather than dropped (§3.1b).
    """
    from softae.analysis.eis.calibration import electrode_mode_ok

    rows = store._conn.execute(
        "SELECT measurement_id, channel, re_connection, electrode_mode, eis_file_path "
        f"FROM measurements WHERE {_FIXTURE_ROWS} AND role = 'blank_open' "
        "AND invalid_reason IS NULL ORDER BY measurement_id", (fixture_id,)).fetchall()
    if loaded is None:
        candidates = [(mid, ch, mode) for mid, ch, _s, mode, rel in rows
                      if _read_spectrum(store, mid, rel) is not None]
    else:
        candidates = [(a.measurement_id, a.channel, a.electrode_mode) for a in loaded]
    state_of = {int(mid): str(state or "unverified") for mid, _c, state, _m, _p in rows}
    in_use: dict[int, tuple[int, str, str]] = {}
    for mid, channel, mode in candidates:
        mode = str(mode or "unknown")
        if electrode_mode_ok("blank_open", mode)[0]:
            in_use[int(channel)] = (int(mid), state_of[int(mid)], mode)
    kept = {mid for mid, _s, _m in in_use.values()}
    superseded = sum(1 for mid, _ch, state, _m, _p in rows
                     if mid not in kept and state != "tied_to_ce")
    return in_use, superseded


def _warn_open_re_connection(
    store: Any, fixture_id: str, loaded: Iterable[Any],
) -> None:
    """R19, warn only: name the opens in use not recorded with RE tied to CE.

    A read-only side query: nothing here reaches ``derive_calibration``, so the derived
    numbers are the same whatever the field says.
    """
    in_use, superseded = _open_re_in_use(store, fixture_id, loaded)
    flagged = sorted((ch, mid, state, mode) for ch, (mid, state, mode) in in_use.items()
                     if state != "tied_to_ce")
    if not flagged:
        return
    states = dict(Counter(state for _ch, _mid, state, _mode in flagged))
    channels = [ch for ch, *_ in flagged]
    ids = sorted(mid for _ch, mid, _s, _m in flagged)
    n = len(flagged)
    print(f"  ⚠ R19: {n} open blank(s) in use are not recorded with RE tied to CE "
          f"({', '.join(f'{s} ×{k}' for s, k in sorted(states.items()))}): "
          f"ch{format_channel_spec(channels)}, #{format_channel_spec(ids)}.")
    # 'unverified' beside electrode_mode 'two' carries the jumper answer all the same:
    # until 2026-12-02 `run` asked it and did not copy it across (every mux16 open).
    two = sum(1 for *_x, state, mode in flagged
              if state == "unverified" and mode == "two")
    if two:
        print(f"    {'All' if two == n else f'{two} of'} {n} were recorded "
              f"electrode_mode = two (RE tied to CE, answered at acquisition); run did "
              f"not copy that into re_connection before 2026-12-02, so for older rows "
              f"this most likely means unrecorded, not unjumpered.")
    print("    Derived unchanged (warn only). An open's stray capacitance means "
          "something only if RE was tied to CE.")
    logger.warning("commissioning_open_re_not_tied", fixture=fixture_id, rule="R19",
                   channels=channels, measurement_ids=ids, states=states,
                   recorded_two_electrode=two, superseded_not_tied=superseded,
                   msg="warn only — derived unchanged")


def _load_role_spectra(
    store: Any, fixture_id: str
) -> tuple[dict[str, list], dict[str, float], dict[str, str]]:
    """Read back every commissioning spectrum recorded for this fixture.

    Returns ``(artifacts, nominals, modes)``. Spectra come from the *database*, not from
    whatever this process just measured, so a calibration can be assembled from
    artifacts acquired weeks apart — which is how it actually happens when the
    reference capacitor is still on order.

    The **nominals come back with them**. Requiring them again on the ``derive``
    command was a silent trap: the derivation needs a marked value to compute a load
    error, so omitting the flag left ``load_error_pct`` NaN, left
    ``can_validate_correction`` false, and made ``next_artifact`` keep asking for a
    load blank that had already been measured.

    They come back **per acquisition**, on :class:`AcquiredSpectrum`. The database has
    always stored ``nominal_value`` and ``electrode_mode`` per measurement row; this
    function used to fold them into role-level dicts on the way out, last row winning,
    which is a lossy summary of data that was never ambiguous. On the mux16 record that
    meant three reference capacitors marked 1e-10, 1e-10 and 1e-9 F all derived against
    1e-9, and a pre-jumper ``unknown``-mode sweep inherited a later sibling's "two".

    The role-level dicts are still returned, but their meaning has narrowed: *nominals*
    is now only the **fallback** for an acquisition that recorded none of its own, and
    *modes* is a display summary (``"mixed"`` where a role's rows disagree).

    Rows marked by ``invalidate`` are left out entirely — their nominal does not
    become a role fallback either. :func:`_report_skipped_invalid` names them.
    """
    import numpy as np

    from softae.workflows.commissioning import AcquiredSpectrum, excitation_from_params

    out: dict[str, list] = {}
    nominals: dict[str, float] = {}
    seen_modes: dict[str, set[str]] = {}
    rows = store._conn.execute(
        "SELECT measurement_id, channel, role, eis_file_path, nominal_value, "
        "electrode_mode, eis_params_json "
        "FROM measurements "
        f"WHERE {_FIXTURE_ROWS} AND invalid_reason IS NULL "
        "ORDER BY measurement_id",
        (fixture_id,),
    ).fetchall()

    for mid, channel, role, rel_path, nominal, mode, params in rows:
        mode = str(mode or "unknown")
        if nominal is not None:
            # Last one wins — but only as the fallback for acquisitions that recorded
            # nothing. Each acquisition's own value governs its own derivation.
            nominals[role] = float(nominal)
        eis = _read_spectrum(store, mid, rel_path)
        if eis is None:
            continue
        Z = np.asarray(eis.z_real, dtype=float) - 1j * np.asarray(
            eis.z_imag_neg, dtype=float)
        seen_modes.setdefault(role, set()).add(mode)
        out.setdefault(role, []).append(AcquiredSpectrum(
            channel=int(channel),
            freq_hz=np.asarray(eis.frequency),
            Z=Z,
            nominal=float(nominal) if nominal is not None else None,
            electrode_mode=mode,
            measurement_id=int(mid),
            # The read's own excitation, so its step counts — in the derive's columns
            # and in the marking check alike — are taken at what it ran at.
            excitation_V=excitation_from_params(params),
        ))

    modes = {role: (next(iter(seen)) if len(seen) == 1 else "mixed")
             for role, seen in seen_modes.items()}
    return out, nominals, modes


def _declare_electrode_mode(
    store: Any, fixture_id: str, mode: str, artifacts: dict[str, list],
    measurement_ids: Iterable[int] | None = None,
) -> None:
    """Record an operator's assertion about how existing spectra were sensed.

    The refusal exists to stop an *unknown* being silently trusted, not to stop the
    operator saying what they know. Someone who remembers fitting the jumper has
    genuine information the database does not, and re-measuring to supply it would be
    wasteful.

    Two constraints keep the affordance from becoming a laundering route:

    **Only ``unknown`` rows are touched.** A spectrum explicitly recorded as
    three-electrode stays refused, because that is not missing information — it is
    information saying the value is uncalibratable (F17). Overriding it would be
    asserting something known to be false; re-import the file if the record itself is
    wrong.

    **The declaration is persisted, not applied in passing.** It is written back to the
    measurement rows, so the next derive does not ask again and the provenance shows
    what was asserted rather than what was measured. The caller re-reads the spectra
    afterwards, so what the derivation sees is what the database now says.

    Roles are inspected **per acquisition**. A role summarised by its newest row would
    report "two" for a set that still contains an unknown-mode sweep, and this branch
    would then skip the very rows it exists to fix.

    **The declaration can name its rows.** *measurement_ids* narrows it to exactly those
    acquisitions; ``None`` keeps the original role-wide sweep, which is still the right
    shape when a whole pre-jumper session is being declared at once. The scoped form
    exists because the role was never a scope: it is a *kind of artifact*, and an
    operator who remembers fitting the jumper for two specific sweeps is asserting
    something about those two sweeps and nothing else. A ``--channel`` filter would not
    do — on the mux16 record the two rows to declare are ch32 and the row to leave alone
    is ch31, so channel happens to separate them *today*, and a ch32 unknown row
    imported next month would be swept in silently by a filter that looked correct when
    it was written.

    An id that names no unknown-mode acquisition is **reported, not ignored**. Silently
    declaring nothing for a mistyped id is a refusal wearing a pass's clothes
    (SUBAGENT_RULES.md §3.1a), and the operator would go on believing the row was
    declared.
    """
    scope = None if measurement_ids is None else {int(i) for i in measurement_ids}
    changed: list[str] = []
    declared: list[int] = []
    for role, items in sorted(artifacts.items()):
        unknown = [a for a in items if (a.electrode_mode or "unknown") == "unknown"]
        if scope is not None:
            # Narrowed, not substituted: the role loop and the fixture clause below
            # still apply, and the id list only removes rows from what they selected.
            unknown = [a for a in unknown if a.measurement_id in scope]
            if not unknown:
                continue    # this role holds none of the named rows — not a mismatch
        if not unknown:
            explicit = sorted({a.electrode_mode for a in items if a.electrode_mode})
            if explicit and mode not in explicit:
                print(f"  ! {role} is recorded as {'/'.join(explicit)}-electrode — not "
                      f"overridden. Re-import the file if that record is wrong.")
            continue
        # `invalid_reason IS NULL`: the unscoped sweep must not assert a mode for rows
        # derive no longer shows the operator.
        sql = ("UPDATE measurements SET electrode_mode = ? "
               "WHERE role = ? AND electrode_mode = 'unknown' "
               "AND (fixture_id = ? OR fixture_id IS NULL) "
               "AND invalid_reason IS NULL")
        params: list[Any] = [mode, role, fixture_id]
        if scope is not None:
            ids = sorted(int(a.measurement_id) for a in unknown
                         if a.measurement_id is not None)
            sql += f" AND measurement_id IN ({', '.join('?' * len(ids))})"
            params.extend(ids)
            declared.extend(ids)
        cur = store._conn.execute(sql, tuple(params))
        if cur.rowcount:
            changed.append(f"{role} ({cur.rowcount} row(s))")
    store._conn.commit()

    unmatched = sorted(scope - set(declared)) if scope is not None else []

    if changed:
        where = (f", scoped to id(s) {', '.join(str(i) for i in sorted(declared))}"
                 if scope is not None else "")
        print(f"  Declared {mode}-electrode for: {', '.join(changed)}{where}")
        print("    Recorded against the measurements — this is now their provenance.")
        # The scope is part of the provenance, not decoration: a declaration naming two
        # rows and one that swept three are different assertions, and the log is the
        # only place that difference survives.
        logger.warning("commissioning_electrode_mode_declared", fixture=fixture_id,
                       mode=mode, roles=changed,
                       scope="measurement_ids" if scope is not None else "all_unknown",
                       requested_ids=sorted(scope) if scope is not None else None,
                       declared_ids=sorted(declared) if scope is not None else None,
                       msg="operator assertion, not a measured fact")
    elif scope is None:
        print(f"  (nothing to declare — no '{fixture_id}' spectra had an unknown mode)")

    if unmatched:
        named = ", ".join(str(i) for i in unmatched)
        print(f"  ! no unknown-mode '{fixture_id}' acquisition for id(s) {named} — "
              f"nothing was declared for them. Check the id, and that the row is "
              f"still 'unknown'.")
        logger.warning("commissioning_electrode_mode_scope_unmatched",
                       fixture=fixture_id, mode=mode, ids=unmatched,
                       msg="named rows were not declared — an unmatched id is a "
                           "declaration that did not happen")


def _print_found(artifacts: dict[str, list], modes: dict[str, str]) -> None:
    """What the database holds, per acquisition rather than per role.

    A role line reading "reference_cap: 3 channel(s) [two-electrode]" hid exactly the
    facts that turned out to matter — that one of the three was recorded at a different
    marking, and one at an unknown mode. Listing them is how an operator can see the
    thing the derivation is about to act on.
    """
    print("Found:")
    for role, items in sorted(artifacts.items()):
        unit = ARTIFACT_NOMINAL_UNITS.get(role, "")
        print(f"  {role}: {len(items)} acquisition(s) "
              f"[{modes.get(role, 'unknown')}-electrode]")
        for acq in items:
            marked = f"{acq.nominal:g} {unit}" if acq.nominal is not None else \
                ("no marking" if unit else "—")
            print(f"      #{acq.measurement_id} ch{acq.channel}: {marked}, "
                  f"{acq.electrode_mode or 'unknown'}-electrode")


def _warn_missing_nominals(
    artifacts: dict[str, list], nominals: dict[str, float],
    overrides: dict[str, float],
) -> None:
    """Say which acquisitions have no marking of their own, and what will be used."""
    for role in sorted(artifacts):
        if role not in ARTIFACT_NOMINAL_UNITS or role in overrides:
            continue
        missing = [a for a in artifacts[role] if a.nominal is None]
        if not missing:
            continue
        where = ", ".join(f"ch{a.channel}" for a in missing)
        if role in nominals:
            print(f"  ⚠ {role}: {where} recorded no marked value — falling back to the "
                  f"role's latest, {nominals[role]:g} "
                  f"{ARTIFACT_NOMINAL_UNITS[role]}.")
        else:
            print(f"  ⚠ {role}: no marked value recorded — its check will be "
                  f"skipped. Re-run it with --nominal, or pass "
                  f"--nominal-{role.split('_')[-1]} here.")


def _sources(artifacts: dict[str, list]) -> dict[str, int]:
    """role → newest contributing ``measurement_id``, for R17 traceability.

    One id per role is lossy where a role has several acquisitions, and deliberately
    so: ``CalibrationSet.sources`` is a pointer back into the record, not a second copy
    of it. The newest is the one an operator asking "which spectrum is this?" means.
    """
    out: dict[str, int] = {}
    for role, items in artifacts.items():
        ids = [a.measurement_id for a in items if a.measurement_id is not None]
        if ids:
            out[role] = max(ids)
    return out
