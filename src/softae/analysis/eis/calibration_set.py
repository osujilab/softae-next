"""The calibration set itself, and its persistence.

:class:`CalibrationSet` is everything commissioning derived for one fixture at one
hardware state: the per-channel fixture constants, the phase table, the magnitude
window, and the ``role -> measurement_id`` provenance behind each. It answers three
kinds of question — *what did we measure* (``has_short``, ``for_channel``), *what does
that let us do* (:meth:`~CalibrationSet.capabilities`,
:meth:`~CalibrationSet.envelope`), and *is it still about this hardware*
(:meth:`~CalibrationSet.is_stale`).

Then persistence, which is the same asset seen from disk. The canonical TOML is
version-controlled beside the code because framework 8.5 requires commissioning data to
travel with the software; :func:`resolve_calibration` is the only loader production code
should use, because it is the one that **drops the constants when the hardware hash has
moved** rather than applying another board's short blank to today's spectra.

Every name is re-exported from :mod:`softae.analysis.eis.calibration`, which is the
published spelling — import from there.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from softae.analysis.eis.calibration import (
    CalibrationCapabilities,
    FixtureConductance,
    PhaseAccuracyTable,
    hardware_hash,
)

logger = structlog.get_logger(__name__)


#: Which commissioning artifact each per-channel constant is derived from.
#:
#: This is the cross-file half of a contract with
#: :func:`softae.workflows.commissioning.derive_calibration`, which is the only
#: producer of a :class:`CalibrationSet` with a non-empty ``channels_assumed``. It
#: derives the series pair from ``blank_short`` and the shunt constant from
#: ``blank_open``, and it copies the representative channel's constants **only** for
#: the short-derived pair. Nothing in the type system enforces that, so it is written
#: down here: a constant added to the class without an entry here reports no spread at
#: all rather than a wrong one.
_CONSTANT_SOURCE_ROLE: dict[str, str] = {
    "R_short_ohm": "blank_short",
    "L_lead_H": "blank_short",
    "C_stray_F": "blank_open",
}

#: Roles whose constants ``derive_calibration`` propagates to channels that did not
#: measure them — i.e. the roles for which ``channels_assumed`` is meaningful. Only
#: the short is inherited today; an open blank is either measured on a channel or
#: absent from the mapping entirely.
_INHERITED_ROLES: frozenset[str] = frozenset({"blank_short"})

#: The ``[phase_acc]`` lists the stray-corrected floor adds, with their element type.
#: Absent keys load as empty tuples, so an older asset loads exactly as it always did.
_CORRECTED_LISTS: dict[str, type] = {
    "eps_corrected_deg": float,
    "correction_status": str,
    "c_parallel_F": float,
    "current_steps": float,
    "n_points": int,
}


@dataclass(frozen=True)
class CalibrationSet:
    """Everything commissioning derived, for one fixture, at one hardware state."""

    fixture_id: str = "default"
    hardware_hash: str = ""
    created_at: str = ""
    channels_measured: tuple[int, ...] = ()
    #: Channels inheriting a representative channel's constants. Listed explicitly so
    #: using one can *log the assumption* — never a silent extrapolation.
    channels_assumed: tuple[int, ...] = ()

    R_short_ohm: dict[int, float] = field(default_factory=dict)
    L_lead_H: dict[int, float] = field(default_factory=dict)
    C_stray_F: dict[int, float] = field(default_factory=dict)
    open_usable: dict[int, bool] = field(default_factory=dict)
    #: Per-channel ``Re(Y_fixture)`` over frequency, from the open blank. A table
    #: rather than a scalar because on this fixture it is dielectric loss
    #: (``d ln G/d ln f`` ≈ 1), so one number describes one frequency only.
    G_fixture: dict[int, FixtureConductance] = field(default_factory=dict)

    phase_acc: PhaseAccuracyTable = field(default_factory=PhaseAccuracyTable)
    z_min_ohm: float = float("nan")
    z_max_ohm: float = float("nan")
    load_error_pct: float = float("nan")

    #: role → measurement_id, so every derived number can be traced to its spectrum (R17).
    sources: dict[str, int] = field(default_factory=dict)

    #: Why this set's fixture constants read empty, when it is not "never commissioned".
    #:
    #: ``""`` for both a fresh set and one still under construction; non-empty only on
    #: the degraded copy :func:`resolve_calibration` returns when :meth:`is_stale` is
    #: true. It distinguishes "we have not measured this yet" from "we measured it, and
    #: it no longer applies" — the same distinction :attr:`channels_assumed` draws for a
    #: different kind of gap — and makes staleness an inspectable fact on the artifact
    #: rather than a transient log line. Deliberately **not** serialised: a saved asset
    #: is not stale, and staleness is decided against the hardware hash at load time.
    stale_reason: str = ""

    # ── Interrogation ────────────────────────────────────────────────────────

    @property
    def has_short(self) -> bool:
        return bool(self.R_short_ohm)

    @property
    def has_load(self) -> bool:
        return self.load_error_pct == self.load_error_pct

    @property
    def has_open(self) -> bool:
        return bool(self.open_usable)

    def open_is_usable(self, channel: int | None = None) -> bool:
        """Whether the open blank is a measurement rather than noise.

        An unusable open is **not a missing artifact** — it is the positive evidence
        that shunt admittance is negligible, which is exactly the condition under
        which short-only series correction is *exact* (framework §3.9). One free
        bare-board pass therefore answers "is OSL legitimate here?" with a defensible
        no, which is worth more than a missing answer.
        """
        if not self.open_usable:
            return False
        if channel is None:
            return any(self.open_usable.values())
        return bool(self.open_usable.get(int(channel), False))

    def capabilities(self) -> CalibrationCapabilities:
        """The ladder: what is unlocked, and the one artifact that unblocks each rest."""
        blocked: dict[str, str] = {}

        if self.has_short:
            mode = "osl" if self.open_is_usable() else "series"
        else:
            mode = "none"
            blocked["fixture correction"] = "run the short blank"

        if mode == "series" and self.has_open:
            # Not a limitation worth reporting: an unmeasurable open *selects* this.
            pass
        elif mode == "series":
            blocked["OSL correction"] = (
                "run the open blank (an unusable open is itself a valid answer)")

        phase = not self.phase_acc.is_empty
        if not phase:
            blocked["qualified upper bounds"] = (
                "run the reference capacitor — bounds stay provisional without it")

        window = self.z_min_ohm == self.z_min_ohm and self.z_max_ohm == self.z_max_ohm
        if not window:
            blocked["measured |Z| window"] = (
                "run the reference resistors (≥1 per decade)")

        if not self.has_load:
            blocked["correction validation"] = "run the load blank"

        return CalibrationCapabilities(
            correction_mode=mode,
            phase_floor_measured=phase,
            magnitude_window_measured=window,
            can_validate_correction=self.has_load,
            open_is_usable=self.open_is_usable(),
            blocked=blocked,
        )

    def is_stale(self, *, current_hash: str | None = None) -> bool:
        """Whether this set belongs to different hardware than the rig now has.

        An unknown hash on either side reads as **stale**: "we do not know what this
        was taken on" must degrade capabilities, not pass silently.
        """
        current = current_hash if current_hash is not None else hardware_hash()
        if not self.hardware_hash or not current:
            return True
        return self.hardware_hash != current

    def measured_channels(self, field_name: str) -> tuple[int, ...]:
        """Channels whose *field_name* is a measurement, not an inherited copy.

        :attr:`channels_measured` cannot answer this on its own: it is the union over
        **every** commissioning role, so it says "some artifact was recorded on this
        channel", not "this constant was measured here". Since ``f282e2f`` the two are
        deliberately not disjoint — a channel measured open, and inheriting its short,
        is in both sets — so filtering on it alone counts inherited copies as
        independent measurements.

        The per-field answer comes from :data:`_CONSTANT_SOURCE_ROLE` plus
        :attr:`channels_assumed`, and it is exact rather than a heuristic:
        ``derive_calibration`` computes ``assumed = all_channels - set(R_short)``
        **before** copying the representative's pair in, so ``channels_assumed`` is
        precisely the set that did not measure its own short blank. The open-derived
        constants are never inherited by any code path, so every key of one of those
        mappings is a measurement.

        An unlisted field returns ``()`` rather than falling back to
        :attr:`channels_measured`. A new per-channel constant must therefore *declare*
        where it comes from before this method will report a spread for it — "we do not
        know this field's provenance" must not be spelled the same way as "measured
        everywhere", which is the mistake this method exists to undo.
        """
        role = _CONSTANT_SOURCE_ROLE.get(field_name)
        mapping = getattr(self, field_name, None)
        if role is None or not isinstance(mapping, Mapping):
            return ()
        channels = {int(ch) for ch in mapping} & {int(c) for c in self.channels_measured}
        if role in _INHERITED_ROLES:
            channels -= {int(c) for c in self.channels_assumed}
        return tuple(sorted(channels))

    def measured_spread(self, field_name: str = "C_stray_F") -> float:
        """max/min of a per-channel constant over the channels that **measured it**.

        The empirical size of what :attr:`channels_assumed` is assuming away. NaN when
        fewer than two channels measured it — with one channel there is nothing to
        compare, and reporting 1.0 would read as "no variation" rather than "unknown".

        That NaN is the whole point, and the scope is what makes it work. Filtering on
        :attr:`channels_measured` alone, this returned **exactly 1.0** on a calibration
        regenerated after ``f282e2f``: eight channels inherit one short blank, the
        eight copies are bit-identical, and ``max/min`` over them is 1.0 — the function
        doing the precise thing its own docstring exists to prevent. It read as NaN
        before only because those channels then carried no ``R_short`` entry at all,
        which is correctness by absence rather than by construction.
        """
        vals = [float(getattr(self, field_name)[ch])
                for ch in self.measured_channels(field_name)]
        vals = [v for v in vals if v == v and v > 0]
        if len(vals) < 2:
            return float("nan")
        return float(max(vals) / min(vals))

    def for_channel(self, channel: int) -> dict[str, float]:
        """This channel's constants, logging when they are inherited rather than its own.

        The inheritance is **not** a formality on this fixture. Seven tied open blanks
        across nominally identical stripes (ch17–23, 2026-08-06) gave ``C_stray``
        spanning 10.2–24.7 pF — a 2.4× spread — while repeating to 1% on any single
        channel. So channel-to-channel variation is real and roughly an order of
        magnitude larger than the measurement error it would otherwise be mistaken for.
        The warning carries that number, because "inherited" without a magnitude reads
        as bookkeeping and gets skimmed.
        """
        ch = int(channel)
        if ch in self.channels_assumed:
            logger.warning(
                "eis_calibration_channel_assumed", channel=ch,
                measured=self.channels_measured,
                measured_spread=self.measured_spread("C_stray_F"),
                msg="constants inherited from a representative channel — measured "
                    "channel-to-channel C_stray spread on this fixture is 2.4x "
                    "(10.2-24.7 pF over 7 identical stripes), so this is a real "
                    "uncertainty, not a formality",
            )
        return {
            "R_short_ohm": float(self.R_short_ohm.get(ch, float("nan"))),
            "L_lead_H": float(self.L_lead_H.get(ch, float("nan"))),
            "C_stray_F": float(self.C_stray_F.get(ch, float("nan"))),
        }

    def _headline_phase_row(self, eps_deg: Any = None) -> int | None:
        """Which row of :attr:`phase_acc` becomes the envelope's headline ε and anchor.

        **The largest characterised ε among the resistor rows, and its own |Z| as the
        anchor for it** (operator ruling O5, 2026-12-03, applying T11.41: resistor rows
        set the floor, capacitor rows only flag it provisional). Until then this took
        ``argmax(ε)`` over *both* load classes, and once the re-derives moved the
        largest ε onto a reference capacitor (3492's 4.536° on 2026-12-01, 4634's
        8.226° at 1.872e8 Ω on 2026-12-02) the headline was a row T11.41 says must
        never set a floor. On the committed asset the headline is now the 10 MΩ
        reference resistor (row 3897, 3.800° at 9.754e6 Ω).

        A table that does **not** carry per-row classes (``rows()`` empty — an asset
        predating the column, or a ragged one) cannot say which rows are resistors, so
        it keeps the rule it always had: ``argmax(ε)`` over every usable row. A table
        that carries classes but has **no** usable resistor row has no headline:
        ``None``, exactly as for a table with no usable row at all.

        Largest ε rather than lowest |Z|: on the 19-point table the lowest-|Z| row gave
        tan ε = 0.0761 against the largest-ε row's 0.1072, so ``argmin(|Z|)`` was the
        *less* conservative of the two, and ε is non-monotonic in |Z|. The **anchor**
        ``phase_noise_at_ohm`` is what
        :meth:`~softae.analysis.eis.envelope.InstrumentEnvelope.phase_noise_valid_at`
        measures decades from — which on an envelope carrying rows is consulted by
        nothing on the reporting path, because :meth:`~softae.analysis.eis.envelope.
        InstrumentEnvelope.floor_at` brackets the rows instead; it remains the legacy
        single-anchor path's band and the gate message's last-resort impedance.

        Selecting both fields from the *same* row is the property that matters:
        whatever else it is, the pair is then coherent.

        ``None`` when no row is usable. A NaN ε must not be selected and must not claim
        ``phase_noise_measured``, which would be "unknown" spelled as "checked and
        clean" — the envelope's own ``phase_noise_measured = True`` default is the
        original of exactly that mistake.

        *eps_deg* is the column the selected statistic reads; the raw
        :attr:`PhaseAccuracyTable.eps_deg` when omitted.
        """
        z = np.asarray(self.phase_acc.z_ohm, dtype=float)
        eps = np.asarray(self.phase_acc.eps_deg if eps_deg is None else eps_deg,
                         dtype=float)
        n = int(min(z.size, eps.size))
        if n == 0:
            return None
        usable = np.isfinite(eps[:n]) & np.isfinite(z[:n]) & (z[:n] > 0)
        rows = self.phase_acc.rows()
        if rows:
            usable &= np.array([str(r[2]).strip().lower() == "resistive"
                                for r in rows[:n]], dtype=bool)
        if not usable.any():
            return None
        rows = np.flatnonzero(usable)
        return int(rows[int(np.argmax(eps[:n][usable]))])

    def envelope(self, base: Any = None, *, role: str = "sample",
                 statistic: str | None = None) -> Any:
        """An :class:`InstrumentEnvelope` with whatever this set actually measured.

        *statistic* is ``[eis] phase_floor_statistic``, read **here and only here** when
        omitted; the config loader has already refused an unknown value in the file,
        and an unknown explicit *statistic* raises. It decides which ε column the rows and the
        headline carry. ``stray_corrected`` on an asset without the corrected columns
        publishes ``raw``, logs ``phase_floor_statistic_unavailable`` and records
        ``raw`` on the envelope — it never reports a correction that did not run.

        Unmeasured quantities keep the configured estimate *and its
        ``*_measured = False`` flag*, so a partial calibration never silently
        promotes a guess to a measurement.

        *role* names what was measured. The magnitude window is promoted **only for a
        sample** — see
        :func:`~softae.analysis.eis.envelope.magnitude_window_applies` for why, and for
        the commissioning artifact that stops being admissible under its own window if
        this carve-out is skipped. The gate lives here rather than at the call sites so
        it cannot be forgotten by one of them.
        """
        from softae.analysis.eis.envelope import (
            PHASE_FLOOR_STATISTIC_CORRECTED,
            PHASE_FLOOR_STATISTIC_RAW,
            InstrumentEnvelope,
            PhaseFloorRow,
            instrument_envelope,
            magnitude_window_applies,
        )
        from softae.analysis.eis.settings import (
            check_phase_floor_statistic,
            phase_floor_statistic,
        )

        env = base if base is not None else instrument_envelope()
        updates: dict[str, Any] = {}

        acc = self.phase_acc
        has_corrected = acc.has_corrected
        stat = (phase_floor_statistic() if statistic is None
                else check_phase_floor_statistic(statistic))
        if stat == PHASE_FLOOR_STATISTIC_CORRECTED and not has_corrected:
            logger.warning(
                "phase_floor_statistic_unavailable", requested=stat,
                used=PHASE_FLOOR_STATISTIC_RAW, fixture=self.fixture_id,
                msg="the asset carries no complete corrected column; the raw floor "
                    "is published and recorded as raw")
            stat = PHASE_FLOOR_STATISTIC_RAW
        eps_sel = (acc.eps_corrected_deg if stat == PHASE_FLOOR_STATISTIC_CORRECTED
                   else acc.eps_deg)

        # Empty unless every row carries its own class — the all-or-nothing rule in
        # ``PhaseAccuracyTable.has_load_kinds``. An asset predating the columns then
        # publishes no rows and the envelope answers from its single anchor, exactly
        # as it does today. Steps and points ride along whenever the asset has them,
        # under either statistic, as provenance.
        rows = acc.rows()
        if rows:
            n = len(rows)
            steps = acc.current_steps if has_corrected else (float("nan"),) * n
            points = acc.n_points if has_corrected else (-1,) * n
            updates["phase_rows"] = tuple(
                PhaseFloorRow(float(z), float(e), str(kind), int(mid),
                              float(raw), float(s), int(p))
                for (z, raw, kind, mid), e, s, p in zip(rows, eps_sel, steps, points)
            )
            updates["phase_floor_statistic"] = stat

        idx = self._headline_phase_row(eps_sel)
        if idx is not None:
            updates["phase_noise_deg"] = float(eps_sel[idx])
            updates["phase_noise_at_ohm"] = float(self.phase_acc.z_ohm[idx])
            # The headline row's OWN class, not the table's last-branch-wins scalar.
            # On the live asset that scalar says the 6.120° anchor was measured on a
            # "capacitive" load when it was the 10 MΩ reference resistor.
            updates["phase_noise_load"] = (
                str(rows[idx][2]) if rows else self.phase_acc.load)
            updates["phase_noise_valid_decades"] = float(self.phase_acc.valid_decades)
            updates["phase_noise_measured"] = True

        window_measured = (self.z_min_ohm == self.z_min_ohm
                           and self.z_max_ohm == self.z_max_ohm)
        if window_measured and magnitude_window_applies(role):
            updates["z_min_ohm"] = float(self.z_min_ohm)
            updates["z_max_ohm"] = float(self.z_max_ohm)
            updates["magnitude_window_measured"] = True
        elif window_measured:
            logger.info(
                "eis_magnitude_window_not_applied", role=role,
                z_min_ohm=float(self.z_min_ohm), z_max_ohm=float(self.z_max_ohm),
                msg="commissioning artifact judged against the configured window — a "
                    "window derived from reference resistors does not certify a blank",
            )

        if self.created_at:
            updates["measured_at"] = self.created_at

        if not updates:
            return env
        if isinstance(env, InstrumentEnvelope):
            return replace(env, **updates)
        return env

    def describe(self) -> str:
        caps = self.capabilities()
        n = len(self.channels_measured)
        assumed = (f" (+{len(self.channels_assumed)} assumed)"
                   if self.channels_assumed else "")
        return (
            f"calibration '{self.fixture_id}' @{self.hardware_hash or '?'} "
            f"[{self.created_at or 'undated'}], {n} channel(s){assumed}: "
            f"{caps.describe()}"
        )

    # ── Persistence ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """A plain mapping, keys stringified for TOML/JSON round-tripping."""
        return {
            "fixture_id": self.fixture_id,
            "hardware_hash": self.hardware_hash,
            "created_at": self.created_at,
            "channels_measured": list(self.channels_measured),
            "channels_assumed": list(self.channels_assumed),
            "R_short_ohm": {str(k): float(v) for k, v in self.R_short_ohm.items()},
            "L_lead_H": {str(k): float(v) for k, v in self.L_lead_H.items()},
            "C_stray_F": {str(k): float(v) for k, v in self.C_stray_F.items()},
            "open_usable": {str(k): bool(v) for k, v in self.open_usable.items()},
            "G_fixture": {
                str(k): {"freq_hz": list(v.freq_hz), "G_S": list(v.G_S),
                         "exponent": float(v.exponent)}
                for k, v in self.G_fixture.items()
            },
            # Flat parallel lists beside the existing arrays, not nested tables: the
            # TOML writer renders a list of str and a list of int already, and lists
            # stay scalars in their parent table.
            "phase_acc": {
                "z_ohm": list(self.phase_acc.z_ohm),
                "eps_deg": list(self.phase_acc.eps_deg),
                "load": self.phase_acc.load,
                "valid_decades": self.phase_acc.valid_decades,
                "load_kind": list(self.phase_acc.load_kind),
                "source_measurement_id": list(self.phase_acc.source_measurement_id),
                **{key: list(getattr(self.phase_acc, key)) for key in _CORRECTED_LISTS},
            },
            "z_min_ohm": self.z_min_ohm,
            "z_max_ohm": self.z_max_ohm,
            "load_error_pct": self.load_error_pct,
            "sources": {str(k): int(v) for k, v in self.sources.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationSet":
        """Rebuild from :meth:`to_dict`, tolerating a partial or older mapping."""
        def _imap(key: str) -> dict[int, float]:
            out: dict[int, float] = {}
            for k, v in (data.get(key) or {}).items():
                try:
                    out[int(k)] = float(v)
                except (TypeError, ValueError):
                    continue
            return out

        def _f(key: str) -> float:
            try:
                return float(data.get(key, float("nan")))
            except (TypeError, ValueError):
                return float("nan")

        pa = data.get("phase_acc") or {}
        # ``or []`` on both new keys: an asset written before the columns existed loads
        # exactly as it does today, with ``has_load_kinds`` False.
        phase = PhaseAccuracyTable(
            z_ohm=tuple(float(z) for z in (pa.get("z_ohm") or [])),
            eps_deg=tuple(float(e) for e in (pa.get("eps_deg") or [])),
            load=str(pa.get("load", "resistive")),
            valid_decades=float(pa.get("valid_decades", 1.0) or 1.0),
            load_kind=tuple(str(k) for k in (pa.get("load_kind") or [])),
            source_measurement_id=tuple(
                int(m) for m in (pa.get("source_measurement_id") or [])),
            **{key: tuple(cast(v) for v in (pa.get(key) or []))
               for key, cast in _CORRECTED_LISTS.items()},
        )
        opens: dict[int, bool] = {}
        for k, v in (data.get("open_usable") or {}).items():
            try:
                opens[int(k)] = bool(v)
            except (TypeError, ValueError):
                continue
        gfix: dict[int, FixtureConductance] = {}
        for k, v in (data.get("G_fixture") or {}).items():
            try:
                gfix[int(k)] = FixtureConductance(
                    freq_hz=tuple(float(x) for x in (v.get("freq_hz") or [])),
                    G_S=tuple(float(x) for x in (v.get("G_S") or [])),
                    exponent=float(v.get("exponent", float("nan"))),
                )
            except (TypeError, ValueError, AttributeError):
                continue
        sources: dict[str, int] = {}
        for k, v in (data.get("sources") or {}).items():
            try:
                sources[str(k)] = int(v)
            except (TypeError, ValueError):
                continue

        return cls(
            fixture_id=str(data.get("fixture_id", "default")),
            hardware_hash=str(data.get("hardware_hash", "")),
            created_at=str(data.get("created_at", "")),
            channels_measured=tuple(
                int(c) for c in (data.get("channels_measured") or [])),
            channels_assumed=tuple(
                int(c) for c in (data.get("channels_assumed") or [])),
            R_short_ohm=_imap("R_short_ohm"),
            L_lead_H=_imap("L_lead_H"),
            C_stray_F=_imap("C_stray_F"),
            open_usable=opens,
            G_fixture=gfix,
            phase_acc=phase,
            z_min_ohm=_f("z_min_ohm"),
            z_max_ohm=_f("z_max_ohm"),
            load_error_pct=_f("load_error_pct"),
            sources=sources,
        )


# ── Persistence ──────────────────────────────────────────────────────────────

def _calibration_dir() -> Path:
    """``<config file's directory>/calibration/eis``, absolute.

    Anchored at the config, as :func:`softae.config.loader.data_root` anchors
    ``./data``, because the config is found from any cwd (it falls back to the repo
    root) while a bare ``Path("calibration")`` was not: a launch from another directory
    read the configured fixture's file as absent and fitted uncorrected.

    The cwd is the fallback only when the config's location is unknowable, and only
    for the two ways the loader says so: ``FileNotFoundError`` (no config anywhere,
    ``data_root``'s case) and ``AssertionError`` (``config_path()``'s own guard, met
    when something replaced ``loader.load`` so no path was recorded; ~25 tests do).
    Anything else propagates: a broad silent fallback is how the cwd-relative read
    this replaces went unnoticed. Either fallback is logged at WARNING with the
    exception type, because a cwd-anchored lookup is the defect's shape even when
    it is the only answer available.
    """
    from softae.config import loader

    try:
        return loader.config_path().resolve().parent / "calibration" / "eis"
    except (FileNotFoundError, AssertionError) as exc:
        anchor = Path.cwd()
        logger.warning("eis_calibration_dir_cwd_fallback", error=type(exc).__name__,
                       cwd=str(anchor),
                       msg="the config's location is unknown, so the calibration "
                           "directory is anchored at the cwd")
        return anchor / "calibration" / "eis"


def calibration_path(fixture_id: str, *, root: Path | None = None) -> Path:
    """Where a fixture's canonical calibration lives.

    Version-controlled beside the code, because framework §8.5 requires commissioning
    data to travel with the software and be re-validated after a hardware change. The
    database keeps history; *this* file is what a checkout reproduces. The default
    directory is :func:`_calibration_dir`, beside the config, never the cwd.
    """
    base = root if root is not None else _calibration_dir()
    return base / f"{fixture_id}.toml"


def save_calibration(
    calibration: CalibrationSet, *, root: Path | None = None
) -> Path:
    """Write the canonical TOML. Returns the path written."""
    path = calibration_path(calibration.fixture_id, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_to_toml(calibration.to_dict()), encoding="utf-8")
    logger.info("eis_calibration_saved", path=str(path),
                fixture=calibration.fixture_id,
                hardware_hash=calibration.hardware_hash)
    return path


def load_calibration(
    fixture_id: str = "default",
    *,
    root: Path | None = None,
    path: Path | None = None,
) -> CalibrationSet | None:
    """Load a calibration, or ``None`` when there is none to load.

    ``None`` is a legitimate state, not an error: the envelope then falls back to
    ``[eis.instrument]``'s estimates *with their ``measured = False`` flags intact*,
    which is exactly how an uncalibrated rig should behave.

    It is legitimate only for the ``default`` fixture, the uncommissioned state. A
    *named* fixture whose file is absent was configured to be applied and is not, so
    that is logged at WARNING with the absolute path that was looked in.
    """
    target = path if path is not None else calibration_path(fixture_id, root=root)
    if not target.exists():
        if fixture_id != "default":
            logger.warning("eis_calibration_configured_but_absent", fixture=fixture_id,
                           path=str(target.resolve()),
                           msg="a configured fixture has no calibration file; falling "
                               "back to configured estimates, flagged unmeasured")
        else:
            logger.info("eis_calibration_absent", path=str(target),
                        msg="falling back to configured estimates, flagged unmeasured")
        return None
    try:
        import tomllib

        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("eis_calibration_unreadable", path=str(target), exc_info=True)
        return None
    return CalibrationSet.from_dict(data)


def resolve_calibration(
    fixture_id: str = "default",
    *,
    root: Path | None = None,
    path: Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> CalibrationSet | None:
    """Load a calibration and **degrade it if the hardware has changed**.

    A stale set is not applied. Returning it unchanged would let a short blank from a
    different board correct today's spectra — silently, and with every number looking
    plausible. Instead the fixture constants are dropped and the capability ladder
    falls back to "run the short blank", which is the truth.
    """
    # Resolved through the hub, per call, rather than as this module's own global —
    # the same late binding ``_legacy_report`` keeps for ``fit_circuit`` and for the
    # same reason. ``tests/test_campaign_cli.py`` patches
    # ``softae.analysis.eis.calibration.load_calibration`` to make preflight see an
    # uncommissioned rig; while the two functions shared a module that patch reached
    # here for free, and a bare call would silently stop honouring it.
    from softae.analysis.eis.calibration import load_calibration

    cal = load_calibration(fixture_id, root=root, path=path)
    if cal is None:
        return None

    current = hardware_hash(config)
    if not cal.is_stale(current_hash=current):
        return cal

    logger.warning(
        "eis_calibration_stale", fixture=fixture_id,
        recorded=cal.hardware_hash or "(none)", current=current,
        msg="hardware changed since this calibration — constants dropped rather "
            "than applied to a different fixture",
    )
    return replace(
        cal, R_short_ohm={}, L_lead_H={}, C_stray_F={}, open_usable={},
        phase_acc=PhaseAccuracyTable(), z_min_ohm=float("nan"),
        z_max_ohm=float("nan"), load_error_pct=float("nan"),
        stale_reason=f"hardware_hash moved: recorded {cal.hardware_hash or '(none)'}, "
                     f"current {current}",
    )


def _to_toml(data: Mapping[str, Any]) -> str:
    """Minimal TOML writer — the stdlib reads TOML but does not write it.

    Deliberately not a dependency, but it must handle **nested** tables. The first
    version emitted one level and fell through to ``json.dumps(str(v))`` for anything
    deeper, so ``G_fixture`` — a mapping of per-channel tables — serialised as quoted
    Python reprs and was silently discarded on load. The file looked fine and the
    calibration came back missing a field, which is the worst shape a persistence bug
    can take. Recursion costs four lines and removes the whole class of it.
    """
    def _fmt(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int,)):
            return str(v)
        if isinstance(v, float):
            if v != v:
                return "nan"
            return repr(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(_fmt(x) for x in v) + "]"
        return json.dumps(str(v))

    def _emit(node: Mapping[str, Any], prefix: str, tables: list[str]) -> list[str]:
        """Return this table's scalar lines, appending nested tables to *tables*."""
        own: list[str] = []
        nested: list[tuple[str, Mapping[str, Any]]] = []
        for k, v in node.items():
            if isinstance(v, Mapping):
                nested.append((str(k), v))
            else:
                own.append(f"{k} = {_fmt(v)}")
        for k, v in nested:
            # TOML permits digit-only bare keys, which is what channel numbers are.
            path = f"{prefix}.{k}" if prefix else str(k)
            body = _emit(v, path, tables)
            tables.append(f"\n[{path}]\n" + "\n".join(body))
        return own

    tables: list[str] = []
    scalars = _emit(data, "", tables)

    header = (
        "# EIS commissioning calibration — generated, but version-controlled.\n"
        "# Framework §8.5: commissioning data travels with the code and is\n"
        "# re-validated after any hardware change. Staleness is by hardware_hash,\n"
        "# not by date: fixture drift is minimal, so there is no expiry.\n"
    )
    return header + "\n".join(scalars) + "\n" + "\n".join(tables) + "\n"


def describe_or_absent(calibration: CalibrationSet | None) -> str:
    """One startup line, whether or not a calibration exists."""
    if calibration is None:
        return (
            "EIS calibration: none — using configured estimates (flagged unmeasured). "
            "Run commissioning to measure the fixture: short blank → load blank → "
            "reference capacitor, in that order of value per hour of bench time."
        )
    return calibration.describe()
