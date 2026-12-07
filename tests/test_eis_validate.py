"""The runner: hold gates, acquisition sequence, persistence, resume, mock.

Every path here goes through the mock. Nothing in this file actuates anything.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from softae.server.base_instrument import BaseInstrument, InstrumentState
from softae.tools import eis_validate as V
from softae.tools import eis_validate_hold as H
from softae.tools import eis_validate_mock as M
from softae.tools import eis_validate_narrate as N
from softae.tools import eis_validate_report as R
from softae.tools import eis_validate_trend as T
from tests.project_guard import EMPTY_VALUES, exit_code, install_store_guard

# ── The canned fit ───────────────────────────────────────────────────────────
#
# Almost every test in this file is about plumbing -- which channel drops out,
# what the console says, which row reaches the store -- and pays a real circuit
# fit per channel per round for the privilege. Under the shipped
# `[eis] engine = "gated"` one `analyze_spectrum` costs 0.3-59 s on a real
# spectrum and ~0.3 s on these synthetic ones, so the file spent minutes
# re-deriving numbers it designed itself.
#
# **The fixture delegates rather than blankets.** It answers only where it can
# prove which R1 the spectrum was built from, and hands everything else to the
# real function. A canned fitter that answers every question is a fitter that
# quietly answers a different one (`SUBAGENT_RULES.md` §3.1), so the two routes
# in are both provenance, not guesswork:
#
#   1. the mock's own register -- `MockRig.designed_r1`, exact, drift included;
#   2. the ideal-Debye invariant of `_sweep_at`, which is an algebraic identity
#      rather than an estimate.
#
# Anything else -- a perturbed tail, an open arc, an empty object, a real stored
# sweep -- delegates. `test_the_canned_fit_delegates_rather_than_blanketing` is
# what keeps that true, and `real_fit` is the opt-out for the tests that are
# about the fitter itself.

#: Spread of `(Z'^2 + Z''^2) / Z'` above which a spectrum is not an ideal Debye
#: arc. `_sweep_at` measures 5.5e-16; the scattering fixture 0.50; a MockRig
#: sweep 2.67. Fourteen orders of margin, so the cut is not delicate.
_DEBYE_INVARIANT_TOL = 1e-9


def _debye_r1(eis):
    """`R` for an ideal `R0=0` Debye arc, or `None` if that is not what this is.

    `Z = R / (1 + j w t)` gives `|Z|^2 / Z' = R` at **every** point, so the
    spread of that quantity across the sweep is both the estimate and the proof
    that the estimate applies.
    """
    try:
        z_real = np.asarray(eis.z_real, dtype=float)
        z_imag_neg = np.asarray(eis.z_imag_neg, dtype=float)
    except Exception:
        return None
    if z_real.size < 3 or not np.all(np.isfinite(z_real)) or np.any(z_real <= 0):
        return None
    k = (z_real ** 2 + z_imag_neg ** 2) / z_real
    median = float(np.median(k))
    if not (math.isfinite(median) and median > 0):
        return None
    if (float(k.max()) - float(k.min())) / median > _DEBYE_INVARIANT_TOL:
        return None
    return median


def _eis_from_columns(columns, channel=18):
    """The mock's `[f, |Z|, phase, Z', -Z'']` array as production builds it.

    `eis_validate.acquire` is the only place this normally happens, so a test
    holding raw columns has to go the same way round or it is asserting on a
    different object than the harness sees.
    """
    from softae.analysis.eis_data import EISResult

    return EISResult.from_raw(columns, channel=channel, eis_params={})


def _canned_report(eis, r1_ohms, model_name):
    """A real `SpectrumReport`, not a mock: `record_fit` still has to serialise it."""
    from softae.analysis.circuit_fitting import FitResult
    from softae.analysis.eis.arc import annotate_arc_closure
    from softae.analysis.eis.report import SpectrumReport

    n_points = int(np.asarray(eis.frequency, dtype=float).size)
    fit = FitResult(
        model_name=str(model_name),
        parameters=np.asarray([float(r1_ohms)], dtype=float),
        R0=0.0, R1=float(r1_ohms), R0_guess=0.0, R1_guess=float(r1_ohms),
        z_indices=[0],
        success=True, error_msg="",
        n_points_used=n_points, n_points_dropped=0,
    )
    # The REAL closure, off the real spectrum: the consensus rule reads
    # `arc_state`, and a canned one would make those tests assert on this
    # fixture's opinion instead of on the arc.
    annotate_arc_closure(fit, eis)
    # `SigmaReport()`'s default is already `mode="unavailable"`, which is what
    # the real route produces here (`cell=None`) -- so it is left alone.
    return SpectrumReport(engine="canned", fit=fit, fitter="canned")


@pytest.fixture(autouse=True)
def canned_fit(request, monkeypatch):
    """Answer with the designed R1 where it is known; delegate where it is not.

    **Rule 3 governs the register path too, and it has to.** A register hit says
    which R1 the mock *designed*, not that the model can represent it: a well
    commanded to a high apex is designed at 72 ohm against `simpleSalt`'s 100 ohm
    floor, and the real route answers 136 ohm there. Canning on the register alone
    would hand the settle gate a successful fit at a resistance the model
    forbids -- the railing case, wearing a fitted basis -- so a register value
    that is non-finite or inside the bound delegates exactly like an open arc.

    `SOFTAE_CANNED_FIT=0` in the environment turns the whole fixture off, so the
    file can be run against the real fitter end to end. That is not a
    convenience: a fixture that cannot be switched off is a fixture nobody can
    check, and the before/after cost figures for this change were taken by
    running the same selection twice across exactly that switch.

    The register is cleared on teardown either way -- including for `real_fit`
    tests, which never install the patch -- so it cannot grow across a session or
    carry one test's spectra into the next.
    """
    disabled = (os.environ.get("SOFTAE_CANNED_FIT") == "0"
                or request.node.get_closest_marker("real_fit") is not None)
    if not disabled:
        import softae.analysis.eis.engine as engine

        real = engine.analyze_spectrum

        def analyze(eis_result, *, model_name="simpleSalt", **kwargs):
            from softae.analysis.eis.arc import CLOSED, arc_closure

            r1 = M.MockRig.designed_r1(eis_result)
            if r1 is not None and not _representable(r1, model_name):
                # Designed below what the model can hold: the route's answer and
                # the register's are different numbers, and the route's is the
                # one under test.
                return real(eis_result, model_name=model_name, **kwargs)
            if r1 is None:
                r1 = _debye_r1(eis_result)
                if r1 is None:
                    return real(eis_result, model_name=model_name, **kwargs)
                # An arc still rising at the sweep floor is the case the real
                # route refuses on, and refusing is a fitter's judgement.
                closure = arc_closure(eis_result.frequency,
                                      eis_result.z_imag_neg,
                                      getattr(eis_result, "phase", None))
                if closure.state != CLOSED:
                    return real(eis_result, model_name=model_name, **kwargs)
                if not _representable(r1, model_name):
                    return real(eis_result, model_name=model_name, **kwargs)
            return _canned_report(eis_result, r1, model_name)

        monkeypatch.setattr(engine, "analyze_spectrum", analyze)
    try:
        yield
    finally:
        M.MockRig.clear_designed_r1()


def _representable(r1_ohms, model_name):
    """Finite, and clear of the model's `R1` floor.

    Railing is the route's judgement, so a fixture must never simulate a fit that
    comes to rest on -- or under -- a bound. The margin is an order of magnitude
    rather than the bound itself: a fit approaching the floor is already the
    thing `_demote_if_railed` exists to catch.
    """
    from softae.analysis.equilibration import r1_lower_bound_ohms

    try:
        value = float(r1_ohms)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(value) and value > 0):
        return False
    try:
        lower = float(r1_lower_bound_ohms(str(model_name)))
    except Exception:
        return True
    return value > lower * 10.0


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _args(tmp_path, **overrides):
    argv = [
        "run", "--channels", overrides.pop("channels", "18,19,20"),
        "--rh-setpoint-pct", "30", "--temp-setpoint-c", "25",
        "--validation-name", overrides.pop("name", "t"),
        "--project", str(tmp_path), "--mock", "--min-treatment", "1",
        "--drift-check", str(overrides.pop("drift_check", 1)),
    ]
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return V.build_parser().parse_args(argv)


def _run_subparser():
    """The `run` subparser itself, for tests that assert on its flag surface."""
    import argparse

    parser = V.build_parser()
    sub = [a for a in parser._actions
           if isinstance(a, argparse._SubParsersAction)][0]
    return sub.choices["run"]


def _run_parser_help():
    return _run_subparser().format_help()


def _manager(apexes=None, drift=0.0):
    from softae.drivers.factory import create_manager

    manager = create_manager(mock=True)
    M.install_fast_conditions(manager)
    M.install_mock_picos(manager, M.MockRig(
        apex_hz=dict(apexes or {}), default_apex_hz=30.0,
        drift_decades_per_hour=drift, virtual_s_per_sweep=60.0))
    return manager


def _context(tmp_path, manager, plan):
    from softae.core.data_store import DataStore

    store = DataStore(tmp_path)
    run_id = store.start_run("eis_validate", mode="validation")
    return V.RunContext(
        plan=plan, manager=manager, data_store=store, run_id=run_id,
        run_dir=Path(store.project_dir) / "runs" / run_id)


def _plan(tmp_path, **overrides):
    return V.build_plan(_args(tmp_path, **overrides))


def _rows(tmp_path, name="t", *, include_settle=False):
    """The rows a READER sees. `include_settle` asks for the gate's own sweeps.

    Settle sweeps are persisted and tagged, and every reader excludes them by
    default -- so a test counting *what was written to the store* has to ask for
    them, while a test counting *what the reporter reads* must not.
    """
    db = R.resolve_db(Path(tmp_path))
    return (R.load_records(db, name, include_settle=include_settle)
            if db.exists() else [])


# ── H-series: hold and safety ────────────────────────────────────────────────

def test_thermal_confirmation_is_required_and_typed(tmp_path, monkeypatch, capsys):
    """`confirm_thermal` is the gate that bites; `y` is not `yes`."""
    from softae.tools.equilibration import CONFIRM_WORD

    assert CONFIRM_WORD == "yes"
    plan = _plan(tmp_path)
    projection = H.project(plan)

    calls = []
    real = V._confirm

    import softae.tools.equilibration as EQ
    monkeypatch.setattr(EQ, "input", lambda *_a: calls.append("asked") or "y",
                        raising=False)
    monkeypatch.setattr(
        EQ, "confirm_thermal",
        lambda config, *, assume_yes=False, reader=None, **kw:
            True if assume_yes else (reader or (lambda _p: ""))("?") == "yes")
    assert real(plan, projection, assume_yes=True) is True

    monkeypatch.undo()
    from softae.workflows.equilibration import EquilibrationConfig

    config = EquilibrationConfig(channels=[18], temperatures_C=[25.0])
    assert EQ.confirm_thermal(config, reader=lambda _p: "y") is False
    assert EQ.confirm_thermal(config, reader=lambda _p: "yes") is True
    capsys.readouterr()


def test_arming_assert_is_called_even_though_it_is_a_noop_here(tmp_path, monkeypatch):
    """Pins the finding, so a later reader does not delete the call as dead code.

    ``MOTION_INSTRUMENTS`` never matches a temp/RH/EIS manager, so the assert
    returns an empty list and blocks nothing -- which is exactly why the typed
    thermal confirmation exists. Both facts are asserted together.
    """
    from softae.core.hardware_safety import MOTION_INSTRUMENTS

    assert MOTION_INSTRUMENTS == ("stage", "syringe", "piezo")
    seen = []
    import softae.core.hardware_safety as HS

    monkeypatch.setattr(
        HS, "assert_hardware_armed",
        lambda manager, action="": seen.append(action) or [])
    V.cmd_run(_args(tmp_path, dry_run=True))
    # dry-run exits before arming; the real path is covered by the run below.
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "arm",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    assert seen and "18" in seen[-1]


def test_approach_timeout_refuses_to_start(tmp_path, monkeypatch):
    """`reached=False` is a disqualification here, not a result. No sweep is taken."""
    import softae.workflows.equilibration as EQ
    from softae.workflows.equilibration import ApproachOutcome

    attempts = []

    def _never(read_pv, target, *, axis, **kw):
        attempts.append(axis)
        return ApproachOutcome(axis=axis, target=target, reached=False,
                               elapsed_s=1.0, pv_final=99.0, n_samples=1)

    monkeypatch.setattr(EQ, "approach_setpoint", _never)
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "to",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_FAILED
    assert attempts == ["temperature", "temperature"]     # exactly one retry
    assert _rows(tmp_path, "to") == []


def test_mock_run_commands_the_rh_loop_before_the_temperature_approach(
        tmp_path, monkeypatch):
    """`--mock` collapses the PACING, never the sequence.

    The overlap is degenerate under the mock -- `FastMockRHController` advances
    per read and nothing reads RH during the heat -- so a mock run cannot show
    the saving. It can and must show that the same early `start` ran on the same
    code path, with no branch on `plan.mock` anywhere near it.

    **The probe moved, and the claim did not.** It used to be "`rh.start`
    precedes the FIRST `temp.get_pv`", which worked only while the first PV read
    was the approach's own. Proposal B takes one read BEFORE any write, so an
    unreachable setpoint is refused with nothing commanded on either axis -- so
    the first read is now that pre-flight one, and the approach's polling starts
    after it. The assertion is therefore against the approach's reads rather
    than against every read: exactly one may precede `rh.start`, and it must be a
    read rather than a write.
    """
    order: list[str] = []
    real_start = M.FastMockRHController.start
    real_pv = M.FastMockTempController.get_pv
    real_sp = M.FastMockTempController.write_sp

    monkeypatch.setattr(M.FastMockRHController, "start",
                        lambda self: order.append("rh.start") or real_start(self))
    monkeypatch.setattr(
        M.FastMockTempController, "get_pv",
        lambda self, n_avg=1: order.append("temp.get_pv") or real_pv(self, n_avg))
    monkeypatch.setattr(
        M.FastMockTempController, "write_sp",
        lambda self, value: order.append("temp.write_sp") or real_sp(self, value))

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "ovl",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK

    # One read, then the heater write, then the loop -- and only then the
    # approach's own polling. The heater write stays AHEAD of `rh.start` so the
    # state a rejected RH setpoint leaves is byte-for-byte what it was.
    assert order[:3] == ["temp.get_pv", "temp.write_sp", "rh.start"]
    # The loop is live before the approach's own polling, which is the claim.
    assert order.count("temp.get_pv") > 1
    assert order.index("rh.start") < order.index("temp.get_pv", 1)


def test_mock_run_reports_a_nonzero_lead_for_the_rh_axis(tmp_path):
    """The virtual clock is what makes the mock's degenerate overlap measurable.

    `--mock` hands `approach_condition` a `VirtualClock` that advances only when
    the code under it waits, so the temperature approach's simulated seconds are
    real seconds of lead -- which is how `lead_s` gets exercised at all without
    a rig, and how a regression that reset it to zero would be caught.
    """
    from softae.core.campaign_events import read_events

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "led",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    run_dir = next((Path(tmp_path) / "runs").iterdir())
    events, _cursor = read_events(run_dir)
    approach = {e["axis"]: e for e in events
                if e["type"] == "progress" and e["phase"] == "approach"}
    assert approach["temperature"]["lead_s"] == 0.0
    assert approach["rh"]["lead_s"] > 0.0


def test_temperature_refusal_releases_the_rh_loop_and_still_parks(
        tmp_path, monkeypatch):
    """Failure independence, end to end: the loop is down and the park still runs.

    The temperature arm refuses with the humidifier already driving. Before this
    change there was nothing to release; now the arm that started it early takes
    it down, and `cmd_run`'s `finally` parks on top of that as it always did.

    The release is a DRY PURGE, so `safe_dry` is the spy: an assertion on
    `safe_off` would still pass through the fallback chain while proving the
    opposite of what this test names.
    """
    import softae.core.safe_park as SP
    import softae.workflows.equilibration as EQ
    from softae.workflows.equilibration import ApproachOutcome

    parks, dried = [], []
    monkeypatch.setattr(SP, "safe_park",
                        lambda manager, **kw: parks.append(kw) or _ParkResult())
    monkeypatch.setattr(M.FastMockRHController, "safe_dry",
                        lambda self: dried.append(self._setpoint))
    monkeypatch.setattr(
        EQ, "approach_setpoint",
        lambda read_pv, target, *, axis, **kw: ApproachOutcome(
            axis=axis, target=target, reached=False, elapsed_s=1.0,
            pv_final=99.0, n_samples=1))

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "rel",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_FAILED
    # Released by the approach itself -- at the run's own setpoint, so it is the
    # loop this run started that came down.
    assert dried == [30.0]
    # The park behind it asks for nothing: since the ruling of 2026-08-24 every
    # park dry-purges, so there is no argument left to carry and no way for the
    # park to re-zero the axis the release just dried. This assertion has now
    # been all three things -- `is False` when `_release_rh` was the only opt-in,
    # `is True` when orderly exits opted in, and absent now that the choice is
    # gone. `_release_rh` remains necessary regardless: under `--end-state hold`
    # there is no park behind it at all.
    assert parks and parks[-1]["retract_head"] is None
    assert "rh_dry_purge" not in parks[-1]
    assert _rows(tmp_path, "rel") == []


def test_temperature_refusal_releases_the_rh_loop_under_end_state_hold(
        tmp_path, monkeypatch):
    """The path with no park behind it -- the reason the release exists at all.

    And the reason the release is a dry purge rather than a zero: nothing else
    runs after this, so whatever it leaves on the wire is what the chamber gets.
    """
    import softae.core.safe_park as SP
    import softae.workflows.equilibration as EQ
    from softae.workflows.equilibration import ApproachOutcome

    parks, dried = [], []
    monkeypatch.setattr(SP, "safe_park",
                        lambda manager, **kw: parks.append(kw) or _ParkResult())
    monkeypatch.setattr(M.FastMockRHController, "safe_dry",
                        lambda self: dried.append(self._setpoint))
    monkeypatch.setattr(
        EQ, "approach_setpoint",
        lambda read_pv, target, *, axis, **kw: ApproachOutcome(
            axis=axis, target=target, reached=False, elapsed_s=1.0,
            pv_final=99.0, n_samples=1))

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "hld",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--end-state", "hold"]) == V.EXIT_FAILED
    # Twice, and both at the run's own setpoint: the release, then the `hold`
    # branch's own dry purge. Idempotent to the same end state, and the second
    # is not redundant -- it is the one that runs on the exits where no approach
    # ever refused, and it is what stops `disconnect_all` writing a zero.
    assert dried == [30.0, 30.0]
    assert parks == []                    # and no park was performed


def test_the_unmocked_release_really_reaches_the_mock_drivers_dry_purge(
        tmp_path, monkeypatch):
    """The same path with **nothing** patched over the driver.

    The two tests above spy by replacing `safe_dry`, which proves the call is
    made but not that the shipped implementation does anything. This one lets
    `MockRHController.safe_dry` run and reads the duty it left behind -- the
    assertion a no-op mock could not satisfy.
    """
    import softae.core.safe_park as SP
    import softae.workflows.equilibration as EQ
    from softae.workflows.equilibration import ApproachOutcome

    seen: list = []
    # The park is stubbed only so it cannot overwrite the duty afterwards; it is
    # also how this test gets a handle on the run's own manager.
    monkeypatch.setattr(SP, "safe_park",
                        lambda manager, **kw: seen.append(manager) or _ParkResult())
    monkeypatch.setattr(
        EQ, "approach_setpoint",
        lambda read_pv, target, *, axis, **kw: ApproachOutcome(
            axis=axis, target=target, reached=False, elapsed_s=1.0,
            pv_final=99.0, n_samples=1))

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "dry",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_FAILED

    assert seen, "the park never ran, so this test proved nothing"
    rh = seen[-1].get("rh_controller")
    assert rh._duty == pytest.approx(0.01)
    assert rh._running is False
    assert rh._setpoint == 0.0


@pytest.mark.parametrize("verdict", ["ceiling", "not_evaluable"])
def test_settle_ceiling_refuses_to_start(verdict):
    """The campaign path records these and continues; this harness refuses."""
    outcome = H.SettleOutcome(verdict, n_rounds=9, elapsed_s=5400.0)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(outcome)
    assert verdict in str(excinfo.value)


def test_settle_off_withholds_the_outcome(tmp_path, capsys):
    """Allowed, but never a silent proceed: rows carry `disabled`."""
    H.assert_settle_licensed(H.SettleOutcome("disabled", 0, 0.0))
    assert "WITHHELD" in capsys.readouterr().out

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "off",
                   "--project", str(tmp_path), "--mock", "--settle", "off",
                   "--min-treatment", "1", "--drift-check", "0"]) == V.EXIT_OK
    rows = _rows(tmp_path, "off")
    assert rows and all(r.hold_certified == "disabled" for r in rows)
    payload = R.generate(R.resolve_db(Path(tmp_path)), "off", min_treatment=1)
    assert payload["outcome"] == R.OUTCOME_WITHHELD


def test_hold_fault_parks_and_exits_nonzero(tmp_path, monkeypatch):
    from softae.errors import SafetyError

    parks = []
    import softae.core.safe_park as SP

    monkeypatch.setattr(SP, "safe_park", lambda manager, **kw:
                        parks.append(kw) or _ParkResult())
    monkeypatch.setattr(H.HoldWatch, "poll",
                        lambda self: (_ for _ in ()).throw(
                            SafetyError("temperature ran away")))
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "fault",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_FAILED
    assert parks and parks[-1]["retract_head"] is None


def test_keyboard_interrupt_parks_with_retract_head_none(tmp_path, monkeypatch):
    """`retract_head=None`: absent an operator, add no motion to an unknown."""
    parks = []
    import softae.core.safe_park as SP

    monkeypatch.setattr(SP, "safe_park", lambda manager, **kw:
                        parks.append(kw) or _ParkResult())
    monkeypatch.setattr(H.HoldWatch, "poll",
                        lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "kbd",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_INTERRUPTED
    assert len(parks) == 1 and parks[0]["retract_head"] is None


def test_end_state_parks_by_default_and_hold_does_not(tmp_path, monkeypatch):
    parks = []
    import softae.core.safe_park as SP

    monkeypatch.setattr(SP, "safe_park", lambda manager, **kw:
                        parks.append(kw) or _ParkResult())
    base = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--project", str(tmp_path), "--mock",
            "--min-treatment", "1", "--drift-check", "0"]
    assert V.main(base + ["--validation-name", "p"]) == V.EXIT_OK
    assert len(parks) == 1
    assert V.main(base + ["--validation-name", "h", "--end-state", "hold"]) == V.EXIT_OK
    assert len(parks) == 1                                  # unchanged


# ── End-of-run humidifier end state ──────────────────────────────────────────

def _capture_manager(monkeypatch) -> list:
    """Keep the manager `cmd_run` actually built, so a test can read the rig.

    Nothing is replaced -- `create_manager` still returns exactly what it
    returns. It is the only handle on the run's own instruments that does not
    require stubbing the park under test.
    """
    import softae.drivers.factory as FA

    real, seen = FA.create_manager, []

    def _create(*args, **kwargs):
        manager = real(*args, **kwargs)
        seen.append(manager)
        return manager

    monkeypatch.setattr(FA, "create_manager", _create)
    return seen


def _park_spy(monkeypatch) -> list:
    parks: list = []
    import softae.core.safe_park as SP

    monkeypatch.setattr(SP, "safe_park",
                        lambda manager, **kw: parks.append(kw) or _ParkResult())
    return parks


def test_end_state_park_leaves_the_humidifier_dry_on_an_orderly_exit(
        tmp_path, monkeypatch):
    """An end-of-run park leaves dry gas flowing, not both valves shut.

    Duty 0 is the firmware's auto-shutoff -- both Aalborg valves closed -- so a
    zeroing park threw away the descent the run had just paid hours for.

    **Read after `main` returns, which is after `disconnect_all`.** Nothing is
    patched over the driver and nothing over the park: a spy on a call name would
    pass against a no-op, and this is the duty the Trinket would be sitting at.
    """
    seen = _capture_manager(monkeypatch)
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "ord",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    assert seen, "the run built no manager, so this test proved nothing"
    rh = seen[-1].get("rh_controller")
    assert rh._duty == pytest.approx(0.01)     # out_min -- dry air, still flowing
    assert rh._duty != 0.0                     # NOT the firmware's valve shutoff


def test_end_state_park_leaves_the_humidifier_dry_on_a_fault_exit_too(
        tmp_path, monkeypatch):
    """**Inverts** the former `test_end_state_park_keeps_duty_zero_on_a_fault_exit`.

    That test pinned the opposite: a fault-class park kept duty 0, on the earlier
    operator ruling that an exit leaving gas flowing for ~25 s is not a safety
    stop. **Operator ruling 2026-08-24 reversed it** -- dry gas carries very
    little volatile species, so the flow is not the hazard the old rule took it
    for, while duty 0 collapses the chamber to room RH on every fault, including
    the ones an operator clears a minute later.

    It is kept as its own test rather than folded into the orderly one because
    the fault path is the half whose *behaviour* actually changed, and because
    the two reach the same `finally` by different routes.
    """
    seen = _capture_manager(monkeypatch)
    monkeypatch.setattr(H.HoldWatch, "poll", lambda self:
                        (_ for _ in ()).throw(RuntimeError("bus died")))
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "flt",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_FAILED
    assert seen, "the run built no manager, so this test proved nothing"
    rh = seen[-1].get("rh_controller")
    assert rh._duty == pytest.approx(0.01)
    assert rh._duty != 0.0


def test_the_end_of_run_park_asks_for_no_humidifier_end_state(
        tmp_path, monkeypatch):
    """This call site passes no humidifier end state, because none exists.

    `rh_dry_purge` is now gone from `safe_park` entirely -- it spent one commit
    accepted-and-ignored, purely so the GUI call sites could drop it without a
    `TypeError`, and was deleted once they had. A kwarg re-added here would
    therefore raise, on the park path of all places, so the absence is pinned
    rather than assumed.
    """
    parks = _park_spy(monkeypatch)
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "noflag",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    assert parks, "the run parked nothing, so this test proved nothing"
    assert "rh_dry_purge" not in parks[-1]
    assert parks[-1]["retract_head"] is None


def test_end_state_hold_leaves_the_humidifier_dry_commanded_not_zeroed(
        tmp_path, monkeypatch):
    """The duty on the wire after the process is done with the port.

    **Read after `main` returns, which is after `disconnect_all`** -- that is
    the whole assertion. `AsyncRHController.disconnect` calls `_stop_pid_loop()`,
    whose thread-exit write commands duty 0, so a `hold` branch that merely
    printed something different would still hand the chamber a valve shutoff.
    `safe_dry` stops the loop itself, so `disconnect` finds it stopped and
    writes nothing over the dry duty.

    Nothing is patched over the driver and nothing is patched over the park: a
    spy on a call name would pass against a no-op, and this is the number the
    Trinket would actually be sitting at.
    """
    seen = _capture_manager(monkeypatch)
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "hdt",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0", "--end-state", "hold"]) == V.EXIT_OK
    assert seen, "the run built no manager, so this test proved nothing"
    rh = seen[-1].get("rh_controller")
    assert rh._duty == pytest.approx(0.01)     # out_min -- dry air, still flowing
    assert rh._duty != 0.0                     # NOT the firmware's valve shutoff
    assert rh._running is False
    assert rh._setpoint == 0.0


def test_end_state_hold_message_states_nothing_false(tmp_path, monkeypatch,
                                                     capsys):
    """The sentence it replaces was half true, which is worse than wholly wrong.

    *"the heater and humidifier are STILL DRIVEN"* -- temperature really does
    hold, so the operator had no reason to disbelieve the other half, and the
    humidifier was being shut off by `disconnect_all` one line later.

    The cited hand-off is **parsed by `env_hold`'s own parser**, not merely
    matched as a substring: a message that told the operator to run an invented
    flag inside a ~25 s window is the same class of defect as the sentence
    being replaced.
    """
    from softae.tools import env_hold as EH

    _capture_manager(monkeypatch)
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "hmsg",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0", "--end-state", "hold"]) == V.EXIT_OK
    out = capsys.readouterr().out

    assert "STILL DRIVEN" not in out
    assert "TEMPERATURE HOLDS" in out
    assert "HUMIDITY DOES NOT HOLD" in out
    # No exiting process can hold RH, and the message says so rather than
    # implying this one does.
    assert "no exiting process can make it" in out

    cited = next(line.strip() for line in out.splitlines()
                 if "env_hold hold" in line)
    assert cited.startswith(f"python -m {EH.MODULE} hold ")
    argv = cited.split()[3:]
    parsed = EH.build_parser().parse_args(argv)
    assert parsed.rh == 30.0 and parsed.execute is True and parsed.yes is True


def test_rh_approach_timeout_default_is_not_the_shipped_1800(tmp_path):
    """Pins the divergence AND its reason, so nobody 'fixes' it back."""
    from softae.workflows.equilibration import DEFAULT_RH_APPROACH_TIMEOUT_S

    assert DEFAULT_RH_APPROACH_TIMEOUT_S == 1800.0
    assert H.DEFAULT_RH_APPROACH_TIMEOUT_S == 5400.0
    plan = _plan(tmp_path)
    assert plan.rh_approach_timeout_s == 5400.0
    text = H.render_projection(plan, H.project(plan))
    assert "5000 s" in text and "1800 s" in text


class TestApproachOverlap:
    """The RH loop is commanded with the heat; RH ARRIVAL is still judged after it.

    Two things used to be welded together and are now separate: **when the loop
    starts actuating** and **when arrival is judged**. Everything in this class
    pins one side of that seam, because collapsing them again in either direction
    is a silent change -- one costs 13 minutes a run, the other accepts an RH
    reading against a floor that is about to move.
    """

    def _rig(self, log, *, rh_pv=30.0, temp_pv=25.0):
        """A manager whose two controllers record every call, in order."""

        class _Temp:
            def write_sp(self, value):
                log.append(("temp.write_sp", value))

            def get_pv(self, _channel=1):
                log.append(("temp.get_pv",))
                return temp_pv

        class _RH:
            # The report attributes the real driver publishes. Present on the
            # double because `_release_rh` reads them, and a double missing them
            # would exercise a different branch than production does.
            last_safe_dry_error = ""
            last_safe_dry_duty = 0.01

            def set_setpoint(self, value):
                log.append(("rh.set_setpoint", value))

            def start(self):
                log.append(("rh.start",))

            def stop(self):
                log.append(("rh.stop",))

            def safe_off(self):
                log.append(("rh.safe_off",))

            def safe_dry(self):
                log.append(("rh.safe_dry",))

            def get_H(self):
                log.append(("rh.get_H",))
                return rh_pv

        instruments = {H.TEMP_CONTROLLER: _Temp(), H.RH_CONTROLLER: _RH()}

        class _Manager:
            def get(self, name):
                return instruments[name]

        return _Manager()

    def _fake_approach(self, log, clock, *, reached=("temperature", "rh"),
                       cost_s=None):
        """Stands in for the shared `approach_setpoint`, on a virtual clock."""
        from softae.workflows.equilibration import ApproachOutcome

        costs = {"temperature": 600.0, "rh": 60.0}
        costs.update(cost_s or {})

        def _fake(read_pv, target, *, axis, instrument, tolerance, timeout_s,
                  poll_interval_s=30.0, sleep=None, now=None, **_kw):
            log.append(("judge", axis, float(timeout_s)))
            pv = read_pv()
            clock.t += costs[axis]
            return ApproachOutcome(axis=axis, target=target,
                                   reached=axis in reached,
                                   elapsed_s=costs[axis], pv_final=pv,
                                   n_samples=1)

        return _fake

    def _run(self, tmp_path, monkeypatch, log, clock, **kw):
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock, **kw))
        return H.approach_condition(self._rig(log), _plan(tmp_path),
                                    sleep=clock.sleep, now=clock)

    # -- the loop starts early -------------------------------------------------

    def test_approach_condition_rh_setpoint_written_before_temperature_judged(
            self, tmp_path, monkeypatch, capsys):
        """The whole point: the humidifier is working while the block heats."""
        log, clock = [], H.VirtualClock()
        self._run(tmp_path, monkeypatch, log, clock)
        capsys.readouterr()

        names = [entry[0] for entry in log]
        assert names.index("rh.set_setpoint") < names.index("judge")
        assert names.index("rh.start") < names.index("judge")
        # And it is the run's own target, not some inherited one.
        assert ("rh.set_setpoint", 30.0) in log

    def test_approach_condition_temperature_setpoint_is_still_written_first(
            self, tmp_path, monkeypatch, capsys):
        """`set_setpoint` can refuse an over-max target; the heater write leads.

        A rejected RH setpoint must leave exactly the state it left before --
        heater commanded, loop never started -- only ~13 min sooner.
        """
        log, clock = [], H.VirtualClock()
        self._run(tmp_path, monkeypatch, log, clock)
        capsys.readouterr()

        names = [entry[0] for entry in log]
        assert names.index("temp.write_sp") < names.index("rh.set_setpoint")

    # -- arrival is still judged after temperature -----------------------------

    def test_approach_condition_rh_arrival_is_judged_only_after_temperature(
            self, tmp_path, monkeypatch, capsys):
        """The evidence-backed ordering, unchanged: no RH PV is graded early.

        The attainable RH floor RISES with temperature, so an RH reading accepted
        before the block is hot is accepted against a floor about to move.
        """
        log, clock = [], H.VirtualClock()
        reports = self._run(tmp_path, monkeypatch, log, clock)
        capsys.readouterr()

        assert [r.axis for r in reports] == ["temperature", "rh"]
        judged = [entry[1] for entry in log if entry[0] == "judge"]
        assert judged == ["temperature", "rh"]
        # Not one RH reading is taken for grading before temperature is judged.
        names = [entry[0] for entry in log]
        assert names.index("rh.get_H") > names.index("temp.get_pv")

    # -- what `elapsed_s` means ------------------------------------------------

    def test_approach_report_elapsed_s_is_the_judged_window_not_the_lead(
            self, tmp_path, monkeypatch, capsys):
        """`elapsed_s` is the window the timeout bounds; the lead is beside it.

        The rejected alternative -- starting the RH timeout clock at the setpoint
        write -- would charge up to 3600 s of temperature attempts against a
        5400 s budget calibrated from a descent measured *at* temperature, and
        would refuse an RH approach that was descending exactly as measured.
        """
        log, clock = [], H.VirtualClock()
        temp, rh = self._run(tmp_path, monkeypatch, log, clock)
        capsys.readouterr()

        # `elapsed_s` is untouched by `--approach-dwell-s`, and that is the whole
        # point of giving the dwell its own field: the number the timeout bounds
        # and the number the operator reads stay the same clock.
        assert temp.elapsed_s == pytest.approx(600.0)
        assert temp.dwell_s == pytest.approx(600.0)        # the default dwell
        assert temp.lead_s == 0.0 and temp.driven_s == pytest.approx(1200.0)
        # The RH loop ran for the whole heat -- INCLUDING the temperature dwell,
        # which is real time the humidifier spent under command -- and none of it
        # is charged to the judged window.
        assert rh.elapsed_s == pytest.approx(60.0)
        assert rh.lead_s == pytest.approx(1200.0)
        assert rh.dwell_s == pytest.approx(600.0)
        assert rh.driven_s == pytest.approx(1860.0)

    def test_one_in_band_poll_is_not_an_arrival(self, tmp_path, monkeypatch,
                                                capsys):
        """`approach_setpoint` returns on the FIRST sample inside tolerance.

        A PV crossing the band on its way somewhere else produces exactly that
        sample, so "reached" has meant "was briefly here". `--approach-dwell-s`
        is the second half of an arrival: the axis has to still be there.

        A SECONDARY safeguard, and the docstring says so -- it would not have
        caught 2026-09-13, where RH was in band from the first poll and then
        wandered for ~70 min. That shape is the RH preroll's.
        """
        log, clock = [], H.VirtualClock()
        # A rig whose temperature walks straight out of the band once the
        # approach has declared victory, which is the shape under test.
        walked = {"n": 0}

        class _Drifting:
            def write_sp(self, value):
                log.append(("temp.write_sp", value))

            def get_pv(self, _channel=1):
                walked["n"] += 1
                log.append(("temp.get_pv",))
                return 25.0 if walked["n"] <= 2 else 40.0

        rig = self._rig(log)
        instruments = {H.TEMP_CONTROLLER: _Drifting(),
                       H.RH_CONTROLLER: rig.get(H.RH_CONTROLLER)}
        rig.get = instruments.__getitem__

        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))
        with pytest.raises(H.RefuseToStart, match="would not HOLD"):
            H.approach_condition(rig, _plan(tmp_path), sleep=clock.sleep,
                                 now=clock)
        out = capsys.readouterr().out

        assert "LEFT THE BAND" in out
        assert "one in-band poll was not an arrival" in out
        # An axis that enters the band and walks straight out of it is retried on
        # what is LEFT of the budget, not on a fresh copy of it: 1800, then 1800
        # minus the 630 s the first cycle cost, then minus the second's. The run
        # refuses when the budget is gone -- not after an arbitrary two breaks,
        # which is what refused 20260914T005931Z after 7 min of 5400 s.
        assert [e for e in log if e[0] == "judge"] == [
            ("judge", "temperature", 1800.0),
            ("judge", "temperature", 1170.0),
            ("judge", "temperature", 540.0)]

        # ...and `--approach-dwell-s 0` restores the first-in-band-poll
        # behaviour exactly, which is what makes the flag a decision rather than
        # a fact of life.
        clock2 = H.VirtualClock()
        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock2))
        reports = H.approach_condition(
            self._rig(log), _plan(tmp_path, approach_dwell_s=0),
            sleep=clock2.sleep, now=clock2)
        capsys.readouterr()
        assert all(r.reached and r.dwell_s == 0.0 for r in reports)

    # -- a broken dwell costs TIME, not an attempt ----------------------------

    def test_approach_a_broken_dwell_retries_on_the_remaining_budget(
            self, tmp_path, monkeypatch, capsys):
        """**The v4 defect.** A break used to spend one of two attempts.

        `20260914T005931Z` refused after 7 min quoting "two attempts of 5400 s",
        having made no attempt longer than a few minutes: the RH loop overshoots
        on restart and limit-cycles, so two breaks a few minutes apart consumed
        the whole policy while the budget sat untouched. A break is *got there,
        then wandered off* -- it costs the time it took, and the approach is
        re-entered on what is left.

        The rig here breaks the dwell once and then holds, which is the shape the
        old code could not survive twice and the new code survives indefinitely.
        """
        log, clock = [], H.VirtualClock()
        reads = {"n": 0}

        class _Blip:
            def write_sp(self, value):
                log.append(("temp.write_sp", value))

            def get_pv(self, _channel=1):
                # 1 = the pre-flight read, 2 = the first approach's own, 3 = the
                # first dwell poll (out of band), and in band from there on.
                reads["n"] += 1
                log.append(("temp.get_pv",))
                return 40.0 if reads["n"] == 3 else 25.0

        rig = self._rig(log)
        instruments = {H.TEMP_CONTROLLER: _Blip(),
                       H.RH_CONTROLLER: rig.get(H.RH_CONTROLLER)}
        rig.get = instruments.__getitem__

        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))
        temp, _rh = H.approach_condition(rig, _plan(tmp_path),
                                         sleep=clock.sleep, now=clock)
        out = capsys.readouterr().out

        assert "LEFT THE BAND" in out
        assert temp.reached and temp.attempts == 2
        # THE CLAIM: the retry was handed 1170 s -- 1800 minus the 600 s the
        # first approach spent plus the 30 s the broken dwell spent -- and NOT a
        # second full 1800 s bound.
        assert [e for e in log if e[0] == "judge" and e[1] == "temperature"] == [
            ("judge", "temperature", 1800.0), ("judge", "temperature", 1170.0)]
        # `elapsed_s` still counts only the judged windows; the broken dwell and
        # the held one are both dwell, which is the split `dwell_s` exists for.
        assert temp.elapsed_s == pytest.approx(1200.0)
        assert temp.dwell_s == pytest.approx(630.0)

    def test_approach_a_dwell_exhaustion_refusal_quotes_what_actually_happened(
            self, tmp_path, monkeypatch, capsys):
        """Never "two attempts of {timeout_s} s" when no attempt ran that long.

        The v4 refusal quoted 5400 s having spent ~400, and the operator read it
        as a chamber that could not get there in ninety minutes. The elapsed, the
        break count and the PV extremes are what the next person needs.

        The OTHER refusal -- the axis that never arrived at all -- is unchanged,
        and asserted here beside it so a future edit cannot quietly merge them.
        """
        log, clock = [], H.VirtualClock()
        walked = {"n": 0}

        class _Drifting:
            def write_sp(self, value):
                log.append(("temp.write_sp", value))

            def get_pv(self, _channel=1):
                walked["n"] += 1
                log.append(("temp.get_pv",))
                return 25.0 if walked["n"] <= 2 else 40.0

        rig = self._rig(log)
        instruments = {H.TEMP_CONTROLLER: _Drifting(),
                       H.RH_CONTROLLER: rig.get(H.RH_CONTROLLER)}
        rig.get = instruments.__getitem__

        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))
        with pytest.raises(H.RefuseToStart) as excinfo:
            H.approach_condition(rig, _plan(tmp_path), sleep=clock.sleep,
                                 now=clock)
        capsys.readouterr()
        text = str(excinfo.value)

        assert "3 dwell break(s) across 3 approach(es)" in text
        assert "1890 s spent against a 1800 s budget" in text
        assert "600 s within 2 of 25" in text          # what the dwell asked for
        assert "the PV at the breaks ran 40 to 40" in text
        # The false claim, gone: no attempt ran anywhere near the bound.
        assert "two attempts of" not in text

        # ...and the axis that genuinely never arrived still refuses in exactly
        # the words it always did.
        log2, clock2 = [], H.VirtualClock()
        with pytest.raises(H.RefuseToStart) as missed:
            self._run(tmp_path, monkeypatch, log2, clock2, reached=("rh",))
        capsys.readouterr()
        assert str(missed.value).startswith(
            "temperature never reached 25 within 2 after two attempts of "
            "1800 s (last PV 25)")

    def test_approach_the_rh_dwell_is_judged_against_the_stability_band(
            self, tmp_path, monkeypatch, capsys):
        """RH only, and the WIDER of the two bands -- never the narrower.

        A run configured with `--rh-stability-pct 3.0` has told the settle gate
        what the room does. Judging its approach dwell against `--rh-tolerance-pct
        2.0` makes that 3.0 unreachable: the approach refuses before the gate it
        feeds ever runs, which is `20260914T005931Z`. Temperature has no
        stability-band analogue and its dwell is untouched.
        """
        seen: list[tuple[str, float]] = []
        real_hold = H._hold_in_band

        def _spy(read_pv, target, tolerance, dwell_s, *, axis, **kw):
            seen.append((axis, float(tolerance)))
            return real_hold(read_pv, target, tolerance, dwell_s, axis=axis, **kw)

        monkeypatch.setattr(H, "_hold_in_band", _spy)
        log, clock = [], H.VirtualClock()
        # The room sits 2.5 %RH off the setpoint: OUTSIDE the 2.0 approach band
        # and inside the 3.0 stability band the run was configured with.
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))
        _temp, rh = H.approach_condition(
            self._rig(log, rh_pv=32.5), _plan(tmp_path, rh_stability_pct=3.0),
            sleep=clock.sleep, now=clock)
        capsys.readouterr()

        assert seen == [("temperature", 2.0), ("rh", 3.0)]
        assert rh.reached and rh.dwell_s == pytest.approx(600.0)

        # Positive control: the SAME room with the gate off falls back to the
        # approach band, breaks the dwell, and spends the budget refusing.
        seen.clear()
        log2, clock2 = [], H.VirtualClock()
        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log2, clock2))
        with pytest.raises(H.RefuseToStart, match="rh reached 30 but would not"):
            H.approach_condition(
                self._rig(log2, rh_pv=32.5),
                _plan(tmp_path, rh_stability_pct=0), sleep=clock2.sleep,
                now=clock2)
        capsys.readouterr()
        assert seen[-1] == ("rh", 2.0)

    def test_approach_rh_dwell_tolerance_never_narrows_the_approach_band(
            self, tmp_path):
        """`max`, not the stability band outright.

        An operator who widens `--rh-tolerance-pct` past the stability band has
        said something about the approach, and the dwell must not silently
        tighten back onto the narrower number.
        """
        assert H._rh_dwell_tolerance(
            _plan(tmp_path, rh_stability_pct=3.0)) == 3.0
        assert H._rh_dwell_tolerance(
            _plan(tmp_path, rh_stability_pct=1.0)) == 2.0
        # `0` is the gate OFF, which arrives as `None` -- not a zero-width band.
        off = _plan(tmp_path, rh_stability_pct=0)
        assert off.rh_stability_pct is None
        assert H._rh_dwell_tolerance(off) == 2.0

    def test_approach_condition_rh_timeout_is_not_reduced_by_the_lead(
            self, tmp_path, monkeypatch, capsys):
        """The bound handed to the shared unit is the plan's, undiminished."""
        log, clock = [], H.VirtualClock()
        plan = _plan(tmp_path)
        self._run(tmp_path, monkeypatch, log, clock)
        capsys.readouterr()

        bounds = {axis: value for _kind, axis, value in
                  (e for e in log if e[0] == "judge")}
        assert bounds["rh"] == plan.rh_approach_timeout_s == 5400.0
        assert bounds["temperature"] == plan.temp_approach_timeout_s

    # -- failure independence --------------------------------------------------

    def test_approach_condition_temperature_refusal_releases_the_rh_loop(
            self, tmp_path, monkeypatch, capsys):
        """The arm that opened the loop early closes it when nothing will judge it.

        `safe_dry`, not `safe_off` and certainly not `stop`. `stop` can return
        cleanly having sent nothing when the PID thread is wedged. `safe_off`
        writes duty 0, which the Trinket treats as a shutoff of BOTH valves, so
        the chamber this run just spent the whole heat drying goes straight back
        to room RH — and under `--end-state hold` there is no park behind this to
        do anything about it.
        """
        log, clock = [], H.VirtualClock()
        with pytest.raises(H.RefuseToStart) as excinfo:
            self._run(tmp_path, monkeypatch, log, clock, reached=("rh",))
        capsys.readouterr()

        assert ("rh.safe_dry",) in log
        assert ("rh.safe_off",) not in log
        assert ("rh.stop",) not in log
        # Exactly one bounded retry, and the RH axis is never judged.
        assert [e[1] for e in log if e[0] == "judge"] == [
            "temperature", "temperature"]
        assert "temperature never reached" in str(excinfo.value)

    def test_approach_condition_release_says_which_end_state_it_left(
            self, tmp_path, monkeypatch, capsys):
        """A dry purge deliberately leaves the device commanded, so the console
        has to say so — and say it as a success, not as a humidifier nobody
        managed to turn off. Under `--end-state hold` this line is the only
        report there is."""
        log, clock = [], H.VirtualClock()
        with pytest.raises(H.RefuseToStart):
            self._run(tmp_path, monkeypatch, log, clock, reached=("rh",))
        out = capsys.readouterr().out

        assert "DRY PURGE at duty 0.01" in out
        assert "deadman shuts both valves" in out
        assert "FAILED" not in out

    def test_approach_condition_release_reports_a_dry_purge_that_failed(
            self, tmp_path, monkeypatch, capsys):
        """The genuine failure path still reads as a failure."""
        log, clock = [], H.VirtualClock()
        manager = self._rig(log)
        rh = manager.get(H.RH_CONTROLLER)
        monkeypatch.setattr(type(rh), "last_safe_dry_error",
                            "port went away", raising=False)
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock, reached=()))
        with pytest.raises(H.RefuseToStart):
            H.approach_condition(manager, _plan(tmp_path),
                                 sleep=clock.sleep, now=clock)
        out = capsys.readouterr().out

        assert "DRY-PURGE PARK FAILED: port went away" in out

    def test_approach_condition_release_falls_back_when_there_is_no_safe_dry(
            self, tmp_path, monkeypatch, capsys):
        """An older driver still gets taken down — just to the zeroed state.

        Proves the fallback chain is reachable rather than decorative, and that
        the dry-purge narration stays silent when no dry purge happened.
        """
        log, clock = [], H.VirtualClock()
        manager = self._rig(log)
        monkeypatch.delattr(type(manager.get(H.RH_CONTROLLER)), "safe_dry")
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock, reached=()))
        with pytest.raises(H.RefuseToStart):
            H.approach_condition(manager, _plan(tmp_path),
                                 sleep=clock.sleep, now=clock)
        out = capsys.readouterr().out

        assert ("rh.safe_off",) in log
        assert "DRY PURGE" not in out

    def test_approach_condition_temperature_refusal_omits_a_lead_it_never_had(
            self, tmp_path, monkeypatch, capsys):
        """Temperature is judged from its own write, so it has no head start.

        The lead clause is conditional rather than always-printed for exactly
        this reason: a temperature refusal claiming a head start would be a
        falsehood about which axis was given time.
        """
        log, clock = [], H.VirtualClock()
        with pytest.raises(H.RefuseToStart) as excinfo:
            self._run(tmp_path, monkeypatch, log, clock, reached=())
        capsys.readouterr()
        # Temperature refuses first, and it had no head start of its own.
        assert "head start" not in str(excinfo.value)
        assert "already driving" not in str(excinfo.value)

    def test_approach_condition_rh_refusal_leaves_the_loop_as_it_always_did(
            self, tmp_path, monkeypatch, capsys):
        """The asymmetry is deliberate: only the NEW exposure is closed here.

        An RH refusal reaches the same park it always reached, with the loop in
        the same state the sequential form left it in. Closing it here too would
        be an unrelated behaviour change riding along with this one.
        """
        log, clock = [], H.VirtualClock()
        with pytest.raises(H.RefuseToStart) as excinfo:
            self._run(tmp_path, monkeypatch, log, clock,
                      reached=("temperature",))
        capsys.readouterr()

        assert ("rh.safe_dry",) not in log
        assert ("rh.safe_off",) not in log
        assert ("rh.stop",) not in log
        # The lead IS named, because it changes what the refusal means. 20 min,
        # not 10: the loop drove through the temperature DWELL as well as the
        # temperature approach, and both are real time under command.
        assert "already driving for 20 min" in str(excinfo.value)

    def test_approach_condition_release_failure_does_not_mask_the_refusal(
            self, tmp_path, monkeypatch, capsys):
        """A humidifier that cannot be zeroed must not become a different error."""
        log, clock = [], H.VirtualClock()
        manager = self._rig(log)
        rh = manager.get(H.RH_CONTROLLER)
        monkeypatch.setattr(type(rh), "safe_dry",
                            lambda self: (_ for _ in ()).throw(
                                OSError("serial port vanished")), raising=False)
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock, reached=()))
        with pytest.raises(H.RefuseToStart):
            H.approach_condition(manager, _plan(tmp_path),
                                 sleep=clock.sleep, now=clock)
        capsys.readouterr()

    # -- narration -------------------------------------------------------------

    def test_approach_condition_reports_each_setpoint_write_to_the_observer(
            self, tmp_path, monkeypatch, capsys):
        """The write is a distinct fact from the arrival, and fires before it."""
        log, clock = [], H.VirtualClock()
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))
        H.approach_condition(self._rig(log), _plan(tmp_path),
                             sleep=clock.sleep, now=clock,
                             on_command=lambda axis, target:
                                 log.append(("commanded", axis, target)))
        capsys.readouterr()

        commanded = [(axis, target) for kind, axis, target in
                     (e for e in log if e[0] == "commanded")]
        assert commanded == [("temperature", 25.0), ("rh", 30.0)]
        names = [entry[0] for entry in log]
        assert names.index("commanded") < names.index("judge")

    def test_approach_condition_observer_failure_never_fails_the_approach(
            self, tmp_path, monkeypatch, capsys):
        """`_observe`'s guarantee, at the newest hook: monitoring never refuses."""
        log, clock = [], H.VirtualClock()
        import softae.workflows.equilibration as EQ

        monkeypatch.setattr(EQ, "approach_setpoint",
                            self._fake_approach(log, clock))

        def _boom(_axis, _target):
            raise OSError("no space left on device")

        reports = H.approach_condition(self._rig(log), _plan(tmp_path),
                                       sleep=clock.sleep, now=clock,
                                       on_command=_boom)
        capsys.readouterr()
        assert [r.axis for r in reports] == ["temperature", "rh"]

    # -- the projection --------------------------------------------------------

    def test_render_projection_declares_the_overlap_without_promising_a_saving(
            self, tmp_path):
        """The operator types `yes` against this table; it must not over-claim."""
        plan = _plan(tmp_path)
        text = H.render_projection(plan, H.project(plan))

        assert "commanded with temperature" in text
        assert "BOTH SETPOINTS ARE COMMANDED AT THE START" in text
        assert "judged only AFTER temperature is satisfied" in text
        assert "projects no saving" in text
        # The bounds themselves are untouched -- the timeout still starts when
        # judging starts, so the printed ceilings still mean what they meant.
        assert f"{plan.rh_approach_timeout_s / 60:.0f} min" in text
        assert text.isascii()


def test_warn_excursion_stamps_only_the_rows_inside_the_window(tmp_path):
    manager = _manager()
    plan = _plan(tmp_path)
    ctx = _context(tmp_path, manager, plan)
    ctx.watch = H.HoldWatch(manager=manager, plan=plan)

    ctx.watch.excursion = False
    V.measure_reference(ctx, 18, R.ARM_REFERENCE)
    ctx.watch.excursion = True
    V.measure_reference(ctx, 19, R.ARM_REFERENCE)

    stamps = {r.channel: r.hold_excursion for r in _rows(tmp_path)}
    assert stamps == {18: False, 19: True}


def test_hold_watch_grades_rh_by_state_not_by_object_identity(tmp_path):
    """`classify_rh_hold` returns a verdict OBJECT; comparing it to the string
    constant is always unequal and would mark every poll an excursion."""
    manager = _manager()
    plan = _plan(tmp_path)
    watch = H.HoldWatch(manager=manager, plan=plan)
    for _ in range(4):
        watch.poll()
    assert watch.excursion is False


def test_too_few_channels_is_refused_before_anything_is_heated(tmp_path):
    """The settle criterion needs 3 participating channels; 2 can never certify.

    Caught at plan time rather than after the full --settle-max-hold-s, which
    would otherwise be 90 minutes at temperature ending in a refusal that names
    the wrong cause.
    """
    from softae.analysis.equilibration import DEFAULT_SETTLE_MIN_CHANNELS

    assert DEFAULT_SETTLE_MIN_CHANNELS == 3
    with pytest.raises(H.RefuseToStart):
        H.validate_plan(_plan(tmp_path, channels="18,19"))
    H.validate_plan(_plan(tmp_path, channels="18,19,20"))
    off = _plan(tmp_path, channels="18,19")
    off.settle = False
    H.validate_plan(off)                       # --settle off is the stated escape

    assert V.main(["run", "--channels", "18,19", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "few",
                   "--project", str(tmp_path), "--mock"]) == V.EXIT_FAILED
    assert _rows(tmp_path, "few") == []


def test_a_setpoint_at_the_park_temperature_is_unheated_and_needs_no_tolerance(
        tmp_path, capsys):
    """**UNHEATED is a condition, not a failed approach.**

    This rig has a heater and no chiller, and its park setpoint (10 C) is below
    any ambient it has been in. So `--temp-setpoint-c 10` is not a target the
    chamber approaches; it is the instruction *stop heating*, and whatever
    ambient gives is the condition. The tool had no vocabulary for it: the
    approach judged 10 C against a ~28 C PV, could never be satisfied, and the
    only way past was `--tolerance-c 20` -- which widens the same band for a
    genuine over-temperature excursion, on the gate that is the last thing
    between the operator and a heater.

    `--tolerance-c` stays 2.0. What changed is that 10 C no longer needs 20 C of
    it to be reachable.
    """
    from softae.core.campaign_events import read_events
    from softae.core.safe_park import DEFAULT_SAFE_TEMP_C

    assert DEFAULT_SAFE_TEMP_C == 10.0
    plan = _plan(tmp_path, temp_setpoint_c=DEFAULT_SAFE_TEMP_C)
    assert plan.unheated is True
    assert plan.tolerance_c == 2.0, "the tolerance is NOT what was widened"
    assert plan.as_dict()["unheated"] is True
    assert _plan(tmp_path).unheated is False       # 25 C is an ordinary target

    # `confirm_thermal`'s banner says THIS DRIVES THE STAGE HEATER TO 10 C, which
    # is false when nothing is driven -- and it is the last screen before an
    # unattended run. Corrected through the existing `plan_overrides` channel,
    # with no change to that shared function's signature.
    assert V._confirm(plan, H.project(plan), assume_yes=True) is True
    banner = capsys.readouterr().out
    assert "NOTHING DRIVES THE HEATER" in banner
    assert "whatever ambient gives" in banner
    assert V._confirm(_plan(tmp_path), H.project(_plan(tmp_path)),
                      assume_yes=True) is True
    assert "NOTHING DRIVES THE HEATER" not in capsys.readouterr().out

    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "10", "--validation-name", "cold",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    out = capsys.readouterr().out
    assert "temperature UNHEATED" in out
    # Satisfied at the FIRST finite PV: nothing was waited for, and the approach
    # is recorded as the zero-length judgement it was.
    run_dir = next((Path(tmp_path) / "runs").iterdir())
    events, _cursor = read_events(run_dir)
    started = [e for e in events if e["type"] == "run_started"][0]
    approach = {e["axis"]: e for e in events
                if e["type"] == "progress" and e["phase"] == "approach"}

    assert started["unheated"] is True
    assert approach["temperature"]["elapsed_s"] == 0.0
    assert _rows(tmp_path, "cold"), "an unheated run still measures"


def test_a_setpoint_below_ambient_but_above_park_is_refused_before_anything_is_heated(
        tmp_path, monkeypatch):
    """The half that is still a refusal, and it is refused BEFORE the write.

    A setpoint the chamber cannot fall to and which is not the heater-off
    instruction either is unreachable on this rig, and the operator's answer is
    a number rather than a wider tolerance. The PV is read before
    `temp.write_sp`, so nothing has been commanded on either axis when this
    fires.
    """
    from softae.core.safe_park import DEFAULT_SAFE_TEMP_C

    wrote: list[float] = []
    monkeypatch.setattr(M.FastMockTempController, "write_sp",
                        lambda self, value: wrote.append(float(value)))
    # The mock starts at 22 C; 15 C is 7 C below it and 5 C above the park.
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "15", "--validation-name", "chill",
                   "--project", str(tmp_path), "--mock",
                   "--min-treatment", "1"]) == V.EXIT_FAILED

    assert wrote == [], "the setpoint was written before the refusal"
    assert _rows(tmp_path, "chill") == []
    refusal = H.unreachable_setpoint_refusal(
        _plan(tmp_path, temp_setpoint_c=15.0), 22.0)
    assert "heater and no chiller" in refusal
    assert f"at or below {DEFAULT_SAFE_TEMP_C:g} C to run UNHEATED" in refusal
    # Silent in the three cases it must be: unheated, within tolerance, and a
    # setpoint ABOVE the PV, which is what a heater is for.
    for plan, pv in ((_plan(tmp_path, temp_setpoint_c=10.0), 22.0),
                     (_plan(tmp_path, temp_setpoint_c=21.0), 22.0),
                     (_plan(tmp_path, temp_setpoint_c=40.0), 22.0),
                     (_plan(tmp_path, temp_setpoint_c=15.0), float("nan"))):
        assert H.unreachable_setpoint_refusal(plan, pv) == ""


def test_an_unheated_hold_watch_grades_against_ambient_not_against_the_setpoint(
        tmp_path):
    """**Found while building B, and it would have made B unusable.**

    `HoldWatch` compares the temperature PV to `plan.temp_setpoint_c` with its
    own fault band of 5 C -- a band `--tolerance-c` never touched. Under an
    unheated setpoint the chamber sits 15-20 C above it by design, so the watch
    would have raised a sustained-excursion `SafetyError` on the first poll of
    the measurement block, reporting the requested condition as a fault.

    Disabling the axis was rejected: an unheated run still has a temperature and
    a room that warms 6 C overnight has moved the condition whether or not
    anything drove it. The reference becomes this run's own first reading, so the
    claim weakens from "held its target" to "held where it started" -- the only
    claim an unheated run was entitled to -- and stays a real gate.
    """
    manager = _manager()
    cold = H.HoldWatch(manager=manager, plan=_plan(tmp_path, temp_setpoint_c=10.0))
    for _ in range(6):
        cold.poll()                                # would raise on the setpoint

    assert cold.ambient_baseline_c is not None
    assert cold.ambient_baseline_c > 15.0, "the mock sits at ambient, not at 10"
    assert cold.excursion is False
    # A heated run is untouched: the setpoint is still what it is graded against.
    warm = H.HoldWatch(manager=_manager(), plan=_plan(tmp_path))
    warm.poll()
    assert warm.ambient_baseline_c is None


# ── P-series: populations and the arc-capture watch ──────────────────────────

def test_ok_cells_are_always_reference_valid(tmp_path):
    """Falls out for free: `ok` needs a decade below the apex on the BASELINE."""
    plan = _plan(tmp_path)
    assert plan.baseline_ok_hz > plan.ref_close_hz
    assert plan.baseline_ok_hz == pytest.approx(64.75, rel=1e-6)
    assert plan.ref_close_hz == pytest.approx(13.51, rel=1e-6)


def test_population_partition_matches_the_apex_windows(tmp_path):
    plan = _plan(tmp_path)
    assert H.classify_apex(5.0, plan) == R.UNRESOLVED
    assert H.classify_apex(30.0, plan) == R.TREATMENT
    assert H.classify_apex(200.0, plan) == R.CONTROL
    assert H.classify_apex(float("nan"), plan) == R.UNRESOLVED


def test_arc_capture_watch_stops_below_min_treatment(tmp_path):
    """Stop and ask, BEFORE any reference sweep -- not 40 minutes to INSUFFICIENT."""
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "thin",
                   "--project", str(tmp_path), "--mock",
                   "--mock-apex-hz", "5",             # everything UNRESOLVED
                   "--min-treatment", "6"]) == V.EXIT_FAILED
    assert _rows(tmp_path, "thin") == []


def test_apex_histogram_comes_from_the_settle_rounds(tmp_path):
    """No extra sweeps: the histogram is built from spectra already being taken."""
    manager = _manager({18: 5.0, 19: 30.0, 20: 200.0})
    plan = _plan(tmp_path, channels="18,19,20")
    ctx = _context(tmp_path, manager, plan)

    sweeps = []

    def _measure(channel):
        sweeps.append(channel)
        return V._settle_sweep(ctx, channel)

    clock = H.VirtualClock()
    outcome = H.settle_phase(manager, plan, _measure, sleep=clock.sleep,
                             now=clock, min_hold_first_s=0.0)
    assert outcome.certified
    assert outcome.projected == {R.UNRESOLVED: 1, R.TREATMENT: 1, R.CONTROL: 1}
    # Every sweep taken was a settle round's; none was extra, and none persisted.
    assert len(sweeps) == 3 * outcome.n_rounds
    assert _rows(tmp_path) == []


# ── S-series: what the settle gate says while it is holding ──────────────────
#
# Two live attempts (2026-08-20) died in this gate having acquired no spectrum
# at all -- 1 h 44 m to `ceiling`, then 64 min interrupted at a spread of 0.48 --
# and afterwards neither could be diagnosed. The histogram printed only on
# success, the console line named no channel and no threshold, and the rounds
# reached no file. Everything below is about the diagnosis, not the gate: the
# criterion itself is unchanged and `test_settle_deviations_agree_with_the_gates
# _own_maximum` is what says so.

#: Stray capacitance of the synthetic arc, in farads. Inside `simpleSalt`'s own
#: `C0` bounds (1e-11 .. 5e-9) so the model can represent the spectrum exactly,
#: which is what makes the fitted `R1` reproducible to ~1 % of the value asked
#: for. See `_sweep_at`.
_SWEEP_C0_F = 1e-9


def _sweep_at(r_ohms: float):
    """A Debye semicircle built from *r_ohms*. **How close the FIT lands depends
    on the engine, and the old "~2 %" here was never true of both.**

    Measured 2026-09-14 on the values this file actually uses, fitted `R1`
    against the `r_ohms` asked for:

    ==========  =================  ================
    `r_ohms`    `engine=legacy`    `engine=gated`
    ==========  =================  ================
    1e4         -1.1 %             -0.08 %
    2.6e4       -0.4 %             -0.23 %
    4e6         **-20.2 %**        -0.90 %
    5.3e6       **-17.3 %**        -0.64 %
    ==========  =================  ================

    So a test must not assert a fitted `R1` against `r_ohms` on a tolerance
    tighter than the engine in force. What *is* exact, on every value and
    independent of any fitter, is the invariant `(Z'^2 + Z''^2) / Z' = r_ohms`
    at every point -- which is what `_debye_r1` reads and why the canned fit can
    reproduce this fixture to 1e-9 without fitting anything.

    `_round_fit` fits the circuit model now rather than reading `z_real[-1]`, so
    the smallest object that makes one channel's sigma controllable is a spectrum
    `simpleSalt` can actually represent -- `R0 - CPE0 - p(R1, C0)` with `R0 = 0`
    -- on the shipped `Quick` grid. The arc closes well inside that grid, which
    is what keeps the fit reproducible; an arc that does NOT close is the case
    `test_round_fit_an_unfittable_spectrum_*` exercises deliberately.

    **Values are ohms and are ~10 kOhm rather than ~100.** `simpleSalt`'s R1
    lower bound *is* 100 Ohm, so a series written there either rails on it or is
    refused by the fitter outright -- which is real behaviour, pinned by
    `test_settle_phase_a_railed_fit_is_excluded_*`, and not what a test about
    which channel is worst wants to be measuring.
    """
    from types import SimpleNamespace

    freq = np.geomspace(200_000.0, 6.475, 27)
    tau = float(r_ohms) * _SWEEP_C0_F
    z = float(r_ohms) / (1.0 + 1j * 2.0 * np.pi * freq * tau)
    return SimpleNamespace(frequency=freq, z_real=z.real, z_imag_neg=-z.imag,
                           phase=np.degrees(np.angle(z)))


def _scripted_settle(tmp_path, series, *, tol_rel=None, **overrides):
    """Run `settle_phase` over a scripted per-channel R series. No rig, no sleep.

    *tol_rel* goes in through the real `--settle-tol-rel` flag rather than onto
    the plan object, so a test that asserts on the band is asserting on the whole
    path an operator actually uses.
    """
    flags = {} if tol_rel is None else {"settle_tol_rel": tol_rel}
    plan = _plan(tmp_path, channels=",".join(str(c) for c in series), **flags)
    plan.settle_max_hold_s = 270.0                 # four rounds at 90 s
    rounds = {"n": -1}

    def measure(channel):
        if channel == plan.channels[0]:
            rounds["n"] += 1
        values = series[channel]
        return _sweep_at(values[min(rounds["n"], len(values) - 1)])

    clock = H.VirtualClock()
    return plan, H.settle_phase(_manager(), plan, measure, sleep=clock.sleep,
                                now=clock, min_hold_first_s=0.0, **overrides)


def test_settle_line_names_the_quantity_the_threshold_and_the_worst_channel(
        tmp_path, capsys):
    """`spread 0.130` was read as %RH, and 1.0 was nearly typed as the tolerance.

    1.0 is 100 % relative deviation -- a film whose conductivity doubled between
    rounds, accepted. So the line names the quantity, carries its threshold
    beside it in the same unit, and identifies the one cell holding the gate:
    `settle_check` takes the MAX across channels, so a single bad cell blocks all
    fifteen and used to do it anonymously.
    """
    _plan_used, outcome = _scripted_settle(tmp_path, {
        18: [10_000.0], 19: [10_000.0], 20: [10_000.0, 10_000.0, 13_000.0]})
    line = [ln for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("[settle] round 3")][0]

    assert not outcome.certified                   # ch20 moved 17 %; 10 % is the tol
    assert "sigma drift" in line and "%RH" in line
    assert "(tol 10.00%)" in line
    assert "worst ch20" in line
    # The same units as the tolerance. 16.67 % is the ratio 10 k -> 13 k itself,
    # and under `engine = gated` that is also what the FITTED route reports: an
    # ideal Debye arc is answered by the canned fit (`report.engine == "canned"`,
    # exact to rel 1e-9 -- see `test_canned_fit_reproduces_the_designed_*`), so
    # the fit's own bias is zero here and cancels nothing because there is
    # nothing to cancel. Under the retired `legacy` engine `simpleSalt` recovered
    # 9893 / 12916 from this arc and the line read 16.92 %.
    #
    # So this literal no longer DISCRIMINATES fitted-from-raw -- both routes give
    # 16.67 % on this fixture. It is pinned here only as the drift figure the
    # line must carry in the tolerance's units. The claim that the gate reads the
    # fitted R1 rather than the raw low-frequency point is carried by
    # `test_round_fit_a_scattering_raw_point_settles_on_the_fitted_basis`, whose
    # fixture scatters only the sweep tail and so separates the two by ~10x.
    assert " 16.67%" in line
    assert "spread 0.130" not in line              # the old, unitless, anonymous form


def test_the_round_line_prints_the_rh_spread_beside_the_median_and_the_band(
        tmp_path, capsys):
    """The SPREAD is the quantity the gate judges; the median is not.

    Until this line the round printed the median alone and the spread reached
    only the `settle_round` payload -- so the stream, and nothing a person
    watching a 98-minute hold could see. All three numbers now sit together, in
    the same unit, which is `--settle-tol-rel`'s own lesson applied to the other
    axis.
    """
    _plan_used, _outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]})
    rounds = [ln for ln in capsys.readouterr().out.splitlines()
              if ln.startswith("[settle] round")]

    assert rounds
    assert all("(spread" in ln and "%RH" in ln for ln in rounds)
    # The band beside the achieved value, so neither can be read without the
    # other. 1.50 is the shipped default and this run did not change it.
    assert all("/ 1.50)" in ln for ln in rounds)


def test_rh_stability_off_is_stamped_on_every_round_rather_than_omitted(tmp_path):
    """`null` must mean OFF, and never be spelled like "the band was satisfied".

    `_rate_payload`'s own rule, in the RH axis: a key that disappears when the
    gate is off is indistinguishable, to every reader of the stream, from a key
    that was never written -- and 3.1(a) is the failure shape where "unknown"
    and "checked and clean" share a token. So the key is stamped on EVERY round
    under both settings, and its value is what differs.
    """
    board = _partitionable_board(rounds=4)
    on_payloads, off_payloads = [], []
    _survivor_settle(tmp_path, board, rounds=4, on_round=on_payloads.append)
    _survivor_settle(tmp_path, board, rounds=4, on_round=off_payloads.append,
                     rh_stability_pct=0)

    assert on_payloads and off_payloads
    assert all(p["rh_stability_pct"] == pytest.approx(1.5) for p in on_payloads)
    assert all("rh_stability_pct" in p for p in off_payloads)
    assert all(p["rh_stability_pct"] is None for p in off_payloads)
    # ...and the round line says `off` rather than printing a number nobody set.
    assert all("rh_spread_pct" in p for p in off_payloads)


def test_a_window_held_by_a_moving_room_says_so_on_the_round_it_holds(
        tmp_path, monkeypatch, capsys):
    """**An addition, not a citation: this reason reached no console, ever.**

    The reason string prints under `if not check.evaluable`, and
    `_apply_rh_clause` clears `settled` while leaving `evaluable` TRUE -- so a
    window blocked by the RH clause took the one branch that prints nothing.
    Rounds 3, 5, 6 and 7 of 20260913T171305Z printed `-> not yet` and no reason,
    and `RH_MOVED` appears zero times anywhere in `softae.tools`.

    Here sigma is flat -- the film is still -- and the room walks 20 -> 26 %RH,
    which is exactly the case the two diagnoses want opposite responses to.
    """
    from softae.analysis.equilibration import RH_MOVED

    walk = iter([20.0, 22.0, 24.0, 26.0, 26.0, 26.0, 26.0, 26.0])
    monkeypatch.setattr(M.FastMockRHController, "get_H",
                        lambda self: next(walk, 26.0))
    payloads = []
    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]},
        on_round=payloads.append)
    lines = capsys.readouterr().out.splitlines()
    held = [ln for ln in lines if "MOVING ROOM" in ln]
    judged = [p for p in payloads if p["evaluable"]]

    # The gate did refuse on the room, and the sigma criterion had said yes.
    assert judged and any(RH_MOVED in p["reason"] for p in judged)
    assert not outcome.certified
    assert held, "the reason reached the payload and not the console"
    assert "WOULD have certified but for the room" in held[0]
    # Named as a SPREAD judged against itself, so nobody reaches for the flag
    # that cannot touch it.
    assert "--rh-tolerance-pct cannot touch it" in held[0]
    assert "--rh-stability-pct 1.5" in held[0]
    # ...and the window stayed EVALUABLE, which is why the existing print could
    # never have carried it.
    assert all(p["evaluable"] for p in judged if RH_MOVED in p["reason"])


def test_settle_deviations_agree_with_the_gates_own_maximum(tmp_path):
    """The per-channel numbers are `settle_check`'s arithmetic, restated.

    `SettleCheck` exposes the max and not the channel that produced it, and
    `analysis/equilibration.py` is shared with the equilibration workflow -- so
    the deviations are computed here instead. This is the test that keeps the
    restatement honest: same window, same participants, same number on top.
    """
    from softae.analysis.equilibration import RoundFit, settle_check

    window = [
        [RoundFit(18, 0.010, 100.0), RoundFit(19, 0.020, 50.0),
         RoundFit(20, 0.0100, 100.0)],
        [RoundFit(18, 0.010, 100.0), RoundFit(19, 0.021, 47.6),
         RoundFit(20, 0.0100, 100.0)],
        [RoundFit(18, 0.010, 100.0), RoundFit(19, 0.019, 52.6),
         RoundFit(20, 0.0077, 130.0)],
    ]
    check = settle_check(window)
    deviations = H.settle_deviations(window, check.participating)

    assert sorted(deviations) == check.participating == [18, 19, 20]
    assert max(deviations, key=deviations.__getitem__) == 20
    assert max(deviations.values()) == pytest.approx(check.max_deviation_rel)
    assert deviations[18] == pytest.approx(0.0)
    # A channel the gate excluded carries no deviation: participation is exactly
    # the guarantee that every round of the window has a finite sigma.
    absent = [[RoundFit(18, None, None)] + r[1:] for r in window]
    assert 18 not in H.settle_deviations(absent, settle_check(
        absent).participating)


def test_settle_phase_endorsement_is_announced_at_the_first_judged_window(
        tmp_path, capsys):
    """`SettleTracker.endorsement` has existed since the criterion did and this
    module -- the ONE consumer that refuses on a ceiling -- never called it.

    So the harness that stops a run for "the material never settled" was also
    the one that never asked whether any hold length could have cleared the
    tolerance it was holding to. Announced at the first judged window, and once:
    a line every round is a line nobody reads.
    """
    payloads: list[dict] = []
    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]},
        on_round=payloads.append)
    announced = [ln for ln in capsys.readouterr().out.splitlines()
                 if ln.startswith("[settle] tolerance")]

    assert len(announced) == 1 and "ACHIEVABLE" in announced[0]
    # Before a window exists the question has no answer, and that is recorded as
    # an absence rather than as a pass.
    assert payloads[0]["tolerance_achievable"] is None
    judged = [p for p in payloads if p["evaluable"]]
    assert judged and judged[0]["tolerance_achievable"] is True
    assert "noise floor" in judged[0]["endorsement"]
    assert judged[0]["noise_floor_rel"] == pytest.approx(0.0)
    assert outcome.tolerance_achievable is True and outcome.endorsement


def test_settle_phase_announces_the_smallest_band_this_window_could_certify(
        tmp_path, capsys):
    """The rate criterion's half of `_announce_endorsement`, and it was missing.

    `rate_check` has always computed `_reference_half_width` -- what a cell at
    the board's MEDIAN residual could have certified over this window -- and
    spent it inside `_channel_rate` on a `rate_span_too_short` verdict that never
    left the function. So a run could hold to its ceiling against a band its own
    observation could not resolve, report `rate_undetectable` on every quiet
    cell, and say nothing about which of the two it was.

    Announced ONCE here rather than once per round: the floor barely moves over a
    uniformly paced hold, so the thing worth announcing is the COMPARISON, and
    that boolean is constant across this board's three judged windows.
    """
    payloads = []
    _plan_used, outcome = _survivor_settle(
        tmp_path, _noisy_board(), settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, on_round=payloads.append)
    out = capsys.readouterr().out
    announced = [ln for ln in out.splitlines() if "rate FLOOR" in ln]
    judged = [p for p in payloads if "rate_settled" in p]

    assert len(announced) == 1, "sticky: announced on change, not every round"
    assert len(judged) >= 3, "the board must produce several judged windows"
    # The floor reaches the STREAM too, on every judged round -- without it the
    # run that asked "is this band achievable here?" cannot answer it from its
    # own record, which is what made 2026-09-13 unre-scorable.
    assert all(p["reference_half_width_dec_per_h"] > 0 for p in judged)
    assert outcome.reference_half_width_dec_per_h == pytest.approx(
        judged[-1]["reference_half_width_dec_per_h"], rel=1e-3)
    # ...and the announcement quotes it, with the span it was measured over and
    # a band derived from this board rather than hardcoded.
    assert f"{outcome.reference_half_width_dec_per_h:.4f} dec/h" in out
    assert f"{outcome.rate_span_s:.0f} s window" in out
    suggestion = H.suggested_rate_tol_dec_per_h(
        outcome.reference_half_width_dec_per_h)
    assert f"--settle-rate-tol-dec-per-h {suggestion:g}" in out
    # The instruction is a longer ROUND PERIOD, never more rounds: SE falls
    # linearly in the span and only as sqrt(k) in the count, and the rate window
    # is a count over a fixed cadence.
    assert "falls linearly in span and only as sqrt(k) in round count" in out


def test_a_rate_band_below_the_windows_floor_warns_under_both_and_refuses_under_rate(
        tmp_path, capsys):
    """The split, and it is about ROUTING POWER rather than about severity.

    Under plain `both` the rate is explicitly a SHADOW -- deviation routes -- so
    ending the run on it would be the "routing power on the strength of an
    argument" that mode exists to prevent. Under `rate` it already routes, and
    under `both --survivors on` it already decides the partition, so refusing
    there is not new power: it is the same power exercised before the ceiling is
    spent rather than after.
    """
    tiny = {"settle_rate_tol_dec_per_h": 0.001}

    _plan_used, outcome = _survivor_settle(
        tmp_path, _noisy_board(), settle_criterion="both", **tiny)
    warned = capsys.readouterr().out
    assert outcome.verdict == "ceiling"            # the run finished its ceiling
    assert "rate FLOOR" in warned and "WARNING only" in warned

    for flags in ({"settle_criterion": "rate"},
                  {"settle_criterion": "both", "survivors": "on"}):
        payloads = []
        with pytest.raises(H.RefuseToStart) as excinfo:
            _survivor_settle(tmp_path, _noisy_board(), on_round=payloads.append,
                             **flags, **tiny)
        message = str(excinfo.value)
        capsys.readouterr()
        assert "certify no band tighter than" in message
        assert "not about the film" in message
        # The REFUSING round reached the stream before the raise. A refusal that
        # swallowed it would lose the single most useful record in the run --
        # the same loss that made the 2026-08-21 rounds undiagnosable.
        assert payloads and "rate_settled" in payloads[-1]
        assert payloads[-1]["reference_half_width_dec_per_h"] > 0.001


def test_an_excluded_round_reaches_the_stream_with_channel_round_and_reason():
    """A consensus exclusion that never leaves `rate_check` is not auditable.

    The rule silently drops a (channel, round) cell out of one regression, and a
    verdict that changed because of it is indistinguishable in the surviving
    record from one that did not -- which is the whole failure the settle stream
    already exists to prevent. Asserted at `_rate_payload`, the one place the
    `RateCheck` becomes bytes, and asserted against the stream's own vocabulary:
    `arc_state` is a FORBIDDEN substring in `events.jsonl`
    (`test_the_stream_carries_no_scientific_value`) and it is also the literal
    value of `ExcludedRound.kind`, so the narrated reason has to be rebuilt from
    the entry's parts rather than copied out of it.
    """
    from softae.analysis.equilibration import RoundFit, SettleTracker

    quiet = [1.0e4, 1.02e4, 1.0e4, 0.98e4, 1.0e4, 1.02e4, 1.0e4]
    tracker = SettleTracker(criterion="rate", rate_tol_per_hour=0.30,
                            min_channels=1)
    for index, r1 in enumerate(quiet):
        # ch18's arc closes on every round but the third, where it does not --
        # and that round measured 4x, which is a cell rather than a number.
        scale = 4.0 if index == 2 else 1.0
        tracker.observe(
            [RoundFit(channel=18, sigma=1.0 / (r1 * scale), r1_ohms=r1 * scale,
                      arc_state="open" if index == 2 else "closed",
                      n_points_dropped=0)],
            t_s=index * 562.5)

    payload = H._rate_payload(tracker)

    assert payload["rate_consensus_unavailable"] is False
    assert payload["rate_excluded_rounds"] == [
        {"channel": 18, "round": 2, "reason": "arc open vs consensus closed"}]
    # ...and the whole record still says nothing an observable is spelled with.
    text = json.dumps(payload).lower()
    for forbidden in ("r1", "sigma", "fit", "ohms", "arc_state", "spectrum"):
        assert forbidden not in text, forbidden


def test_each_consensus_kind_gets_its_own_word_not_a_catch_all():
    """T11.32 widened the shape; the narrator's noun lookup has to widen with it.

    `_excluded_round_word` shipped as "arc" else "masked-point band", which was
    exhaustive while `drop_bucket` was the only other kind. `sigma_mode` and
    `quality_verdict` make it a catch-all that mislabels two thirds of its
    domain -- and neither can be narrated under its own name: `sigma` and `fit`
    are both FORBIDDEN substrings in `events.jsonl`
    (`test_the_stream_carries_no_scientific_value`), so `sigma_mode` is
    unspeakable verbatim and the obvious English for `quality_verdict` -- "fit
    grade" -- is unspeakable too. Asserted at `_rate_payload` on the sibling
    test's pattern, with the forbidden sweep run over the rendered bytes.

    One channel per kind because the rule spends at most
    `SETTLE_CONSENSUS_MAX_EXCLUDED` per channel: two divergences on one channel
    is a channel that is not consensus-stable and excludes nothing.
    """
    from softae.analysis.equilibration import RoundFit, SettleTracker

    quiet = [1.0e4, 1.02e4, 1.0e4, 0.98e4, 1.0e4, 1.02e4, 1.0e4]
    tracker = SettleTracker(criterion="rate", rate_tol_per_hour=0.30,
                            min_channels=1)
    for index, r1 in enumerate(quiet):
        tracker.observe(
            # ch18 diverges on sigma mode alone -- round 2's sigma came back a
            # bound, not a value. ch19 diverges on the quality grade alone, and
            # its sigma mode is constant so the FIRST divergent element is the
            # verdict.
            [RoundFit(channel=18, sigma=1.0 / r1, r1_ohms=r1,
                      sigma_mode="bound" if index == 2 else "value"),
             RoundFit(channel=19, sigma=1.0 / r1, r1_ohms=r1,
                      sigma_mode="value",
                      quality_verdict="reject" if index == 4 else "accept")],
            t_s=index * 562.5)

    payload = H._rate_payload(tracker)

    assert payload["rate_consensus_unavailable"] is False
    assert payload["rate_excluded_rounds"] == [
        {"channel": 18, "round": 2,
         "reason": "estimate mode bound vs consensus value"},
        {"channel": 19, "round": 4,
         "reason": "quality grade reject vs consensus accept"}]
    # ...and neither new noun smuggled an observable's name back in.
    text = json.dumps(payload).lower()
    for forbidden in ("r1", "sigma", "fit", "ohms", "arc_state", "spectrum",
                      "quality_verdict"):
        assert forbidden not in text, forbidden


def test_a_stream_with_no_shape_says_the_rule_could_not_look():
    """`SUBAGENT_RULES.md` §3.1(a) at the stream: the campaign feeder has not
    shipped its half yet, so every campaign window is this case, and an empty
    `rate_excluded_rounds` beside no other key would read as a clean board."""
    from softae.analysis.equilibration import RoundFit, SettleTracker

    tracker = SettleTracker(criterion="rate", rate_tol_per_hour=0.30,
                            min_channels=1)
    for index in range(7):
        tracker.observe([RoundFit(channel=18, sigma=1.0e-4, r1_ohms=1.0e4)],
                        t_s=index * 562.5)

    payload = H._rate_payload(tracker)
    assert payload["rate_consensus_unavailable"] is True
    assert payload["rate_excluded_rounds"] == []


@pytest.mark.real_fit
def test_settle_phase_unachievable_tolerance_names_the_channel(tmp_path, capsys):
    """Wiring the board-level endorsement in is necessary and NOT sufficient.

    `window_noise_floor` takes the median across participants -- deliberately,
    so one noisy cell does not condemn the setpoint -- while `settle_check`
    takes the max, so one noisy cell is exactly what holds the board. The two
    aggregate in opposite directions by design, and the gap between them is how
    ch25 spent an hour at the ceiling without ever being named. Here ch20's own
    scatter is 49 % against a 10 % tolerance while the board's median says the
    tolerance is fine.
    """
    _plan_used, _outcome = _scripted_settle(
        tmp_path,
        {18: [10_000.0], 19: [10_000.0],
         20: [10_000.0, 30_000.0, 10_000.0, 30_000.0]})
    lines = capsys.readouterr().out.splitlines()
    named = [ln for ln in lines if "UNSETTLEABLE" in ln]

    assert len(named) == 1, "announced once per cell, not once per round"
    assert named[0].startswith("[settle] ch20 UNSETTLEABLE")
    # 49.4 % rather than 49.5 %: the floor is now measured on the fitted R1, so
    # it carries the fit's bias on each of the three rounds instead of the raw
    # low-frequency point's. The conclusion is untouched -- five times the
    # tolerance either way.
    assert "49.4%" in named[0] and "10.00%" in named[0]
    assert "no hold length can satisfy it" in named[0]
    # ...and the board-level line disagrees, which is the whole point.
    assert any("tolerance ACHIEVABLE" in ln for ln in lines)


# ── S4b-series: the settle band is the operator's, and it has one spelling ────
#
# `20260821T173111Z_eis_validate` (40 C / 10 %RH, 15 channels) reported
# `achievable=False floor=0.12516` at round 3 and `0.14035` at round 4: the
# typical cell on that board scatters at 12-14 % against a band hardwired to
# 10 %. The gate was arithmetically incapable of passing and the operator had no
# way to say so, because `settle_phase` built its `SettleTracker` with no
# `tol_rel` at all.

def test_settle_tol_rel_default_is_the_shipped_criterions_own(tmp_path):
    """The restated constant is pinned to the criterion's home, not merely equal.

    `eis_validate_hold` holds no module-level `softae` imports -- `--help` costs
    0.3 s and loads no numpy -- so the default is written there rather than
    imported for one float. This is the test that makes the restatement safe:
    retuning the criterion in `analysis/equilibration.py` and forgetting this
    file fails here instead of at the bench.
    """
    from softae.analysis.equilibration import DEFAULT_SETTLE_TOL_REL

    assert H.DEFAULT_SETTLE_TOL_REL == DEFAULT_SETTLE_TOL_REL
    assert _plan(tmp_path).settle_tol_rel == pytest.approx(DEFAULT_SETTLE_TOL_REL)


def test_settle_rate_tol_default_is_the_h3_block_band(tmp_path):
    """0.05 dec/h -- H3's whole-block budget over a one-hour block -- not 0.

    The old default was 0, "unset", which refused for the two criteria that read
    it and sent the operator to the flag's own help. That help teaches 0.025
    (0.05 dec over a 2 h block), and on 20260913T171305Z 0.025 dec/h sat AT the
    detection floor of the window the run could observe, so every quiet cell came
    back `rate_undetectable` and 98.8 min bought nothing. A band the observation
    cannot resolve is not a tighter criterion; it is an absent one.
    """
    assert H.DEFAULT_SETTLE_RATE_TOL_DEC_PER_H == pytest.approx(0.05)
    plan = _plan(tmp_path, settle_criterion="rate")
    assert plan.settle_rate_tol_dec_per_h == pytest.approx(0.05)
    # It clears the ceiling that refuses a band too loose, so the default is not
    # itself a value the run would refuse.
    assert H.DEFAULT_SETTLE_RATE_TOL_DEC_PER_H < H.SETTLE_RATE_TOL_DEC_PER_H_MAX
    H.validate_plan(plan)


def test_rh_stability_band_defaults_to_the_measured_constant(tmp_path):
    """The restated constant, pinned to the criterion's home -- and it is a
    MEASURED number (106 three-round windows on the reference run), which is why
    the default is 1.5 and not a round figure somebody liked."""
    from softae.analysis.equilibration import DEFAULT_RH_STABILITY_PCT

    assert H.DEFAULT_RH_STABILITY_PCT == DEFAULT_RH_STABILITY_PCT == 1.5
    assert _plan(tmp_path).rh_stability_pct == pytest.approx(1.5)
    # The flag reaches the plan, and 0/off reach it as OFF rather than as 0.0 --
    # a zero band is a spread no window has ever satisfied, so it would hold
    # every run to its ceiling and blame the room.
    assert _plan(tmp_path, rh_stability_pct=3.0).rh_stability_pct == 3.0
    assert _plan(tmp_path, rh_stability_pct=0).rh_stability_pct is None
    assert _plan(tmp_path, rh_stability_pct="off").rh_stability_pct is None
    with pytest.raises(H.RefuseToStart, match="no such thing as a negative one"):
        _plan(tmp_path, rh_stability_pct=-1.0)


def test_the_three_rh_numbers_are_named_together_so_none_is_mistaken_for_another(
        tmp_path):
    """`--rh-tolerance-pct` is the flag an operator reaches for, and it CANNOT
    touch this gate: one is a distance from the setpoint judged only during the
    approach, the other is a spread of the per-round medians judged against
    itself. The help says so in one place rather than leaving the reader to
    discover it over 98 minutes."""
    help_text = _run_parser_help()

    assert "--rh-stability-pct" in help_text
    assert "--rh-tolerance-pct" in help_text
    assert "rh_deviation_warn_pct" in help_text
    assert "only this one is a spread" in help_text
    # Different quantities, different defaults, and both are stated.
    assert _plan(tmp_path).rh_tolerance_pct == 2.0
    assert _plan(tmp_path).rh_stability_pct == 1.5


def test_settle_phase_without_the_flag_judges_at_the_shipped_band(tmp_path, capsys):
    """No flag, no change: the band is 10 % and the tracker judges with it."""
    payloads: list[dict] = []
    _plan_used, _outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]},
        on_round=payloads.append)

    assert payloads and all(p["tol_rel"] == pytest.approx(0.10) for p in payloads)
    assert "(tol 10.00%)" in capsys.readouterr().out


def test_settle_phase_the_flag_changes_the_band_the_tracker_judges_with(tmp_path):
    """The flag reaches the gate's arithmetic, not just the gate's printout.

    ch20 scatters ~12.0 % about its window mean -- above the shipped 10 % and
    below 15 %. The band is the ONLY thing that differs between these two runs,
    so a verdict that flips is the tracker actually judging with the new number.
    A payload assertion alone would pass just as well against a plan field
    nothing reads, which is the shape this whole change exists to fix.
    """
    series = {18: [10_000.0], 19: [10_000.0], 20: [10_000.0, 10_000.0, 12_000.0]}
    _p1, shipped = _scripted_settle(tmp_path, series)
    payloads: list[dict] = []
    _p2, widened = _scripted_settle(tmp_path, series, tol_rel=0.15,
                                    on_round=payloads.append)

    assert not shipped.certified                   # 12.0 % against a 10 % band
    assert widened.certified                       # ...and inside a 15 % one
    assert payloads and all(p["tol_rel"] == pytest.approx(0.15) for p in payloads)


def test_validate_plan_a_non_positive_settle_tol_rel_is_refused(tmp_path):
    """One rule, not a second one: the reason is `run_plan`'s own, verbatim.

    A band of zero or less can never be satisfied by any series at all, which is
    universal rather than this tool's policy -- so the predicate lives beside the
    criterion and both callers ask it the same question.
    """
    from softae.analysis.equilibration import settle_tol_rel_refusal

    for band in (0.0, -0.05):
        plan = _plan(tmp_path)
        plan.settle_tol_rel = band
        with pytest.raises(H.RefuseToStart) as excinfo:
            H.validate_plan(plan)
        assert settle_tol_rel_refusal(band) in str(excinfo.value)
        assert "--settle-tol-rel" in str(excinfo.value)


def test_settle_tol_rel_refusal_is_the_rule_the_run_plan_enforces():
    """`SettlePlan` and this tool now share the code, not just the intent."""
    from softae.analysis.equilibration import settle_tol_rel_refusal
    from softae.core.run_plan import SettlePlan

    with pytest.raises(ValueError) as excinfo:
        SettlePlan(round_period_s=60.0, min_hold_s=60.0, max_hold_s=600.0,
                   settle_tol_rel=0.0)
    assert str(excinfo.value) == settle_tol_rel_refusal(0.0)
    assert settle_tol_rel_refusal(H.DEFAULT_SETTLE_TOL_REL) is None


def test_validate_plan_a_settle_tol_rel_above_the_maximum_is_refused(tmp_path):
    """The direction that has no backstop is the direction that is refused.

    Too TIGHT is self-correcting: `endorse_tolerance` announces it unachievable
    and the phase refuses at its ceiling, so nothing is certified. Too LOOSE
    certifies, and the resulting run is indistinguishable from a correct one --
    1.0, the value an operator who read `spread 0.130` as %RH nearly typed, is
    100 % relative deviation, i.e. a film whose conductivity doubled between
    rounds, accepted. So the trap is closed at the far end.
    """
    for band in (0.51, 1.0):
        plan = _plan(tmp_path)
        plan.settle_tol_rel = band
        with pytest.raises(H.RefuseToStart) as excinfo:
            H.validate_plan(plan)
        message = str(excinfo.value)
        assert "--settle-tol-rel" in message
        assert "RELATIVE DEVIATION OF SIGMA" in message   # the unit, unmistakably
        assert f"{H.SETTLE_TOL_REL_MAX:g}" in message
    # The maximum itself is admissible: a ceiling that refuses its own value
    # would be a different number.
    plan = _plan(tmp_path)
    plan.settle_tol_rel = H.SETTLE_TOL_REL_MAX
    H.validate_plan(plan)


def test_validate_plan_a_non_finite_settle_tol_rel_is_refused(tmp_path):
    """`nan > MAX` is False, so the ceiling alone would let it through.

    A NaN band makes every comparison in `settle_check` false, so the phase runs
    to its ceiling and reports it as the film never settling -- a typo arriving
    as a material finding.
    """
    plan = _plan(tmp_path)
    plan.settle_tol_rel = float("nan")
    with pytest.raises(H.RefuseToStart, match="not a real number"):
        H.validate_plan(plan)


def test_settle_phase_a_loose_but_admissible_band_is_announced_not_refused(
        tmp_path, capsys):
    """Between generous and inadmissible the run proceeds -- and says so.

    A board scattering at 12-14 % has no honest alternative to a wide band, so
    this cannot be a refusal; but a band that accepts +/-25 % swings as *settled*
    is a decision the operator should hear made, in the unit it is made in.
    """
    series = {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]}
    _p, _outcome = _scripted_settle(tmp_path, series, tol_rel=0.25)
    wide = [ln for ln in capsys.readouterr().out.splitlines()
            if "WIDE BAND" in ln]

    assert len(wide) == 1 and "not %RH" in wide[0]
    assert "25%" in wide[0]
    # ...and the shipped band says nothing, or the warning is noise.
    _scripted_settle(tmp_path, series)
    assert "WIDE BAND" not in capsys.readouterr().out


def test_settle_phase_unachievable_tolerance_names_the_flag_and_a_workable_value(
        tmp_path, capsys):
    """"No hold length can satisfy it" is a diagnosis missing its instruction.

    The run already knew the board's measured floor and already knew the band was
    below it; what it never said was which flag to move or to what. The value is
    derived from that floor -- never hardcoded -- and must clear it.
    """
    scatter = [10_000.0, 10_000.0, 13_000.0]
    payloads: list[dict] = []
    _p, outcome = _scripted_settle(
        tmp_path, {18: scatter, 19: scatter, 20: scatter},
        on_round=payloads.append)
    lines = capsys.readouterr().out.splitlines()
    board = [ln for ln in lines if ln.startswith("[settle] tolerance")]
    advice = [ln for ln in lines if "restart with --settle-tol-rel" in ln]

    assert len(board) == 1 and "UNACHIEVABLE" in board[0]
    # The existing wording is untouched; the instruction is added beside it.
    assert "no hold length can satisfy it" in board[0]
    assert len(advice) == 1, "announced with the endorsement, not every round"
    suggested = float(advice[0].split("--settle-tol-rel ")[1].split()[0])
    # The floor AT THE MOMENT OF THE ANNOUNCEMENT, not `outcome.noise_floor_rel`:
    # the endorsement fires once, at the first judged window, and later windows
    # move the floor. The two differ here (14.4 % then 15.7 %), and the advice
    # has to be the number the operator was actually shown.
    judged = next(p for p in payloads if p["tolerance_achievable"] is False)
    assert suggested == pytest.approx(
        H.suggested_settle_tol_rel(judged["noise_floor_rel"]))
    assert suggested > judged["noise_floor_rel"]
    assert outcome.noise_floor_rel is not None
    assert suggested > outcome.noise_floor_rel     # and it still clears the last
    assert suggested <= H.SETTLE_TOL_REL_MAX
    assert "not %RH" in advice[0]


def test_suggested_settle_tol_rel_above_the_maximum_is_no_suggestion():
    """A value the run would then refuse is a second trap, not advice."""
    assert H.suggested_settle_tol_rel(0.12516) == pytest.approx(0.16)
    assert H.suggested_settle_tol_rel(0.14035) == pytest.approx(0.17)
    assert H.suggested_settle_tol_rel(0.49) is None
    assert H.suggested_settle_tol_rel(0.0) is None


def test_settle_phase_an_unclearable_floor_says_the_cells_are_the_finding(
        tmp_path, capsys):
    """At 49 % board-wide scatter no admissible band exists, and it says so."""
    scatter = [10_000.0, 30_000.0, 10_000.0, 30_000.0]
    _p, _outcome = _scripted_settle(
        tmp_path, {18: scatter, 19: scatter, 20: scatter})
    lines = capsys.readouterr().out.splitlines()

    assert any("no admissible band clears" in ln for ln in lines)
    assert not any("restart with --settle-tol-rel" in ln for ln in lines)


def test_validation_plan_fingerprint_covers_the_settle_tol_rel(tmp_path):
    """A pre-registered gate parameter, so a resume cannot quietly widen it.

    Unlike `circuit_model`, which changes how a spectrum is READ, the band
    decides which sample states enter the dataset -- `soak_s`'s side of the line,
    not the ceilings'. And it is the resume that would be tempting: an operator
    who hit a ceiling has a wider band in hand and a half-finished run on disk.
    """
    shipped = _plan(tmp_path)
    widened = _plan(tmp_path, settle_tol_rel=0.16)
    wider = _plan(tmp_path, settle_tol_rel=0.2)

    assert shipped.fingerprint() != widened.fingerprint() != wider.fingerprint()
    assert shipped.fingerprint() != wider.fingerprint()
    # Stated explicitly rather than restated: an EXPLICIT default is the same
    # criterion as an absent flag, and must not be a different run.
    assert _plan(tmp_path, settle_tol_rel=H.DEFAULT_SETTLE_TOL_REL
                 ).fingerprint() == shipped.fingerprint()


def test_validation_plan_fingerprint_at_the_default_band_is_the_old_hash(tmp_path):
    """Introducing the knob invalidates no checkpoint that predates it.

    The band enters the hash only when it is NOT the default, which is what lets
    the run whose unsatisfiable band motivated the flag still `--resume`. The
    ten-part string is recomputed here rather than trusted, so a future field
    appended unconditionally fails this test instead of the operator's resume.
    """
    import hashlib

    plan = _plan(tmp_path)
    parts = "|".join(str(p) for p in (
        plan.validation_name, plan.channels, plan.rh_setpoint_pct,
        plan.temp_setpoint_c, plan.baseline_preset, plan.reference_preset,
        plan.order, plan.max_follow_ups, plan.visit, plan.soak_s,
    ))
    assert plan.fingerprint() == hashlib.sha256(
        parts.encode("utf-8")).hexdigest()[:16]


def test_settle_tol_rel_is_spelled_as_the_equilibration_tool_spells_it():
    """One concept, one flag name. Two spellings is how a flag stops meaning
    anything: `softae-equilibration` feeds the SAME `SettleTracker` parameter."""
    import argparse

    from softae.tools.equilibration import build_parser as equilibration_parser

    def _spellings(parser):
        """Every option string carrying `settle_tol_rel`, subcommands included."""
        found = {opt for action in parser._actions
                 if action.dest == "settle_tol_rel"
                 for opt in action.option_strings}
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    found |= _spellings(child)
        return found

    assert _spellings(V.build_parser()) == {"--settle-tol-rel"}
    assert _spellings(equilibration_parser()) == {"--settle-tol-rel"}


# ── S5-series: the gate reads a FITTED R1, not the raw low-frequency point ───
#
# `20260820T183625Z_eis_validate`, ch25: 87/88/92/87 % relative deviation across
# four consecutive windows -- flat scatter about a STABLE mean -- while 13 of 15
# channels converged to 6-22 %. The gate takes the MAX, so that one cell held a
# fifteen-channel board at the ceiling for an hour. The quantity it scattered on
# was `Re(Z)` at the LOWEST swept frequency, measured on a cell whose arc had not
# closed there, which is exactly where that point is least stable.

def _open_arc_sweep():
    """A spectrum `simpleSalt` cannot fit: the apex sits far below the floor.

    Not an invented failure: the fitter derives its `R1` initial guess from the
    data and refuses when that guess falls outside the model's bounds, which is
    what an arc still rising at the sweep floor produces.

    **It is not, however, the failure the real spectra show, and it is no longer
    the stated reason for excluding rather than falling back.** On run
    `20260820T164634Z_eis_validate` all three ch22 sweeps refuse with `array must
    not contain infs or NaNs` (64/265, 16/135 and 4/265 non-finite array cells)
    while every ch25 and ch32 sweep has zero -- and ch22's `z_real[-1]` is finite
    in all three. The argument in `_round_fit` is now that one: a single-point
    read cannot notice that a quarter of the spectrum is NaN, so falling back to
    it would reinstate exactly the read that could not see the defect. This
    fixture stays because the bounds refusal is the OTHER way a fit can produce
    nothing, and the gate must handle both identically.
    """
    return _sweep_at(1e8)


def _scattering_low_frequency_point(scale: float):
    """One arc, whose two lowest-frequency points are off by *scale*.

    ch25 in miniature: everything about the cell is unchanged round to round
    except the tail of the sweep, which is the only part `z_real[-1]` can see
    and a small part of what a 27-point fit sees.
    """
    eis = _sweep_at(10_000.0)
    eis.z_real = eis.z_real.copy()
    eis.z_real[-1] *= float(scale)
    eis.z_real[-2] *= 1.0 + (float(scale) - 1.0) * 0.5
    return eis


@pytest.mark.real_fit
def test_round_fit_uses_the_fitted_r1_not_the_raw_low_frequency_point():
    """`sigma = 1/R1_fitted`, and the raw point rides along as a diagnostic.

    **The oracle is `_debye_r1`, not a second fitter.** This test used to pin
    `R1` byte for byte against `fit_circuit`, which was sound only while
    `[eis] engine = legacy` made `fit_circuit` the very code the route ran; since
    `744e034` shipped `gated`, the two genuinely disagree (9893 vs 9992 on this
    arc) and the legacy number is a fossil. Pinning gated's own output instead
    would be the `x == x` the old docstring warned about, so the expectation
    moves to the quantity that is exact on EVERY engine: `_sweep_at` builds an
    ideal Debye arc, for which `(Z'^2 + Z''^2) / Z' = R` at every point.

    `_round_fit` fits with `blocking=True`, which is the path that bypasses the
    canned recogniser, so this really is the fitter answering -- gated lands
    -0.08 % from truth here, hence `rel=5e-3`, per `_sweep_at`'s own table.

    What separates `fitted` from `raw` is not the tolerance -- both are within
    0.1 % of truth on a clean arc -- but the exact `!=` below: substituting the
    raw point would make the two identical rather than merely close.
    """
    eis = _sweep_at(10_000.0)
    fit = H._round_fit(20, eis)
    truth = _debye_r1(eis)

    assert truth == pytest.approx(10_000.0, rel=1e-9)   # the fixture is ideal
    assert fit.basis == "fitted"
    assert fit.r1_ohms == pytest.approx(truth, rel=5e-3)
    assert fit.sigma == pytest.approx(1.0 / fit.r1_ohms)
    # Carried, never used: this is what makes "did the fit buy anything?"
    # answerable from a run's own record instead of from a second bench run.
    assert fit.r_raw_ohms == pytest.approx(float(eis.z_real[-1]))
    assert fit.r_raw_ohms != pytest.approx(fit.r1_ohms)


@pytest.mark.real_fit
def test_round_fit_carries_the_shape_of_the_same_fit_that_produced_r1():
    """The consensus rule's two inputs, and they must come off THIS fit.

    `SUBAGENT_RULES.md` §3.2: a rule that discriminates perfectly on a branch
    real data never enters is not a rule. The feeder is what decides whether the
    branch is entered at all -- a `RoundFit` with an empty `arc_state` makes every
    window `consensus_unavailable`, and the rule then returns the shape of a pass
    forever. So this asserts on a POPULATED state rather than on the field's
    existence.

    `n_points_dropped` is the FITTER's mask and must not be
    `fit.arc_closure.n_dropped`; `annotate_arc_closure` says outright that the two
    count different masks, and the arc's count is the one that is usually
    non-zero on these cells.
    """
    from softae.analysis.eis.engine import analyze_spectrum

    eis = _sweep_at(10_000.0)
    fit = H._round_fit(20, eis)
    oracle = analyze_spectrum(eis, cell=None, model_name="simpleSalt",
                              blocking=True).fit

    assert fit.arc_state == oracle.arc_closure.state != ""
    assert fit.n_points_dropped == oracle.n_points_dropped is not None
    # `None` is "never asked" and 0 is "asked, and none" -- a real count here.
    assert fit.n_points_dropped == 0


@pytest.mark.real_fit
def test_round_fit_an_unfittable_spectrum_yields_no_sigma_and_keeps_the_raw_point():
    """The documented fallback is EXCLUSION, and it is wired rather than described.

    Falling back to `z_real[-1]` would restore ch25 on exactly the cells the fit
    could not reach -- unclosed arcs -- while wearing the fitted path's name. So
    the channel drops out, `basis` records why, and the raw value survives beside
    it for diagnosis without ever being substituted for the missing one.
    """
    from softae.analysis.equilibration import EXCLUDED_SIGMA_NULL, settle_check

    eis = _open_arc_sweep()
    fit = H._round_fit(20, eis)

    assert fit.sigma is None
    assert fit.basis == "fit_failed"
    assert fit.r_raw_ohms == pytest.approx(float(eis.z_real[-1]))
    # A fit that RAN and failed is not a sweep that never happened, and the two
    # send an operator to different places -- so `r1_ohms` is NaN rather than
    # None, which is what keeps `_exclusion` off the `absent` branch.
    assert math.isnan(fit.r1_ohms)
    window = [[fit, H._round_fit(21, _sweep_at(10_000.0))]] * 3
    assert settle_check(window).excluded[20] == EXCLUDED_SIGMA_NULL


@pytest.mark.real_fit
def test_round_fit_a_missing_spectrum_is_absent_rather_than_a_failed_fit():
    """Nothing readable at all is the OTHER absence, and keeps its own name."""
    from types import SimpleNamespace

    from softae.analysis.equilibration import EXCLUDED_ABSENT, settle_check

    fit = H._round_fit(20, SimpleNamespace())

    assert (fit.sigma, fit.r1_ohms, fit.r_raw_ohms) == (None, None, None)
    assert fit.basis == "absent"
    window = [[fit, H._round_fit(21, _sweep_at(10_000.0))]] * 3
    assert settle_check(window).excluded[20] == EXCLUDED_ABSENT


@pytest.mark.real_fit
def test_round_fit_a_railed_fit_is_demoted_by_the_route_before_the_bound_sees_it():
    """A cell the model cannot represent reaches the gate as no fit, not as a bound.

    **The fixture moved from 150 to 50 ohm because `744e034` fixed the fitter,
    not because the property moved.** `simpleSalt`'s R1 floor is 100 ohm, and
    under `engine = legacy` a 150 ohm arc was enough to pin the optimiser to that
    floor: `fit_circuit` returned `success = True` with `R1 = 100` -- a property
    of `CIRCUIT_MODELS` wearing a measurement's clothes -- and the route's
    `_demote_if_railed` stripped the claim back off. Gated recovers 149.966 ohm
    from that same arc, correctly, so 150 no longer rails and the branch this
    test exists for is simply not entered by it (`SUBAGENT_RULES.md` §3.2a).

    50 ohm restores the branch honestly: the cell is BELOW the model's floor, so
    no in-bounds fit exists at all. Both routes decline, and the WAY they decline
    is the one thing that changed --

    * `fit_circuit` refuses outright on bounds ("Initial guess is outside of
      provided bounds") rather than coming to rest on one;
    * `analyze_spectrum` withholds the fit object entirely (`report.fit is None`),
      which is `_round_fit`'s `eis_validate_settle_fit_withheld` branch.

    Neither is the `_demote_if_railed` path this function's NAME still implies,
    and that is worth stating rather than leaving the name to imply it: no value
    of `_sweep_at` rails under gated, because the split path that reports R1 is
    not held by `simpleSalt`'s R1 box at all. The demotion helper is still live
    wiring for fits that do converge onto a bound -- it is just not this fixture
    that produces one any more.

    What the GATE sees is unchanged, and that is what this test guarantees:
    `fit_failed`, a null sigma, a NaN (not None) `r1_ohms`, `EXCLUDED_SIGMA_NULL`.
    """
    from softae.analysis.circuit_fitting import fit_circuit
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.equilibration import (
        EXCLUDED_RAILED,
        EXCLUDED_SIGMA_NULL,
        RoundFit,
        r1_lower_bound_ohms,
        settle_check,
    )

    eis = _sweep_at(50.0)
    bound = r1_lower_bound_ohms("simpleSalt")

    # The fixture's own truth by the exact invariant, not by assertion: this
    # really is a cell below the floor, which is what makes it unfittable at all.
    assert _debye_r1(eis) == pytest.approx(50.0, rel=1e-9)
    assert _debye_r1(eis) < bound

    # Both routes decline -- by different mechanisms, neither of them railing.
    direct = fit_circuit(eis, model_name="simpleSalt")
    assert not direct.success and math.isnan(float(direct.R1))
    assert analyze_spectrum(eis, cell=None, model_name="simpleSalt").fit is None

    railed = H._round_fit(20, eis)
    quiet = [H._round_fit(ch, _sweep_at(10_000.0)) for ch in (18, 19)]
    window = [[railed, *quiet]] * 3

    assert railed.basis == "fit_failed" and railed.sigma is None
    assert math.isnan(railed.r1_ohms)          # ran and failed, not never ran
    assert settle_check(window, r1_bound_ohms=bound).excluded[20] \
        == EXCLUDED_SIGMA_NULL
    # ...and the bound is NOT dead wiring: it is the second line of defence for
    # every caller that reaches `settle_check` holding a railed R1 already -- the
    # campaign path and `load_round_fits`, which read a stored fit rather than
    # producing one, and so never pass through `_demote_if_railed`.
    stored = [[RoundFit(20, 1.0 / bound, bound, basis="fitted"), *quiet]] * 3
    assert settle_check(stored, r1_bound_ohms=bound).excluded[20] == EXCLUDED_RAILED
    assert settle_check(stored).participating == [18, 19, 20]   # no bound, no refusal


@pytest.mark.real_fit
def test_settle_phase_a_railed_channel_leaves_the_window_as_an_unusable_fit(tmp_path):
    """The same cell as the test above, end to end inside the phase.

    The narrated word is `no_value`, not `railed`: the route withholds the value
    instead of handing a bound one down to be recognised downstream.

    Fixture moved 150 -> 50 ohm for the reason given on the test above -- gated
    fits a 150 ohm arc correctly, so only a cell below `simpleSalt`'s 100 ohm
    floor still arrives at the gate with nothing usable on it. The verdict, the
    participant list and the refusal are unchanged from when this fixture railed,
    which is the point: what the phase does with an unusable fit does not depend
    on which mechanism made it unusable.
    """
    payloads: list[dict] = []
    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [50.0]},
        on_round=payloads.append)
    judged = [p for p in payloads if p["evaluable"] is not None][0]

    assert judged["excluded_by_channel"] == {"20": "no_value"}
    assert judged["participating"] == [18, 19]
    # Two participants against a minimum of three: an absence of evidence, run
    # to the ceiling and refused, never a quiet pass on the survivors.
    assert outcome.verdict == "not_evaluable"


@pytest.mark.real_fit
def test_settle_phase_an_unfittable_channel_is_named_on_the_round_it_drops_out(
        tmp_path, capsys):
    """Announced once per cell, and carried into the one record that survives.

    A fit failure is not random: it tracks unclosed arcs, so it arrives as a
    population rather than as singletons. A population leaving the window in
    silence is a gate that says "not yet" for ninety minutes about a film that
    may not be moving at all.
    """
    payloads: list[dict] = []
    _plan_used, _outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [1e8]},
        on_round=payloads.append)
    named = [ln for ln in capsys.readouterr().out.splitlines() if "NO FIT" in ln]

    assert len(named) == 1, "once per cell, not once per round"
    assert named[0].startswith("[settle] ch20 NO FIT")
    assert "NOT substituted" in named[0]
    judged = [p for p in payloads if p["evaluable"] is not None][0]
    assert judged["n_modelled"] == 2 and judged["n_channels"] == 3
    assert judged["excluded_by_channel"] == {"20": "no_value"}


@pytest.mark.real_fit
def test_settle_phase_fit_starvation_below_min_channels_says_the_fits_are_why(
        tmp_path, capsys):
    """The failure this stage could have traded one stall for -- named, not silent.

    Below `min_channels` participants the criterion is NOT EVALUABLE, which runs
    to the ceiling and then refuses. "The film is still moving" and "we cannot
    fit these spectra" both print as `not yet`, and they want opposite responses:
    wait longer, versus stop waiting because holding cannot fix a fit.
    """
    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [1e8], 19: [1e8], 20: [10_000.0]})
    lines = capsys.readouterr().out.splitlines()
    starved = [ln for ln in lines if "NOT EVALUABLE because of the FITS" in ln]

    assert outcome.verdict == "not_evaluable"
    assert len(starved) == 1, "once per stall, not once per round"
    assert "ch18" in starved[0] and "ch19" in starved[0]
    assert "1 channel(s) participate against a minimum of 3" in starved[0]
    assert "Holding longer cannot fix this" in starved[0]


@pytest.mark.real_fit
def test_round_fit_a_scattering_raw_point_settles_on_the_fitted_basis():
    """ch25, reproduced -- and the two bases disagree about it, which is the point.

    One cell, unchanged round to round except in the tail of its sweep. The raw
    low-frequency real part IS that tail, so it scatters ~50 % and the gate reads
    a film doubling its conductivity between rounds. A 27-point fit sees the
    whole arc, so the same three rounds are flat to ~3 % and the gate reads what
    is actually there. No hold length fixes the first; nothing needs to fix the
    second.
    """
    from softae.analysis.equilibration import RoundFit, settle_check

    sweeps = [_scattering_low_frequency_point(s) for s in (0.6, 1.0, 1.5)]
    fitted = [[H._round_fit(20, eis)] for eis in sweeps]
    raw = [[RoundFit(20, 1.0 / float(eis.z_real[-1]), float(eis.z_real[-1]))]
           for eis in sweeps]

    assert H.settle_deviations(raw, [20])[20] == pytest.approx(0.5, abs=0.02)
    assert H.settle_deviations(fitted, [20])[20] < 0.05
    # Same three rounds, same cell, opposite verdicts.
    assert settle_check(raw, min_channels=1).settled is False
    assert settle_check(fitted, min_channels=1).settled is True


def test_settle_refusal_quotes_whether_the_tolerance_was_ever_achievable():
    """`ceiling` says the criterion said no. It does not say whether any hold
    length could have said yes, and those two want opposite responses -- wait
    longer, or stop asking for a tolerance the board's own scatter forbids."""
    hopeless = H.SettleOutcome(
        "ceiling", 9, 5400.0, tolerance_achievable=False,
        endorsement="tol_rel 10.00% is BELOW the measured noise floor 15.00%")
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(hopeless)
    assert "NEVER achievable" in str(excinfo.value)
    assert "BELOW the measured noise floor" in str(excinfo.value)

    reachable = H.SettleOutcome("ceiling", 9, 5400.0, tolerance_achievable=True,
                                endorsement="tol_rel 10.00% is above ...")
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(reachable)
    assert "WAS achievable" in str(excinfo.value)

    # An unanswered question adds nothing an operator can act on, so it is not
    # appended as "unknown".
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(H.SettleOutcome("not_evaluable", 9, 5400.0))
    assert "achievable" not in str(excinfo.value)


def test_settle_refusal_under_the_rate_criterion_does_not_blame_the_round_count():
    """**The deviation sentence is FALSE when the rate routed, and it shipped.**

    "More rounds were the missing ingredient" is sound advice about the deviation
    criterion, whose window is three rounds of a growing series. The rate
    criterion reads a trailing COUNT over a fixed cadence, so its span is pinned
    at the round period times the count however many rounds run -- round 20's
    interval is exactly as wide as round 10's. On 2026-09-13 the refusal told the
    operator to wait longer, and waiting could not have worked.
    """
    outcome = H.SettleOutcome(
        "ceiling", 10, 5930.0, tolerance_achievable=True,
        endorsement="tol_rel 10.00% is above the measured noise floor 1.04%",
        settle_criterion="both", rate_tol_dec_per_h=0.025, rate_span_s=3118.0,
        rate_window_rounds=6, reference_half_width_dec_per_h=0.0251)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(outcome)
    message = str(excinfo.value)

    assert "more rounds were the missing ingredient" not in message
    assert "TRAILING 6-round window" in message
    assert "~3118 s for every judged round" in message
    assert "more rounds would NOT have narrowed any interval" in message
    assert "no band tighter than 0.0251 dec/h, against your 0.025 dec/h" in message
    assert "raising the ROUND PERIOD" in message
    assert "not by raising --settle-max-rounds" in message
    # The band it suggests is this window's own, not a literal.
    assert (f"--settle-rate-tol-dec-per-h "
            f"{H.suggested_rate_tol_dec_per_h(0.0251):g}") in message


def test_a_deviation_routed_refusal_keeps_the_sentence_it_always_had():
    """The rate branch is an addition, not a replacement: when deviation is what
    routed, "more rounds" is true and stays."""
    outcome = H.SettleOutcome(
        "ceiling", 9, 5400.0, tolerance_achievable=True,
        endorsement="tol_rel 10.00% is above ...")
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(outcome)

    assert "more rounds were the missing ingredient" in str(excinfo.value)
    assert "TRAILING" not in str(excinfo.value)
    # ...and `both` with no rate ever computed also keeps it: the rate branch
    # needs a window to quote, and an absent one is not a window.
    quiet = H.SettleOutcome("ceiling", 9, 5400.0, tolerance_achievable=True,
                            endorsement="e", settle_criterion="both")
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(quiet)
    assert "TRAILING" not in str(excinfo.value)


def test_a_ceiling_under_a_hunting_rh_zone_suggests_a_band_it_could_certify_under():
    """`suggested_settle_tol_rel`'s posture on the RH axis, and its limitation.

    The band the gate refused on appeared in no --help, no console line and no
    refusal, so four blocked windows on 2026-09-13 were undiagnosable. The
    suggestion is the MEDIAN achieved spread rounded up, stated as a floor rather
    than a guarantee -- the worst window was 2.29 %RH against a median of 1.28.
    """
    outcome = H.SettleOutcome("ceiling", 10, 5930.0,
                              rh_stability_pct=1.5, rh_spread_median_pct=1.9)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(outcome)
    message = str(excinfo.value)

    assert "--rh-stability-pct 1.5" in message
    assert "median 1.90 %RH" in message
    assert "pass --rh-stability-pct 2 " in message
    assert "FLOOR and not a guarantee" in message
    assert "not --rh-tolerance-pct" in message
    # Silent when the room is not what held it: a spread inside the band adds a
    # sentence an operator cannot act on.
    inside = H.SettleOutcome("ceiling", 10, 5930.0,
                             rh_stability_pct=3.0, rh_spread_median_pct=1.9)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(inside)
    assert "--rh-stability-pct" not in str(excinfo.value)
    # ...and silent when the gate was off, where there is no band to widen.
    off = H.SettleOutcome("ceiling", 10, 5930.0, rh_spread_median_pct=1.9)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.assert_settle_licensed(off)
    assert "--rh-stability-pct" not in str(excinfo.value)


def test_arc_watch_lists_each_cell_and_bounds_the_listing(tmp_path):
    """Counts alone do not say WHICH cells to move the setpoint for."""
    plan = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS)
    apexes = {channel: 5.0 for channel in plan.channels}
    apexes[31], apexes[32] = 30.0, 200.0
    outcome = H.SettleOutcome("ceiling", 11, 5886.0, apexes,
                              H._project_populations(apexes, plan))

    text = H.render_arc_watch(outcome, plan)
    assert "apex (Hz) by channel:" in text
    assert "ch31 30.0" in text and "ch32 200.0" in text
    # Thirteen UNRESOLVED cells do not become an unreadable line.
    assert "(+5 more)" in text
    assert all(len(line) < 120 for line in text.splitlines())


@pytest.mark.parametrize("verdict, min_treatment", [("ceiling", 1), ("settled", 6)])
def test_arc_watch_is_printed_before_every_settle_refusal(
        tmp_path, monkeypatch, capsys, verdict, min_treatment):
    """The histogram is built from sweeps already taken, at zero extra cost --
    and it is the single most useful thing to know when settle fails, because it
    says whether the cells are even in the resolving window.

    Both refusals are covered: the gate's own, and the min-treatment one below
    it. Neither printed it before; both do now.
    """
    manager = _manager()
    plan = _plan(tmp_path, channels="18,19,20", min_treatment=min_treatment)
    ctx = _context(tmp_path, manager, plan)
    apexes = {18: 5.0, 19: 5.0, 20: 5.0}
    monkeypatch.setattr(V, "settle_phase", lambda *a, **k: H.SettleOutcome(
        verdict, 11, 5886.0, apexes, H._project_populations(apexes, plan)))

    with pytest.raises(H.RefuseToStart):
        V._establish_condition(ctx, plan, list(plan.channels))
    out = capsys.readouterr().out
    assert "[watch ] apex histogram" in out
    assert "ch18 5.0" in out
    assert _rows(tmp_path) == []                   # and still nothing was measured


def test_a_failing_round_observer_never_fails_the_settle_phase(tmp_path):
    """A monitoring convenience must not be why a gate refuses."""
    def _boom(_payload):
        raise OSError("no space left on device")

    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]},
        on_round=_boom)
    assert outcome.certified


# ── T-series: the per-channel trend table ────────────────────────────────────
#
# The `[settle]` line reports `max|sigma - mean| / |mean|` -- a MAGNITUDE, with
# the sign discarded. It cannot distinguish a film still taking up water from
# one jittering around a value it already reached, and those two want opposite
# decisions from the operator. The table adds the sign. It adds nothing else:
# `test_trend_table_leaves_every_settle_verdict_bit_identical` is what says so.

def _fits(channel, *sigmas):
    """One channel's history as rounds of `RoundFit`, one fit per round."""
    from softae.analysis.equilibration import RoundFit

    return [[RoundFit(channel=channel, sigma=s, r1_ohms=None if s is None
                      else 1.0 / s)] for s in sigmas]


def test_trend_alpha_is_derived_from_the_settle_window_length():
    """Not a round number picked by hand: `alpha = 2/(N+1)` off the gate's own N.

    An EMA built with it has the same centre of mass as the N-point window the
    gate judges, so widening `DEFAULT_SETTLE_N_ROUNDS` moves both views together
    instead of leaving them silently disagreeing about what `recent` means.
    """
    from softae.analysis.equilibration import DEFAULT_SETTLE_N_ROUNDS

    assert T.TREND_ALPHA == pytest.approx(2.0 / (DEFAULT_SETTLE_N_ROUNDS + 1.0))
    legend = T.render_trend_legend()
    assert f"{T.TREND_ALPHA:.2f} = 2/(N+1)" in legend
    assert f"N = {DEFAULT_SETTLE_N_ROUNDS}" in legend


def test_trend_ema_excludes_the_current_reading_from_its_own_baseline():
    """A baseline that has absorbed the sample cannot show departure from it.

    Two flat rounds then a doubling: excluded, the baseline stays at the flat
    value and the departure is the whole +100 %. Folded in, the baseline moves
    halfway to the new reading and reports a third of the real motion -- and it
    understates worst exactly when the reading is most anomalous.
    """
    rounds = _fits(7, 1.0e-4, 1.0e-4, 2.0e-4)
    row = T.trend_rows(rounds, [7])[0]

    assert row.sigma == pytest.approx(2.0e-4)
    assert row.ema == pytest.approx(1.0e-4)
    assert row.n_prior == 2
    assert row.departure_rel == pytest.approx(1.0)

    folded, n = T.prior_ema([1.0e-4, 1.0e-4, 2.0e-4])
    assert (folded, n) == (pytest.approx(1.5e-4), 3)
    assert (2.0e-4 - folded) / folded == pytest.approx(1.0 / 3.0)


def test_trend_first_round_reports_no_baseline_rather_than_a_comparison():
    """Round 1 has nothing to compare against, and must not appear to.

    Round 2 does have a baseline, but it is one reading rather than an average,
    so the `n` column carries the count on every row -- a departure against
    n = 1 is a round-over-round change and is not the smoothed comparison the
    later rounds show.
    """
    first = T.trend_rows(_fits(7, 1.0e-4), [7])[0]
    assert (first.ema, first.n_prior, first.departure_rel) == (None, 0, None)

    body = T.render_trend_table([first]).splitlines()[1]
    assert body.count("n/a") == 2          # the EMA cell and the departure cell
    assert "%" not in body                 # nothing that could read as a change

    second = T.trend_rows(_fits(7, 1.0e-4, 1.1e-4), [7])[0]
    assert second.n_prior == 1
    assert second.ema == pytest.approx(1.0e-4)

    legend = T.render_trend_legend()
    assert "NOT a calibrated conductivity" in legend
    assert "PROVISIONAL" in legend         # the band is a pre-equilibration read
    assert "Console only" in legend


def test_trend_excluded_channel_is_flagged_with_the_gates_own_reason():
    """A channel the gate is not counting must not read as one that counts."""
    from softae.analysis.equilibration import RoundFit

    rounds = [[RoundFit(7, 1.0e-4, 1e4), RoundFit(8, 2.0e-4, 5e3),
               RoundFit(9, None, None)]]
    rows = T.trend_rows(rounds, [7, 8, 9, 10],
                        excluded={9: "sigma_null"}, participating=[7, 8])

    assert {row.channel: row.note for row in rows} == {
        7: "", 8: "", 9: "sigma_null",
        10: "absent",                      # never in the window at all
    }
    text = T.render_trend_table(rows)
    assert [line.split()[0] for line in text.splitlines()[1:]] == [
        "7", "8", "!", "!"]
    assert "sigma_null" in text and "absent" in text

    # Before any window is judged there is no exclusion news, and inventing some
    # would flag every channel on round 1.
    assert all(row.note == "" for row in T.trend_rows(rounds, [7, 8, 9, 10]))


def test_trend_departure_sign_follows_the_direction_of_travel():
    """The sign is the whole addition: the gate's magnitude is blind to it."""
    rising = _fits(7, 1.0e-4, 1.1e-4, 1.3e-4)
    falling = _fits(7, 1.3e-4, 1.1e-4, 1.0e-4)

    assert T.trend_rows(rising, [7])[0].departure_rel > 0
    assert T.trend_rows(falling, [7])[0].departure_rel < 0
    assert "+" in T.render_trend_table(T.trend_rows(rising, [7]))
    assert "-" in T.render_trend_table(T.trend_rows(falling, [7]))

    # And this is why it is worth printing: the quantity the `[settle]` line
    # reports is identical for the two, to the digit.
    assert H.settle_deviations(rising, [7])[7] == pytest.approx(
        H.settle_deviations(falling, [7])[7])


def test_trend_table_leaves_every_settle_verdict_bit_identical(
        tmp_path, monkeypatch, capsys):
    """A view, never a decision. Same rounds, same verdict, same `[settle]` text.

    Also pins the cadence: the legend once, the column header under every round.
    """
    series = {18: [10_000.0], 19: [10_000.0],
              20: [10_000.0, 10_000.0, 13_000.0]}
    _plan_shown, shown = _scripted_settle(tmp_path, series)
    with_table = capsys.readouterr().out

    monkeypatch.setattr(H, "_print_trend", lambda *a, **k: None)
    _plan_hidden, hidden = _scripted_settle(tmp_path, series)
    without_table = capsys.readouterr().out

    assert (shown.verdict, shown.n_rounds, shown.projected,
            shown.apex_by_channel) == (hidden.verdict, hidden.n_rounds,
                                       hidden.projected, hidden.apex_by_channel)
    settle_lines = lambda text: [ln for ln in text.splitlines()      # noqa: E731
                                 if ln.startswith("[settle]")]
    assert settle_lines(with_table) == settle_lines(without_table)

    assert "[trend ]" not in without_table
    assert with_table.count("[trend ]    ch") == shown.n_rounds
    assert with_table.count("PROVISIONAL") == 1
    # Channel rows indent past the legend's; three channels under every round,
    # and narrow enough that a terminal does not wrap them.
    rows = [ln for ln in with_table.splitlines() if ln.startswith(" " * 12)]
    assert len(rows) == 3 * shown.n_rounds
    assert all(len(line) < 100 for line in rows)


def test_a_failing_trend_render_never_fails_the_settle_phase(tmp_path, monkeypatch):
    """Same guarantee the round observer already carries, for the same reason."""
    def _boom(*_args, **_kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(H, "_print_trend", _boom)
    _plan_used, outcome = _scripted_settle(
        tmp_path, {18: [10_000.0], 19: [10_000.0], 20: [10_000.0]})
    assert outcome.certified


# ── Q-series: the acquisition sequence ───────────────────────────────────────

def test_ok_verdict_makes_the_scout_row_the_measurement(tmp_path):
    """No follow-up written; the script bytes are untouched; one adaptive row."""
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 500.0})
    plan = _plan(tmp_path, channels="18,19,20")
    ctx = _context(tmp_path, manager, plan)
    planner = ScoutPlanner(site="validation", actuate=True)

    scout, follow_up = V.measure_adaptive(ctx, planner, 18)
    path = ctx.script_path(18, "adaptive")
    after = Path(path).read_bytes()

    assert scout.eis_params["eis_scout_verdict"] == "ok"
    assert follow_up is None
    assert b"6475m" in after                    # still the baseline grid
    arms = [r.arm for r in _rows(tmp_path)]
    assert arms == [R.ARM_SCOUT]


def test_scout_sweep_is_persisted_even_when_superseded(tmp_path):
    """The scout row IS the control arm; discarding it discards the comparison."""
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 30.0})
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    scout, follow_up = V.measure_adaptive(
        ctx, ScoutPlanner(site="validation", actuate=True), 18)

    assert scout.eis_params["eis_scout_verdict"] == "extend_low"
    assert follow_up is not None
    assert sorted(r.arm for r in _rows(tmp_path)) == [
        R.ARM_FOLLOW_UP, R.ARM_SCOUT]


def test_follow_up_records_scout_sweep_seconds(tmp_path):
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 30.0})
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    scout, follow_up = V.measure_adaptive(
        ctx, ScoutPlanner(site="validation", actuate=True), 18)
    assert follow_up.eis_params["eis_scout_sweep_s"] == pytest.approx(
        scout.measurement_time_s)
    row = next(r for r in _rows(tmp_path) if r.arm == R.ARM_FOLLOW_UP)
    assert "eis_scout_sweep_s" in row.params


def test_max_follow_ups_one_takes_exactly_one(tmp_path):
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 30.0})
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    planner = ScoutPlanner(site="validation", actuate=True)
    built = []
    real = planner.build_follow_up
    planner.build_follow_up = lambda *a, **k: built.append(1) or real(*a, **k)

    V.measure_adaptive(ctx, planner, 18)
    assert len(built) == 1


def test_channels_are_interleaved_not_blocked(tmp_path):
    """R and B for channel k both precede R for channel k+1."""
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 30.0, 19: 30.0})
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19"))
    V.run_cells(ctx, ScoutPlanner(site="validation", actuate=True), [18, 19])

    order = [(r.channel, r.arm) for r in _rows(tmp_path)]
    first_ch19 = next(i for i, (ch, _) in enumerate(order) if ch == 19)
    assert all(ch == 18 for ch, _ in order[:first_ch19])
    assert order[0] == (18, R.ARM_REFERENCE)
    assert order[first_ch19] == (19, R.ARM_REFERENCE)


def test_order_alternate_flips_within_the_cell(tmp_path):
    from softae.core.eis_scout_scripts import ScoutPlanner

    manager = _manager({18: 500.0, 19: 500.0})
    plan = _plan(tmp_path, channels="18,19", order="alternate")
    ctx = _context(tmp_path, manager, plan)
    V.run_cells(ctx, ScoutPlanner(site="validation", actuate=True), [18, 19])

    order = [(r.channel, r.arm) for r in _rows(tmp_path)]
    assert order[0] == (18, R.ARM_REFERENCE)      # odd cell: reference first
    assert order[2] == (19, R.ARM_SCOUT)          # even cell: adaptive first


def test_drift_check_reruns_the_first_n_channels(tmp_path):
    manager = _manager()
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20",
                                            drift_check=2))
    V.drift_check(ctx, [18, 19, 20])
    ends = [r.channel for r in _rows(tmp_path) if r.arm == R.ARM_REFERENCE_END]
    assert ends == [18, 19]


def test_scripts_are_written_run_scoped_not_to_bare_tempdir(tmp_path):
    """The operator's GUI is assumed live and owns `%TEMP%/softae_testing.mscr`."""
    import tempfile

    manager = _manager()
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    path = Path(ctx.script_path(18, R.ARM_REFERENCE))
    assert path.parent == ctx.run_dir / "scripts"
    assert Path(tempfile.gettempdir()).resolve() != path.parent.resolve()
    assert path.name == "ch18_reference.mscr"
    V.measure_reference(ctx, 18, R.ARM_REFERENCE)
    assert path.exists()                           # a durable run artifact


# ── R-series: persistence and resume ─────────────────────────────────────────

def test_each_sweep_is_recorded_before_the_next_begins(tmp_path):
    """Nothing is batched: the row count after sweep k is k."""
    manager = _manager()
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    for index, channel in enumerate([18, 19, 20], start=1):
        V.measure_reference(ctx, channel, R.ARM_REFERENCE)
        assert len(_rows(tmp_path)) == index


def test_no_nan_is_ever_written_into_eis_params_json(tmp_path):
    """A bare `NaN` is invalid JSON and makes the row unreadable to JSON1."""
    manager = _manager({18: 5.0})               # open arc -> apex is NaN
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    grid = EISParams.from_preset("Quick")
    path = ctx.script_path(18, "adaptive")
    eis_run_mscrbuild(path, mux_ch=18, mVac=grid.mv_ac, f_hi=grid.f_hi,
                      f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
    V.persist(ctx, V.acquire(ctx, 18, {}, path), R.ARM_SCOUT)

    db = R.resolve_db(Path(tmp_path))
    raw = sqlite3.connect(db).execute(
        "SELECT eis_params_json FROM measurements").fetchone()[0]
    assert "NaN" not in raw
    json.loads(raw)                                        # strict JSON parses
    assert sqlite3.connect(db).execute(
        "SELECT json_extract(eis_params_json, '$.eis_validation_arm') "
        "FROM measurements").fetchone()[0] == R.ARM_SCOUT


def test_provenance_keys_are_all_written(tmp_path):
    manager = _manager()
    ctx = _context(tmp_path, manager, _plan(tmp_path, channels="18,19,20"))
    V.measure_reference(ctx, 18, R.ARM_REFERENCE)
    params = _rows(tmp_path)[0].params
    for key in ("eis_validation_name", "eis_validation_arm",
                "eis_validation_cell", "eis_validation_rh_sp_pct",
                "eis_validation_temp_sp_C", "eis_validation_hold_epoch",
                "eis_validation_hold_certified", "eis_validation_hold_excursion",
                "eis_validation_seq", "eis_validation_arc_state",
                "eis_validation_f_lo_hz", "eis_validation_band_min_decades"):
        assert key in params, key
    assert params["eis_validation_cell"] == "18:30:25:1"


def test_resume_refuses_on_a_changed_plan(tmp_path):
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "rs",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0"]) == V.EXIT_OK
    # A different channel set is a different experiment.
    assert V.main(["run", "--channels", "18,19,20,21", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "rs",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "0", "--resume"]) == V.EXIT_FAILED


def test_resume_reuses_the_run_id_skips_complete_cells_and_bumps_the_epoch(tmp_path):
    argv = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--validation-name", "rs2",
            "--project", str(tmp_path), "--mock", "--min-treatment", "1",
            "--drift-check", "0"]
    assert V.main(argv) == V.EXIT_OK
    first = _rows(tmp_path, "rs2")
    assert first
    run_ids = {r.run_id for r in first}

    assert V.main(argv + ["--resume"]) == V.EXIT_OK
    after = _rows(tmp_path, "rs2")
    assert len(after) == len(first)                 # nothing complete re-measured
    assert {r.run_id for r in after} == run_ids     # start_run not called again

    spec = R.load_checkpoint(R.resolve_db(Path(tmp_path)), "rs2")
    assert spec["hold_epoch"] == 2                  # a park ended the condition


def test_a_settle_row_is_excluded_from_every_assembled_cell(tmp_path):
    """**The settle sweeps are on disk now, and no reader may see them.**

    Two runs died in this gate and left an EMPTY `eis/` directory, so "was the
    film moving or were the fits failing?" could not be asked without repeating
    the hold. Persisting them answers that -- and the objection it overturns
    ("pre-equilibration rows in the same validation the reporter reads") is
    answered by the TAG, so the tag has to actually hold.

    TWO gaps, and closing either alone leaves the other open. `load_records`
    filters the arm, which closes the reporting path; and `assemble_cells` used
    to create a `Cell` for ANY row carrying `eis_validation_cell`, so a settle
    row handed to it directly still produced a cell -- an empty one, reported as
    a population.
    """
    argv = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--validation-name", "st",
            "--project", str(tmp_path), "--mock", "--min-treatment", "1",
            "--drift-check", "0"]
    assert V.main(argv) == V.EXIT_OK

    db = R.resolve_db(Path(tmp_path))
    # They really were persisted -- otherwise every assertion below is vacuous.
    everything = R.load_records(db, "st", include_settle=True)
    settle_rows = [r for r in everything if r.arm == R.ARM_SETTLE]
    assert settle_rows, "the settle sweeps must reach the store"
    # ...and they are marked as what they are: taken before the gate spoke.
    assert {r.params["eis_validation_hold_certified"] for r in settle_rows} == {
        R.PRE_SETTLE}
    assert R.PRE_SETTLE not in R.CERTIFIED_STILL

    # The default excludes them, in the one place every reader goes through.
    default = R.load_records(db, "st")
    assert all(r.arm != R.ARM_SETTLE for r in default)
    assert len(default) == len(everything) - len(settle_rows)

    # ...and the second gap: handed the rows DIRECTLY, `assemble_cells` still
    # will not build a cell out of one.
    assert R.assemble_cells(settle_rows) == []
    assert {c.key for c in R.assemble_cells(everything)} == {
        c.key for c in R.assemble_cells(default)}

    # The reporter, which reads through `load_records`, never sees them.
    payload = R.generate(db, "st", min_treatment=1)
    assert payload["completeness"]["n_sweeps"] == len(default)
    # And `n_recorded` stays the answer to "did this run measure anything?".
    finished = [e for e in _stream(_only_run_dir(tmp_path))
                if e["type"] == "run_finished"][0]
    assert finished["n_recorded"] == len(default)


def test_resume_rediscards_a_partial_cell(tmp_path):
    """Half a pair yields no deviation, so the cell is re-run in full."""
    manager = _manager()
    plan = _plan(tmp_path, channels="18,19")
    ctx = _context(tmp_path, manager, plan)
    V.measure_reference(ctx, 18, R.ARM_REFERENCE)          # reference only
    done = V.complete_cells(ctx.data_store, plan)
    assert done == set()

    from softae.core.eis_scout_scripts import ScoutPlanner

    V.measure_adaptive(ctx, ScoutPlanner(site="validation", actuate=True), 18)
    assert V.complete_cells(ctx.data_store, plan) == {"18:30:25:1"}


def test_no_new_data_store_columns(tmp_path):
    """Provenance rides in eis_params_json: no DDL, no migration, no epoch."""
    from softae.core.data_store import DataStore

    before = _schema(DataStore(tmp_path / "a"))
    manager = _manager()
    ctx = _context(tmp_path / "b", manager, _plan(tmp_path, channels="18,19,20"))
    V.measure_reference(ctx, 18, R.ARM_REFERENCE)
    assert _schema(ctx.data_store) == before


def _schema(store):
    rows = store._conn.execute(
        "SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
    return [tuple(r) for r in rows]


# ── M-series: the mock backend ───────────────────────────────────────────────

def test_mock_backend_reads_the_grid_back_from_the_mscr(tmp_path):
    from softae.drivers.mscr_library import eis_segmented_mscrbuild

    path = tmp_path / "seg.mscr"
    eis_segmented_mscrbuild(str(path), mux_ch=18,
                            segments=[(200_000, 20_000, 10), (20_000, 2_000, 24)])
    from softae.drivers.mscr_library import resolve_segments

    segments = M.parse_mscr_grid(path)
    # `resolve_segments` nudges a TOUCHING boundary one log-step inward, and
    # the parser reports what was EMITTED -- so this pins the emitter's real
    # output, not the planner's request. Reading the plan would have missed it.
    assert segments == resolve_segments(
        [(200_000, 20_000, 10), (20_000, 2_000, 24)])
    assert segments[1][0] < 20_000.0

    freq = M.grid_frequencies(segments)
    assert freq.size == 34
    assert freq[0] == pytest.approx(200_000.0)
    assert freq[-1] == pytest.approx(2_000.0)

    spectrum = M.MockRig(default_apex_hz=30.0).measure(18, path)
    assert spectrum.shape == (34, 5)
    assert spectrum[0, 0] == pytest.approx(200_000.0)


def test_mock_backend_inverts_the_frequency_literal(tmp_path):
    """The 1000x trap: `6475m` is 6.475 Hz, not 6475."""
    from softae.drivers.mscr_library import mscr_freq_literal, quantize_hz

    assert M.literal_to_hz("6475m") == pytest.approx(6.475)
    assert M.literal_to_hz("200000") == pytest.approx(200_000.0)
    for hz in (0.016, 0.228, 1.351, 6.475, 3912.0, 200_000.0):
        snapped = quantize_hz(hz)
        assert M.literal_to_hz(mscr_freq_literal(snapped)) == pytest.approx(snapped)
    with pytest.raises(ValueError):
        M.literal_to_hz("1.5")


def test_mock_grid_actually_changes_the_spectrum(tmp_path):
    """The whole reason this backend exists: a different script, a different sweep."""
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    rig = M.MockRig(default_apex_hz=30.0)
    spectra = {}
    for preset in ("Quick", "Extended"):
        grid = EISParams.from_preset(preset)
        path = tmp_path / f"{preset}.mscr"
        eis_run_mscrbuild(str(path), mux_ch=18, mVac=grid.mv_ac, f_hi=grid.f_hi,
                          f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
        spectra[preset] = rig.measure(18, path)
    assert spectra["Quick"].shape[0] == 27
    assert spectra["Extended"].shape[0] == 53
    assert spectra["Quick"][-1, 0] == pytest.approx(6.475, rel=1e-6)
    assert spectra["Extended"][-1, 0] == pytest.approx(1.351, rel=1e-6)


def test_shipped_mock_espico_reads_the_script_it_was_handed(tmp_path):
    """Both mock backends answer the `.mscr`, so a Delta of 0 is a real 0.

    **This test used to assert the opposite, and the inversion is the point.**
    It was named `..._would_have_faked_a_null` and it pinned the defect: the
    shipped `MockESPico` ignored *mscrpath* and returned a fixed 41-point
    50 kHz -> 1 Hz sweep seeded from the channel, so a reference sweep and a
    scout sweep on one channel came back **bit-identical**, every Delta was
    exactly 0, and a mock report was a perfect null indistinguishable from a
    real result. That was the whole justification for building
    `GridAwareMockPico`.

    T11.56 fixed the shipped mock instead, so the old assertion now pins a
    behaviour that no longer exists. What survives is the property actually
    worth holding — **a Delta of zero must mean the two sweeps agreed, never
    that the backend could not tell them apart** — and it is now asserted of
    both backends rather than used to tell them apart.

    `GridAwareMockPico` is still exercised here because it is no longer
    redundant for the reason it was built: its remaining job is to bind a sweep
    to a shared `MockRig` (one sample, one drift clock, one `_designed_r1`
    register across both picos), which the base class does not do.
    """
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mock_espico import MockESPico
    from softae.drivers.mscr_library import eis_run_mscrbuild

    shipped = MockESPico("pico2", {})
    paths, expected_npts = [], []
    for preset in ("Quick", "Extended"):
        grid = EISParams.from_preset(preset)
        path = tmp_path / f"{preset}.mscr"
        eis_run_mscrbuild(str(path), mux_ch=18, mVac=grid.mv_ac, f_hi=grid.f_hi,
                          f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
        paths.append(str(path))
        expected_npts.append(grid.npts)

    a = shipped.sendscript_getdata(paths[0], str(tmp_path), 18)[0]
    b = shipped.sendscript_getdata(paths[1], str(tmp_path), 18)[0]
    # The script's own point counts, not the module's fixed 41.
    assert (a.shape[0], b.shape[0]) == tuple(expected_npts)
    assert a.shape[0] != b.shape[0]                # the grid reached the sweep
    assert not np.array_equal(a[:, 0], b[: a.shape[0], 0])   # and the axis differs

    grid_aware = M.GridAwareMockPico("pico2", {}, rig=M.MockRig())
    c = grid_aware.sendscript_getdata(paths[0], str(tmp_path), 18)[0]
    d = grid_aware.sendscript_getdata(paths[1], str(tmp_path), 18)[0]
    assert c.shape != d.shape

    # The fallback is the one path that still returns the fixed grid, and it is
    # reachable: many callers hand over a path that was never written. It must
    # stay a LOUD fallback, not a silent substitution.
    fallback = shipped.sendscript_getdata(str(tmp_path / "never_written.mscr"),
                                          str(tmp_path), 18)[0]
    assert fallback.shape == (41, 5)


def test_shipped_mock_espico_produces_a_measurable_sigma(tmp_path):
    """The mock's channels reach the engine as sigma VALUES, not bounds.

    T11.56's actual subject. Before it, **every** channel the mock produced came
    back `sigma_S_per_cm = NULL` under the shipped gated engine — the R1 family
    was drawn log-uniform in [1e6, 1e9] (a floor above the real-film mean of
    6.8e5), the CPE exponent was fixed at the real population's least-lossy
    quartile, and the sweep ignored the script. Every mock-rig rehearsal in the
    tree was therefore silently sigma-free, and nothing was red.

    This asserts the property directly rather than the constants behind it, so
    it stays true if the family is retuned again and goes red if the mock stops
    being measurable. It fails on the pre-T11.56 generator (0 of 4).
    """
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.eis.geometry import CellConstant
    from softae.analysis.eis_data import EISResult
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mock_espico import MockESPico
    from softae.drivers.mscr_library import eis_run_mscrbuild

    grid = EISParams.from_preset("Quick")
    cell = CellConstant(L_gap_cm=0.2, L_stripe_cm=0.2, thickness_cm=0.05,
                        thickness_method="nominal")
    pico = MockESPico("pico1", {})

    modes, sigmas = [], []
    for chan in (3, 9, 17, 26):
        path = tmp_path / f"ch{chan}.mscr"
        eis_run_mscrbuild(str(path), mux_ch=chan, mVac=grid.mv_ac,
                          f_hi=grid.f_hi, f_lo=grid.f_lo_mHz, npts=grid.npts,
                          mVdc=grid.mv_dc)
        raw = pico.sendscript_getdata(str(path), str(tmp_path), chan)
        assert np.asarray(raw[0]).shape[0] == grid.npts
        report = analyze_spectrum(
            EISResult.from_raw(raw, channel=chan), cell=cell, engine="gated")
        modes.append(report.sigma.mode)
        sigmas.append(report.sigma.value)

    assert modes == ["value"] * 4, f"expected four sigma values, got {modes}"
    # The measured real-film population's own scale: mean sigma 2.8e-5 S/cm.
    # A decade either side, so this pins the order of magnitude and not a fit.
    assert all(2.8e-6 < s < 2.8e-4 for s in sigmas), sigmas


def test_mock_apex_places_a_cell_in_each_population(tmp_path):
    from softae.analysis.eis.arc import arc_closure
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    plan = _plan(tmp_path)
    grid = EISParams.from_preset("Extended")
    path = tmp_path / "ref.mscr"
    eis_run_mscrbuild(str(path), mux_ch=18, mVac=grid.mv_ac, f_hi=grid.f_hi,
                      f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)

    observed = {}
    for commanded in (5.0, 30.0, 200.0):
        rig = M.MockRig(default_apex_hz=commanded)
        spectrum = rig.measure(18, path)
        closure = arc_closure(spectrum[:, 0], spectrum[:, 4])
        observed[commanded] = H.classify_apex(
            float(closure.f_apex_interior_hz), plan)
    assert observed == {5.0: R.UNRESOLVED, 30.0: R.TREATMENT, 200.0: R.CONTROL}


def test_mock_drift_moves_sigma_at_the_injected_size():
    """Without a virtual clock a mock run finishes in ms and Delta_hold is 0."""
    rig = M.MockRig(default_apex_hz=30.0, drift_decades_per_hour=0.5,
                    virtual_s_per_sweep=3600.0)
    r_start = rig.r1_now(18)
    rig._sweeps = 1                                # one virtual hour later
    r_end = rig.r1_now(18)
    # sigma = K/R, so a +0.5 dec sigma drift is a -0.5 dec R drift.
    assert math.log10(r_start / r_end) == pytest.approx(0.5, abs=1e-9)


def test_mock_drift_is_seen_by_the_settle_gate(tmp_path):
    """A moving sample must not certify as settled."""
    manager = _manager(drift=3.0)
    plan = _plan(tmp_path, channels="18,19,20")
    plan.settle_max_hold_s = 1200.0
    ctx = _context(tmp_path, manager, plan)
    clock = H.VirtualClock()
    outcome = H.settle_phase(manager, plan, lambda ch: V._settle_sweep(ctx, ch),
                             sleep=clock.sleep, now=clock, min_hold_first_s=0.0)
    assert not outcome.certified


def test_r1_for_apex_inverts_the_apex_relation():
    from softae.drivers.mock_espico import _C0

    r1 = M.r1_for_apex(30.0)
    assert 1.0 / (2.0 * math.pi * r1 * _C0) == pytest.approx(30.0)
    with pytest.raises(ValueError):
        M.r1_for_apex(float("nan"))


def test_parse_apex_spec_accepts_a_scalar_and_a_per_channel_map():
    assert M.parse_apex_spec(None) == ({}, 30.0)
    assert M.parse_apex_spec("42") == ({}, 42.0)
    per_channel, default = M.parse_apex_spec("18:5,19:200")
    assert per_channel == {18: 5.0, 19: 200.0}
    assert default == 30.0


# ── Plan, projection, CLI ────────────────────────────────────────────────────

def test_projection_is_printed_before_anything_is_driven(tmp_path, capsys):
    assert V.cmd_run(_args(tmp_path, dry_run=True)) == V.EXIT_OK
    out = capsys.readouterr().out
    assert "Projected run" in out and "RESOLVING WINDOW" in out
    assert "nothing was heated and nothing was measured" in out


def test_fifteen_channel_projection_matches_the_measured_anchors(tmp_path):
    """The operator's set is 18-32: fifteen channels, all on pico2."""
    from softae.config.loader import pico_for_channel

    plan = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS, drift_check=3)
    assert len(plan.channels) == 15
    assert {pico_for_channel(c) for c in plan.channels} == {"pico2"}

    projection = H.project(plan)
    assert projection.reference_s == pytest.approx(120.42 * 15)
    assert projection.scout_s == pytest.approx(17.50 * 15)
    assert projection.follow_up_s == pytest.approx(37.19 * 15)
    assert projection.drift_s == pytest.approx(120.42 * 3)
    assert projection.measurement_low_s / 60 == pytest.approx(40.5, abs=0.1)
    assert projection.measurement_high_s / 60 == pytest.approx(49.8, abs=0.1)


def test_the_projected_round_period_is_the_sweep_block_plus_the_sleep(tmp_path):
    """**The ceiling bought 10 rounds where the projection promised 17.**

    `default_round_period_s` is documented as "a round's cost plus a chosen
    buffer" -- and `settle_phase` sweeps the whole board and THEN sleeps that
    full period on top, so a round costs the block twice. The projection quoted
    the sleep alone, which is why 5400 s read as 17 rounds and delivered 10.

    The pacing is deliberately NOT repaired: shortening the sleep would halve the
    rate window's span and double every interval. What moves is the number that
    is printed.
    """
    from softae.workflows.equilibration import default_round_period_s

    plan = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS)
    projection = H.project(plan)
    n = len(plan.channels)
    sleep_s = default_round_period_s(plan.baseline_preset, n)

    # The sweep block is exactly the scout column of this same projection: the
    # settle rounds sweep the baseline preset on every channel.
    assert projection.settle_round_s == pytest.approx(projection.scout_s + sleep_s)
    assert projection.settle_round_s > sleep_s * 1.5
    # And the helper agrees with the projection, since the ceiling is derived
    # from it and a second derivation would be a second answer.
    assert H.achieved_round_period_s(plan.baseline_preset, n) == pytest.approx(
        projection.settle_round_s)


def test_the_ceiling_is_stated_in_rounds_and_derived_from_the_period(
        tmp_path, capsys):
    """A ceiling in seconds is a promise about a quantity no criterion consumes.

    Every gate here reads a TRAILING window measured in rounds -- six of them for
    the rate criterion -- so the budget is stated in rounds and converted at the
    achieved period. A typed `--settle-max-hold-s` still wins, and the run says
    it is an override rather than silently discarding the rounds budget.
    """
    plan = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS)
    assert plan.settle_max_rounds == H.DEFAULT_SETTLE_MAX_ROUNDS == 14
    assert plan.settle_max_hold_typed is False
    assert plan.settle_max_hold_s == pytest.approx(
        14 * H.project(plan).settle_round_s)
    # ...which is not the fixed number it replaced, and is bigger than it.
    assert plan.settle_max_hold_s > H.DEFAULT_SETTLE_MAX_HOLD_S

    fewer = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS, settle_max_rounds=6)
    assert fewer.settle_max_rounds == 6
    assert fewer.settle_max_hold_s == pytest.approx(
        6 * H.project(fewer).settle_round_s)

    typed = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS, settle_max_hold_s=3600)
    assert typed.settle_max_hold_typed is True
    assert typed.settle_max_hold_s == pytest.approx(3600.0)

    # The projection names the rounds, and names the override when there is one.
    text = H.render_projection(plan, H.project(plan))
    assert "SWEEP BLOCK PLUS THE SLEEP" in text
    assert "--settle-max-rounds 14" in text
    assert "TYPED and OVERRIDES" not in text
    override = H.render_projection(typed, H.project(typed))
    assert "TYPED and OVERRIDES" in override
    capsys.readouterr()


def test_longest_reference_widens_the_window_and_costs_more(tmp_path):
    extended = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS)
    longest = _plan(tmp_path, channels=V.EXAMPLE_CHANNELS,
                    reference_preset="Longest")
    width = math.log10(extended.baseline_ok_hz / extended.ref_close_hz)
    wider = math.log10(longest.baseline_ok_hz / longest.ref_close_hz)
    assert width == pytest.approx(0.68, abs=0.01)
    assert wider == pytest.approx(1.45, abs=0.01)
    assert wider / width == pytest.approx(2.1, abs=0.1)
    assert (H.project(longest).reference_s / H.project(extended).reference_s
            == pytest.approx(4.3, abs=0.1))


def test_baseline_defaults_from_configuration_and_says_from_where(tmp_path):
    preset, source = V.resolve_baseline(None)
    assert preset == "Quick"
    assert "measurement_spec" in source
    assert V.resolve_baseline("Standard") == ("Standard", "--baseline")


def test_baseline_equal_to_the_reference_empties_the_window(tmp_path):
    """Pins why --baseline must not default to the reference preset."""
    plan = _plan(tmp_path, baseline="Extended")
    assert plan.ref_close_hz == pytest.approx(plan.baseline_ok_hz)


def test_fingerprint_moves_with_the_experiment_not_with_the_timeouts(tmp_path):
    base = _plan(tmp_path)
    assert _plan(tmp_path).fingerprint() == base.fingerprint()
    assert _plan(tmp_path, rh_approach_timeout_s=999).fingerprint() == (
        base.fingerprint())
    assert _plan(tmp_path, channels="18,19,20,21").fingerprint() != (
        base.fingerprint())


def test_setpoints_and_name_are_required():
    for missing in ("--rh-setpoint-pct", "--temp-setpoint-c", "--validation-name"):
        argv = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                "--temp-setpoint-c", "25", "--validation-name", "n"]
        index = argv.index(missing)
        del argv[index:index + 2]
        with pytest.raises(SystemExit):
            V.build_parser().parse_args(argv)


def test_report_subcommand_is_wired(tmp_path, capsys):
    assert V.main(["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
                   "--temp-setpoint-c", "25", "--validation-name", "rep",
                   "--project", str(tmp_path), "--mock", "--min-treatment", "1",
                   "--drift-check", "1"]) == V.EXIT_OK
    out = tmp_path / "report.json"
    assert V.main(["report", "--validation-name", "rep",
                   "--project", str(tmp_path), "--out", str(out),
                   "--min-treatment", "1"]) == V.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == R.REPORT_SCHEMA
    assert payload["mock"] is True
    assert payload["outcome"] == R.OUTCOME_WITHHELD
    assert "(MOCK)" in capsys.readouterr().out


def test_console_script_is_registered():
    text = Path(__file__).resolve().parents[1].joinpath(
        "pyproject.toml").read_text(encoding="utf-8")
    assert 'softae-eis-validate = "softae.tools.eis_validate:main"' in text


class TestRunRowFinalization:
    """`_enter_run`'s `start_run` had no matching `finish_run` on any exit path.

    A row left with `finished_at` NULL is byte-for-byte what a *crashed* run
    looks like, so a validation that completed perfectly was read at the next GUI
    launch as an unclean shutdown, offered a recovery park of the rig, and had
    its row permanently relabelled `interrupted`. Every path below goes through
    `--mock`, which is also the answer to "does the mock path finalize" -- it
    starts a real row in a real store and closes it the same way.
    """

    ARGV = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--mock", "--min-treatment", "1",
            "--drift-check", "0"]

    def _run(self, tmp_path, name="fin", *extra):
        return V.main(self.ARGV + ["--validation-name", name,
                                   "--project", str(tmp_path), *extra])

    def _outcomes(self, tmp_path):
        """How each run in the project ended, oldest first."""
        from softae.core.data_store import DataStore

        with DataStore(Path(tmp_path)) as ds:
            run_ids = [r[0] for r in ds._conn.execute(
                "SELECT run_id FROM experiments ORDER BY started_at")]
            return [ds.run_outcome(run_id) for run_id in run_ids]

    def test_a_completed_validation_closes_its_row_done(self, tmp_path):
        """`done`, not `error`: the `finally` catch-all must not overwrite it."""
        assert self._run(tmp_path) == V.EXIT_OK
        assert self._outcomes(tmp_path) == [{"status": "done", "finished": True}]

    def test_a_completed_validation_is_not_reported_as_an_unclean_shutdown(
            self, tmp_path):
        """The defect as the operator met it, pinned at its own surface."""
        from softae.core.data_store import DataStore

        self._run(tmp_path)
        with DataStore(Path(tmp_path)) as ds:
            assert ds.unfinished_runs() == []

    def test_a_refusal_closes_its_row_aborted(self, tmp_path, monkeypatch):
        """A refusal is a decision, not an accident -- and not an interruption.

        The approach timeout refuses *after* the row exists, which is the only
        reason this path needs the finalizer at all.
        """
        import softae.workflows.equilibration as EQ
        from softae.workflows.equilibration import ApproachOutcome

        monkeypatch.setattr(EQ, "approach_setpoint",
                            lambda read_pv, target, *, axis, **kw: ApproachOutcome(
                                axis=axis, target=target, reached=False,
                                elapsed_s=1.0, pv_final=99.0, n_samples=1))
        assert self._run(tmp_path, "ref") == V.EXIT_FAILED
        assert self._outcomes(tmp_path) == [{"status": "aborted", "finished": True}]

    def test_a_ctrl_c_closes_its_row_interrupted(self, tmp_path, monkeypatch):
        monkeypatch.setattr(H.HoldWatch, "poll",
                            lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
        assert self._run(tmp_path, "kb") == V.EXIT_INTERRUPTED
        assert self._outcomes(tmp_path) == [
            {"status": "interrupted", "finished": True}]

    def test_an_unnamed_failure_closes_its_row_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(H.HoldWatch, "poll",
                            lambda self: (_ for _ in ()).throw(
                                RuntimeError("the mux stopped replying")))
        assert self._run(tmp_path, "err") == V.EXIT_FAILED
        assert self._outcomes(tmp_path) == [{"status": "error", "finished": True}]

    def test_a_finalization_failure_does_not_fail_the_run(self, tmp_path,
                                                          monkeypatch):
        """Recording *how* a run ended must not decide *whether* it succeeded."""
        from softae.core.data_store import DataStore

        def _boom(self, *_a, **_kw):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(DataStore, "finish_run", _boom)
        assert self._run(tmp_path) == V.EXIT_OK

    def test_a_resumed_validation_closes_the_row_it_re_entered(self, tmp_path):
        """`--resume` adopts the existing run_id, so it closes that same row."""
        assert self._run(tmp_path, "rf") == V.EXIT_OK
        assert self._run(tmp_path, "rf", "--resume") == V.EXIT_OK
        # One row, not two: the resume re-entered rather than starting a run.
        assert self._outcomes(tmp_path) == [{"status": "done", "finished": True}]

    def test_a_refused_resume_leaves_the_earlier_row_and_the_next_resume_intact(
            self, tmp_path):
        """A `ResumeMismatch` names a *different* plan's row. It stamps nothing.

        And finalizing never blocks resuming: `_enter_run` resumes off the
        campaign checkpoint and `_remaining_channels` off the measurements, so
        neither consults the run row's status.
        """
        assert self._run(tmp_path, "rf2") == V.EXIT_OK
        mismatch = V.main(
            ["run", "--channels", "18,19,20,21", "--rh-setpoint-pct", "30",
             "--temp-setpoint-c", "25", "--mock", "--min-treatment", "1",
             "--drift-check", "0", "--validation-name", "rf2",
             "--project", str(tmp_path), "--resume"])
        assert mismatch == V.EXIT_FAILED
        assert self._outcomes(tmp_path) == [{"status": "done", "finished": True}]
        assert self._run(tmp_path, "rf2", "--resume") == V.EXIT_OK

    def test_the_checkpoint_loop_state_is_deliberately_left_running(self, tmp_path):
        """Not an oversight, and not a second unclosed liveness claim.

        The checkpoint is a *resume point*, which outlives the process on
        purpose: a park ends the condition and `--resume` re-enters. The row
        that answers "did this process die" is `experiments`, and it is now
        closed. Pinned so nobody 'fixes' the checkpoint to a terminal value and
        breaks resume in the process.
        """
        from softae.core.data_store import DataStore

        assert self._run(tmp_path, "ls") == V.EXIT_OK
        with DataStore(Path(tmp_path)) as ds:
            checkpoint = ds.campaign_checkpoint(V.checkpoint_campaign("ls"))
            assert checkpoint["loop_state"] == "running"
            assert ds.unfinished_runs() == []


class _ParkResult:
    def summary(self) -> str:
        return "parked (test double)"


# ── Rig claim ────────────────────────────────────────────────────────────────

def _boom(*_a, **_kw):
    raise AssertionError("this must not be reached")


async def _boom_async(*_a, **_kw):
    raise AssertionError("no port may be opened on this path")


class _UnplaceableDriver(BaseInstrument):
    """A driver `session_is_simulated` cannot place -- which is what "real" means.

    It opens nothing and moves nothing: `connect` sets a state field and returns.
    The only property it exists to carry is the one that decides the claim -- it
    is an instance of no shipped mock class, exactly as a bench `Keithley2400`
    is an instance of no shipped mock class.
    """

    async def connect(self) -> None:
        self._state = InstrumentState.CONNECTED

    async def disconnect(self) -> None:
        self._state = InstrumentState.DISCONNECTED

    def status(self) -> dict:
        return {"name": self.name, "state": self._state.name, "error": None}


def _reads_as_real(manager, name="keithley"):
    """Swap one driver so `manager` reads as a REAL rig, and check that it did.

    `session_is_simulated` used to ask whether a driver's class *name* began with
    `Mock`, and `_manager()` installs `GridAwareMockPico`, `FastMockTempController`
    and `FastMockRHController` -- simulated subclasses that carry no such prefix --
    so a plain `_manager()` read as real and a claim was taken. `f510af2` replaced
    the prefix rule with `isinstance` against the shipped mock classes, which is
    the correct predicate and which subclassing survives. `_manager()` therefore
    reads as *simulated* now, the claim is skipped, and every assertion in
    `TestRigClaim` would be about a lock that was never taken.

    So the "this session opens real ports" fact these tests need is now stated
    where the predicate actually reads it, rather than smuggled in through a
    naming accident. `keithley` is the instrument taken over because this tool
    never touches it and it is not in `MOTION_INSTRUMENTS`, so the arming
    interlock's separate, name-based probe is left seeing an all-mock rig and
    stays the documented no-op it is.

    The assertion is the point of the helper. When the predicate next changes,
    one named failure says so instead of six tests failing as `assert 1 == 0`.
    """
    from softae.core.rig_session import session_is_simulated

    existing = manager.get(name)
    manager._instruments[name] = _UnplaceableDriver(
        name, dict(getattr(existing, "config", {}) or {}))
    assert session_is_simulated(manager) is False, (
        "TestRigClaim's manager still reads as simulated: no claim will be taken "
        "and every assertion below would be about an absent lock")
    return manager


class TestRigClaim:
    """The tool holds the rig for exactly as long as it holds the ports.

    `gui/app.py` claims the rig when it opens ports; this tool claimed nothing,
    so an operator who opened the GUI mid-sweep got a window whose own claim
    *succeeded* -- the rig read free -- and which then connected onto the serial
    ports the run was mid-sweep on. `owner_pid` made such a run's **record**
    safe. Everything below is about its **ports**.

    None of these runs passes `--mock`, deliberately: `--mock` is the one mode
    that claims nothing, so a claim test written under it would assert against
    the exemption instead of the claim. But `--mock` is no longer the *only*
    thing that claims nothing -- `session_is_simulated` now recognises the
    fast-clock mock subclasses this harness installs -- so declining the flag is
    no longer enough on its own. `_run` states the missing half through
    `_reads_as_real`, and nothing here opens a real port: the stand-in driver's
    `connect` assigns a field.
    """

    ARGV = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--min-treatment", "1",
            "--drift-check", "0", "--yes"]

    @pytest.fixture(autouse=True)
    def _isolated(self, tmp_path, monkeypatch):
        """A per-test lock scope, and a park that commands nothing.

        Narrower than `conftest`'s session-wide redirect on purpose: a lock left
        behind by one test here must not be readable by the next one.
        """
        import softae.core.run_lock as RL
        import softae.core.safe_park as SP

        monkeypatch.setattr(RL, "DEFAULT_SCOPE", tmp_path / "rig_scope")
        monkeypatch.setattr(SP, "safe_park", lambda manager, **kw: _ParkResult())

    @pytest.fixture()
    def quiet_block(self, monkeypatch):
        """Stub everything downstream of the claim.

        `--mock` is what collapses this harness's pacing, and these runs are not
        `--mock`: an unstubbed `_establish_condition` is real minutes of thermal
        approach against a mock that moves on the wall clock. None of it is what
        these tests pin.
        """
        monkeypatch.setattr(V, "_establish_condition", lambda *_a, **_kw: None)
        monkeypatch.setattr(V, "run_cells", lambda *_a, **_kw: None)
        monkeypatch.setattr(V, "drift_check", lambda *_a, **_kw: None)
        monkeypatch.setattr(V, "_write_report", lambda *_a, **_kw: None)

    def _run(self, tmp_path, monkeypatch, *, manager=None, name="claim", extra=()):
        # The manager is built *before* the patch: `_manager` calls the very
        # `create_manager` being replaced, so patching first is a recursion.
        rig = _reads_as_real(_manager() if manager is None else manager)
        monkeypatch.setattr("softae.drivers.factory.create_manager",
                            lambda **_kw: rig)
        return V.main(self.ARGV + ["--validation-name", name,
                                   "--project", str(tmp_path), *extra])

    @staticmethod
    def _outcomes(tmp_path):
        from softae.core.data_store import DataStore

        with DataStore(Path(tmp_path)) as ds:
            run_ids = [r[0] for r in ds._conn.execute(
                "SELECT run_id FROM experiments ORDER BY started_at")]
            return [ds.run_outcome(run_id) for run_id in run_ids]

    @staticmethod
    def _holder():
        from softae.core.run_lock import RunLock

        return RunLock(pid=424242, what="gui:desktop",
                       started_at="2026-08-19T14:02:00+00:00", host="bench")

    # -- the claim itself ----------------------------------------------------

    def test_a_run_claims_the_rig_naming_its_run_id(self, tmp_path, monkeypatch,
                                                    quiet_block):
        """`tool:eis-validate:<run_id>` -- third field FILLED, per the grammar.

        `gui:desktop` omits it because a window is not a run. This is a run, so a
        trailing bare colon would assert "there is a run id and it is blank".
        """
        from softae.core.run_lock import read_run_lock

        seen = {}

        def _peek(ctx, _plan, _channels):
            # The lock **or `None`** -- "no claim was taken" and "a claim with
            # empty fields" are different facts and are not spelled alike. Judged
            # outside the run, never in here: an exception raised inside
            # `_establish_condition` is caught by `cmd_run` and re-emerges as
            # EXIT_FAILED, which is how a missing claim spent seven gates
            # presenting itself as `assert 1 == 0`.
            seen.update(lock=read_run_lock(), run_id=ctx.run_id)

        monkeypatch.setattr(V, "_establish_condition", _peek)
        assert self._run(tmp_path, monkeypatch) == V.EXIT_OK
        assert seen["lock"] is not None, "the run held the ports and claimed nothing"
        assert seen["lock"].what == f"{V.CLAIM_KIND}:{seen['run_id']}"
        assert V.CLAIM_KIND == "tool:eis-validate"

    def test_the_claim_names_this_runs_own_run_directory(self, tmp_path,
                                                          monkeypatch, quiet_block):
        """The field a watcher discovers the run through -- and it is OURS.

        It was empty while this harness published nothing, on
        `claim_rig_session`'s own argument: a directory holding some *other*
        run's stream, offered as the live holder's, is a lie. The stream is now
        opened into this run's directory BEFORE the claim is taken, so by the
        time the lock file exists the directory it names already holds this
        run's `events.jsonl` with `run_started` in it. Both halves are asserted,
        because the ordering is what makes the field honest.
        """
        from softae.core.campaign_events import events_path
        from softae.core.run_lock import read_run_lock

        seen = {}

        def _peek(ctx, _plan, _channels):
            seen.update(lock=read_run_lock(), run_dir=str(ctx.run_dir))

        monkeypatch.setattr(V, "_establish_condition", _peek)
        assert self._run(tmp_path, monkeypatch) == V.EXIT_OK
        assert seen["lock"] is not None, "the run held the ports and claimed nothing"
        assert seen["lock"].log_path == seen["run_dir"]
        assert events_path(seen["lock"].log_path).exists()

    def test_the_claim_names_nothing_when_the_stream_could_not_be_opened(
            self, tmp_path, monkeypatch, quiet_block):
        """A directory a watcher would find nothing in is worse than no field.

        The objection that kept `log_path` empty is answered by the stream
        existing, so it comes straight back when the stream does not -- rather
        than advertising a run directory that carries no narration at all.
        """
        import softae.tools.eis_validate_narrate as NA
        from softae.core.run_lock import read_run_lock

        monkeypatch.setattr(NA, "open_narrator", lambda *_a, **_kw: None)
        seen = {}
        monkeypatch.setattr(
            V, "_establish_condition",
            lambda *_a, **_kw: seen.update(lock=read_run_lock()))
        assert self._run(tmp_path, monkeypatch) == V.EXIT_OK
        # Both halves, because this is the one test where "no claim" and "a claim
        # naming nothing" would read alike: an absent lock publishes no directory
        # either, so an assertion on the field alone would pass while the run held
        # the rig without saying so.
        assert seen["lock"] is not None, "the run held the ports and claimed nothing"
        assert seen["lock"].log_path == ""

    def test_the_claim_is_taken_before_any_port_is_opened(self, tmp_path,
                                                          monkeypatch, quiet_block):
        """Ordering is the whole point: a claim after `connect_all` holds nothing."""
        order = []
        rig = _manager()
        connect = rig.connect_all

        async def _watched_connect():
            from softae.core.run_lock import read_run_lock

            order.append(("connect", read_run_lock() is not None))
            return await connect()

        rig.connect_all = _watched_connect
        assert self._run(tmp_path, monkeypatch, manager=rig) == V.EXIT_OK
        assert order == [("connect", True)]

    # -- giving it back ------------------------------------------------------

    def test_a_completed_run_gives_the_rig_back(self, tmp_path, monkeypatch,
                                                quiet_block):
        from softae.core.run_lock import read_run_lock

        assert self._run(tmp_path, monkeypatch) == V.EXIT_OK
        assert read_run_lock() is None

    def test_an_unnamed_failure_gives_the_rig_back(self, tmp_path, monkeypatch,
                                                   quiet_block):
        from softae.core.run_lock import read_run_lock

        monkeypatch.setattr(V, "run_cells", lambda *_a, **_kw: (
            _ for _ in ()).throw(RuntimeError("the mux stopped replying")))
        assert self._run(tmp_path, monkeypatch) == V.EXIT_FAILED
        assert read_run_lock() is None

    def test_a_ctrl_c_gives_the_rig_back(self, tmp_path, monkeypatch, quiet_block):
        from softae.core.run_lock import read_run_lock

        monkeypatch.setattr(V, "run_cells", lambda *_a, **_kw: (
            _ for _ in ()).throw(KeyboardInterrupt()))
        assert self._run(tmp_path, monkeypatch) == V.EXIT_INTERRUPTED
        assert read_run_lock() is None

    def test_a_refusal_inside_the_block_gives_the_rig_back(self, tmp_path,
                                                           monkeypatch, quiet_block):
        monkeypatch.setattr(V, "_establish_condition", lambda *_a, **_kw: (
            _ for _ in ()).throw(H.RefuseToStart("not enough TREATMENT cells")))
        from softae.core.run_lock import read_run_lock

        assert self._run(tmp_path, monkeypatch) == V.EXIT_FAILED
        assert read_run_lock() is None

    def test_the_claim_outlives_the_park_and_the_disconnect(self, tmp_path,
                                                            monkeypatch, quiet_block):
        """`rig_session`'s rule read to its end: release when the ports CLOSE.

        A claim dropped at the end of the measurement block would leave another
        process free to connect on top of a park still in progress -- the same
        defect this claim exists to close, in miniature.
        """
        import softae.core.safe_park as SP
        from softae.core.run_lock import read_run_lock

        order = []
        rig = _manager()
        disconnect = rig.disconnect_all

        async def _watched_disconnect():
            order.append(("disconnect", read_run_lock() is not None))
            return await disconnect()

        rig.disconnect_all = _watched_disconnect
        monkeypatch.setattr(SP, "safe_park", lambda manager, **kw: (
            order.append(("park", read_run_lock() is not None)) or _ParkResult()))
        assert self._run(tmp_path, monkeypatch, manager=rig) == V.EXIT_OK
        assert order == [("park", True), ("disconnect", True)]
        assert read_run_lock() is None

    # -- refusal -------------------------------------------------------------

    def test_a_foreign_holder_refuses_before_any_port_is_opened(
            self, tmp_path, monkeypatch, quiet_block, capsys):
        """The whole point of the peek: refuse without opening anything."""
        rig = _manager()
        rig.connect_all = _boom_async
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                            lambda *_a, **_kw: self._holder())
        assert self._run(tmp_path, monkeypatch, manager=rig) == V.EXIT_FAILED
        out = capsys.readouterr().out
        assert "REFUSING TO START" in out and "424242" in out

    def test_a_foreign_holder_refusal_leaves_no_run_row_behind(
            self, tmp_path, monkeypatch, quiet_block):
        """Asked before the store is opened, so there is nothing to finalize."""
        rig = _manager()
        rig.connect_all = _boom_async
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                            lambda *_a, **_kw: self._holder())
        assert self._run(tmp_path, monkeypatch) == V.EXIT_FAILED
        assert self._outcomes(tmp_path) == []

    def test_a_foreign_holder_refusal_preserves_an_existing_resume_point(
            self, tmp_path, monkeypatch, quiet_block):
        """Why the peek precedes `_enter_run` rather than following it.

        `_enter_run` REPLACES the campaign checkpoint on a non-`--resume`
        invocation, so a refusal taken one step later would destroy a
        validation's resume point on its way to saying "the rig is busy".
        """
        from softae.core.data_store import DataStore

        def _checkpoint():
            with DataStore(Path(tmp_path)) as ds:
                return ds.campaign_checkpoint(V.checkpoint_campaign("keep"))

        assert self._run(tmp_path, monkeypatch, name="keep") == V.EXIT_OK
        before = _checkpoint()

        rig = _manager()
        rig.connect_all = _boom_async
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock",
                            lambda *_a, **_kw: self._holder())
        assert self._run(tmp_path, monkeypatch, manager=rig, name="keep") \
            == V.EXIT_FAILED
        assert _checkpoint() == before
        assert self._outcomes(tmp_path) == [{"status": "done", "finished": True}]

    def test_a_claim_lost_in_the_race_closes_its_row_aborted(
            self, tmp_path, monkeypatch, quiet_block, capsys):
        """A holder arriving between the peek and the claim. Still no ports.

        `aborted`, for the reason every other refusal here is: the harness
        declined, nothing was interrupted. And the row must close -- an
        unfinished row is byte-for-byte what a crash looks like, which is what
        the next GUI launch would offer to park the rig over.
        """
        from softae.core.run_lock import RunLockHeld

        def _held(*_a, **_kw):
            raise RunLockHeld(self._holder())

        rig = _manager()
        rig.connect_all = _boom_async
        monkeypatch.setattr("softae.core.rig_session.claim_rig_session", _held)
        assert self._run(tmp_path, monkeypatch, manager=rig) == V.EXIT_FAILED
        assert self._outcomes(tmp_path) == [{"status": "aborted", "finished": True}]
        assert "REFUSING TO START" in capsys.readouterr().out

    def test_a_refused_resume_claims_nothing_and_opens_nothing(
            self, tmp_path, monkeypatch, quiet_block):
        """`ResumeMismatch` still precedes both, now by construction.

        `_enter_run` moved ahead of the claim so the claim could name a run id.
        The refusal it raises therefore lands *earlier* than it used to, never
        later: before a lock is taken and before a port is opened.
        """
        assert self._run(tmp_path, monkeypatch, name="rm") == V.EXIT_OK

        rig = _manager()
        rig.connect_all = _boom_async
        monkeypatch.setattr("softae.core.rig_session.acquire_run_lock", _boom)
        monkeypatch.setattr("softae.drivers.factory.create_manager",
                            lambda **_kw: rig)
        moved = ["run", "--channels", "18,19,20,21", "--rh-setpoint-pct", "30",
                 "--temp-setpoint-c", "25", "--min-treatment", "1",
                 "--drift-check", "0", "--yes", "--resume",
                 "--validation-name", "rm", "--project", str(tmp_path)]
        assert V.main(moved) == V.EXIT_FAILED

    # -- the exemption -------------------------------------------------------

    def test_a_mock_run_neither_claims_the_rig_nor_asks_who_holds_it(
            self, tmp_path, monkeypatch):
        """`--mock` claims nothing, so it cannot lock out a real run.

        And it is not refused one either: a simulated run that took no lock must
        not be turned away over somebody else's.

        Two runs, because there are now two independent reasons a `--mock` run
        claims nothing and the first run alone no longer distinguishes them. The
        gate was written into `_rig_claim` because `held_rig_session`'s exemption
        could not see this tool's mocks: `session_is_simulated` recognised a mock
        by its class name's `Mock` prefix, and `--mock` installs
        `GridAwareMockPico`, `FastMockTempController` and `FastMockRHController`,
        none of which carries one. `f510af2` replaced the prefix rule with
        `isinstance` against the shipped mock classes, which subclassing survives,
        so the exemption now covers them and would suppress the claim on its own.

        The second run is what still pins the gate. The predicate is stubbed to
        answer "real", putting the exemption out of the way, and
        `acquire_run_lock` is a landmine on both import paths -- so only
        `_rig_claim`'s own `plan.mock` gate can keep the run off it.
        """
        from softae.core.rig_session import session_is_simulated

        monkeypatch.setattr("softae.core.run_lock.acquire_run_lock", _boom)
        monkeypatch.setattr("softae.core.run_lock.foreign_run_lock", _boom)
        monkeypatch.setattr("softae.core.rig_session.acquire_run_lock", _boom)
        assert V.main(TestRunRowFinalization.ARGV + [
            "--validation-name", "mk", "--project", str(tmp_path)]) == V.EXIT_OK
        # The exemption reaches this tool's mocks now. Measured, not assumed --
        # and `_rig_claim`'s docstring records the same fact, keeping the reason
        # it once gave for the gate as explicitly retracted history rather than
        # deleting it. The gate survives its own original justification for the
        # two reasons stated there; the second run below is what pins it.
        assert session_is_simulated(_manager()) is True

        # And the gate holds without it, so a later reader may not "simplify"
        # `_rig_claim` into an unconditional `held_rig_session`.
        monkeypatch.setattr("softae.core.rig_session.session_is_simulated",
                            lambda _mgr: False)
        assert V.main(TestRunRowFinalization.ARGV + [
            "--validation-name", "mk2", "--project", str(tmp_path)]) == V.EXIT_OK

    # -- [p37]'s warning, checked rather than assumed -------------------------

    def test_the_lock_is_never_read_through_read_run_lock(self):
        """`read_run_lock` reports THIS process's own claim as a holder.

        That is how the Calibration Launcher came to permanently disable its own
        launch button once the GUI started claiming `gui:desktop`. This tool read
        the lock nowhere before the claim landed, so it could not carry the bug;
        the claim introduced exactly one read, and it is the right predicate.
        Asserted over the parse tree, not the text, because the comment beside
        that import names both functions.
        """
        import ast

        tree = ast.parse(Path(V.__file__).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) for alias in node.names}
        assert "foreign_run_lock" in imported
        assert "read_run_lock" not in imported


# ── S-series: the soak ───────────────────────────────────────────────────────

class _CountingWatch:
    """A ``HoldWatch`` stand-in that warns on nominated polls.

    Standing in rather than driving the real one, because ``HoldWatch``'s RH
    warn is grace-windowed over a 600 s trailing run: producing one from a mock
    driver would mean staging a sustained %RH excursion just to reach the branch
    the soak owns. What the soak actually consumes is two attributes, and those
    are what is faked.
    """

    def __init__(self, warn_on=(), raises=None):
        self.polls = 0
        self.excursion = False
        self._warn_on = set(warn_on)
        self._raises = raises

    def poll(self):
        self.polls += 1
        if self._raises is not None:
            raise self._raises
        self.excursion = (self.polls in self._warn_on) or ("all" in self._warn_on)


def _soak_plan(tmp_path, hours):
    return _plan(tmp_path, soak_h=hours)


class TestSoakPhase:
    """`--soak-h`: a floor on CONTINUOUS time at condition before sweep one.

    The settle gate certifies that the RIG stopped moving. A film taking up
    water at a new RH moves on its own, much longer timescale and can hold a
    locally flat trailing window while still hours from equilibrium; measuring
    there confounds the scout-vs-reference comparison and would surface as trend
    in the drift re-checks rather than as noise.
    """

    ARGV = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--mock", "--min-treatment", "1",
            "--drift-check", "0"]

    # -- the default is nothing -----------------------------------------------

    def test_soak_default_is_zero_and_waits_nothing(self, tmp_path):
        """Every invocation written before the soak existed must be unchanged."""
        assert H.DEFAULT_SOAK_S == 0.0
        assert _plan(tmp_path).soak_s == 0.0

        clock = H.VirtualClock()
        slept = []
        outcome = H.soak_phase(
            _plan(tmp_path), _CountingWatch(warn_on=("all",)),
            established_at=clock(), sleep=lambda s: slept.append(s), now=clock)
        assert slept == []                      # never sleeps, never polls
        assert outcome.waited_s == 0.0
        assert outcome.restarts == 0

    def test_soak_zero_prints_no_soak_lines_at_all(self, tmp_path, capsys):
        assert V.main(self.ARGV + ["--validation-name", "sk0",
                                   "--project", str(tmp_path)]) == V.EXIT_OK
        assert "[soak  ]" not in capsys.readouterr().out

    # -- when the clock starts ------------------------------------------------

    def test_soak_clock_starts_at_the_condition_not_at_launch(self, tmp_path):
        """The approach buys nothing; the settle rounds, at condition, count.

        The rejected alternative is starting the clock where ``soak_phase`` sits
        in the sequence -- after the settle gate -- which charges the operator
        twice for time the sample has already spent at the new RH.
        """
        clock = H.VirtualClock()
        clock.t = 5000.0                # a long RH descent, NOT at condition
        established = clock()
        clock.t += 600.0                # 10 min of settle rounds, AT condition

        plan = _soak_plan(tmp_path, 0.5)                    # 1800 s
        outcome = H.soak_phase(plan, None, established_at=established,
                               sleep=clock.sleep, now=clock)
        assert outcome.settle_credit_s == pytest.approx(600.0)
        assert outcome.waited_s == pytest.approx(1200.0)    # only the remainder
        assert outcome.soaked_s == pytest.approx(1800.0)
        # The 5000 s spent approaching bought exactly none of the soak.
        assert clock() - 5000.0 == pytest.approx(1800.0)

    def test_soak_already_covered_by_a_long_settle_waits_nothing(self, tmp_path):
        """Time at condition is time at condition, whatever ran during it."""
        clock = H.VirtualClock()
        established = clock()
        clock.t += 7200.0                       # a settle that ran to two hours
        outcome = H.soak_phase(_soak_plan(tmp_path, 1.0), None,
                               established_at=established,
                               sleep=clock.sleep, now=clock)
        assert outcome.waited_s == 0.0
        assert outcome.soaked_s == pytest.approx(7200.0)

    def test_soak_completes_before_the_first_spectrum_is_acquired(
            self, tmp_path, capsys):
        """The whole point: no persisted sweep until the soak has elapsed."""
        assert V.main(self.ARGV + ["--validation-name", "sk1", "--soak-h", "1",
                                   "--project", str(tmp_path)]) == V.EXIT_OK
        out = capsys.readouterr().out
        assert out.index("[soak  ] complete") < out.index("] ch18  R ")
        # ...and after the settle gate, which is what licenses holding at all.
        assert out.index("[watch ]") < out.index("[soak  ] holding")

    # -- what happens during it -----------------------------------------------

    def test_soak_polls_the_hold_watch_rather_than_sitting_idle(self, tmp_path):
        """A soak that drifted out of tolerance and measured anyway would be
        worse than no soak: it attaches a CLAIM of equilibration to a sample
        that had been moved."""
        clock = H.VirtualClock()
        watch = _CountingWatch()
        H.soak_phase(_soak_plan(tmp_path, 0.5), watch, established_at=clock(),
                     sleep=clock.sleep, now=clock)
        assert watch.polls == 1800 / H.SOAK_POLL_INTERVAL_S

    def test_soak_warn_excursion_restarts_the_clock(self, tmp_path):
        """Continuity is the asserted quantity, so an excursion resets it."""
        clock = H.VirtualClock()
        watch = _CountingWatch(warn_on=(3,))            # a blip 90 s in
        outcome = H.soak_phase(_soak_plan(tmp_path, 300 / 3600), watch,
                               established_at=clock(), sleep=clock.sleep,
                               now=clock)
        assert outcome.restarts == 1
        assert outcome.waited_s == pytest.approx(390.0)  # the 90 s is discarded
        assert outcome.soaked_s == pytest.approx(300.0)

    def test_soak_sustained_excursions_past_the_ceiling_refuse(self, tmp_path):
        """A condition that cannot hold through the soak will not hold through
        the measurement block, so the harness refuses instead of measuring."""
        clock = H.VirtualClock()
        watch = _CountingWatch(warn_on=("all",))
        with pytest.raises(H.RefuseToStart) as excinfo:
            H.soak_phase(_soak_plan(tmp_path, 300 / 3600), watch,
                         established_at=clock(), sleep=clock.sleep, now=clock)
        assert "restart" in str(excinfo.value)
        # Bounded, not unbounded: it gave up rather than waiting for ever.
        assert clock() <= 300 * H.SOAK_CEILING_FACTOR + H.SOAK_POLL_INTERVAL_S

    def test_soak_fault_parks_before_any_spectrum_is_recorded(
            self, tmp_path, monkeypatch):
        """`fault` reuses the runner's existing park path -- no new exit."""
        from softae.errors import SafetyError

        parks = []
        import softae.core.safe_park as SP

        monkeypatch.setattr(SP, "safe_park", lambda manager, **kw:
                            parks.append(kw) or _ParkResult())
        monkeypatch.setattr(H.HoldWatch, "poll", lambda self:
                            (_ for _ in ()).throw(SafetyError("RH ran away")))
        assert V.main(self.ARGV + ["--validation-name", "skf", "--soak-h", "1",
                                   "--project", str(tmp_path)]) == V.EXIT_FAILED
        assert parks and parks[-1]["retract_head"] is None
        assert _rows(tmp_path, "skf") == []             # nothing was measured

    # -- --settle off ---------------------------------------------------------

    def test_soak_with_settle_off_waits_the_whole_duration(self, tmp_path, capsys):
        """Settling off removes the only evidence anything stopped moving, which
        makes the soak MORE meaningful, not less -- it is then the sole thing
        between the approach and the first sweep. It needs no special case: a
        disabled settle returns instantly, so the credit is ~0."""
        assert V.main(self.ARGV + ["--validation-name", "sko", "--soak-h", "1",
                                   "--settle", "off",
                                   "--project", str(tmp_path)]) == V.EXIT_OK
        out = capsys.readouterr().out
        assert "[soak  ] holding at condition for 60 min; 0.0 min" in out
        assert "[soak  ] complete: 60.0 min" in out

    # -- resume ---------------------------------------------------------------

    def test_soak_re_runs_on_resume_at_the_next_hold_epoch(
            self, tmp_path, capsys, monkeypatch):
        """A park ends the condition, so the sample re-equilibrates at ambient
        in between and the soak is owed again. No flag skips it.

        The first run is made to lose its last cell, because a resume with
        nothing left to measure returns before `_establish_condition` -- and a
        soak with no sweep to license would be an hour spent on nothing.
        """
        argv = self.ARGV + ["--validation-name", "skr", "--soak-h", "1",
                            "--project", str(tmp_path),
                            "--max-consecutive-failures", "1"]
        real = V.measure_adaptive
        monkeypatch.setattr(
            V, "measure_adaptive", lambda ctx, planner, channel:
            (_ for _ in ()).throw(RuntimeError("cell lost")) if channel == 20
            else real(ctx, planner, channel))
        assert V.main(argv) == V.EXIT_FAILED
        monkeypatch.undo()

        assert V.main(argv + ["--resume"]) == V.EXIT_OK
        out = capsys.readouterr().out
        assert "1 remaining" in out
        assert out.count("[soak  ] complete") == 2
        spec = R.load_checkpoint(R.resolve_db(Path(tmp_path)), "skr")
        assert spec["hold_epoch"] == 2

    def test_a_resume_that_forgets_the_soak_is_refused(self, tmp_path):
        """Otherwise an unsoaked sample is measured into a soaked dataset."""
        argv = self.ARGV + ["--validation-name", "skm", "--project", str(tmp_path)]
        assert V.main(argv + ["--soak-h", "1"]) == V.EXIT_OK
        assert V.main(argv + ["--resume"]) == V.EXIT_FAILED

    # -- the projection, the record, the fingerprint --------------------------

    def test_projection_carries_the_soak_as_its_own_row(self, tmp_path):
        """The operator types 'yes' against this table; a soak absent from it is
        an hour the projection lied about."""
        plan = _soak_plan(tmp_path, 4)
        text = H.render_projection(plan, H.project(plan))
        assert "soak       hold at condition (--soak-h)" in text
        assert "0 - 240 min" in text                     # what it adds
        assert "480 min" in text                         # the restart ceiling
        assert "SOAK 4.00 h" in text
        # The row is there at zero too: no soak is itself worth seeing.
        zero = H.render_projection(_plan(tmp_path), H.project(_plan(tmp_path)))
        assert "soak       hold at condition (--soak-h)" in zero
        assert "SOAK" not in zero

    def test_the_persisted_plan_carries_the_soak(self, tmp_path):
        """`as_dict` -> the campaign checkpoint's `spec_json` -> the reporter."""
        assert V.main(self.ARGV + ["--validation-name", "skp", "--soak-h", "2",
                                   "--project", str(tmp_path)]) == V.EXIT_OK
        spec = R.load_checkpoint(R.resolve_db(Path(tmp_path)), "skp")
        assert spec["soak_s"] == 7200.0

    def test_soak_moves_the_fingerprint_but_the_ceilings_still_do_not(
            self, tmp_path):
        """Ceiling vs floor, not seconds vs not: `settle_max_hold_s` bounds how
        long the harness waits for a criterion, while the soak sets the sample's
        state at measurement time. A film 30 min into an RH step and the same
        film 6 h in are different specimens."""
        base = _plan(tmp_path)
        assert _soak_plan(tmp_path, 4).fingerprint() != base.fingerprint()
        assert _soak_plan(tmp_path, 4).fingerprint() != (
            _soak_plan(tmp_path, 6).fingerprint())
        assert _plan(tmp_path, settle_max_hold_s=99).fingerprint() == (
            base.fingerprint())

    def test_a_negative_soak_is_refused_before_anything_is_heated(self, tmp_path):
        with pytest.raises(H.RefuseToStart) as excinfo:
            H.validate_plan(_soak_plan(tmp_path, -1))
        assert "negative" in str(excinfo.value)
        assert V.main(self.ARGV + ["--validation-name", "skn", "--soak-h", "-1",
                                   "--project", str(tmp_path)]) == V.EXIT_FAILED
        assert _rows(tmp_path, "skn") == []

    def test_the_confirmation_banner_discloses_the_soak(self, tmp_path, capsys):
        """`confirm_thermal` builds its hours from an `EquilibrationConfig`,
        which has no soak in it, so the one screen the operator commits on would
        otherwise omit them."""
        plan = _soak_plan(tmp_path, 3)
        assert V._confirm(plan, H.project(plan), assume_yes=True) is True
        out = capsys.readouterr().out
        assert "SOAK is held at condition before the first sweep" in out
        assert "3.00 h" in out and "6.00 h" in out

    def test_soak_observers_are_called_and_a_failing_one_cannot_refuse_the_soak(
            self, tmp_path):
        """Monitoring is a convenience; it must never be why a soak refuses.

        Both hooks are exercised on the same run: a blip at poll 3 fires
        `on_restart`, every poll fires `on_poll`, and both are made to raise.
        """
        clock = H.VirtualClock()
        seen = {"poll": 0, "restart": 0}

        def _boom_poll(*_a):
            seen["poll"] += 1
            raise RuntimeError("the watcher's disk is full")

        def _boom_restart(*_a):
            seen["restart"] += 1
            raise RuntimeError("still full")

        outcome = H.soak_phase(
            _soak_plan(tmp_path, 300 / 3600), _CountingWatch(warn_on=(3,)),
            established_at=clock(), sleep=clock.sleep, now=clock,
            on_poll=_boom_poll, on_restart=_boom_restart)
        assert outcome.restarts == 1                    # the soak completed
        assert seen["restart"] == 1
        assert seen["poll"] > 1

    def test_the_soak_flag_is_in_hours_not_seconds(self, tmp_path):
        """Of the two 60x slips only one is caught: 14400-for-minutes shows up in
        the projection as 240 h and is declined, while 2-for-hours-as-seconds
        would silently produce a run with no soak that looks entirely correct.

        `--settle-min-hold-s` was rejected for a second reason: `settle_phase`
        already takes a `min_hold_first_s`, which IS the settle gate's minimum
        hold, so the symmetric name would have named an existing parameter and
        meant something else.
        """
        from softae.analysis.equilibration import DEFAULT_MIN_HOLD_FIRST_S

        assert DEFAULT_MIN_HOLD_FIRST_S > 0     # the name that was already taken
        assert _soak_plan(tmp_path, 1).soak_s == 3600.0
        assert _soak_plan(tmp_path, 0.25).soak_s == 900.0
        with pytest.raises(SystemExit):
            V.build_parser().parse_args(
                ["run", "--channels", "18", "--rh-setpoint-pct", "30",
                 "--temp-setpoint-c", "25", "--validation-name", "n",
                 "--soak-s", "3600"])


# ── N-series: narration, liveness and the published conditions ───────────────

class _Beats:
    """A ``wait`` that lets the beat loop run a fixed number of times.

    Injected in place of the stop event's ``wait`` so the loop body is driven
    deterministically. A test that really slept for three heartbeats would spend
    90 s proving something a counter proves in microseconds.
    """

    def __init__(self, times: int) -> None:
        self.calls: list[float] = []
        self._times = times

    def __call__(self, seconds: float) -> bool:
        self.calls.append(seconds)
        return len(self.calls) > self._times


def _iso(epoch: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _stream(run_dir):
    """Every record a real watcher would have, through the real reader."""
    from softae.core.campaign_events import read_events

    events, _cursor = read_events(run_dir)
    return events


def _only_run_dir(tmp_path):
    runs = sorted((Path(tmp_path) / "runs").iterdir())
    assert len(runs) == 1, runs
    return runs[0]


class TestRunNarration:
    """A validation holds the rig for hours and used to publish nothing at all.

    An operator who opened the GUI at hour two got a banner saying the rig was
    busy and no temperature, no RH and no progress. The run now writes the two
    sidecars a campaign writes -- ``events.jsonl`` and ``conditions.json`` --
    beside the run, and the rig claim's ``log_path`` names the directory so a
    watcher can find them.

    Everything below goes through ``--mock``. Nothing here actuates anything,
    and nothing here sleeps.
    """

    ARGV = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
            "--temp-setpoint-c", "25", "--mock", "--min-treatment", "1",
            "--drift-check", "1"]

    def _run(self, tmp_path, name="nar", *extra):
        return V.main(self.ARGV + ["--validation-name", name,
                                   "--project", str(tmp_path), *extra])

    # -- the stream exists, and the real reader can follow it ------------------

    def test_a_run_publishes_a_stream_into_its_own_run_directory(self, tmp_path):
        from softae.core.campaign_events import events_path

        assert self._run(tmp_path) == V.EXIT_OK
        assert events_path(_only_run_dir(tmp_path)).exists()

    def test_a_watcher_using_the_real_reader_follows_the_phase_spine(self, tmp_path):
        """`read_events`, not a bespoke tailer -- and the transitions are a chain.

        `old` is filled from the narration's own last phase rather than by the
        caller, so the spine is continuous by construction: every `state`
        record's `old` is the previous one's `new`, on every exit path including
        the ones reached from inside a `finally`.
        """
        assert self._run(tmp_path) == V.EXIT_OK
        events = _stream(_only_run_dir(tmp_path))

        assert events[0]["type"] == "run_started"
        assert events[-1]["type"] == "run_finished"
        assert events[-1]["status"] == "done"

        states = [e for e in events if e["type"] == "state"]
        assert [s["new"] for s in states] == [
            "approach", "settle", "soak", "cells", "drift", "report",
            "park", "finished"]
        assert states[0]["old"] == "starting"
        for before, after in zip(states, states[1:]):
            assert after["old"] == before["new"]

    def test_a_watcher_polling_with_a_cursor_gets_each_record_once(self, tmp_path):
        """The reader's own contract, exercised against this tool's stream."""
        from softae.core.campaign_events import EventCursor, read_events

        run_dir = tmp_path / "runs" / "poll"
        narration = N.open_narration(run_dir)
        narration.record("run_started", run_id="poll")
        first, cursor = read_events(run_dir)
        assert [e["type"] for e in first] == ["run_started"]
        assert isinstance(cursor, EventCursor)

        narration.state(N.PHASE_APPROACH)
        second, cursor = read_events(run_dir, cursor=cursor)
        assert [e["type"] for e in second] == ["state"]

        third, _ = read_events(run_dir, cursor=cursor)
        assert third == []                        # nothing new, nothing repeated
        narration.close()

    def test_the_phase_records_alone_would_read_as_stale(self, tmp_path):
        """Why the beat exists at all, stated as an assertion.

        `liveness` counts ANY record, so the phase spine does feed a watcher --
        but one `Extended` reference sweep is ~120 s and a soak is hours of one
        line every 30 s, against a staleness rule of three beats (90 s). Without
        a beat a perfectly healthy run reads STALE.
        """
        from softae.core.campaign_events import (
            DEFAULT_HEARTBEAT_S,
            LIVENESS_STALE,
            liveness,
        )

        base = 1_700_000_000.0
        events = [{"ts": _iso(base), "type": "state", "old": "settle",
                   "new": "cells"}]
        assert liveness(events, now=base + 3 * DEFAULT_HEARTBEAT_S) == LIVENESS_STALE

    def test_liveness_stays_live_across_a_simulated_thirty_minute_sweep(
            self, tmp_path, monkeypatch):
        """The case the thread exists for: 30 min of blocking acquisition.

        The clock is virtual and the stamps are taken from it, so the whole
        half-hour costs microseconds. What is exercised is the real
        `CampaignNarrator.beat` and the real `liveness`.
        """
        from softae.core import campaign_events as CE

        clock = H.VirtualClock(start=1_700_000_000.0)
        monkeypatch.setattr(CE, "_stamp", lambda: _iso(clock()))

        run_dir = tmp_path / "runs" / "long"
        narration = N.RunNarration(
            run_dir, narrator=CE.CampaignNarrator(run_dir, heartbeat_s=0,
                                                  now=clock))
        narration.state(N.PHASE_CELLS)             # the last record before silence
        verdicts = set()
        for _ in range(int(1800 / CE.DEFAULT_HEARTBEAT_S)):
            clock.sleep(CE.DEFAULT_HEARTBEAT_S)
            narration.beat()
            verdicts.add(CE.liveness(_stream(narration.run_dir), now=clock()))
        narration.close()

        assert CE.LIVENESS_STALE not in verdicts   # never stale, for 30 minutes
        beats = [e for e in _stream(narration.run_dir) if e["type"] == "heartbeat"]
        assert len(beats) == 60
        # And the beat says what it is waiting on, not merely that it is there.
        assert beats[-1]["phase"] == "state"
        assert beats[-1]["phase_age_s"] == pytest.approx(1800.0, abs=1.0)

    # -- the beat is a thread, because this runner is synchronous --------------

    def test_the_narrator_is_opened_with_its_asyncio_heartbeat_disabled(
            self, tmp_path):
        """`start_heartbeat` schedules an `asyncio` task and `cmd_run` is sync.

        `asyncio.run(connect_all())` tears its loop down before the first sweep,
        so a task scheduled onto it would never run again -- exactly across the
        window that needs narrating. The loop-bound path is therefore disabled at
        the source (`heartbeat_s=0` is that class's own switch for it) rather
        than merely left uncalled, and the synchronous `beat()` is driven from a
        thread instead.
        """
        narration = N.open_narration(tmp_path / "runs" / "async")
        assert narration._narrator.heartbeat_s == 0
        narration._narrator.start_heartbeat()      # a no-op, not a scheduled task
        assert narration._narrator._task is None
        narration.close()

    def test_the_heartbeat_thread_beats_on_cadence_and_is_joined_on_close(
            self, tmp_path):
        from softae.core.campaign_events import DEFAULT_HEARTBEAT_S

        wait = _Beats(3)
        narration = N.open_narration(tmp_path / "runs" / "beat", wait=wait)
        narration.start()
        thread = narration._thread
        narration.close()

        assert wait.calls[:3] == [DEFAULT_HEARTBEAT_S] * 3
        assert thread is not None and not thread.is_alive()
        assert len([e for e in _stream(narration.run_dir)
                    if e["type"] == "heartbeat"]) == 3

    def test_a_beat_and_a_record_from_two_threads_do_not_tear_a_line(
            self, tmp_path):
        """`CampaignNarrator._append` takes a `threading.Lock` and says why.

        The thread is the caller that needed it. Every line must still parse,
        which is what the reader silently dropping unparseable lines would
        otherwise hide.
        """
        import threading

        narration = N.open_narration(tmp_path / "runs" / "race")
        done = threading.Event()

        def _narrate():
            for index in range(200):
                narration.progress(N.PHASE_CELLS, index, 200)
            done.set()

        writer = threading.Thread(target=_narrate)
        writer.start()
        while not done.is_set():
            narration.beat()
        writer.join()
        narration.close()

        text = narration.events_path.read_text(encoding="utf-8")
        lines = [line for line in text.split("\n") if line.strip()]
        for line in lines:
            json.loads(line)                        # every one, not most of them
        assert len(lines) >= 201

    # -- never fails the run --------------------------------------------------

    def test_a_narrator_that_fails_to_open_does_not_fail_the_run(
            self, tmp_path, monkeypatch):
        """`None` means run unnarrated, never 'do not run'."""
        import softae.tools.eis_validate_narrate as NA

        monkeypatch.setattr(NA, "open_narrator", lambda *_a, **_kw: None)
        assert self._run(tmp_path, "blind") == V.EXIT_OK
        assert _rows(tmp_path, "blind")                    # the science landed
        assert not (_only_run_dir(tmp_path) / "events.jsonl").exists()
        assert not (_only_run_dir(tmp_path) / "conditions.json").exists()

    def test_an_unwritable_stream_does_not_fail_the_run(self, tmp_path,
                                                        monkeypatch):
        """A disk that fills mid-run is the realistic version of the same thing."""
        from softae.core.campaign_events import CampaignNarrator

        def _boom(self, record):
            raise OSError("no space left on device")

        monkeypatch.setattr(CampaignNarrator, "_append", _boom)
        assert self._run(tmp_path, "full") == V.EXIT_OK
        assert _rows(tmp_path, "full")

    def test_an_inert_narration_leaves_every_call_site_a_plain_method_call(
            self, tmp_path):
        """A `RunContext` built directly narrates nothing and works unchanged.

        `None` would have meant a null check at a dozen sites inside a run block
        three sessions are writing, and the one that gets forgotten is an
        AttributeError raised out of a harness that drives a heater.
        """
        ctx = _context(tmp_path, _manager(), _plan(tmp_path))
        assert isinstance(ctx.narration, N.RunNarration)
        assert ctx.narration.live is False
        assert ctx.narration.log_path == ""
        ctx.narration.state(N.PHASE_SOAK)
        ctx.narration.progress(N.PHASE_CELLS, 1, 3)
        ctx.narration.beat()
        assert not ctx.narration.events_path.exists()
        assert not ctx.narration.conditions_path.exists()

    # -- narration, never scientific record -----------------------------------

    def test_the_stream_carries_no_scientific_value(self, tmp_path):
        """A record here is a claim about what the run was DOING, never about
        what it found.

        Sweep results, fits and sigma are in the DataStore, which is the only
        thing that can say what they mean. Asserted over the raw bytes rather
        than over parsed keys, so a value smuggled into a nested payload is
        caught too -- and paired with a positive check that the science really
        did land somewhere.
        """
        assert self._run(tmp_path, "sci") == V.EXIT_OK
        assert _rows(tmp_path, "sci")                     # it landed in the store

        text = (_only_run_dir(tmp_path) / "events.jsonl").read_text(
            encoding="utf-8").lower()
        for forbidden in ("r1", "sigma", "z_real", "z_imag", "frequency",
                          "apex", "eis_params", "fit", "ohms", "impedance",
                          "spectrum", "arc_state", "scout_verdict"):
            assert forbidden not in text, forbidden

    def test_gate_state_is_narrated_and_the_observable_behind_it_is_not(
            self, tmp_path):
        """Where the line falls, now that the settle rounds are narrated.

        `deviation` came OFF the forbidden list above and `sigma` and `apex`
        stayed on it, which is the whole distinction stated as an assertion. A
        per-channel relative deviation is a ratio of a channel to ITSELF --
        dimensionless, geometry-free, not invertible to the sigma it came from --
        and it is the number the gate compared against its own tolerance, i.e.
        the answer to "why is this run still not measuring?". The sigma itself is
        the observable and stays out; so does the apex frequency, which is a
        reading taken off a pre-equilibration sweep this harness deliberately
        does not persist.

        `campaign_events` excludes measurements on the grounds that "every
        scientific fact in the stream is already in a table or a sidecar". For
        these rounds that premise is false -- settle sweeps are not persisted --
        which is why the gate's own state is admitted here and nowhere else.
        """
        assert self._run(tmp_path, "gate") == V.EXIT_OK
        events = _stream(_only_run_dir(tmp_path))

        rounds = [e for e in events if e["type"] == "settle_round"]
        assert rounds, "a settle round must survive the run that took it"
        assert all(0.0 <= value <= 10.0
                   for e in rounds
                   for value in e["deviation_rel_by_channel"].values())

        bands = [e for e in events if e["type"] == "settle_bands"]
        assert len(bands) == 1
        assert set(bands[0]["by_channel"]) == {"18", "19", "20"}
        assert set(bands[0]["by_channel"].values()) <= {
            R.CONTROL, R.TREATMENT, R.UNRESOLVED}
        # The band, never the frequency that decided it.
        assert all(isinstance(value, str)
                   for value in bands[0]["by_channel"].values())

    def test_a_settle_round_reaches_the_stream_with_its_per_channel_detail(
            self, tmp_path):
        """v2 narrated `state`, `progress` x2 and 140 heartbeats -- and nothing
        per-round or per-channel. Which channel sat at 0.48 existed only in
        console scrollback, so the question could not be asked again.
        """
        assert self._run(tmp_path, "rounds") == V.EXIT_OK
        rounds = [e for e in _stream(_only_run_dir(tmp_path))
                  if e["type"] == "settle_round"]

        assert [e["round"] for e in rounds] == list(range(1, len(rounds) + 1))
        assert set(rounds[-1]) == {
            "ts", "seq", "type", "round", "elapsed_s", "rh_median_pct",
            "rh_spread_pct",
            # The BAND the spread was judged against, beside the spread itself.
            # Unconditional, and `null` when the gate is off: an absent key would
            # spell OFF with the same token as "the band was satisfied", which is
            # the one thing this record must never do.
            "rh_stability_pct",
            # Was this round swept and narrated but NOT judged? Unconditional
            # for `rh_stability_pct`'s reason: an absent key would spell "no
            # preroll in this run" with the same token as "this round was
            # judged", and which rounds entered the regressor is the whole
            # content of the preroll.
            "preroll",
            "tol_rel", "worst_deviation_rel", "worst_channel",
            "deviation_rel_by_channel", "participating", "n_channels",
            "evaluable", "settled", "reason",
            # Was the tolerance reachable at all on this board's own scatter?
            # The gate computed it every round and nothing here asked for it.
            "tolerance_achievable", "endorsement", "noise_floor_rel",
            # How many channels the circuit model stood behind this round, and
            # why the others left the window. The gate reads a FITTED R1, so a
            # run can now stall because its spectra stopped fitting -- which,
            # without these two, is indistinguishable in the only surviving
            # record from a run that stalled because the film kept moving.
            "n_modelled", "excluded_by_channel",
            # WHICH gate said so. `settle_check` and `rate_check` are siblings
            # and a `settled` from one is not a `settled` from the other, so a
            # reader of this record who cannot tell them apart cannot interpret
            # it. Unconditional, unlike the rate's own fields: the criterion that
            # routed is a property of every round, including this default one.
            "settle_criterion"}

        judged = rounds[-1]                        # the round the gate acted on
        assert judged["settle_criterion"] == "deviation"
        assert judged["settled"] is True
        assert judged["tol_rel"] == pytest.approx(0.10)
        assert judged["participating"] == [18, 19, 20]
        assert judged["n_channels"] == 3
        assert judged["n_modelled"] == 3 and judged["excluded_by_channel"] == {}
        assert set(judged["deviation_rel_by_channel"]) == {"18", "19", "20"}
        assert judged["worst_channel"] in (18, 19, 20)
        assert judged["worst_deviation_rel"] == pytest.approx(
            max(judged["deviation_rel_by_channel"].values()), abs=1e-5)
        # The first rounds carry no trailing window yet, and say so as an
        # absence rather than as a zero.
        assert rounds[0]["worst_channel"] is None
        assert rounds[0]["evaluable"] is None

    def test_a_narration_failure_inside_the_settle_gate_does_not_fail_the_run(
            self, tmp_path, monkeypatch):
        """Same contract the soak observers keep, at the gate that now uses it."""
        def _boom(self, event_type, **payload):
            if event_type == "settle_round":
                raise OSError("no space left on device")

        monkeypatch.setattr(N.RunNarration, "record", _boom)
        assert self._run(tmp_path, "boom") == V.EXIT_OK
        assert _rows(tmp_path, "boom")                    # the science landed

    def test_approach_commanded_records_precede_the_arrival_they_belong_to(
            self, tmp_path):
        """A watcher can see the RH loop is live before RH ever arrives.

        The `progress` record for the RH axis is emitted on ARRIVAL, which on a
        real chamber is an hour or more after the humidifier started. Without
        `approach_commanded` the gap reads as an idle humidifier.
        """
        assert self._run(tmp_path, "cmd") == V.EXIT_OK
        events = _stream(_only_run_dir(tmp_path))
        at = [i for i, e in enumerate(events) if e["type"] == "approach_commanded"]
        commanded = [events[i] for i in at]

        assert [e["axis"] for e in commanded] == ["temperature", "rh"]
        assert [e["target"] for e in commanded] == [25.0, 30.0]
        assert [e["judged_after_temperature"] for e in commanded] == [False, True]

        # Both writes land before the FIRST arrival is published -- that is the
        # whole claim, and an ordering assertion is the only thing that pins it.
        first_arrival = next(i for i, e in enumerate(events)
                             if e["type"] == "progress" and e["phase"] == "approach")
        assert max(at) < first_arrival

    def test_progress_records_carry_counts_and_never_readings(self, tmp_path):
        """An approach record says which axis and how long, not what PV it hit.

        A PV is a reading, and readings belong in `conditions` rows and in
        `conditions.json` -- both of which this run already writes.
        """
        assert self._run(tmp_path) == V.EXIT_OK
        approach = [e for e in _stream(_only_run_dir(tmp_path))
                    if e["type"] == "progress" and e["phase"] == "approach"]
        assert [e["axis"] for e in approach] == ["temperature", "rh"]
        assert all(set(e) == {"ts", "seq", "type", "phase", "done", "total",
                              # `dwell_s` beside `elapsed_s` and not inside it:
                              # `elapsed_s` is the window `timeout_s` bounds, and
                              # the dwell is deliberately outside that bound. All
                              # three are DURATIONS -- no PV joins them.
                              "axis", "elapsed_s", "lead_s", "dwell_s",
                              "attempts"}
                   for e in approach)

    # -- conditions.json ------------------------------------------------------

    def test_conditions_are_published_from_the_capture_the_run_already_takes(
            self, tmp_path, monkeypatch):
        """ONE read, two consumers -- the `conditions` row and the sidecar.

        Standing up `ConditionsPublisher` instead would have put a second reader
        on the serial lock the measurement is using, which is the cost its own
        docstring names. Pinned by counting reads against sweeps: the sidecar
        adds none.
        """
        import softae.core.conditions_capture as CC

        reads = []
        real = CC.read_environment
        monkeypatch.setattr(
            CC, "read_environment",
            lambda manager: reads.append(1) or real(manager))

        assert self._run(tmp_path, "cap") == V.EXIT_OK
        # No soak, so every read is a `persist` read: exactly one per sweep --
        # counted over EVERY persisted sweep, settle rounds included, because
        # `persist` is one function and the settle rounds now go through it.
        # That is the invariant: one read per sweep, the sidecar adds none.
        assert len(reads) == len(_rows(tmp_path, "cap", include_settle=True))
        assert len(reads) > len(_rows(tmp_path, "cap"))    # the gate swept too

        payload = json.loads(
            (_only_run_dir(tmp_path) / "conditions.json").read_text(
                encoding="utf-8"))
        assert set(payload) == {"started_at", "completed_at", "read_ms", "env",
                                "skipped_beats"}
        assert payload["env"]["stage_temp_sp_C"] == pytest.approx(25.0)
        assert payload["env"]["rh_sp_pct"] == pytest.approx(30.0)

    def test_the_published_slot_is_the_shape_the_shipped_reader_takes(
            self, tmp_path):
        """`ConditionsFileSource` reads a campaign's slot and must not learn a
        second shape, so this one is key-for-key `ConditionsPublisher`'s."""
        from softae.core.campaign_events import ConditionsPublisher

        narration = N.open_narration(tmp_path / "runs" / "shape")
        narration.capture(_manager())
        published = ConditionsPublisher(tmp_path / "runs" / "other").payload()
        assert set(narration.payload()) == set(published)
        assert set(narration.payload()["env"]) == set(published["env"])
        narration.close()

    def test_a_beat_republishes_the_slot_so_a_long_sweep_is_visibly_stale(
            self, tmp_path):
        """The publisher's own rule, kept: visibly stale rather than silently
        stale.

        A 30-minute sweep must not leave a frozen file, because a frozen file is
        ambiguous between 'the numbers are old' and 'the publisher died'. So the
        slot is rewritten on every beat with `skipped_beats` incremented and
        `completed_at` UNCHANGED -- mtime advances, the numbers date themselves,
        and `ConditionsFileSource` correctly renders `--` rather than showing a
        two-minute-old temperature as current.
        """
        narration = N.open_narration(tmp_path / "runs" / "stale")
        narration.capture(_manager())
        fresh = narration.payload()
        assert fresh["skipped_beats"] == 0

        for _ in range(4):
            narration.beat()
        after = json.loads(
            narration.conditions_path.read_text(encoding="utf-8"))
        narration.close()

        assert after["skipped_beats"] == 4
        assert after["completed_at"] == fresh["completed_at"]
        assert after["env"] == fresh["env"]

    def test_a_failed_read_publishes_nulls_rather_than_a_stale_value(
            self, tmp_path, monkeypatch):
        """An old number wearing a fresh stamp is the one lie this file must
        not tell."""
        import softae.core.conditions_capture as CC

        narration = N.open_narration(tmp_path / "runs" / "nulls")
        narration.capture(_manager())
        assert narration.payload()["env"]["rh_pv_pct"] is not None

        monkeypatch.setattr(CC, "read_environment", lambda _m: (
            _ for _ in ()).throw(RuntimeError("the bus is gone")))
        env = narration.capture(_manager())
        narration.close()
        # The five keys survive -- `record_conditions(**env)` still has a shape to
        # splat -- but every value is unknown rather than yesterday's.
        assert set(env) == set(narration.payload()["env"])
        assert all(value is None for value in env.values())
        assert all(value is None for value in narration.payload()["env"].values())

    # -- the soak, which is the longest silence --------------------------------

    def test_the_soak_publishes_the_rig_on_its_own_poll_cadence(self, tmp_path,
                                                               monkeypatch):
        """The one long phase with an IDLE bus, and the one an operator at hour
        two is actually asking about.

        `HoldWatch` already polls both controllers here every 30 s; a capture on
        the same cadence adds five Modbus reads per 30 s to a bus with no sweep
        in flight. Nothing comparable is added anywhere a sweep IS in flight.
        """
        import softae.core.conditions_capture as CC

        reads = []
        real_read = CC.read_environment
        monkeypatch.setattr(
            CC, "read_environment",
            lambda manager: reads.append(1) or real_read(manager))
        # Counted rather than computed: how many polls a soak spends depends on
        # the settle credit, and a test that restated that arithmetic would be
        # asserting its own copy of it.
        watch_polls = []
        real_poll = H.HoldWatch.poll
        monkeypatch.setattr(
            H.HoldWatch, "poll",
            lambda self: watch_polls.append(1) or real_poll(self))

        assert self._run(tmp_path, "sksee", "--soak-h", "1") == V.EXIT_OK
        sweeps = len(_rows(tmp_path, "sksee", include_settle=True))
        # `run_cells` polls once per channel and `drift_check` once per recheck;
        # everything else the watch saw was the soak's own cadence.
        soak_polls = len(watch_polls) - 3 - 1
        assert soak_polls > 100                            # a real hour of them
        assert len(reads) == sweeps + soak_polls

        progress = [e for e in _stream(_only_run_dir(tmp_path))
                    if e["type"] == "progress" and e["phase"] == "soak"]
        # One record per CONSOLE line, not one per poll: a four-hour soak costs
        # ~48 records instead of ~480.
        assert len(progress) == soak_polls // H.SOAK_PRINT_EVERY_N_POLLS
        assert progress[-1]["total"] == 3600

    def test_a_soak_whose_clock_restarted_says_so_in_the_stream(self, tmp_path,
                                                               monkeypatch):
        """Exactly what somebody checking at hour two needs to be told.

        Its own record rather than one more `progress` line, because it is the
        one thing in the soak that is not monotone: a watcher reading progress
        alone would see the count go backwards with no account of why.
        """
        polls = {"n": 0}

        def _blip(self):
            polls["n"] += 1
            self.excursion = polls["n"] in (3, 4)

        monkeypatch.setattr(H.HoldWatch, "poll", _blip)
        assert self._run(tmp_path, "skx", "--soak-h", "0.1") == V.EXIT_OK

        restarts = [e for e in _stream(_only_run_dir(tmp_path))
                    if e["type"] == "soak_restart"]
        assert [e["restart"] for e in restarts] == [1, 2]
        assert restarts[0]["target_s"] == pytest.approx(360.0)
        assert restarts[0]["lost_s"] > 0

    # -- how it ended, on every path ------------------------------------------

    @pytest.mark.parametrize(
        "patch, expected, exit_code",
        [
            (RuntimeError("the mux stopped replying"), "error", V.EXIT_FAILED),
            (KeyboardInterrupt(), "interrupted", V.EXIT_INTERRUPTED),
            (H.RefuseToStart("not enough TREATMENT cells"), "aborted",
             V.EXIT_FAILED),
        ],
    )
    def test_run_finished_is_the_last_record_on_every_exit_path(
            self, tmp_path, monkeypatch, patch, expected, exit_code):
        """One `run_finished`, emitted from the `finally` AFTER the park.

        Emitted there rather than on each arm so it is the last record even on
        the paths no `except` names, and so it is a statement about a rig that
        has already been parked rather than a prediction about one that has not.
        """
        monkeypatch.setattr(H.HoldWatch, "poll", lambda self: (
            _ for _ in ()).throw(patch))
        assert self._run(tmp_path, "end") == exit_code

        events = _stream(_only_run_dir(tmp_path))
        finished = [e for e in events if e["type"] == "run_finished"]
        assert len(finished) == 1
        assert finished[0]["status"] == expected
        assert events[-1] is finished[0]
        assert events[-2]["type"] == "state" and events[-2]["new"] == "finished"
        # The park is narrated, and it precedes the finish.
        types = [e["type"] for e in events]
        assert types.index("park") < len(events) - 2


# ── S6-series: the criterion selector and surviving-channel mode ─────────────
#
# `20260821T173111Z_eis_validate` (tol 0.10) and `20260821T192508Z_eis_validate`
# (tol 0.20) both ran 11 rounds to `ceiling` on the same board at 40 C / 10 %RH
# and recorded nothing. The failure is not drift: ch18 ran 13, 11, 164, 90, 7 %
# and ch28 was 14 % in the first run and 94 % in the second. A film cannot do
# that -- it is a fitted R1 excursion moving through a trailing 3-round window --
# so selecting "stable" channels from a prior run selects noise, and the run
# needs a criterion that can say "this cell cannot be judged" without saying
# "this cell is moving".

#: R1 of a flat CONTROL cell: apex ~18 kHz, well above `baseline_ok_hz`.
_R_CONTROL = 1.0e4
#: R1 values whose apexes land inside the resolving window, so a survivor set can
#: be asked whether it still carries both arms.
_R_TREATMENT = 5.3e6
_R_TREATMENT_B = 4.0e6
#: A cell alternating ~2.6x about a STABLE mean -- ch25's shape. Its deviation is
#: ~45 % every round, so the deviation criterion never clears it and never
#: certifies; its residual is ~45 % too, so the rate criterion calls it
#: unjudgeable rather than moving. That difference is the whole feature.
_R_UNJUDGEABLE = (1.0e4, 2.6e4)
#: The same shape inside the resolving window, so a board can be built whose
#: only TREATMENT cell is one the criterion cannot speak for. Both values fit --
#: a cell that merely fails to fit leaves the window as `no_value` and is a
#: different finding.
_R_UNJUDGEABLE_TREATMENT = (3.0e6, 8.0e6)


def _flat(value, rounds):
    return [float(value)] * rounds


def _alternating(rounds, values=_R_UNJUDGEABLE):
    return [values[index % 2] for index in range(rounds)]


class _ScriptedRH:
    """An RH controller whose per-round median is written down, not simulated."""

    last_safe_dry_error = ""
    last_safe_dry_duty = 0.01

    def __init__(self, medians):
        self.medians = [float(v) for v in medians]
        self.reads = 0

    def get_H(self):
        value = self.medians[min(self.reads, len(self.medians) - 1)]
        self.reads += 1
        return value


def _preroll_settle(tmp_path, series, rh_medians, *, rounds=10, **flags):
    """`settle_phase` over a scripted board AND a scripted room.

    The preroll decides on the round-cadence RH spread, so the room has to be
    scriptable independently of the films -- which the fast mock, whose RH
    converges monotonically toward its setpoint, cannot express.
    """
    rh = _ScriptedRH(rh_medians)

    class _Manager:
        def get(self, name):
            assert name == H.RH_CONTROLLER
            return rh

    plan = _plan(tmp_path, channels=",".join(str(c) for c in series), **flags)
    period_s = 90.0
    plan.settle_max_hold_s = period_s * (rounds - 1)
    index = {"n": -1}
    swept: list[tuple[int, int]] = []

    def measure(channel):
        if channel == plan.channels[0]:
            index["n"] += 1
        swept.append((index["n"] + 1, channel))
        values = series[channel]
        return _sweep_at(values[min(index["n"], len(values) - 1)])

    payloads: list[dict] = []
    clock = H.VirtualClock()
    outcome = H.settle_phase(_Manager(), plan, measure, sleep=clock.sleep,
                             now=clock, min_hold_first_s=0.0,
                             round_period_s=period_s, on_round=payloads.append)
    return plan, outcome, payloads, swept


#: A room that restarts noisy and goes quiet: the trailing 3-round spread first
#: falls inside 1.5 %RH at round 6, which is where the settle clock may start.
_RH_RESTART_TRANSIENT = [30.0, 26.0, 22.0, 20.5, 20.4, 20.3] + [20.2] * 8


def test_the_round_record_carries_the_interval_that_produced_the_verdict(
        tmp_path, capsys):
    """**The run that asked "is 0.025 dec/h achievable here?" could not answer it
    from its own record.**

    Every per-cell verdict is `U = |rate| + t(0.975, k-2)*SE`, and the stream
    carried the rate and not the SE -- so round 10's ten `rate_undetectable`
    verdicts on 20260913T171305Z could not be re-scored against any other band
    without repeating the 99 minutes.

    Admissible on exactly `deviation_rel_by_channel`'s line: a standard error, a
    residual RMS and a one-sided bound are gate state in per-hour units, not the
    observable behind them. Absent under `deviation`, exactly as the rest of the
    rate payload already is.
    """
    series = {18: _flat(_R_CONTROL, 14), 19: _flat(_R_TREATMENT, 14),
              20: _flat(_R_TREATMENT_B, 14)}
    _p, _o, payloads, _s = _preroll_settle(
        tmp_path, series, [20.0] * 16, rounds=10,
        settle_criterion="rate", settle_rate_tol_dec_per_h=0.05)
    capsys.readouterr()

    judged = [e for e in payloads if "rate_dec_per_h_by_channel" in e]
    assert judged, "the rate criterion must have reached a window"
    last = judged[-1]
    for key in ("stderr_dec_per_h_by_channel", "resid_rel_by_channel",
                "upper_bound_dec_per_h_by_channel"):
        assert set(last[key]) == set(last["rate_dec_per_h_by_channel"]), key
        assert all(value >= 0.0 for value in last[key].values()), key
    # The window's own detection floor, beside the per-cell intervals it is the
    # median of: together they are what "would a wider band have certified?"
    # needs, and neither alone is.
    assert last["reference_half_width_dec_per_h"] is not None
    # The bound IS |rate| + t*SE, so it cannot sit below either term.
    for channel, bound in last["upper_bound_dec_per_h_by_channel"].items():
        assert bound >= abs(last["rate_dec_per_h_by_channel"][channel])
        assert bound >= last["stderr_dec_per_h_by_channel"][channel]

    # Absent, not null, under `deviation`: "this run computed no rate" must stay
    # distinguishable from "this round's rate was unavailable".
    _p2, _o2, dev, _s2 = _preroll_settle(
        tmp_path, series, [20.0] * 16, rounds=6, name="devkeys")
    capsys.readouterr()
    for entry in dev:
        assert "stderr_dec_per_h_by_channel" not in entry
        assert "resid_rel_by_channel" not in entry
        assert "upper_bound_dec_per_h_by_channel" not in entry


def test_the_settle_clock_does_not_start_until_the_room_is_quiet(
        tmp_path, capsys):
    """**The tool's own actuation was entering its own regressor.**

    `approach_condition` writes the RH setpoint and starts the loop at launch,
    and the settle clock starts ~30 s later. On 20260913T171305Z the room then
    wandered for ~70 min and five cells were reported MOVING at -0.02 to -0.047
    dec/h -- a real slope, caused by the rig, judged as a property of the film.

    The discriminator is the ROUND-CADENCE spread of the RH medians, which only
    the settle rounds observe: `--approach-dwell-s` cannot see it, because RH was
    inside 2 %RH of its setpoint from the first poll.

    Withheld at the HARNESS and not in `SettleTracker`, which is shared with
    `autonomous_wiring.drive_settle_phase`.
    """
    series = {18: _flat(_R_CONTROL, 14), 19: _flat(_R_TREATMENT, 14),
              20: _flat(_R_TREATMENT_B, 14)}
    _plan_, outcome, payloads, _swept = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT,
        settle_criterion="rate", settle_rate_tol_dec_per_h=0.05)
    capsys.readouterr()

    # Rounds 1-5 saw a room spanning 8.0, 5.5 and 1.6 %RH across its trailing
    # window; round 6's spans 0.2. The band is the FLAG's 1.5, never the
    # constant's -- a zone that hunts wider is given a wider band, not an
    # endless preroll.
    assert [e["round"] for e in payloads if e["preroll"]] == [1, 2, 3, 4, 5]
    assert all(e["preroll"] is False for e in payloads[5:])
    # A preroll round reached no verdict at all, which is not the same as a
    # verdict of "not yet".
    for entry in payloads[:5]:
        assert entry["evaluable"] is None
        assert entry["participating"] == []
        assert entry["settled"] is False
    # ...and the spread each preroll round was held on is in the record, beside
    # the band it was held against -- OFF is not spelled like SATISFIED here
    # either. Round 3's trailing window spans 30->22 and round 5's 22->20.4;
    # round 6's 0.2 is what releases the clock.
    assert payloads[2]["rh_spread_pct"] == pytest.approx(8.0)
    assert payloads[4]["rh_spread_pct"] == pytest.approx(1.6)
    assert all(e["rh_stability_pct"] == pytest.approx(1.5) for e in payloads)
    assert outcome.n_rounds >= 6


def test_a_preroll_round_is_swept_and_narrated_but_not_judged(tmp_path, capsys):
    """Three separable properties, and dropping any one of them loses something.

    SWEPT, because the sweep is what measures the room in the first place, and
    because the apex histogram is built from it. NARRATED, because the rounds a
    run spent waiting for its own chamber are the diagnosis when it ends at a
    ceiling. CHARGED TO THE CEILING, because a preroll that bought free time
    would let a hunting zone spend an unbounded hold.
    """
    series = {18: _flat(_R_CONTROL, 14), 19: _flat(_R_TREATMENT, 14),
              20: _flat(_R_TREATMENT_B, 14)}
    plan, outcome, payloads, swept = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6,
        settle_criterion="rate", settle_rate_tol_dec_per_h=0.05)
    out = capsys.readouterr().out

    preroll_rounds = [e["round"] for e in payloads if e["preroll"]]
    assert preroll_rounds, "this fixture exists to produce a preroll"
    for index in preroll_rounds:
        # SWEPT: every channel, on every preroll round.
        assert {ch for n, ch in swept if n == index} == set(plan.channels)
        # NARRATED: the round is in the stream with its own record.
        assert [e for e in payloads if e["round"] == index]
    # CHARGED: the ceiling counted them, so the phase stopped at the ceiling
    # rather than running on until the room happened to co-operate.
    assert outcome.n_rounds == len(payloads) == 6
    assert "PREROLL" in out
    assert "the room is QUIET" in out

    # OFF is off: `--rh-stability-pct 0` is the gate off, and an off gate is no
    # preroll at all rather than an unsatisfiable one.
    _p, _o, off_payloads, _s = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6, name="off",
        settle_criterion="rate", settle_rate_tol_dec_per_h=0.05,
        rh_stability_pct=0)
    capsys.readouterr()
    assert all(e["preroll"] is False for e in off_payloads)

    # And the shipped criterion is untouched: the transient's harm is to a
    # regressed SLOPE, and `deviation` is a scatter about its own window mean
    # that the RH clause already refuses on directly.
    _p2, _o2, dev_payloads, _s2 = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6, name="dev")
    capsys.readouterr()
    assert all(e["preroll"] is False for e in dev_payloads)
    # Its window is judged from round 3, which the preroll would have withheld.
    assert dev_payloads[2]["evaluable"] is not None

    # **And plain `both` is a SHADOW, so it does not preroll either.** Withholding
    # rounds there would shift the DEVIATION window, and `both` is defined as
    # returning a verdict identical to `deviation`'s -- a shadow that moves the
    # thing it shadows is not a shadow. Under `both --survivors on` the rate
    # decides the partition, which is where `_announce_rate_floor` already draws
    # the same line, so there the preroll applies.
    _p3, _o3, shadow, _s3 = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6, name="shadow",
        settle_criterion="both", settle_rate_tol_dec_per_h=0.1)
    capsys.readouterr()
    assert all(e["preroll"] is False for e in shadow)


def test_the_trend_table_shows_preroll_fits_marked_rather_than_n_a(
        tmp_path, capsys):
    """**"Unknown" was being spelled with the same token as "measured".**

    The preroll withholds `observe`, so `tracker.rounds` is empty and a table
    rendered from it printed `n/a` in every cell of a 12-channel board for four
    rounds (`20260914T010938Z`) -- while the fits behind those cells were being
    computed, counted (`n_modelled 12`) and written to disk. The numbers are
    printed, and marked as what they are.

    **Display only.** The tracker is not fed, the EMA folds only judged rounds
    (none yet, so `n` reads 0), and the verdict is untouched -- which
    `test_trend_table_leaves_every_settle_verdict_bit_identical` is the standing
    assertion for.
    """
    series = {18: _flat(_R_CONTROL, 14), 19: _flat(_R_TREATMENT, 14),
              20: _flat(_R_TREATMENT_B, 14)}
    plan, _outcome, payloads, _swept = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6,
        settle_criterion="rate", settle_rate_tol_dec_per_h=0.05)
    out = capsys.readouterr().out

    preroll = [e["round"] for e in payloads if e["preroll"]]
    assert preroll, "this fixture exists to produce a preroll"
    marked = [ln for ln in out.splitlines() if T.PREROLL_NOTE in ln]
    assert len(marked) == len(plan.channels) * len(preroll)
    for line in marked:
        fields = line.split()
        # Flagged, because the gate really is not counting this channel...
        assert fields[0] == "!"
        # ...but the fit is a number rather than an absence.
        assert fields[2] != "n/a"
        # No baseline yet, and that one IS an absence: nothing has been judged.
        assert fields[3] == "n/a" and fields[4] == "0"

    # Positive control for the assertion above: the pre-fix render -- the whole
    # table off an empty tracker history -- is `n/a` in exactly the column this
    # test reads, so a regression that stopped passing the fits would redden it.
    H._print_trend([], plan, None, {}, 2)
    blank = [ln for ln in capsys.readouterr().out.splitlines()
             if ln.startswith(" " * 9) and " ch" not in ln]
    assert blank and all(ln.split()[1] == "n/a" for ln in blank)

    _p4, _o4, routed, _s4 = _preroll_settle(
        tmp_path, series, _RH_RESTART_TRANSIENT, rounds=6, name="routed",
        settle_criterion="both", settle_rate_tol_dec_per_h=0.1, survivors="on")
    capsys.readouterr()
    assert [e["round"] for e in routed if e["preroll"]] == [1, 2, 3, 4, 5]


def _survivor_settle(tmp_path, series, *, rounds=9, on_round=None, **flags):
    """`settle_phase` over a scripted board long enough for a RATE window.

    Six rounds is the fewest at which a rate interval is worth quoting and the
    armed consensus rule buys a seventh (`rate_window_rounds`), so every test
    here runs nine: the deviation criterion's window is three and the difference
    between them is the thing under test.

    Every *flag* goes in through the real CLI, on `_scripted_settle`'s
    precedent, so a test asserting on the criterion is asserting on the whole
    path an operator actually uses rather than on a plan field set by hand.
    """
    plan = _plan(tmp_path, channels=",".join(str(c) for c in series), **flags)
    period_s = 90.0
    plan.settle_max_hold_s = period_s * (rounds - 1)
    index = {"n": -1}

    def measure(channel):
        if channel == plan.channels[0]:
            index["n"] += 1
        values = series[channel]
        return _sweep_at(values[min(index["n"], len(values) - 1)])

    clock = H.VirtualClock()
    return plan, H.settle_phase(_manager(), plan, measure, sleep=clock.sleep,
                                now=clock, min_hold_first_s=0.0,
                                round_period_s=period_s, on_round=on_round)


def _partitionable_board(rounds=9):
    """Two quiet CONTROL cells, two quiet TREATMENT cells, one unjudgeable."""
    return {
        18: _flat(_R_CONTROL, rounds), 19: _flat(_R_CONTROL, rounds),
        20: _flat(_R_TREATMENT, rounds), 21: _flat(_R_TREATMENT_B, rounds),
        22: _alternating(rounds),
    }


def _wobble(base, rounds, pct):
    """A cell jittering +/-*pct* about a stable mean, round to round."""
    return [float(base) * (1.0 + pct * ((index % 2) * 2 - 1))
            for index in range(rounds)]


def _noisy_board(rounds=9):
    """A board with a NON-ZERO median residual, which is what a floor needs.

    `_partitionable_board`'s four quiet cells are exactly flat, so the median
    residual across the window is 0 and `_reference_half_width` is 0 -- a
    detection floor no band can sit below, which makes every floor assertion
    vacuous. Here every cell carries ~1 % of round-to-round scatter, so the
    median residual is a real number, and ch22 keeps its 2.6x alternation so the
    DEVIATION criterion never certifies and the phase runs long enough for a
    rate window to exist at all.
    """
    return {
        18: _wobble(_R_CONTROL, rounds, 0.010),
        19: _wobble(_R_CONTROL, rounds, 0.012),
        20: _wobble(_R_TREATMENT, rounds, 0.011),
        21: _wobble(_R_TREATMENT_B, rounds, 0.013),
        22: _alternating(rounds),
    }


def test_settle_criterion_default_is_the_shipped_one_and_is_pinned_to_it():
    """The restated word, pinned to the criterion's home for the reason
    `DEFAULT_SETTLE_TOL_REL` is: this module holds no module-level `softae`
    imports, so a divergence has to fail here rather than at the bench."""
    from softae.analysis.equilibration import (
        SETTLE_CRITERIA,
        SETTLE_CRITERION_DEVIATION,
    )

    assert H.DEFAULT_SETTLE_CRITERION == SETTLE_CRITERION_DEVIATION
    assert {"deviation", "rate", "both"} == set(SETTLE_CRITERIA)


def test_settle_phase_the_default_criterion_computes_no_rate_at_all(tmp_path):
    """At the defaults nothing about the rate exists -- not in the outcome, not
    in the payload, not on the console. `--survivors off` is the same claim one
    level up, and both are what "byte-identical until an operator opts in"
    means."""
    payloads = []
    _plan_used, outcome = _survivor_settle(
        tmp_path, _partitionable_board(), on_round=payloads.append)

    assert outcome.verdict == "ceiling"        # ch22 holds it, as it always did
    assert outcome.survivors == [] and outcome.dropped == {}
    assert outcome.survivor_projected == {} and outcome.survivor_refusal == ""
    assert outcome.pooled_rate_per_hour is None
    assert payloads and all(p["settle_criterion"] == "deviation" for p in payloads)
    assert all("rate_settled" not in p for p in payloads)


def test_settle_phase_both_mode_verdict_is_identical_to_deviation(tmp_path):
    """Shadow mode routes on deviation, and "identical" is asserted field by
    field over the whole outcome rather than on `verdict` alone."""
    board = _partitionable_board()
    shipped_payloads, shadow_payloads = [], []
    _p1, shipped = _survivor_settle(tmp_path, board,
                                    on_round=shipped_payloads.append)
    _p2, shadow = _survivor_settle(
        tmp_path, board, settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, on_round=shadow_payloads.append)

    for name in ("verdict", "n_rounds", "elapsed_s", "projected",
                 "tolerance_achievable", "noise_floor_rel"):
        assert getattr(shipped, name) == getattr(shadow, name), name
    # Every shipped field of every round, except the one word that says WHICH
    # gate routed -- which differs precisely because the operator asked for the
    # shadow, and which a reader of the record needs in order to interpret it.
    for shipped_round, shadow_round in zip(shipped_payloads, shadow_payloads):
        for key, value in shipped_round.items():
            if key != "settle_criterion":
                assert shadow_round[key] == value, key
    assert all(p["settle_criterion"] == "both" for p in shadow_payloads)


def test_settle_phase_both_mode_reports_the_rate_it_did_not_route_on(tmp_path):
    """The other half: an identical verdict is worthless as a shadow if no rate
    came back with it. This is the record a bench run compares the two criteria
    from, so the per-cell numbers have to be in it."""
    payloads = []
    _plan_used, outcome = _survivor_settle(
        tmp_path, _partitionable_board(), settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, on_round=payloads.append)
    judged = [p for p in payloads if "rate_settled" in p]

    assert judged, "the shadow rate must reach the round record"
    assert judged[-1]["rate_quiet"] == [18, 19, 20, 21]
    assert judged[-1]["rate_moving"] == []
    assert judged[-1]["rate_unjudgeable"] == [22]
    assert judged[-1]["rate_dec_per_h_by_channel"]["18"] == pytest.approx(0.0)
    # ...and it still routed on nothing: the verdict is the deviation one.
    assert outcome.verdict == "ceiling"
    # Recorded even with `--survivors off`, because a denominator is not routing.
    assert outcome.survivors == [18, 19, 20, 21]
    assert outcome.dropped == {22: "unsettleable"}


def test_settle_phase_survivors_off_leaves_the_ceiling_a_ceiling(tmp_path):
    """The flag is what converts a refusal into a partition, and without it the
    partition is recorded and has no routing power whatsoever."""
    _plan_used, outcome = _survivor_settle(
        tmp_path, _partitionable_board(), settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1)

    assert outcome.verdict == "ceiling" and not outcome.certified
    assert outcome.survivor_projected == {}
    with pytest.raises(H.RefuseToStart, match="ceiling"):
        H.assert_settle_licensed(outcome)


def test_settle_phase_survivors_partitions_at_the_ceiling_with_reasons(
        tmp_path, capsys):
    """The feature: proceed on the cells the criterion could speak for, and say
    which cells it could not and why."""
    _plan_used, outcome = _survivor_settle(
        tmp_path, _partitionable_board(), settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, survivors="on")
    lines = capsys.readouterr().out.splitlines()

    assert outcome.verdict == "survivors"
    assert not outcome.certified           # a weaker claim, not a clean hold
    assert outcome.survivors == [18, 19, 20, 21]
    assert outcome.dropped == {22: "unsettleable"}
    assert outcome.survivor_refusal == ""
    assert outcome.survivor_projected[R.CONTROL] == 2
    assert outcome.survivor_projected[R.TREATMENT] == 2
    H.assert_settle_licensed(outcome)      # licensed, and never silently
    announced = [ln for ln in lines if "SURVIVORS" in ln]
    assert announced and "ch22 (unsettleable)" in announced[0]
    # The bias is named where a reader meets it, not only in a docstring.
    assert any("CONDITIONAL ON SETTLING" in ln for ln in lines)


def test_a_dropped_cells_failure_does_not_count_toward_the_consecutive_limit(
        tmp_path, monkeypatch, capsys):
    """The guard is for a CASCADING COMMS FAILURE, and a dropped cell is not one.

    Three failures in a row is the bus, not the cells -- but a cell the settle
    gate already declined to speak for is not evidence about the board's health.
    On the operator's board ch7 (an empty well), ch9, ch15 and ch16 are adjacent
    and never carried a value in ten rounds, so a limit of 3 would end the run
    before the first good cell was measured, which is why
    `--max-consecutive-failures 16` was typed -- disabling the guard for the whole
    run including for the failure it exists to catch.

    The sweep is UNCHANGED: a dropped cell is still swept and still stamped.
    Only the denominator moves.
    """
    plan = _plan(tmp_path, channels="18,19,20", max_consecutive_failures=2)
    ctx = _context(tmp_path, _manager(), plan)
    ctx.dropped = {18: "dropped_unevaluable", 19: "dropped_unevaluable"}
    swept: list[int] = []

    def _fail(context, channel, arm):
        swept.append(int(channel))
        raise RuntimeError(f"ch{channel} dead")

    monkeypatch.setattr(V, "measure_reference", _fail)
    # Two dropped cells fail first and must NOT arm the limit; ch20 is the only
    # cell whose failure counts, and one is below the limit of two.
    V.run_cells(ctx, object(), [18, 19, 20])

    assert swept == [18, 19, 20], "a dropped cell is still SWEPT"
    assert ctx.consecutive_failures == 1
    out = capsys.readouterr().out
    assert "ch18 failed" in out and "is DROPPED, so it does not count" in out
    assert "ch20 failed" in out and "1 consecutive" in out

    # ...and without the partition the same three failures end the run, which is
    # what keeps this from being a guard that no longer guards.
    plain = _context(tmp_path, _manager(), plan)
    with pytest.raises(RuntimeError, match="consecutive cell failures"):
        V.run_cells(plain, object(), [18, 19, 20])
    capsys.readouterr()


def test_max_consecutive_failures_defaults_to_the_board_under_survivors(tmp_path):
    """The default depends on the PLAN, so it is resolved where the plan is.

    Under `--survivors on` the run has already said some cells may not be
    speakable for; holding it to three consecutive failures across a board it
    expects to partition is the same mismatch in the other direction. A typed
    value still wins in either mode -- the flag is not being taken away.
    """
    survivors = {"settle_criterion": "rate", "settle_rate_tol_dec_per_h": 0.05,
                 "survivors": "on", "min_treatment": 1}

    assert _plan(tmp_path, channels="18-32").max_consecutive_failures == 3
    assert H.DEFAULT_MAX_CONSECUTIVE_FAILURES == 3
    board = _plan(tmp_path, channels="18-32", **survivors)
    assert board.max_consecutive_failures == len(board.channels) == 15
    # A typed value wins in both modes.
    assert _plan(tmp_path, channels="18-32", max_consecutive_failures=4
                 ).max_consecutive_failures == 4
    assert _plan(tmp_path, channels="18-32", max_consecutive_failures=4,
                 **survivors).max_consecutive_failures == 4


def test_settle_phase_survivors_never_drops_a_cell_proven_to_be_moving(tmp_path):
    """A moving cell is evidence about the SAMPLE and blocks; an unjudgeable one
    is an absence and may be dropped. Collapsing the two would let a partition
    certify a board that is still drying, which is the failure the criterion was
    built to prevent rather than to introduce."""
    board = _partitionable_board()
    # ch23: R1 climbing steadily over the hold, so sigma is falling -- a drying
    # film, with scatter far below its trend.
    board[23] = [_R_CONTROL * (1.0 + 0.12 * index) for index in range(8)]
    _plan_used, outcome = _survivor_settle(
        tmp_path, board, settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, survivors="on")

    assert outcome.verdict == "ceiling"                 # NOT survivors
    assert outcome.dropped[23] == "rate_moving"
    assert "PROVEN to be still moving" in outcome.survivor_refusal
    with pytest.raises(H.RefuseToStart, match="did not rescue it"):
        H.assert_settle_licensed(outcome)


def test_settle_phase_survivors_below_min_channels_refuses_rather_than_proceeding(
        tmp_path):
    """Checked AFTER the drop. Falling back to the whole board would be treating
    an absence of evidence as evidence, which is the error `settle_check`'s own
    `evaluable`/`settled` split exists to refuse."""
    rounds = 8
    board = {18: _flat(_R_CONTROL, rounds), 20: _flat(_R_TREATMENT, rounds),
             22: _alternating(rounds), 23: _alternating(rounds),
             24: _alternating(rounds)}
    _plan_used, outcome = _survivor_settle(
        tmp_path, board, settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, survivors="on")

    assert outcome.survivors == [18, 20]
    assert outcome.verdict == "ceiling"
    assert "below the settle gate's minimum of 3" in outcome.survivor_refusal
    assert "absence of evidence" in outcome.survivor_refusal


def test_settle_phase_survivors_with_one_arm_missing_refuses_because_d3_needs_both(
        tmp_path):
    """A survivor set that is all CONTROL has proven nothing: D1, D2 and D4 are
    TREATMENT statistics and D3 is the CONTROL noise floor."""
    rounds = 8
    board = {18: _flat(_R_CONTROL, rounds), 19: _flat(_R_CONTROL, rounds),
             20: _flat(_R_CONTROL, rounds),
             21: _alternating(rounds, _R_UNJUDGEABLE_TREATMENT)}
    _plan_used, outcome = _survivor_settle(
        tmp_path, board, settle_criterion="both",
        settle_rate_tol_dec_per_h=0.1, survivors="on")

    assert outcome.survivors == [18, 19, 20]
    assert outcome.verdict == "ceiling"
    assert "carry no TREATMENT cell" in outcome.survivor_refusal


def test_settle_phase_the_rate_criterion_certifies_on_its_quiet_cells_and_names_the_rest(
        tmp_path):
    """A `settled` under the rate criterion is ALREADY conditional on settling.

    `rate_check` aggregates per cell -- a cell it cannot judge does not block --
    so a board certifies on its quiet cells while an unjudgeable one sits inside
    it. Those cells are recorded rather than certified by silence, which is what
    lets the run stamp their rows apart from the survivors'.
    """
    _plan_used, outcome = _survivor_settle(
        tmp_path, _partitionable_board(), settle_criterion="rate",
        settle_rate_tol_dec_per_h=0.1, survivors="on")

    assert outcome.verdict == "settled" and outcome.certified
    assert outcome.survivors == [18, 19, 20, 21]
    assert outcome.dropped == {22: "unsettleable"}
    # The partition is recorded even though nothing was refused -- the flag, not
    # the verdict, is what says the rows must carry it.
    assert outcome.survivor_projected[R.TREATMENT] == 2


def _stamped_cell(channel, hold_certified):
    """One minimal cell whose rows carry *hold_certified* -- enough for H1 and
    for the population census, and nothing else."""
    cell = f"{channel}:30:25:1"

    def row(measurement_id, arm, sigma):
        return R.SweepRecord(
            measurement_id=measurement_id, run_id="run", channel=channel,
            timestamp="2026-08-22T00:00:00", seconds=10.0,
            params={"eis_validation_arm": arm, "eis_validation_cell": cell,
                    "eis_validation_hold_certified": hold_certified,
                    "eis_validation_hold_excursion": False,
                    "eis_validation_apex_hz": 30.0,
                    "eis_validation_arc_state": "closed",
                    "eis_validation_band_below_apex_decades": 1.5,
                    "eis_validation_band_min_decades": 1.0,
                    "eis_validation_f_lo_hz": 1.351},
            sigma=sigma, sigma_is_bound=False, r1_ohm=1.0 / sigma,
            gate_verdict="accept", gate_log=[], fit_arc_state="closed")

    return R.Cell(key=cell, channel=channel,
                  reference=row(channel * 10, R.ARM_REFERENCE, 1e-6),
                  scout=row(channel * 10 + 1, R.ARM_SCOUT, 1.2e-6),
                  follow_up=row(channel * 10 + 2, R.ARM_FOLLOW_UP, 1.1e-6))


def test_a_survivor_stamp_withholds_h1_and_does_not_yet_exclude_the_dropped_row():
    """**A spec premise that does not hold, pinned as the behaviour it is.**

    Section 6.4 asserts that a dropped row "is excluded from the statistics by
    machinery that already exists -- no new filter". It is not. The only reader
    of `hold_certified` in the rule module builds the SET of certifications for
    H1; nothing filters rows out of D1-D4, which are partitioned by BAND. So a
    survivors run today does two things, and only one of them was intended:

    * H1 withholds, because the set is not `{"settled"}` -- the conservative
      direction, and arguably the correct one for a conditioned population;
    * a dropped cell is still counted as USABLE and still enters the accuracy
      tables, which is the half that matters and the half the spec promised was
      already handled. The only thing that removes a row from those tables today
      is a warn-grade excursion.

    `eis_validate_rule.py` is not this change's to edit, so this test records the
    gap rather than closing it. If a later edit teaches the rule module to filter
    on the stamp, this test is where the change announces itself.
    """
    from softae.tools import eis_validate_rule as RULE

    cells = [_stamped_cell(18, "survivors"), _stamped_cell(19, "survivors"),
             _stamped_cell(20, "dropped_unevaluable")]
    verdict = RULE.evaluate(cells, min_treatment=1)
    h1 = [c for c in verdict.criteria if c.name.startswith("H1")][0]

    h2 = [c for c in verdict.criteria if c.name.startswith("H2")][0]

    assert h1.status != "PASS"
    assert "survivors" in h1.observed and "dropped_unevaluable" in h1.observed
    assert verdict.outcome != "GO"
    # ...and all three cells, the dropped one included, are still USABLE. That
    # is the gap: the stamp is recorded and nothing acts on it.
    assert "3 usable" in h2.observed
    # THE REGRESSION GUARD for the 2026-09-14 H1 widening: `settled` beside a
    # `dropped_*` word now passes H1, and `survivors` beside one deliberately
    # does NOT -- a rescue is a conditioned board, and H1 speaks for boards.
    assert any("hold was not certified" in reason for reason in verdict.reasons)


def test_evaluate_h1_pass_settled_with_dropped_unjudgeable_channels():
    """**The `20260914T132645Z_eis_validate` defect, pinned.**

    H1 is a BOARD-level check, and `--survivors on` stamps the partition onto
    every cell the rate criterion could not individually judge -- whether or not
    the board needed the partition to certify. So the first board this rig ever
    certified `settled` outright carried `{settled, dropped_unevaluable}` across
    its rows, and H1's old literal `certifications <= {"settled"}` reported
    INSUFFICIENT on a hold that held.

    A `dropped_*` stamp answers "was THIS cell part of what the verdict rests
    on", never "is the verdict itself compromised", so it does not withhold.
    """
    from softae.tools import eis_validate_rule as RULE

    cells = [_stamped_cell(18, "settled"), _stamped_cell(19, "settled"),
             _stamped_cell(20, "dropped_unevaluable")]
    verdict = RULE.evaluate(cells, min_treatment=1)
    h1 = [c for c in verdict.criteria if c.name.startswith("H1")][0]

    assert h1.status == "PASS"
    assert "settled" in h1.observed and "dropped_unevaluable" in h1.observed
    # The routing reached the criteria BELOW H1 -- which is the whole claim.
    # (These synthetic cells carry no TREATMENT band, so the run still lands on
    # INSUFFICIENT; what matters is that H1 is no longer the reason.)
    assert not any("hold was not certified" in reason
                   for reason in verdict.reasons)
    # ...and the drop is still visible, still counted, still not a filter.
    h2 = [c for c in verdict.criteria if c.name.startswith("H2")][0]
    assert "3 usable" in h2.observed


def test_evaluate_h1_fail_all_dropped_no_settled_member():
    """No vacuous pass: a board with nothing but drop stamps was never certified
    at all, so widening H1 to tolerate `dropped_*` must still require the
    board-level `settled` word to be PRESENT."""
    from softae.tools import eis_validate_rule as RULE

    cells = [_stamped_cell(18, "dropped_unevaluable"),
             _stamped_cell(19, "dropped_moving"),
             _stamped_cell(20, "dropped_unevaluable")]
    verdict = RULE.evaluate(cells, min_treatment=1)
    h1 = [c for c in verdict.criteria if c.name.startswith("H1")][0]

    assert h1.status == "FAIL"
    assert verdict.outcome == RULE.OUTCOME_INSUFFICIENT
    assert any("hold was not certified" in reason for reason in verdict.reasons)


def test_evaluate_h1_fail_disabled_unchanged():
    """`--settle disabled` is the one certification that WITHHOLDS rather than
    reports INSUFFICIENT, and the widening leaves both halves alone."""
    from softae.tools import eis_validate_rule as RULE

    cells = [_stamped_cell(ch, "disabled") for ch in (18, 19, 20)]
    verdict = RULE.evaluate(cells, min_treatment=1)
    h1 = [c for c in verdict.criteria if c.name.startswith("H1")][0]

    assert h1.status == "FAIL"
    assert verdict.outcome == RULE.OUTCOME_WITHHELD


def test_evaluate_h1_pass_settled_with_no_drops_at_all():
    """The baseline the widening may not move: an unpartitioned board still
    passes H1 on `{settled}` alone, exactly as it did."""
    from softae.tools import eis_validate_rule as RULE

    cells = [_stamped_cell(ch, "settled") for ch in (18, 19, 20)]
    verdict = RULE.evaluate(cells, min_treatment=1)
    h1 = [c for c in verdict.criteria if c.name.startswith("H1")][0]

    assert h1.status == "PASS"
    assert h1.observed == "settled"
    assert not any("hold was not certified" in reason
                   for reason in verdict.reasons)


def test_survivor_row_stamp_separates_a_moving_cell_from_an_unjudgeable_one():
    """The row stamp is coarse where the artifact is fine-grained, and it is
    deliberately NOT spelled `dropped_unsettleable`: `unsettleable` names one
    specific refusal and three others land here too."""
    from softae.analysis.equilibration import (
        DROPPED_STILL_MOVING,
        DROPPED_UNEVALUABLE,
    )

    assert H.survivor_row_stamp("rate_moving") == DROPPED_STILL_MOVING
    for why in ("rate_undetectable", "rate_span_too_short", "unsettleable",
                "no_value", "absent"):
        assert H.survivor_row_stamp(why) == DROPPED_UNEVALUABLE


def test_survivor_partition_accounts_for_every_channel_including_absent_ones():
    """An unexplained absence from both lists is how a denominator goes
    missing, which is exactly what made the two 2026-08-21 runs undiagnosable."""
    from types import SimpleNamespace

    from softae.analysis.equilibration import EXCLUDED_SIGMA_NULL

    rate = SimpleNamespace(
        quiet=[18, 19], moving=[20],
        by_channel={18: SimpleNamespace(refusal=""),
                    19: SimpleNamespace(refusal=""),
                    20: SimpleNamespace(refusal="rate_moving")},
        excluded={21: EXCLUDED_SIGMA_NULL})
    survivors, dropped = H.survivor_partition(rate, (18, 19, 20, 21, 22))

    assert survivors == [18, 19]
    # `no_value`, not `sigma_null`: the run's event stream forbids the
    # observable's vocabulary, and this map is bound for it.
    assert dropped == {20: "rate_moving", 21: "no_value", 22: "absent"}


def test_the_survivor_reasons_carry_no_observable_vocabulary():
    """The stream's own rule, and the new record is bound by it: `sigma_null`
    and `railed_R1` both spell forbidden substrings, so a drop reason is
    narrated in words that say the same thing without naming the quantity."""
    from types import SimpleNamespace

    from softae.analysis.equilibration import EXCLUDED_RAILED, EXCLUDED_SIGMA_NULL

    rate = SimpleNamespace(quiet=[], moving=[], by_channel={},
                           excluded={18: EXCLUDED_SIGMA_NULL,
                                     19: EXCLUDED_RAILED})
    _survivors, dropped = H.survivor_partition(rate, (18, 19))

    text = json.dumps(dropped).lower()
    for forbidden in ("r1", "sigma", "fit", "ohms"):
        assert forbidden not in text, forbidden


# ── S6b: the plan-level refusals, before anything is heated ──────────────────

def test_validate_plan_a_rate_criterion_without_a_band_is_refused(tmp_path):
    """A TYPED zero, which is what the `<= 0` refusal was always for.

    It used to be the default as well, and that is what changed: an operator who
    stated `--settle-criterion rate` and nothing else got this refusal, read the
    flag's help, derived 0.025 from H3 over a 2 h block, and set a band their own
    window could not resolve. The default is now 0.05 and the refusal is
    unchanged -- it catches the zero somebody meant.
    """
    plan = _plan(tmp_path, settle_criterion="rate", settle_rate_tol_dec_per_h=0)
    with pytest.raises(H.RefuseToStart, match="needs --settle-rate-tol-dec-per-h"):
        H.validate_plan(plan)
    # ...and the same plan at the default is admissible, which is the half that
    # would otherwise be asserted nowhere.
    H.validate_plan(_plan(tmp_path, settle_criterion="rate"))


def test_validate_plan_a_rate_band_above_the_maximum_is_refused(tmp_path):
    """`SETTLE_TOL_REL_MAX`'s argument, in the rate's unit: a band set too TIGHT
    is self-correcting because both of its refusals are non-evaluable, while one
    set too LOOSE certifies and the run looks exactly like a correct one."""
    plan = _plan(tmp_path, settle_criterion="rate",
                 settle_rate_tol_dec_per_h=H.SETTLE_RATE_TOL_DEC_PER_H_MAX + 0.1)
    with pytest.raises(H.RefuseToStart) as excinfo:
        H.validate_plan(plan)

    assert "DECADES PER HOUR" in str(excinfo.value)
    assert "factor of" in str(excinfo.value)


def test_validate_plan_survivors_on_the_deviation_criterion_is_refused(tmp_path):
    """The partition rests on telling MOVING from UNJUDGEABLE, and for a 3-round
    window the deviation statistic IS the window noise floor -- so partitioning
    on it would drop the moving cells along with the noisy ones."""
    plan = _plan(tmp_path, survivors="on")
    with pytest.raises(H.RefuseToStart, match="needs --settle-criterion"):
        H.validate_plan(plan)


def test_validate_plan_survivors_without_headroom_is_refused(tmp_path):
    """Refused at the prompt, not after ninety minutes at temperature."""
    plan = _plan(tmp_path, channels="18,19,20", settle_criterion="rate",
                 settle_rate_tol_dec_per_h=0.025, survivors="on",
                 min_treatment=4)
    with pytest.raises(H.RefuseToStart, match="before a single one is dropped"):
        H.validate_plan(plan)


def test_the_epilog_names_every_bench_failure_mode_and_its_flag():
    """**Both 2026-08-20 failures were written down in nobody's `--help`.**

    They live in source docstrings, and the operator who ran 2026-09-13 then
    typed two workaround flags this table would have named. The table is dated
    because each row is a claim about a specific run.

    Every flag it names is asserted to be a real `dest` on the `run` parser, so
    a rename reddens the table instead of leaving it quietly wrong -- which is
    the whole failure mode a help text has: it cannot be tested by reading it.
    """
    import re

    dests = {action.dest for action in _run_subparser()._actions}
    named = sorted(set(re.findall(r"--[a-z][a-z0-9-]+", V.BENCH_FAILURE_MODES)))

    assert len(named) >= 6, "a table naming no flags answers nothing"
    for flag in named:
        assert flag[2:].replace("-", "_") in dests, flag
    # The flags each proposal in the 2026-09-13 spec turns on are all present.
    for flag in ("--settle-tol-rel", "--settle-rate-tol-dec-per-h",
                 "--tolerance-c", "--max-consecutive-failures",
                 "--rh-stability-pct", "--survivors", "--settle-criterion"):
        assert flag in V.BENCH_FAILURE_MODES, flag
    # ...and it reaches the actual `--help`, not merely the constant.
    assert "FAILURE MODES SEEN ON THE BENCH" in V.build_parser().format_help()
    # ASCII only: `render_projection`'s rule, and this text goes to a Windows
    # console whose code page is not the one anybody assumes.
    V.BENCH_FAILURE_MODES.encode("ascii")
    # Proposals C and E have shipped, so their two placeholder rows are gone and
    # name the real flags -- which the loop above has already proved are real
    # `dest`s on the parser. Nothing in the table is unfixed any more.
    assert "NOT YET FIXED" not in V.BENCH_FAILURE_MODES
    for flag in ("--approach-dwell-s", "--settle-max-rounds"):
        assert flag in V.BENCH_FAILURE_MODES, flag


def test_validation_plan_fingerprint_covers_the_criterion_and_the_survivor_flag(
        tmp_path):
    """A `--resume` that switched criterion mid-run is exactly the after-the-fact
    criterion choice `eis_validate_rule` opens by forbidding -- and this is the
    resume that would be TEMPTING, because the operator who hits a ceiling has a
    looser criterion in hand and a half-finished run on disk.

    Conditional inclusion, on `settle_tol_rel`'s precedent, so every checkpoint
    written before these fields existed keeps its fingerprint.
    """
    shipped = _plan(tmp_path).fingerprint()

    assert _plan(tmp_path, settle_criterion="deviation").fingerprint() == shipped
    # A rate band typed beside `deviation` changes nothing that was measured.
    assert _plan(tmp_path, settle_rate_tol_dec_per_h=0.03).fingerprint() == shipped

    both = _plan(tmp_path, settle_criterion="both",
                 settle_rate_tol_dec_per_h=0.025).fingerprint()
    wider = _plan(tmp_path, settle_criterion="both",
                  settle_rate_tol_dec_per_h=0.05).fingerprint()
    survivors = _plan(tmp_path, settle_criterion="both",
                      settle_rate_tol_dec_per_h=0.025,
                      survivors="on").fingerprint()

    assert len({shipped, both, wider, survivors}) == 4


# ── S6c: what the run does with the partition ────────────────────────────────

def test_run_context_stamps_a_dropped_cell_apart_from_a_surviving_one(tmp_path):
    """`hold_certified` is per CHANNEL under a partition, because the run
    proceeded and this cell is not one the gate could speak for. The stamp is
    PROVENANCE and not a filter -- the rule module never selects on this column
    (`test_a_survivor_stamp_withholds_h1_and_does_not_yet_exclude_the_dropped_row`
    pins that) -- so the dropped cell's numbers survive on disk and in the
    accuracy tables, marked."""
    from softae.analysis.equilibration import DROPPED_UNEVALUABLE

    ctx = _context(tmp_path, _manager(), _plan(tmp_path))
    ctx.hold_certified = "survivors"
    ctx.dropped = {22: DROPPED_UNEVALUABLE}

    assert ctx.certification(18) == "survivors"
    assert ctx.certification(22) == DROPPED_UNEVALUABLE
    # And with no partition at all, every channel reads the run's own verdict.
    assert _context(tmp_path, _manager(),
                    _plan(tmp_path)).certification(22) == "settled"


def test_min_treatment_is_recomputed_on_the_survivors_not_on_the_board(
        tmp_path, monkeypatch):
    """AFTER the drop, never before. The board's census says nothing about the
    set that will actually be certified, so a run whose survivors carry one
    TREATMENT cell must refuse against `--min-treatment 2` even though the board
    projected three."""
    plan = _plan(tmp_path, min_treatment=2, settle_criterion="both",
                 settle_rate_tol_dec_per_h=0.025, survivors="on")
    outcome = H.SettleOutcome(
        verdict="survivors", n_rounds=8, elapsed_s=630.0,
        apex_by_channel={}, projected={R.TREATMENT: 3, R.CONTROL: 2},
        rh_median_pct=30.0, survivors=[18, 19, 20], dropped={21: "unsettleable"},
        survivor_projected={R.TREATMENT: 1, R.CONTROL: 2})

    monkeypatch.setattr(V, "approach_condition", lambda *a, **k: [])
    monkeypatch.setattr(V, "settle_phase", lambda *a, **k: outcome)
    monkeypatch.setattr(V, "soak_phase", lambda *a, **k: None)
    ctx = _context(tmp_path, _manager(), plan)

    with pytest.raises(H.RefuseToStart) as excinfo:
        V._establish_condition(ctx, plan, list(plan.channels))

    assert "only 1 channel(s) SURVIVED into TREATMENT" in str(excinfo.value)
    # The whole-board count would have passed, which is the bug being closed.
    assert outcome.projected[R.TREATMENT] >= plan.min_treatment


def test_the_dropped_set_and_its_reasons_reach_the_run_artifact(
        tmp_path, monkeypatch):
    """Without this record "11 of 13 settled" is unrecoverable after the fact,
    which is precisely the state both 2026-08-21 runs left behind."""
    plan = _plan(tmp_path, min_treatment=1, settle_criterion="both",
                 settle_rate_tol_dec_per_h=0.025, survivors="on")
    outcome = H.SettleOutcome(
        verdict="survivors", n_rounds=8, elapsed_s=630.0,
        apex_by_channel={}, projected={R.TREATMENT: 2, R.CONTROL: 2},
        rh_median_pct=30.0, survivors=[18, 19], dropped={20: "unsettleable"},
        survivor_projected={R.TREATMENT: 1, R.CONTROL: 1},
        pooled_rate_per_hour=0.023)

    monkeypatch.setattr(V, "approach_condition", lambda *a, **k: [])
    monkeypatch.setattr(V, "settle_phase", lambda *a, **k: outcome)
    monkeypatch.setattr(V, "soak_phase", lambda *a, **k: None)
    monkeypatch.setattr(V, "HoldWatch", lambda **k: None)
    ctx = _context(tmp_path, _manager(), plan)
    # The real narration, through the real opener: a `RunContext` built by hand
    # carries the inert one, which writes nothing -- and a test asserting on an
    # artifact that was never opened would pass against a record nobody wrote.
    ctx.narration = N.open_narration(ctx.run_dir)
    try:
        V._establish_condition(ctx, plan, list(plan.channels))
    finally:
        ctx.narration.close()

    records = [e for e in _stream(ctx.run_dir) if e["type"] == "settle_survivors"]
    assert len(records) == 1
    assert records[0]["survivors"] == [18, 19]
    assert records[0]["dropped"] == {"20": "unsettleable"}
    assert records[0]["floors_ok"] is True
    assert records[0]["pooled_rate_dec_per_h"] == pytest.approx(0.01, abs=1e-3)
    # ...and the drop reached the row stamps, which is what makes the cell's
    # provenance readable downstream -- it does not remove it from anything.
    assert ctx.certification(20) == "dropped_unevaluable"
    assert ctx.certification(18) == "survivors"


# ── Fit once: the settle sweep is fitted by `persist`, and reused ────────────

def test_settle_round_fits_each_spectrum_exactly_once(tmp_path, monkeypatch):
    """One `analyze_spectrum` per channel per round, not two.

    `persist` fits every sweep it writes, and `_round_fit` used to fit the same
    spectrum a second time to recover the same `R1`. This is the positive
    control for that seam: on the unmodified code it reads
    `2 * rounds * channels`, so a green here proves the reuse is wired rather
    than that the counter is broken. Counted on the whole production path --
    `settle_phase` driving `_settle_sweep` -- because that is where the two
    calls lived, one frame apart.
    """
    import softae.analysis.eis.engine as E

    manager = _manager({18: 30.0, 19: 30.0, 20: 30.0})
    plan = _plan(tmp_path, channels="18,19,20")
    ctx = _context(tmp_path, manager, plan)

    calls = {"n": 0}
    real = E.analyze_spectrum

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(E, "analyze_spectrum", counting)
    clock = H.VirtualClock()
    outcome = H.settle_phase(manager, plan, lambda ch: V._settle_sweep(ctx, ch),
                             sleep=clock.sleep, now=clock, min_hold_first_s=0.0)

    assert outcome.n_rounds > 0
    assert calls["n"] == outcome.n_rounds * len(plan.channels)


def test_canned_fit_reproduces_the_designed_resistance_of_a_synthetic_sweep():
    """`_sweep_at(r)` answers `r`, exactly, without a fitter.

    The invariant is algebraic, so the tolerance is float noise rather than a
    fit's convergence: an assertion against a fitter here would be an assertion
    about whichever engine `[eis] engine` names today.
    """
    from softae.analysis.eis.engine import analyze_spectrum

    for r_ohms in (1.0e4, 2.6e4, 5.3e6):
        report = analyze_spectrum(_sweep_at(r_ohms), cell=None,
                                  model_name="simpleSalt")
        assert report.engine == "canned"
        assert report.fit.R1 == pytest.approx(r_ohms, rel=1e-9)
        assert report.fit.success and report.fit.n_points_dropped == 0
        # The arc state is the REAL one: the consensus rule reads it, and a
        # canned state would make those tests assert on this fixture's opinion.
        assert report.fit.arc_closure.state == "closed"


def test_canned_fit_reads_the_mock_rigs_own_designed_r1(tmp_path):
    """A MockRig sweep is canned from the register, not from a closed form.

    The mock synthesises `R0 + CPE + R1||C0` plus noise, so nothing recovers its
    `R1` analytically -- which is exactly why `MockRig` records what it built.
    """
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    grid = EISParams.from_preset("Quick")
    path = tmp_path / "r.mscr"
    eis_run_mscrbuild(str(path), mux_ch=18, mVac=grid.mv_ac, f_hi=grid.f_hi,
                      f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
    rig = M.MockRig(default_apex_hz=30.0)
    eis = _eis_from_columns(rig.measure(18, path))

    designed = rig.r1_now(18)
    assert M.MockRig.designed_r1(eis) == pytest.approx(designed, rel=1e-12)
    report = analyze_spectrum(eis, cell=None, model_name="simpleSalt")
    assert report.engine == "canned"
    assert report.fit.R1 == pytest.approx(designed, rel=1e-12)


def test_the_canned_fit_delegates_rather_than_blanketing(tmp_path):
    """Where provenance is absent, the REAL fitter answers. Both routes proved.

    `SUBAGENT_RULES.md` §3.1(e): the two admission rules could be inverted by a
    later edit and every other test in this file would stay green, because a
    canned answer and a fitted answer agree on the spectra the fixture is for.
    They disagree on these.
    """
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    # 1. A MockRig spectrum whose register entry has been removed: same arrays,
    #    no provenance, and no closed form -- so it must reach the fitter.
    grid = EISParams.from_preset("Quick")
    path = tmp_path / "r.mscr"
    eis_run_mscrbuild(str(path), mux_ch=19, mVac=grid.mv_ac, f_hi=grid.f_hi,
                      f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
    columns = M.MockRig(default_apex_hz=30.0).measure(19, path)
    key = M.MockRig._spectrum_key(columns[:, 0], columns[:, 3])
    M.MockRig._designed_r1.pop(key, None)
    unstamped = _eis_from_columns(columns)

    assert M.MockRig.designed_r1(unstamped) is None
    assert analyze_spectrum(unstamped, cell=None,
                            model_name="simpleSalt").engine != "canned"

    # 2. An arc still rising at the sweep floor: the invariant holds perfectly
    #    and the answer is still the fitter's, because refusing is its judgement.
    assert analyze_spectrum(_open_arc_sweep(), cell=None,
                            model_name="simpleSalt").engine != "canned"

    # 3. A tail perturbed off the arc: the invariant itself says "not this".
    assert _debye_r1(_scattering_low_frequency_point(1.5)) is None


@pytest.mark.real_fit
def test_the_real_fit_marker_actually_opts_out():
    """`real_fit` reaches scipy. Without this the opt-out could be a no-op."""
    from softae.analysis.eis.engine import analyze_spectrum

    report = analyze_spectrum(_sweep_at(1.0e4), cell=None,
                              model_name="simpleSalt")
    assert report.engine != "canned"
    assert M.MockRig.designed_r1(_sweep_at(1.0e4)) is None


def test_a_railed_mock_well_is_not_canned_from_the_register(tmp_path):
    """A register hit is not a licence: rule 3 applies to it too.

    The rail knob is the one the mock already has -- `apex_hz`. `R1 = 1 / (2 pi
    C0 f)`, so a high enough commanded apex designs a well *below* `simpleSalt`'s
    100 Ohm floor, which is the case `_demote_if_railed` exists for and the case
    the rung-2 rehearsal puts on the board deliberately.

    Without the guard this is a silent wrong answer rather than a loud one: the
    register would hand back 72 Ohm with `success=True` where the route answers
    136 Ohm, so the settle gate would read a resistance the model cannot hold,
    on a `fitted` basis, and every other test in this file would stay green.
    """
    from softae.analysis.eis.engine import analyze_spectrum
    from softae.analysis.equilibration import r1_lower_bound_ohms
    from softae.core.eis_scripts import EISParams
    from softae.drivers.mscr_library import eis_run_mscrbuild

    grid = EISParams.from_preset("Quick")
    path = tmp_path / "rail.mscr"
    eis_run_mscrbuild(str(path), mux_ch=20, mVac=grid.mv_ac, f_hi=grid.f_hi,
                      f_lo=grid.f_lo_mHz, npts=grid.npts, mVdc=grid.mv_dc)
    rig = M.MockRig(apex_hz={20: 2.0e7})
    eis = _eis_from_columns(rig.measure(20, path), channel=20)

    designed = rig.r1_now(20)
    assert designed < r1_lower_bound_ohms("simpleSalt"), "the knob must actually rail"
    # The register DID record it -- so this is the guard being exercised, not a
    # lookup that happened to miss.
    assert M.MockRig.designed_r1(eis) == pytest.approx(designed, rel=1e-12)

    report = analyze_spectrum(eis, cell=None, model_name="simpleSalt")
    assert report.engine != "canned"

    fit = H._round_fit(20, eis)
    expected_basis = "fitted" if (
        report.fit is not None and report.fit.success
        and math.isfinite(float(report.fit.R1))) else "fit_failed"
    assert fit.basis == expected_basis
    # The route's number, never the register's.
    assert fit.r1_ohms != pytest.approx(designed, rel=1e-6)


def test_the_designed_r1_register_is_emptied_between_tests():
    """The autouse fixture's teardown clears it, so it cannot grow or leak."""
    assert M.MockRig._designed_r1 == {}


# ── --project given but blank: refused before anything is reached ────────────

@pytest.mark.parametrize("extra", [[], ["--dry-run"]], ids=["live", "dry_run"])
@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_eis_validate_run_project_empty_refused_before_manager_and_rig_peek(
        tmp_path, monkeypatch, capsys, value, extra):
    """A blank ``--project`` used to build a store in the current directory, after
    ``create_manager``, the rig peek and the bench prompt. ``--dry-run`` opens no
    store, and refuses too: the preview is where a mistyped variable surfaces."""
    from softae.core import run_lock
    from softae.drivers import factory

    def _never(*_a, **_k):
        raise AssertionError("reached past the --project check")
    monkeypatch.setattr(factory, "create_manager", _never)
    monkeypatch.setattr(run_lock, "foreign_run_lock", _never)
    monkeypatch.setattr("builtins.input", _never)
    default, paths = install_store_guard(monkeypatch, tmp_path)

    code = exit_code(V.main, ["run", "--channels", "18,19,20",
                              "--rh-setpoint-pct", "30", "--temp-setpoint-c", "25",
                              "--validation-name", "blank", "--project", value,
                              *extra])

    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert code == V.EXIT_FAILED
    assert len(lines) == 1 and "--project" in lines[0], lines
    assert paths == []
    assert not default.exists()
    assert not (tmp_path / "db").exists()


@pytest.mark.parametrize("mock", [[], ["--mock"]], ids=["real", "mock"])
@pytest.mark.parametrize("value", EMPTY_VALUES)
def test_eis_validate_run_blank_project_message_names_mock(
        tmp_path, monkeypatch, capsys, value, mock):
    """The refusal's "or leave --project out (...)" clause names both defaults,
    because what absence means depends on ``--mock``, typed or not."""
    from softae.core import project_arg

    default, paths = install_store_guard(monkeypatch, tmp_path)
    code = exit_code(V.main, ["run", "--channels", "18,19,20",
                              "--rh-setpoint-pct", "30", "--temp-setpoint-c", "25",
                              "--validation-name", "blank", "--project", value,
                              "--dry-run", *mock])

    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert code == V.EXIT_FAILED
    assert len(lines) == 1 and project_arg.MOCK_ABSENT in lines[0], lines
    assert paths == []
    assert not default.exists()


# ── --mock with no --project: the mock subfolder, never production ───────────

_MOCK_RUN = ["run", "--channels", "18,19,20", "--rh-setpoint-pct", "30",
             "--temp-setpoint-c", "25", "--mock", "--min-treatment", "1",
             "--drift-check", "0"]


def test_eis_validate_run_mock_no_project_writes_mock_store(tmp_path, monkeypatch):
    """``run --mock`` used to open ``[data] project_dir`` itself, so synthetic
    sweeps tagged like real ones landed in production. It now writes to the
    ``mock`` subfolder, as commissioning, env-hold and equilibration do."""
    default, paths = install_store_guard(monkeypatch, tmp_path)

    assert V.main([*_MOCK_RUN, "--validation-name", "m"]) == V.EXIT_OK

    mock_store = default / "mock"
    assert paths == [mock_store.resolve()]
    assert _rows(mock_store, "m")
    # Nothing of production's own was created: only the subfolder exists.
    assert sorted(p.name for p in default.iterdir()) == ["mock"]
    assert not (default / "db").exists()


def test_eis_validate_run_mock_explicit_project_honoured(tmp_path, monkeypatch):
    """The control: a named project is the explicit choice and is never redirected."""
    default, paths = install_store_guard(monkeypatch, tmp_path)
    named = tmp_path / "named"

    assert V.main([*_MOCK_RUN, "--validation-name", "m",
                   "--project", str(named)]) == V.EXIT_OK

    assert paths == [named.resolve()]
    assert _rows(named, "m")
    assert not (named / "mock").exists()
    assert not default.exists()


def test_eis_validate_run_mock_resume_reads_mock_store(tmp_path, monkeypatch):
    """``--resume`` follows the store it opened: the same mock subfolder, the same
    run id, the completed cells skipped, and production never touched."""
    default, paths = install_store_guard(monkeypatch, tmp_path)
    argv = [*_MOCK_RUN, "--validation-name", "mr"]
    mock_store = default / "mock"

    assert V.main(argv) == V.EXIT_OK
    first = _rows(mock_store, "mr")
    assert first
    assert V.main([*argv, "--resume"]) == V.EXIT_OK

    assert paths == [mock_store.resolve()] * 2
    after = _rows(mock_store, "mr")
    assert len(after) == len(first)
    assert {r.run_id for r in after} == {r.run_id for r in first}
    assert R.load_checkpoint(R.resolve_db(mock_store), "mr")["hold_epoch"] == 2
    assert not (default / "db").exists()
