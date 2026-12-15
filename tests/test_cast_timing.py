"""Cast timing after the overfill (``cast_timing_overfill_spec.md`` C1-C5, C7).

The precondition flush's post-preload wait gains a scale and its wick a
configurable dwell. ``[dropcast]`` is the default for every surface, a campaign
file may override either value, the compiler states both on the precondition
step, and a campaign records what it used at launch without fingerprinting it.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from PySide6.QtWidgets import QTableWidgetItem

from softae.config import loader
from softae.core.autonomous_wiring import (
    CampaignSpec,
    build_trial_workflow,
    campaign_spec_fingerprint,
    run_autonomous_campaign,
)
from softae.core import autonomous_wiring as aw
from softae.core.campaign_spec_io import (
    SpecLoadError,
    spec_from_dict,
    spec_to_dict,
    spec_toml_completeness,
)
from softae.core.data_store import DataStore
from softae.core.deposition_recipe import (
    DepositionSettings,
    PlanCompileError,
    build_deposition_workflow,
    check_precondition_timing,
    get_deposition_recipe,
    precondition_dwell_s,
)
from softae.core.deposition_steps import resolve_pcb
from softae.core.geometry import well_capacity_uL
from softae.core.task_catalog import Task, TaskCatalog
from softae.drivers.async_liquid_handler import preload_wait_s
from softae.drivers.mock_factory import create_mock_manager

PCB = {"grid": [8, 4], "spacing_mm": [10, 10]}
CHANNELS = [21, 22]
FORMULATION = {21: [10.0, 30.0], 22: [20.0, 20.0]}
SPACE = {
    "vol_p0": {"type": "float", "low": 5.0, "high": 30.0},
    "vol_p1": {"type": "float", "low": 5.0, "high": 30.0},
}
PARAMS = {"vol_p0": 22.0, "vol_p1": 12.0}

#: ``precondition_flush``'s dwell sequence at fe1f700, captured on the mock rig
#: before C1 landed. Keys name the call shapes in :data:`DRIVER_CASES`.
HEAD_DWELLS = {
    "no_plug": [5.0, 108.0, 5.0],
    "plug": [5.0, 20.0, 20.0, 80.0, 108.0, 5.0],
    "rate_total": [5.0, 67.2, 5.0],
}
DRIVER_CASES = {
    "no_plug": dict(ids=[0, 1], rate_list=[75, 75], vol_list=[10.0, 20.0],
                    flush_factor=2.0, plug_ids=[], plug_rate=150, plug_vol=30),
    "plug": dict(ids=[0, 1], rate_list=[75, 75], vol_list=[10.0, 20.0],
                 flush_factor=2.0, plug_ids=[0, 2], plug_rate=150, plug_vol=30,
                 plug_settle_s=80.0, plug_dwell_s=20.0),
    "rate_total": dict(ids=[0, 1, 2], rate_total=1500.0, vol_list=[30.0, 10.0, 5.0],
                       flush_factor=2.0, plug_ids=[]),
}


# ── Fixtures and helpers ─────────────────────────────────────────────────────

@pytest.fixture
async def connected():
    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


@pytest.fixture
def catalog() -> TaskCatalog:
    return TaskCatalog.load_toml(loader.tasks_toml_path())


@pytest.fixture
def dropcast(monkeypatch):
    """Pin ``[dropcast]``'s two timing keys; returns a setter for other values."""
    real = loader.dropcast_config

    def _set(scale: float, wick: float) -> None:
        monkeypatch.setattr(loader, "dropcast_config", lambda: {
            **real(), "preload_wait_scale": scale,
            "precondition_wick_dwell_s": wick})

    _set(2.0, 10.0)
    return _set


async def _dwells(lh, **kwargs) -> list[float]:
    """Run ``precondition_flush`` at zero time, recording every commanded dwell."""
    dwells: list[float] = []
    orig = type(lh)._dwell

    async def spy(seconds, time_scale):
        dwells.append(float(seconds))
        return await orig(seconds, 0.0)

    type(lh)._dwell = staticmethod(spy)
    try:
        await lh.execute("precondition_flush", flush_x=-50.0, flush_y=50.0,
                         wick_x=-50.0, wick_y=-25.0, time_scale=0.0, **kwargs)
    finally:
        type(lh)._dwell = staticmethod(orig)
    return dwells


def _spec(**over) -> CampaignSpec:
    base = dict(name="cast_timing", channels=(21, 22, 23, 24),
                pcb_name="SoftAE_EIS_4Stripe", parameter_space=SPACE,
                vol_params=("vol_p0", "vol_p1"), pump_ids=(0, 1),
                time_scale=0.0, budget=1, seed=7, two_phase=True)
    base.update(over)
    return CampaignSpec(**base)


def _step(wf, prefix: str, ch: int = 21):
    return next(s for s in wf.resolve_steps() if s.name == f"{prefix}_ch{ch}")


def _settings_workflow(settings: DepositionSettings, catalog, recipe="two_phase"):
    return build_deposition_workflow(get_deposition_recipe(recipe), CHANNELS,
                                     FORMULATION, settings=settings, catalog=catalog)


# ── C1: the driver ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(DRIVER_CASES))
async def test_precondition_flush_scale_one_dwell_list_matches_head(connected, case):
    """The down path: scale 1.0 and wick 5.0, stated or defaulted, is fe1f700."""
    lh = connected.get("liquid_handler")
    assert await _dwells(lh, **DRIVER_CASES[case]) == HEAD_DWELLS[case]
    assert await _dwells(lh, **DRIVER_CASES[case], preload_wait_scale=1.0,
                         wick_dwell_s=5.0) == HEAD_DWELLS[case]


@pytest.mark.asyncio
async def test_precondition_flush_scale_two_post_preload_wait_doubles(connected):
    """Only the post-preload wait scales; plug dwells keep their values."""
    lh = connected.get("liquid_handler")
    dwells = await _dwells(lh, **DRIVER_CASES["plug"], preload_wait_scale=2.0,
                           wick_dwell_s=10.0)
    assert dwells == [10.0, 20.0, 20.0, 80.0, 216.0, 10.0]


@pytest.mark.asyncio
async def test_precondition_flush_worst_preload_at_scale_two_under_step_timeout(
        connected, catalog):
    """Largest plausible preload stays under the catalog's step timeout.

    Worst case: a full 4-stripe well (its geometric capacity) x flush_factor 3.0
    (the campaign default; the shipped ``[dropcast]`` is 2.0) at 150 uL/min total
    (the catalog's own rate_list, the lowest flush rate any shipped surface sets),
    scale 2.0 and a 10 s wick at both visits. Stage motion is not modelled.
    """
    capacity = well_capacity_uL(resolve_pcb("SoftAE_EIS_4Stripe")[1])
    lh = connected.get("liquid_handler")
    dwells = await _dwells(lh, ids=[0, 1], rate_list=[75.0, 75.0],
                           vol_list=[capacity / 2, capacity / 2], flush_factor=3.0,
                           plug_ids=[], preload_wait_scale=2.0, wick_dwell_s=10.0)
    timeout = float(catalog.get("precondition_flush").timeout_s)
    assert sum(dwells) == pytest.approx(
        2.0 * (60.0 + capacity * 3.0 / 150.0 * 120.0) + 20.0)
    assert sum(dwells) < timeout


# ── C2: config and the settings contract ─────────────────────────────────────

def test_dropcast_config_missing_timing_keys_defaults_to_driver_values(tmp_path):
    saved = (loader._config, loader._config_path, loader._config_hash, loader._last_good)
    toml = tmp_path / "softae_config.toml"
    toml.write_text("[dropcast]\nflush_factor = 2.0\n", encoding="utf-8")
    try:
        loader.load(path=toml, reload=True)
        dc = loader.dropcast_config()
    finally:
        loader._config, loader._config_path, loader._config_hash, loader._last_good = saved
    assert (dc["preload_wait_scale"], dc["precondition_wick_dwell_s"]) == (1.0, 5.0)


def test_deposition_settings_from_config_reads_both_timings(dropcast):
    dropcast(2.5, 7.0)
    s = DepositionSettings.from_config(PCB)
    assert (s.preload_wait_scale, s.precondition_wick_dwell_s) == (2.5, 7.0)


# ── C3: the campaign spec ────────────────────────────────────────────────────

def test_campaign_precondition_timing_unset_takes_config_set_overrides(dropcast):
    assert _spec().precondition_timing() == {
        "preload_wait_scale": 2.0, "preload_wait_scale_source": "config",
        "precondition_wick_dwell_s": 10.0,
        "precondition_wick_dwell_s_source": "config"}
    assert _spec(preload_wait_scale=3.0).precondition_timing() == {
        "preload_wait_scale": 3.0, "preload_wait_scale_source": "campaign",
        "precondition_wick_dwell_s": 10.0,
        "precondition_wick_dwell_s_source": "config"}


def test_spec_from_dict_without_timing_fields_loads_none():
    spec = spec_from_dict({"name": "c", "parameter_space": SPACE})
    assert spec.preload_wait_scale is None
    assert spec.precondition_wick_dwell_s is None
    assert "preload_wait_scale" not in spec_to_dict(spec)


def test_spec_with_timing_fields_round_trips():
    spec = _spec(preload_wait_scale=2.5, precondition_wick_dwell_s=12.0)
    written = spec_to_dict(spec)
    assert (written["preload_wait_scale"], written["precondition_wick_dwell_s"]) == (2.5, 12.0)
    again = spec_from_dict(written)
    assert (again.preload_wait_scale, again.precondition_wick_dwell_s) == (2.5, 12.0)
    assert spec_toml_completeness(spec).complete


def test_campaign_spec_fingerprint_timing_fields_absent():
    """Rates and timings are re-tunable between sessions: not identity."""
    base = campaign_spec_fingerprint(_spec())
    assert campaign_spec_fingerprint(
        _spec(preload_wait_scale=2.0, precondition_wick_dwell_s=10.0)) == base
    assert campaign_spec_fingerprint(
        _spec(preload_wait_scale=4.0, precondition_wick_dwell_s=1.0)) == base


# ── C4/C5: the compiler ──────────────────────────────────────────────────────

def test_build_deposition_workflow_precondition_carries_config_timing_cast_unchanged(
        dropcast, catalog):
    wf = _settings_workflow(DepositionSettings.from_config(PCB, pump_ids=[0, 1]), catalog)
    default = _settings_workflow(
        DepositionSettings.from_config(PCB, pump_ids=[0, 1], preload_wait_scale=1.0,
                                       precondition_wick_dwell_s=5.0), catalog)
    for ch in CHANNELS:
        pre = _step(wf, "precondition", ch)
        assert (pre.params["preload_wait_scale"], pre.params["wick_dwell_s"]) == (2.0, 10.0)
        # In-well time and the cast's own wick: untouched by either value.
        assert _step(wf, "deposit", ch).params == _step(default, "deposit", ch).params
        assert "preload_wait_scale" not in _step(wf, "deposit", ch).params


def test_build_trial_workflow_campaign_override_reaches_precondition_only(
        dropcast, catalog):
    plain = build_trial_workflow(_spec(), PARAMS, catalog=catalog)
    over = build_trial_workflow(
        _spec(preload_wait_scale=3.0, precondition_wick_dwell_s=12.0), PARAMS,
        catalog=catalog)
    assert _step(plain, "precondition").params["preload_wait_scale"] == 2.0
    assert _step(plain, "precondition").params["wick_dwell_s"] == 10.0
    pre = _step(over, "precondition")
    assert (pre.params["preload_wait_scale"], pre.params["wick_dwell_s"]) == (3.0, 12.0)
    assert _step(over, "deposit").params == _step(plain, "deposit").params


def test_build_deposition_workflow_single_drop_carries_no_precondition_timing(
        dropcast, catalog):
    wf = _settings_workflow(DepositionSettings.from_config(PCB, pump_ids=[0, 1]),
                            catalog, recipe="single_drop")
    assert not any("preload_wait_scale" in s.params for s in wf.resolve_steps())


def _ht_two_phase_workflow(**dropcast_over):
    """The HT tab's two-phase workflow, one row cast, ``[dropcast]`` overridden."""
    from unittest.mock import patch

    from softae.gui.tabs import tab_experiment
    from softae.gui.tabs.tab_experiment import ExperimentBuilderTab

    widget = ExperimentBuilderTab(create_mock_manager(config={}))
    try:
        widget._combo_deposit_recipe.setCurrentIndex(
            widget._combo_deposit_recipe.findData("two_phase"))
        widget._on_deselect_all()
        widget._form_table.cellWidget(0, 0).setChecked(True)
        for col, v in ((2, "10"), (3, "30"), (4, "0")):
            widget._form_table.setItem(0, col, QTableWidgetItem(v))
        real = tab_experiment.dropcast_config
        with patch.object(tab_experiment, "piezo_config", return_value={
                "enabled": False, "liquid_events": {"enabled": False}}), \
             patch.object(tab_experiment, "dropcast_config",
                          return_value={**real(), **dropcast_over}):
            return widget._generate_workflow()
    finally:
        widget.close()


def test_ht_tab_two_phase_precondition_carries_dropcast_timing(qapp):
    wf = _ht_two_phase_workflow(preload_wait_scale=2.5, precondition_wick_dwell_s=7.0)
    pre = next(s for s in wf.setup if s.name.startswith("precondition_ch"))
    assert (pre.params["preload_wait_scale"], pre.params["wick_dwell_s"]) == (2.5, 7.0)


@pytest.mark.parametrize("key,bad", [
    ("preload_wait_scale", "two"),
    ("preload_wait_scale", True),
    ("precondition_wick_dwell_s", "10 s"),
    ("precondition_wick_dwell_s", False),
], ids=repr)
def test_ht_tab_bad_dropcast_timing_refused_naming_key_and_value(qapp, key, bad):
    """Not a bare ``float()`` failure, and a TOML bool is not coerced to 1.0/0.0."""
    with pytest.raises(ValueError) as exc:
        _ht_two_phase_workflow(**{key: bad})
    assert f"[dropcast] {key}" in str(exc.value) and repr(bad) in str(exc.value)


# ── C7: the launch record ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_autonomous_campaign_two_phase_records_timing_once_with_source(
        connected, tmp_path: Path, dropcast):
    events: list[dict] = []
    store = DataStore(tmp_path / "proj")
    try:
        await run_autonomous_campaign(
            _spec(optimizer="grid", preload_wait_scale=3.0), manager=connected,
            data_store=store, on_event=events.append)
    finally:
        store.close()
    timing = [e for e in events if e["type"] == "precondition_timing"]
    assert timing == [{
        "type": "precondition_timing",
        "preload_wait_scale": 3.0, "preload_wait_scale_source": "campaign",
        "precondition_wick_dwell_s": 10.0,
        "precondition_wick_dwell_s_source": "config"}]


@pytest.mark.asyncio
async def test_run_autonomous_campaign_single_drop_records_no_timing(
        connected, tmp_path: Path, dropcast):
    events: list[dict] = []
    store = DataStore(tmp_path / "proj")
    try:
        await run_autonomous_campaign(
            _spec(optimizer="grid", two_phase=False), manager=connected,
            data_store=store, on_event=events.append)
    finally:
        store.close()
    assert events, "the campaign emitted nothing at all"
    assert not [e for e in events if e["type"] == "precondition_timing"]


# ── R1: one validation at every entry ────────────────────────────────────────

BAD_TIMINGS = [-1.0, math.nan, math.inf, True, "2.0", None]


@pytest.mark.parametrize("bad", BAD_TIMINGS, ids=repr)
def test_check_precondition_timing_bad_value_refused_naming_key_and_value(bad):
    with pytest.raises(ValueError) as exc:
        check_precondition_timing("preload_wait_scale", bad)
    assert "preload_wait_scale" in str(exc.value) and repr(bad) in str(exc.value)


def test_check_precondition_timing_zero_and_int_accepted_as_float():
    assert check_precondition_timing("k", 0) == 0.0
    assert check_precondition_timing("k", 2) == 2.0


def test_deposition_settings_direct_negative_wick_refused():
    with pytest.raises(ValueError, match=r"precondition_wick_dwell_s .*-3\.0"):
        DepositionSettings(precondition_wick_dwell_s=-3.0)


def test_deposition_settings_from_config_infinite_scale_refused(dropcast):
    dropcast(math.inf, 10.0)
    with pytest.raises(ValueError, match=r"\[dropcast\] preload_wait_scale .*inf"):
        DepositionSettings.from_config(PCB)


def test_spec_from_dict_negative_wick_refused_naming_field():
    with pytest.raises(SpecLoadError, match=r"CampaignSpec\.precondition_wick_dwell_s .*-5"):
        spec_from_dict({"name": "c", "parameter_space": SPACE,
                        "precondition_wick_dwell_s": -5})


def test_spec_bool_scale_refused():
    with pytest.raises(ValueError, match=r"CampaignSpec\.preload_wait_scale .*True"):
        _spec(preload_wait_scale=True)


def test_campaign_precondition_timing_nan_config_refused(dropcast):
    dropcast(2.0, math.nan)
    with pytest.raises(ValueError, match=r"\[dropcast\] precondition_wick_dwell_s .*nan"):
        _spec().precondition_timing()


# ── R2: the step timeout, judged at compile ──────────────────────────────────

def _timeout_catalog(timeout_s: float | None) -> TaskCatalog:
    cat = TaskCatalog()
    for name in ("startup_flush_full", "single_drop_simul", "final_flush"):
        cat.add(Task(name=name, instrument="liquid_handler", method=name, params={}))
    cat.add(Task(name="precondition_flush", instrument="liquid_handler",
                 method="precondition_flush", params={"plug_ids": []},
                 timeout_s=timeout_s))
    return cat


def _timed_settings(**over) -> DepositionSettings:
    # 40 uL x flush 3 at 500 uL/min: 2 x (60 + 28.8) + 2 x 10 = 197.6 s.
    base = dict(pump_ids=(0, 1), flush_rate=500.0, flush_factor=3.0,
                preload_wait_scale=2.0, precondition_wick_dwell_s=10.0, pcb=PCB,
                origin_xy=(43.5, 50.0))
    base.update(over)
    return DepositionSettings(**base)


def test_build_deposition_workflow_precondition_dwell_over_timeout_refused():
    with pytest.raises(PlanCompileError) as exc:
        _settings_workflow(_timed_settings(), _timeout_catalog(150.0))
    msg = str(exc.value)
    assert "precondition_ch21" in msg and "198 s" in msg and "150 s" in msg


def test_build_deposition_workflow_precondition_dwell_under_timeout_builds():
    wf = _settings_workflow(_timed_settings(), _timeout_catalog(300.0))
    assert precondition_dwell_s(_step(wf, "precondition").params) == pytest.approx(197.6)


def test_build_deposition_workflow_no_timeout_or_zero_time_scale_not_refused():
    _settings_workflow(_timed_settings(), _timeout_catalog(None))
    _settings_workflow(_timed_settings(time_scale=0.0), _timeout_catalog(1.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("case", sorted(DRIVER_CASES))
@pytest.mark.parametrize("scale,wick", [(1.0, 5.0), (2.0, 10.0)])
async def test_precondition_dwell_s_matches_driver_sleep(connected, case, scale, wick):
    """The compiler's figure is what the driver actually sleeps."""
    params = {**DRIVER_CASES[case], "preload_wait_scale": scale, "wick_dwell_s": wick}
    slept = sum(await _dwells(connected.get("liquid_handler"), **params))
    assert precondition_dwell_s(params) == pytest.approx(slept)


@pytest.mark.asyncio
async def test_preload_wait_s_replaced_driver_compiler_and_estimate_all_follow(
        connected, monkeypatch):
    """One definition of the post-preload wait: replace it, and all three move.

    A restated copy in the driver, the compiler's dwell or the Final Check
    estimate would keep the old figure and fail here.
    """
    from softae.core.preflight import estimate_step_duration
    from softae.drivers import async_liquid_handler as alh
    from softae.workflows.workflow_model import WorkflowStep

    params = {**DRIVER_CASES["no_plug"], "preload_wait_scale": 1.0, "wick_dwell_s": 5.0}
    monkeypatch.setattr(alh, "preload_wait_s", lambda *a: 1234.0)
    assert await _dwells(connected.get("liquid_handler"), **params) == [5.0, 1234.0, 5.0]
    assert precondition_dwell_s(params) == pytest.approx(1244.0)
    # No plug_vol / plug_rate on the step, so the estimate's separate plug term is 0.
    step = WorkflowStep(name="pre", instrument="liquid_handler", method="precondition_flush",
                        params={k: v for k, v in params.items()
                                if k not in ("plug_vol", "plug_rate")})
    assert estimate_step_duration(step) == pytest.approx(1244.0)


def test_preload_wait_s_scale_one_is_sixty_plus_twice_pump_time():
    # 60 uL at 150 uL/min pumps for 24 s: 60 + 2 x 24.
    assert preload_wait_s(60.0, 150.0) == pytest.approx(108.0)
    assert preload_wait_s(60.0, 150.0, 2.0) == pytest.approx(216.0)


# ── R3: pinned once at launch ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_autonomous_campaign_config_reload_mid_run_later_trials_keep_launch_timing(
        connected, tmp_path: Path, dropcast, monkeypatch):
    seen: list[tuple[float, float]] = []
    real_build = aw.build_deposition_workflow

    def spy(*args, settings, **kwargs):
        seen.append((settings.preload_wait_scale, settings.precondition_wick_dwell_s))
        dropcast(3.0, 12.0)          # the config "reloads" after the first build
        return real_build(*args, settings=settings, **kwargs)

    monkeypatch.setattr(aw, "build_deposition_workflow", spy)
    store = DataStore(tmp_path / "proj")
    try:
        await run_autonomous_campaign(_spec(optimizer="grid", budget=3),
                                      manager=connected, data_store=store)
    finally:
        store.close()
    assert len(seen) >= 2
    assert set(seen) == {(2.0, 10.0)}


def test_pin_precondition_timing_absent_from_file_and_fingerprint(dropcast):
    spec = _spec()
    before = (campaign_spec_fingerprint(spec), spec_to_dict(spec))
    assert spec.pin_precondition_timing()["preload_wait_scale"] == 2.0
    dropcast(3.0, 12.0)
    assert spec.precondition_timing()["preload_wait_scale"] == 2.0   # pinned
    assert (campaign_spec_fingerprint(spec), spec_to_dict(spec)) == before
    assert spec.pin_precondition_timing()["preload_wait_scale"] == 3.0   # re-pin
