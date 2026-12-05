"""Tests for the legacy-derived drop-cast sweep loop (dropcast.py)."""

from __future__ import annotations

import pytest

from softae.config.loader import pico_for_channel
from softae.core.channel_spec import ChannelSpecError
from softae.core.dropcast import (
    DropcastFormulation,
    DropcastPreflightError,
    build_dropcast_from_params,
    build_dropcast_sweep_workflow,
    parse_int_spec,
    preflight_dropcast,
    run_dropcast_sweep,
)
from softae.drivers.mock_factory import create_mock_manager

WELLS = (21, 22, 23, 24)
PCB = "SoftAE_EIS_4Stripe"


def _formulation(**over) -> DropcastFormulation:
    base = dict(ids=(0, 1, 2), vols=(0.1, 0.1, 0.1), disp_rate=1000.0, time_scale=0.0)
    base.update(over)
    return DropcastFormulation(**base)


# ── Formulation validation ───────────────────────────────────────────────────

def test_ids_vols_mismatch_rejected():
    with pytest.raises(ValueError):
        DropcastFormulation(ids=(0, 1), vols=(0.1,))


def test_deadvols_default_to_zeros():
    f = _formulation()
    assert f.deadvols == (0.0, 0.0, 0.0)


# ── Workflow shape ───────────────────────────────────────────────────────────

def test_sweep_has_prime_then_one_cast_per_well_then_flush():
    wf = build_dropcast_sweep_workflow(WELLS, _formulation(), pcb_name=PCB)
    names = [s.name for s in wf.setup]
    assert names[0] == "startup_flush"
    assert [n for n in names if n.startswith("dropcast_ch")] == [
        f"dropcast_ch{ch}" for ch in WELLS
    ]
    assert wf.teardown[0].name == "final_flush"


def test_wells_21_to_24_are_one_row_stripe():
    # On the 8x4 board, channels 21-24 share a row: same Y, X steps by spacing.
    wf = build_dropcast_sweep_workflow(WELLS, _formulation(), pcb_name=PCB)
    casts = [s for s in wf.setup if s.name.startswith("dropcast_ch")]
    ys = {c.params["y"] for c in casts}
    xs = [c.params["x"] for c in casts]
    assert len(ys) == 1  # all same row
    assert xs == sorted(xs, reverse=True)  # X decreases across the row


def test_no_eis_by_default_and_eis_routes_to_pico2_when_enabled():
    wf_no = build_dropcast_sweep_workflow(WELLS, _formulation(), pcb_name=PCB)
    assert not any(s.name.startswith("measure_eis") for s in wf_no.setup)

    wf_eis = build_dropcast_sweep_workflow(
        WELLS, _formulation(), pcb_name=PCB, measure_eis=True
    )
    for ch in WELLS:
        m = next(s for s in wf_eis.setup if s.name == f"measure_eis_ch{ch}")
        assert m.instrument == pico_for_channel(ch)  # 21-24 -> pico2


# ── Wells / pumps text (the Process Studio recipe parameters) ────────────────

@pytest.mark.parametrize("spec, expected", [
    ("21-24", (21, 22, 23, 24)),
    ("21,22,23", (21, 22, 23)),
    (" 24 , 21-22 ", (24, 21, 22)),          # entry order is cast order
    ("0,1,2", (0, 1, 2)),                    # pump indices are zero-based
    ([21, 22], (21, 22)),
    ((0, 2), (0, 2)),
])
def test_parse_int_spec_valid_input_unchanged(spec, expected):
    assert parse_int_spec(spec) == expected


@pytest.mark.parametrize("spec, reason", [
    ("24-21", "reversed"),
    ("21,24-22", "reversed"),
    ("21,x", "invalid"),
    ("-1", "out of range"),
])
def test_parse_int_spec_malformed_refused(spec, reason):
    with pytest.raises(ChannelSpecError, match=reason):
        parse_int_spec(spec)


@pytest.mark.parametrize("spec, repeated", [
    ("0,0,1", "0"),
    ("21,21", "21"),
    ("21,21-22", "21"),
    ("1-3,3-5", "3"),                        # overlapping ranges are a repeat
    ([0, 0], "0"),
])
def test_parse_int_spec_repeated_value_refused(spec, repeated):
    # Neither collapsed (silently casts less) nor passed through (casts twice).
    with pytest.raises(ChannelSpecError, match=rf"repeated {repeated}\b"):
        parse_int_spec(spec)


@pytest.mark.parametrize("spec", [[1.5], (0, 2.5), [True]])
def test_parse_int_spec_non_integer_list_entry_refused(spec):
    # int() would have truncated 1.5 to 1 and read True as pump 1.
    with pytest.raises(ChannelSpecError, match="non-integer"):
        parse_int_spec(spec)


@pytest.mark.parametrize("params, field, reason", [
    ({"wells": "1,24-21"}, "wells", "reversed"),
    ({"wells": "21,x"}, "wells", "invalid"),
    ({"wells": "0"}, "wells", "out of range"),
    ({"wells": "33"}, "wells", "out of range"),
    ({"pumps": "2-0"}, "pumps", "reversed"),
    ({"pumps": "0,one"}, "pumps", "invalid"),
    ({"pumps": ""}, "pumps", "no channels"),
])
def test_build_dropcast_from_params_bad_spec_refused_naming_field(params, field, reason):
    with pytest.raises(ChannelSpecError, match=reason) as exc:
        build_dropcast_from_params(pcb_name=PCB, time_scale=0.0, **params)
    assert str(exc.value).startswith(f"{field} ")


def test_build_dropcast_from_params_pump_zero_and_cast_order_kept():
    wf = build_dropcast_from_params(wells="24,21-22", pumps="0,2", pcb_name=PCB,
                                    time_scale=0.0)
    casts = [s for s in wf.setup if s.name.startswith("dropcast_ch")]
    assert [c.name for c in casts] == ["dropcast_ch24", "dropcast_ch21", "dropcast_ch22"]
    assert casts[0].params["ids"] == [0, 2]


@pytest.mark.parametrize("params, field, text, repeated", [
    ({"wells": "21,21-22"}, "wells", "21,21-22", "21"),
    ({"wells": "21-23,23-24"}, "wells", "21-23,23-24", "23"),
    ({"pumps": "0,0,1"}, "pumps", "0,0,1", "0"),
])
def test_build_dropcast_from_params_repeated_entry_refused_naming_field(
        params, field, text, repeated):
    # A repeated well or pump changes what is dispensed whichever way it is read,
    # so the recipe is refused rather than collapsed to one entry.
    with pytest.raises(ChannelSpecError, match=rf"repeated {repeated}\b") as exc:
        build_dropcast_from_params(pcb_name=PCB, time_scale=0.0, **params)
    assert str(exc.value).startswith(f"{field} {text!r}: ")


def test_three_pump_vols_carried_through():
    wf = build_dropcast_sweep_workflow(WELLS, _formulation(), pcb_name=PCB)
    cast = next(s for s in wf.setup if s.name == "dropcast_ch21")
    assert cast.params["ids"] == [0, 1, 2]
    assert cast.params["vols"] == [0.1, 0.1, 0.1]


# ── End-to-end drive ─────────────────────────────────────────────────────────

@pytest.fixture
async def connected():
    mgr = create_mock_manager(config={})
    await mgr.connect_all()
    yield mgr
    await mgr.disconnect_all()


@pytest.mark.asyncio
async def test_run_dropcast_sweep_drives_all_wells(connected):
    events: list[dict] = []
    result = await run_dropcast_sweep(
        WELLS, _formulation(), manager=connected, pcb_name=PCB, on_event=events.append,
    )
    # prime + one cast per well executed.
    assert result.steps_run == 1 + len(WELLS)
    assert result.channels == WELLS
    # All three pumps actually dispensed (no literal '$var' leaked to hardware).
    for pid in (0, 1, 2):
        assert connected.get("syringe")._dispensed.get(pid, 0.0) > 0
    # Event stream announced the sweep and every step.
    assert any(e["type"] == "sweep_started" for e in events)
    assert sum(e["type"] == "step_start" for e in events) == 1 + len(WELLS)
    assert any(e["type"] == "sweep_finished" for e in events)


@pytest.mark.asyncio
async def test_electrode_positions_reported(connected):
    result = await run_dropcast_sweep(
        WELLS, _formulation(), manager=connected, pcb_name=PCB,
    )
    assert set(result.electrode_xy) == set(WELLS)
    # Well 21 sits at the dep1 origin X (row 5, col 0 of the 8x4 grid).
    assert result.electrode_xy[21][0] == pytest.approx(43.5, abs=0.01)


# ── Preflight safety gate ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_preflight_passes_for_valid_sweep(connected):
    rep = preflight_dropcast(
        WELLS, _formulation(vols=(5.0, 5.0, 5.0)), manager=connected, pcb_name=PCB,
    )
    assert rep.ok
    assert not rep.errors


@pytest.mark.asyncio
async def test_preflight_flags_subresolution_stroke(connected):
    # 0.05 µL is below the reliable per-syringe threshold even for one syringe.
    rep = preflight_dropcast(
        (21,), _formulation(ids=(0,), vols=(0.05,)), manager=connected, pcb_name=PCB,
    )
    assert rep.ok  # a warning, not a blocking error
    assert any("reliable-dispense threshold" in w for w in rep.warnings)


@pytest.mark.asyncio
async def test_preflight_blocks_bad_rate(connected):
    rep = preflight_dropcast(
        WELLS, _formulation(disp_rate=5000.0), manager=connected, pcb_name=PCB,
    )
    assert not rep.ok
    assert any("disp_rate" in e for e in rep.errors)


@pytest.mark.asyncio
async def test_preflight_blocks_out_of_range_channel(connected):
    rep = preflight_dropcast(
        (999,), _formulation(), manager=connected, pcb_name=PCB,
    )
    assert not rep.ok
    assert any("outside" in e and "grid" in e for e in rep.errors)


@pytest.mark.asyncio
async def test_dry_run_executes_no_motion(connected):
    before = dict(connected.get("syringe")._dispensed)
    result = await run_dropcast_sweep(
        WELLS, _formulation(), manager=connected, pcb_name=PCB, dry_run=True,
    )
    assert result.executed is False
    assert result.steps_run == 0
    # No dispense happened.
    assert dict(connected.get("syringe")._dispensed) == before


@pytest.mark.asyncio
async def test_failing_preflight_blocks_execution(connected):
    with pytest.raises(DropcastPreflightError):
        await run_dropcast_sweep(
            WELLS, _formulation(disp_rate=5000.0), manager=connected, pcb_name=PCB,
        )


@pytest.mark.asyncio
async def test_confirm_fn_veto_aborts(connected):
    before = dict(connected.get("syringe")._dispensed)
    result = await run_dropcast_sweep(
        WELLS, _formulation(), manager=connected, pcb_name=PCB,
        confirm_fn=lambda report: False,
    )
    assert result.executed is False
    assert dict(connected.get("syringe")._dispensed) == before
