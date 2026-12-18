"""The hand-cast sheet: loading, validation, and the twin's reading of each well.

Spec: ``docs/SubAgent docs/handcast_adopt_spec.md`` §4 (rulings 2026-12-14).
Chemistry comes from :mod:`tests.support.handcast_fixtures`, never ``data/``.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from softae.core.campaign_spec_io import SpecLoadError, load_campaign_spec
from softae.core.handcast_sheet import (
    PLACEHOLDER,
    SheetLoadError,
    load_sheet,
    resolve_wells,
    validate_sheet,
)
from tests.support.handcast_fixtures import (
    OPERATOR_WELLS,
    handcast_chemistry,
    sheet_text,
    use_handcast_chemistry,
    write_sheet,
)

NOW = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)

#: Spec §1's predicted column (um), from the system's own chemistry at 1500 + ~80 uL.
SPEC_TABLE_UM = {80: 79.93, 120: 119.90, 160: 159.86, 240: 239.79}


@pytest.fixture
def chemistry(tmp_path, monkeypatch):
    return use_handcast_chemistry(monkeypatch, tmp_path / "chem")


def _sheet(tmp_path, **kw):
    return load_sheet(write_sheet(tmp_path / "s.toml", sheet_text(**kw)))


def _resolve(sheet, chemistry):
    chem, sols = chemistry
    return resolve_wells(sheet, chem=chem, sols=sols, pcb_name=sheet.spec.pcb_name)


def test_sheet_operator_example_sixteen_wells_resolved(tmp_path, chemistry):
    # The spec's table was computed at LiCl 80 uL (EO:Li 18.26); this checks it there.
    sheet = _sheet(tmp_path, wells=OPERATOR_WELLS, licl_uL=80.0)
    res = _resolve(sheet, chemistry)
    by_ch = {w.electrode: w for w in res.wells}
    assert len(res.wells) == 16
    for w in res.wells:
        want = 160.09 if w.solution == "A" else SPEC_TABLE_UM[int(w.target_um)]
        assert w.predicted_um == pytest.approx(want, abs=0.01), w.electrode
    assert by_ch[17].params["ratio_Ethylene_oxide_Lithium_chloride"] == pytest.approx(18.26)
    assert by_ch[20].params["driedfrac_Acrylic_acid"] == pytest.approx(0.994, abs=1e-3)
    assert by_ch[20].params["ratio_Acrylic_acid_Lithium_chloride"] == pytest.approx(61.19)
    assert sheet.reference_channels == {20, 29}


def test_sheet_paa_well_eo_ratio_null_not_zero(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path), chemistry)
    paa = next(w for w in res.wells if w.solution == "A")
    peo = next(w for w in res.wells if w.solution == "P")
    assert paa.params["ratio_Ethylene_oxide_Lithium_chloride"] is None
    assert peo.params["ratio_Acrylic_acid_Lithium_chloride"] is None
    assert peo.params["driedfrac_Acrylic_acid"] == 0.0


def test_sheet_file_refused_by_campaign_loader(tmp_path, chemistry):
    path = write_sheet(tmp_path / "s.toml", sheet_text())
    with pytest.raises(SpecLoadError, match="unknown field"):
        load_campaign_spec(path)


def test_sheet_unparseable_raises_load_error(tmp_path):
    path = write_sheet(tmp_path / "s.toml", "[handcast\nboard_id = 3")
    with pytest.raises(SheetLoadError):
        load_sheet(path)


def test_sheet_placeholders_refused_naming_each_key(tmp_path, chemistry):
    sheet = _sheet(tmp_path, hold_end=f"{PLACEHOLDER}: when", cast_end=f"{PLACEHOLDER}")
    refusals = validate_sheet(sheet, now=NOW)
    assert len(refusals) == 1
    assert "[handcast.anneal] hold_ended_at" in refusals[0]
    assert "[handcast] cast_ended_at" in refusals[0]


def test_sheet_unknown_stock_refused(tmp_path, chemistry):
    text = sheet_text().replace('"LiCl 1M" = 81.4', '"LiCl 7M" = 81.4')
    sheet = load_sheet(write_sheet(tmp_path / "s.toml", text))
    assert any("'LiCl 7M' is not in the solutions catalog" in r
               for r in _resolve(sheet, chemistry).refusals)


@pytest.mark.parametrize("wells,needle", [
    ([(1, "P", 33.2, 80), (1, "P", 66.4, 160)], "duplicate electrode"),
    ([(1, "P", 200.0, 480)], "over the well's permitted fill"),
    ([(1, "P", 33.2, 120)], "is beyond 2 %"),
])
def test_sheet_bad_well_refused(tmp_path, chemistry, wells, needle):
    sheet = _sheet(tmp_path, wells=wells)
    refusals = validate_sheet(sheet, now=NOW) + list(_resolve(sheet, chemistry).refusals)
    assert any(needle in r for r in refusals), refusals


def test_sheet_expect_ratio_disagrees_refused(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path, licl_uL=40.0), chemistry)
    assert any("solution P" in r and "expected 18" in r for r in res.refusals), res.refusals


def test_sheet_cast_time_without_offset_refused(tmp_path, chemistry):
    refusals = validate_sheet(_sheet(tmp_path, cast_start="2026-12-13T14:05:00"), now=NOW)
    assert any("cast_started_at" in r and "no UTC offset" in r for r in refusals)


def test_sheet_reserved_thickness_key_refused(tmp_path, chemistry):
    # F5: the spec loader itself refuses the reserved key, so the sheet never loads.
    with pytest.raises(SpecLoadError, match="thickness_um"):
        _sheet(tmp_path, extra_param="thickness_um")


def test_sheet_param_keys_mismatch_spec_refused(tmp_path, chemistry):
    res = _resolve(_sheet(tmp_path, extra_param="conc_Water"), chemistry)
    assert any("conc_Water" in r and "cannot be derived" in r for r in res.refusals)


@pytest.mark.parametrize("kw,needle", [
    ({"hold_start": "2026-12-13T20:10:00"}, "hold_started_at"),
    ({"hold_end": "2026-12-13T20:00:00Z"}, "after hold_ended_at"),
    ({"hold_end": "at-launch"}, "ruling Q15"),
    ({"hold_end": "2026-12-15T15:00:00Z"}, "in the future"),
    ({"hold_start": "2026-12-13T10:00:00Z"}, "before cast_started_at"),
])
def test_sheet_anneal_block_bad_time_refused(tmp_path, chemistry, kw, needle):
    refusals = validate_sheet(_sheet(tmp_path, **kw), now=NOW)
    assert any(needle in r for r in refusals), refusals


def test_sheet_anneal_setpoint_beyond_limits_refused(tmp_path, chemistry):
    from softae.core.anneal_override import SetpointLimits

    text = sheet_text().replace("setpoint_C = 95.0", "setpoint_C = 250.0")
    sheet = load_sheet(write_sheet(tmp_path / "s.toml", text))
    refusals = validate_sheet(sheet, now=NOW,
                              setpoint_limits=SetpointLimits(5.0, 200.0, "test"))
    assert any("setpoint_C 250.0" in r for r in refusals), refusals


def test_sheet_complete_example_no_refusals(tmp_path, chemistry):
    sheet = _sheet(tmp_path, wells=OPERATOR_WELLS)
    assert validate_sheet(sheet, now=NOW) == []
    assert _resolve(sheet, chemistry).refusals == ()


def test_handcast_chemistry_holds_the_three_stocks(tmp_path):
    _chem, sols = handcast_chemistry(tmp_path)
    assert len(sols.list_names()) == 3


# ── [handcast.reread] (reread_joint_read_spec §3.2, lane R2) ─────────────────

READ1 = "20261216T150556Z_batch1hand_peo-licl_NextBoard_2026-12_adopt"
ALTERED_8 = """
[[handcast.reread.altered]]
electrode = 8
at = "2026-12-14T12:00:00-05:00"
note = "strip removed between RE and WE; not poolable"
evidence_measurement_ids = [5094, 5095]
"""


def reread_block(*, cadence: str = "spectate_every = 3", altered: str = ALTERED_8,
                 reads: str = f'["{READ1}"]', extra: str = "") -> str:
    return (f'[handcast.reread]\nreads = {reads}\nreason = "joint read (ruling 2026-12-17)"\n'
            f"{cadence}\n{extra}\n{altered}")


def _reread_sheet(tmp_path, block: str | None = None, *, cure: bool = True, **kw):
    """A cure sheet (or an anneal sheet, *cure* False) carrying *block* before its solutions."""
    text = sheet_text(anneal=not cure, **kw)
    head = '[handcast.cure]\ncampaign = "castonly"\n\n' if cure else ""
    block = reread_block() if block is None else block
    text = text.replace("[solutions.P]", f"{head}{block}\n[solutions.P]", 1)
    return load_sheet(write_sheet(tmp_path / "r.toml", text))


def test_sheet_reread_block_parsed_reads_altered_and_cadence(tmp_path, chemistry):
    sheet = _reread_sheet(tmp_path)
    r = sheet.reread
    assert r.reads == (READ1,) and r.reason == "joint read (ruling 2026-12-17)"
    assert r.spectate_every == 3
    assert r.altered_channels == (8,)
    assert validate_sheet(sheet, now=NOW) == []
    planned = r.to_reread()          # R1's request, as plan_adoption takes it
    assert planned.reads == (READ1,) and planned.reason == r.reason
    assert dict(planned.altered) == {8: {
        "at": "2026-12-14T12:00:00-05:00",
        "note": "strip removed between RE and WE; not poolable",
        "evidence_measurement_ids": [5094, 5095]}}


def test_sheet_reread_altered_time_unquoted_read_as_text(tmp_path, chemistry):
    block = reread_block(altered=ALTERED_8.replace('"2026-12-14T12:00:00-05:00"',
                                                   "2026-12-14T12:00:00-05:00"))
    sheet = _reread_sheet(tmp_path, block)
    assert sheet.reread.to_reread().altered[8]["at"] == "2026-12-14T12:00:00-05:00"


def test_sheet_reread_spectate_every_absent_defaults_zero(tmp_path, chemistry):
    """Spec §10 (ruling 2026-12-17): round 0 and the production read only, by default."""
    sheet = _reread_sheet(tmp_path, reread_block(cadence="", altered=""))
    assert sheet.spectate_every == 0 and sheet.reread.spectate_every is None
    assert sheet.reread.altered_channels == ()
    assert validate_sheet(sheet, now=NOW) == []


def test_sheet_reread_spectate_every_zero_accepted(tmp_path, chemistry):
    sheet = _reread_sheet(tmp_path, reread_block(cadence="spectate_every = 0"))
    assert sheet.reread.spectate_every == 0
    assert validate_sheet(sheet, now=NOW) == []


@pytest.mark.parametrize("value", ["-1", "true", "2.0", '"2"'],
                         ids=["negative", "bool", "float", "string"])
def test_sheet_reread_spectate_every_not_a_nonnegative_int_refused(tmp_path, chemistry,
                                                                    value):
    sheet = _reread_sheet(tmp_path, reread_block(cadence=f"spectate_every = {value}"))
    out = validate_sheet(sheet, now=NOW)
    assert any("[handcast.reread] spectate_every must be an integer >= 0" in r
               and r.endswith(f"got {sheet.reread.spectate_every!r}") for r in out), out


def test_sheet_without_reread_block_reread_none(tmp_path, chemistry):
    assert _sheet(tmp_path).reread is None


@pytest.mark.parametrize("where,text,key", [
    ("handcast", "[handcast.rereed]\nreads = []\n", "rereed"),
    ("handcast", "spectate_every = 2\n", "spectate_every"),
    ("handcast.reread", None, "spectate_evry"),
    ("handcast.reread.altered", None, "evidence"),
], ids=["misspelt_table", "stray_key", "reread_key", "altered_key"])
def test_sheet_unknown_handcast_key_refused(tmp_path, chemistry, where, text, key):
    """K5: a typo must not read as a plain 16-well read (SUBAGENT_RULES §3.1a)."""
    if where == "handcast.reread":
        text = reread_block(cadence="spectate_evry = 3")
    elif where == "handcast.reread.altered":
        text = reread_block(altered=ALTERED_8.replace("evidence_measurement_ids", "evidence"))
    raw = sheet_text(anneal=False)
    if key == "spectate_every":
        raw = raw.replace("target_tolerance_pct = 2.0", "target_tolerance_pct = 2.0\n" + text)
    else:
        raw = raw.replace("[solutions.P]", f'[handcast.cure]\ncampaign = "c"\n\n{text}\n'
                                           "[solutions.P]", 1)
    with pytest.raises(SheetLoadError, match=rf"\[{where}\].*'{key}'"):
        load_sheet(write_sheet(tmp_path / "k.toml", raw))


def test_sheet_reread_without_cure_refused(tmp_path, chemistry):
    out = validate_sheet(_reread_sheet(tmp_path, cure=False), now=NOW)
    assert any(r.startswith("[handcast.reread] needs [handcast.cure]") for r in out), out


@pytest.mark.parametrize("altered,needle", [
    (ALTERED_8.replace('at = "2026-12-14T12:00:00-05:00"\n', ""), "altered well 8: at"),
    (ALTERED_8.replace("note = \"strip removed between RE and WE; not poolable\"\n", ""),
     "altered well 8: note"),
    (ALTERED_8.replace("-05:00", ""), "no UTC offset"),
    (ALTERED_8 + ALTERED_8, "altered well 8: stated twice"),
    (ALTERED_8.replace("[5094, 5095]", '["5094"]'), "evidence_measurement_ids"),
], ids=["no_at", "no_note", "at_without_offset", "twice", "evidence_not_ids"])
def test_sheet_reread_altered_entry_bad_refused(tmp_path, chemistry, altered, needle):
    out = validate_sheet(_reread_sheet(tmp_path, reread_block(altered=altered)), now=NOW)
    assert any(needle in r for r in out), out


# ── [handcast.roles] (reread_joint_read_spec §11, lane R2) ───────────────────

ROLES = "[handcast.roles]\ngating = [2]\nspectated = [1, 3]\n"


def _roles_sheet(tmp_path, roles: str, *, reread: str | None = None, cure: bool = True):
    """A sheet carrying *roles* (and *reread*, when given) before its solutions."""
    text = sheet_text(anneal=not cure)
    head = '[handcast.cure]\ncampaign = "castonly"\n\n' if cure else ""
    block = f"{reread}\n{roles}" if reread else roles
    text = text.replace("[solutions.P]", f"{head}{block}\n[solutions.P]", 1)
    return load_sheet(write_sheet(tmp_path / "roles.toml", text))


def test_sheet_roles_block_parsed_without_reread(tmp_path, chemistry):
    """A plain read (no re-read, no cure) whose operator spectates fresh wells."""
    sheet = _roles_sheet(tmp_path, ROLES + "allow_no_gating = true\nspectate_every = 2\n",
                         cure=False)
    assert sheet.reread is None and sheet.cure_campaign is None
    assert sheet.roles.groups == {"gating": [2], "spectated": [1, 3]}
    assert sheet.roles.allow_no_gating is True and sheet.spectate_every == 2
    assert validate_sheet(sheet, now=NOW) == []


def test_sheet_roles_absent_none_and_cadence_default_zero(tmp_path, chemistry):
    sheet = _sheet(tmp_path)
    assert sheet.roles is None and sheet.spectate_every == 0
    bare = _roles_sheet(tmp_path, "[handcast.roles]\n")
    assert bare.roles.groups == {} and bare.roles.allow_no_gating is False


@pytest.mark.parametrize("line,needle", [
    ("gating = 2", "[handcast.roles] gating must be a list of electrode numbers, got 2"),
    ("gating = [true]", "[handcast.roles] gating must be a list of electrode numbers"),
    ("reference = [-1]", "[handcast.roles] reference must be a list of electrode numbers"),
    ("spectated = [1.5]", "[handcast.roles] spectated must be a list of electrode numbers"),
    ('spectated = ["3"]', "[handcast.roles] spectated must be a list of electrode numbers"),
    ('allow_no_gating = "yes"', "[handcast.roles] allow_no_gating must be true or false"),
    ("spectate_every = -1", "[handcast.roles] spectate_every must be an integer >= 0"),
], ids=["not_list", "bool", "negative", "float", "string", "opt_in_not_bool",
        "cadence_negative"])
def test_sheet_roles_bad_value_refused(tmp_path, chemistry, line, needle):
    out = validate_sheet(_roles_sheet(tmp_path, f"[handcast.roles]\n{line}\n"), now=NOW)
    assert any(needle in r for r in out), out


def test_sheet_roles_unknown_key_refused(tmp_path, chemistry):
    with pytest.raises(SheetLoadError, match=r"\[handcast.roles\].*'spectate'"):
        _roles_sheet(tmp_path, "[handcast.roles]\nspectate = [1]\n")


def test_sheet_spectate_every_in_both_sections_disagree_refused(tmp_path, chemistry):
    both = _roles_sheet(tmp_path, ROLES + "spectate_every = 2\n",
                        reread=reread_block(cadence="spectate_every = 3"))
    out = validate_sheet(both, now=NOW)
    assert ("spectate_every is given in both [handcast.reread] (3) and [handcast.roles] "
            "(2); state it once, or the same in both") in out, out
    agree = _roles_sheet(tmp_path, ROLES + "spectate_every = 3\n",
                         reread=reread_block(cadence="spectate_every = 3"))
    assert validate_sheet(agree, now=NOW) == [] and agree.spectate_every == 3


def test_sheet_spectate_every_from_reread_when_roles_silent(tmp_path, chemistry):
    """The batch-2 sheet's form: the cadence under [handcast.reread] (back-compat)."""
    sheet = _roles_sheet(tmp_path, ROLES, reread=reread_block(cadence="spectate_every = 3"))
    assert sheet.spectate_every == 3 and sheet.roles.spectate_every is None
