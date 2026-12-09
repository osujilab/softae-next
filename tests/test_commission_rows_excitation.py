"""One source for a read's excitation: the row loader, read by derive and marking alike.

``_load_role_spectra`` fills ``AcquiredSpectrum.excitation_V`` from the row's
``eis_params_json`` ``mv_ac``; the derive's step columns (and so the phase-floor report)
and the marking check both read that field, so the two blocks cannot assume different
excitations for the same row. Absent, malformed or non-positive: 10 mV (spec S1).

Every store is a temp store written through the real ``record_measurement``; the asset
is saved under *tmp_path* only.
"""

from __future__ import annotations

import math

import pytest

from softae.analysis.eis.reference_parallel import current_steps
from softae.tools.commission import EXIT_OK, build_parser
from softae.tools.commission_rows import _load_role_spectra
from softae.workflows.commissioning import excitation_from_params
from tests.test_commission_nominal_uncertainty import FIXTURE, _grid, _resistor, _Store

R_PART = 1e9          # few steps, so the marking line prints its step note


def _lossy_cap(C: float = 1e-10, loss_deg: float = 0.5):
    """A capacitor with a real loss angle: an ideal one leaves no phase rows."""
    w = 2.0 * math.pi * _grid()
    return 1.0 / (w * C * math.tan(math.radians(loss_deg)) + 1j * w * C)


@pytest.fixture()
def store(tmp_path):
    s = _Store(tmp_path / "proj")
    yield s
    s.close()


@pytest.fixture()
def saved(monkeypatch, tmp_path) -> list:
    import softae.tools.commission as commission
    from softae.analysis.eis.calibration import save_calibration

    out: list = []

    def _save(cal):
        out.append(cal)
        return save_calibration(cal, root=tmp_path / "cal")

    monkeypatch.setattr(commission, "save_calibration", _save)
    return out


@pytest.fixture()
def marking(monkeypatch) -> dict[int, dict]:
    from softae.tools import commission_marking

    events: dict[int, dict] = {}
    real = commission_marking.logger.info

    def _spy(event, **kw):
        if event == "commissioning_marking_check":
            events[kw["measurement_id"]] = kw
        return real(event, **kw)

    monkeypatch.setattr(commission_marking.logger, "info", _spy)
    return events


def _derive(project, capsys) -> str:
    args = build_parser().parse_args(["derive", "--fixture", FIXTURE,
                                      "--project", str(project)])
    assert args.func(args) == EXIT_OK, capsys.readouterr()
    return capsys.readouterr().out


def _asset_rows(cal, mid: int) -> list[tuple[str, float]]:
    acc = cal.phase_acc
    return [(kind, steps) for kind, src, steps in
            zip(acc.load_kind, acc.source_measurement_id, acc.current_steps) if src == mid]


def _report_steps(out: str, mid: int) -> list[str]:
    """The steps column of the floor report's rows block, for read *mid*."""
    return [line.split()[5] for line in out.splitlines()
            if line.startswith("  ") and line.rstrip().endswith(f"#{mid}")
            and line.split()[0] in ("resistive", "capacitive")]


def test_rows_excitation_25mV_steps_agree_in_marking_and_floor_report(
        store, saved, marking, capsys):
    r25 = store.add("reference_r", 3, _resistor(R_PART), nominal=R_PART,
                    params={"mv_ac": 25})
    r10 = store.add("reference_r", 4, _resistor(R_PART), nominal=R_PART)
    c25 = store.add("reference_cap", 5, _lossy_cap(), nominal=1e-10, params={"mv_ac": 25})
    c10 = store.add("reference_cap", 6, _lossy_cap(), nominal=1e-10)
    out = _derive(store.project, capsys)
    (cal,) = saved

    # Marking check: the 25 mV row is judged at 25 mV, the unrecorded one at 10 mV.
    assert marking[r25]["excitation_V"] == 0.025
    assert marking[r10]["excitation_V"] == 0.01
    assert "current steps at 25 mV)" in out
    # Derive's column (what the floor report prints) is taken at the same excitation …
    ((kind25, s25),) = _asset_rows(cal, r25)
    ((kind10, s10),) = _asset_rows(cal, r10)
    assert kind25 == kind10 == "resistive"
    assert s25 == pytest.approx(current_steps(R_PART, 0.025), rel=0.01)
    assert s10 == pytest.approx(current_steps(R_PART, 0.010), rel=0.01)
    # … and agrees with the marking check's own count for the same row.
    for mid in (r25, r10):
        assert marking[mid]["current_steps"] == pytest.approx(
            _asset_rows(cal, mid)[0][1], rel=0.01)
    # The report's rows block prints the asset's numbers.
    assert _report_steps(out, r25) == [format(s25, ".3g")]
    # Capacitor bins too: same part, 2.5x the steps at 25 mV, bin for bin.
    caps25 = [s for _k, s in _asset_rows(cal, c25)]
    caps10 = [s for _k, s in _asset_rows(cal, c10)]
    assert caps25 and len(caps25) == len(caps10)
    assert all(a == pytest.approx(2.5 * b, rel=1e-9) for a, b in zip(caps25, caps10))
    assert _report_steps(out, c25) == [format(s, ".3g") for s in caps25]


@pytest.mark.parametrize("params_json", [
    "not json", "[25]", '{"mv_ac": 0}', '{"mv_ac": -5}', '{"mv_ac": "x"}',
    '{"mv_ac": null}', "{}", "",
])
def test_rows_excitation_malformed_or_nonpositive_reads_unrecorded(store, params_json):
    bad = store.add("reference_r", 3, _resistor(R_PART), nominal=R_PART)
    good = store.add("reference_r", 4, _resistor(R_PART), nominal=R_PART,
                     params={"mv_ac": 25})
    # The store's single write boundary only writes well-formed JSON, so the
    # malformed shapes are put there directly — the loader must survive them anyway.
    store.store._conn.execute(
        "UPDATE measurements SET eis_params_json = ? WHERE measurement_id = ?",
        (params_json, bad))
    store.store._conn.commit()

    artifacts, _nominals, _modes = _load_role_spectra(store.store, FIXTURE)
    by_id = {a.measurement_id: a for a in artifacts["reference_r"]}
    assert by_id[bad].excitation_V is None            # derive then assumes 10 mV
    assert by_id[good].excitation_V == 0.025          # control: the parser is live


def test_excitation_from_params_units_and_refusals():
    assert excitation_from_params('{"mv_ac": 25}') == 0.025
    assert excitation_from_params('{"mv_ac": 10.0}') == 0.01
    for bad in (None, "", "{}", "not json", "[25]", '{"mv_ac": "x"}', '{"mv_ac": 0}',
                '{"mv_ac": -1}', '{"mv_ac": null}', '{"mv_ac": NaN}'):
        assert excitation_from_params(bad) is None, bad
    assert not math.isnan(excitation_from_params('{"mv_ac": 1}'))
