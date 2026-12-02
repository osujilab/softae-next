"""``run`` records the RE connection; ``derive`` and ``status`` warn on a non-tied open.

R19: an open blank's stray capacitance means something only if RE was tied to CE. ``run``
asked the jumper question and stored the answer as ``electrode_mode = 'two'``, but never
copied it into ``re_connection``, so every open it recorded carried ``'unverified'`` beside
a two-electrode mode. The operator's ruling is "add the flag, warn only": ``run`` takes
``--re-connection`` (defaulting to the jumper answer), and ``derive`` names the opens in
use that are not recorded tied, without changing a single derived number.

Every test runs against a temporary store; none opens the default project, writes the
operator's ``%TEMP%`` scripts or the repository's ``calibration/eis/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from softae.analysis.eis.policy import RE_STATES
from softae.tools.commission import (
    EXIT_DECLINED,
    EXIT_OK,
    build_parser,
)

#: Not ``mux16``: ``status`` reads ``calibration/eis/<fixture>.toml`` from the repository,
#: and these tests must not depend on what the real fixture's file says.
FIXTURE = "r19_probe"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path) -> None:
    """No path out of *tmp_path*: not the default store, not the operator's scripts."""
    import tempfile

    from softae.config import loader
    from softae.core.eis_scripts import mscr_path_for_channel

    scripts = tmp_path / "mscr"
    scripts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scripts))
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(tmp_path / "default"))
    # The control: if the redirect did not take, stop before anything is written.
    assert Path(mscr_path_for_channel(1)).parent == scripts


@pytest.fixture()
def saved(monkeypatch) -> list:
    """Capture the CalibrationSet ``derive`` would write to ``calibration/eis/``."""
    import softae.tools.commission as commission

    out: list = []
    monkeypatch.setattr(commission, "save_calibration",
                        lambda cal: out.append(cal) or Path("captured.toml"))
    return out


# ── run ──────────────────────────────────────────────────────────────────────

class _Manager:
    async def connect_all(self):
        return None

    async def disconnect_all(self):
        return None


def _capture_workflows(monkeypatch) -> list:
    """Wire ``_cmd_run`` to an executor that records the workflow and drives nothing."""
    import softae.core.hardware_safety as safety
    import softae.drivers.factory as factory
    import softae.workflows.workflow_executor as wfx

    captured: list = []
    monkeypatch.setattr(factory, "create_manager", lambda **_kw: _Manager())
    monkeypatch.setattr(safety, "assert_hardware_armed", lambda *_a, **_kw: None)

    class _Executor:
        def __init__(self, *_a, **_kw):
            pass

        async def run(self, wf):
            captured.append(wf)

    monkeypatch.setattr(wfx, "WorkflowExecutor", _Executor)
    return captured


def _run(project: Path, role: str = "blank_open", *extra: str) -> int:
    args = build_parser().parse_args(
        ["run", role, "--channels", "1-2", "--fixture", FIXTURE,
         "--project", str(project), *extra])
    return args.func(args)


def _step_states(wf) -> set[str]:
    return {step.tags.get("re_connection") for step in wf.setup}


def test_run_parser_re_connection_accepts_re_states():
    """The control: on the code before this change the flag did not exist."""
    p = build_parser()
    for state in RE_STATES:
        assert p.parse_args(
            ["run", "blank_open", "--re-connection", state]).re_connection == state
    assert p.parse_args(["run", "blank_open"]).re_connection is None


def test_cmd_run_blank_open_mode_two_tags_tied_to_ce(monkeypatch, tmp_path, capsys):
    captured = _capture_workflows(monkeypatch)

    assert _run(tmp_path / "proj", "blank_open", "--yes",
                "--electrode-mode", "two") == EXIT_OK

    (wf,) = captured
    assert _step_states(wf) == {"tied_to_ce"}
    assert wf.metadata["re_connection"] == "tied_to_ce"
    assert "RE connection:  tied_to_ce (from --electrode-mode two)" \
        in capsys.readouterr().out


def test_cmd_run_jumper_prompt_answered_yes_source_is_prompt(
        monkeypatch, tmp_path, capsys):
    captured = _capture_workflows(monkeypatch)
    replies = iter(["y", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(replies))

    assert _run(tmp_path / "proj", "blank_open") == EXIT_OK

    (wf,) = captured
    assert _step_states(wf) == {"tied_to_ce"}
    assert "RE connection:  tied_to_ce (from the jumper prompt)" \
        in capsys.readouterr().out


def test_cmd_run_explicit_re_connection_tag_verbatim(monkeypatch, tmp_path, capsys):
    """The default is a copy of the jumper answer, never a value forced over the flag."""
    captured = _capture_workflows(monkeypatch)

    assert _run(tmp_path / "proj", "blank_short", "--yes", "--electrode-mode", "two",
                "--re-connection", "unverified") == EXIT_OK

    (wf,) = captured
    assert _step_states(wf) == {"unverified"}
    assert "RE connection:  unverified (--re-connection)" in capsys.readouterr().out


def test_cmd_run_blank_open_not_tied_warns_r19_before_prompt(
        monkeypatch, tmp_path, capsys):
    """Warned while the operator can still answer N, and never refused."""
    from softae.tools.commission import _r19_warning

    captured = _capture_workflows(monkeypatch)
    err_at_prompt: list[str] = []

    def _decline(_prompt=""):
        err_at_prompt.append(capsys.readouterr().err)
        return "n"

    monkeypatch.setattr("builtins.input", _decline)

    assert _run(tmp_path / "proj", "blank_open", "--electrode-mode", "two",
                "--re-connection", "open_by_geometry") == EXIT_DECLINED

    assert err_at_prompt and _r19_warning("open_by_geometry") in err_at_prompt[0]
    assert "R19" in err_at_prompt[0]
    assert captured == []


def test_cmd_run_blank_open_not_tied_with_yes_recorded_verbatim(
        monkeypatch, tmp_path, capsys):
    """Warn only: the contrary value is recorded as typed, not refused or corrected."""
    captured = _capture_workflows(monkeypatch)

    assert _run(tmp_path / "proj", "blank_open", "--yes", "--electrode-mode", "two",
                "--re-connection", "open_by_geometry") == EXIT_OK

    (wf,) = captured
    assert _step_states(wf) == {"open_by_geometry"}
    assert "R19" in capsys.readouterr().err


def test_cmd_run_blank_short_explicit_not_tied_no_r19_warning(
        monkeypatch, tmp_path, capsys):
    """Negative control: R19 is the open blank's rule."""
    _capture_workflows(monkeypatch)

    assert _run(tmp_path / "proj", "blank_short", "--yes", "--electrode-mode", "two",
                "--re-connection", "open_by_geometry") == EXIT_OK

    assert "R19" not in capsys.readouterr().err


def test_cmd_run_blank_open_default_no_r19_warning(monkeypatch, tmp_path, capsys):
    _capture_workflows(monkeypatch)

    assert _run(tmp_path / "proj", "blank_open", "--yes",
                "--electrode-mode", "two") == EXIT_OK

    assert "R19" not in capsys.readouterr().err


def test_build_commissioning_workflow_default_re_connection_unverified():
    """Every other caller keeps its behaviour: the default is still 'unverified'."""
    from softae.workflows.commissioning import build_commissioning_workflow

    wf = build_commissioning_workflow("blank_open", [1, 2], electrode_mode="two")

    assert _step_states(wf) == {"unverified"}
    assert wf.metadata["re_connection"] == "unverified"


def _stored_states(project: Path) -> list[tuple[int, str, str]]:
    from softae.core.data_store import DataStore

    with DataStore(project) as ds:
        return [tuple(r) for r in ds._conn.execute(
            "SELECT channel, electrode_mode, re_connection FROM measurements "
            "WHERE role = 'blank_open' ORDER BY measurement_id")]


def test_run_mock_blank_open_lands_in_store_tied_to_ce(tmp_path):
    """The seam the spec says needs no change: tag -> router -> ``record_measurement``.

    The real executor, the real router and the real store, on the mock rig. The second
    run is the positive control: an explicit 'unverified' must land as 'unverified', so
    the first run's 'tied_to_ce' is the tag arriving and not a value the store supplies.
    """
    project = tmp_path / "proj"

    assert _run(project, "blank_open", "--channels", "2", "--yes",
                "--electrode-mode", "two", "--mock") == EXIT_OK
    assert _stored_states(project) == [(2, "two", "tied_to_ce")]

    assert _run(project, "blank_open", "--channels", "3", "--yes",
                "--electrode-mode", "two", "--re-connection", "unverified",
                "--mock") == EXIT_OK
    assert _stored_states(project) == [(2, "two", "tied_to_ce"),
                                       (3, "two", "unverified")]


def test_cmd_import_blank_open_unverified_prints_shared_r19_text(tmp_path, capsys):
    """``import`` and ``run`` print one R19 text, so the two cannot drift apart."""
    from softae.tools.commission import _r19_warning

    src = tmp_path / "open.csv"
    _open_spectrum(1).save(src)
    args = build_parser().parse_args(
        ["import", "blank_open", "--file", str(src), "--electrode-mode", "two",
         "--channel", "1", "--fixture", FIXTURE, "--project", str(tmp_path / "proj")])

    assert args.func(args) == EXIT_OK
    assert _r19_warning("unverified") in capsys.readouterr().err


# ── derive / status ──────────────────────────────────────────────────────────

def _open_spectrum(channel: int):
    """A usable open: 1 nF with a 0.05 loss tangent (``test_derive_open_stale_constants``)."""
    from softae.analysis.eis_data import EISResult

    f = np.logspace(math.log10(200_000), math.log10(1.2), 45)
    omega_C = 2 * np.pi * f * 1e-9
    Z = 1.0 / (0.05 * omega_C + 1j * omega_C)
    return EISResult(channel=channel, frequency=f, z_magnitude=np.abs(Z),
                     phase=np.degrees(np.angle(Z)), z_real=Z.real, z_imag_neg=-Z.imag)


class _Opens:
    """Open blanks written through the real ``record_measurement``, with real files."""

    def __init__(self, project: Path):
        from softae.core.data_store import DataStore

        self.project = project
        self.store = DataStore(project)
        self.run_id = self.store.start_run("commission_fixture", mode="commissioning")
        self._n = 0

    def add(self, channel: int, re: str = "unverified", *, mode: str = "two",
            fixture: str = FIXTURE) -> int:
        eis = _open_spectrum(channel)
        self._n += 1
        dest = self.project / "eis" / f"open_ch{channel}_{self._n}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        eis.save(dest)
        eis.raw_file_path = str(dest)
        return self.store.record_measurement(
            self.run_id, eis, role="blank_open", fixture_id=fixture,
            electrode_mode=mode, re_connection=re)

    def set_all_tied(self) -> None:
        self.store._conn.execute(
            "UPDATE measurements SET re_connection = 'tied_to_ce' "
            "WHERE role = 'blank_open'")
        self.store._conn.commit()


@pytest.fixture()
def opens(tmp_path):
    rows = _Opens(tmp_path / "proj")
    try:
        yield rows
    finally:
        rows.store.close()


def _derive(project: Path) -> int:
    args = build_parser().parse_args(
        ["derive", "--fixture", FIXTURE, "--project", str(project)])
    return args.func(args)


def _status(project: Path) -> int:
    args = build_parser().parse_args(
        ["status", "--fixture", FIXTURE, "--project", str(project)])
    return args.func(args)


def _r19_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "R19:" in line]


def test_open_re_in_use_newest_valid_per_channel_selected(opens):
    from softae.tools.commission import _open_re_in_use

    old_unverified = opens.add(1, "unverified")
    newest_tied = opens.add(1, "tied_to_ce")
    older_tied = opens.add(2, "tied_to_ce")
    newest_invalid = opens.add(2, "unverified")
    opens.store.set_measurement_invalid(newest_invalid, "jumper not seated")
    opens.add(3, "unverified", fixture="another_fixture")

    in_use, superseded = _open_re_in_use(opens.store, FIXTURE)

    assert in_use == {1: (newest_tied, "tied_to_ce", "two"),
                      2: (older_tied, "tied_to_ce", "two")}
    # The superseded non-tied row is counted, not discarded; the invalid one is not.
    assert superseded == 1
    assert old_unverified not in {mid for mid, _s, _m in in_use.values()}


def test_derive_open_not_tied_single_summary_line(opens, saved, capsys):
    """The control for ``derive``: three non-tied opens in use, one summary line."""
    ids = [opens.add(ch) for ch in (1, 2, 3)]

    assert _derive(opens.project) == EXIT_OK

    out = capsys.readouterr().out
    (line,) = _r19_lines(out)
    assert "3 open blank(s)" in line and "ch1-3" in line
    assert f"#{ids[0]}-{ids[-1]}" in line
    assert "unverified" in line
    # Stored beside electrode_mode = two: the warning must say so, or the first firing
    # reads as a fault in rows the operator has vouched for. Not "two-electrode", which
    # `_print_found` prints for every role and would pass with no note at all.
    assert "All 3 were recorded electrode_mode = two" in out
    # Dated, because from 2026-12-02 `run` copies the jumper answer, so an undated
    # "run did not copy it" would be false of every newer row.
    assert ("did not copy that into re_connection before 2026-12-02, so for older "
            "rows this most likely means unrecorded") in " ".join(out.split())
    assert len(saved) == 1


def _delete_spectrum(opens: _Opens, mid: int) -> None:
    (rel,) = opens.store._conn.execute(
        "SELECT eis_file_path FROM measurements WHERE measurement_id = ?",
        (mid,)).fetchone()
    (opens.project / rel).unlink()


def test_derive_newest_open_file_missing_warns_on_the_open_derive_used(
        opens, saved, capsys):
    """Derive skips a row whose file is gone and keeps the older open: judge that one."""
    older = opens.add(1, "unverified")
    newest = opens.add(1, "tied_to_ce")
    _delete_spectrum(opens, newest)

    assert _derive(opens.project) == EXIT_OK

    # Positive control: derive really did fall back to the older open's constants.
    assert saved[0].to_dict()["C_stray_F"]
    (line,) = _r19_lines(capsys.readouterr().out)
    assert f"#{older}." in line and "unverified" in line and "ch1" in line


def test_derive_newest_unverified_open_file_missing_no_warning(opens, saved, capsys):
    """The reverse: the unverified row derive cannot load is not the open in use."""
    opens.add(1, "tied_to_ce")
    newest = opens.add(1, "unverified")
    # Positive control: while its file exists the newest row is in use and warned on.
    assert _status(opens.project) == EXIT_OK
    assert "1 open blank(s) in use not recorded" in capsys.readouterr().out
    _delete_spectrum(opens, newest)

    assert _derive(opens.project) == EXIT_OK

    assert saved[0].to_dict()["C_stray_F"]
    assert _r19_lines(capsys.readouterr().out) == []


def test_open_re_in_use_status_and_derive_name_same_opens_file_missing(opens):
    """``status`` loads nothing; it must still name the opens ``derive`` applies."""
    from softae.tools.commission import _load_role_spectra, _open_re_in_use

    older = opens.add(1, "unverified")
    _delete_spectrum(opens, opens.add(1, "tied_to_ce"))
    kept = opens.add(2, "tied_to_ce")

    loaded = _load_role_spectra(opens.store, FIXTURE)[0]["blank_open"]
    for_derive = _open_re_in_use(opens.store, FIXTURE, loaded)
    for_status = _open_re_in_use(opens.store, FIXTURE)

    assert for_status == for_derive
    assert for_status[0] == {1: (older, "unverified", "two"),
                             2: (kept, "tied_to_ce", "two")}


def test_derive_newest_open_refused_r24_warns_on_the_open_derive_used(
        opens, saved, capsys):
    """R24 drops a not-two-electrode open before the open loop; it is not in use.

    ``record_measurement`` now refuses such a row, so it is written as one that predates
    the guard: recorded two, then set to 'unknown' underneath.
    """
    older = opens.add(1, "unverified")
    legacy = opens.add(1, "tied_to_ce")
    opens.store._conn.execute(
        "UPDATE measurements SET electrode_mode = 'unknown' WHERE measurement_id = ?",
        (legacy,))
    opens.store._conn.commit()

    assert _derive(opens.project) == EXIT_OK
    out = capsys.readouterr().out

    assert saved[0].to_dict()["C_stray_F"]
    (line,) = _r19_lines(out)
    assert f"#{older}." in line
    assert _status(opens.project) == EXIT_OK
    assert "1 open blank(s) in use not recorded tied_to_ce — ch1 " \
        in capsys.readouterr().out


def test_derive_open_explicit_not_tied_no_two_electrode_note(opens, saved, capsys):
    """The two-electrode note is about 'unverified' rows only, not a contrary record."""
    opens.add(1, "open_by_geometry")

    assert _derive(opens.project) == EXIT_OK

    out = capsys.readouterr().out
    assert len(_r19_lines(out)) == 1
    assert "recorded electrode_mode = two" not in out


def test_derive_open_not_tied_structured_event_emitted(opens, saved):
    from structlog.testing import capture_logs

    superseded = opens.add(1, "unverified")
    ids = [opens.add(1, "unverified"), opens.add(2, "unverified")]

    with capture_logs() as logs:
        assert _derive(opens.project) == EXIT_OK

    (event,) = [e for e in logs if e["event"] == "commissioning_open_re_not_tied"]
    assert event["rule"] == "R19"
    assert event["fixture"] == FIXTURE
    assert event["channels"] == [1, 2]
    assert event["measurement_ids"] == ids
    assert event["states"] == {"unverified": 2}
    assert event["superseded_not_tied"] == 1
    assert superseded not in event["measurement_ids"]


def test_derive_open_all_tied_no_warning(opens, saved, capsys):
    """Negative control."""
    opens.add(1, "tied_to_ce")
    opens.add(2, "tied_to_ce")

    assert _derive(opens.project) == EXIT_OK

    assert _r19_lines(capsys.readouterr().out) == []


def test_derive_superseded_unverified_newest_tied_no_warning(opens, saved, capsys):
    """Only the open in use is judged; a superseded row cannot keep the warning alive."""
    opens.add(1, "unverified")
    opens.add(1, "tied_to_ce")

    assert _derive(opens.project) == EXIT_OK

    assert _r19_lines(capsys.readouterr().out) == []


def test_derive_open_re_connection_output_identical(opens, saved, capsys):
    """Warn only: the derived calibration does not depend on the field at all."""
    for ch in (1, 2):
        opens.add(ch, "unverified")

    assert _derive(opens.project) == EXIT_OK
    first_out = capsys.readouterr().out
    opens.set_all_tied()
    assert _derive(opens.project) == EXIT_OK
    second_out = capsys.readouterr().out

    before, after = (cal.to_dict() for cal in saved)
    # Positive controls: the opens really contributed, and the UPDATE really changed
    # what derive saw -- else "identical" would be identical for the wrong reason.
    assert before["C_stray_F"]
    assert _r19_lines(first_out) and not _r19_lines(second_out)
    before.pop("created_at", None)
    after.pop("created_at", None)
    # repr, not ==: the unmeasured figures are NaN, and NaN != NaN.
    assert repr(before) == repr(after)


def test_status_open_not_tied_line_names_channels(opens, capsys):
    for ch in (1, 2, 3):
        opens.add(ch, "unverified")

    assert _status(opens.project) == EXIT_OK

    (line,) = _r19_lines(capsys.readouterr().out)
    assert "3 open blank(s) in use" in line and "ch1-3" in line
    assert "derive warns" in line


def test_status_all_tied_line_says_so(opens, capsys):
    opens.add(1, "tied_to_ce")

    assert _status(opens.project) == EXIT_OK

    assert _r19_lines(capsys.readouterr().out) == [
        "R19: every open blank in use is recorded tied_to_ce."]


def test_status_no_open_no_r19_line(tmp_path, capsys):
    """No opens is not an RE state, and must not print as 'all clean'."""
    assert _status(tmp_path / "empty") == EXIT_OK

    assert "R19" not in capsys.readouterr().out
