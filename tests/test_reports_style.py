"""House style, the mandatory footer, exclusive report files and the manifest (spec §7)."""

from __future__ import annotations

import subprocess
from dataclasses import replace

import pytest
from matplotlib.figure import Figure

from softae.reports import manifest as mf
from softae.reports import report_dir, style
from softae.reports.contract import SCALE_WORDS, T_BASIS_WORDS


def _notes(**over) -> style.FigureNotes:
    base = style.FigureNotes(selection="run R", n_shown=3, set_aside={"flag_invalid": 1},
                             sigma_sources=["stored_observation"], cal_hashes=["cafe"],
                             film_sigma=True)
    return replace(base, **over)


@pytest.fixture
def manifest():
    m = mf.Manifest(id="abc123", created_utc="2026-12-18T00:00:00+00:00", pipeline="test",
                    selection={})
    m.code = {"git_head": "4613f5a0000", "git_dirty": True}
    return m


def test_house_figure_bare_savefig_refused_positive_control(tmp_path):
    fig = style.new_figure()
    fig.add_subplot().plot([1, 2], [1, 2])
    with pytest.raises(style.FooterRefused):
        fig.savefig(tmp_path / "bare.png")
    assert not (tmp_path / "bare.png").exists()


@pytest.mark.parametrize("field, value", [("cal_hashes", []), ("sigma_sources", []),
                                          ("selection", " "), ("temperature_basis", "")])
def test_save_figure_footer_part_missing_refused(tmp_path, manifest, field, value):
    with pytest.raises(style.FooterRefused, match=field):
        style.save_figure(style.new_figure(), tmp_path / "f.png", manifest,
                          _notes(**{field: value}))
    assert not (tmp_path / "f.png").exists()


def test_save_figure_footer_states_every_required_part(tmp_path, manifest):
    fig = style.new_figure()
    path = style.save_figure(fig, tmp_path / "figs" / "f.png", manifest, _notes())
    footer = fig._softae_footer
    assert path.read_bytes()[:4] == b"\x89PNG"
    for part in ("run R", "Shown 3", "flag_invalid 1", "stored_observation", "cafe",
                 T_BASIS_WORDS, SCALE_WORDS, "Manifest abc123", "git 4613f5a+dirty"):
        assert part in footer, part
    assert "reads high, uncalibrated" in footer


def test_save_figure_existing_file_never_overwritten(tmp_path, manifest):
    (tmp_path / "f.png").write_bytes(b"keep")
    with pytest.raises(report_dir.ReportExists):
        style.save_figure(style.new_figure(), tmp_path / "f.png", manifest, _notes())
    assert (tmp_path / "f.png").read_bytes() == b"keep"


def test_save_figure_plain_matplotlib_figure_gets_footer_too(tmp_path, manifest):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure()
    FigureCanvasAgg(fig)
    style.save_figure(fig, tmp_path / "plain.png", manifest, _notes())
    assert (tmp_path / "plain.png").read_bytes()[:4] == b"\x89PNG"
    drawn = [t.get_text() for t in fig.texts]
    assert any("Manifest abc123" in t and "Selection: run R." in t for t in drawn), drawn


def test_report_dir_existing_directory_refused(tmp_path):
    out = report_dir.create_report_dir(tmp_path / "r")
    report_dir.write_text(out, "a.txt", "one")
    with pytest.raises(report_dir.ReportExists):
        report_dir.create_report_dir(tmp_path / "r")
    with pytest.raises(report_dir.ReportExists):
        report_dir.write_text(out, "a.txt", "two")
    assert (out / "a.txt").read_text(encoding="utf-8") == "one"


def test_default_report_dir_under_project_reports_pipeline(tmp_path):
    from datetime import datetime, timezone

    got = report_dir.default_report_dir(tmp_path, "outcomes", "run 20261218T023632Z",
                                        now=datetime(2026, 12, 18, 1, 2, 3, tzinfo=timezone.utc))
    assert got == tmp_path / "reports" / "outcomes" / "20261218T010203Z_run-20261218T023632Z"


def test_git_state_missing_git_is_unknown_not_failure(monkeypatch):
    def no_git(*_a, **_k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert mf.git_state() == {"git_head": "unknown", "git_dirty": None}


def test_git_state_reads_head_of_this_checkout():
    state = mf.git_state()
    assert state["git_head"] == "unknown" or len(state["git_head"]) == 40


def test_manifest_json_names_rulings_and_module_hashes():
    m = mf.new_manifest("outcomes", {"runs": ["R"]})
    text = m.to_json()
    assert "reads high" in text and "contract.py" in text and m.id in text
