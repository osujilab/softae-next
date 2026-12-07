"""``softae.core.project_arg``: absent, given and given-but-blank are three states.

No test here opens a store: the config read is redirected, or patched to fail.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from softae.config import loader
from softae.core import project_arg
from softae.core.project_arg import BlankProjectError
from softae.tools import commission_common

BLANK_VALUES = ["", " ", "\t", " \n "]


@pytest.fixture
def config_default(monkeypatch, tmp_path) -> Path:
    """``[data] project_dir`` redirected to ``tmp_path/default``; nothing is created."""
    default = tmp_path / "default"
    monkeypatch.setattr(loader, "data_project_dir", lambda: str(default))
    return default


@pytest.fixture
def config_unreadable(monkeypatch):
    """A config read fails the test: proves a raise came before it."""
    monkeypatch.setattr(loader, "data_project_dir",
                        lambda: pytest.fail("the config was read"))


# ── given ────────────────────────────────────────────────────────────────────

def test_project_arg_given_absent_returns_none():
    assert project_arg.given(None) is None


def test_project_arg_given_value_returns_stripped():
    assert project_arg.given("  /x  ") == "/x"


@pytest.mark.parametrize("value", BLANK_VALUES)
def test_project_arg_given_blank_raises_blank_project_error(value):
    with pytest.raises(BlankProjectError) as info:
        project_arg.given(value)
    assert info.value.value == value
    assert info.value.option == "--project"


def test_project_arg_blank_project_error_is_value_error():
    with pytest.raises(ValueError):
        project_arg.given("")


def test_project_arg_given_blank_message_names_option_and_absent_meaning():
    with pytest.raises(BlankProjectError) as info:
        project_arg.given(" ", option="--project-dir", absent_means="no store is read")
    assert str(info.value) == ("--project-dir ' ': given but empty; name a project "
                               "directory, or leave --project-dir out (no store is read).")


def test_project_arg_given_blank_default_message_names_config_default():
    with pytest.raises(BlankProjectError) as info:
        project_arg.given("")
    assert str(info.value).endswith(f"leave --project out ({project_arg.DEFAULT_ABSENT}).")


def test_project_arg_given_blank_required_option_message_omits_leave_out():
    with pytest.raises(BlankProjectError) as info:
        project_arg.given("", absent_means=None)
    assert str(info.value) == "--project '': given but empty; name a project directory."


@pytest.mark.parametrize("value", BLANK_VALUES)
def test_project_arg_message_matches_commission_given_but_empty(capsys, value):
    """The commission rule and the shared one print the same line, so neither drifts."""
    absent_means = "the store is then /somewhere"
    assert commission_common._given_but_empty("--project", value, absent_means,
                                              name="a project directory")
    commission_line = capsys.readouterr().err
    with pytest.raises(BlankProjectError) as info:
        project_arg.given(value, absent_means=absent_means)
    assert commission_line == f"{info.value}\n"


# ── default_project / resolve ────────────────────────────────────────────────

def test_project_arg_resolve_absent_returns_config_default(config_default):
    assert project_arg.resolve(None) == str(config_default)


def test_project_arg_resolve_absent_mock_returns_mock_subdirectory(config_default):
    assert project_arg.resolve(None, mock=True) == str(config_default / "mock")
    assert project_arg.default_project(mock=True) == str(config_default / "mock")


def test_project_arg_default_project_mock_unchanged(config_default):
    """Control for the refactor onto :func:`mock_subdir`: both modes answer as before."""
    assert project_arg.default_project() == str(config_default)
    assert project_arg.default_project(mock=True) == str(config_default / "mock")
    assert project_arg.default_project(mock=True) == project_arg.mock_subdir(
        str(config_default))


def test_project_arg_mock_subdir_appends_mock(tmp_path):
    assert project_arg.mock_subdir(tmp_path) == str(tmp_path / "mock")
    assert project_arg.mock_subdir(str(tmp_path)) == str(tmp_path / "mock")


def test_project_arg_mock_subdir_tilde_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert project_arg.mock_subdir("~/data") == str(tmp_path / "data" / "mock")


# ── same_project ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("exists", [True, False], ids=["exists", "absent"])
def test_project_arg_same_project_identical_returns_true(tmp_path, exists):
    prod = tmp_path / "prod"
    if exists:
        prod.mkdir()
    assert project_arg.same_project(str(prod), str(prod)) is True


@pytest.mark.parametrize("exists", [True, False], ids=["exists", "absent"])
def test_project_arg_same_project_relative_dot_resolved_returns_true(
        monkeypatch, tmp_path, exists):
    prod = tmp_path / "prod"
    if exists:
        prod.mkdir()
    monkeypatch.chdir(tmp_path)
    assert project_arg.same_project("prod", str(prod)) is True
    assert project_arg.same_project("./prod", str(prod)) is True
    assert project_arg.same_project(".", str(tmp_path)) is True


@pytest.mark.parametrize("exists", [True, False], ids=["exists", "absent"])
def test_project_arg_same_project_trailing_separator_returns_true(tmp_path, exists):
    prod = tmp_path / "prod"
    if exists:
        prod.mkdir()
    assert project_arg.same_project(str(prod) + os.sep, str(prod)) is True


@pytest.mark.skipif(sys.platform != "win32", reason="case-insensitive paths are Windows")
@pytest.mark.parametrize("exists", [True, False], ids=["exists", "absent"])
def test_project_arg_same_project_case_differs_windows_returns_true(tmp_path, exists):
    prod = tmp_path / "Prod"
    if exists:
        prod.mkdir()
    assert project_arg.same_project(str(prod).upper(), str(prod)) is True
    assert project_arg.same_project(str(prod).lower(), str(prod)) is True


def test_project_arg_same_project_tilde_expanded_returns_true(monkeypatch, tmp_path):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert project_arg.same_project("~/softae_data", str(tmp_path / "softae_data"))
    assert project_arg.same_project(str(tmp_path / "softae_data"), "~/softae_data")


@pytest.mark.parametrize("exists", [True, False], ids=["exists", "absent"])
def test_project_arg_same_project_subdirectory_returns_false(tmp_path, exists):
    prod = tmp_path / "prod"
    if exists:
        (prod / "mock").mkdir(parents=True)
    assert project_arg.same_project(str(prod / "mock"), str(prod)) is False
    assert project_arg.same_project(str(prod), str(prod / "mock")) is False


def test_project_arg_same_project_unrelated_returns_false(tmp_path):
    (tmp_path / "prod").mkdir()
    (tmp_path / "other").mkdir()
    assert project_arg.same_project(str(tmp_path / "other"),
                                    str(tmp_path / "prod")) is False
    # One side existing and the other not is never the same directory.
    assert project_arg.same_project(str(tmp_path / "nowhere"),
                                    str(tmp_path / "prod")) is False


def test_project_arg_resolve_given_under_mock_not_redirected(config_unreadable):
    assert project_arg.resolve("  named  ", mock=True) == "named"


@pytest.mark.parametrize(("mock", "absent_means"), [
    (False, project_arg.DEFAULT_ABSENT), (True, project_arg.MOCK_ABSENT)])
def test_project_arg_resolve_blank_message_names_the_default_for_its_mode(
        config_unreadable, mock, absent_means):
    with pytest.raises(BlankProjectError) as info:
        project_arg.resolve(" ", mock=mock)
    assert str(info.value).endswith(f"leave --project out ({absent_means}).")


def test_project_arg_absent_wordings_pinned():
    """Operator-visible text, one spelling each; a read-only tool never says "store"."""
    assert project_arg.MOCK_ABSENT == ("the store is then [data] project_dir, "
                                       "or [data] project_dir/mock under --mock")
    assert project_arg.READ_ABSENT == "[data] project_dir is then read"
    assert project_arg.UNCHECKED_ABSENT == ("no store is read; "
                                            "the board is reported unchecked")


@pytest.mark.parametrize("mock", [False, True])
@pytest.mark.parametrize("value", BLANK_VALUES)
def test_project_arg_resolve_blank_raises_before_reading_config(
        config_unreadable, value, mock):
    with pytest.raises(BlankProjectError) as info:
        project_arg.resolve(value, mock=mock, option="--project-dir")
    assert info.value.option == "--project-dir"


# ── given_or_exit: the CLI front door ────────────────────────────────────────

@pytest.mark.parametrize("code", [1, 2])
@pytest.mark.parametrize("value", ["", "   "])
def test_project_arg_given_or_exit_blank_prints_one_line_and_exits_with_code(
        capsys, value, code):
    with pytest.raises(SystemExit) as info:
        project_arg.given_or_exit(value, exit_code=code, absent_means="x")
    assert info.value.code == code
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [ln for ln in captured.err.splitlines() if ln.strip()]
    assert lines == [f"--project {value!r}: given but empty; name a project directory, "
                     "or leave --project out (x)."]


def test_project_arg_given_or_exit_valid_prints_nothing_returns_stripped(capsys):
    assert project_arg.given_or_exit("  /x ", exit_code=1) == "/x"
    assert capsys.readouterr() == ("", "")


def test_project_arg_given_or_exit_absent_prints_nothing_returns_none(capsys):
    assert project_arg.given_or_exit(None, exit_code=1) is None
    assert capsys.readouterr() == ("", "")
