"""One rule for a command-line project-directory option (``--project``, ``--project-dir``).

The option has three states, each spelled differently:

* **absent** (``None``, not typed) takes the tool's documented default;
* **given** (at least one non-whitespace character) is used stripped;
* **given but blank** (``""`` or whitespace only) is refused, never read as absent.

A blank value is far likelier a shell variable that expanded to nothing than a wish for
the production store, and a blank path resolves to the current directory, where
``DataStore`` would create a store. The rule raises :class:`BlankProjectError` rather
than returning a second falsy token, because ``None`` already means *absent* and
*refused* must not be spelled like it. :func:`given_or_exit` is the CLI front door.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: What leaving the option out means, completing the refusal's "or leave it out (...)":
#: the default, for a tool that writes to its store;
DEFAULT_ABSENT = "the store is then [data] project_dir"
#: for a tool with ``--mock``, whose default store moves under it;
MOCK_ABSENT = f"{DEFAULT_ABSENT}, or [data] project_dir/mock under --mock"
#: for a tool that only reads the store;
READ_ABSENT = "[data] project_dir is then read"
#: for the final-check digest, where absence means no store at all.
UNCHECKED_ABSENT = "no store is read; the board is reported unchecked"


class BlankProjectError(ValueError):
    """A project option given with nothing in it. ``str(exc)`` is the one stderr line."""

    def __init__(self, option: str, value: str, absent_means: str | None) -> None:
        self.option = option
        self.value = value
        self.absent_means = absent_means
        if absent_means is None:
            message = f"{option} {value!r}: given but empty; name a project directory."
        else:
            message = (f"{option} {value!r}: given but empty; name a project directory, "
                       f"or leave {option} out ({absent_means}).")
        super().__init__(message)


def given(value: str | None, *, option: str = "--project",
          absent_means: str | None = DEFAULT_ABSENT) -> str | None:
    """``None`` when absent, the stripped value when given; raises
    :class:`BlankProjectError` when blank. Never returns an empty string.

    *absent_means* completes the refusal's "or leave the option out (...)" clause;
    ``None`` marks a required option, whose message omits that clause.
    """
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise BlankProjectError(option, value, absent_means)
    return stripped


def default_project(*, mock: bool = False) -> str:
    """``[data] project_dir``, or its ``mock`` subdirectory for a ``--mock`` run."""
    from softae.config import loader

    project = loader.data_project_dir()
    # A --mock run writes synthetic spectra tagged exactly like real ones. Landing
    # those in the production store would let a later `derive` build a calibration
    # from simulated data with nothing in the record to say so — which happened
    # once during development and had to be deleted by hand. Dry runs get their
    # own store unless a project is named explicitly.
    return mock_subdir(project) if mock else project


def mock_subdir(project: "str | os.PathLike[str]") -> str:
    """``<project>/mock``, the store a ``--mock`` run writes to, ``~`` expanded."""
    return str(Path(project).expanduser() / "mock")


def same_project(a: "str | os.PathLike[str]", b: "str | os.PathLike[str]") -> bool:
    """Whether *a* and *b* name one project directory.

    ``~`` is expanded on both sides. Two existing paths are compared by
    ``os.path.samefile``; otherwise each is resolved against the current directory,
    as ``DataStore`` would, and compared case-normalised, so ``.``, a trailing
    separator or a Windows case difference does not split one directory into two.
    """
    first, second = Path(a).expanduser(), Path(b).expanduser()
    if first.exists() and second.exists():
        try:
            return os.path.samefile(first, second)
        except OSError:
            pass  # unreadable entry: fall back to comparing the resolved spellings
    return (os.path.normcase(str(first.resolve()))
            == os.path.normcase(str(second.resolve())))


def resolve(value: str | None, *, mock: bool = False, option: str = "--project") -> str:
    """:func:`given`, else :func:`default_project`. A blank value raises
    :class:`BlankProjectError` before the config is read.

    A named project is never redirected under *mock*: naming one is the explicit choice.
    """
    project = given(value, option=option,
                    absent_means=MOCK_ABSENT if mock else DEFAULT_ABSENT)
    return default_project(mock=mock) if project is None else project


def given_or_exit(value: str | None, *, exit_code: int, option: str = "--project",
                  absent_means: str | None = DEFAULT_ABSENT) -> str | None:
    """:func:`given`, or print the refusal to stderr and raise ``SystemExit(exit_code)``.

    The front door for a CLI's ``main``, called first after argument parsing so the
    refusal precedes every store, prompt, rig claim, manager and connection. Prints
    nothing on success.
    """
    try:
        return given(value, option=option, absent_means=absent_means)
    except BlankProjectError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(exit_code) from None
