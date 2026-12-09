"""Pins where the ``softae-commission`` code lives, so a later move cannot silently
change which namespace a test's patch lands in.

A test that patches ``commission.X`` reaches only callers whose globals are the hub's.
Five test files patch ``commission.save_calibration`` through a ``saved`` fixture, and
one of them never asserts on it: if ``_cmd_derive`` left the hub, that test would stay
green while writing ``calibration/eis/<fixture>.toml`` into the repository.
"""

from __future__ import annotations

import pytest

from softae.tools import (
    commission,
    commission_common,
    commission_floor_report,
    commission_marking,
    commission_records,
    commission_rows,
    commission_run,
)


@pytest.mark.parametrize("name", ["_cmd_derive", "_cmd_status", "build_parser",
                                  "_default_fixture"])
def test_layout_hub_callers_of_patched_names_stay_in_hub(name):
    assert getattr(commission, name).__globals__ is vars(commission)


def test_layout_one_logger_shared_by_hub_and_siblings():
    # `commission.logger.warning` is patched in test_tool_commission and must reach the
    # rows module's callers; a sibling making its own logger would silently miss it.
    shared = commission_common.logger
    for module in (commission, commission_rows, commission_records, commission_marking,
                   commission_floor_report):
        assert module.logger is shared, module.__name__
    # `run` logs nothing itself today; if it ever does, it must be this logger too.
    assert getattr(commission_run, "logger", shared) is shared


def test_layout_hub_reexports_are_the_sibling_objects():
    assert commission._re_declaration_targets is commission_records._re_declaration_targets
    assert commission._cmd_run is commission_run._cmd_run
    assert commission._load_role_spectra is commission_rows._load_role_spectra


def test_layout_exit_busy_defined_once_and_reexported_by_hub():
    # The calibration launcher reads EXIT_BUSY from the hub; `run` returns the
    # sibling's. One object, so the dialog cannot name a code the CLI never returns.
    assert commission.EXIT_BUSY == commission_common.EXIT_BUSY == 4
    assert commission_run.EXIT_BUSY == commission_common.EXIT_BUSY
    assert "EXIT_BUSY =" not in commission_run.__loader__.get_source(
        commission_run.__name__)
