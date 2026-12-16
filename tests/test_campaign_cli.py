"""Headless campaign CLI and its spec loader (P6).

The point of P6 is that an unattended run should not require a GUI to stay open.
The point of *these tests* is that it must not require a second implementation
either: the CLI calls the same `run_autonomous_campaign`, and the loader refuses
anything it cannot represent faithfully rather than quietly running a different
experiment from the one the file describes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from softae.core.campaign_spec_io import (
    SpecLoadError,
    load_campaign_spec,
    spec_from_dict,
    spec_to_dict,
    spec_toml_completeness,
    write_campaign_spec_toml,
)
from softae.tools import campaign as cli
from tests.project_guard import EMPTY_VALUES, exit_code, install_store_guard

MINIMAL = {
    "name": "c",
    "parameter_space": {"a": {"type": "float", "low": 0.0, "high": 1.0}},
}


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "spec.toml"
    p.write_text(body, encoding="utf-8")
    return p


# ── Loader ───────────────────────────────────────────────────────────────────

class TestLoader:
    def test_loads_a_minimal_spec(self, tmp_path):
        p = _write(tmp_path, """
name = "demo"
[parameter_space.a]
type = "float"
low = 0.0
high = 1.0
""")
        spec = load_campaign_spec(p)
        assert spec.name == "demo"
        assert "a" in spec.parameter_space

    def test_lists_become_tuples(self, tmp_path):
        p = _write(tmp_path, """
name = "demo"
channels = [21, 22]
pump_ids = [0, 1]
[parameter_space.a]
type = "float"
low = 0.0
high = 1.0
""")
        spec = load_campaign_spec(p)
        assert spec.channels == (21, 22)
        assert spec.pump_ids == (0, 1)

    def test_a_missing_file_is_a_clear_error(self, tmp_path):
        with pytest.raises(SpecLoadError, match="No such campaign file"):
            load_campaign_spec(tmp_path / "nope.toml")

    def test_malformed_toml_is_reported(self, tmp_path):
        with pytest.raises(SpecLoadError, match="Could not parse"):
            load_campaign_spec(_write(tmp_path, "name = [unclosed"))

    def test_name_is_required(self):
        with pytest.raises(SpecLoadError, match="'name' is required"):
            spec_from_dict({"parameter_space": MINIMAL["parameter_space"]})

    def test_a_campaign_with_nothing_to_search_is_refused(self):
        with pytest.raises(SpecLoadError, match="parameter_space"):
            spec_from_dict({"name": "c"})

    def test_an_unknown_field_is_refused_not_ignored(self):
        """A typo would otherwise silently take the default."""
        with pytest.raises(SpecLoadError, match="unknown field"):
            spec_from_dict({**MINIMAL, "budgett": 40})

    @pytest.mark.parametrize("field", ["formulation"])
    def test_unrepresentable_fields_are_refused_with_a_reason(self, field):
        """Loading one partially would run a different experiment."""
        with pytest.raises(SpecLoadError, match="cannot be set from a file"):
            spec_from_dict({**MINIMAL, field: "whatever"})

    # `run_plan` and `piezo` moved out of this list and into the one below when
    # each got its codec (`campaign_spec_run_plan.py`, `campaign_spec_fields.py`):
    # a file can carry one now, so the refusal it earns is "that is not a run
    # plan" / "not a [piezo] table", not "not from a file". The full codec —
    # every field-level refusal, and the round trip — is in
    # `test_campaign_spec_run_plan.py` / `test_campaign_spec_io.py`.
    @pytest.mark.parametrize(
        "field", ["prior_mean", "general_formulation", "seed_observations",
                  "run_plan", "piezo"])
    def test_a_representable_field_given_nonsense_is_refused_not_defaulted(
        self, field
    ):
        """These five load — but a value they cannot mean still raises.

        The refusal is what stops the file quietly running a different
        experiment; making the fields representable must not weaken it to a
        shrug that takes the default.
        """
        with pytest.raises(SpecLoadError, match=field):
            spec_from_dict({**MINIMAL, field: "whatever"})

    def test_a_bad_parameter_is_caught_at_load_not_in_the_optimizer(self):
        with pytest.raises(SpecLoadError, match="needs 'low' and 'high'"):
            spec_from_dict({"name": "c",
                            "parameter_space": {"a": {"type": "float"}}})

    def test_inverted_bounds_are_caught(self):
        with pytest.raises(SpecLoadError, match="low >= high"):
            spec_from_dict({"name": "c", "parameter_space": {
                "a": {"type": "float", "low": 5.0, "high": 1.0}}})

    def test_a_categorical_needs_choices(self):
        with pytest.raises(SpecLoadError, match="needs 'choices'"):
            spec_from_dict({"name": "c", "parameter_space": {
                "a": {"type": "categorical"}}})

    def test_an_unknown_parameter_type_is_caught(self):
        with pytest.raises(SpecLoadError, match="unknown type"):
            spec_from_dict({"name": "c", "parameter_space": {
                "a": {"type": "quaternion"}}})


class TestRoundTrip:
    def test_a_written_spec_reloads_identically(self):
        original = spec_from_dict({**MINIMAL, "budget": 17, "channels": [3, 4],
                                   "two_phase": True})
        reloaded = spec_from_dict(spec_to_dict(original))

        assert reloaded.budget == 17
        assert reloaded.channels == (3, 4)
        assert reloaded.two_phase is True

    def test_writing_omits_unrepresentable_fields_rather_than_faking_them(self):
        spec = spec_from_dict(MINIMAL)
        spec.prior_mean = lambda p: 0.0
        assert "prior_mean" not in spec_to_dict(spec)

    def test_defaults_are_not_written_out(self):
        """A written file should show what was chosen, not the whole dataclass."""
        written = spec_to_dict(spec_from_dict(MINIMAL))
        assert "name" in written and "parameter_space" in written
        assert "kappa" not in written


# ── [measurement] and the legacy eis_* keys (T2.4) ───────────────────────────

class TestMeasurementBlock:
    def test_a_measurement_table_is_loaded(self, tmp_path):
        p = _write(tmp_path, """
name = "demo"
[parameter_space.a]
type = "float"
low = 0.0
high = 1.0

[measurement]
modality = "eis"
preset = "Extended"
enabled = true

[measurement.overrides]
npts = 41
""")
        spec = load_campaign_spec(p)

        assert spec.measurement.preset == "Extended"
        assert spec.measurement.overrides == {"npts": 41}

    def test_the_legacy_keys_still_load_and_populate_the_block(self, tmp_path):
        """Files written before the block existed must keep running."""
        p = _write(tmp_path, """
name = "demo"
eis_preset = "Longest"
measure_eis = false
[parameter_space.a]
type = "float"
low = 0.0
high = 1.0
""")
        with pytest.warns(DeprecationWarning):
            spec = load_campaign_spec(p)

        assert spec.measurement.preset == "Longest"
        assert spec.measurement.enabled is False

    def test_both_spellings_disagreeing_is_a_spec_error(self):
        """Neither can be preferred silently — the file says two things."""
        with pytest.raises(SpecLoadError, match="disagree"):
            spec_from_dict({**MINIMAL, "eis_preset": "Quick",
                            "measurement": {"preset": "Extended"}})

    def test_both_spellings_agreeing_is_accepted_silently(self):
        """No warning here: the block is already present, so there is nothing to
        migrate to. It is also what `dataclasses.replace` supplies internally,
        and warning on that would fire on copies the caller never made."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            spec = spec_from_dict({**MINIMAL, "eis_preset": "Extended",
                                   "measurement": {"preset": "Extended"}})

        assert spec.measurement.preset == "Extended"

    def test_a_misspelled_measurement_key_is_refused(self):
        with pytest.raises(SpecLoadError, match="unknown measurement key"):
            spec_from_dict({**MINIMAL, "measurement": {"presett": "Extended"}})

    def test_a_non_table_measurement_is_refused(self):
        with pytest.raises(SpecLoadError, match="measurement"):
            spec_from_dict({**MINIMAL, "measurement": "Extended"})

    def test_writing_emits_the_block_and_drops_the_legacy_mirrors(self):
        """Emitting both would deprecation-warn on reload of our own output."""
        with pytest.warns(DeprecationWarning):
            spec = spec_from_dict({**MINIMAL, "eis_preset": "Extended"})

        written = spec_to_dict(spec)

        assert written["measurement"]["preset"] == "Extended"
        assert "eis_preset" not in written

    def test_a_written_measurement_block_reloads_without_warning(self):
        original = spec_from_dict({**MINIMAL,
                                   "measurement": {"preset": "Longest",
                                                   "overrides": {"npts": 12}}})
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            reloaded = spec_from_dict(spec_to_dict(original))

        assert reloaded.measurement == original.measurement

    def test_a_default_block_is_not_written_out(self):
        written = spec_to_dict(spec_from_dict(MINIMAL))
        assert "measurement" not in written


# ── Is the written part the whole spec? (S5.I) ───────────────────────────────

class TestTomlCompleteness:
    """The asymmetry that makes writing dangerous, and the check that closes it.

    *Reading* a file that sets an unrepresentable field raises by design.
    *Writing* a spec that has one omits it in silence — so anything that offers a
    written file as a way to re-run the campaign has to prove first that the file
    carries all of it.
    """

    def test_a_plain_spec_is_complete(self):
        spec = spec_from_dict({**MINIMAL, "budget": 17, "channels": [3, 4],
                               "two_phase": True})
        assert spec_toml_completeness(spec).complete

    def test_an_untouched_spec_is_complete(self):
        assert spec_toml_completeness(spec_from_dict(MINIMAL)).complete

    def test_a_composition_spec_without_declared_axes_is_not_representable(self):
        """A ``build_targets`` callable and no axes cannot be written.

        The file would reload with no formulation *and* no vol_params, so
        ``resolved_vol_params()`` would read its axes as raw µL volumes. Declaring
        the axes is what makes the same campaign launchable — see
        ``TestCompositionRoundTrip``.
        """
        spec = spec_from_dict(MINIMAL)
        spec.general_formulation = object()
        result = spec_toml_completeness(spec)
        assert not result.complete
        assert result.missing == ("general_formulation",)
        assert "general_formulation" in result.explain()

    @pytest.mark.parametrize("field", ["prior_mean", "formulation", "run_plan",
                                       "piezo", "general_formulation"])
    def test_an_unrepresentable_object_is_reported_not_dropped(self, field):
        spec = spec_from_dict(MINIMAL)
        setattr(spec, field, object())
        assert field in spec_toml_completeness(spec).missing

    def test_a_spec_with_seed_observations_is_complete(self):
        spec = spec_from_dict(MINIMAL)
        spec.seed_observations = (({"a": 0.5}, 0.7),)
        assert spec_toml_completeness(spec).complete

    def test_an_explicitly_disabled_gate_is_not_silently_re_enabled(self):
        """``rh_stability_pct = None`` switches the RH gate off.

        The writer used to drop the ``None`` — testing for it *before* comparing
        against the default — so the file reloaded with the gate back ON. It is
        written down now, and this asserts the round trip rather than a refusal.
        """
        spec = spec_from_dict(MINIMAL)
        spec.rh_stability_pct = None
        assert spec_toml_completeness(spec).complete
        assert spec_from_dict(spec_to_dict(spec)).rh_stability_pct is None

    def test_an_explicit_none_seed_survives_rather_than_reloading_as_42(self):
        spec = spec_from_dict(MINIMAL)
        spec.seed = None
        assert spec_from_dict(spec_to_dict(spec)).seed is None
        assert spec_toml_completeness(spec).complete

    def test_a_none_that_is_the_shipped_default_is_not_written_at_all(self):
        """Absence already says it; listing it would be noise in every file."""
        spec = spec_from_dict(MINIMAL)
        spec.pcb_name = None
        written = spec_to_dict(spec)
        assert "pcb_name" not in written
        assert "explicit_none" not in written

    def test_a_default_valued_unrepresentable_field_is_not_reported(self):
        """A spec that never set one has lost nothing by not writing it."""
        spec = spec_from_dict(MINIMAL)
        assert spec.prior_mean is None and spec.seed_observations == ()
        assert spec_toml_completeness(spec).missing == ()

    def test_a_value_toml_cannot_encode_is_reported_not_raised(self):
        spec = spec_from_dict(MINIMAL)
        spec.pcb_name = object()          # writable by the dict, not by TOML
        result = spec_toml_completeness(spec)
        assert not result.complete
        assert any("TOML" in r for r in result.reasons)

    def test_the_writers_ledger_of_explicit_nothings_is_not_read_as_a_field(self):
        """``explicit_none`` is a directive about fields, not a field."""
        with pytest.raises(SpecLoadError, match="unknown field"):
            spec_from_dict({**MINIMAL, "explicit_nonee": ["seed"]})
        with pytest.raises(SpecLoadError, match="unknown field"):
            spec_from_dict({**MINIMAL, "explicit_none": ["sed"]})

    def test_a_field_both_valued_and_nulled_is_refused_not_resolved(self):
        with pytest.raises(SpecLoadError, match="two things about the same field"):
            spec_from_dict({**MINIMAL, "seed": 7, "explicit_none": ["seed"]})

    def test_writing_and_reloading_a_complete_spec_gives_the_same_campaign(
        self, tmp_path
    ):
        original = spec_from_dict({**MINIMAL, "budget": 17, "channels": [3, 4],
                                   "vol_params": ["a"], "time_scale": 0.0})
        path = write_campaign_spec_toml(original, tmp_path / "out" / "spec.toml")
        reloaded = load_campaign_spec(path)

        assert path.exists()
        assert (reloaded.budget, reloaded.channels, reloaded.vol_params) == (
            17, (3, 4), ("a",))
        assert reloaded.time_scale == 0.0


# ── The three fields the Live BO panel sets (S5.K) ───────────────────────────

class TestPriorMeanRoundTrip:
    """A callable cannot be written; the *name* of a built-in one can."""

    def test_a_builtin_prior_mean_round_trips_by_name(self):
        from softae.optimizers.prior_means import linear_demo

        spec = spec_from_dict(MINIMAL)
        spec.prior_mean = linear_demo

        assert spec_to_dict(spec)["prior_mean"] == "linear_demo"
        assert spec_from_dict(spec_to_dict(spec)).prior_mean is linear_demo
        assert spec_toml_completeness(spec).complete

    def test_an_unregistered_callable_is_reported_rather_than_named(self):
        spec = spec_from_dict(MINIMAL)
        spec.prior_mean = lambda params: 0.0
        result = spec_toml_completeness(spec)
        assert not result.complete
        assert "prior_mean" in result.missing

    def test_an_unknown_prior_mean_name_is_refused_with_the_known_ones(self):
        with pytest.raises(SpecLoadError, match="unknown prior mean"):
            spec_from_dict({**MINIMAL, "prior_mean": "quadratic"})

    def test_every_offered_choice_is_a_name_a_file_can_carry(self):
        """A picker label with no registry key behind it refuses its own launch."""
        from softae.optimizers.prior_means import PRIOR_MEAN_CHOICES, PRIOR_MEANS

        keys = [key for _, key in PRIOR_MEAN_CHOICES if key]
        assert keys and all(key in PRIOR_MEANS for key in keys)


class TestSeedObservationsRoundTrip:
    def test_seed_observations_round_trip_as_params_and_value(self):
        spec = spec_from_dict(MINIMAL)
        spec.seed_observations = (({"a": 0.5}, 0.7), ({"a": 0.25}, -1.5))

        reloaded = spec_from_dict(spec_to_dict(spec))

        assert reloaded.seed_observations == (({"a": 0.5}, 0.7),
                                              ({"a": 0.25}, -1.5))

    def test_a_malformed_observation_is_refused_not_dropped(self):
        with pytest.raises(SpecLoadError, match="needs a 'value'"):
            spec_from_dict({**MINIMAL,
                            "seed_observations": [{"params": {"a": 1.0}}]})


class TestCompositionRoundTrip:
    """The headline mode of the Live BO tab, and the point of the whole step.

    A composition campaign is described by declared axes plus stock **names**;
    the solver's callable is derived from the axes and the stocks are resolved
    from the shared solution catalog. So the file carries the campaign, and
    ``spec_toml_completeness`` says so — which is what lets the tab offer the
    launch instead of refusing it.
    """

    @staticmethod
    def _catalogs(monkeypatch):
        """Two stocks, in a catalog that exists only for this test."""
        import softae.core.campaign_spec_fields as fields
        from softae.core.formulation import (
            ChemicalCatalog,
            Solution,
            SolutionCatalog,
        )

        sol = SolutionCatalog()
        sol.add(Solution(name="PEO stock"))
        sol.add(Solution(name="LiCl stock"))
        chem = ChemicalCatalog()
        monkeypatch.setattr(fields, "catalogs", lambda: (chem, sol))
        return chem, sol

    @staticmethod
    def _spec(chem, sol):
        from softae.core.autonomous_wiring import CampaignSpec, GeneralFormulation
        from softae.core.composition_axes import (
            CompositionAxis,
            axes_parameter_space,
        )

        axes = (CompositionAxis(kind="molar_ratio", a="EO", b="Li",
                                low=5.0, high=40.0),
                CompositionAxis(kind="dried_fraction", a="SiO2",
                                low=0.1, high=0.1))
        return CampaignSpec(
            name="phase_map",
            channels=(2, 4),
            parameter_space=axes_parameter_space(axes),
            general_formulation=GeneralFormulation(
                stocks={"PEO stock": sol.get("PEO stock"),
                        "LiCl stock": sol.get("LiCl stock")},
                catalog=chem,
                pump_assignment={"PEO stock": 0, "LiCl stock": 1},
                target_deposition_uL=6.0,
                axes=axes,
            ),
        )

    def test_a_composition_spec_is_complete_and_can_therefore_be_launched(
        self, monkeypatch
    ):
        chem, sol = self._catalogs(monkeypatch)
        assert spec_toml_completeness(self._spec(chem, sol)).complete

    def test_a_composition_spec_round_trips_with_its_axes_intact(self, monkeypatch):
        chem, sol = self._catalogs(monkeypatch)
        original = self._spec(chem, sol)

        reloaded = spec_from_dict(spec_to_dict(original))
        gf = reloaded.general_formulation

        assert gf is not None
        assert gf.axes == original.general_formulation.axes
        assert sorted(gf.stocks) == ["LiCl stock", "PEO stock"]
        assert gf.pump_assignment == {"PEO stock": 0, "LiCl stock": 1}
        assert gf.target_deposition_uL == 6.0

    def test_the_reloaded_targets_are_the_axes_not_raw_volumes(self, monkeypatch):
        """The defect the refusal existed to prevent, asserted from the far side."""
        from softae.core.formulation import DriedFractionTarget, MolarRatioTarget

        chem, sol = self._catalogs(monkeypatch)
        reloaded = spec_from_dict(spec_to_dict(self._spec(chem, sol)))

        targets = reloaded.general_formulation.build_targets({"ratio_EO_Li": 22.0})

        assert isinstance(targets[0], MolarRatioTarget)
        assert targets[0].value == 22.0
        assert isinstance(targets[1], DriedFractionTarget)
        assert targets[1].value == 0.1        # the pinned axis, still pinned
        assert reloaded.vol_params == ()      # never mistaken for µL params

    def test_a_stock_the_catalog_does_not_know_is_refused_with_the_name(
        self, monkeypatch
    ):
        """Resolving is what makes the names meaningful; an unresolvable one is
        a campaign whose composition cannot be solved, so it must not load."""
        self._catalogs(monkeypatch)
        with pytest.raises(SpecLoadError, match="not in the solution catalog"):
            spec_from_dict({**MINIMAL, "general_formulation": {
                "stocks": ["Unobtainium"],
                "pump_assignment": {"Unobtainium": 0},
                "target_deposition_uL": 6.0,
                "axes": [{"kind": "concentration", "a": "X", "b": "",
                          "low": 0.1, "high": 0.9, "basis": "volume"}],
            }})

    def test_an_axis_missing_a_key_is_refused_rather_than_defaulted(
        self, monkeypatch
    ):
        """An omitted ``basis`` or ``low`` would search a different composition."""
        self._catalogs(monkeypatch)
        with pytest.raises(SpecLoadError, match="missing"):
            spec_from_dict({**MINIMAL, "general_formulation": {
                "stocks": ["PEO stock"],
                "pump_assignment": {"PEO stock": 0},
                "target_deposition_uL": 6.0,
                "axes": [{"kind": "concentration", "a": "X", "low": 0.1}],
            }})

    def test_a_context_with_no_axes_and_no_targets_cannot_be_built(self):
        from softae.core.autonomous_wiring import GeneralFormulation

        with pytest.raises(ValueError, match="axes"):
            GeneralFormulation(stocks={}, catalog=None, pump_assignment={},
                               target_deposition_uL=6.0)

    def test_axes_plus_a_supplied_callable_is_not_written_as_if_they_agreed(
        self, monkeypatch
    ):
        """Nothing can compare two callables, so "both" is unwritable.

        Writing the axes would produce a file whose targets are whatever the axes
        say — which is only the same campaign if the supplied callable happened to
        compute that. Assuming it did is the silent difference this whole module
        exists to refuse.
        """
        from softae.core.composition_axes import CompositionAxis

        chem, sol = self._catalogs(monkeypatch)
        spec = self._spec(chem, sol)
        spec.general_formulation.build_targets = lambda params: []
        spec.general_formulation.axes_define_targets = False
        spec.general_formulation.axes = (
            CompositionAxis(kind="concentration", a="X", low=0.1, high=0.9),)

        result = spec_toml_completeness(spec)

        assert not result.complete
        assert "general_formulation" in result.missing


# ── CLI ──────────────────────────────────────────────────────────────────────

DEMO = """
name = "cli_test"
channels = [21, 22]
pcb_name = "SoftAE_EIS_4Stripe"
budget = 2
two_phase = true
vol_params = ["vol_p0", "vol_p1"]
pump_ids = [0, 1]
time_scale = 0.0

[parameter_space.vol_p0]
type = "float"
low = 5.0
high = 30.0

[parameter_space.vol_p1]
type = "float"
low = 5.0
high = 30.0
"""


class TestCLI:
    def test_check_parses_and_projects_without_running(self, tmp_path, capsys):
        rc = cli.main(["check", str(_write(tmp_path, DEMO))])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "cli_test" in out
        assert "per iteration" in out
        assert "sooner" in out          # bound, not an ETA

    def test_a_bad_spec_exits_with_a_usage_code(self, tmp_path, capsys):
        rc = cli.main(["check", str(_write(tmp_path, 'name = "x"'))])
        assert rc == cli.EXIT_USAGE
        assert "Spec error" in capsys.readouterr().err

    def test_run_executes_the_campaign_end_to_end(self, tmp_path, capsys):
        rc = cli.main([
            "run", str(_write(tmp_path, DEMO)), "--mock", "--yes", "--head-up",
            "--re-untied", "--project", str(tmp_path / "proj"),
        ])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "head registered as raised" in out
        assert "STOPPED: 2 trial(s)" in out
        # The digest is on the live run path, and `--yes` carries it. This is
        # also the positive control for the declined case below: the gate lets a
        # run through, so an EXIT_DECLINED there is the refusal and not the
        # branch always returning 3.
        assert "FINAL CHECK" in out

    def test_head_position_must_be_stated_not_assumed(self, tmp_path, capsys,
                                                      monkeypatch):
        """A wrong head belief costs one wrong flip; it is never guessed."""
        monkeypatch.setattr(cli.sys, "stdin", None)
        rc = cli.main(["run", str(_write(tmp_path, DEMO)), "--mock", "--yes",
                       "--project", str(tmp_path / "proj")])

        assert rc == cli.EXIT_DECLINED
        assert "Head position unknown" in capsys.readouterr().out

    @pytest.mark.parametrize("flag,head,is_up", [("--head-up", "up", True),
                                                 ("--head-down", "down", False)])
    def test_run_records_the_head_registration_in_the_event_stream(
            self, tmp_path, flag, head, is_up):
        """The flag the run was given is reconstructable from its transcript.

        Every conditional head flip the campaign makes is decided against this
        belief, and rung 3c's diagnosis could not tell which flag it had
        (gui_reclaim_after_campaign.md §4, H2). The two cases are each other's
        control: a record that ignored the flag passes at most one of them.
        """
        import json

        rc = cli.main(["run", str(_write(tmp_path, DEMO)), "--mock", "--yes", flag,
                       "--re-untied", "--project", str(tmp_path / "proj")])
        assert rc == cli.EXIT_OK

        streams = list((tmp_path / "proj").rglob("events.jsonl"))
        assert len(streams) == 1
        records = [json.loads(line) for line in
                   streams[0].read_text(encoding="utf-8").splitlines()]
        types = [r["type"] for r in records]
        assert types.count(cli.HEAD_REGISTERED) == 1
        # Directly after `run_started`: the belief the run *started* from.
        assert types.index(cli.HEAD_REGISTERED) == types.index("run_started") + 1
        rec = records[types.index(cli.HEAD_REGISTERED)]
        assert rec["head"] == head and rec["is_up"] is is_up
        assert rec["source"] == flag
        assert rec["applied"] is True
        # A flag without a terminal pre-dates the prime, so none is attempted,
        # and the record says so.
        assert rec["line_prime"] == "skipped_answer_precedes_prime"
        assert "seq" not in rec          # the narrator's counter is not ours

    def test_head_registration_from_the_prompt_says_so(self, monkeypatch):
        from types import SimpleNamespace

        class _Tty:
            def isatty(self):
                return True

        class _Syringe:
            def set_head_state(self, is_up):
                self.is_up = is_up

        syringe = _Syringe()
        manager = SimpleNamespace(get=lambda name: syringe)
        monkeypatch.setattr(cli.sys, "stdin", _Tty())
        monkeypatch.setattr("builtins.input", lambda _prompt: "n")

        head = cli._register_head_state(
            manager, SimpleNamespace(head_up=False, head_down=False))

        # This stand-in syringe cannot prime, and the record says so.
        assert head == {"head": "down", "is_up": False, "source": "prompt",
                        "applied": True, "line_prime": "unsupported"}
        assert syringe.is_up is False

    def test_head_registration_that_cannot_be_written_does_not_raise(
            self, tmp_path, capsys):
        missing = tmp_path / "no" / "such" / "run"
        cli._record_head_registration(missing, {"head": "up"})
        assert "could not record the head registration" in capsys.readouterr().out

    def test_resume_is_an_alias_for_run_resume(self, tmp_path):
        args = cli.build_parser().parse_args(
            ["resume", str(_write(tmp_path, DEMO)),
             "--project", str(tmp_path / "proj")])
        assert args.command == "resume"

    def test_the_parser_rejects_contradictory_head_flags(self, tmp_path):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(
                ["run", "s.toml", "--project", "p",
                 "--head-up", "--head-down"])

    def test_running_without_a_project_is_refused_by_the_parser(self, tmp_path):
        """A run with no store records nothing and cannot be resumed.

        The measurements, the checkpoint and the run directory all live in the
        DataStore, so `--project` is not bookkeeping — it is where the campaign's
        evidence goes. It used to be optional, and a run started without it did
        the physical work and kept none of it.
        """
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["run", "s.toml", "--mock"])
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["resume", "s.toml"])

    def test_check_still_runs_without_a_project_because_it_runs_nothing(self,
                                                                        tmp_path):
        args = cli.build_parser().parse_args(["check", "s.toml"])
        assert args.project is None

    @pytest.mark.parametrize("argv_prefix", [[], ["-v"]])
    def test_campaign_main_configures_logging_at_config_level(
        self, tmp_path, monkeypatch, argv_prefix
    ):
        """This entry point used to configure nothing, so it printed every level.

        Without `configure_logging` a headless campaign inherits structlog's
        default `PrintLogger`, and the RH controller's `rh_duty_sent` DEBUG line
        — one per control update — buries the run's own reporting for hours. The
        two parametrized cases are each other's control: an unpatched or
        never-called `configure_logging` records nothing at all, so neither
        `[False]` nor `[True]` can pass by accident.
        """
        calls: list[bool] = []
        monkeypatch.setattr(cli, "configure_logging", calls.append)

        rc = cli.main(argv_prefix + ["check", str(_write(tmp_path, DEMO))])

        assert rc == cli.EXIT_OK
        assert calls == [bool(argv_prefix)]

    def test_verbose_is_accepted_after_the_subcommand_too(self, tmp_path):
        """`softae-campaign check -v spec` is the spelling operators type."""
        args = cli.build_parser().parse_args(["check", "s.toml", "-v"])
        assert getattr(args, "verbose", False) is True


class TestHeadlessPurgeAttachment:
    """The headless path must purge, or must not bill for purging (T5.4).

    `attach_purge_scheduler` used to be called only from `gui/main_window.py`,
    so a headless campaign resolved a `NullPurgeRunner` and never purged — while
    the CLI's projection billed `purge_uL_per_day` to the runway regardless.
    """

    def test_the_headless_path_resolves_a_real_purge_runner(self, tmp_path):
        from softae.core.autonomous_wiring import _resolve_purge_runner
        from softae.core.purge_runner import NullPurgeRunner
        from softae.drivers.mock_factory import create_mock_manager

        manager = create_mock_manager(config={})
        cli._attach_purge(manager, None)
        runner = _resolve_purge_runner(manager)

        assert not isinstance(runner, NullPurgeRunner)
        assert runner.performs_purges is True

    def test_a_disabled_schedule_attaches_nothing(self, monkeypatch):
        """`[purge] enabled = false` bills nothing, so it must stand up nothing."""
        from softae.core import purge as purge_mod
        from softae.drivers.mock_factory import create_mock_manager

        monkeypatch.setattr(
            purge_mod, "load_purge_settings",
            lambda store=None: purge_mod.PurgeSettings(enabled=False))
        manager = create_mock_manager(config={})

        assert cli._attach_purge(manager, None) is None
        assert cli._purge_is_attached(manager) is False

    def test_an_unattached_purge_is_not_billed_to_the_runway(self, monkeypatch):
        """The projection reads attachment reality, not the configured rate."""
        seen = {}

        def _fake_project(spec, *, catalog, ledger=None, purge_uL_per_day=None):
            seen["purge"] = purge_uL_per_day
            raise RuntimeError("stop here — only the argument is under test")

        import softae.core.preflight as preflight
        from softae.drivers.mock_factory import create_mock_manager

        monkeypatch.setattr(preflight, "project_campaign", _fake_project)
        manager = create_mock_manager(config={})  # nothing attached

        cli._project(spec_from_dict(MINIMAL), manager, assume_yes=True)

        assert seen["purge"] == {}

    def test_an_attached_purge_is_billed_to_the_runway(self, monkeypatch):
        """Positive control: the empty bill above is attachment, not a no-op."""
        seen = {}

        def _fake_project(spec, *, catalog, ledger=None, purge_uL_per_day=None):
            seen["purge"] = purge_uL_per_day
            raise RuntimeError("stop here — only the argument is under test")

        import softae.core.preflight as preflight
        from softae.drivers.mock_factory import create_mock_manager

        monkeypatch.setattr(preflight, "project_campaign", _fake_project)
        manager = create_mock_manager(config={})
        cli._attach_purge(manager, None)

        cli._project(spec_from_dict(MINIMAL), manager, assume_yes=True)

        assert seen["purge"], "an attached scheduler must bill its consumption"

    def test_check_attaches_so_it_projects_the_run_it_describes(self, tmp_path,
                                                                capsys):
        rc = cli.main(["check", str(_write(tmp_path, DEMO))])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "not attached" not in out


class TestCalibrationAdvisory:
    """Preflight names uncommissioned channels — and never stops for them."""

    def test_check_reports_calibration_state_for_the_declared_channels(
            self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            "softae.analysis.eis.calibration.load_calibration",
            lambda *a, **k: None)

        rc = cli.main(["check", str(_write(tmp_path, DEMO))])
        out = capsys.readouterr().out

        # No calibration loads for the configured fixture, which the Final Check
        # blocks on (ruling Q4), so `check` exits 3 (ruling 2026-12-09). The
        # advisory below still stops nothing; the exit is the digest's block.
        assert "[BLOCK] [eis.fixture] fixture_id" in out
        assert rc == cli.EXIT_DECLINED
        assert "EIS calibration [advisory]" in out
        assert "uncalibrated channels: 21, 22" in out

    def test_the_advisory_says_it_is_advisory_and_returns_ok(self, tmp_path,
                                                             capsys):
        rc = cli.main(["check", str(_write(tmp_path, DEMO))])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "[advisory]" in out

    def test_a_measured_channel_is_not_reported_as_uncalibrated(self, capsys,
                                                                monkeypatch):
        from softae.analysis.eis.calibration import CalibrationSet

        monkeypatch.setattr(
            "softae.analysis.eis.calibration.resolve_calibration",
            lambda *a, **k: CalibrationSet(fixture_id="default",
                                           channels_measured=(21,),
                                           channels_assumed=(22,)))

        cli._calibration_advisory(
            spec_from_dict({**MINIMAL, "channels": [21, 22]}))
        out = capsys.readouterr().out

        assert "uncalibrated channels" not in out
        assert "22" in out          # named as inheriting, not as measured

    def test_an_unreadable_calibration_never_breaks_preflight(self, capsys,
                                                              monkeypatch):
        def _boom(*_a, **_k):
            raise RuntimeError("calibration store is on fire")

        monkeypatch.setattr(
            "softae.analysis.eis.calibration.resolve_calibration", _boom)

        cli._calibration_advisory(spec_from_dict(MINIMAL))

        assert "calibration state unavailable" in capsys.readouterr().out


class TestFinalCheckDigest:
    """The launch page: what the spec intends beside what the bench holds (D7).

    `run` shows it and gates on the answer; `check` shows it and asks nothing,
    because `check` connects to nothing and so has no launch to decline.
    """

    @staticmethod
    def _isolated_rig(monkeypatch, tmp_path):
        """A real-rig branch whose lock is a tmp file, never the operator's.

        Two patches, and both are load-bearing. `rig_is_simulated -> False` is
        what makes `_cmd_run` actually take a claim, so the release below is a
        fact rather than a vacuous truth about a claim never taken. Moving
        `DEFAULT_SCOPE` is what keeps that off ``~/.softae/rig.lock`` — asking
        the real one would read, and could clear, a live experiment's claim.
        The import first binds the genuine `rig_is_simulated` into
        `autonomous_wiring` before the patch, per `test_campaign_liveness_guard`.
        """
        import softae.core.autonomous_wiring  # noqa: F401 — bind the real one
        from softae.core import run_lock as rl

        monkeypatch.setattr(rl, "DEFAULT_SCOPE", tmp_path / "rig_scope")
        monkeypatch.setattr(rl, "rig_is_simulated", lambda _m: False)
        return rl

    def test_campaign_run_declined_digest_returns_exit_declined(
        self, tmp_path, capsys, monkeypatch
    ):
        """A declined digest starts nothing and hands the rig claim back."""
        rl = self._isolated_rig(monkeypatch, tmp_path)
        started = []
        monkeypatch.setattr("softae.core.autonomous_wiring."
                            "run_autonomous_campaign",
                            lambda *a, **k: started.append(1))

        asked = {}

        def _decline(digest, **_kw):
            # Read inside the prompt, which is the only moment the claim is both
            # taken and still held; afterwards either answer looks identical.
            asked["held"] = rl.lock_path().exists()
            asked["digest"] = digest
            return False

        monkeypatch.setattr("softae.core.final_check.confirm_final_check",
                            _decline)

        rc = cli.main(["run", str(_write(tmp_path, DEMO)), "--mock", "--head-up",
                       "--re-untied", "--project", str(tmp_path / "proj")])
        out = capsys.readouterr().out

        # Reached the digest at all — without this, an earlier gate returning
        # EXIT_DECLINED would pass this test for the wrong reason.
        assert asked, "the digest gate was never reached"
        assert rc == cli.EXIT_DECLINED
        assert "FINAL CHECK" in out
        assert not started, "a declined launch must not start the campaign"
        assert asked["held"] is True, "the claim was never taken"
        assert not rl.lock_path().exists(), "the claim outlived the refusal"

    def test_campaign_check_prints_digest_without_prompting(self, tmp_path,
                                                            capsys, monkeypatch):
        """`check` renders the page and asks nothing; absence reads as unchecked."""
        def _never_ask(*_a, **_k):
            raise AssertionError("`check` runs nothing, so it asks nothing")

        monkeypatch.setattr("softae.core.final_check.confirm_final_check",
                            _never_ask)
        monkeypatch.setattr("builtins.input", _never_ask)

        rc = cli.main(["check", str(_write(tmp_path, DEMO))])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "FINAL CHECK" in out
        # No `--project`, so no store — and the board must say so rather than
        # report the wells it could not read as free.
        assert "NOT CHECKED" in out

    def test_check_digest_reads_the_store_when_a_project_is_given(
        self, tmp_path, capsys
    ):
        """The negative control for the line above: with a store it is checked.

        Without this, `NOT CHECKED` could be the only thing `check` ever prints
        and the test above would still pass.
        """
        rc = cli.main(["check", str(_write(tmp_path, DEMO)),
                       "--project", str(tmp_path / "proj")])
        out = capsys.readouterr().out

        assert rc == cli.EXIT_OK
        assert "NOT CHECKED" not in out
        assert "board id" in out

    def test_a_missing_task_catalog_costs_the_projection_not_the_launch(
        self, monkeypatch
    ):
        """`_task_catalog_or_none` is the soft half; `_project` keeps the hard one."""
        monkeypatch.setattr("softae.core.task_catalog.TaskCatalog.load_toml",
                            lambda *a, **k: (_ for _ in ()).throw(
                                RuntimeError("catalog is unreadable")))

        assert cli._task_catalog_or_none() is None


class TestProjectGivenButBlank:
    """``--project ""`` / ``"   "`` is refused (exit 2) before the spec, the manager,
    the rig peek, the claim, any prompt and any store, on every subcommand that
    takes it. ``check`` with no ``--project`` still means "no store, unchecked"."""

    @staticmethod
    def _never_past_the_check(monkeypatch):
        from softae.core import run_lock
        from softae.drivers import factory, mock_factory

        # The text must not name the option: `main`'s `except Exception` prints it,
        # and the stderr assertion would then pass on the stub's line.
        def _never(*_a, **_k):
            raise AssertionError("reached past the front door")
        monkeypatch.setattr(cli, "load_campaign_spec", _never)
        monkeypatch.setattr(factory, "create_manager", _never)
        monkeypatch.setattr(mock_factory, "create_mock_manager", _never)
        monkeypatch.setattr(run_lock, "foreign_run_lock", _never)
        monkeypatch.setattr(run_lock, "held_run_lock", _never)
        monkeypatch.setattr("builtins.input", _never)

    @staticmethod
    def _assert_refused(code, paths, default, tmp_path, err, value):
        lines = [ln for ln in err.splitlines() if ln.strip()]
        assert code == cli.EXIT_USAGE
        assert len(lines) == 1, lines
        assert lines[0].startswith(f"--project {value!r}: given but empty"), lines
        assert paths == []
        assert not default.exists()
        assert not (tmp_path / "db").exists()

    def _refused(self, tmp_path, monkeypatch, capsys, argv):
        self._never_past_the_check(monkeypatch)
        default, paths = install_store_guard(monkeypatch, tmp_path)
        code = exit_code(cli.main, argv)
        self._assert_refused(code, paths, default, tmp_path,
                             capsys.readouterr().err, value=argv[-1])

    @pytest.mark.parametrize("value", EMPTY_VALUES)
    def test_campaign_run_project_empty_refused_before_manager_and_claim(
            self, tmp_path, monkeypatch, capsys, value):
        spec = str(_write(tmp_path, DEMO))
        self._refused(tmp_path, monkeypatch, capsys,
                      ["run", spec, "--yes", "--head-up", "--project", value])

    @pytest.mark.parametrize("value", EMPTY_VALUES)
    def test_campaign_resume_project_empty_refused(self, tmp_path, monkeypatch,
                                                   capsys, value):
        spec = str(_write(tmp_path, DEMO))
        self._refused(tmp_path, monkeypatch, capsys,
                      ["resume", spec, "--yes", "--head-up", "--project", value])

    @pytest.mark.parametrize("value", EMPTY_VALUES)
    def test_campaign_check_project_empty_refused_not_read_as_absent(
            self, tmp_path, monkeypatch, capsys, value):
        spec = str(_write(tmp_path, DEMO))
        self._refused(tmp_path, monkeypatch, capsys,
                      ["check", spec, "--project", value])

    def test_campaign_run_store_backstop_blank_raises_and_releases_claim(
            self, tmp_path, monkeypatch):
        """A direct ``_cmd_run`` caller bypasses ``main``: the store site raises
        rather than building a store in the current directory, and the claim
        taken just above it is handed back."""
        import argparse

        from softae.core import run_lock
        from softae.core.project_arg import BlankProjectError

        default, paths = install_store_guard(monkeypatch, tmp_path)
        monkeypatch.setattr(run_lock, "foreign_run_lock", lambda: None)
        released = []

        class _Claim:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                released.append(True)

        monkeypatch.setattr(run_lock, "held_run_lock", lambda **_k: _Claim())
        monkeypatch.setattr(run_lock, "rig_is_simulated", lambda _m: False)
        args = argparse.Namespace(spec=str(_write(tmp_path, DEMO)), project="  ",
                                  mock=True, resume=False, yes=True)
        with pytest.raises(BlankProjectError, match="--project"):
            cli._cmd_run(args)
        assert released == [True]
        assert paths == []
        assert not default.exists()
        assert not (tmp_path / "db").exists()


class TestMockIntoProduction:
    """``run --mock`` / ``resume --mock`` naming the production store is refused (exit
    2) before the spec, the manager, the rig peek, the claim, any prompt and any store.

    ``install_store_guard`` points ``[data] project_dir`` at ``tmp_path/default``, so
    "production" in these tests is that directory and nothing real is ever named.
    """

    _never_past_the_check = staticmethod(TestProjectGivenButBlank._never_past_the_check)

    def _refused(self, tmp_path, monkeypatch, capsys, argv, *, make_default=False):
        self._never_past_the_check(monkeypatch)
        default, paths = install_store_guard(monkeypatch, tmp_path)
        if make_default:
            default.mkdir()
        code = exit_code(cli.main, argv)
        lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
        assert code == cli.EXIT_USAGE
        assert len(lines) == 1, lines
        assert lines[0].startswith("--mock --project "), lines
        assert paths == []
        assert not (default / "db").exists()
        assert not (tmp_path / "db").exists()
        return default, lines[0]

    @staticmethod
    def _reached_manager(tmp_path, monkeypatch, capsys, argv):
        """Run *argv* with a sentinel manager factory; ``True`` when it was reached.

        The spec is loaded for real: reaching the factory proves dispatch got past
        every check ``main`` makes, and the sentinel stops before any store opens.
        """
        from softae.drivers import factory

        reached: list[bool] = []

        def _sentinel(*, mock):
            reached.append(mock)
            raise RuntimeError("sentinel manager")
        monkeypatch.setattr(factory, "create_manager", _sentinel)
        _, paths = install_store_guard(monkeypatch, tmp_path)
        code = exit_code(cli.main, argv)
        assert code == cli.EXIT_FAILED
        assert "sentinel manager" in capsys.readouterr().err
        assert paths == []
        return reached

    def test_campaign_run_mock_production_project_refused_before_spec_manager_and_claim(
            self, tmp_path, monkeypatch, capsys):
        spec = str(_write(tmp_path, DEMO))
        default = tmp_path / "default"
        _, line = self._refused(
            tmp_path, monkeypatch, capsys,
            ["run", spec, "--mock", "--yes", "--head-up", "--project", str(default)])
        assert line == (
            f"--mock --project {default}: that is the production store "
            "([data] project_dir); a simulated campaign would write rows there that "
            f"nothing marks as simulated. Use --project {default / 'mock'}.")
        assert not default.exists()

    def test_campaign_run_mock_production_project_existing_refused(
            self, tmp_path, monkeypatch, capsys):
        """The ``samefile`` branch: the production store already exists on disk."""
        spec = str(_write(tmp_path, DEMO))
        self._refused(tmp_path, monkeypatch, capsys,
                      ["run", spec, "--mock", "--yes", "--head-up",
                       "--project", str(tmp_path / "default")], make_default=True)

    @pytest.mark.parametrize("make_default", [True, False], ids=["exists", "absent"])
    @pytest.mark.parametrize("form", [
        "relative", "dot_relative", "trailing_sep",
        pytest.param("upper_case", marks=pytest.mark.skipif(
            sys.platform != "win32", reason="case-insensitive paths are Windows")),
    ])
    def test_campaign_run_mock_production_other_spelling_refused(
            self, tmp_path, monkeypatch, capsys, form, make_default):
        """``install_store_guard`` changes into ``tmp_path``, so ``default`` is the
        production store spelled relative to the current directory."""
        spec = str(_write(tmp_path, DEMO))
        given = {"relative": "default",
                 "dot_relative": os.path.join(".", "default"),
                 "trailing_sep": str(tmp_path / "default") + os.sep,
                 "upper_case": str(tmp_path / "default").upper()}[form]
        self._refused(tmp_path, monkeypatch, capsys,
                      ["run", spec, "--mock", "--yes", "--head-up", "--project", given],
                      make_default=make_default)

    def test_campaign_resume_mock_production_project_refused(
            self, tmp_path, monkeypatch, capsys):
        spec = str(_write(tmp_path, DEMO))
        self._refused(tmp_path, monkeypatch, capsys,
                      ["resume", spec, "--mock", "--yes", "--head-up",
                       "--project", str(tmp_path / "default")])

    def test_campaign_run_mock_production_unreadable_refused(
            self, tmp_path, monkeypatch, capsys):
        """"Could not check" must not read as "not production"."""
        from softae.config import loader

        spec = str(_write(tmp_path, DEMO))
        self._never_past_the_check(monkeypatch)
        install_store_guard(monkeypatch, tmp_path)

        def _unreadable():
            raise OSError("config unreadable")
        monkeypatch.setattr(loader, "data_project_dir", _unreadable)
        code = exit_code(cli.main, ["run", spec, "--mock", "--yes", "--head-up",
                                    "--project", str(tmp_path / "elsewhere")])
        lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
        assert code == cli.EXIT_USAGE
        assert len(lines) == 1, lines
        assert lines[0].startswith(f"--mock --project {tmp_path / 'elsewhere'}: "
                                   "[data] project_dir could not be read"), lines
        assert "config unreadable" in lines[0]
        assert not (tmp_path / "elsewhere").exists()

    def test_campaign_run_mock_production_comparison_failure_refused_with_own_line(
            self, tmp_path, monkeypatch, capsys):
        """The production path was read; comparing it failed. Still refused, and
        the line says the comparison failed rather than that the config was
        unreadable."""
        from softae.core import project_arg

        spec = str(_write(tmp_path, DEMO))
        self._never_past_the_check(monkeypatch)
        install_store_guard(monkeypatch, tmp_path)

        def _incomparable(a, b):
            raise OSError("cannot compare")
        monkeypatch.setattr(project_arg, "same_project", _incomparable)
        elsewhere = tmp_path / "elsewhere"
        code = exit_code(cli.main, ["run", spec, "--mock", "--yes", "--head-up",
                                    "--project", str(elsewhere)])
        lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
        assert code == cli.EXIT_USAGE
        assert len(lines) == 1, lines
        assert lines[0].startswith(
            f"--mock --project {elsewhere}: could not be compared with the "
            f"production store ([data] project_dir {tmp_path / 'default'})"), lines
        assert "cannot compare" in lines[0]
        assert "could not be read" not in lines[0]
        assert lines[0].endswith("refused rather than assumed."), lines
        assert not elsewhere.exists()

    def test_campaign_run_mock_mock_subdirectory_allowed(
            self, tmp_path, monkeypatch, capsys):
        spec = str(_write(tmp_path, DEMO))
        reached = self._reached_manager(
            tmp_path, monkeypatch, capsys,
            ["run", spec, "--mock", "--yes", "--head-up",
             "--project", str(tmp_path / "default" / "mock")])
        assert reached == [True]

    def test_campaign_run_mock_unrelated_project_allowed(
            self, tmp_path, monkeypatch, capsys):
        spec = str(_write(tmp_path, DEMO))
        reached = self._reached_manager(
            tmp_path, monkeypatch, capsys,
            ["run", spec, "--mock", "--yes", "--head-up",
             "--project", str(tmp_path / "elsewhere")])
        assert reached == [True]

    def test_campaign_run_real_production_project_not_refused(
            self, tmp_path, monkeypatch, capsys):
        """The rule is about simulated rows in the production store; a real run
        belongs there."""
        spec = str(_write(tmp_path, DEMO))
        reached = self._reached_manager(
            tmp_path, monkeypatch, capsys,
            ["run", spec, "--yes", "--head-up", "--project", str(tmp_path / "default")])
        assert reached == [False]


class TestSafeDefaults:
    def test_confirm_refuses_without_a_terminal_rather_than_guessing(self,
                                                                     monkeypatch):
        """A cron-launched run that assumed 'yes' is the failure P6 must avoid."""
        monkeypatch.setattr(cli.sys, "stdin", None)
        assert cli._confirm("proceed?", assume_yes=False) is False

    def test_confirm_honours_pre_approval(self):
        assert cli._confirm("proceed?", assume_yes=True) is True

    def test_the_cli_passes_no_board_handlers(self):
        """Headless board gates must fall back to the safe built-in defaults.

        `on_board_exchange=None` cancels (a plate swap is physical and nobody is
        there); `on_board_check=None` resumes past used wells, never re-casting.
        """
        import inspect

        source = inspect.getsource(cli._cmd_run)
        assert "on_board_exchange=None" in source
        assert "on_board_check=None" in source
