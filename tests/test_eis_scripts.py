"""EIS sweep parameters and script generation (P2.3 / data trust).

Before this, an autonomous campaign's measurement step pointed at a temp-dir
``.mscr`` that **nothing on the campaign path ever wrote** — so it measured with
whatever some earlier HT or manual session left behind, while recording
``eis_preset`` in its metadata as though that preset had been applied.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from softae.core.eis_scripts import (
    DEFAULT_NPTS,
    EISParams,
    build_eis_scripts,
    mscr_path_for_channel,
)


@pytest.fixture(autouse=True)
def script_dir(monkeypatch, tmp_path) -> Path:
    """Keep every ``softae_ch{N}.mscr`` this file writes out of the real ``%TEMP%``.

    Those are the files a live GUI or campaign measures with, and three tests here
    write real builds into them. ``mscr_path_for_channel`` resolves
    ``tempfile.gettempdir()`` at call time, so one redirect moves every writer.
    """
    import tempfile

    redirected = tmp_path / "mscr"
    redirected.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(redirected))
    # The control: if the redirect did not take, stop before anything is written.
    assert Path(mscr_path_for_channel(1)).parent == redirected
    return redirected


class TestResolution:
    def test_preset_values_are_read_from_config(self):
        # Literals track [eis_presets.Standard]; last moved 2026-08-17 by the
        # mains-notch retune (npts 35 -> 34, f_lo 4000 -> 3912 mHz).
        p = EISParams.from_preset("Standard")
        assert p.npts == 34
        assert p.f_hi == 200_000
        assert p.f_lo_mHz == 3_912

    def test_explicit_overrides_beat_the_preset(self):
        p = EISParams.from_preset("Standard", npts=99)
        assert p.npts == 99
        assert p.f_hi == 200_000      # untouched keys still come from the preset

    def test_none_overrides_are_ignored(self):
        """An unset widget/field must not clobber a preset value with None."""
        expected = EISParams.from_preset("Standard").npts
        assert EISParams.from_preset("Standard", npts=None).npts == expected

    def test_unknown_preset_falls_back_to_defaults_without_raising(self):
        """A 3 a.m. campaign must not refuse to start over a preset typo."""
        assert EISParams.from_preset("NoSuchPreset").npts == DEFAULT_NPTS

    def test_no_preset_gives_defaults(self):
        assert EISParams.from_preset(None) == EISParams()

    def test_metadata_reports_what_was_actually_applied(self):
        """Provenance must describe the sweep that ran, not the one requested."""
        meta = EISParams.from_preset("NoSuchPreset").as_metadata()
        assert meta["eis_npts"] == DEFAULT_NPTS

    def test_canonical_longest_is_not_the_default_grid(self):
        """Guards the case-insensitivity tests below from being vacuous.

        If ``Longest`` ever resolved to the defaults, every "casing X equals
        canonical" assertion would pass whether the lookup worked or not.
        """
        canonical = EISParams.from_preset("Longest")
        assert canonical != EISParams()
        assert canonical.npts != DEFAULT_NPTS

    @pytest.mark.parametrize("spelling", ["longest", "LONGEST", "LoNgEst"])
    def test_preset_lookup_is_case_insensitive(self, spelling):
        """``softae-eis-validate --help`` tells operators to type ``longest``.

        A case miss used to log ``eis_preset_unknown`` and silently hand back
        the defaults — a grid that is not any registered preset.
        """
        assert EISParams.from_preset(spelling) == EISParams.from_preset("Longest")

    def test_default_preset_also_resolves_lowercased(self):
        assert EISParams.from_preset("quick") == EISParams.from_preset("Quick")

    def test_exact_case_still_resolves_unchanged(self):
        """The fast path: an exactly-spelled name must not be perturbed."""
        assert EISParams.from_preset("Standard").npts == 34
        assert EISParams.from_preset("Longest").f_lo_mHz == 228

    def test_a_genuinely_unknown_preset_still_warns(self, monkeypatch):
        """The casefold fallback must not swallow the typo warning."""
        import softae.core.eis_scripts as mod

        warnings: list[tuple] = []

        class _Recorder:
            def warning(self, event, **kw):
                warnings.append((event, kw))

            def __getattr__(self, name):
                return lambda *a, **kw: None

        monkeypatch.setattr(mod, "logger", _Recorder())

        assert mod.EISParams.from_preset("NoSuchPreset").npts == DEFAULT_NPTS
        assert ("eis_preset_unknown", {"preset": "NoSuchPreset"}) in warnings

        warnings.clear()
        mod.EISParams.from_preset("longest")
        assert warnings == []


class TestScriptBuilding:
    def test_writes_one_script_per_channel(self, script_dir):
        written = build_eis_scripts([1, 2, 3], EISParams())
        assert len(written) == 3
        for ch in (1, 2, 3):
            assert mscr_path_for_channel(ch) in written
        assert {p.name for p in script_dir.glob("*.mscr")} == {
            "softae_ch1.mscr", "softae_ch2.mscr", "softae_ch3.mscr"}

    def test_overwrites_a_stale_script(self, script_dir):
        """The whole point: last session's parameters must not survive."""
        path = mscr_path_for_channel(7)
        assert Path(path).parent == script_dir
        with open(path, "w") as fh:
            fh.write("STALE CONTENT FROM A PREVIOUS SESSION")

        build_eis_scripts([7], EISParams(npts=41))

        with open(path) as fh:
            assert "STALE" not in fh.read()

    def test_a_failing_channel_does_not_abort_the_rest(self, monkeypatch, script_dir):
        """Better to lose one channel's script than the whole campaign start."""
        import softae.drivers.mscr_library as lib

        real = lib.eis_run_mscrbuild

        def flaky(filename, mux_ch, **kw):
            if mux_ch == 2:
                raise OSError("disk full")
            return real(filename, mux_ch, **kw)

        monkeypatch.setattr(lib, "eis_run_mscrbuild", flaky)
        written = build_eis_scripts([1, 2, 3], EISParams())
        assert len(written) == 2
        assert all(Path(p).parent == script_dir for p in written)

    def test_params_reach_the_builder(self, monkeypatch):
        import softae.drivers.mscr_library as lib

        seen = {}
        monkeypatch.setattr(
            lib, "eis_run_mscrbuild",
            lambda filename, mux_ch, **kw: seen.update(kw))

        build_eis_scripts([1], EISParams(f_hi=12345, f_lo_mHz=678, npts=9, mv_ac=11))

        assert seen["f_hi"] == 12345
        assert seen["f_lo"] == 678      # note: builder's kwarg is f_lo (mHz)
        assert seen["npts"] == 9
        assert seen["mVac"] == 11


class TestCampaignIntegration:
    def test_campaign_spec_carries_eis_overrides(self):
        from softae.core.autonomous_wiring import CampaignSpec

        spec = CampaignSpec(
            name="c", channels=(1,), eis_preset="Standard",
            eis_overrides={"npts": 77},
        )
        p = EISParams.from_preset(spec.eis_preset, **spec.eis_overrides)
        assert p.npts == 77
        assert p.f_hi == 200_000


class TestRecipeName:
    """P2.3: the spec can name any registered recipe, not just two of them."""

    def test_recipe_name_wins(self):
        from softae.core.autonomous_wiring import CampaignSpec

        spec = CampaignSpec(name="c", channels=(1,), recipe_name="two_phase")
        assert spec.resolved_recipe_name() == "two_phase"

    def test_legacy_bool_still_honoured(self):
        from softae.core.autonomous_wiring import CampaignSpec

        assert CampaignSpec(
            name="c", channels=(1,), two_phase=True
        ).resolved_recipe_name() == "two_phase"
        assert CampaignSpec(
            name="c", channels=(1,)
        ).resolved_recipe_name() == "single_drop"

    def test_flush_rate_follows_the_resolved_recipe_not_the_bool(self):
        """A spec naming two_phase must get the two-phase line rate."""
        from softae.core.autonomous_wiring import CampaignSpec

        spec = CampaignSpec(
            name="c", channels=(1,), recipe_name="two_phase", line_flush_rate=444.0)
        assert spec.deposition_settings(pcb={}).flush_rate == 444.0


# ── Piecewise sweeps: frequency literals, segments, and the emitter ───────────
#
# `mscr_freq_literal` is the highest-risk unit in the piecewise work. A MethodSCRIPT
# frequency is an integer mantissa plus an optional SI prefix, so a wrong suffix is a
# silent 1000x band error the instrument executes without complaint, and the spectrum
# that comes back is indistinguishable from a real one measured somewhere else. Hence
# the exhaustive table rather than a few representative cases.

class TestFrequencyLiterals:
    @pytest.mark.parametrize("f_hz,expected", [
        (20, "20"),                 # bare integer form is canonical at and above 1 Hz
        (0.5, "500m"),
        (200_000, "200000"),        # NOT "200k" — see the byte-identity test below
        (0.016, "16m"),             # the instrument floor
        (6.475, "6475m"),           # Quick
        (1.351, "1351m"),           # Extended
        (0.228, "228m"),            # Longest
        (0.05, "50m"),
        (1.7, "1700m"),
        (1033, "1033"),
        (0.0005, "500u"),
    ])
    def test_literal_renders_the_coarsest_exact_form(self, f_hz, expected):
        from softae.drivers.mscr_library import mscr_freq_literal

        assert mscr_freq_literal(f_hz) == expected

    @pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
    def test_unrepresentable_values_raise_rather_than_render(self, bad):
        from softae.drivers.mscr_library import mscr_freq_literal

        with pytest.raises(ValueError):
            mscr_freq_literal(bad)

    def test_over_the_digit_budget_raises_and_names_the_value(self):
        from softae.drivers.mscr_library import mscr_freq_literal

        with pytest.raises(ValueError, match="1234567890"):
            mscr_freq_literal(1_234_567_890)

    def test_a_value_off_the_grid_raises_rather_than_rounding_silently(self):
        # 20.0000001 Hz is renderable in neither Hz, mHz nor uHz. Rounding it would
        # be a small lie, and the only defensible small lie is `quantize_hz`, where
        # the caller asked for one.
        from softae.drivers.mscr_library import mscr_freq_literal

        with pytest.raises(ValueError, match="quantize_hz"):
            mscr_freq_literal(20.0000001)

    def test_literal_round_trips_through_the_instrument_parser(self):
        # The inverse is the instrument's own prefix table, imported HERE and never
        # in `mscr_library` — that module stays stdlib-only and config-free.
        import numpy as np

        from softae.drivers.mscr_library import mscr_freq_literal, quantize_hz
        from softae.drivers.palmsens.mscript import SI_PREFIX_FACTOR

        for f in np.logspace(np.log10(0.016), np.log10(200_000), 200):
            target = quantize_hz(f)
            literal = mscr_freq_literal(target)
            suffix = literal[-1] if literal[-1].isalpha() else " "
            mantissa = literal[:-1] if suffix != " " else literal
            assert (int(mantissa) * SI_PREFIX_FACTOR[suffix]
                    == pytest.approx(target, rel=1e-9))

    def test_no_literal_in_the_band_carries_a_zero_mantissa(self):
        import numpy as np

        from softae.drivers.mscr_library import mscr_freq_literal, quantize_hz

        for f in np.logspace(np.log10(0.016), np.log10(200_000), 200):
            literal = mscr_freq_literal(quantize_hz(f))
            assert int(literal.rstrip("mu")) > 0

    def test_the_thousandfold_trap(self):
        """20 Hz and 20 mHz differ by one character and three decades."""
        from softae.drivers.mscr_library import mscr_freq_literal

        assert mscr_freq_literal(20) == "20"
        assert mscr_freq_literal(20) != "20m"
        assert mscr_freq_literal(0.02) == "20m"

    def test_quantize_makes_every_value_in_the_band_representable(self):
        import numpy as np

        from softae.drivers.mscr_library import mscr_freq_literal, quantize_hz

        for f in np.logspace(np.log10(0.016), np.log10(200_000), 977):
            mscr_freq_literal(quantize_hz(f))       # must not raise

    def test_quantize_keeps_whole_hertz_whole(self):
        from softae.drivers.mscr_library import quantize_hz

        assert quantize_hz(200_000) == 200_000.0
        assert quantize_hz(6.475) == pytest.approx(6.475, abs=1e-9)


class TestSegmentResolution:
    def test_a_touching_boundary_is_nudged_off_the_previous_end(self):
        # Sharing a frequency would measure that point twice AND break the
        # monotonicity that lets the parser concatenate curves without re-sorting.
        from softae.drivers.mscr_library import resolve_segments

        out = resolve_segments([(200_000, 20, 10), (20, 2, 25)])
        assert out[1][0] < out[0][1]

    def test_the_nudge_is_one_log_step_of_the_segments_own_grid(self):
        # Not a fixed epsilon: the right distance depends on how dense that segment
        # is, and a fixed one would be invisible on a coarse grid and a hole in a
        # fine one.
        import math

        from softae.drivers.mscr_library import resolve_segments

        out = resolve_segments([(200_000, 20, 10), (20, 2, 25)])
        step = (math.log10(20) - math.log10(2)) / 25
        assert out[1][0] == pytest.approx(10 ** (math.log10(20) - step), rel=1e-6)

    def test_an_ascending_sequence_raises(self):
        from softae.drivers.mscr_library import resolve_segments

        with pytest.raises(ValueError, match="descend"):
            resolve_segments([(20, 2, 10), (200_000, 20, 10)])

    def test_a_genuine_overlap_raises_rather_than_being_papered_over(self):
        from softae.drivers.mscr_library import resolve_segments

        with pytest.raises(ValueError, match="overlap"):
            resolve_segments([(200_000, 20, 10), (100, 2, 25)])

    @pytest.mark.parametrize("bad", [
        [(20, 200, 10)],            # inverted
        [(20, 20, 10)],             # zero width
        [(20, 2, 0)],               # no points
        [(20, 0, 10)],              # zero bound
    ])
    def test_malformed_segments_raise(self, bad):
        from softae.drivers.mscr_library import resolve_segments

        with pytest.raises(ValueError):
            resolve_segments(bad)

    def test_every_resolved_bound_is_representable(self):
        from softae.drivers.mscr_library import mscr_freq_literal, resolve_segments

        for f_start, f_end, _ in resolve_segments(
                [(200_000, 20, 10), (20, 2, 25), (2, 0.016, 5)]):
            mscr_freq_literal(f_start)
            mscr_freq_literal(f_end)

    def test_resolution_is_pure(self, tmp_path):
        import os

        from softae.drivers.mscr_library import resolve_segments

        before = set(os.listdir(tmp_path))
        segments = [(200_000.0, 20.0, 10), (20.0, 2.0, 25)]
        resolve_segments(segments)
        assert segments == [(200_000.0, 20.0, 10), (20.0, 2.0, 25)]
        assert set(os.listdir(tmp_path)) == before


class TestSegmentedScriptEmission:
    PRESETS = [("Quick", 27, 6_475), ("Standard", 34, 3_912),
               ("Extended", 53, 1_351), ("Longest", 39, 228)]

    @pytest.mark.parametrize("name,npts,f_lo_mHz", PRESETS)
    def test_one_segment_build_is_byte_identical_to_eis_run_mscrbuild(
        self, tmp_path, name, npts, f_lo_mHz
    ):
        """All four timing anchors in `EIS_MEASURED_S_PER_CHANNEL` were stopwatched
        against the bytes `eis_run_mscrbuild` emits, so this is what licenses a
        second emitter to stand beside it: one whitespace character of drift and
        those anchors describe an artifact that no longer exists. It is also why
        `mscr_freq_literal` never emits `200k`."""
        from softae.drivers.mscr_library import (
            eis_run_mscrbuild,
            eis_segmented_mscrbuild,
        )

        one, many = tmp_path / f"{name}_one.mscr", tmp_path / f"{name}_many.mscr"
        eis_run_mscrbuild(str(one), 5, 10, 200_000, f_lo_mHz, npts, 0)
        eis_segmented_mscrbuild(str(many), 5, [(200_000.0, f_lo_mHz / 1000.0, npts)])
        assert many.read_bytes() == one.read_bytes()

    def test_one_meas_loop_block_per_segment(self, tmp_path):
        from softae.drivers.mscr_library import eis_segmented_mscrbuild

        path = tmp_path / "seg.mscr"
        eis_segmented_mscrbuild(
            str(path), 1, [(200_000, 20, 10), (20, 2, 25), (2, 0.5, 5)])
        text = path.read_text()
        assert text.count("meas_loop_eis") == 3
        assert text.count("endloop") == 3

    def test_the_preamble_matches_the_single_segment_builder(self, tmp_path):
        from softae.drivers.mscr_library import (
            eis_run_mscrbuild,
            eis_segmented_mscrbuild,
        )

        one, many = tmp_path / "one.mscr", tmp_path / "many.mscr"
        eis_run_mscrbuild(str(one), 3, 10, 200_000, 6_475, 27, 0)
        eis_segmented_mscrbuild(str(many), 3, [(200_000, 20, 10), (20, 6.475, 17)])
        head = "".join(one.read_text().splitlines(keepends=True)[:11])
        assert many.read_text().startswith(head)
        assert many.read_text().endswith("on_finished:\ncell_off\n\n")

    def test_channels_above_sixteen_remap_to_the_second_pico(self, tmp_path):
        from softae.drivers.mscr_library import _chan_hex, eis_segmented_mscrbuild

        path = tmp_path / "seg.mscr"
        eis_segmented_mscrbuild(str(path), 20, [(200_000, 20, 10)])
        assert f"set_gpio {_chan_hex(4)}\n" in path.read_text()

    def test_no_segments_raises_rather_than_emitting_an_empty_sweep(self, tmp_path):
        # cell_on then cell_off with nothing between returns an empty spectrum and
        # no error to explain it.
        from softae.drivers.mscr_library import eis_segmented_mscrbuild

        with pytest.raises(ValueError):
            eis_segmented_mscrbuild(str(tmp_path / "seg.mscr"), 1, [])

    def test_the_written_grid_is_the_resolved_grid(self, tmp_path):
        """What the file says must be what `resolve_segments` decided — including
        the nudge, which is the whole reason the boundary is not duplicated."""
        from softae.drivers.mscr_library import (
            eis_segmented_mscrbuild,
            mscr_freq_literal,
            resolve_segments,
        )

        segments = [(200_000, 20, 10), (20, 2, 25)]
        path = tmp_path / "seg.mscr"
        eis_segmented_mscrbuild(str(path), 1, segments)
        emitted = [line.split()[5:8] for line in path.read_text().splitlines()
                   if line.startswith("meas_loop_eis")]
        expected = [[mscr_freq_literal(a), mscr_freq_literal(b), str(n)]
                    for a, b, n in resolve_segments(segments)]
        assert emitted == expected
        assert emitted[0][1] != emitted[1][0]      # no shared boundary frequency


# ── per-run sweep variants ───────────────────────────────────────────────────
#
# A run has one base sweep, at the unsuffixed path every measurement step
# already points at. A phase asking for a different preset — the production read
# after settling — needs its own scripts, and the step that reads them has to
# find the path the writer used. Both ends derive the key from the resolved
# EISParams, so the two cannot disagree.

class TestSweepVariants:
    @pytest.fixture(autouse=True)
    def _isolated(self):
        from softae.core.eis_scripts import reset_run_variants

        reset_run_variants()
        yield
        reset_run_variants()

    def test_path_without_a_variant_is_the_unsuffixed_one(self):
        assert mscr_path_for_channel(4) == mscr_path_for_channel(4, variant=None)

    def test_path_with_a_variant_is_distinct_and_keeps_the_extension(self):
        base = mscr_path_for_channel(4)
        variant = mscr_path_for_channel(4, variant="vdeadbeef")
        assert variant != base
        assert variant.endswith(".mscr")
        assert "vdeadbeef" in variant

    def test_first_prepared_sweep_becomes_the_run_base(self):
        from softae.core.eis_scripts import prepare_variant

        assert prepare_variant(EISParams(npts=27)) is None

    def test_a_second_identical_sweep_is_still_the_base(self):
        """Re-preparing the same sweep rewrites the base — the overwrite invariant."""
        from softae.core.eis_scripts import prepare_variant

        prepare_variant(EISParams(npts=27))
        assert prepare_variant(EISParams(npts=27)) is None

    def test_a_differing_sweep_gets_its_own_key(self):
        from softae.core.eis_scripts import prepare_variant

        prepare_variant(EISParams(npts=27))
        key = prepare_variant(EISParams(npts=53))
        assert key is not None

    def test_the_key_is_stable_across_processes(self):
        """It lands in a filename another process has to reproduce.

        ``hash()`` is salted per interpreter, so a key derived from it would name
        a different file on every run and the reader would miss the writer's.
        """
        from softae.core.eis_scripts import _variant_key

        assert _variant_key(EISParams(npts=53)) == _variant_key(EISParams(npts=53))
        assert _variant_key(EISParams(npts=53)) != _variant_key(EISParams(npts=54))

    def test_an_unprepared_sweep_reads_the_base_script(self):
        """The only file that is guaranteed to exist, and today's behaviour."""
        from softae.core.eis_scripts import variant_for

        assert variant_for(EISParams(npts=41)) is None

    def test_variant_scripts_do_not_overwrite_the_base(self, tmp_path, monkeypatch):
        import softae.core.eis_scripts as mod
        from softae.core.eis_scripts import prepare_variant

        def _redirected(channel, *, variant=None):
            stem = f"softae_ch{int(channel)}"
            if variant is not None:
                stem = f"{stem}.{variant}"
            return str(tmp_path / f"{stem}.mscr")

        monkeypatch.setattr(mod, "mscr_path_for_channel", _redirected)

        base_params = EISParams(npts=27)
        other_params = EISParams(npts=53)
        build_eis_scripts([5], base_params, variant=prepare_variant(base_params))
        build_eis_scripts([5], other_params, variant=prepare_variant(other_params))

        written = sorted(p.name for p in tmp_path.glob("*.mscr"))
        assert len(written) == 2
        assert "softae_ch5.mscr" in written
