"""A plan-time pump-rate refusal is a Final-Check BLOCK, and a BLOCK never yields.

Ruling R1 of ``docs/SubAgent docs/pump_rate_precheck_spec.md``: the driver would
refuse the same step at the bench, so the digest must not offer it as a warning
the operator can answer ``y`` to. Every other projection warning — including a
step whose rate could *not* be checked — stays a WARN.

Every test asserts its own premise (the refusal really is a refusal, the
ordinary warning really is not one), so none can pass on an empty list.
"""

from __future__ import annotations

import pytest

import softae.core.preflight as preflight
from softae.config import loader
from softae.core.final_check import (
    BLOCK,
    WARN,
    FinalCheck,
    build_final_check,
    confirm_final_check,
)
from softae.core.preflight import CampaignProjection, pump_rate_report
from tests.test_final_check import FakeStore, make_spec
from tests.test_pump_rate_precheck import MIN_RATE, REFUSED_21, _catalog, _two_phase

REFUSAL = ("Pump rate REFUSED at plan time: step 'deposit_ch21' (well 21), pump 2: "
           "0.0749 µL/min channel rate on 2 parallel syringe(s) sends 0.0375 µL/min, "
           "below min 0.05. The pump would refuse this step at the bench.")
ORDINARY = "EIS duration for preset 'default' is EXTRAPOLATED — not timed."


def _projection(*, warnings, rate_refusals):
    return CampaignProjection(per_iteration_s=60.0, per_iteration_draw_uL={0: 10.0},
                              budget=2, warnings=list(warnings),
                              rate_refusals=list(rate_refusals))


def _digest_with(monkeypatch, projection):
    """``build_final_check`` on a real spec, its projection replaced by *projection*."""
    monkeypatch.setattr(preflight, "project_campaign",
                        lambda spec, **_kw: projection)
    spec = make_spec(monkeypatch)
    return build_final_check(spec, data_store=FakeStore(), task_catalog=object())


def _projection_findings(digest):
    section = next(s for s in digest.sections if s.title == "Projection")
    return section, {f.text: f.severity for f in section.findings}


def _syringe_config(monkeypatch):
    """Pumps 0 and 2 on two syringes, pump 1 on one, as the rate fixtures expect."""
    monkeypatch.setattr(loader, "instruments", lambda: {
        "syringe": {"min_rate": MIN_RATE, "max_rate": 2120.0}})
    monkeypatch.setattr(loader, "syringe_parallel_count",
                        lambda pump_id=None: {0: 2, 1: 1, 2: 2}.get(pump_id, 1))


# ── Section level, on a constructed projection ──────────────────────────────

def test_projection_section_rate_refusal_is_block_and_digest_blocks(monkeypatch):
    projection = _projection(warnings=[REFUSAL, ORDINARY], rate_refusals=[REFUSAL])
    assert REFUSAL in projection.warnings                  # premise: preflight's shape

    digest = _digest_with(monkeypatch, projection)
    _, severity = _projection_findings(digest)

    assert severity[REFUSAL] == BLOCK
    assert severity[ORDINARY] == WARN
    assert digest.has_block
    assert REFUSAL in [f.text for f in digest.findings if f.severity == BLOCK]


def test_confirm_final_check_rate_refusal_with_assume_yes_refused(monkeypatch):
    """Mirrors ``test_confirm_block_with_assume_yes_is_refused_without_asking``.

    Only the Projection section is put to the prompt, so no block from another
    section can be what refuses it.
    """
    def ask(prompt):  # pragma: no cover - must never be reached
        raise AssertionError("a block must not be put to the operator")

    refused = _digest_with(monkeypatch, _projection(
        warnings=[REFUSAL], rate_refusals=[REFUSAL]))
    section, _ = _projection_findings(refused)
    alone = FinalCheck("rate", (section,))

    assert confirm_final_check(alone, assume_yes=True, ask=ask) is False

    # Control: the same section without the refusal is a warning --yes answers.
    advised = _digest_with(monkeypatch, _projection(
        warnings=[REFUSAL], rate_refusals=[]))
    section, _ = _projection_findings(advised)
    assert confirm_final_check(FinalCheck("rate", (section,)),
                               assume_yes=True, ask=ask) is True


def test_projection_section_ordinary_warning_only_stays_warn(monkeypatch):
    projection = _projection(warnings=[ORDINARY], rate_refusals=[])
    assert projection.warnings and not projection.rate_refusals   # premise

    digest = _digest_with(monkeypatch, projection)
    section, severity = _projection_findings(digest)

    assert severity == {ORDINARY: WARN}
    assert BLOCK not in [f.severity for f in section.findings]


# ── End to end: a real compiled workflow through the real projection ────────

@pytest.fixture
def real_projection(monkeypatch):
    """``build_final_check`` with the representative trial replaced by *wf*."""
    import softae.core.autonomous_wiring as wiring

    _syringe_config(monkeypatch)

    def run(wf):
        monkeypatch.setattr(wiring, "build_trial_workflow",
                            lambda spec, midpoint, catalog: wf)
        spec = make_spec(monkeypatch)
        return build_final_check(spec, data_store=FakeStore(),
                                 task_catalog=_catalog())
    return run


def test_build_final_check_refused_rate_plan_blocks_end_to_end(real_projection):
    wf = _two_phase(REFUSED_21)
    (refusal,) = pump_rate_report(wf).refusals             # premise: really refused
    assert "deposit_ch21" in refusal

    digest = real_projection(wf)
    _, severity = _projection_findings(digest)

    assert severity[refusal] == BLOCK
    others = {t: s for t, s in severity.items() if t != refusal}
    assert others, "premise: the real projection also carries an ordinary warning"
    assert BLOCK not in others.values()
    assert confirm_final_check(digest, assume_yes=True,
                               ask=lambda _p: "y") is False


def test_build_final_check_unchecked_rate_line_stays_warn(real_projection):
    """A step whose commands could not be derived is unknown — a WARN, not a BLOCK."""
    from softae.workflows.workflow_model import Workflow, WorkflowStep

    wf = Workflow(name="broken", setup=[WorkflowStep(
        name="deposit_ch3", instrument="liquid_handler", method="single_drop_simul",
        params={"ids": [0, 1], "vols": [1.0], "disp_rate": 75}, tags={"channel": "3"})])
    report = pump_rate_report(wf)
    assert report.refusals == []                            # premise
    (unchecked,) = report.unchecked
    assert unchecked.startswith("Pump rates not checked for step 'deposit_ch3'")

    digest = real_projection(wf)
    _, severity = _projection_findings(digest)

    assert severity[unchecked] == WARN
    assert BLOCK not in severity.values()
