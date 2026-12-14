"""Unit and planted-fault tests for pure-Python GoalOntology and GapRegister."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from mads_jax import MadsError, OntologyError
from mads_jax.ontology import (
    ElementStatus,
    GapEntry,
    GapRegister,
    GoalElement,
    GoalOntology,
    GoalOntologyError,
    MisfitSignature,
    validate_dependency_order,
)

REPO = Path(__file__).resolve().parents[2]


def _sample_goal() -> GoalOntology:
    return GoalOntology(
        version="goal-v1.0-toy",
        domain="toy-system",
        outside_scope=("sub-atomic quantum effects",),
        elements=(
            GoalElement(
                element_id="G0-conservation",
                name="Exact conservation",
                tier=0,
                weight=0.30,
                is_pure_accounting=True,
            ),
            GoalElement(
                element_id="G1-base-flow",
                name="Base flow closure",
                tier=3,
                weight=0.30,
                depends_on=("G0-conservation",),
                predicted_signature=MisfitSignature({"drift_err": -0.20}, min_magnitude=0.02),
            ),
            GoalElement(
                element_id="G2-spatial",
                name="Spatial heterogeneity",
                tier=3,
                weight=0.25,
                depends_on=("G0-conservation", "G1-base-flow"),
                predicted_signature=MisfitSignature(
                    {"rim_core_gap": -0.30, "core_loss": -0.20}, min_magnitude=0.03
                ),
                rival_signature=MisfitSignature(
                    {"global_potency_shift": -0.25}, min_magnitude=0.03
                ),
            ),
            GoalElement(
                element_id="G3-adaptation",
                name="Adaptive switching",
                tier=3,
                weight=0.15,
                depends_on=("G2-spatial",),
                predicted_signature=MisfitSignature({"rebound_err": -0.25}, min_magnitude=0.03),
            ),
        ),
    )


def test_importing_ontology_goal_does_not_import_jax() -> None:
    """mads_jax.ontology and mads_jax.ontology.goal must remain 100% JAX-free."""
    code = (
        "import sys, mads_jax.ontology, mads_jax.ontology.goal\n"
        "loaded = sorted(m for m in sys.modules if m == 'jax' or m.startswith('jax.'))\n"
        "assert not loaded, loaded\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, check=False
    )
    assert res.returncode == 0, res.stderr


def test_goal_ontology_dag_coverage_monotonicity_and_candidates() -> None:
    """GoalOntology/GapRegister verify DAGs, compute coverage, and block unruled drops."""
    goal = _sample_goal()
    assert len(goal.fingerprint()) == 64
    assert goal.fingerprint() == _sample_goal().fingerprint()

    reg_v1 = GapRegister(
        model_version="v1.0",
        goal=goal,
        entries=(
            GapEntry("G0-conservation", ElementStatus.IMPLEMENTED, "Exact ledger", 1.0),
            GapEntry("G1-base-flow", ElementStatus.IMPLEMENTED, "Core flow", 1.0),
            GapEntry("G2-spatial", ElementStatus.SIMPLIFIED, "Well-mixed limit", 0.5),
            GapEntry("G3-adaptation", ElementStatus.ABSENT, "Deferred", 0.0),
        ),
    )
    assert reg_v1.goal_counts() == {"implemented": 2, "simplified": 1, "absent": 1}
    assert reg_v1.weighted_coverage() == pytest.approx(0.725)

    # G2-spatial is ready; G3-adaptation depends on G2-spatial (which is simplified, not absent)
    candidates = [el.element_id for el in reg_v1.select_next_candidates()]
    assert candidates == ["G3-adaptation", "G2-spatial"]
    assert validate_dependency_order(goal, ["G2-spatial", "G3-adaptation"], reg_v1)

    # Advancing coverage passes monotonicity
    reg_v2 = GapRegister(
        model_version="v2.0",
        goal=goal,
        entries=(
            GapEntry("G0-conservation", ElementStatus.IMPLEMENTED, "Exact ledger", 1.0),
            GapEntry("G1-base-flow", ElementStatus.IMPLEMENTED, "Core flow", 1.0),
            GapEntry("G2-spatial", ElementStatus.IMPLEMENTED, "3-shell spatial", 1.0),
            GapEntry("G3-adaptation", ElementStatus.ABSENT, "Deferred", 0.0),
        ),
    )
    rep_up = reg_v2.coverage_report(previous=reg_v1)
    assert rep_up.monotonicity_passed
    assert rep_up.coverage_delta == pytest.approx(0.125)

    # Planted coverage regression without owner ruling fails closed
    with pytest.raises(GoalOntologyError, match="monotonicity"):
        reg_v1.coverage_report(previous=reg_v2)

    # Explicit owner ruling authorizes regression and records note
    rep_ruled = reg_v1.coverage_report(previous=reg_v2, owner_ruling_id="owner-2026-12-06")
    assert rep_ruled.monotonicity_passed
    assert any("owner-2026-12-06" in n for n in rep_ruled.notes)


def test_goal_ontology_planted_faults_fail_closed() -> None:
    """Reject cycles, NaN weights, absent dependencies, and bad GapEntry credits fail-closed."""
    assert issubclass(GoalOntologyError, OntologyError)
    assert issubclass(GoalOntologyError, MadsError)
    assert issubclass(GoalOntologyError, ValueError)

    with pytest.raises(GoalOntologyError, match="cycle"):
        GoalOntology(
            version="bad-cycle",
            domain="toy",
            outside_scope=("none",),
            elements=(
                GoalElement("A", "A", tier=3, weight=0.5, depends_on=("B",)),
                GoalElement("B", "B", tier=3, weight=0.5, depends_on=("A",)),
            ),
        )

    with pytest.raises(GoalOntologyError, match="weight"):
        GoalElement("A", "A", tier=3, weight=math.nan)

    with pytest.raises(GoalOntologyError, match="min_magnitude"):
        MisfitSignature({"m": 0.1}, min_magnitude=math.nan)

    with pytest.raises(GoalOntologyError, match="partial_credit"):
        GapEntry("A", ElementStatus.IMPLEMENTED, "bad credit", partial_credit=0.5)

    goal = _sample_goal()
    with pytest.raises(GoalOntologyError, match="Dependency violation"):
        GapRegister(
            model_version="v-bad-dep",
            goal=goal,
            entries=(
                GapEntry("G0-conservation", ElementStatus.IMPLEMENTED, "ok", 1.0),
                GapEntry("G1-base-flow", ElementStatus.IMPLEMENTED, "ok", 1.0),
                GapEntry("G2-spatial", ElementStatus.ABSENT, "absent", 0.0),
                GapEntry("G3-adaptation", ElementStatus.IMPLEMENTED, "depends on absent", 1.0),
            ),
        )
