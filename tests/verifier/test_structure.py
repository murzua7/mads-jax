"""Layer 1 structural, three-way Tier-1 split, and process-based tiering tests."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from mads_jax.ontology import Ontology
from mads_jax.verifier.pipeline import run_four_layer_verifier
from mads_jax.verifier.structure import verify_structure
from mads_jax.verifier.types import Tier1Entry, Tier3Metadata, VerifierConfig


def _toy_ontology() -> Ontology:
    onto = Ontology("toy-conserving-transfer")
    onto.agent_type("pool", capacity=1, description="Two-compartment conserving pool.")
    onto.quantity("pool", "a", kind="stock", unit="units")
    onto.quantity("pool", "b", kind="stock", unit="units")
    onto.conserved(
        "total_mass",
        ["pool.a", "pool.b"],
        credential="rank 1: internal transfer conserves total mass across A and B",
    )
    onto.mechanism(
        "transfer_rule",
        closures=["smooth_transfer"],
        credential="rank 3: illustrative, rate-controlled smooth transfer rule",
        generative_process=(
            "Pool A transfers a bounded fraction of its conserved stock into Pool B at each "
            "discrete step according to a smooth rate-and-threshold decision rule evaluated in "
            "double precision. The transfer is bounded strictly inside zero and one so neither "
            "compartment can turn negative."
        ),
        consequences=(
            "Conserves total mass across both compartments identically at every step while "
            "producing smooth, differentiable trajectories for reverse-mode gradient checks."
        ),
    )
    onto.flow("transfer_ab", {"pool.a": -1, "pool.b": 1}, mechanism="transfer_rule")
    return onto


def _valid_tier1() -> tuple[Tier1Entry, ...]:
    return (
        Tier1Entry(
            name="dt_step",
            kind="enacted_rule",
            unit="step",
            source="unit-test-protocol",
            value=1.0,
            validity_start="2026-01-01",
            regime="baseline",
        ),
        Tier1Entry(
            name="initial_total",
            kind="measured_constant",
            unit="units",
            source="unit-test-measurement",
            value=1.0,
            uncertainty_low=0.95,
            uncertainty_high=1.05,
        ),
    )


def _valid_tier3() -> tuple[Tier3Metadata, ...]:
    return (
        Tier3Metadata(
            mechanism="transfer_rule",
            parameter_names=("rate", "thresh"),
            joining_rule="Sequential transfer applied once per step.",
            idealisations=("Well-mixed homogeneous pools.",),
            domain_of_acceptance={"rate": (0.05, 0.90), "thresh": (0.10, 0.80)},
            channel="smooth_switch",
        ),
    )


def test_verify_structure_accepts_valid_spec() -> None:
    res = verify_structure(_toy_ontology(), _valid_tier1(), _valid_tier3())
    assert res.passed, res.errors
    assert res.metrics["n_tier3_parameters"] == 2


def test_verify_structure_rejects_tier1_tier3_collision_and_bad_metadata() -> None:
    onto = _toy_ontology()
    bad_t1 = (
        Tier1Entry(
            name="rate",
            kind="measured_constant",
            unit="1/step",
            source="fake-source",
            value=0.3,
        ),
    )
    bad_t3 = (
        Tier3Metadata(
            mechanism="transfer_rule",
            parameter_names=("rate", "thresh"),
            joining_rule="",
            idealisations=(),
            domain_of_acceptance={"rate": (math.nan, 1.0), "thresh": (0.8, 0.2)},
            channel="smooth_switch",
        ),
    )
    res = verify_structure(onto, bad_t1, bad_t3)
    assert not res.passed
    joined = " | ".join(res.errors)
    assert "uncertainty interval" in joined
    assert "collides with Tier-1" in joined
    assert "joining_rule" in joined
    assert "non-finite bounds" in joined
    assert "low < high" in joined


def test_verify_structure_rejects_dated_input_without_validity_start() -> None:
    onto = _toy_ontology()
    bad_t1 = (
        Tier1Entry(
            name="opening_state",
            kind="dated_input",
            unit="units",
            source="unit-test",
            value=1.0,
        ),
    )
    res = verify_structure(onto, bad_t1, _valid_tier3())
    assert not res.passed
    assert any("dated_input" in e and "validity_start" in e for e in res.errors)


def test_verify_structure_enforces_default_params_and_measured_interval() -> None:
    onto = _toy_ontology()
    bad_t1 = (
        Tier1Entry(
            name="diff_const",
            kind="measured_constant",
            unit="1/step",
            source="unit-test",
            value=0.95,
            uncertainty_low=0.10,
            uncertainty_high=0.50,
        ),
    )
    res_val = verify_structure(onto, bad_t1, _valid_tier3())
    assert not res_val.passed
    assert any("outside" in e for e in res_val.errors)

    res_dp = verify_structure(
        onto,
        _valid_tier1(),
        _valid_tier3(),
        default_params={"rate": 5.0, "thresh": 0.5, "base_tax": 0.1},
    )
    assert not res_dp.passed
    joined = " | ".join(res_dp.errors)
    assert "outside acceptance bounds" in joined
    assert "undeclared Tier-3 parameter" in joined


def test_run_four_layer_verifier_enforces_default_params_layer1() -> None:
    """run_four_layer_verifier must pass params to verify_structure as default_params."""
    run = run_four_layer_verifier(
        domain="toy",
        model_name="toy-pipeline",
        goal_ontology_version="v1",
        ontology=_toy_ontology(),
        tier1_entries=_valid_tier1(),
        tier3_metadata=_valid_tier3(),
        params={"rate": 9.0, "thresh": 0.5},
        residual_fn=lambda p: {"bal": jnp.asarray([0.0], dtype=jnp.float64)},
        objective_fn=lambda p: p["rate"] ** 2 + p["thresh"] ** 2,
        outputs_fn=lambda p: {"y": jnp.asarray([p["rate"]], dtype=jnp.float64)},
        predictions={"y": np.asarray([1.0], dtype=np.float64)},
        targets={"y": np.asarray([1.0], dtype=np.float64)},
        tier2b_checks={"pos": lambda pr: bool(np.all(pr["y"] >= 0.0))},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        code_and_data_hashes={"test": "abc"},
        config=VerifierConfig(n_conservation_draws=2),
    )
    assert not run.layers[0].passed
    assert not run.verification_passed
    assert any("outside acceptance bounds" in e for e in run.layers[0].errors)
