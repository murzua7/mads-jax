"""End-to-end tests for run_four_layer_verifier orchestrating Layers 1 through 4."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mads_jax._precision import enable_float64
from mads_jax.ontology import Ontology
from mads_jax.verifier.pipeline import run_four_layer_verifier
from mads_jax.verifier.types import Tier1Entry, Tier3Metadata, VerifierConfig

enable_float64()


def test_run_four_layer_verifier_passes_clean_conserving_model() -> None:
    onto = Ontology("toy-pipeline")
    onto.agent_type("pool", capacity=1, description="Two conserving pools.")
    onto.quantity("pool", "a", kind="stock", unit="units")
    onto.quantity("pool", "b", kind="stock", unit="units")
    onto.conserved(
        "mass",
        ["pool.a", "pool.b"],
        credential="rank 1: internal transfer conserves total mass",
    )
    onto.mechanism(
        "move_rule",
        closures=["smooth_transfer"],
        credential="rank 3: illustrative, smooth single-step transfer rule",
        generative_process=(
            "Pool A transfers a rate-governed fraction of its conserved stock into Pool B at "
            "each discrete simulation step in double precision. The transferred quantity is "
            "strictly bounded between zero and the opening balance of Pool A so every stock "
            "remains non-negative."
        ),
        consequences=(
            "Preserves total mass identically across both pools at every step while exposing "
            "exact reverse-mode sensitivities for four-layer verification and validation checks."
        ),
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="move_rule")
    t1 = (
        Tier1Entry(
            name="step_size",
            kind="enacted_rule",
            unit="step",
            source="test",
            value=1.0,
            validity_start="2026-01-01",
            regime="unit",
        ),
    )
    t3 = (
        Tier3Metadata(
            mechanism="move_rule",
            parameter_names=("rate",),
            joining_rule="Single step transfer.",
            idealisations=("Homogeneous pool.",),
            domain_of_acceptance={"rate": (0.05, 0.85)},
            channel="continuous",
        ),
    )
    params = {"rate": 0.4}

    def residual_fn(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        moved = p["rate"] * jnp.asarray(1.0, dtype=jnp.float64)
        return {"mass": ((1.0 - moved) + moved) - 1.0}

    def objective_fn(p: dict[str, jax.Array]) -> jax.Array:
        return (p["rate"] - 0.25) ** 2

    def outputs_fn(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"b": jnp.asarray([p["rate"], 2.0 * p["rate"]], dtype=jnp.float64)}

    run = run_four_layer_verifier(
        domain="toy",
        model_name="toy-pipeline",
        goal_ontology_version="goal-v1.0",
        ontology=onto,
        tier1_entries=t1,
        tier3_metadata=t3,
        params=params,
        residual_fn=residual_fn,
        objective_fn=objective_fn,
        outputs_fn=outputs_fn,
        predictions={"b": [0.4, 0.8]},
        targets={"b": [0.4, 0.8]},
        tier2b_checks={"positive": lambda pr: min(pr["b"]) > 0.0},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        code_and_data_hashes={"test": "1"},
        config=VerifierConfig(n_conservation_draws=4),
        nonnegative_fn=lambda p: {"a": 1.0 - p["rate"], "b": p["rate"]},
        weighted_goal_coverage=1.0,
    )
    assert run.verification_passed
    assert run.validation_passed
    assert len(run.layers) == 4
    assert run.certificate.verification_passed is True
    assert run.certificate.validation_passed is True
