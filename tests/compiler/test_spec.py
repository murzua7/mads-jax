"""Unit tests for SimulatorSpec deterministic SHA-256 hashing and CompilationError."""

from __future__ import annotations

import jax.numpy as jnp

from mads_jax._errors import MadsError
from mads_jax._precision import enable_float64
from mads_jax.compiler.spec import CompilationError, SimulatorSpec
from mads_jax.ontology import Ontology
from mads_jax.verifier.types import LayerResult, Tier1Entry, Tier3Metadata

enable_float64()


def _spec(rate: float = 0.4) -> SimulatorSpec:
    onto = Ontology("toy-spec")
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
        generative_process="Pool A transfers a bounded fraction of stock into Pool B.",
        consequences="Preserves total mass identically across both pools.",
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="move_rule")
    return SimulatorSpec(
        domain="toy",
        model_name="toy-spec",
        goal_ontology_version="goal-v1.0",
        ontology=onto,
        tier1_entries=(
            Tier1Entry(
                name="dt",
                kind="enacted_rule",
                unit="step",
                source="test",
                value=1.0,
                validity_start="2026-01-01",
                regime="unit",
            ),
        ),
        tier3_metadata=(
            Tier3Metadata(
                mechanism="move_rule",
                parameter_names=("rate",),
                joining_rule="Single step.",
                idealisations=("Well-mixed.",),
                domain_of_acceptance={"rate": (0.05, 0.85)},
                channel="continuous",
            ),
        ),
        default_params={"rate": rate},
        residual_fn=lambda p: {"mass": (1.0 - p["rate"]) + p["rate"] - 1.0},
        objective_fn=lambda p: (p["rate"] - 0.25) ** 2,
        outputs_fn=lambda p: {"b": jnp.asarray([p["rate"]], dtype=jnp.float64)},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
    )


def test_spec_sha256_is_deterministic_and_sensitive_to_changes() -> None:
    h1 = _spec(0.4).spec_sha256()
    h2 = _spec(0.4).spec_sha256()
    h3 = _spec(0.5).spec_sha256()
    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_compilation_error_inherits_mads_error_and_runtime_error() -> None:
    err = CompilationError("failed", failed_layers=(LayerResult(1, "structure", False),))
    assert isinstance(err, MadsError)
    assert isinstance(err, RuntimeError)
    assert len(err.failed_layers) == 1
