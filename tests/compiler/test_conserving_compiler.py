"""End-to-end tests for ConservingCompiler fail-closed gating and JIT/grad/vmap execution."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax._precision import enable_float64
from mads_jax.compiler import CompilationError, ConservingCompiler, SimulatorSpec
from mads_jax.ontology import Ontology
from mads_jax.verifier.types import Tier1Entry, Tier3Metadata, VerifierConfig

enable_float64()


def _build_valid_spec(sharp: bool = False) -> SimulatorSpec:
    onto = Ontology("toy-compiler")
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
        closures=["threshold_transfer"],
        credential="rank 3: illustrative, thresholded transfer rule",
        generative_process=(
            "Pool A transfers a bounded fraction of its conserved stock into Pool B whenever the "
            "local signal vector crosses the declared switching threshold in double precision. "
            "A smooth sigmoid surrogate replaces the hard step during differentiation while "
            "preserving exact stock balance."
        ),
        consequences=(
            "Preserves total mass across both compartments identically at every step while "
            "providing a controlled test of smooth versus hard-step two-scale gradient fidelity."
        ),
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="move_rule")
    signals = jnp.asarray([0.2, 0.5, 0.8], dtype=jnp.float64)

    def _gate(p: dict[str, jax.Array]) -> jax.Array:
        if sharp:
            return jnp.where(signals >= p["thresh"], 1.0, 0.0)
        return jax.nn.sigmoid((signals - p["thresh"]) / jnp.asarray(0.05, dtype=jnp.float64))

    def _residual(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        moved = p["rate"] * jnp.mean(_gate(p))
        return {"mass": ((1.0 - moved) + moved) - 1.0}

    def _nonneg(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        moved = p["rate"] * jnp.mean(_gate(p))
        return {"a": 1.0 - moved, "b": moved}

    def _objective(p: dict[str, jax.Array]) -> jax.Array:
        return jnp.sum(p["rate"] * _gate(p) * signals)

    def _outputs(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"flux": p["rate"] * _gate(p) * signals}

    return SimulatorSpec(
        domain="toy",
        model_name="toy-compiler-v1",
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
                parameter_names=("rate", "thresh"),
                joining_rule="Thresholded transfer per step.",
                idealisations=("Well-mixed pools.",),
                domain_of_acceptance={"rate": (0.05, 0.90), "thresh": (0.10, 0.80)},
                channel="smooth_switch",
            ),
        ),
        default_params={"rate": 0.4, "thresh": 0.49},
        residual_fn=_residual,
        nonnegative_fn=_nonneg,
        objective_fn=_objective,
        outputs_fn=_outputs,
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
    )


def test_compiler_compiles_valid_spec_and_certifies_layer4() -> None:
    spec = _build_valid_spec(sharp=False)
    compiler = ConservingCompiler(VerifierConfig(n_conservation_draws=4))
    compiled = compiler.compile(spec)

    assert len(compiled.compile_report.spec_sha256) == 64
    assert all(layer.passed for layer in compiled.compile_report.layers)

    val = float(np.asarray(compiled.objective(spec.default_params)))
    grad = compiled.grad(spec.default_params)
    assert np.isfinite(val)
    assert all(np.isfinite(float(np.asarray(g))) for g in grad.values())

    batched = {
        k: jnp.asarray([v, v + 0.01], dtype=jnp.float64) for k, v in spec.default_params.items()
    }
    vvals = np.asarray(compiled.vmap_objective(batched))
    assert vvals.shape == (2,)
    assert np.isclose(vvals[0], val, atol=1e-12)

    preds = {"flux": np.asarray(compiled.outputs(spec.default_params)["flux"])}
    layer4, cert = compiled.validate_and_certify(
        predictions=preds,
        targets=preds,
        tier2b_checks={"positive_flux": lambda pr: float(np.min(pr["flux"])) > 0.0},
        weighted_goal_coverage=1.0,
    )
    assert layer4.passed
    assert cert.verification_passed is True
    assert cert.validation_passed is True
    assert cert.code_and_data_hashes["spec_sha256"] == compiled.compile_report.spec_sha256


def test_compiler_fails_closed_on_layer1_layer2_and_layer3_faults() -> None:
    compiler = ConservingCompiler(VerifierConfig(n_conservation_draws=4))
    base = _build_valid_spec(sharp=False)

    # Layer 1 fault: Tier-1/Tier-3 name collision
    bad_l1 = replace(
        base,
        tier1_entries=(
            Tier1Entry(
                name="rate",
                kind="enacted_rule",
                unit="1/step",
                source="collision",
                value=0.4,
                validity_start="2026-01-01",
                regime="unit",
            ),
        ),
    )
    with pytest.raises(CompilationError) as exc1:
        compiler.compile(bad_l1)
    assert len(exc1.value.failed_layers) == 1

    # Layer 2 fault: conservation leak
    bad_l2 = replace(base, residual_fn=lambda p: {"mass": jnp.asarray(1e-5) + 0.0 * p["rate"]})
    with pytest.raises(CompilationError) as exc2:
        compiler.compile(bad_l2)
    assert len(exc2.value.failed_layers) == 2

    # Layer 3 fault: dead hard-step threshold caught by two-scale FD gate
    bad_l3 = _build_valid_spec(sharp=True)
    with pytest.raises(CompilationError) as exc3:
        compiler.compile(bad_l3)
    assert len(exc3.value.failed_layers) == 3
    assert "dead zero-gradient threshold" in str(exc3.value)


def test_compiler_auto_gradient_mode_dispatches_directional_for_array_closures() -> None:
    """gradient_mode='auto' uses directional Layer 3 for vector/neural Tier-3 parameters."""
    onto = Ontology("toy-neural-compiler")
    onto.agent_type("pool", capacity=1, description="Two conserving pools.")
    onto.quantity("pool", "a", kind="stock", unit="units")
    onto.quantity("pool", "b", kind="stock", unit="units")
    onto.conserved(
        "mass",
        ["pool.a", "pool.b"],
        credential="rank 1: internal transfer conserves total mass",
    )
    onto.mechanism(
        "neural_rule",
        closures=["mlp_transfer"],
        credential="rank 3: illustrative, neural conserving transfer rule",
        generative_process=(
            "Pool A transfers a bounded fraction of its conserved stock into Pool B computed by a "
            "smooth neural network whose outputs pass through a sigmoid bound inside zero and one "
            "so neither stock can turn negative."
        ),
        consequences=(
            "Preserves total mass identically across all network weight draws while testing "
            "dimension-independent randomized directional gradient verification in the compiler."
        ),
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="neural_rule")

    rng = np.random.default_rng(7)
    x_feat = jnp.asarray(rng.normal(0.0, 0.4, size=(4,)), dtype=jnp.float64)

    def _frac(p: dict[str, jax.Array]) -> jax.Array:
        h = jnp.tanh(x_feat @ p["w1"])
        return 0.5 * jax.nn.sigmoid(jnp.dot(h, p["w2"]))

    def _spec(dead_switch: bool = False) -> SimulatorSpec:
        def _obj(p: dict[str, jax.Array]) -> jax.Array:
            if dead_switch:
                return jnp.where(jnp.sum(p["w1"]) >= 0.005, 1.0, 0.0)
            return (_frac(p) - 0.2) ** 2 + 0.01 * jnp.mean(p["w1"] ** 2)

        return SimulatorSpec(
            domain="toy",
            model_name="toy-neural-v1",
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
                    mechanism="neural_rule",
                    parameter_names=("w1", "w2"),
                    joining_rule="Single-step neural transfer.",
                    idealisations=("Single-hidden-layer tanh MLP.",),
                    domain_of_acceptance={"w1": (-1.5, 1.5), "w2": (-1.5, 1.5)},
                    channel="continuous",
                ),
            ),
            default_params={
                "w1": np.zeros((4, 8), dtype=np.float64),
                "w2": np.full((8,), 0.25, dtype=np.float64),
            },
            residual_fn=lambda p: {"mass": ((1.0 - _frac(p)) + _frac(p)) - 1.0},
            nonnegative_fn=lambda p: {"a": 1.0 - _frac(p), "b": _frac(p)},
            objective_fn=_obj,
            outputs_fn=lambda p: {"b": jnp.asarray([_frac(p)], dtype=jnp.float64)},
            goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        )

    cfg = VerifierConfig(n_conservation_draws=4, directional_n_probes=24)
    compiled = ConservingCompiler(cfg).compile(_spec(dead_switch=False))
    assert compiled.compile_report.gradient_report is None
    assert compiled.compile_report.directional_report is not None
    assert compiled.compile_report.directional_report.param_dim == 40
    assert compiled.compile_report.directional_report.directional_cosine >= 0.99999

    # Exact mode explicitly requested on array parameters fails closed cleanly
    with pytest.raises(CompilationError, match="Exact coordinate-sweep"):
        ConservingCompiler(cfg, gradient_mode="exact").compile(_spec(dead_switch=False))

    # Planted dead switch inside neural closure fails closed under auto directional Layer 3
    with pytest.raises(CompilationError, match="Dead discrete-step"):
        ConservingCompiler(cfg).compile(_spec(dead_switch=True))
