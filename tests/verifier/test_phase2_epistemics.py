"""Unit and planted-fault tests for epistemic verifier upgrades (extract, swaps, certificates)."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax._precision import enable_float64
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.verifier import (
    Tier1Entry,
    VerifierConfig,
    compute_three_stage_diagnostics,
    extract_tier_metadata,
    run_four_layer_verifier,
    run_quine_swaps,
    verify_empirical_and_certify,
    verify_structure,
)

enable_float64()

_GEN = (
    "Compartment A transfers a smooth bounded fraction of conserved mass into Compartment B "
    "at each discrete step while reading a dated institutional diffusion constant whose "
    "measurement uncertainty interval is tested via Quinean swap refits."
)
_CON = (
    "Preserves exact mass conservation identically across draws while allowing automated "
    "extraction of Tier-1 and Tier-3 verifier metadata directly from the native Ontology."
)


def _native_ontology_and_model(*, unbounded_param: bool = False) -> tuple[Ontology, object]:
    onto = Ontology("native-extract")
    onto.agent_type("pool", capacity=1, description="Single pool.")
    onto.quantity("pool", "a", "stock", unit="u")
    onto.quantity("pool", "b", "stock", unit="u")
    onto.conserved(
        "mass", ["pool.a", "pool.b"], credential="rank 1: conservation", convention="fv-f64"
    )
    onto.institution(
        "diff_const",
        credential="rank 2: Browning (2021)",
        start="2021-01-01",
        regime="avascular",
        kind="measured_constant",
        unit="mm2/day",
        value=0.25,
        uncertainty_low=0.15,
        uncertainty_high=0.40,
    )
    onto.mechanism(
        "transfer",
        closures=["smooth"],
        credential="rank 3: behavioural rate",
        generative_process=_GEN,
        consequences=_CON,
        joining_rule="Single-phase transfer.",
        idealisations=("Well-mixed pool.",),
        epistemic_status="possible_mechanism",
        channel="continuous",
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="transfer")
    onto.observation("obs_b", reads=["pool.b"], credential="rank 1: stock b", tier=0)
    onto.regularity(
        "pen_reg",
        credential="rank 3: training shape",
        reference=0.5,
        observation="obs_b",
        role="soft_penalty",
    )
    onto.regularity(
        "held_reg",
        credential="rank 3: held-out response",
        reference=0.5,
        observation="obs_b",
        role="held_out",
        kind="response",
    )
    onto.opening("Unit test.", sources=("synthetic",), vintage="2026-01-01")

    m = Model(onto)
    if unbounded_param:
        m.param("rate", 0.3, "positive", mechanism="transfer")
    else:
        m.param("rate", 0.3, "interval", lo=0.05, hi=0.90, mechanism="transfer")

    @m.implements("transfer", reads=("pool.a",))
    def _t(q: object, p: object) -> dict[str, jax.Array]:
        return {"move": p.rate * q.pool.a}  # type: ignore[attr-defined]

    m.observe("obs_b", lambda q: jnp.mean(q.pool.b))
    return onto, m.build()


def test_extract_tier_metadata_feeds_verify_structure_and_catches_unbounded() -> None:
    """extract_tier_metadata derives valid Layer 1 records and fails closed on unbounded params."""
    onto, bm = _native_ontology_and_model(unbounded_param=False)
    t1, t3 = extract_tier_metadata(onto, bm)  # type: ignore[arg-type]
    assert len(t1) == 1
    assert t1[0].kind == "measured_constant"
    assert t1[0].uncertainty_low == 0.15
    assert t3[0].domain_of_acceptance == {"rate": (0.05, 0.90)}
    res = verify_structure(onto, t1, t3, default_params={"rate": 0.3})
    assert res.passed, res.errors
    assert res.kind == "verification"
    assert len(res.blind_spots) >= 1

    # Unbounded 'positive' param without default_bounds fails Layer 1 fail-closed
    onto_u, bm_u = _native_ontology_and_model(unbounded_param=True)
    t1_u, t3_u = extract_tier_metadata(onto_u, bm_u)  # type: ignore[arg-type]
    res_u = verify_structure(onto_u, t1_u, t3_u, default_params={"rate": 0.3})
    assert not res_u.passed
    assert any("missing domain_of_acceptance" in e for e in res_u.errors)


def test_run_quine_swaps_and_epistemic_certificate_and_disjointness() -> None:
    """run_quine_swaps separates Tier-1 shifts from seed noise; Layer 4 enforces disjointness."""
    onto, bm = _native_ontology_and_model(unbounded_param=False)
    t1, t3 = extract_tier_metadata(onto, bm)  # type: ignore[arg-type]
    targets = {"obs_b": np.asarray([0.2, 0.4, 0.6], dtype=np.float64)}
    base_preds = {"obs_b": np.asarray([0.21, 0.39, 0.58], dtype=np.float64)}
    base_params = {"rate": 0.30}

    def _refit(name: str, bound_val: float) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        assert name == "diff_const"
        shift = (bound_val - 0.25) * 0.5
        return (
            {"rate": 0.30 + shift},
            {"obs_b": base_preds["obs_b"] + shift},
        )

    reports, swap_outputs, param_shifts = run_quine_swaps(
        t1,
        base_params,
        base_preds,
        targets,
        _refit,
        seed_control=({"rate": 0.30 + 1e-8}, {"obs_b": base_preds["obs_b"] + 1e-9}),
    )
    assert reports["diff_const_low"].trajectory_shift > 1e-2
    assert reports["diff_const_high"].trajectory_shift > 1e-2
    assert reports["seed_control"].is_seed_control
    assert reports["seed_control"].trajectory_shift < 1e-8

    three_stage = compute_three_stage_diagnostics(
        {"obs_b": [0.0, 0.0, 0.0]},
        {"obs_b": [0.1, 0.2, 0.3]},
        base_preds,
        targets,
    )
    assert three_stage["trained"]["mean_rmse"] < three_stage["untrained"]["mean_rmse"]

    l4, cert = verify_empirical_and_certify(
        domain="toy",
        model_name="native-v1",
        goal_ontology_version="goal-v1.0",
        verification_passed=True,
        predictions=base_preds,
        targets=targets,
        tier2b_checks={"held_reg": lambda pr: float(np.max(pr["obs_b"])) > 0.5},
        outputs_fn=lambda p: {"obs_b": p["rate"] * jnp.asarray([1.0, 2.0], dtype=jnp.float64)},
        params=base_params,
        domain_of_acceptance=t3[0].domain_of_acceptance,
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        weighted_goal_coverage=1.0,
        gradient_report=None,
        code_and_data_hashes={"spec": "abc"},
        three_stage_diagnostics=three_stage,
        quine_swap_outputs=swap_outputs,
        tier2a_penalty_names=("pen_reg",),
        ontology=onto,
        tier2b_metric_fns={"held_reg": lambda p: 2.0 * p["rate"]},
        quine_param_shifts=param_shifts,
        result_grade="across_all_completions",
        claim_type="policy_counterfactual",
        causal_level="level_2_intervention",
        what_if_boundary={"tier1": "held", "tier3": "calibrated"},
        confinement_cost={"rmse_delta_vs_unconfined": 0.012},
    )
    assert l4.passed, l4.errors
    assert l4.kind == "validation"
    assert len(l4.blind_spots) >= 1
    assert cert.result_grade == "across_all_completions"
    assert cert.claim_type == "policy_counterfactual"
    assert cert.causal_level == "level_2_intervention"
    assert cert.quine_rmse_delta["diff_const_low"] >= 0.0
    assert cert.quine_param_shifts["diff_const_low"] > 1e-2
    assert cert.tier2b_sensitivities["held_reg"] > 0.0
    parsed = json.loads(cert.to_json())
    assert parsed["result_grade"] == "across_all_completions"

    # Planted Tier-2a/2b overlap fails closed!
    l4_bad, cert_bad = verify_empirical_and_certify(
        domain="toy",
        model_name="native-v1",
        goal_ontology_version="goal-v1.0",
        verification_passed=True,
        predictions=base_preds,
        targets=targets,
        tier2b_checks={"pen_reg": lambda pr: True},
        outputs_fn=lambda p: {"obs_b": p["rate"] * jnp.asarray([1.0], dtype=jnp.float64)},
        params=base_params,
        domain_of_acceptance=t3[0].domain_of_acceptance,
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        weighted_goal_coverage=1.0,
        gradient_report=None,
        code_and_data_hashes={"spec": "abc"},
        tier2a_penalty_names=("pen_reg",),
        ontology=onto,
    )
    assert not l4_bad.passed
    assert not cert_bad.validation_passed
    assert any("Tier-2a/2b disjointness" in e for e in l4_bad.errors)

    # Planted NaN in Quinean swap fails closed!
    with pytest.raises(ValueError, match="Quine swap"):
        run_quine_swaps(
            (
                Tier1Entry(
                    name="c",
                    kind="measured_constant",
                    unit="u",
                    source="s",
                    value=1.0,
                    uncertainty_low=0.5,
                    uncertainty_high=1.5,
                ),
            ),
            base_params,
            base_preds,
            targets,
            lambda _n, _v: (base_params, {"obs_b": [float("nan"), 0.4, 0.6]}),
        )


def test_pipeline_require_verification_blocks_layer4_when_verification_fails() -> None:
    """require_verification=True refuses to score Layer 4 if Layers 1-3 fail."""
    onto, bm = _native_ontology_and_model(unbounded_param=False)
    t1, t3 = extract_tier_metadata(onto, bm)  # type: ignore[arg-type]
    called = {"tier2b": False}

    def _never_called(_preds: object) -> bool:
        called["tier2b"] = True
        return True

    run = run_four_layer_verifier(
        domain="toy",
        model_name="blocked-l4",
        goal_ontology_version="v1",
        ontology=onto,
        tier1_entries=t1,
        tier3_metadata=t3,
        params={"rate": 5.0},  # outside (0.05, 0.90) -> Layer 1 fails!
        residual_fn=lambda p: {"mass": jnp.asarray([0.0], dtype=jnp.float64)},
        objective_fn=lambda p: p["rate"] ** 2,
        outputs_fn=lambda p: {"obs_b": jnp.asarray([p["rate"]], dtype=jnp.float64)},
        predictions={"obs_b": [1.0]},
        targets={"obs_b": [1.0]},
        tier2b_checks={"held_reg": _never_called},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        code_and_data_hashes={"spec": "x"},
        config=VerifierConfig(n_conservation_draws=2),
        require_verification=True,
    )
    assert not run.verification_passed
    assert not run.validation_passed
    assert not called["tier2b"]
    assert run.layers[3].kind == "validation"
    assert any("blocked" in e for e in run.layers[3].errors)
