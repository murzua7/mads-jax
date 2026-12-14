"""Unified fail-closed pipeline orchestrating Layers 1 through 4."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax

from mads_jax.ontology import GapRegister, Ontology
from mads_jax.verifier.conservation import verify_callable_conservation
from mads_jax.verifier.empirical import verify_empirical_and_certify
from mads_jax.verifier.gradients import verify_gradients
from mads_jax.verifier.structure import verify_structure
from mads_jax.verifier.types import (
    CausalLevel,
    ClaimType,
    EpistemicCertificate,
    GradientFidelityReport,
    LayerResult,
    ParamChannel,
    ResultGrade,
    Tier1Entry,
    Tier3Metadata,
    VerifierConfig,
)


@dataclass(frozen=True)
class VerifierRun:
    """Complete result of running the four-layer verifier stack."""

    verification_passed: bool
    validation_passed: bool
    layers: tuple[LayerResult, ...]
    gradient_report: GradientFidelityReport | None
    certificate: EpistemicCertificate


def run_four_layer_verifier(
    *,
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    ontology: Ontology,
    tier1_entries: Sequence[Tier1Entry],
    tier3_metadata: Sequence[Tier3Metadata],
    params: Mapping[str, float],
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array],
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
    goal_counts: Mapping[str, int],
    code_and_data_hashes: Mapping[str, str],
    config: VerifierConfig | None = None,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    discarded_branch_params: Sequence[Mapping[str, float]] = (),
    weighted_goal_coverage: float | None = None,
    three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
    quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
    rmse_bar: float | None = None,
    require_verification: bool = False,
    tier2a_penalty_names: Sequence[str] = (),
    tier2b_metric_fns: Mapping[str, Callable[[dict[str, jax.Array]], jax.Array]] | None = None,
    quine_param_shifts: Mapping[str, float] | None = None,
    result_grade: ResultGrade = "fitted_conditional",
    claim_type: ClaimType = "forecast",
    causal_level: CausalLevel | None = None,
    what_if_boundary: Mapping[str, Any] | None = None,
    confinement_cost: Mapping[str, float] | None = None,
    gap_register: GapRegister | None = None,
    previous_gap_register: GapRegister | None = None,
    owner_ruling_id: str | None = None,
) -> VerifierRun:
    """Execute Layers 1 through 4 and emit a structured EpistemicCertificate.

    When ``require_verification=True``, Layer 4 empirical scoring is blocked fail-closed
    whenever Layers 1 through 3 fail.
    """
    cfg = config or VerifierConfig()
    bounds: dict[str, tuple[float, float]] = {}
    channels: dict[str, ParamChannel] = {}
    for meta in tier3_metadata:
        bounds.update(meta.domain_of_acceptance)
        for pname in meta.parameter_names:
            channels[pname] = meta.channel

    layer1 = verify_structure(ontology, tier1_entries, tier3_metadata, default_params=params)
    layer2 = verify_callable_conservation(
        ontology,
        residual_fn,
        params,
        bounds,
        cfg,
        nonnegative_fn=nonnegative_fn,
    )
    layer3, grad_report = verify_gradients(
        objective_fn,
        params,
        bounds,
        cfg,
        param_channels=channels,
        sharp_objective_fn=sharp_objective_fn,
        smooth_trajectory_fn=smooth_trajectory_fn,
        sharp_trajectory_fn=sharp_trajectory_fn,
        branch_probe_fn=branch_probe_fn,
        discarded_branch_params=discarded_branch_params,
    )
    verification_passed = layer1.passed and layer2.passed and layer3.passed
    if require_verification and not verification_passed:
        layer4 = LayerResult(
            layer=4,
            name="empirical_validation",
            passed=False,
            errors=(
                "Layer 4 empirical validation blocked because verification (Layers 1-3) failed.",
            ),
            kind="validation",
        )
        cert = EpistemicCertificate(
            domain=domain,
            model_name=model_name,
            goal_ontology_version=goal_ontology_version,
            verification_passed=False,
            validation_passed=False,
            weighted_goal_coverage=weighted_goal_coverage,
            goal_counts=dict(goal_counts),
            empirical_reliability={},
            tier2b_regularity_results={},
            three_stage_diagnostics={},
            jacobian_well_determined=0,
            jacobian_total_params=len(params),
            quine_swap_sensitivity={},
            exact_rule_restoration_gap=None,
            dormant_branches=(),
            domain_of_acceptance=dict(bounds),
            code_and_data_hashes=dict(code_and_data_hashes),
            notes=(
                "Layer 4 scoring skipped because require_verification=True and Layers 1-3 failed.",
            ),
            result_grade=result_grade,
            claim_type=claim_type,
            causal_level=causal_level,
            what_if_boundary=dict(what_if_boundary or {}),
            confinement_cost=dict(confinement_cost or {}),
        )
        return VerifierRun(
            verification_passed=False,
            validation_passed=False,
            layers=(layer1, layer2, layer3, layer4),
            gradient_report=grad_report,
            certificate=cert,
        )

    layer4, cert = verify_empirical_and_certify(
        domain=domain,
        model_name=model_name,
        goal_ontology_version=goal_ontology_version,
        verification_passed=verification_passed,
        predictions=predictions,
        targets=targets,
        tier2b_checks=tier2b_checks,
        outputs_fn=outputs_fn,
        params=params,
        domain_of_acceptance=bounds,
        goal_counts=goal_counts,
        weighted_goal_coverage=weighted_goal_coverage,
        gradient_report=grad_report,
        code_and_data_hashes=code_and_data_hashes,
        three_stage_diagnostics=three_stage_diagnostics,
        quine_swap_outputs=quine_swap_outputs,
        rmse_bar=rmse_bar,
        tier2a_penalty_names=tier2a_penalty_names,
        ontology=ontology,
        tier2b_metric_fns=tier2b_metric_fns,
        quine_param_shifts=quine_param_shifts,
        result_grade=result_grade,
        claim_type=claim_type,
        causal_level=causal_level,
        what_if_boundary=what_if_boundary,
        confinement_cost=confinement_cost,
        gap_register=gap_register,
        previous_gap_register=previous_gap_register,
        owner_ruling_id=owner_ruling_id,
    )
    return VerifierRun(
        verification_passed=verification_passed,
        validation_passed=layer4.passed,
        layers=(layer1, layer2, layer3, layer4),
        gradient_report=grad_report,
        certificate=cert,
    )
