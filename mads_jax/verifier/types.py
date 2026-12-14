"""Core typed data structures for the four-layer conserving simulator verifier."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Tier1Kind = Literal["enacted_rule", "measured_constant", "dated_input"]
ParamChannel = Literal["continuous", "smooth_switch", "hybrid"]
GradientMode = Literal["exact", "directional", "auto"]
CheckKind = Literal["verification", "validation"]
ResultGrade = Literal["by_construction", "across_all_completions", "fitted_conditional"]
ClaimType = Literal["forecast", "structural_explanation", "policy_counterfactual"]
CausalLevel = Literal["level_2_intervention", "level_3_abduction"]


def is_finite_number(value: float) -> bool:
    """Return True iff value is a real finite float (rejects bool, NaN, and Inf)."""
    if isinstance(value, bool):
        return False
    return math.isfinite(float(value))


@dataclass(frozen=True)
class VerifierConfig:
    """Numerical thresholds for the four-layer conserving simulator verifier."""

    conservation_tol: float = 1e-12
    fd_eps: float = 1e-6
    fd_cosine_min: float = 0.99999
    fd_rel_tol: float = 1e-5
    fd_active_threshold: float = 1e-6
    check_macro_fd: bool = True
    fd_macro_eps: float = 2e-2
    fd_macro_active_threshold: float = 1e-6
    fd_macro_dead_ratio: float = 1e-6
    vmap_jit_tol: float = 1e-12
    n_conservation_draws: int = 8
    declared_slope_departures: tuple[str, ...] = ()
    seed: int = 0
    gradient_mode: GradientMode = "auto"
    directional_param_threshold: int = 200
    directional_n_probes: int = 64


@dataclass(frozen=True)
class Tier1Entry:
    """Three-way Tier-1 declaration separating enacted rules, measured constants, and inputs."""

    name: str
    kind: Tier1Kind
    unit: str
    source: str
    value: float | None = None
    uncertainty_low: float | None = None
    uncertainty_high: float | None = None
    validity_start: str = ""
    validity_end: str = ""
    regime: str = ""


@dataclass(frozen=True)
class Tier3Metadata:
    """Declared joining rules, idealisations, channel, and acceptance bounds for a Tier-3 rule."""

    mechanism: str
    parameter_names: tuple[str, ...]
    joining_rule: str
    idealisations: tuple[str, ...]
    domain_of_acceptance: dict[str, tuple[float, float]]
    channel: ParamChannel = "continuous"


@dataclass(frozen=True)
class LayerResult:
    """Structured pass/fail verdict emitted by one verifier layer."""

    layer: int
    name: str
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    kind: CheckKind = "verification"
    blind_spots: tuple[str, ...] = ()


@dataclass(frozen=True)
class BranchActivationReport:
    """Activation fractions for conditional branches across rollouts."""

    activations: dict[str, float]
    dormant_branches: tuple[str, ...]


@dataclass(frozen=True)
class ExactRuleRestorationReport:
    """Forward divergence between smooth surrogate and unsmoothed sharp discrete rule."""

    max_state_diff: float
    objective_diff: float
    relative_objective_diff: float


@dataclass(frozen=True)
class GradientFidelityReport:
    """Layer 3 gradient-fidelity, channel-split, exact-rule restoration, and JAX contract report."""

    passed: bool
    cosine_similarity: float
    max_relative_error: float
    sign_flips: int
    active_coordinates: int
    channel_metrics: dict[str, dict[str, float]]
    jit_max_diff: float
    vmap_max_diff: float
    boundary_grad_finite: bool
    zero_grad_finite: bool
    discarded_branch_grad_finite: bool
    exact_rule_restoration: ExactRuleRestorationReport | None = None
    branch_activations: BranchActivationReport | None = None
    dead_threshold_coordinates: tuple[str, ...] = ()
    macro_sign_flips: int = 0
    macro_cosine_similarity: float | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EpistemicCertificate:
    """Certificate separating verification, validation, coverage, and reliability."""

    domain: str
    model_name: str
    goal_ontology_version: str
    verification_passed: bool
    validation_passed: bool
    weighted_goal_coverage: float | None
    goal_counts: dict[str, int]
    empirical_reliability: dict[str, float]
    tier2b_regularity_results: dict[str, bool]
    three_stage_diagnostics: dict[str, dict[str, float]]
    jacobian_well_determined: int
    jacobian_total_params: int
    quine_swap_sensitivity: dict[str, float]
    exact_rule_restoration_gap: dict[str, float] | None
    dormant_branches: tuple[str, ...]
    domain_of_acceptance: dict[str, tuple[float, float]]
    code_and_data_hashes: dict[str, str]
    notes: tuple[str, ...] = ()
    result_grade: ResultGrade = "fitted_conditional"
    claim_type: ClaimType = "forecast"
    causal_level: CausalLevel | None = None
    what_if_boundary: dict[str, Any] = field(default_factory=dict)
    confinement_cost: dict[str, float] = field(default_factory=dict)
    quine_rmse_delta: dict[str, float] = field(default_factory=dict)
    quine_param_shifts: dict[str, float] = field(default_factory=dict)
    tier2b_sensitivities: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize certificate deterministically to JSON."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)
