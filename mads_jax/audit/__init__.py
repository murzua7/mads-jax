"""The audit: Table 2 rows, identifiability, causal claims checked against derivatives, and
validation of the ontology's regularities against a run."""

from __future__ import annotations

from mads_jax.audit.claims import ClaimResult, IRFClaimResult, check_claims, check_claims_irf
from mads_jax.audit.identify import (
    ChannelIdentifiability,
    Identifiability,
    channel_identifiability,
    identifiability,
    model_mechanisms,
)
from mads_jax.audit.reverse_sweep_adjoint import (
    K1AdjointCertResult,
    VBDConfig,
    certify_k1_adjoint,
    equation_level_ift_adjoint,
    solve_vbd,
)
from mads_jax.audit.salto_adjoint_audit import (
    BurgersConfig,
    ConvEncoderParams,
    LiftedOperatorModel,
    SALTOAdjointAuditResult,
    audit_surrogate_adjoint_amplification,
    compute_linearized_propagator,
    fit_lifted_operator,
    make_planted_blowup_surrogate,
)
from mads_jax.audit.table import ABSENT, PARTIAL, SATISFIED, Audit, Scan, audit, scan_function
from mads_jax.audit.validation import (
    RegularitySensitivity,
    ThreeStageResult,
    ValidationResult,
    check_tier2_disjointness,
    linked_regularities,
    regularity_sensitivity,
    validate,
    validate_three_stage,
)

__all__ = [
    "ABSENT",
    "PARTIAL",
    "SATISFIED",
    "Audit",
    "BurgersConfig",
    "ChannelIdentifiability",
    "ClaimResult",
    "ConvEncoderParams",
    "IRFClaimResult",
    "Identifiability",
    "K1AdjointCertResult",
    "LiftedOperatorModel",
    "RegularitySensitivity",
    "SALTOAdjointAuditResult",
    "Scan",
    "ThreeStageResult",
    "VBDConfig",
    "ValidationResult",
    "audit",
    "audit_surrogate_adjoint_amplification",
    "certify_k1_adjoint",
    "channel_identifiability",
    "check_claims",
    "check_claims_irf",
    "check_tier2_disjointness",
    "compute_linearized_propagator",
    "equation_level_ift_adjoint",
    "fit_lifted_operator",
    "identifiability",
    "linked_regularities",
    "make_planted_blowup_surrogate",
    "model_mechanisms",
    "regularity_sensitivity",
    "scan_function",
    "solve_vbd",
    "validate",
    "validate_three_stage",
]
