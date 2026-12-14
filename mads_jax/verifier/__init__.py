"""Four-layer fail-closed verifier stack (structure, Tier 0, two-scale FD, empirical)."""

from __future__ import annotations

from mads_jax.verifier.certified_ste import CertifiedSTEReport, verify_certified_ste
from mads_jax.verifier.conservation import (
    check_static_flow_balance,
    verify_callable_conservation,
    verify_callable_invariants,
    verify_mads_conservation,
    verify_mads_invariants,
)
from mads_jax.verifier.directional import (
    DirectionalGradientReport,
    verify_gradients_directional,
)
from mads_jax.verifier.empirical import (
    QuineSwapReport,
    compute_empirical_errors,
    compute_three_stage_diagnostics,
    jacobian_well_determined_count,
    run_quine_swaps,
    verify_empirical_and_certify,
)
from mads_jax.verifier.gradients import verify_gradients
from mads_jax.verifier.look_ledger import (
    AppendOnlyLookLedger,
    BudgetExceededError,
    ChangeTag,
    LookLedgerError,
    LookRecord,
    PredictionSpec,
    RoundRecord,
    ScoredPrediction,
    TamperDetectedError,
    score_predictions,
)
from mads_jax.verifier.pipeline import VerifierRun, run_four_layer_verifier
from mads_jax.verifier.signatures import (
    DiagnosisKind,
    MisfitDiagnosis,
    SignatureScore,
    diagnose_misfits,
)
from mads_jax.verifier.structure import extract_tier_metadata, verify_structure
from mads_jax.verifier.types import (
    BranchActivationReport,
    CausalLevel,
    CheckKind,
    ClaimType,
    EpistemicCertificate,
    ExactRuleRestorationReport,
    GradientFidelityReport,
    GradientMode,
    LayerResult,
    ParamChannel,
    ResultGrade,
    Tier1Entry,
    Tier1Kind,
    Tier3Metadata,
    VerifierConfig,
    is_finite_number,
)

__all__ = [
    "AppendOnlyLookLedger",
    "BranchActivationReport",
    "BudgetExceededError",
    "CausalLevel",
    "CertifiedSTEReport",
    "ChangeTag",
    "CheckKind",
    "ClaimType",
    "DiagnosisKind",
    "DirectionalGradientReport",
    "EpistemicCertificate",
    "ExactRuleRestorationReport",
    "GradientFidelityReport",
    "GradientMode",
    "LayerResult",
    "LookLedgerError",
    "LookRecord",
    "MisfitDiagnosis",
    "ParamChannel",
    "PredictionSpec",
    "QuineSwapReport",
    "ResultGrade",
    "RoundRecord",
    "ScoredPrediction",
    "SignatureScore",
    "TamperDetectedError",
    "Tier1Entry",
    "Tier1Kind",
    "Tier3Metadata",
    "VerifierConfig",
    "VerifierRun",
    "check_static_flow_balance",
    "compute_empirical_errors",
    "compute_three_stage_diagnostics",
    "diagnose_misfits",
    "extract_tier_metadata",
    "is_finite_number",
    "jacobian_well_determined_count",
    "run_four_layer_verifier",
    "run_quine_swaps",
    "score_predictions",
    "verify_callable_conservation",
    "verify_callable_invariants",
    "verify_certified_ste",
    "verify_empirical_and_certify",
    "verify_gradients",
    "verify_gradients_directional",
    "verify_mads_conservation",
    "verify_mads_invariants",
    "verify_structure",
]
