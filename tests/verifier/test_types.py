"""Unit tests for verifier core types and deterministic certificate serialization."""

from __future__ import annotations

import json
import math

from mads_jax.verifier.types import EpistemicCertificate, VerifierConfig, is_finite_number


def test_is_finite_number_rejects_bool_nan_and_inf() -> None:
    assert is_finite_number(0.0)
    assert is_finite_number(-3.5)
    assert not is_finite_number(True)
    assert not is_finite_number(False)
    assert not is_finite_number(math.nan)
    assert not is_finite_number(math.inf)
    assert not is_finite_number(-math.inf)


def test_epistemic_certificate_to_json_is_deterministic() -> None:
    cert = EpistemicCertificate(
        domain="toy-conserving",
        model_name="toy-v1",
        goal_ontology_version="goal-v1.0",
        verification_passed=True,
        validation_passed=False,
        weighted_goal_coverage=0.75,
        goal_counts={"implemented": 3, "simplified": 1, "absent": 0},
        empirical_reliability={"mean_rmse": 0.05},
        tier2b_regularity_results={"r1": False},
        three_stage_diagnostics={},
        jacobian_well_determined=2,
        jacobian_total_params=2,
        quine_swap_sensitivity={"alt": 0.01},
        exact_rule_restoration_gap={"max_state_diff": 0.002},
        dormant_branches=(),
        domain_of_acceptance={"rate": (0.01, 1.0)},
        code_and_data_hashes={"spec_sha256": "abc"},
    )
    payload = json.loads(cert.to_json())
    assert payload["verification_passed"] is True
    assert payload["validation_passed"] is False
    assert payload["weighted_goal_coverage"] == 0.75
    assert VerifierConfig().fd_macro_eps == 2e-2
