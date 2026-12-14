"""Layer 4 empirical validation, NaN rejection, Jacobian SVD, and certificate tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._precision import enable_float64
from mads_jax.verifier.empirical import (
    compute_empirical_errors,
    jacobian_well_determined_count,
    verify_empirical_and_certify,
)

enable_float64()


def test_compute_empirical_errors_rejects_nan_and_inf() -> None:
    _, errs_nan = compute_empirical_errors({"y": [1.0, float("nan")]}, {"y": [1.0, 2.0]})
    assert errs_nan
    assert any("NaN or Inf" in e for e in errs_nan)

    _, errs_inf = compute_empirical_errors({"y": [1.0, 2.0]}, {"y": [1.0, float("inf")]})
    assert errs_inf


def test_layer4_separates_verification_from_validation_and_counts_jacobian_rank() -> None:
    def outputs_fn(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {
            "y1": p["a"] * jnp.asarray([1.0, 2.0], dtype=jnp.float64),
            "y2": p["b"] * jnp.asarray([2.0, -1.0], dtype=jnp.float64),
        }

    well, total, sv = jacobian_well_determined_count(outputs_fn, {"a": 1.0, "b": 1.0})
    assert total == 2
    assert well == 2
    assert np.all(np.isfinite(sv))

    # Violating a Tier-2b regularity fails validation while preserving verification_passed=True
    layer4, cert = verify_empirical_and_certify(
        domain="toy",
        model_name="toy-v1",
        goal_ontology_version="goal-v1.0",
        verification_passed=True,
        predictions={"y": [1.0, 2.0]},
        targets={"y": [1.0, 2.0]},
        tier2b_checks={"must_exceed_five": lambda preds: max(preds["y"]) > 5.0},
        outputs_fn=outputs_fn,
        params={"a": 1.0, "b": 1.0},
        domain_of_acceptance={"a": (0.1, 2.0), "b": (0.1, 2.0)},
        goal_counts={"implemented": 2, "simplified": 0, "absent": 0},
        weighted_goal_coverage=1.0,
        gradient_report=None,
        code_and_data_hashes={"spec_sha256": "deadbeef"},
        quine_swap_outputs={"alt_tier1": {"y": [1.1, 2.1]}},
    )
    assert not layer4.passed
    assert cert.verification_passed is True
    assert cert.validation_passed is False
    assert cert.jacobian_well_determined == 2
    assert cert.quine_swap_sensitivity["alt_tier1"] > 0.0


def test_layer4_rejects_empty_arrays_fail_closed() -> None:
    layer4, cert = verify_empirical_and_certify(
        domain="toy",
        model_name="empty-series",
        goal_ontology_version="v1",
        verification_passed=True,
        predictions={"y": []},
        targets={"y": []},
        tier2b_checks={},
        outputs_fn=lambda p: {"y": p["a"]},
        params={"a": 1.0},
        domain_of_acceptance={"a": (0.1, 2.0)},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 0},
        weighted_goal_coverage=1.0,
        gradient_report=None,
        code_and_data_hashes={},
        rmse_bar=0.5,
    )
    assert not layer4.passed
    assert cert.validation_passed is False
    assert any("empty array" in e for e in layer4.errors)
