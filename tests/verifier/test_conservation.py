"""Layer 2 Tier-0 static and runtime float64 conservation tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mads_jax._precision import enable_float64
from mads_jax.ontology import Ontology
from mads_jax.verifier.conservation import check_static_flow_balance, verify_callable_conservation
from mads_jax.verifier.types import VerifierConfig

enable_float64()


def _conserving_ontology(balanced: bool = True) -> Ontology:
    onto = Ontology("toy-conservation")
    onto.agent_type("pool", capacity=1, description="Two conserving pools.")
    onto.quantity("pool", "a", kind="stock", unit="units")
    onto.quantity("pool", "b", kind="stock", unit="units")
    onto.conserved(
        "total",
        ["pool.a", "pool.b"],
        credential="rank 1: internal transfer conserves total mass",
    )
    onto.mechanism(
        "move_rule",
        closures=["linear_transfer"],
        credential="rank 3: illustrative, linear transfer between pools",
        generative_process="Pool A transfers a bounded fraction of stock into Pool B at each step.",
        consequences="Preserves total mass identically across both pools at every step.",
    )
    legs = {"pool.a": -1, "pool.b": 1} if balanced else {"pool.a": -1, "pool.b": 2}
    onto.flow("move_ab", legs, mechanism="move_rule")
    return onto


def test_static_flow_balance_passes_and_rejects_leak() -> None:
    ok_errs, checked = check_static_flow_balance(_conserving_ontology(balanced=True))
    assert not ok_errs
    assert checked == 1

    bad_errs, _ = check_static_flow_balance(_conserving_ontology(balanced=False))
    assert bad_errs
    assert "compile-time Tier-0 violation" in bad_errs[0]


def test_callable_conservation_passes_and_rejects_planted_faults() -> None:
    onto = _conserving_ontology(balanced=True)
    cfg = VerifierConfig(n_conservation_draws=4, seed=0)
    params = {"rate": 0.3}
    bounds = {"rate": (0.05, 0.85)}

    def clean_res(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        moved = p["rate"] * jnp.asarray(1.0, dtype=jnp.float64)
        a_next = jnp.asarray(1.0, dtype=jnp.float64) - moved
        b_next = moved
        return {"mass": (a_next + b_next) - jnp.asarray(1.0, dtype=jnp.float64)}

    def clean_nonneg(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        moved = p["rate"] * jnp.asarray(1.0, dtype=jnp.float64)
        return {"a": jnp.asarray(1.0, dtype=jnp.float64) - moved, "b": moved}

    ok = verify_callable_conservation(
        onto, clean_res, params, bounds, cfg, nonnegative_fn=clean_nonneg
    )
    assert ok.passed, ok.errors

    # Planted 1e-6 leak must fail closed
    def leaky_res(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"mass": jnp.asarray(1e-6, dtype=jnp.float64) + 0.0 * p["rate"]}

    leak = verify_callable_conservation(onto, leaky_res, params, bounds, cfg)
    assert not leak.passed
    assert any("exceeds limit" in e for e in leak.errors)

    # Planted -1e-4 negativity violation must fail closed
    def neg_stock(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"a": jnp.asarray(-1e-4, dtype=jnp.float64) + 0.0 * p["rate"]}

    neg = verify_callable_conservation(
        onto, clean_res, params, bounds, cfg, nonnegative_fn=neg_stock
    )
    assert not neg.passed
    assert any("positivity violation" in e for e in neg.errors)

    # Planted NaN residual must fail closed
    def nan_res(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"mass": jnp.asarray(jnp.nan, dtype=jnp.float64) + 0.0 * p["rate"]}

    nan_out = verify_callable_conservation(onto, nan_res, params, bounds, cfg)
    assert not nan_out.passed
    assert any("NaN or Inf" in e for e in nan_out.errors)
