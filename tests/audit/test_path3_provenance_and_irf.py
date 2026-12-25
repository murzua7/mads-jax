"""Tests for Path 3 ontology provenance fields and multi-horizon funded IRF claim audits."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from builders import economy, mechanism

from mads_jax._errors import OntologyError
from mads_jax.audit import IRFClaimResult, check_claims_irf
from mads_jax.model import Model
from mads_jax.ontology import (
    CounterpartSpec,
    Ontology,
    RegimeScope,
    SourceAnchor,
)
from mads_jax.ontology.io import content_hash, from_toml, to_toml
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)


def _two_stock_sign_flip_model(
    *,
    regime_scope: RegimeScope | None = None,
    counterpart: CounterpartSpec | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build a conserving two-stock model whose response flips sign between horizon 1 and 4."""
    o = Ontology("two-stock-irf")
    o.agent_type("cells", capacity=2)
    o.quantity("cells", "a", "stock", unit="units")
    o.quantity("cells", "b", "stock", unit="units")
    o.quantity("cells", "y", "signal", unit="index")
    o.conserved("mass", ["cells.a", "cells.b"], credential="rank 1: mass conservation")
    mechanism(o, "decay", sets=["cells.y"])
    o.flow("a_to_b", {"cells.a": -1.0, "cells.b": 1.0}, mechanism="decay")
    o.observation("obs_a", reads=["cells.a"], credential="rank 1: def", tier=0)
    o.observation("obs_b", reads=["cells.b"], credential="rank 1: def", tier=0)
    o.observation("obs_y", reads=["cells.y"], credential="rank 1: def", tier=3)
    o.claim(
        "a_raises_y_short",
        cause="sum(cells.a)",
        effect="obs_y",
        sign="+",
        lag="within_step",
        credential="rank 3: stylized short-run response",
        source_anchor=SourceAnchor(
            source_id="paper_2024",
            sha256="a" * 64,
            start_char=10,
            end_char=52,
            quote="Raising stock A raises readout Y immediately.",
        ),
        counterpart=counterpart,
        regime_scope=regime_scope,
    )
    o.opening("synthetic opening", sources=["synthetic"])
    o.check()

    m = Model(o)
    m.param("rate", 0.35, "interval", lo=0.01, hi=0.9, mechanism="decay")
    m.param("beta_b", 1.2, "interval", lo=0.1, hi=10.0, mechanism="decay")

    @m.implements("decay", reads=("cells.a", "cells.b"))
    def _decay(q: Any, p: Any) -> dict[str, jax.Array]:
        a = q.cells.a
        b = q.cells.b
        # Safe smooth positive branch with a boundary at zero (tests discarded branch grads)
        pos_a = jnp.where(a > 0.0, a, 0.0)
        flow = p.rate * pos_a
        a_next = a - flow
        b_next = b + flow
        y_val = a_next - p.beta_b * b_next
        return {"a_to_b": flow, "cells.y": y_val}

    m.observe("obs_a", lambda q: jnp.sum(q.cells.a))
    m.observe("obs_b", lambda q: jnp.sum(q.cells.b))
    m.observe("obs_y", lambda q: jnp.sum(q.cells.y))

    built = m.build()
    state, _ = built.zeros()
    state["agents"]["cells"]["a"] = jnp.array([2.0, 2.0], dtype=jnp.float64)
    state["agents"]["cells"]["b"] = jnp.array([0.1, 0.1], dtype=jnp.float64)
    state["agents"]["cells"]["y"] = jnp.array([0.0, 0.0], dtype=jnp.float64)
    return built, built.init_params(), state


def test_provenance_omission_preserves_toml_hash_and_roundtrips() -> None:
    base = economy()
    base.claim(
        "credit_loans",
        cause="sum(banks.loans)",
        effect="total_credit",
        sign="+",
        lag="within_step",
        credential="rank 3: accounting link",
    )
    base_toml = to_toml(base)
    base_hash = content_hash(base)
    assert "source_anchor" not in base_toml
    assert "counterpart" not in base_toml
    assert "regime_scope" not in base_toml
    assert content_hash(from_toml(base_toml)) == base_hash

    anchored = economy()
    anchor = SourceAnchor(
        source_id="smith_2022",
        sha256="b" * 64,
        start_char=0,
        end_char=35,
        quote="Higher loans lift aggregate credit.",
    )
    cp = CounterpartSpec(quantity="firms.debt", ratio=1.0, description="matched loan liability")
    reg = RegimeScope(condition="normal_rates", window="2000-2019", horizon=2)
    anchored.claim(
        "credit_loans",
        cause="sum(banks.loans)",
        effect="total_credit",
        sign="+",
        lag="within_step",
        credential="rank 3: accounting link",
        source_anchor=anchor,
        counterpart=cp,
        regime_scope=reg,
    )
    anchored.regularity(
        "credit_level",
        credential="rank 3: panel average",
        reference=10.0,
        observation="total_credit",
        source_anchor=anchor,
        regime_scope=reg,
    )
    anchored.check()
    roundtripped = from_toml(to_toml(anchored))
    assert content_hash(roundtripped) == content_hash(anchored)
    assert content_hash(roundtripped) != base_hash
    rt_claim = roundtripped.entries["credit_loans"]
    assert rt_claim.source_anchor == anchor
    assert rt_claim.counterpart == cp
    assert rt_claim.regime_scope == reg


def test_provenance_validation_rejects_malformed_fields() -> None:
    o = economy()
    o.claim(
        "bad_claim",
        cause="sum(banks.loans)",
        effect="total_credit",
        sign="+",
        lag="within_step",
        credential="rank 3: test",
        source_anchor=SourceAnchor(source_id="", start_char=10, end_char=5),
        counterpart=CounterpartSpec(quantity="banks.nonexistent", ratio=float("nan")),
        regime_scope=RegimeScope(condition=" ", horizon=0),
    )
    with pytest.raises(OntologyError) as exc_info:
        o.check()
    msg = str(exc_info.value)
    assert "source_anchor.source_id" in msg
    assert "start_char < end_char" in msg
    assert "counterpart" in msg
    assert "regime_scope.condition" in msg
    assert "regime_scope.horizon" in msg


def test_check_claims_irf_horizon_flip_and_funded_counterpart() -> None:
    # 1. Unfunded shock (dA=+1, dB=0): short-run h=1 is positive (+0.23), h=4 flips negative (-0.81)
    built_u, params_u, state_u = _two_stock_sign_flip_model(counterpart=None)
    draws_u = [
        params_u,
        {**params_u, "rate": params_u["rate"] + jnp.asarray(0.15, dtype=jnp.float64)},
    ]
    res_u = check_claims_irf(
        built_u,
        params_u,
        state_u,
        {},
        steps=6,
        key=jax.random.key(0),
        horizons=(1, 4),
        param_draws=draws_u,
        shock_size=1e-2,
    )
    assert len(res_u) == 2
    by_h_u: dict[int, IRFClaimResult] = {r.horizon: r for r in res_u}
    assert by_h_u[1].irf_mean > 0.0
    assert by_h_u[1].jvp_mean > 0.0
    assert by_h_u[1].sign_compatibility == 1.0
    assert by_h_u[1].status == "compatible"
    assert by_h_u[4].irf_mean < 0.0
    assert by_h_u[4].jvp_mean < 0.0
    assert by_h_u[4].sign_compatibility == 0.0
    assert by_h_u[4].status == "incompatible"

    # 2. Funded counterpart (dA=+1, dB=-1) preserves total mass A+B and keeps h=4 positive
    cp = CounterpartSpec(quantity="cells.b", ratio=-1.0, description="mass-preserving shift")
    built_f, params_f, state_f = _two_stock_sign_flip_model(counterpart=cp)
    res_f = check_claims_irf(
        built_f,
        params_f,
        state_f,
        {},
        steps=6,
        key=jax.random.key(0),
        horizons=(1, 4),
        param_draws=[params_f],
        shock_size=1e-2,
    )
    by_h_f: dict[int, IRFClaimResult] = {r.horizon: r for r in res_f}
    assert by_h_f[1].counterpart == "cells.b"
    assert by_h_f[1].irf_mean > 0.0 and by_h_f[4].irf_mean > 0.0
    assert by_h_f[4].status == "compatible"


def test_check_claims_irf_regime_fails_closed() -> None:
    scope = RegimeScope(condition="high_stock_a")
    built, params, state = _two_stock_sign_flip_model(regime_scope=scope)

    unmatched = check_claims_irf(
        built,
        params,
        state,
        {},
        steps=3,
        key=jax.random.key(0),
        horizons=(1,),
    )
    assert len(unmatched) == 1
    assert unmatched[0].status == "untested_regime"
    assert unmatched[0].n_regime_matched == 0
    assert math.isnan(unmatched[0].sign_compatibility)

    matched = check_claims_irf(
        built,
        params,
        state,
        {},
        steps=3,
        key=jax.random.key(0),
        horizons=(1,),
        regime_predicates={
            "high_stock_a": lambda st: float(jnp.sum(st["agents"]["cells"]["a"])) > 1.0
        },
    )
    assert matched[0].status == "compatible"
    assert matched[0].n_regime_matched == 1


def test_check_claims_irf_rejects_nan_and_passes_jax_trace_grad_checks() -> None:
    built, params, state = _two_stock_sign_flip_model()
    with pytest.raises(ValueError, match="shock_size"):
        check_claims_irf(
            built,
            params,
            state,
            {},
            steps=3,
            key=jax.random.key(0),
            horizons=(1,),
            shock_size=float("nan"),
        )

    nan_params = {**params, "rate": jnp.asarray(float("nan"), dtype=jnp.float64)}
    with pytest.raises(ValueError, match="Non-finite"):
        check_claims_irf(
            built,
            nan_params,
            state,
            {},
            steps=3,
            key=jax.random.key(0),
            horizons=(1,),
        )

    # Mandatory JAX jit + vmap trace parity and boundary/zero/discarded jnp.where branch grad check
    def run_y(rate_scalar: Any, a0_scalar: Any) -> Any:
        st_local = {
            "agents": {
                "cells": {
                    "a": jnp.array([a0_scalar, a0_scalar], dtype=jnp.float64),
                    "b": jnp.array([0.1, 0.1], dtype=jnp.float64),
                    "y": jnp.array([0.0, 0.0], dtype=jnp.float64),
                }
            }
        }
        p_local = {**params, "rate": rate_scalar}
        _, traj = simulate(built, p_local, st_local, {}, steps=3, key=jax.random.key(0))
        return traj.observations["obs_y"][-1]

    rates = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float64)
    a0s = jnp.array([2.0, 0.0, -1.0], dtype=jnp.float64)
    jitted_vmap = jax.jit(jax.vmap(run_y))
    v_vals = jitted_vmap(rates, a0s)
    assert jnp.all(jnp.isfinite(v_vals))
    for i in range(3):
        assert math.isclose(float(v_vals[i]), float(run_y(rates[i], a0s[i])), rel_tol=1e-12)

    grad_fn = jax.jit(jax.grad(run_y, argnums=(0, 1)))
    for a0_boundary in (2.0, 0.0, -1.0):
        g_rate, g_a0 = grad_fn(jnp.asarray(0.35, dtype=jnp.float64), jnp.asarray(a0_boundary))
        assert math.isfinite(float(g_rate))
        assert math.isfinite(float(g_a0))
