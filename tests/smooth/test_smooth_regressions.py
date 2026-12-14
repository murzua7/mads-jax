"""Regression tests for smooth stand-ins, ledger and layout edge cases.

Written before the fixes and seen to fail, then the fixes were made. Finding 9 (the
rounding bound's wording) is a design-text change, not a code change.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import economy, mechanism

import mads_jax.smooth as S
from mads_jax import BuildError
from mads_jax.core import Layout

jax.config.update("jax_enable_x64", True)


# --- findings 1, 2 and 8: rationing never delivers a negative amount, and has finite gradients
@pytest.mark.parametrize("tau", [1.0, 0.1, 1e-3])
def test_f1_rationing_with_no_supply_delivers_nothing_and_nothing_negative(tau: float) -> None:
    got = np.asarray(S.ration("r2_ration", jnp.array([1.0, 1.0]), 0.0, tau))
    assert np.all(got >= 0.0)
    np.testing.assert_allclose(got, 0.0, atol=1e-12)


def test_f1_rationing_is_never_negative_on_a_grid() -> None:
    demand = jnp.array([0.5, 1.0, 2.0])
    for supply in np.linspace(0.0, 6.0, 61):
        for tau in (1.0, 0.1, 1e-3):
            assert np.all(np.asarray(S.ration("r2_ration", demand, supply, tau)) >= 0.0)


def test_f2_rationing_gradient_is_finite_at_zero_demand() -> None:
    g = jax.grad(lambda d: jnp.sum(S.ration("r2_ration", d, 1.0, 0.1)))(jnp.zeros(3))
    assert np.all(np.isfinite(np.asarray(g)))
    gs = jax.grad(lambda s: jnp.sum(S.ration("r2_ration", jnp.ones(3), s, 0.1)))(0.0)
    assert np.isfinite(float(gs))


# --- finding 3: validate checks masks and precision ---------------------------------------
def test_f3_validate_refuses_bad_masks_and_float32() -> None:
    o = economy()
    mechanism(o, "entry_exit")
    o.agent_type("startups", capacity=4, opening_count=2, turnover_mechanism="entry_exit")
    lay = Layout.from_ontology(o)
    state, statics = lay.zeros()
    state["agents"]["startups"]["alive"] = jnp.array([0.5, 2.0, jnp.nan, -1.0])
    state["agents"]["banks"]["loans"] = jnp.zeros(2, dtype=jnp.float32)
    with pytest.raises(BuildError) as info:
        lay.validate(state, statics)
    text = str(info.value)
    assert "agents/startups/alive must hold only 0.0 and 1.0" in text
    assert "agents/banks/loans must be float64" in text
    state, statics = lay.zeros()
    state["agents"]["banks"]["loans"] = jnp.zeros(2, dtype=jnp.float32)
    lay.validate(state, statics, allow_float32=True)


# --- finding 4: sparsemax stays on the simplex at extreme scales ---------------------------
@pytest.mark.parametrize(
    ("u", "tau"),
    [(jnp.full(4, 1e8), 1e-8), (jnp.full(20, 0.5), 1e-14), (jnp.full(4, -1e15), 1e-3)],
)
def test_f4_sparse_choice_handles_equal_inputs_at_extreme_scales(u: jax.Array, tau: float) -> None:
    p = np.asarray(S.choice_sparse("r2_sparse", u, tau))
    np.testing.assert_allclose(p, 1.0 / u.shape[0], rtol=1e-12)
    g = jax.grad(lambda v: S.choice_sparse("r2_sparse", v, tau)[0])(u)
    assert np.all(np.isfinite(np.asarray(g)))


# --- finding 5: the algebraic stand-ins do not overflow ------------------------------------
def test_f5_algebraic_stand_ins_do_not_overflow() -> None:
    assert float(S.step_algebraic("r2_alg", 1e155, 0.0, 1.0)) == pytest.approx(1.0)
    assert float(S.step_algebraic("r2_alg", -1e155, 0.0, 1.0)) == pytest.approx(0.0)
    assert float(S.relu_square("r2_rsq", 1e160, 1.0)) == pytest.approx(1e160, rel=1e-12)
    assert float(S.relu_square("r2_rsq", -1e160, 1.0)) >= 0.0
    assert float(S.abs_smooth("r2_abs", 1e160, 1.0)) == pytest.approx(1e160, rel=1e-12)


# --- finding 6: the schedule passes through 0, and refuses unsorted knots ------------------
def test_f6_schedule_passes_through_zero_with_a_negative_knot() -> None:
    knots, slopes = jnp.array([-1.0, 2.0]), jnp.array([0.0, 1.0, 3.0])
    for mode in (False, True):
        with S.exact(mode):
            assert float(S.piecewise_linear("r2_pw", 0.0, knots, slopes, 0.01)) == pytest.approx(
                0.0, abs=1e-12
            )
    with S.exact():
        x = jnp.array([-2.0, 1.0, 3.0])
        np.testing.assert_allclose(
            np.asarray(S.piecewise_linear("r2_pw", x, knots, slopes, 0.01)),
            [-1.0, 1.0, 5.0],
            atol=1e-12,
        )


def test_f6_unsorted_knots_refused() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        S.piecewise_linear("r2_pw", 1.0, jnp.array([2.0, 1.0]), jnp.array([0.0, 1.0, 2.0]), 0.1)


# --- finding 7: sparsemax is exact outside its band ----------------------------------------
def test_f7_sparse_choice_is_exact_when_the_top_gap_exceeds_tau() -> None:
    assert S.CATALOGUE["choice_sparse"].compact
    keys = jax.random.split(jax.random.key(11), 200)
    for k in keys:
        u = jax.random.normal(k, (6,))
        top2 = jnp.sort(u)[-2:]
        tau = float(top2[1] - top2[0]) * 0.99
        if tau <= 0:
            continue
        p = np.asarray(S.choice_sparse("r2_sparse", u, tau))
        # exact to rounding: the winning share is z1 - (z1 - 1), which can land one ulp below 1
        np.testing.assert_allclose(
            p, np.asarray(jax.nn.one_hot(jnp.argmax(u), 6)), rtol=0, atol=4e-16
        )
