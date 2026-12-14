"""Unit and planted-fault tests for randomized directional Layer 3 verification."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._precision import enable_float64
from mads_jax.verifier import VerifierConfig, verify_gradients_directional

enable_float64()


def test_directional_layer3_passes_smooth_high_dim_and_stationary_minimum() -> None:
    """Smooth high-dimensional objective and C^2 stationary minimum pass directional Layer 3."""
    p_dim = 256
    rng = np.random.default_rng(0)
    target = jnp.asarray(rng.normal(0.0, 0.3, size=(p_dim,)), dtype=jnp.float64)

    def smooth_obj(th: jax.Array) -> jax.Array:
        return jnp.mean((jnp.tanh(th) - target) ** 2) + 0.05 * jnp.mean(th**2)

    theta0 = rng.uniform(-0.8, 0.8, size=(p_dim,)).astype(np.float64)
    res, rep = verify_gradients_directional(
        smooth_obj, theta0, (-1.5, 1.5), VerifierConfig(), n_probes=32, seed=0
    )
    assert res.passed, res.errors
    assert rep.directional_cosine >= 0.99999
    assert rep.sign_flips == 0
    assert rep.dead_probe_count == 0
    assert rep.jvp_vjp_max_diff <= 1e-10
    assert rep.jit_vmap_max_diff <= 1e-12
    assert rep.boundary_zero_grad_finite
    assert rep.discarded_branch_grad_finite

    # Smooth C^2 stationary minimum at theta = 0 must NOT be falsely rejected
    def stationary_obj(th: jax.Array) -> jax.Array:
        return jnp.sum(th**2 + 0.1 * th**3)

    res_stat, _ = verify_gradients_directional(
        stationary_obj,
        np.zeros((32,), dtype=np.float64),
        (-1.0, 1.0),
        VerifierConfig(),
        n_probes=16,
    )
    assert res_stat.passed, res_stat.errors


def test_directional_layer3_supports_pytree_mapping_with_array_leaves() -> None:
    """Directional Layer 3 handles named dict pytrees containing matrix/vector neural weights."""
    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(12, 8)), dtype=jnp.float64)
    y = jnp.asarray(rng.normal(0.0, 0.3, size=(12, 4)), dtype=jnp.float64)

    def mlp_obj(params: dict[str, jax.Array]) -> jax.Array:
        h = jnp.tanh(x @ params["w1"] + params["b1"])
        pred = h @ params["w2"]
        return jnp.mean((pred - y) ** 2) + 0.01 * params["scale"] ** 2

    params = {
        "w1": rng.uniform(-0.5, 0.5, size=(8, 16)).astype(np.float64),
        "b1": np.zeros((16,), dtype=np.float64),
        "w2": rng.uniform(-0.5, 0.5, size=(16, 4)).astype(np.float64),
        "scale": 0.4,
    }
    bounds = {
        "w1": (-1.5, 1.5),
        "b1": (-1.0, 1.0),
        "w2": (-1.5, 1.5),
        "scale": (0.0, 2.0),
    }
    res, rep = verify_gradients_directional(
        mlp_obj,
        params,
        bounds,
        VerifierConfig(),
        n_probes=24,
        seed=0,
        discarded_branch_params=({"scale": 0.0},),
    )
    assert res.passed, res.errors
    assert rep.param_dim == 8 * 16 + 16 + 16 * 4 + 1
    assert rep.directional_cosine >= 0.99999
    assert rep.sign_flips == 0
    assert rep.boundary_zero_grad_finite
    assert rep.discarded_branch_grad_finite


def test_directional_layer3_rejects_dead_step_wrong_sign_and_nan_fail_closed() -> None:
    """Directional Layer 3 refuses dead hard switches, wrong-sign custom_vjp, and NaNs."""
    p_dim = 128
    rng = np.random.default_rng(1)
    w = jnp.asarray(rng.normal(0.0, 1.0, size=(p_dim,)), dtype=jnp.float64)
    w = w / jnp.linalg.norm(w)
    theta0 = np.zeros((p_dim,), dtype=np.float64)

    # 1. Dead discrete hyperplane step at distance 0.005 (passes local 1e-6 FD, fails two-scale!)
    def dead_step_obj(th: jax.Array) -> jax.Array:
        return jnp.where(jnp.dot(w, th) >= 0.005, 1.0, 0.0)

    res_naive, _ = verify_gradients_directional(
        dead_step_obj,
        theta0,
        (-1.0, 1.0),
        VerifierConfig(),
        n_probes=32,
        seed=0,
        check_macro_fd=False,
    )
    assert res_naive.passed

    res_two, rep_two = verify_gradients_directional(
        dead_step_obj,
        theta0,
        (-1.0, 1.0),
        VerifierConfig(),
        n_probes=32,
        seed=0,
        check_macro_fd=True,
    )
    assert not res_two.passed
    assert rep_two.dead_probe_count > 0

    # 2. Wrong-sign custom_vjp
    @jax.custom_vjp
    def wrong_sign_obj(th: jax.Array) -> jax.Array:
        return jnp.sum((th - 0.3) ** 2)

    def _ws_fwd(th: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.sum((th - 0.3) ** 2), th

    def _ws_bwd(th: jax.Array, g: jax.Array) -> tuple[jax.Array]:
        return (-2.0 * g * (th - 0.3),)

    wrong_sign_obj.defvjp(_ws_fwd, _ws_bwd)
    res_ws, rep_ws = verify_gradients_directional(
        wrong_sign_obj, theta0, (-1.0, 1.0), VerifierConfig(), n_probes=16, seed=0
    )
    assert not res_ws.passed
    assert rep_ws.sign_flips > 0

    # 3. NaN input, inverted bounds, out-of-bounds, and discarded jnp.where NaN-gradient refusal
    bad_theta = theta0.copy()
    bad_theta[0] = float("nan")
    res_nan, _ = verify_gradients_directional(
        lambda th: jnp.sum(th**2), bad_theta, (-1.0, 1.0), VerifierConfig(), n_probes=8
    )
    assert not res_nan.passed

    res_oob, _ = verify_gradients_directional(
        lambda th: jnp.sum(th**2), np.full((8,), 2.0), (-1.0, 1.0), VerifierConfig(), n_probes=8
    )
    assert not res_oob.passed

    res_inv, _ = verify_gradients_directional(
        lambda th: jnp.sum(th**2), np.zeros((8,)), (1.0, -1.0), VerifierConfig(), n_probes=8
    )
    assert not res_inv.passed

    def unsafe_where_sqrt(th: jax.Array) -> jax.Array:
        return jnp.sum(jnp.where(th > 0.0, jnp.sqrt(th), 0.0))

    res_unsafe, rep_unsafe = verify_gradients_directional(
        unsafe_where_sqrt, np.full((16,), 0.5), (0.0, 1.0), VerifierConfig(), n_probes=8
    )
    assert not res_unsafe.passed
    assert not rep_unsafe.boundary_zero_grad_finite

    # 4. Unsafe discarded branch probe caught on pytree mapping
    def unsafe_branch_pytree(p: dict[str, jax.Array]) -> jax.Array:
        x = p["x"]
        return jnp.where(x > 0.2, jnp.sqrt(x - 0.2), 0.0) + p["y"] ** 2

    res_disc, rep_disc = verify_gradients_directional(
        unsafe_branch_pytree,
        {"x": 0.6, "y": 0.4},
        {"x": (0.3, 1.0), "y": (-1.0, 1.0)},
        VerifierConfig(),
        n_probes=8,
        discarded_branch_params=({"x": 0.2, "y": 0.4},),
    )
    assert not res_disc.passed
    assert not rep_disc.discarded_branch_grad_finite
