"""Failing-first CPU acceptance tests for P0-12, P0-04, and P0-10 in mads-jax."""

from __future__ import annotations

import ast
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import linprog

from mads_jax import enable_float64
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian
from mads_jax.inference.linear_implicit_adjoint import (
    check_work_dissipation_balance,
    solve_dense_lu_implicit,
)
from mads_jax.inference.nabla_po import (
    active_set_ift_solve,
    median_clip_sample_grads,
    rms_action_targets,
    zero_forward_policy_surrogate,
)
from mads_jax.inference.polytope_dcbf import (
    CERT_INFEASIBLE,
    CERT_REPAIRED,
    CERT_SAFE,
    EPS_MACH_FP64,
    GAMMA_16_FP64,
    U_MACH_FP64,
    assert_zero_offblock_jacobian,
    precompute_polytope_steps,
    solve_polytope_dcbf,
    solve_polytope_dcbf_kernel,
)
from mads_jax.smooth.floors import bounded_exp_tanh_floor

enable_float64()


def test_p012_bounded_exp_tanh_floor_and_lu_implicit_adjoint() -> None:
    # Exact Eq. 4 bounds: [2.478752e-6, 0.403429] m/s for r_ref=1e-3, s=6
    h_vals = jnp.array([-100.0, -6.0, 0.0, 6.0, 100.0], dtype=jnp.float64)
    r_vals = bounded_exp_tanh_floor(h_vals, r_ref=1e-3, s=6.0)
    assert np.all(np.asarray(r_vals) >= 2.47e-6)
    assert np.all(np.asarray(r_vals) <= 0.404)
    assert np.isclose(float(r_vals[2]), 1e-3, rtol=1e-12)

    # Depth-scaled kappa_theta >= kappa_min even at H = 0
    depths = jnp.array([0.0, 5.0, 10.0, 500.0], dtype=jnp.float64)
    kappas = bounded_exp_tanh_floor(
        jnp.array([-100.0, 0.0, 0.0, 100.0], dtype=jnp.float64),
        r_ref=1e-3,
        s=6.0,
        depth=depths,
        h_min=10.0,
        kappa_min=1e-6,
    )
    assert np.all(np.asarray(kappas) >= 1e-6)

    # Boundary, zero, discarded branch grad finiteness + NaN propagation + bool refusal
    g_h = jax.grad(lambda h: jnp.sum(bounded_exp_tanh_floor(h, r_ref=1e-3, s=6.0)))(h_vals)
    assert np.all(np.isfinite(np.asarray(g_h)))
    assert np.isnan(float(bounded_exp_tanh_floor(jnp.nan, r_ref=1e-3, s=6.0)))
    with pytest.raises(ValueError):
        bounded_exp_tanh_floor(True)

    # 20x40 damped symmetric-positive-definite C-grid analogue: W = D to <= 1e-14
    rng = np.random.default_rng(12)
    n = 48
    b_vec = jnp.asarray(rng.normal(size=(n,)), dtype=jnp.float64)
    skew = rng.normal(scale=0.3, size=(n, n))
    skew = 0.5 * (skew - skew.T)  # Coriolis-like skew-symmetric term (zero net work)
    skew_j = jnp.asarray(skew, dtype=jnp.float64)

    def solve_for_h(h_param: jax.Array) -> jax.Array:
        drag = bounded_exp_tanh_floor(h_param, r_ref=1.0, s=6.0, kappa_min=1e-3)
        a_mat = jnp.diag(drag) + skew_j
        return solve_dense_lu_implicit(a_mat, b_vec)

    h0 = jnp.asarray(rng.normal(scale=0.5, size=(n,)), dtype=jnp.float64)
    x_sol = solve_for_h(h0)
    drag0 = bounded_exp_tanh_floor(h0, r_ref=1.0, s=6.0, kappa_min=1e-3)
    work = float(jnp.dot(b_vec, x_sol))
    diss = float(jnp.sum(drag0 * x_sol * x_sol))
    rel_err = check_work_dissipation_balance(work, diss, rtol=1e-14)
    assert rel_err <= 1e-14

    # Both reverse-mode jax.grad AND forward-mode scan_jvp_jacobian work cleanly!
    def obj(h: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(solve_for_h(h) ** 2)
    g_ad = np.asarray(jax.grad(obj)(h0), dtype=np.float64)
    eps = 1e-6
    g_fd = np.empty_like(g_ad)
    for i in range(6):
        e_i = np.zeros(n, dtype=np.float64)
        e_i[i] = eps
        g_fd[i] = (float(obj(h0 + e_i)) - float(obj(h0 - e_i))) / (2.0 * eps)
    assert np.allclose(g_ad[:6], g_fd[:6], rtol=1e-7, atol=1e-7)

    # Forward-mode scan_jvp_jacobian parity against reverse-mode grad (closes Seat 2 S2-02!)
    j_fwd = np.asarray(scan_jvp_jacobian(solve_for_h, h0), dtype=np.float64)  # [n, n]
    g_from_jvp = j_fwd.T @ np.asarray(x_sol, dtype=np.float64)
    assert np.allclose(g_from_jvp, g_ad, rtol=1e-10, atol=1e-10)


def test_p004_nabla_po_median_clip_ift_and_zero_forward_surrogate() -> None:
    rng = np.random.default_rng(21)
    clean = rng.normal(loc=1.0, scale=0.2, size=(256, 8)).astype(np.float64)
    clean_mean = np.mean(clean, axis=0)
    poisoned = clean.copy()
    poisoned[0] = clean[0] * 1e9  # 10^9 grazing outlier

    clipped = np.asarray(
        median_clip_sample_grads(jnp.asarray(poisoned), kappa=3.0), dtype=np.float64
    )
    clip_mean = np.mean(clipped, axis=0)
    cos = float(
        np.dot(clip_mean, clean_mean) / (np.linalg.norm(clip_mean) * np.linalg.norm(clean_mean))
    )
    assert cos > 0.99

    # RMS action targets obey Eq. 12 per-joint RMS displacement <= sqrt(2) * kappa * delta
    actions = jnp.zeros((256, 8), dtype=jnp.float64)
    delta = 0.03
    targets = rms_action_targets(actions, jnp.asarray(clipped), delta=delta)
    rms_disp = float(jnp.sqrt(jnp.mean((targets - actions) ** 2)))
    assert rms_disp <= np.sqrt(2.0) * 3.0 * delta + 1e-12

    # Zero-forward policy surrogate: bitwise 0.0 forward value, exact surrogate tangent
    def f_surr(x: jax.Array) -> jax.Array:
        return x * x + zero_forward_policy_surrogate(3.5 * x)

    assert float(f_surr(jnp.array(2.0, dtype=jnp.float64))) == 4.0
    assert np.isclose(float(jax.grad(f_surr)(jnp.array(2.0, dtype=jnp.float64))), 7.5, atol=1e-12)
    _, tan = jax.jvp(
        f_surr, (jnp.array(2.0, dtype=jnp.float64),), (jnp.array(1.0, dtype=jnp.float64),)
    )
    assert np.isclose(float(tan), 7.5, atol=1e-12)

    # Active-set IFT solve (custom_linear_solve): matches float64 central FD < 1e-10
    m_mat = jnp.eye(6, dtype=jnp.float64) * 2.0
    j_act = jnp.asarray(rng.normal(size=(3, 6)), dtype=jnp.float64)
    d_stiff = jnp.array([10.0, 20.0, 5.0], dtype=jnp.float64)
    rhs = jnp.asarray(rng.normal(size=(6,)), dtype=jnp.float64)

    def solve_a(a0_in: jax.Array) -> jax.Array:
        return active_set_ift_solve(m_mat, j_act, d_stiff, rhs, a0_in)

    a0 = jnp.asarray(rng.normal(size=(6,)), dtype=jnp.float64)

    def loss_fn(a: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(solve_a(a) ** 2)

    g_ad = np.asarray(jax.grad(loss_fn)(a0), dtype=np.float64)
    eps = 1e-5
    g_fd = np.array(
        [
            (float(loss_fn(a0 + eps * np.eye(6)[i])) - float(loss_fn(a0 - eps * np.eye(6)[i])))
            / (2.0 * eps)
            for i in range(6)
        ]
    )
    assert np.max(np.abs(g_ad - g_fd)) < 1e-10
    j_fwd = np.asarray(scan_jvp_jacobian(solve_a, a0), dtype=np.float64)
    assert np.allclose(j_fwd.T @ np.asarray(solve_a(a0)), g_ad, atol=1e-10)

    # Boundary/zero grads + NaN propagation
    g_zero = jax.grad(lambda g: jnp.sum(median_clip_sample_grads(g, kappa=3.0)))(
        jnp.zeros((8, 4), dtype=jnp.float64)
    )
    assert np.all(np.isfinite(np.asarray(g_zero)))
    nan_in = jnp.array([[jnp.nan, 0.0], [1.0, 1.0]])
    assert np.any(np.isnan(np.asarray(median_clip_sample_grads(nan_in))))


def test_p010_polytope_dcbf_highs_audit_ast_and_b_obj_zero() -> None:
    # Exact FP64 Higham constants (closes Seat 2 S2-04 16x mislabel)
    assert np.isclose(U_MACH_FP64, 2.0**-53, rtol=0.0, atol=0.0)
    assert np.isclose(EPS_MACH_FP64, 2.0**-52, rtol=0.0, atol=0.0)
    assert np.isclose(GAMMA_16_FP64, (16.0 * U_MACH_FP64) / (1.0 - 16.0 * U_MACH_FP64), rtol=1e-15)

    # Zero AST division operators inside solve_polytope_dcbf_kernel
    src = inspect.getsource(solve_polytope_dcbf_kernel)
    tree = ast.parse(src)
    divs = [n for n in ast.walk(tree) if isinstance(n, (ast.Div, ast.FloorDiv))]
    assert len(divs) == 0, f"Forbidden division ops in kernel: {len(divs)}"

    # Audit 1,000 batched 4D/8M + 1,000 batched 8D/16M FP64 polytopes via jit(vmap) (0 FN)
    # plus 200 single-facet polytopes vs SciPy HiGHS (0 single-facet FP)
    rng = np.random.default_rng(52)
    false_neg = 0
    single_facet_fp = 0

    def _batched_solve(
        u_b: jax.Array, c_b: jax.Array, r_b: jax.Array, lo: jax.Array, hi: jax.Array
    ):
        def _one(u_i: jax.Array, c_i: jax.Array, r_i: jax.Array):
            eta, tau = precompute_polytope_steps(c_i)
            return solve_polytope_dcbf_kernel(u_i, c_i, r_i, lo, hi, eta, tau)

        return jax.vmap(_one)(u_b, c_b, r_b)

    batched_jit = jax.jit(_batched_solve)
    for dim_u, n_facets in ((4, 8), (8, 16)):
        n_batch = 1000
        u_min = -np.ones(dim_u, dtype=np.float64)
        u_max = np.ones(dim_u, dtype=np.float64)
        c_b = rng.normal(size=(n_batch, n_facets, dim_u))
        c_b = c_b / np.maximum(np.linalg.norm(c_b, axis=-1, keepdims=True), 1e-12)
        u_anch = rng.uniform(-0.8, 0.8, size=(n_batch, dim_u))
        margin = rng.uniform(-0.15, 0.5, size=(n_batch, n_facets))
        r_b = np.einsum("bij,bj->bi", c_b, u_anch) - margin
        u_cand_b = rng.uniform(-1.0, 1.0, size=(n_batch, dim_u))

        u_out_b, st_b = batched_jit(
            jnp.asarray(u_cand_b),
            jnp.asarray(c_b),
            jnp.asarray(r_b),
            jnp.asarray(u_min),
            jnp.asarray(u_max),
        )
        u_out_np = np.asarray(u_out_b, dtype=np.float64)
        st_np = np.asarray(st_b, dtype=np.int32)
        for i in range(n_batch):
            if st_np[i] in (CERT_SAFE, CERT_REPAIRED):
                bv = max(
                    0.0,
                    float(np.max(u_min - u_out_np[i])),
                    float(np.max(u_out_np[i] - u_max)),
                )
                fv = max(0.0, float(np.max(r_b[i] - c_b[i] @ u_out_np[i])))
                if bv > 1e-12 or fv > 1e-12:
                    false_neg += 1

    # Single-facet HiGHS parity check: 0 single-facet FP
    u_min1, u_max1 = -np.ones(4, dtype=np.float64), np.ones(4, dtype=np.float64)
    for _ in range(200):
        c1 = rng.normal(size=(1, 4))
        c1 = c1 / max(float(np.linalg.norm(c1)), 1e-12)
        u_a = rng.uniform(-0.8, 0.8, size=4)
        r1 = c1 @ u_a - rng.uniform(-0.1, 0.4, size=1)
        _, status = solve_polytope_dcbf(rng.uniform(-1.0, 1.0, size=4), c1, r1, u_min1, u_max1)
        if status == CERT_INFEASIBLE:
            lp = linprog(
                c=np.zeros(4),
                A_ub=-c1,
                b_ub=-r1,
                bounds=list(zip(u_min1, u_max1, strict=True)),
                method="highs",
            )
            if lp.success and float(np.max(c1 @ lp.x - r1)) > 1e-9:
                single_facet_fp += 1
    assert false_neg == 0
    assert single_facet_fp == 0

    # Zero-row C_t jax.grad finiteness (closes Seat 2 S2-04!) + vmap/jit parity + NaN/M>16 refusal
    c_zero = jnp.zeros((8, 4), dtype=jnp.float64).at[0, 0].set(1.0)
    r_zero = jnp.zeros((8,), dtype=jnp.float64)
    u_min = -jnp.ones((4,), dtype=jnp.float64)
    u_max = jnp.ones((4,), dtype=jnp.float64)
    u_cand = jnp.array([0.5, -1.0, 1.0, 0.0], dtype=jnp.float64)

    def diff_wrapper(u_c: jax.Array, c_m: jax.Array) -> jax.Array:
        eta, tau = precompute_polytope_steps(c_m)
        u_s, _ = solve_polytope_dcbf_kernel(u_c, c_m, r_zero, u_min, u_max, eta, tau)
        return jnp.sum(u_s * u_s)

    gu, gc = jax.grad(diff_wrapper, argnums=(0, 1))(u_cand, c_zero)
    assert np.all(np.isfinite(np.asarray(gu)))
    assert np.all(np.isfinite(np.asarray(gc)))

    with pytest.raises(ValueError, match="16"):
        solve_polytope_dcbf(
            np.zeros(4), np.ones((17, 4)), np.zeros(17), -np.ones(4), np.ones(4)
        )
    with pytest.raises(ValueError, match="Non-finite"):
        solve_polytope_dcbf(
            np.array([np.nan, 0.0, 0.0, 0.0]), np.eye(4), np.zeros(4), -np.ones(4), np.ones(4)
        )

    # Structural B_obj = 0 check via scan_jvp_jacobian
    def causal_step(x: jax.Array, u: jax.Array) -> jax.Array:
        x_ctrl = x[:2] + 0.1 * u
        x_obj = x[2:] + 0.05 * x[:2]  # Indirect 2-step coupling, zero direct u term
        return jnp.concatenate([x_ctrl, x_obj], axis=0)

    max_off = assert_zero_offblock_jacobian(
        causal_step,
        jnp.array([1.0, -0.5, 0.2, 0.3], dtype=jnp.float64),
        jnp.array([0.1, -0.2], dtype=jnp.float64),
        obj_slice=slice(2, 4),
    )
    assert max_off == 0.0
