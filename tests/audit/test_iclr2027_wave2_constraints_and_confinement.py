"""Tests for ICLR 2027 Wave 2 Package C: PAL constraint repair, GVI, confinement & Jacobians.

Covers:
1. Aebersold, Massoudi & Fuge (ICLR 2027, #14) Yamashita-Fukushima damped LM constraint
   repair, log-gap PAL loss & weight update, and normal-gradient attenuation diagnostic.
2. Park, Jang & Chen (ICLR 2027, #36) Proposition C.2 closed-form Cholesky proximal
   covariance update, Algorithm 2 Paired-prox, Algorithm 3 Price-STL-proj, and the
   Table 5 Nesterov small-batch guardrail (b < O(d)).
3. Boussard, Debouchage & Saulus (ICLR 2027, #16) exterior dissipative confinement-by-
   construction, 6-metric chaotic Jacobian audit via scan_jvp_jacobian, and decoupled
   hard-concrete L0 driver masking vs L1 weight shrinkage.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax._precision import enable_float64, float64_enabled
from mads_jax.audit.confinement_and_jacobians import (
    PointJacobianMetrics,
    audit_chaotic_jacobians,
    benettin_ftle_kernel,
    compare_confinement_stability,
    compare_l0_vs_l1_driver_recovery,
    confined_neural_rhs,
    hard_concrete_l0_mask,
    hard_concrete_l0_penalty,
    lorenz63_rhs,
    make_confined_rhs,
    point_jacobian_metrics,
    rk4_rollout_kernel,
)
from mads_jax.inference.constraint_repair import (
    PairedProxState,
    PriceSTLState,
    check_nesterov_batch_guard,
    diagnose_normal_gradient_attenuation,
    init_pal_weights,
    init_price_stl_state,
    paired_gvi_gradient,
    paired_prox_cov_update,
    paired_prox_gvi_step,
    pal_loss,
    pal_loss_with_aux,
    pal_update_weights,
    price_stl_gradient,
    price_stl_proj_step,
    project_spd_box,
    yamashita_fukushima_lm_step,
    yamashita_fukushima_project,
)


@pytest.fixture(autouse=True)
def _ensure_fp64() -> None:
    """Enforce strict FP64 mode for every test without mutating global precision at import."""
    enable_float64()
    assert float64_enabled() is True


def _circle_constraint(y: jax.Array) -> jax.Array:
    """Nonlinear sphere equality constraint ||y||^2 - 1 = 0."""
    return jnp.asarray([jnp.sum(y * y) - 1.0], dtype=jnp.float64)


def _mixed_constraints(y: jax.Array) -> jax.Array:
    """One equality (y0 + y1 - 1 = 0) and one inequality (y2 - 0.5 <= 0)."""
    return jnp.asarray([y[0] + y[1] - 1.0, y[2] - 0.5], dtype=jnp.float64)


def _quad_objective(y: jax.Array) -> jax.Array:
    """Simple smooth quadratic objective centered at [1.5, -0.5, 0.8]."""
    target = jnp.asarray([1.5, -0.5, 0.8], dtype=jnp.float64)
    return 0.5 * jnp.sum((y - target) ** 2)


# ---------------------------------------------------------------------------
# Section A: jax.jit & jax.vmap Trace Parity (FP64 preserved on every kernel)
# ---------------------------------------------------------------------------


def test_pal_and_lm_jit_vmap_parity() -> None:
    """Verify jax.jit and jax.vmap parity and FP64 dtype for LM repair and PAL kernels."""
    ys = jnp.asarray(
        [[1.4, 0.3, -0.2], [0.5, -1.1, 0.4], [0.9, 0.2, 0.1]],
        dtype=jnp.float64,
    )
    weights = init_pal_weights(1, init_w_c=1.5, init_w_d=0.5)

    def _lm_fn(y: jax.Array) -> jax.Array:
        y_rep, _ = yamashita_fukushima_lm_step(y, _circle_constraint, detach=True)
        return y_rep

    def _proj_fn(y: jax.Array) -> jax.Array:
        return yamashita_fukushima_project(y, _circle_constraint, n_steps=6)

    def _loss_fn(y: jax.Array) -> jax.Array:
        return pal_loss(y, _quad_objective, _circle_constraint, weights)

    eager_lm = jnp.stack([_lm_fn(row) for row in ys])
    vmap_jit_lm = jax.jit(jax.vmap(_lm_fn))(ys)
    assert vmap_jit_lm.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_lm - vmap_jit_lm))) < 1e-14

    eager_proj = jnp.stack([_proj_fn(row) for row in ys])
    vmap_jit_proj = jax.jit(jax.vmap(_proj_fn))(ys)
    assert vmap_jit_proj.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_proj - vmap_jit_proj))) < 1e-13

    eager_loss = jnp.stack([_loss_fn(row) for row in ys])
    vmap_jit_loss = jax.jit(jax.vmap(_loss_fn))(ys)
    assert vmap_jit_loss.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_loss - vmap_jit_loss))) < 1e-14

    r1_batch = jnp.asarray([[1e-2], [1e-5], [1e-1]], dtype=jnp.float64)
    disp_batch = jnp.asarray([1e-1, 1e-4, 5e-2], dtype=jnp.float64)
    upd_vmap = jax.jit(jax.vmap(lambda r, d: pal_update_weights(weights, r, d)))(
        r1_batch, disp_batch
    )
    for idx in range(ys.shape[0]):
        w_single = pal_update_weights(weights, r1_batch[idx], disp_batch[idx])
        assert float(jnp.max(jnp.abs(w_single.w_c - upd_vmap.w_c[idx]))) < 1e-14
        assert float(jnp.abs(w_single.w_d - upd_vmap.w_d[idx])) < 1e-14


def test_gvi_prox_and_price_stl_jit_vmap_parity() -> None:
    """Verify jax.jit and jax.vmap parity for paired_prox_cov_update, project_spd_box, GVI."""
    y_batch = jnp.asarray(
        [
            [[0.4, 0.0, 0.0], [0.2, 0.5, 0.0], [-0.1, 0.3, 0.6]],
            [[2.5, 0.0, 0.0], [1.2, 2.0, 0.0], [-0.8, 1.5, 2.2]],
            [[-1.0, 0.0, 0.0], [0.1, -0.5, 0.0], [0.2, -0.3, 0.2]],
        ],
        dtype=jnp.float64,
    )

    def _prox_fn(ym: jax.Array) -> jax.Array:
        return paired_prox_cov_update(ym, eta=0.25, alpha=1.0)

    def _spd_fn(ym: jax.Array) -> jax.Array:
        return project_spd_box(ym + ym.T, alpha=1.0, beta=25.0)

    eager_prox = jnp.stack([_prox_fn(m) for m in y_batch])
    vmap_jit_prox = jax.jit(jax.vmap(_prox_fn))(y_batch)
    assert vmap_jit_prox.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_prox - vmap_jit_prox))) < 1e-13

    eager_spd = jnp.stack([_spd_fn(m) for m in y_batch])
    vmap_jit_spd = jax.jit(jax.vmap(_spd_fn))(y_batch)
    assert vmap_jit_spd.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_spd - vmap_jit_spd))) < 1e-13

    h_mat = jnp.diag(jnp.asarray([1.0, 4.0, 16.0], dtype=jnp.float64))
    mu_true = jnp.asarray([0.5, -1.0, 0.25], dtype=jnp.float64)

    def _v_quad(x: jax.Array) -> jax.Array:
        diff = x - mu_true
        return 0.5 * jnp.dot(diff, h_mat @ diff)

    rng = np.random.default_rng(7)
    xi = jnp.asarray(rng.standard_normal((8, 3)), dtype=jnp.float64)
    st0 = init_price_stl_state(np.zeros(3), np.eye(3), alpha=1.0, beta=16.0)
    step_eager = price_stl_proj_step(st0, _v_quad, xi, alpha=1.0, beta=16.0)
    step_jit = jax.jit(lambda s, z: price_stl_proj_step(s, _v_quad, z, alpha=1.0, beta=16.0))(
        st0, xi
    )
    assert step_jit.m.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(step_eager.m - step_jit.m))) < 1e-14
    assert float(jnp.max(jnp.abs(step_eager.c_mat - step_jit.c_mat))) < 1e-14


def test_confinement_jacobians_and_l0_jit_vmap_parity() -> None:
    """Verify jax.jit and jax.vmap parity for confinement, Jacobian metrics, FTLE, L0 mask."""
    xs = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 2.0, -1.0], [10.0, -8.0, 6.0]],
        dtype=jnp.float64,
    )

    def _conf_fn(x: jax.Array) -> jax.Array:
        return confined_neural_rhs(x, lorenz63_rhs, r_safe=5.0, damping=2.0)

    def _jac_fn(x: jax.Array) -> PointJacobianMetrics:
        return point_jacobian_metrics(lorenz63_rhs, x)

    def _ftle_fn(tr: jax.Array) -> jax.Array:
        return benettin_ftle_kernel(lorenz63_rhs, tr, dt=0.01)

    eager_conf = jnp.stack([_conf_fn(x) for x in xs])
    vmap_jit_conf = jax.jit(jax.vmap(_conf_fn))(xs)
    assert vmap_jit_conf.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_conf - vmap_jit_conf))) < 1e-14

    eager_j = [_jac_fn(x) for x in xs]
    vmap_jit_j = jax.jit(jax.vmap(_jac_fn))(xs)
    assert vmap_jit_j.frobenius_norm.dtype == jnp.float64
    for idx in range(xs.shape[0]):
        assert float(jnp.abs(eager_j[idx].frobenius_norm - vmap_jit_j.frobenius_norm[idx])) < 1e-13
        assert float(jnp.abs(eager_j[idx].spectral_norm - vmap_jit_j.spectral_norm[idx])) < 1e-13
        assert (
            float(jnp.abs(eager_j[idx].trace_divergence - vmap_jit_j.trace_divergence[idx])) < 1e-13
        )

    trajs = jnp.stack([xs, xs * 0.5], axis=0)
    eager_ftle = jnp.stack([_ftle_fn(tr) for tr in trajs])
    vmap_jit_ftle = jax.jit(jax.vmap(_ftle_fn))(trajs)
    assert vmap_jit_ftle.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(eager_ftle - vmap_jit_ftle))) < 1e-13

    la_batch = jnp.asarray([[-3.0, 0.0, 3.0], [1.5, -1.5, 0.2]], dtype=jnp.float64)
    u_batch = jnp.asarray([[0.2, 0.5, 0.8], [0.4, 0.6, 0.3]], dtype=jnp.float64)
    mask_vmap = jax.jit(jax.vmap(lambda la, u: hard_concrete_l0_mask(la, u)))(la_batch, u_batch)
    pen_vmap = jax.jit(jax.vmap(hard_concrete_l0_penalty))(la_batch)
    assert mask_vmap.dtype == jnp.float64
    assert pen_vmap.dtype == jnp.float64
    for idx in range(la_batch.shape[0]):
        m_e = hard_concrete_l0_mask(la_batch[idx], u_batch[idx])
        p_e = hard_concrete_l0_penalty(la_batch[idx])
        assert float(jnp.max(jnp.abs(m_e - mask_vmap[idx]))) < 1e-14
        assert float(jnp.abs(p_e - pen_vmap[idx])) < 1e-14


# ---------------------------------------------------------------------------
# Section B: Reverse-Mode jax.grad at Zero, Boundary & Discarded jnp.where Branches
# ---------------------------------------------------------------------------


def test_reverse_mode_grad_at_boundaries_zeros_and_discarded_branches() -> None:
    """Reverse-mode jax.grad must stay exact and finite across all branch boundaries."""
    # 1. PAL loss at feasible point (y_hat == y_tilde -> safe_norm(0)), active/inactive ineq.
    is_ineq = jnp.asarray([False, True], dtype=jnp.bool_)
    w_pal = init_pal_weights(2, init_w_c=2.0, init_w_d=1.5)
    pal_pts = [
        jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64),  # exact boundary g=0, h=0
        jnp.asarray([0.5, 0.5, 0.1], dtype=jnp.float64),  # strictly inactive inequality g<0
        jnp.asarray([0.8, 0.5, 1.2], dtype=jnp.float64),  # active violation g>0, h>0
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),  # origin
    ]
    for pt in pal_pts:
        g_pal = jax.grad(
            lambda y: pal_loss(y, _quad_objective, _mixed_constraints, w_pal, is_ineq=is_ineq)
        )(pt)
        assert g_pal.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(g_pal)))

    # 2. paired_prox_cov_update at zero matrix, interior, exact Frobenius boundary, exterior,
    #    and negative diagonal entries.
    eta_p, alpha_p = 0.25, 1.0
    y_zero = jnp.zeros((3, 3), dtype=jnp.float64)
    y_outside = jnp.tril(jnp.asarray([[3.0, 0.0, 0.0], [1.5, 2.5, 0.0], [-1.0, 1.2, 2.0]]))
    y_neg_diag = jnp.tril(jnp.asarray([[-4.0, 0.0, 0.0], [0.5, -2.0, 0.0], [0.2, -0.3, -1.0]]))
    probe_w = jnp.tril(jnp.asarray([[1.0, 0.0, 0.0], [0.4, 0.8, 0.0], [-0.3, 0.2, 1.2]]))

    for y_mat, eta_val in [
        (y_zero, eta_p),  # strictly interior + zero matrix
        (y_zero, 1.0 / alpha_p),  # exact Frobenius ball boundary
        (y_outside, eta_p),  # strictly outside ball (active gamma > 0)
        (y_neg_diag, eta_p),  # negative diagonal cancellation-free branch
    ]:
        g_prox = jax.grad(
            lambda m, ev=eta_val: jnp.sum(
                paired_prox_cov_update(m, eta=ev, alpha=alpha_p) * probe_w
            )
        )(y_mat)
        assert g_prox.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(g_prox)))

    # 3. project_spd_box inside, at eigenvalue boundaries c_min and c_max, and outside.
    c_min = 1.0 / (2.0 * np.sqrt(16.0))
    c_max = 2.0 / np.sqrt(1.0)
    for diag_vals in (
        [0.5, 0.8, 1.2],
        [c_min, 0.6, c_max],
        [0.01, 0.7, 5.0],
    ):
        c_test = jnp.diag(jnp.asarray(diag_vals, dtype=jnp.float64))
        g_spd = jax.grad(
            lambda c, ct=c_test: jnp.sum(project_spd_box(c, alpha=1.0, beta=16.0) * ct)
        )(c_test)
        assert g_spd.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(g_spd)))

    # 4. confined_neural_rhs at origin (r=0), interior, exact boundary r == r_safe (C^1 match),
    #    and exterior.
    r_safe = 2.0
    v_dot = jnp.asarray([0.7, -1.1, 0.4], dtype=jnp.float64)
    for x_pt, expect_match_base in [
        (jnp.zeros((3,), dtype=jnp.float64), True),
        (jnp.asarray([0.5, -0.4, 0.3], dtype=jnp.float64), True),
        (jnp.asarray([r_safe, 0.0, 0.0], dtype=jnp.float64), True),  # exact C^1 boundary
        (jnp.asarray([3.5, -1.0, 0.5], dtype=jnp.float64), False),
    ]:
        g_conf = jax.grad(
            lambda x: jnp.dot(
                confined_neural_rhs(x, lorenz63_rhs, r_safe=r_safe, damping=3.0),
                v_dot,
            )
        )(x_pt)
        g_base = jax.grad(lambda x: jnp.dot(lorenz63_rhs(x), v_dot))(x_pt)
        assert bool(jnp.all(jnp.isfinite(g_conf)))
        if expect_match_base:
            assert float(jnp.max(jnp.abs(g_conf - g_base))) < 1e-14

    # 5. point_jacobian_metrics at zero Jacobian (degenerate spectrum fallback branch) & Lorenz.
    def _zero_rhs(x: jax.Array) -> jax.Array:
        return jnp.zeros_like(x)

    x_test = jnp.asarray([1.0, -2.0, 3.0], dtype=jnp.float64)

    def _sum_metrics(rhs_callable: Callable[[jax.Array], jax.Array], x_in: jax.Array) -> jax.Array:
        m = point_jacobian_metrics(rhs_callable, x_in)
        return (
            m.frobenius_norm
            + m.spectral_norm
            + m.trace_divergence
            + m.symmetric_strain_norm
            + m.antisymmetric_vorticity_norm
            + m.instantaneous_lyapunov_proxy
        )

    g_zero_jac = jax.grad(lambda x: _sum_metrics(_zero_rhs, x))(x_test)
    assert bool(jnp.all(jnp.isfinite(g_zero_jac)))
    assert float(jnp.max(jnp.abs(g_zero_jac))) == 0.0

    g_lorenz_jac = jax.grad(lambda x: _sum_metrics(lorenz63_rhs, x))(x_test)
    assert bool(jnp.all(jnp.isfinite(g_lorenz_jac)))

    # 6. hard_concrete_l0_mask & penalty at clipped boundaries (z=0, z=1) and interior.
    u_mid = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)
    la_edge = jnp.asarray([-20.0, 0.0, 20.0], dtype=jnp.float64)
    g_hc_mask = jax.grad(lambda la: jnp.sum(hard_concrete_l0_mask(la, u_mid)))(la_edge)
    g_hc_pen = jax.grad(hard_concrete_l0_penalty)(la_edge)
    assert bool(jnp.all(jnp.isfinite(g_hc_mask)))
    assert bool(jnp.all(jnp.isfinite(g_hc_pen)))


# ---------------------------------------------------------------------------
# Section C: Strict NaN/Inf Rejection on Host Entry Points & NaN Propagation in Kernels
# ---------------------------------------------------------------------------


def test_host_entry_points_reject_nan_and_inf() -> None:
    """Every public host entry point must raise ValueError on NaN or Inf inputs."""
    y_nan = np.asarray([1.0, np.nan, 0.0], dtype=np.float64)
    y_inf = np.asarray([1.0, np.inf, 0.0], dtype=np.float64)

    for bad in (y_nan, y_inf):
        with pytest.raises(ValueError):
            diagnose_normal_gradient_attenuation(bad, _quad_objective, _circle_constraint)
        with pytest.raises(ValueError):
            init_price_stl_state(bad, np.eye(3), alpha=1.0, beta=4.0)
        with pytest.raises(ValueError):
            compare_confinement_stability(
                lorenz63_rhs, bad, dt=0.01, n_steps=5, r_safe=5.0, damping=1.0
            )
        with pytest.raises(ValueError):
            audit_chaotic_jacobians(lorenz63_rhs, np.stack([bad, np.ones(3)]), dt=0.01)

    with pytest.raises(ValueError):
        init_pal_weights(2, init_w_c=float("nan"))
    with pytest.raises(ValueError):
        init_pal_weights(2, init_w_d=float("inf"))
    with pytest.raises(ValueError):
        check_nesterov_batch_guard(10, 20, practical_stl_scale=float("nan"))
    with pytest.raises(ValueError):
        compare_l0_vs_l1_driver_recovery(
            np.asarray([[1.0, np.nan], [0.5, 0.2]]),
            np.asarray([1.0, 2.0]),
            np.asarray([1.0, 0.0]),
        )


def test_jittable_kernels_propagate_nan_loudly() -> None:
    """Jittable kernels must propagate NaN loudly without masking."""
    y_nan = jnp.asarray([1.0, jnp.nan, 0.2], dtype=jnp.float64)
    w_pal = init_pal_weights(1, init_w_c=1.0, init_w_d=1.0)

    y_rep, lam = yamashita_fukushima_lm_step(y_nan, _circle_constraint)
    assert bool(jnp.all(jnp.isnan(y_rep)))
    assert bool(jnp.isnan(lam))

    loss_val = pal_loss(y_nan, _quad_objective, _circle_constraint, w_pal)
    assert bool(jnp.isnan(loss_val))

    w_nan = pal_update_weights(w_pal, jnp.asarray([jnp.nan]), jnp.asarray(0.1))
    assert bool(jnp.all(jnp.isnan(w_nan.w_c)))
    assert bool(jnp.isnan(w_nan.w_d))

    mat_nan = jnp.asarray([[1.0, 0.0], [jnp.nan, 1.0]], dtype=jnp.float64)
    assert bool(jnp.all(jnp.isnan(paired_prox_cov_update(mat_nan, eta=0.1, alpha=1.0))))
    assert bool(jnp.all(jnp.isnan(project_spd_box(mat_nan, alpha=1.0, beta=4.0))))

    out_conf = confined_neural_rhs(y_nan, lorenz63_rhs, r_safe=5.0, damping=2.0)
    assert bool(jnp.all(jnp.isnan(out_conf)))

    pts_nan = point_jacobian_metrics(lorenz63_rhs, y_nan)
    assert bool(jnp.isnan(pts_nan.frobenius_norm))
    assert bool(jnp.isnan(pts_nan.spectral_norm))
    assert bool(jnp.isnan(pts_nan.trace_divergence))

    traj_nan = jnp.stack([y_nan, jnp.ones((3,), dtype=jnp.float64)])
    assert bool(jnp.isnan(benettin_ftle_kernel(lorenz63_rhs, traj_nan, dt=0.01)))

    la_nan = jnp.asarray([0.0, jnp.nan], dtype=jnp.float64)
    u_ok = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    assert bool(jnp.all(jnp.isnan(hard_concrete_l0_mask(la_nan, u_ok))))
    assert bool(jnp.isnan(hard_concrete_l0_penalty(la_nan)))


# ---------------------------------------------------------------------------
# Section D: #14 PAL Exact Projection & Normal-Gradient Attenuation Diagnostic
# ---------------------------------------------------------------------------


def test_yamashita_fukushima_exact_fp64_projection_and_rank_deficiency() -> None:
    """Multi-step FP64 LM projection reaches <1e-14 even with redundant rank-deficient rows."""

    def _redundant_sphere(y: jax.Array) -> jax.Array:
        r = jnp.sum(y * y) - 1.0
        return jnp.asarray([r, 2.0 * r], dtype=jnp.float64)

    y0 = jnp.asarray([1.8, -0.9, 0.7], dtype=jnp.float64)
    y_proj = yamashita_fukushima_project(y0, _redundant_sphere, n_steps=10, lambda_min=1e-12)
    viol = float(jnp.max(jnp.abs(_redundant_sphere(y_proj))))
    assert viol < 1e-13


def test_normal_gradient_attenuation_stall_vs_detached_pal() -> None:
    """Unrolled LM suffers exact lambda/(sigma^2+lambda) ~ 1e-4 stall; detached PAL does not."""
    sigma = 100.0
    lam_floor = 1.0

    def _stiff_linear_c(y: jax.Array) -> jax.Array:
        return jnp.asarray([sigma * y[0]], dtype=jnp.float64)

    # Exactly on-manifold (y0 = 0): y_proj == y_hat so grad f(y_proj) == grad f(y_hat),
    # matching lambda / (sigma^2 + lambda) to machine precision.
    y_on = np.asarray([0.0, 0.2, -0.3], dtype=np.float64)
    rep_on = diagnose_normal_gradient_attenuation(
        y_on,
        _quad_objective,
        _stiff_linear_c,
        delta=1.0,
        lambda_min=lam_floor,
    )
    expected_atten = lam_floor / (sigma * sigma + lam_floor)  # ~1e-4
    assert rep_on.stall_detected is True
    assert abs(rep_on.theoretical_attenuation_min - expected_atten) < 1e-12
    assert abs(rep_on.observed_normal_attenuation - expected_atten) < 1e-12
    assert abs(rep_on.tangent_grad_ratio - 1.0) < 1e-12

    # Near-manifold (y0 = 1e-5, ||c||^2 = 1e-6 < lam_floor): damping stays pinned at lam_floor
    # and observed attenuation matches theory up to the O(||y_proj - y_hat||) objective shift.
    y_hat = np.asarray([1e-5, 0.2, -0.3], dtype=np.float64)
    rep = diagnose_normal_gradient_attenuation(
        y_hat,
        _quad_objective,
        _stiff_linear_c,
        delta=1.0,
        lambda_min=lam_floor,
    )
    assert rep.stall_detected is True
    assert abs(rep.theoretical_attenuation_min - expected_atten) < 1e-12
    assert abs(rep.observed_normal_attenuation - expected_atten) < 1e-8
    assert rep.observed_normal_attenuation < 2e-4
    assert abs(rep.tangent_grad_ratio - 1.0) < 1e-12
    assert rep.normal_grad_detached_norm > 1.0
    assert set(rep.to_dict().keys()) >= {"damping", "observed_normal_attenuation", "stall_detected"}

    # Short PAL optimization loop with normalized subgradient step & monotone-only log-gap weights.
    y_cur = jnp.asarray([1.8, -0.6, 0.9], dtype=jnp.float64)
    w = init_pal_weights(1, init_w_c=1.0, init_w_d=0.5)
    for step_idx in range(160):
        (_, aux), grad_y = jax.value_and_grad(
            lambda y, wt=w: pal_loss_with_aux(y, _quad_objective, _circle_constraint, wt),
            has_aux=True,
        )(y_cur)
        lr = 0.08 / (1.0 + 0.05 * step_idx)
        g_norm = jnp.maximum(jnp.asarray(1.0, dtype=jnp.float64), jnp.linalg.norm(grad_y))
        y_cur = y_cur - lr * (grad_y / g_norm)
        w = pal_update_weights(w, aux.r1, aux.displacement, gamma=0.15, allow_decay=False)

    assert float(jnp.abs(_circle_constraint(y_cur)[0])) < 0.05
    assert float(jnp.abs(_circle_constraint(aux.y_repaired)[0])) < 1e-3
    assert float(w.w_c[0]) >= 1.0  # monotone-only allow_decay=False never decreases weight


# ---------------------------------------------------------------------------
# Section E: #36 Park Proposition C.2, Price-STL-Proj & Nesterov Batch Guard
# ---------------------------------------------------------------------------


def test_paired_prox_cov_update_kkt_optimality_and_spd() -> None:
    """Verify exact Proposition C.2 KKT stationarity and SPD in unconstrained & active regimes."""
    alpha = 1.0
    eta = 0.2
    d_dim = 3
    radius_sq = d_dim / alpha

    # Unconstrained case: ||L(0)||_F^2 < d / alpha (gamma = 0).
    y_small = jnp.tril(
        jnp.asarray([[0.3, 0.0, 0.0], [0.2, 0.4, 0.0], [-0.1, 0.15, 0.5]], dtype=jnp.float64)
    )
    l_unc = paired_prox_cov_update(y_small, eta=eta, alpha=alpha)
    assert bool(jnp.all(jnp.diag(l_unc) > 0.0))
    assert float(jnp.max(jnp.abs(jnp.triu(l_unc, k=1)))) == 0.0
    diag_kkt = jnp.diag(l_unc) - jnp.diag(y_small) - eta / jnp.diag(l_unc)
    assert float(jnp.max(jnp.abs(diag_kkt))) < 1e-13
    assert float(jnp.max(jnp.abs(jnp.tril(l_unc, k=-1) - jnp.tril(y_small, k=-1)))) < 1e-14

    # Active Frobenius-ball case: ||L(0)||_F^2 > d / alpha (unique gamma > 0).
    y_big = jnp.tril(
        jnp.asarray([[2.5, 0.0, 0.0], [1.6, 2.2, 0.0], [-1.1, 1.4, 2.0]], dtype=jnp.float64)
    )
    l_act = paired_prox_cov_update(y_big, eta=eta, alpha=alpha)
    assert bool(jnp.all(jnp.diag(l_act) > 0.0))
    assert float(jnp.max(jnp.abs(jnp.triu(l_act, k=1)))) == 0.0
    assert abs(float(jnp.sum(l_act * l_act)) - radius_sq) < 1e-12

    # Recover multiplier gamma from an off-diagonal entry and verify KKT on EVERY entry.
    gamma_est = float(y_big[1, 0] / l_act[1, 0] - 1.0)
    assert gamma_est > 0.0
    off_kkt = (1.0 + gamma_est) * jnp.tril(l_act, k=-1) - jnp.tril(y_big, k=-1)
    diag_kkt_act = (1.0 + gamma_est) * jnp.diag(l_act) - jnp.diag(y_big) - eta / jnp.diag(l_act)
    assert float(jnp.max(jnp.abs(off_kkt))) < 1e-12
    assert float(jnp.max(jnp.abs(diag_kkt_act))) < 1e-12

    # Covariance L @ L.T must be strictly SPD.
    cov_eigs = np.linalg.eigvalsh(np.asarray(l_act @ l_act.T, dtype=np.float64))
    assert float(np.min(cov_eigs)) > 0.0


def test_price_stl_proj_and_paired_prox_acceleration_on_anisotropic_gaussian() -> None:
    """Accelerated Price-STL-proj & Paired-prox beat non-accelerated on kappa=50 Gaussian."""
    alpha, beta = 1.0, 50.0
    h_diag = jnp.asarray([1.0, 5.0, 15.0, 50.0], dtype=jnp.float64)
    h_mat = jnp.diag(h_diag)
    mu_true = jnp.asarray([1.2, -0.8, 0.5, -1.5], dtype=jnp.float64)
    c_true = jnp.diag(1.0 / jnp.sqrt(h_diag))

    def _v_quad(x: jax.Array) -> jax.Array:
        diff = x - mu_true
        return 0.5 * jnp.dot(diff, h_mat @ diff)

    rng = np.random.default_rng(42)
    xi_1 = jnp.asarray(rng.standard_normal((16, 4)), dtype=jnp.float64)
    xi_2 = jnp.asarray(rng.standard_normal((16, 4)), dtype=jnp.float64)

    # Zero-variance covariance gradient on quadratic target across distinct batches.
    _, gc_1 = price_stl_gradient(jnp.zeros(4), jnp.eye(4), _v_quad, xi_1)
    _, gc_2 = price_stl_gradient(jnp.zeros(4), jnp.eye(4), _v_quad, xi_2)
    assert float(jnp.max(jnp.abs(gc_1 - gc_2))) < 1e-13

    # Exact zero-variance paired gradient on quadratic target.
    gm_p1, gl_p1 = paired_gvi_gradient(jnp.zeros(4), jnp.eye(4), _v_quad, xi_1, xi_2)
    gm_p2, gl_p2 = paired_gvi_gradient(jnp.zeros(4), jnp.eye(4), _v_quad, xi_2, xi_1)
    assert float(jnp.max(jnp.abs(gm_p1 - gm_p2))) < 1e-13
    assert float(jnp.max(jnp.abs(gl_p1 - gl_p2))) < 1e-13

    # Compare 60 steps of accelerated vs non-accelerated Price-STL-proj.
    n_iters = 60
    xi_seq = jnp.asarray(rng.standard_normal((n_iters, 4, 4)), dtype=jnp.float64)
    st_acc = init_price_stl_state(np.zeros(4), np.eye(4), alpha=alpha, beta=beta)
    st_plain = init_price_stl_state(np.zeros(4), np.eye(4), alpha=alpha, beta=beta)

    def _run_price_stl(st0: PriceSTLState, accel: bool) -> PriceSTLState:
        def _body(st: PriceSTLState, xi_k: jax.Array) -> tuple[PriceSTLState, None]:
            st_next = price_stl_proj_step(
                st,
                _v_quad,
                xi_k,
                alpha=alpha,
                beta=beta,
                accelerated=accel,
            )
            return st_next, None

        st_fin, _ = jax.lax.scan(_body, st0, xi_seq)
        return st_fin

    st_acc_fin = jax.jit(lambda s: _run_price_stl(s, True))(st_acc)
    st_plain_fin = jax.jit(lambda s: _run_price_stl(s, False))(st_plain)

    err_acc = float(jnp.linalg.norm(st_acc_fin.m - mu_true)) + float(
        jnp.linalg.norm(st_acc_fin.c_mat - c_true)
    )
    err_plain = float(jnp.linalg.norm(st_plain_fin.m - mu_true)) + float(
        jnp.linalg.norm(st_plain_fin.c_mat - c_true)
    )
    assert err_acc < 0.35 * err_plain

    # Verify iterates remain strictly inside K_C = [1/(2 sqrt(beta)), 2/sqrt(alpha)].
    eigs_c = np.linalg.eigvalsh(np.asarray(st_acc_fin.c_mat, dtype=np.float64))
    assert float(np.min(eigs_c)) >= 1.0 / (2.0 * np.sqrt(beta)) - 1e-12
    assert float(np.max(eigs_c)) <= 2.0 / np.sqrt(alpha) + 1e-12

    # Also verify Algorithm 2 paired_prox_gvi_step reduces mean error.
    pp0 = PairedProxState(
        m=jnp.zeros(4, dtype=jnp.float64),
        l_mat=jnp.eye(4, dtype=jnp.float64),
        y_m=jnp.zeros(4, dtype=jnp.float64),
        y_l=jnp.eye(4, dtype=jnp.float64),
    )
    pp1 = paired_prox_gvi_step(pp0, _v_quad, xi_1[:4], xi_2[:4], alpha=alpha, beta=beta)
    assert float(jnp.linalg.norm(pp1.m - mu_true)) < float(jnp.linalg.norm(pp0.m - mu_true))


def test_nesterov_batch_guard_refuses_small_batch_stl() -> None:
    """check_nesterov_batch_guard refuses/flags accelerated STL when b < O(d)."""
    # Park et al. Table 5 Sonar (d=208, b=8 -> 17,800x blowup) & Banknote (d=1372, b=64 -> 132x).
    with pytest.raises(ValueError, match="17,800x"):
        check_nesterov_batch_guard(dim=208, batch_size=8, estimator="stl", accelerated=True)

    rep_flag = check_nesterov_batch_guard(
        dim=1372,
        batch_size=64,
        estimator="stl",
        accelerated=True,
        strict=False,
    )
    assert rep_flag.allowed is False
    assert rep_flag.theoretical_stl_batch == 8 * 1372 + 32
    assert "132x" in rep_flag.reason
    assert rep_flag.to_dict()["allowed"] is False

    # Non-accelerated STL is allowed even at small batch size.
    rep_no_accel = check_nesterov_batch_guard(
        dim=208, batch_size=8, estimator="stl", accelerated=False
    )
    assert rep_no_accel.allowed is True

    # Accelerated Price-STL / Paired allowed at b=16 for high d, refused at b<16.
    rep_price_ok = check_nesterov_batch_guard(
        dim=208, batch_size=16, estimator="price_stl", accelerated=True
    )
    assert rep_price_ok.allowed is True
    with pytest.raises(ValueError, match="b_Price >= 16"):
        check_nesterov_batch_guard(dim=208, batch_size=8, estimator="price_stl", accelerated=True)


# ---------------------------------------------------------------------------
# Section F: #16 Exterior Confinement, 6-Metric Chaotic Jacobians & L0 vs L1
# ---------------------------------------------------------------------------


def test_exterior_confinement_stops_blowup_and_preserves_interior_exactness() -> None:
    """Unconfined unstable neural RHS blows up; exterior confinement traps it & stays exact."""

    def _unstable_neural_rhs(x: jax.Array) -> jax.Array:
        # Exponentially unstable linear + bounded tanh neural residual drift (growth=2 < damp=8).
        rot = jnp.asarray([-x[1], x[0], 0.0], dtype=jnp.float64)
        return 2.0 * x + jnp.tanh(x) + rot

    x0 = np.asarray([0.5, 0.2, -0.1], dtype=np.float64)
    rep = compare_confinement_stability(
        _unstable_neural_rhs,
        x0,
        dt=0.05,
        n_steps=120,
        r_safe=1.5,
        damping=8.0,
        transition_width=0.5,
        blowup_threshold=1e4,
    )
    assert rep.unconfined_diverged is True
    assert rep.confined_diverged is False
    assert rep.confinement_prevented_blowup is True
    assert rep.confined_max_radius < 5.0
    assert rep.interior_steps_checked >= 5
    assert rep.interior_max_abs_diff == 0.0

    # Factory helper preserves exact interior identity as well.
    conf_lorenz = make_confined_rhs(lorenz63_rhs, r_safe=50.0, damping=5.0)
    x_in = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(conf_lorenz(x_in) - lorenz63_rhs(x_in)))) == 0.0


def test_six_metric_jacobian_audit_analytic_linear_and_lorenz63() -> None:
    """Verify all 6 Jacobian metrics against closed-form linear values and Lorenz-63."""
    a_np = np.asarray(
        [
            [0.8, -0.5, 0.2],
            [0.5, -0.4, 0.3],
            [-0.1, 0.2, -1.2],
        ],
        dtype=np.float64,
    )
    a_j = jnp.asarray(a_np, dtype=jnp.float64)

    def _linear_rhs(x: jax.Array) -> jax.Array:
        return a_j @ x

    evals, evecs = np.linalg.eig(a_np)
    top_idx = int(np.argmax(np.real(evals)))
    exp_top_re_eig = float(np.real(evals[top_idx]))
    v_top = np.real(evecs[:, top_idx])

    dt = 0.05
    traj_lin = rk4_rollout_kernel(_linear_rhs, jnp.asarray([1.0, 0.5, -0.5]), dt=dt, n_steps=120)
    audit_lin = audit_chaotic_jacobians(_linear_rhs, traj_lin, dt=dt, v_init=v_top)

    s_mat = 0.5 * (a_np + a_np.T)
    o_mat = 0.5 * (a_np - a_np.T)
    exp_frob = float(np.linalg.norm(a_np, ord="fro"))
    exp_spec = float(np.linalg.svd(a_np, compute_uv=False)[0])
    exp_trace = float(np.trace(a_np))
    exp_strain = float(np.linalg.norm(s_mat, ord="fro"))
    exp_vort = float(np.linalg.norm(o_mat, ord="fro"))

    assert abs(audit_lin.mean_frobenius_norm - exp_frob) < 1e-12
    assert abs(audit_lin.mean_spectral_norm - exp_spec) < 1e-12
    assert abs(audit_lin.mean_trace_divergence - exp_trace) < 1e-12
    assert abs(audit_lin.mean_symmetric_strain_norm - exp_strain) < 1e-12
    assert abs(audit_lin.mean_antisymmetric_vorticity_norm - exp_vort) < 1e-12
    assert audit_lin.max_orthogonality_residual < 1e-12
    assert abs(audit_lin.ftle_top_lyapunov - exp_top_re_eig) < 1e-6

    # Generic default v_init also converges close to exp_top_re_eig over a longer horizon.
    traj_long = rk4_rollout_kernel(_linear_rhs, jnp.asarray([1.0, 0.5, -0.5]), dt=dt, n_steps=300)
    ftle_generic = float(benettin_ftle_kernel(_linear_rhs, traj_long, dt=dt))
    assert abs(ftle_generic - exp_top_re_eig) < 0.06

    # Lorenz-63 chaotic trajectory: exact divergence -(10 + 1 + 8/3) = -41/3 and positive FTLE.
    # Burn 500 transient steps (T=5.0) and evaluate FTLE over 2000 attractor steps (T=20.0).
    dt_lor = 0.01
    traj_lor = rk4_rollout_kernel(
        lorenz63_rhs,
        jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float64),
        dt=dt_lor,
        n_steps=2500,
    )
    audit_lor = audit_chaotic_jacobians(lorenz63_rhs, traj_lor[500:], dt=dt_lor)
    expected_div = -(10.0 + 1.0 + 8.0 / 3.0)
    assert abs(audit_lor.mean_trace_divergence - expected_div) < 1e-12
    assert abs(audit_lor.min_trace_divergence - expected_div) < 1e-12
    assert abs(audit_lor.max_trace_divergence - expected_div) < 1e-12
    assert audit_lor.max_orthogonality_residual < 1e-10
    assert audit_lor.ftle_top_lyapunov > 0.5
    assert set(audit_lor.to_dict().keys()) >= {"ftle_top_lyapunov", "mean_trace_divergence"}


def test_decoupled_hard_concrete_l0_beats_l1_on_shrinkage_bias() -> None:
    """Decoupled hard-concrete L0 mask + refit recovers support with far less bias than L1."""
    rng = np.random.default_rng(123)
    x_data = rng.standard_normal((160, 6))
    w_true = np.asarray([2.4, -1.8, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    y_target = x_data @ w_true

    rep = compare_l0_vs_l1_driver_recovery(
        x_data,
        y_target,
        w_true,
        l0_penalty=0.08,
        l1_penalty=0.5,
        lr=0.06,
        n_steps=350,
        n_refit_steps=150,
        seed=11,
    )
    assert rep.l0_shd == 0
    assert rep.l0_beats_l1_on_bias is True
    assert rep.l0_beats_l1_on_mse is True
    assert rep.l0_active_weight_bias < 0.05
    assert rep.l1_active_weight_bias > 0.4
    assert rep.l0_shrinkage_ratio > 0.98
    assert rep.l1_shrinkage_ratio < 0.85
    assert rep.to_dict()["l0_shd"] == 0
