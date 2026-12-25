"""Tests for ICLR 2027 solver adjoints, Fisher flattening, and SALTO amplification audits.

Covers:
1. Shu et al. (ICLR 2027, #13) reverse-sweep depth-1 block adjoints & 3/3 defects.
2. Makinen et al. (ICLR 2027, #17) exact-JVP Fisher flattening & WhitenedRealNVP.
3. Wang & Foster (ICLR 2027, #20) SALTO centered/anchored operator & adjoint audit.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax._precision import enable_float64, float64_enabled
from mads_jax.audit.reverse_sweep_adjoint import (
    VBDConfig,
    certify_k1_adjoint,
    equation_level_ift_adjoint,
    global_energy_grad,
    make_default_problem,
    saturate_step,
    solve_vbd,
    solve_vbd_custom_kernel,
    solve_vbd_unrolled_kernel,
)
from mads_jax.audit.salto_adjoint_audit import (
    BurgersConfig,
    analytic_heat_propagator,
    audit_surrogate_adjoint_amplification,
    burgers_rollout_kernel,
    burgers_step_kernel,
    compute_linearized_propagator,
    encode_centered,
    encode_uncentered,
    fit_lifted_operator,
    generate_burgers_dataset,
    init_conv_encoder,
    make_planted_blowup_surrogate,
    make_sensor_kernel,
)
from mads_jax.inference._fp64_helpers import safe_norm
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian
from mads_jax.inference.fisher_flattening import (
    apply_orthogonal_alignment,
    banana_4d_simulator,
    canonical_nonlinearity_basis,
    compute_dataset_fishers,
    compute_model_jacobians,
    evaluate_flattening_metrics,
    exact_jvp_fisher,
    flattening_loss_single,
    init_whitened_realnvp,
    jacobian_procrustes_align,
    pullback_fisher_single,
    sample_prior_box,
    train_whitened_realnvp,
    whitened_realnvp_forward,
    whitened_realnvp_forward_and_logdet,
    whitened_realnvp_inverse,
)

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Section A: Strict FP64 & Shared Safe Double-Where / scan_jvp_jacobian Tests
# ---------------------------------------------------------------------------


def test_strict_fp64_enabled_and_preserved() -> None:
    """Verify FP64 is active and preserved through every core kernel."""
    enable_float64()
    assert float64_enabled() is True
    assert jnp.zeros(()).dtype == jnp.float64

    x0, y, mu, lam, _target = make_default_problem(seed=101)
    xf = solve_vbd(x0, y, mu, lam, VBDConfig(num_sweeps=1))
    assert xf.dtype == jnp.float64

    th = jnp.asarray([0.5, -0.3, 0.2, 0.7], dtype=jnp.float64)
    f_mat = exact_jvp_fisher(th, jnp.eye(6, dtype=jnp.float64))
    assert f_mat.dtype == jnp.float64

    u0 = jnp.asarray(make_sensor_kernel(64), dtype=jnp.float64)
    u1 = burgers_step_kernel(u0, dt=0.06, nu=0.1, n_substeps=4)
    assert u1.dtype == jnp.float64


def test_safe_norm_and_saturation_grad_at_zero_and_boundary() -> None:
    """Reverse-mode jax.grad stays exact and finite at zero, boundary, and discarded branches."""
    w = jnp.asarray([1.3, -0.7, 0.5], dtype=jnp.float64)
    z = jnp.zeros((3,), dtype=jnp.float64)

    # safe_norm at exact zero has finite zero gradient (no 0 * inf = NaN).
    g_norm_zero = jax.grad(lambda v: safe_norm(v))(z)
    assert bool(jnp.all(jnp.isfinite(g_norm_zero)))
    assert float(jnp.max(jnp.abs(g_norm_zero))) == 0.0

    # Smooth saturation at exact zero has exact C^1 gradient (c / (c + eps)) * w.
    sat_c, sat_eps = 0.1, 1e-12
    g_smooth_zero = jax.grad(lambda u: jnp.dot(saturate_step(u, sat_c, sat_eps, "smooth"), w))(z)
    expected_zero = (sat_c / (sat_c + sat_eps)) * w
    assert bool(jnp.all(jnp.isfinite(g_smooth_zero)))
    assert float(jnp.max(jnp.abs(g_smooth_zero - expected_zero))) < 1e-15

    # Hard saturation at zero (discarded branch), exact boundary ||u|| == c, interior, exterior.
    u_boundary = jnp.asarray([sat_c, 0.0, 0.0], dtype=jnp.float64)
    u_inside = jnp.asarray([0.03, -0.02, 0.01], dtype=jnp.float64)
    u_outside = jnp.asarray([0.3, 0.4, 0.0], dtype=jnp.float64)  # norm = 0.5 > 0.1

    for u_pt in (z, u_boundary, u_inside):
        g_pt = jax.grad(lambda u: jnp.dot(saturate_step(u, sat_c, sat_eps, "hard"), w))(u_pt)
        assert bool(jnp.all(jnp.isfinite(g_pt)))
        assert float(jnp.max(jnp.abs(g_pt - w))) < 1e-15

    g_out = jax.grad(lambda u: jnp.dot(saturate_step(u, sat_c, sat_eps, "hard"), w))(u_outside)
    r_out = float(jnp.linalg.norm(u_outside))
    expected_out = (sat_c / r_out) * (w - (jnp.dot(u_outside, w) / (r_out * r_out)) * u_outside)
    assert bool(jnp.all(jnp.isfinite(g_out)))
    assert float(jnp.max(jnp.abs(g_out - expected_out))) < 1e-15

    # NaN propagation check: NaN must never be masked to zero.
    u_nan = jnp.asarray([jnp.nan, 0.1, 0.2], dtype=jnp.float64)
    assert bool(jnp.isnan(safe_norm(u_nan)))


def test_scan_jvp_jacobian_jit_vmap_parity_and_nan() -> None:
    """scan_jvp_jacobian matches jacfwd under jit/vmap and propagates NaN loudly."""
    thetas = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.2, -0.5, 0.8, -1.1],
            [-2.0, 2.0, -2.0, 2.0],
        ],
        dtype=jnp.float64,
    )
    eager = jnp.stack([scan_jvp_jacobian(banana_4d_simulator, th) for th in thetas], axis=0)
    jitted = jax.jit(jax.vmap(lambda th: scan_jvp_jacobian(banana_4d_simulator, th)))(thetas)
    ref = jax.vmap(jax.jacfwd(banana_4d_simulator))(thetas)
    assert float(jnp.max(jnp.abs(eager - ref))) < 1e-14
    assert float(jnp.max(jnp.abs(jitted - ref))) < 1e-14

    nan_th = jnp.asarray([0.1, jnp.nan, 0.2, 0.3], dtype=jnp.float64)
    jac_nan = scan_jvp_jacobian(banana_4d_simulator, nan_th)
    assert bool(jnp.all(jnp.isnan(jac_nan)))


# ---------------------------------------------------------------------------
# Section B: Shu et al. (#13) Reverse-Sweep Block Adjoint Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sat_mode", ["smooth", "hard"])
def test_reverse_sweep_k1_exact_parity_smooth_and_hard(sat_mode: str) -> None:
    """At K=1, reverse-sweep custom_vjp matches unrolled jax.grad (< 1e-14) while IFT errs."""
    x0, y, mu, lam, target = make_default_problem(seed=2027)
    cert = certify_k1_adjoint(
        x0,
        y,
        mu,
        lam,
        target,
        config=VBDConfig(num_sweeps=1, sat_mode=sat_mode),
    )
    assert cert.passed is True
    assert cert.failure_reasons == ()
    assert cert.forward_rel_diff < 1e-15
    assert cert.max_custom_rel_err < 1e-14
    assert cert.replay_bytes_per_vertex_per_sweep == 72
    # Equation-level IFT fails sharply at K=1 due to unconverged stationarity residual.
    assert cert.stationarity_residual_norm > 1.0
    assert cert.max_ift_param_rel_err > 0.10


def test_reverse_sweep_depth_sweep_and_ift_convergence() -> None:
    """Reverse-sweep stays < 1e-14 for K in {1, 5, 25} while IFT only recovers at large K."""
    x0, y, mu, lam, target = make_default_problem(seed=2027)
    certs = {
        k: certify_k1_adjoint(x0, y, mu, lam, target, config=VBDConfig(num_sweeps=k))
        for k in (1, 5, 25)
    }
    for k, cert in certs.items():
        assert cert.passed is True, f"K={k} failed: {cert.failure_reasons}"
        assert cert.max_custom_rel_err < 1e-14

    assert certs[25].stationarity_residual_norm < 1e-6 * certs[1].stationarity_residual_norm
    assert certs[25].max_ift_param_rel_err < 1e-2 * certs[1].max_ift_param_rel_err


@pytest.mark.parametrize(
    "defect_kwarg",
    [
        "omit_saturation_jac",
        "omit_state_hessian_tangent",
        "asymmetric_validity_gate",
    ],
)
def test_three_section35_planted_defects_caught_at_k1_and_shrink_at_large_k(
    defect_kwarg: str,
) -> None:
    """All 3 Section 3.5 planted defects fail certify_k1_adjoint at K=1 and shrink at K=25."""
    x0, y, mu, lam, target = make_default_problem(seed=2027)
    cfg_k1 = VBDConfig(num_sweeps=1, **{defect_kwarg: True})
    cfg_k25 = VBDConfig(num_sweeps=25, **{defect_kwarg: True})

    cert_k1 = certify_k1_adjoint(x0, y, mu, lam, target, config=cfg_k1)
    cert_k25 = certify_k1_adjoint(x0, y, mu, lam, target, config=cfg_k25)

    assert cert_k1.passed is False
    assert any(r.startswith("adjoint_parity_failed:") for r in cert_k1.failure_reasons)
    assert cert_k1.max_custom_rel_err > 1e-3
    assert cert_k1.max_param_rel_err > 1e-3
    # Defect errors on (y, mu, lam) shrink dramatically at large K (converged checks hide them).
    assert cert_k25.max_param_rel_err < 0.05 * cert_k1.max_param_rel_err


def test_reverse_sweep_jit_vmap_and_zero_step_grad() -> None:
    """Verify jit/vmap trace parity and exact finite gradients at the zero-step boundary."""
    x0_a, y_a, mu_a, lam_a, tgt_a = make_default_problem(seed=11)
    x0_b, y_b, mu_b, lam_b, tgt_b = make_default_problem(seed=22)

    x0_batch = jnp.stack([x0_a, x0_b], axis=0)
    y_batch = jnp.stack([y_a, y_b], axis=0)
    mu_batch = jnp.asarray([mu_a, mu_b + 0.5], dtype=jnp.float64)
    lam_batch = jnp.asarray([lam_a, lam_b + 0.7], dtype=jnp.float64)
    tgt_batch = jnp.stack([tgt_a, tgt_b], axis=0)

    custom_k3 = functools.partial(solve_vbd_custom_kernel, num_sweeps=3)
    unrolled_k3 = functools.partial(solve_vbd_unrolled_kernel, num_sweeps=3)

    out_custom = jax.jit(jax.vmap(custom_k3, in_axes=(0, 0, 0, 0)))(
        x0_batch, y_batch, mu_batch, lam_batch
    )
    out_unrolled = jax.jit(jax.vmap(unrolled_k3, in_axes=(0, 0, 0, 0)))(
        x0_batch, y_batch, mu_batch, lam_batch
    )
    assert float(jnp.max(jnp.abs(out_custom - out_unrolled))) < 1e-14

    def _loss_c(
        x0_i: jax.Array,
        y_i: jax.Array,
        mu_i: jax.Array,
        lam_i: jax.Array,
        t_i: jax.Array,
    ) -> jax.Array:
        return 0.5 * jnp.sum((custom_k3(x0_i, y_i, mu_i, lam_i) - t_i) ** 2)

    def _loss_u(
        x0_i: jax.Array,
        y_i: jax.Array,
        mu_i: jax.Array,
        lam_i: jax.Array,
        t_i: jax.Array,
    ) -> jax.Array:
        return 0.5 * jnp.sum((unrolled_k3(x0_i, y_i, mu_i, lam_i) - t_i) ** 2)

    gc = jax.jit(jax.vmap(jax.grad(_loss_c, argnums=(0, 1, 2, 3))))(
        x0_batch, y_batch, mu_batch, lam_batch, tgt_batch
    )
    gu = jax.jit(jax.vmap(jax.grad(_loss_u, argnums=(0, 1, 2, 3))))(
        x0_batch, y_batch, mu_batch, lam_batch, tgt_batch
    )
    for g_ci, g_ui in zip(gc, gu, strict=True):
        assert bool(jnp.all(jnp.isfinite(g_ci)))
        assert float(jnp.max(jnp.abs(g_ci - g_ui))) < 1e-13

    # Exact zero-step equilibrium boundary (g_i == 0 and dx_raw == 0 at all 20 nodes).
    rest_pos = np.zeros((20, 3), dtype=np.float64)
    for r in range(4):
        for c in range(5):
            rest_pos[r * 5 + c, 0] = float(r)
            rest_pos[r * 5 + c, 1] = float(c)
    rest_j = jnp.asarray(rest_pos, dtype=jnp.float64)
    f_int_at_rest = global_energy_grad(
        rest_j, rest_j, jnp.asarray(2.0), jnp.asarray(4.0), mass_eff=25.0
    )
    y_eq = rest_j + f_int_at_rest / 25.0
    eq_grad = global_energy_grad(rest_j, y_eq, jnp.asarray(2.0), jnp.asarray(4.0), mass_eff=25.0)
    assert float(jnp.max(jnp.abs(eq_grad))) < 1e-14
    target_j = rest_j + 0.1
    for mode in ("smooth", "hard"):
        cert_zero = certify_k1_adjoint(
            rest_j,
            y_eq,
            2.0,
            4.0,
            target_j,
            config=VBDConfig(num_sweeps=1, sat_mode=mode),
        )
        assert cert_zero.passed is True
        assert cert_zero.max_custom_rel_err < 1e-14


def test_reverse_sweep_nan_rejection() -> None:
    """Every host entry point rejects NaN/Inf with ValueError; raw kernel propagates NaN."""
    x0, y, mu, lam, target = make_default_problem(seed=33)
    x0_nan = x0.copy()
    x0_nan[0, 0] = np.nan
    y_inf = y.copy()
    y_inf[1, 2] = np.inf
    t_nan = target.copy()
    t_nan[2, 1] = np.nan

    with pytest.raises(ValueError):
        solve_vbd(x0_nan, y, mu, lam)
    with pytest.raises(ValueError):
        solve_vbd(x0, y_inf, mu, lam)
    with pytest.raises(ValueError):
        solve_vbd(x0, y, float("nan"), lam)
    with pytest.raises(ValueError):
        certify_k1_adjoint(x0_nan, y, mu, lam, target)
    with pytest.raises(ValueError):
        certify_k1_adjoint(x0, y, mu, lam, t_nan)
    with pytest.raises(ValueError):
        equation_level_ift_adjoint(x0_nan, y, mu, lam, target)

    # Pure jittable kernel must propagate NaN loudly in primal and backward passes.
    g_nan = jax.grad(
        lambda x0_a: (
            0.5
            * jnp.sum(
                (
                    solve_vbd_custom_kernel(x0_a, jnp.asarray(y), jnp.asarray(mu), jnp.asarray(lam))
                    - target
                )
                ** 2
            )
        )
    )(jnp.asarray(x0_nan, dtype=jnp.float64))
    assert bool(jnp.any(jnp.isnan(g_nan)))


# ---------------------------------------------------------------------------
# Section C: Makinen et al. (#17) Fisher Flattening & WhitenedRealNVP Tests
# ---------------------------------------------------------------------------


def test_fisher_and_whitened_realnvp_jit_vmap_grad_boundary() -> None:
    """Verify jit/vmap trace parity and finite reverse-mode gradients at zero and box edges."""
    thetas, tmin, tmax = sample_prior_box(32, seed=42)
    fishers = compute_dataset_fishers(thetas)
    assert fishers.dtype == jnp.float64
    model = init_whitened_realnvp(fishers, tmin, tmax, seed=7)

    probes = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [-2.0, -2.0, -2.0, -2.0],
            [2.0, 2.0, 2.0, 2.0],
            [1.5, -1.2, 0.7, -0.4],
        ],
        dtype=jnp.float64,
    )
    fwd_vmap = jax.jit(
        jax.vmap(whitened_realnvp_forward, in_axes=(None, None, None, None, None, 0, None)),
        static_argnums=(6,),
    )
    inv_vmap = jax.jit(
        jax.vmap(whitened_realnvp_inverse, in_axes=(None, None, None, None, None, 0, None)),
        static_argnums=(6,),
    )

    etas_v = fwd_vmap(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_inv,
        model.rotation,
        probes,
        model.scale_clip,
    )
    etas_e = jnp.stack(
        [
            whitened_realnvp_forward(
                model.layers,
                model.theta_min,
                model.theta_widths,
                model.w_inv,
                model.rotation,
                p,
                model.scale_clip,
            )
            for p in probes
        ],
        axis=0,
    )
    assert float(jnp.max(jnp.abs(etas_v - etas_e))) < 1e-14

    rec_v = inv_vmap(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_mat,
        model.rotation,
        etas_v,
        model.scale_clip,
    )
    assert float(jnp.max(jnp.abs(rec_v - probes))) < 1e-13

    # Reverse-mode grad at origin and boundaries wrt both parameters and theta.
    f_probes = compute_dataset_fishers(np.asarray(probes))
    eye_b = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float64), f_probes.shape)
    f_inv_probes = jnp.linalg.solve(f_probes, eye_b)
    for idx in range(probes.shape[0]):
        g_th = jax.grad(flattening_loss_single, argnums=5)(
            model.layers,
            model.theta_min,
            model.theta_widths,
            model.w_inv,
            model.rotation,
            probes[idx],
            f_probes[idx],
            f_inv_probes[idx],
            model.scale_clip,
        )
        assert bool(jnp.all(jnp.isfinite(g_th)))
        g_eta = jax.grad(
            lambda th: jnp.sum(
                whitened_realnvp_forward_and_logdet(
                    model.layers,
                    model.theta_min,
                    model.theta_widths,
                    model.w_inv,
                    model.rotation,
                    model.log_abs_det_linear,
                    th,
                    model.scale_clip,
                )[0]
            )
        )(probes[idx])
        assert bool(jnp.all(jnp.isfinite(g_eta)))


def test_whitened_realnvp_flattening_and_exact_invertibility() -> None:
    """4-layer WhitenedRealNVP cuts 4D banana condition numbers with < 1e-12 inverse err."""
    th_train, tmin, tmax = sample_prior_box(144, seed=2027)
    th_test, _, _ = sample_prior_box(64, seed=2028)
    f_train = compute_dataset_fishers(th_train)
    f_test = compute_dataset_fishers(th_test)

    model, loss_hist = train_whitened_realnvp(th_train, f_train, tmin, tmax, seed=10, n_steps=350)
    assert float(loss_hist[-1]) < 0.25 * float(loss_hist[0])

    metrics = evaluate_flattening_metrics(model, th_test, f_test)
    assert metrics.raw_mean_cond > 100.0
    assert metrics.cond_reduction_mean > 10.0
    assert metrics.cond_reduction_median > 10.0
    assert metrics.flat_loss_reduction > 10.0
    assert metrics.max_inverse_roundtrip_err < 1e-12
    assert metrics.max_forward_roundtrip_err < 1e-12
    assert metrics.max_logdet_jvp_err < 1e-12


def test_jacobian_procrustes_alignment_and_canonical_basis() -> None:
    """Verify exact O(4) Procrustes recovery (including det=-1) and metric invariance."""
    th_train, tmin, tmax = sample_prior_box(112, seed=501)
    th_eval, _, _ = sample_prior_box(48, seed=502)
    f_train = compute_dataset_fishers(th_train)
    f_eval = compute_dataset_fishers(th_eval)

    m0, _ = train_whitened_realnvp(th_train, f_train, tmin, tmax, seed=1, n_steps=220)
    m1, _ = train_whitened_realnvp(th_train, f_train, tmin, tmax, seed=2, n_steps=220)

    j0 = compute_model_jacobians(m0, th_eval)
    j1 = compute_model_jacobians(m1, th_eval)

    # Planted improper orthogonal transform Q in O(4) with det(Q) = -1.
    rng = np.random.default_rng(77)
    q_mat, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    if np.linalg.det(q_mat) > 0.0:
        q_mat[:, 0] *= -1.0
    assert np.linalg.det(q_mat) < 0.0
    j_rot = jnp.einsum("ij,bjk->bik", jnp.asarray(q_mat.T, dtype=jnp.float64), j0)
    r_rec = jacobian_procrustes_align(j0, j_rot)
    assert float(jnp.max(jnp.abs(r_rec.T @ r_rec - jnp.eye(4)))) < 1e-13
    j_aligned_synth = jnp.einsum("ij,bjk->bik", r_rec, j_rot)
    assert float(jnp.max(jnp.abs(j_aligned_synth - j0))) < 1e-13

    # Align real ensemble member m1 to m0 and place both in the canonical nonlinearity basis.
    r_proc = jacobian_procrustes_align(j0, j1)
    r_basis, s_nl = canonical_nonlinearity_basis(
        j0, np.mean(np.asarray(f_eval), axis=0), tmax - tmin
    )
    assert bool(jnp.all(jnp.diff(s_nl) <= 1e-12))

    unaligned_gap = float(jnp.linalg.norm(j1 - j0))
    j1_aligned_to_0 = jnp.einsum("ij,bjk->bik", r_proc, j1)
    aligned_gap = float(jnp.linalg.norm(j1_aligned_to_0 - j0))
    assert aligned_gap < unaligned_gap

    m0_canon = apply_orthogonal_alignment(m0, r_basis)
    m1_canon = apply_orthogonal_alignment(m1, r_basis @ r_proc)

    # Pullback Fisher metric and Eq. (8) flatness loss are strictly O(4)-invariant.
    met_before = evaluate_flattening_metrics(m1, th_eval, f_eval)
    met_after = evaluate_flattening_metrics(m1_canon, th_eval, f_eval)
    assert abs(met_before.flattened_mean_cond - met_after.flattened_mean_cond) < 1e-10
    loss_diff = abs(met_before.flattened_mean_flat_loss_sq - met_after.flattened_mean_flat_loss_sq)
    assert loss_diff < 1e-10
    assert met_after.max_inverse_roundtrip_err < 1e-12
    assert met_after.max_logdet_jvp_err < 1e-12

    # Verify pullback metric matrix itself is unchanged up to orthogonal similarity.
    j0_c = compute_model_jacobians(m0_canon, th_eval)
    f_t_before = jax.vmap(pullback_fisher_single)(j0, f_eval)
    f_t_after = jax.vmap(pullback_fisher_single)(j0_c, f_eval)
    eig_before = jnp.linalg.eigvalsh(f_t_before)
    eig_after = jnp.linalg.eigvalsh(f_t_after)
    assert float(jnp.max(jnp.abs(eig_before - eig_after))) < 1e-11


def test_fisher_flattening_nan_rejection() -> None:
    """Reject NaN/Inf and non-orthogonal alignment matrices loudly with ValueError."""
    th, tmin, tmax = sample_prior_box(16, seed=9)
    f_mat = compute_dataset_fishers(th)
    model = init_whitened_realnvp(f_mat, tmin, tmax, seed=3)

    th_nan = th.copy()
    th_nan[0, 1] = np.nan
    f_nan = np.asarray(f_mat, dtype=np.float64).copy()
    f_nan[1, 0, 0] = np.inf

    with pytest.raises(ValueError):
        compute_dataset_fishers(th_nan)
    with pytest.raises(ValueError):
        init_whitened_realnvp(f_nan, tmin, tmax)
    with pytest.raises(ValueError):
        train_whitened_realnvp(th_nan, f_mat, tmin, tmax, n_steps=2)
    with pytest.raises(ValueError):
        evaluate_flattening_metrics(model, th_nan, f_mat)
    with pytest.raises(ValueError):
        jacobian_procrustes_align(f_nan, f_mat)
    with pytest.raises(ValueError):
        canonical_nonlinearity_basis(f_nan, np.eye(4), tmax - tmin)
    with pytest.raises(ValueError):
        apply_orthogonal_alignment(model, 2.0 * np.eye(4))


# ---------------------------------------------------------------------------
# Section D: Wang & Foster (#20) SALTO Adjoint Amplification Audit Tests
# ---------------------------------------------------------------------------


def test_burgers_jvp_propagator_and_c1_quadratic_centering() -> None:
    """Verify exact JVP heat propagator (< 1e-14), Burgers jit/vmap, and exact C1 centering."""
    cfg = BurgersConfig(n_grid=64, k_steps=25, horizon=1.5, nu=0.1)
    l_jvp = compute_linearized_propagator(np.zeros((64,), dtype=np.float64), cfg=cfg)
    l_exact = analytic_heat_propagator(cfg)
    assert l_jvp.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(l_jvp - l_exact))) < 1e-14

    # jit/vmap parity and finite reverse-mode gradient at zero initial state.
    u0_batch = jnp.stack(
        [
            jnp.zeros((64,), dtype=jnp.float64),
            jnp.asarray(make_sensor_kernel(64, center=2.0, width=0.5), dtype=jnp.float64),
        ],
        axis=0,
    )
    eager = jnp.stack(
        [burgers_rollout_kernel(u0, 5, cfg.dt, cfg.nu, cfg.n_substeps) for u0 in u0_batch], axis=0
    )
    vmapped = jax.jit(
        jax.vmap(lambda u0: burgers_rollout_kernel(u0, 5, cfg.dt, cfg.nu, cfg.n_substeps))
    )(u0_batch)
    assert float(jnp.max(jnp.abs(eager - vmapped))) < 1e-14

    g_zero = jax.grad(
        lambda u0: jnp.sum(burgers_rollout_kernel(u0, 5, cfg.dt, cfg.nu, cfg.n_substeps)[-1] ** 2)
    )(jnp.zeros((64,), dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_zero)))

    # Closed-form C1 quadratic centering: Phi(0) == 0 and dPhi/dq|_0 == 0 to < 1e-14.
    enc = init_conv_encoder(seed=17)
    z = jnp.zeros((64,), dtype=jnp.float64)
    phi_c0 = encode_centered(enc, z)
    phi_u0 = encode_uncentered(enc, z)
    assert float(jnp.linalg.norm(phi_c0)) < 1e-15
    assert float(jnp.linalg.norm(phi_u0)) > 0.1

    j_c0 = scan_jvp_jacobian(lambda q: encode_centered(enc, q), z)
    assert float(jnp.max(jnp.abs(j_c0))) < 1e-14


def test_salto_passes_audit_while_unconstrained_and_planted_blowup_fail() -> None:
    """SALTO passes all adjoint checks; unconstrained, ablations, and planted blowup fail loudly."""
    cfg = BurgersConfig(n_grid=64, k_steps=25, horizon=1.5, nu=0.1)
    train_trajs = generate_burgers_dataset(24, seed=2027, cfg=cfg)
    test_trajs = generate_burgers_dataset(8, seed=2028, cfg=cfg)
    l_prop = compute_linearized_propagator(np.zeros((64,), dtype=np.float64), cfg=cfg)
    sensor = make_sensor_kernel(64, center=4.0, width=0.25)

    salto_model, _ = fit_lifted_operator(
        train_trajs,
        l_prop,
        use_c1_centering=True,
        use_c2_c3_anchoring=True,
        seed=5,
        n_outer_steps=6,
    )
    unc_model, _ = fit_lifted_operator(
        train_trajs,
        l_prop,
        use_c1_centering=False,
        use_c2_c3_anchoring=False,
        seed=5,
        n_outer_steps=6,
    )
    c1_only_model, _ = fit_lifted_operator(
        train_trajs,
        l_prop,
        use_c1_centering=True,
        use_c2_c3_anchoring=False,
        seed=5,
        n_outer_steps=3,
    )
    c23_only_model, _ = fit_lifted_operator(
        train_trajs,
        l_prop,
        use_c1_centering=False,
        use_c2_c3_anchoring=True,
        seed=5,
        n_outer_steps=3,
    )
    blowup_model = make_planted_blowup_surrogate(salto_model)

    res_salto = audit_surrogate_adjoint_amplification(
        salto_model, test_trajs, l_prop, sensor, cfg=cfg, model_name="salto_c1_c2_c3"
    )
    res_unc = audit_surrogate_adjoint_amplification(
        unc_model, test_trajs, l_prop, sensor, cfg=cfg, model_name="unconstrained_8ch"
    )
    res_c1 = audit_surrogate_adjoint_amplification(
        c1_only_model, test_trajs, l_prop, sensor, cfg=cfg, model_name="centering_only_c1"
    )
    res_c23 = audit_surrogate_adjoint_amplification(
        c23_only_model, test_trajs, l_prop, sensor, cfg=cfg, model_name="anchoring_only_c2_c3"
    )
    res_blowup = audit_surrogate_adjoint_amplification(
        blowup_model, test_trajs, l_prop, sensor, cfg=cfg, model_name="planted_blowup_control"
    )

    # Full SALTO passes every check and matches exact linear adjoint to machine precision.
    assert res_salto.passed is True, f"SALTO failed: {res_salto.failure_reasons}"
    assert res_salto.forward_rollout_rel_err < 0.5 * res_salto.linear_baseline_rollout_rel_err
    assert res_salto.state_adjoint_rel_err < 1e-13
    assert res_salto.small_amp_grad_rel_err < 1e-13
    assert res_salto.origin_bias < 1e-14
    assert res_salto.small_amp_meas_rel_err < 5e-3
    assert abs(res_salto.state_norm_amplification_vs_exact - 1.0) < 1e-13
    assert 0.55 < res_salto.exact_linear_adjoint_norm_ratio < 0.75
    assert 1.8 <= res_salto.quadratic_remainder_slope <= 2.2

    # Unconstrained 8-channel lift fails loudly despite low forward error.
    assert res_unc.passed is False
    assert res_unc.state_adjoint_rel_err > 1e-2
    assert res_unc.small_amp_grad_rel_err > 1e-2
    assert res_unc.origin_bias > 1e-8
    assert res_unc.small_amp_meas_rel_err > 1e-2

    # Ablations confirm both C1 and C2+C3 are strictly necessary (Wang & Foster Table 2).
    assert res_c1.origin_bias < 1e-14
    assert res_c1.passed is False
    assert res_c1.state_adjoint_rel_err > 1e-2

    assert res_c23.state_adjoint_rel_err < 1e-13
    assert res_c23.passed is False
    assert res_c23.origin_bias > 1e-8
    assert res_c23.small_amp_grad_rel_err > 1e-2

    # Planted blowup negative control catches backward norm amplification explicitly.
    assert res_blowup.passed is False
    assert res_blowup.origin_bias < 1e-14
    assert res_blowup.backward_state_norm_ratio > 10.0
    assert res_blowup.state_norm_amplification_vs_exact > 20.0
    assert any(
        r.startswith("backward_state_amplification_exceeded:") for r in res_blowup.failure_reasons
    )


def test_salto_nan_rejection() -> None:
    """Reject NaN/Inf loudly across propagator, trainer, and adjoint amplification audit."""
    cfg = BurgersConfig(n_grid=64, k_steps=10, horizon=0.6, nu=0.1)
    trajs = generate_burgers_dataset(4, seed=71, cfg=cfg)
    l_prop = compute_linearized_propagator(np.zeros((64,), dtype=np.float64), cfg=cfg)
    sensor = make_sensor_kernel(64)
    model, _ = fit_lifted_operator(trajs, l_prop, n_outer_steps=0)

    bad_base = np.zeros((64,), dtype=np.float64)
    bad_base[3] = np.nan
    with pytest.raises(ValueError):
        compute_linearized_propagator(bad_base, cfg=cfg)

    bad_trajs = trajs.copy()
    bad_trajs[0, 1, 2] = np.inf
    with pytest.raises(ValueError):
        fit_lifted_operator(bad_trajs, l_prop, n_outer_steps=1)
    with pytest.raises(ValueError):
        audit_surrogate_adjoint_amplification(model, bad_trajs, l_prop, sensor, cfg=cfg)

    bad_sensor = sensor.copy()
    bad_sensor[5] = np.nan
    with pytest.raises(ValueError):
        audit_surrogate_adjoint_amplification(model, trajs, l_prop, bad_sensor, cfg=cfg)

    bad_model = model._replace(g_qphi=model.g_qphi.at[0, 0].set(jnp.nan))
    with pytest.raises(ValueError):
        audit_surrogate_adjoint_amplification(bad_model, trajs, l_prop, sensor, cfg=cfg)
