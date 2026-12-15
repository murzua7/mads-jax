"""Tests for device-resident batched Trust-Region LM and padded vmap auditing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax.inference import (
    BatchedTRLMConfig,
    BatchedTRLMTask,
    batched_tr_lm_linear_step,
    build_batched_tr_lm_kernels,
    clarke_kink_bundle_probe,
    classify_convergence_status,
    merge_shard_results,
    projected_lbfgs_direction,
    run_batched_tr_lm_pool,
    run_batched_vmap_audit,
    run_cpu_audit,
    scan_jvp_jacobian,
)

jax.config.update("jax_enable_x64", True)


def test_batched_tr_lm_linear_step_jit_vmap_grad_and_nan() -> None:
    """Linear step traces under jit/vmap, gives finite grad at zero/boundary, and flags NaN."""
    dim = 4
    h_gn = jnp.eye(dim, dtype=jnp.float64) * 2.0 + 0.1 * jnp.ones((dim, dim), dtype=jnp.float64)

    def _obj(u: jax.Array, g: jax.Array, mu: jax.Array) -> jax.Array:
        u_c, s = batched_tr_lm_linear_step(u, g, h_gn, mu, box_limit=1.0, max_step=0.5)
        return jnp.sum(u_c**2) + jnp.sum(s**2)

    grad_fn = jax.jit(jax.grad(_obj, argnums=(0, 1, 2)))
    for u_in, g_in in (
        (jnp.zeros(dim, dtype=jnp.float64), jnp.zeros(dim, dtype=jnp.float64)),
        (
            jnp.array([1.0, -1.0, 0.2, -0.4], dtype=jnp.float64),
            jnp.array([-1.5, 1.5, 0.3, -0.2], dtype=jnp.float64),
        ),
    ):
        du, dg, dmu = grad_fn(u_in, g_in, jnp.asarray(1e-2, dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(du)))
        assert bool(jnp.all(jnp.isfinite(dg)))
        assert bool(jnp.all(jnp.isfinite(dmu)))

    # Box-bound active set keeps outward-pointing coordinates pinned to the boundary
    u_bd = jnp.array([1.0, -1.0, 0.0, 0.0], dtype=jnp.float64)
    g_out = jnp.array([-3.0, 3.0, 0.5, -0.5], dtype=jnp.float64)
    u_c, s_c = batched_tr_lm_linear_step(u_bd, g_out, h_gn, 1e-3, box_limit=1.0, max_step=0.5)
    assert float(jnp.max(jnp.abs(u_c))) <= 1.0 + 1e-12
    assert float(u_c[0]) == pytest.approx(1.0, abs=1e-12)
    assert float(u_c[1]) == pytest.approx(-1.0, abs=1e-12)
    assert float(s_c[0]) == pytest.approx(0.0, abs=1e-12)

    # Non-finite input or negative damping must propagate NaN loudly
    u_nan, s_nan = batched_tr_lm_linear_step(
        jnp.array([jnp.nan, 0.0, 0.0, 0.0], dtype=jnp.float64), g_out, h_gn, 1e-2
    )
    assert bool(jnp.all(jnp.isnan(u_nan)))
    assert bool(jnp.all(jnp.isnan(s_nan)))

    u_neg, _ = batched_tr_lm_linear_step(u_bd, g_out, h_gn, -1.0)
    assert bool(jnp.all(jnp.isnan(u_neg)))

    # Batched vmap + jit execution
    batched_step = jax.jit(
        jax.vmap(lambda u_i, g_i: batched_tr_lm_linear_step(u_i, g_i, h_gn, 1e-2, box_limit=1.0))
    )
    u_batch = jnp.stack([u_bd, jnp.zeros(dim, dtype=jnp.float64)], axis=0)
    g_batch = jnp.stack([g_out, jnp.ones(dim, dtype=jnp.float64)], axis=0)
    uc_b, sc_b = batched_step(u_batch, g_batch)
    assert uc_b.shape == (2, dim)
    assert sc_b.shape == (2, dim)
    assert bool(jnp.all(jnp.isfinite(uc_b)))


def test_run_batched_tr_lm_pool_matches_closed_form_and_refills_slots() -> None:
    """Piggyback slot refill solves 14 distinct nonlinear/quadratic tasks across width 4."""
    dim = 4
    n_ctx = 14
    rng = np.random.default_rng(2026)
    a_mats = rng.normal(scale=0.6, size=(n_ctx, 8, dim)) + np.broadcast_to(
        np.eye(8, dim), (n_ctx, 8, dim)
    )
    targets = rng.uniform(-0.8, 0.8, size=(n_ctx, dim))
    a_j = jnp.asarray(a_mats, dtype=jnp.float64)
    t_j = jnp.asarray(targets, dtype=jnp.float64)

    def _single_res(u: jax.Array, idx: jax.Array) -> jax.Array:
        du = u - t_j[idx]
        return a_j[idx] @ du + 0.15 * jnp.sin(a_j[idx] @ du)

    eval_res = jax.jit(jax.vmap(_single_res, in_axes=(0, 0)))
    eval_jac = jax.jit(jax.vmap(jax.jacfwd(_single_res, argnums=0), in_axes=(0, 0)))

    cfg = BatchedTRLMConfig(max_steps=40, gtol=1e-9, ftol=1e-12, box_limit=2.0)
    kern = build_batched_tr_lm_kernels(d_dim=dim, cfg=cfg)
    tasks = [
        BatchedTRLMTask(
            task_id=i,
            data_idx=i,
            u_init=np.zeros(dim, dtype=np.float64),
            prior_prec=0.0,
        )
        for i in range(n_ctx)
    ]
    res, stats = run_batched_tr_lm_pool(
        eval_res,
        eval_jac,
        tasks,
        pool_width=4,
        d_dim=dim,
        cfg=cfg,
        kernels=kern,
    )
    assert len(res) == n_ctx
    assert stats["n_tasks_completed"] == n_ctx
    assert 0.0 < stats["res_slot_duty_cycle"] <= 1.0
    assert 0.0 < stats["jac_slot_duty_cycle"] <= 1.0
    for i in range(n_ctx):
        assert res[i].converged is True
        assert res[i].final_loss < 1e-12
        assert np.max(np.abs(res[i].best_u - targets[i])) < 1e-7


def test_run_batched_tr_lm_pool_zero_steps_and_error_guards() -> None:
    """`max_steps=0` exits cleanly and duplicate IDs or non-finite inputs fail loudly."""
    dim = 3

    @jax.jit
    def eval_res(u_b: jax.Array, idx_b: jax.Array) -> jax.Array:
        del idx_b
        return u_b - 0.5

    @jax.jit
    def eval_jac(u_b: jax.Array, idx_b: jax.Array) -> jax.Array:
        del idx_b
        eye = jnp.eye(dim, dtype=jnp.float64)[None, :, :]
        return jnp.broadcast_to(eye, (u_b.shape[0], dim, dim))

    tasks = [
        BatchedTRLMTask(task_id=k, data_idx=0, u_init=np.zeros(dim, dtype=np.float64))
        for k in range(3)
    ]
    res, stats = run_batched_tr_lm_pool(
        eval_res,
        eval_jac,
        tasks,
        pool_width=2,
        d_dim=dim,
        cfg=BatchedTRLMConfig(max_steps=0),
    )
    assert stats["n_tasks_completed"] == 3
    for k in range(3):
        assert np.allclose(res[k].best_u, np.zeros(dim, dtype=np.float64))

    with pytest.raises(ValueError, match="Non-finite"):
        run_batched_tr_lm_pool(
            eval_res,
            eval_jac,
            [BatchedTRLMTask(task_id=0, data_idx=0, u_init=np.array([np.nan, 0.0, 0.0]))],
            pool_width=2,
            d_dim=dim,
        )

    with pytest.raises(ValueError, match="Duplicate task_id"):
        run_batched_tr_lm_pool(
            eval_res,
            eval_jac,
            [
                BatchedTRLMTask(task_id=7, data_idx=0, u_init=np.zeros(dim)),
                BatchedTRLMTask(task_id=7, data_idx=0, u_init=np.zeros(dim)),
            ],
            pool_width=2,
            d_dim=dim,
        )


def test_run_batched_vmap_audit_padding_invariance_and_exact_parity() -> None:
    """Padded fixed-width vmap audit matches sequential evaluation to <= 1e-13."""
    items = [{"x": jnp.asarray(float(i) * 0.3 + 0.1, dtype=jnp.float64)} for i in range(7)]

    def _audit(item: dict[str, jax.Array]) -> dict[str, jax.Array]:
        x = item["x"]
        return {"gap": jnp.abs(jnp.sin(x) ** 2 + jnp.cos(x) ** 2 - 1.0), "val": x * x + 2.0 * x}

    batched = run_batched_vmap_audit(_audit, items, chunk_size=4)
    assert len(batched) == len(items)
    for item, out in zip(items, batched, strict=True):
        ref = _audit(item)
        assert float(out["gap"]) <= 1e-15
        assert abs(float(out["val"]) - float(ref["val"])) <= 1e-13


def test_scan_jvp_jacobian_nested_vmap_jit_grad_and_nan() -> None:
    """Scan JVP matches jacfwd & FD under outer+inner vmap, has finite grad, flags NaN."""
    rng = np.random.default_rng(20261215)
    n_batch, n_inner, d_dim = 4, 6, 8
    w_all = jnp.asarray(rng.normal(scale=0.4, size=(n_batch, n_inner, d_dim)), dtype=jnp.float64)
    u_all = jnp.asarray(rng.uniform(-0.7, 0.7, size=(n_batch, d_dim)), dtype=jnp.float64)

    def _inner_vmap_res(u: jax.Array, w_c: jax.Array) -> jax.Array:
        def _one_origin(w_row: jax.Array) -> jax.Array:
            z = jnp.dot(w_row, u)
            return jnp.where(z > 0.0, jnp.sin(z) + 0.2 * z * z, 0.5 * jnp.tanh(z))

        return jax.vmap(_one_origin)(w_c)

    # Outer vmap over batch + scan over tangents + inner vmap over origins (never triple-vmap!)
    jac_scan_batch = jax.jit(
        jax.vmap(lambda u_i, w_i: scan_jvp_jacobian(_inner_vmap_res, u_i, w_i))
    )
    j_scan = np.asarray(jac_scan_batch(u_all, w_all), dtype=np.float64)
    assert j_scan.shape == (n_batch, n_inner, d_dim)

    for b in range(n_batch):
        j_ref = np.asarray(jax.jacfwd(_inner_vmap_res)(u_all[b], w_all[b]), dtype=np.float64)
        assert float(np.max(np.abs(j_scan[b] - j_ref))) <= 1e-13

        # Central finite-difference check
        eps = 1e-6
        u_np = np.asarray(u_all[b], dtype=np.float64)
        j_fd = np.zeros_like(j_ref)
        for k in range(d_dim):
            e_k = np.zeros(d_dim, dtype=np.float64)
            e_k[k] = eps
            fp = np.asarray(_inner_vmap_res(jnp.asarray(u_np + e_k), w_all[b]), dtype=np.float64)
            fm = np.asarray(_inner_vmap_res(jnp.asarray(u_np - e_k), w_all[b]), dtype=np.float64)
            j_fd[:, k] = (fp - fm) / (2.0 * eps)
        assert float(np.max(np.abs(j_scan[b] - j_fd))) <= 1e-7

    # Reverse-mode jax.grad through scan_jvp_jacobian at zero, interior, and discarded where branch
    def _jac_norm_sq(u: jax.Array) -> jax.Array:
        return jnp.sum(scan_jvp_jacobian(_inner_vmap_res, u, w_all[0]) ** 2)

    grad_fn = jax.jit(jax.grad(_jac_norm_sq))
    for u_pt in (jnp.zeros(d_dim, dtype=jnp.float64), u_all[0], jnp.full(d_dim, -0.5)):
        g_pt = grad_fn(u_pt)
        assert bool(jnp.all(jnp.isfinite(g_pt)))

    # Loud NaN propagation on NaN / Inf inputs
    u_bad = u_all[0].at[0].set(jnp.nan)
    j_nan = scan_jvp_jacobian(_inner_vmap_res, u_bad, w_all[0])
    assert bool(jnp.all(jnp.isnan(j_nan)))

    tb_bad = jnp.eye(d_dim, dtype=jnp.float64).at[1, 1].set(jnp.inf)
    j_inf = scan_jvp_jacobian(_inner_vmap_res, u_all[0], w_all[0], tangent_basis=tb_bad)
    assert bool(jnp.all(jnp.isnan(j_inf)))


def test_full_hgn_lbfgs_beats_diagonal_on_rotated_ill_conditioned_nls() -> None:
    """Full-H_gn L-BFGS converges fast on rotated cond=1e4 24D non-zero-residual NLS."""
    rng = np.random.default_rng(42)
    dim = 24
    m_res = 48
    q_left, _ = np.linalg.qr(rng.normal(size=(m_res, dim)))
    q_right, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    svals = np.geomspace(1.0, 1e-2, dim)
    a_mat = q_left @ np.diag(svals) @ q_right.T
    u_star = rng.uniform(-0.4, 0.4, size=(dim,))
    # Pure orthogonal non-zero residual preserves interior optimum while giving Hessian mismatch
    raw_off = rng.normal(scale=0.08, size=(m_res,))
    r_offset = raw_off - q_left @ (q_left.T @ raw_off)

    def _res_and_jac(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        du = u - u_star
        r = a_mat @ du + 0.02 * (a_mat @ (du**2)) + r_offset
        jac = a_mat + 0.04 * (a_mat * du[None, :])
        return r, jac

    def _run_lbfgs(*, use_full_hgn: bool, steps: int) -> float:
        u_cur = np.zeros(dim, dtype=np.float64)
        s_h: list[np.ndarray] = []
        y_h: list[np.ndarray] = []
        r, jac = _res_and_jac(u_cur)
        loss = 0.5 * float(np.dot(r, r))
        g = jac.T @ r
        h_gn = jac.T @ jac + 1e-8 * np.eye(dim)
        for _ in range(steps):
            if float(np.max(np.abs(g))) < 1e-8:
                break
            d = projected_lbfgs_direction(
                u_cur,
                g,
                s_h,
                y_h,
                box_limit=3.0,
                h_gn_0=h_gn if use_full_hgn else None,
                diag_h0=None if use_full_hgn else np.diag(h_gn),
            )
            assert float(np.dot(g, d)) < 0.0
            alpha = 1.0
            while alpha > 1e-8:
                u_try = np.clip(u_cur + alpha * d, -3.0, 3.0)
                r_try, jac_try = _res_and_jac(u_try)
                loss_try = 0.5 * float(np.dot(r_try, r_try))
                if loss_try <= loss + 1e-4 * alpha * float(np.dot(g, d)):
                    g_try = jac_try.T @ r_try
                    s_h.append(u_try - u_cur)
                    y_h.append(g_try - g)
                    u_cur, r, jac, loss, g = u_try, r_try, jac_try, loss_try, g_try
                    h_gn = jac.T @ jac + 1e-8 * np.eye(dim)
                    break
                alpha *= 0.5
        return float(np.max(np.abs(g)))

    g_full = _run_lbfgs(use_full_hgn=True, steps=15)
    g_diag = _run_lbfgs(use_full_hgn=False, steps=15)
    assert g_full < 1e-7
    assert g_full < 0.01 * g_diag

    # Loud NaN refusal
    with pytest.raises(ValueError, match="Non-finite"):
        projected_lbfgs_direction(
            np.array([np.nan, 0.0]), np.array([1.0, 1.0]), [], []
        )


def test_clarke_kink_bundle_probe_and_pool_polish_certification() -> None:
    """Two-point Wolfe bundle certifies piecewise-linear V-kinks and escapes kink ridges."""
    # Exact V-kink minimum: g_left = [-0.005, 0], g_right = [+0.005, 0], loss_right >= loss_left
    u0 = np.array([0.0, 0.0], dtype=np.float64)
    ck_min = clarke_kink_bundle_probe(
        u0,
        np.array([-0.005, 0.0], dtype=np.float64),
        np.array([0.005, 0.0], dtype=np.float64),
        loss_left=1.0,
        loss_right=1.0 + 1e-9,
    )
    assert ck_min.kink_flipped is True
    assert ck_min.clarke_certified is True
    assert ck_min.clarke_grad_inf < 1e-12
    st_name, conv = classify_convergence_status(
        0.005,
        1e2,
        ftol_met=False,
        polish_ran=True,
        clarke_grad_inf=ck_min.clarke_grad_inf,
        clarke_kink_verified=ck_min.clarke_certified,
    )
    assert st_name == "converged_clarke_kink"
    assert conv is True

    # Sloped kink ridge: opposite slope in dim 0, downward ridge slope in dim 1 -> escape direction
    ck_ridge = clarke_kink_bundle_probe(
        u0,
        np.array([-0.10, 0.02], dtype=np.float64),
        np.array([0.10, 0.02], dtype=np.float64),
        loss_left=2.0,
        loss_right=2.01,
    )
    assert ck_ridge.kink_flipped is True
    assert ck_ridge.clarke_certified is False
    assert abs(float(ck_ridge.escape_direction[0])) < 1e-12
    assert float(ck_ridge.escape_direction[1]) < -1e-3

    # Non-finite input refused loudly
    with pytest.raises(ValueError, match="Non-finite"):
        clarke_kink_bundle_probe(u0, np.array([np.nan, 0.0]), np.zeros(2), 1.0, 1.0)
    assert classify_convergence_status(float("nan"), 1.0, ftol_met=False) == ("non_finite", False)

    # End-to-end Phase 2 polish on a piecewise-linear V-kink task inside run_batched_tr_lm_pool
    # f(u) = 0.5 * (|u_0| + 0.01)^2 + 0.5 * (u_1 - 0.3)^2 has a V-kink minimum at (0.0, 0.3)
    # with one-sided |g_0| = 0.01 > gtol, cleanly certified as converged_clarke_kink!
    @jax.jit
    def _kink_res(u_b: jax.Array, idx_b: jax.Array) -> jax.Array:
        del idx_b
        r0 = jnp.abs(u_b[:, 0]) + 0.01
        r1 = u_b[:, 1] - 0.3
        return jnp.stack([r0, r1], axis=1)

    @jax.jit
    def _kink_jac(u_b: jax.Array, idx_b: jax.Array) -> jax.Array:
        del idx_b
        s0 = jnp.where(u_b[:, 0] >= 0.0, 1.0, -1.0)
        z = jnp.zeros_like(s0)
        o = jnp.ones_like(s0)
        row0 = jnp.stack([s0, z], axis=1)
        row1 = jnp.stack([z, o], axis=1)
        return jnp.stack([row0, row1], axis=1)

    cfg = BatchedTRLMConfig(
        max_steps=10,
        gtol=1e-6,
        ftol_grad_guard=1e-4,
        use_lbfgs_polish=True,
        lbfgs_maxiter=20,
        use_full_hgn_lbfgs=True,
        use_clarke_kink_bundle=True,
    )
    tasks = [BatchedTRLMTask(task_id=0, data_idx=0, u_init=np.array([0.0, 0.0]))]
    sols, stats = run_batched_tr_lm_pool(
        _kink_res, _kink_jac, tasks, pool_width=2, d_dim=2, cfg=cfg
    )
    assert sols[0].converged is True
    assert sols[0].status == "converged_clarke_kink"
    assert sols[0].final_grad_inf_norm >= 0.009  # raw one-sided grad norm preserved honestly!
    assert sols[0].clarke_grad_inf_norm is not None
    assert sols[0].clarke_grad_inf_norm < 1e-4
    assert abs(float(sols[0].best_u[1]) - 0.3) < 1e-5
    assert stats["n_clarke_kink_certified"] == 1


def test_run_cpu_audit_and_merge_shard_results() -> None:
    """CPU audit pins tensors onto CPU cleanly and shard merge rejects duplicates/missing keys."""
    x_arr = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)

    def _audit(vec: jax.Array, *, scale: float) -> tuple[str, float]:
        dev_kind = str(next(iter(vec.devices())).platform)
        return dev_kind, float(jnp.sum(vec * scale))

    plat, total = run_cpu_audit(_audit, x_arr, scale=2.0)
    assert plat == "cpu"
    assert total == pytest.approx(12.0)

    merged = merge_shard_results(
        [{"US": {"loss": 1.0}, "CHL": {"loss": 2.0}}, {"BRA": {"loss": 3.0}, "FRA": {"loss": 4.0}}],
        expected_keys=("US", "CHL", "BRA", "FRA"),
    )
    assert set(merged.keys()) == {"US", "CHL", "BRA", "FRA"}

    with pytest.raises(ValueError, match="Duplicate shard key"):
        merge_shard_results([{"US": 1}, {"US": 2}])
    with pytest.raises(ValueError, match="Missing expected shard keys"):
        merge_shard_results([{"US": 1}], expected_keys=("US", "FRA"))
