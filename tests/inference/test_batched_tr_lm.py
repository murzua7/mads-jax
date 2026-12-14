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
    run_batched_tr_lm_pool,
    run_batched_vmap_audit,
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
