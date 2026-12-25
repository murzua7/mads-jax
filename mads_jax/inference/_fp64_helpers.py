"""Shared strict-float64 JAX helpers for Fisher flattening and adjoint audits.

Never mutates JAX global precision on import; callers enforce float64 via
``mads_jax._precision.require_float64`` at public entry points.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

Array = Any
PyTree = Any


def check_finite_array(arr: Any, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Validate that a host-visible array or scalar is finite and float64-convertible."""
    out = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"Non-finite values (NaN or Inf) rejected in '{name}'.")
    return out


def check_positive_scalar(val: float, name: str) -> float:
    """Validate that a scalar parameter is finite and strictly positive."""
    fval = float(val)
    if not np.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Parameter '{name}' must be finite and strictly positive, got {val!r}.")
    return fval


def safe_norm(
    v: Array,
    axis: int | tuple[int, ...] = -1,
    keepdims: bool = False,
) -> Array:
    """Euclidean norm using double-where so jax.grad at v=0 is finite while NaN propagates."""
    v_arr = jnp.asarray(v, dtype=jnp.float64)
    r_sq = jnp.sum(v_arr * v_arr, axis=axis, keepdims=keepdims)
    is_zero = r_sq <= 0.0
    safe_r_sq = jnp.where(is_zero, jnp.ones_like(r_sq), r_sq)
    return jnp.where(is_zero, jnp.zeros_like(r_sq), jnp.sqrt(safe_r_sq))


def clip_pytree_grad_norm(grads: PyTree, max_norm: float) -> PyTree:
    """Clip global L2 norm of a PyTree of gradients using safe double-where."""
    leaves = jax.tree_util.tree_leaves(grads)
    sq_sum = jnp.zeros((), dtype=jnp.float64)
    for leaf in leaves:
        leaf_arr = jnp.asarray(leaf, dtype=jnp.float64)
        sq_sum = sq_sum + jnp.sum(leaf_arr * leaf_arr)
    is_zero = sq_sum <= 0.0
    safe_sq = jnp.where(is_zero, jnp.ones((), dtype=jnp.float64), sq_sum)
    g_norm = jnp.where(is_zero, jnp.zeros((), dtype=jnp.float64), jnp.sqrt(safe_sq))
    too_big = g_norm > max_norm
    safe_denom = jnp.where(too_big, g_norm, jnp.ones((), dtype=jnp.float64))
    scale = jnp.where(too_big, max_norm / safe_denom, jnp.ones((), dtype=jnp.float64))
    return jax.tree_util.tree_map(lambda g: jnp.asarray(g, dtype=jnp.float64) * scale, grads)


def adam_init(params: PyTree) -> tuple[PyTree, PyTree]:
    """Initialize zero FP64 first and second moment PyTrees for Adam."""
    m0 = jax.tree_util.tree_map(lambda p: jnp.zeros_like(jnp.asarray(p, dtype=jnp.float64)), params)
    v0 = jax.tree_util.tree_map(lambda p: jnp.zeros_like(jnp.asarray(p, dtype=jnp.float64)), params)
    return m0, v0


def adam_step(
    params: PyTree,
    grads: PyTree,
    m_state: PyTree,
    v_state: PyTree,
    step_idx: Array,
    lr: Array | float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[PyTree, PyTree, PyTree]:
    """Perform one exact FP64 Adam optimization step."""
    t = jnp.asarray(step_idx, dtype=jnp.float64) + 1.0
    m_new = jax.tree_util.tree_map(lambda m, g: beta1 * m + (1.0 - beta1) * g, m_state, grads)
    v_new = jax.tree_util.tree_map(lambda v, g: beta2 * v + (1.0 - beta2) * (g * g), v_state, grads)
    bc1 = 1.0 - jnp.power(jnp.asarray(beta1, dtype=jnp.float64), t)
    bc2 = 1.0 - jnp.power(jnp.asarray(beta2, dtype=jnp.float64), t)
    lr_arr = jnp.asarray(lr, dtype=jnp.float64)

    def _update(p: Array, m: Array, v: Array) -> Array:
        m_hat = m / bc1
        v_hat = v / bc2
        return p - lr_arr * m_hat / (jnp.sqrt(v_hat) + eps)

    p_new = jax.tree_util.tree_map(_update, params, m_new, v_new)
    return p_new, m_new, v_new


__all__ = [
    "Array",
    "PyTree",
    "adam_init",
    "adam_step",
    "check_finite_array",
    "check_positive_scalar",
    "clip_pytree_grad_norm",
    "safe_norm",
]
