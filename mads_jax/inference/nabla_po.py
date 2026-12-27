"""Isolated policy-only environment-gradient primitives (P0-04, Lu et al. 2026 nabla-PO).

WARNING: ``median_clip_sample_grads`` and ``zero_forward_policy_surrogate`` are strictly for
stochastic multi-trajectory policy updates. Never route them into exact-FP64 TR-LM calibration
(``scan_jvp_jacobian``) or Fisher identifiability audits.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from mads_jax._precision import require_float64
from mads_jax.inference._fp64_helpers import check_positive_scalar, safe_norm

Array = Any


def median_clip_sample_grads(sample_grads: Array, *, kappa: float = 3.0) -> Array:
    """Per-sample median-relative gradient clipping (Eq. 3, nabla-PO).

    ``g_tilde_i = g_i * min(1, kappa * median_j(||g_j||_2) / ||g_i||_2)`` in exact FP64.
    Finite reverse-mode gradients at zero rows; propagates NaN loudly.
    """
    require_float64(allow_float32=False)
    k = check_positive_scalar(kappa, "kappa")
    if k < 1.0:
        raise ValueError(f"kappa must be >= 1.0, got {kappa!r}")
    g64 = jnp.asarray(sample_grads, dtype=jnp.float64)
    if g64.ndim < 2:
        raise ValueError(f"sample_grads must have batch axis [B, ...], got shape {g64.shape}")
    flat = g64.reshape((g64.shape[0], -1))
    norms = safe_norm(flat, axis=-1, keepdims=False)  # [B]
    med = jnp.median(norms)
    cap = jnp.asarray(k, dtype=jnp.float64) * med
    is_clipped = (norms > cap) & (norms > 0.0)
    safe_n = jnp.where(is_clipped, norms, 1.0)
    scale = jnp.where(is_clipped, cap / safe_n, 1.0)
    scale_bc = scale.reshape((g64.shape[0],) + (1,) * (g64.ndim - 1))
    out = g64 * scale_bc
    any_nan = jnp.any(jnp.isnan(g64))
    return jnp.where(any_nan, jnp.nan, out)


def rms_action_targets(actions: Array, clipped_grads: Array, *, delta: float = 0.03) -> Array:
    """RMS-normalized action targets y_t = a_t + delta * g_tilde / RMS(g_tilde) (Eq. 4)."""
    require_float64(allow_float32=False)
    d = check_positive_scalar(delta, "delta")
    a64 = jnp.asarray(actions, dtype=jnp.float64)
    g64 = jnp.asarray(clipped_grads, dtype=jnp.float64)
    if a64.shape != g64.shape:
        raise ValueError(f"actions shape {a64.shape} != clipped_grads shape {g64.shape}")
    ms = jnp.mean(g64 * g64)
    is_pos = ms > 0.0
    safe_ms = jnp.where(is_pos, ms, 1.0)
    rms = jnp.where(is_pos, jnp.sqrt(safe_ms), 1.0)
    step = jnp.where(is_pos, (jnp.asarray(d, dtype=jnp.float64) / rms) * g64, jnp.zeros_like(g64))
    bad = jnp.any(jnp.isnan(a64)) | jnp.any(jnp.isnan(g64))
    return jnp.where(bad, jnp.nan, a64 + step)


@jax.custom_jvp
def zero_forward_policy_surrogate(surrogate_val: Array) -> Array:
    """Policy-only backward-only analytic surrogate (Eq. 5): primal 0.0, tangent d(surrogate_val).

    Kept strictly out of ``mads_jax.smooth`` so downstream calibration modules cannot
    accidentally import it into exact finite-difference or Fisher-audited paths.
    """
    s64 = jnp.asarray(surrogate_val, dtype=jnp.float64)
    return jnp.where(jnp.isnan(s64), jnp.nan, jnp.zeros_like(s64))


@zero_forward_policy_surrogate.defjvp
def _zero_forward_policy_surrogate_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (s,) = primals
    (ds,) = tangents
    s64 = jnp.asarray(s, dtype=jnp.float64)
    primal_out = jnp.where(jnp.isnan(s64), jnp.nan, jnp.zeros_like(s64))
    nan_scale = jnp.where(jnp.isnan(s64), jnp.nan, jnp.ones_like(s64))
    return primal_out, nan_scale * jnp.asarray(ds, dtype=jnp.float64)


def active_set_ift_solve(
    mass_mat: Array,
    active_jac: Array,
    active_stiffness: Array,
    rhs: Array,
    a0: Array,
) -> Array:
    """Solve converged active-set Newton KKT system (Eqs. 13-16) with JVP+VJP Cholesky IFT.

    Solves ``(M + J_A^T diag(D_A) J_A) a* = M a0 + rhs`` via ``jax.lax.custom_linear_solve``
    reusing a single Cholesky factor for forward, JVP, and VJP (compatible with ``scan_jvp``
    and O4a taint checks).
    """
    require_float64(allow_float32=False)
    m64 = jnp.asarray(mass_mat, dtype=jnp.float64)
    j64 = jnp.asarray(active_jac, dtype=jnp.float64)
    d64 = jnp.asarray(active_stiffness, dtype=jnp.float64)
    r64 = jnp.asarray(rhs, dtype=jnp.float64)
    a064 = jnp.asarray(a0, dtype=jnp.float64)

    h_sol = m64 + (j64.T * d64[None, :]) @ j64
    h_sol = 0.5 * (h_sol + h_sol.T)
    b_tot = m64 @ a064 + r64
    cho = jax.scipy.linalg.cho_factor(h_sol, lower=True)

    def matvec(x: Array) -> Array:
        return h_sol @ x

    def solve(_mv: Any, v: Array) -> Array:
        return jax.scipy.linalg.cho_solve(cho, v)

    sol = jax.lax.custom_linear_solve(matvec, b_tot, solve=solve, symmetric=True)
    bad = (
        jnp.any(jnp.isnan(m64))
        | jnp.any(jnp.isnan(j64))
        | jnp.any(jnp.isnan(d64))
        | jnp.any(jnp.isnan(r64))
        | jnp.any(jnp.isnan(a064))
    )
    return jnp.where(bad, jnp.nan, sol)


__all__ = [
    "active_set_ift_solve",
    "median_clip_sample_grads",
    "rms_action_targets",
    "zero_forward_policy_surrogate",
]
