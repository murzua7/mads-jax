"""Forward- and reverse-mode-safe LU-reusing linear implicit adjoint (P0-12, HCTide)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._precision import require_float64

Array = Any


def solve_dense_lu_implicit(a_mat: Array, b_vec: Array) -> Array:
    """Solve A x = b in exact FP64 reusing one LU factorization for forward, JVP, and VJP.

    Uses ``jax.lax.custom_linear_solve`` (not bare ``@jax.custom_vjp``) so both
    forward-mode ``scan_jvp_jacobian`` and reverse-mode ``jax.grad`` remain exact
    and compatible with O4a taint checks.
    """
    require_float64(allow_float32=False)
    a64 = jnp.asarray(a_mat, dtype=jnp.float64)
    b64 = jnp.asarray(b_vec, dtype=jnp.float64)
    lu_factors = jax.scipy.linalg.lu_factor(a64)

    def matvec(x: Array) -> Array:
        return a64 @ x

    def solve(_mv: Any, rhs: Array) -> Array:
        return jax.scipy.linalg.lu_solve(lu_factors, rhs, trans=0)

    def transpose_solve(_mv: Any, rhs: Array) -> Array:
        return jax.scipy.linalg.lu_solve(lu_factors, rhs, trans=1)

    sol = jax.lax.custom_linear_solve(
        matvec,
        b64,
        solve=solve,
        transpose_solve=transpose_solve,
    )
    bad = jnp.any(jnp.isnan(a64)) | jnp.any(jnp.isnan(b64))
    return jnp.where(bad, jnp.nan, sol)


def check_work_dissipation_balance(
    work: float,
    dissipation: float,
    *,
    rtol: float = 1e-14,
    eps: float = 1e-30,
) -> float:
    """Host-CPU Tier-0 check verifying |W - D| / max(|W|, eps) <= rtol."""
    w = float(work)
    d = float(dissipation)
    if not (np.isfinite(w) and np.isfinite(d)):
        raise ValueError(f"Non-finite work/dissipation rejected: W={work!r}, D={dissipation!r}")
    rel = abs(w - d) / max(abs(w), float(eps))
    if rel > float(rtol):
        raise ValueError(
            f"Work-dissipation conservation violated: |W - D|/|W| = {rel:.3e} > {rtol:.3e} "
            f"(W={w:.6e}, D={d:.6e})"
        )
    return rel


__all__ = ["check_work_dissipation_balance", "solve_dense_lu_implicit"]
