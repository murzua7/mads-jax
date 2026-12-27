"""Division-free FP64 polytope DCBF with Higham certification (P0-10, PhysBarrier-WM).

Layer 1 simulated 4-bit antithetic dithering is intentionally omitted (7.58x VRAM,
21%-26% slower, 0.0 safety gain in Kyo et al. 2026 Table 17).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._precision import require_float64
from mads_jax.inference._fp64_helpers import check_finite_array
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian

Array = Any

MAX_POLYTOPE_FACETS: int = 16
U_MACH_FP64: float = 2.0**-53  # 1.1102230246251565e-16
EPS_MACH_FP64: float = 2.0**-52  # 2.220446049250313e-16
GAMMA_16_FP64: float = (16.0 * U_MACH_FP64) / (1.0 - 16.0 * U_MACH_FP64)  # 1.7763568394002505e-15
HIGHAM_MULT_FP64: float = 1.21 * GAMMA_16_FP64
HIGHAM_FLOOR_FP64: float = 1e-14

CERT_SAFE: int = 0
CERT_REPAIRED: int = 1
CERT_INFEASIBLE: int = 2


def precompute_polytope_steps(c_mat: Array) -> tuple[Array, Array]:
    """Precompute Lipschitz dual step eta_step and Cimmino weights tau_m outside kernel.

    Uses double-jnp.where guards so zero-padded rows carry finite reverse-mode jax.grad.
    """
    c64 = jnp.asarray(c_mat, dtype=jnp.float64)
    gram = c64 @ c64.T  # [M, M]
    pos_gram = jnp.maximum(gram, 0.0)
    row_pos_sum = jnp.sum(pos_gram, axis=-1)  # [M]
    row_sq_norm = jnp.sum(c64 * c64, axis=-1)  # [M]

    # Upper bound on spectral norm L_max <= max_i sum_j |G_ij| (Gershgorin)
    abs_row_sum = jnp.sum(jnp.abs(gram), axis=-1)
    l_max = jnp.max(abs_row_sum)
    l_pos = l_max > 1e-24
    safe_l = jnp.where(l_pos, l_max, 1.0)
    eta_step = jnp.where(l_pos, 0.95 / safe_l, 0.0)

    rp_pos = row_pos_sum > 1e-24
    safe_rp = jnp.where(rp_pos, row_pos_sum, 1.0)
    t1 = jnp.where(rp_pos, 1.80 / safe_rp, 0.0)

    rn_pos = row_sq_norm > 1e-24
    safe_rn = jnp.where(rn_pos, row_sq_norm, 1.0)
    t2 = jnp.where(rn_pos, 0.98 / safe_rn, 0.0)

    tau_vec = jnp.where(rp_pos & rn_pos, jnp.minimum(t1, t2), 0.0)
    bad = jnp.any(jnp.isnan(c64))
    return jnp.where(bad, jnp.nan, eta_step), jnp.where(bad, jnp.nan, tau_vec)


def solve_polytope_dcbf_kernel(
    u_cand: Array,
    c_mat: Array,
    r_vec: Array,
    u_min: Array,
    u_max: Array,
    eta_step: Array,
    tau_vec: Array,
) -> tuple[Array, Array]:
    """Branchless, zero-division 16-step Primal-KKT + 4-step Cimmino + Higham certified kernel.

    AST-checked to contain zero division operators (``/`` or ``//``).
    Enforces ``C u >= r`` inside box ``[u_min, u_max]``.
    """
    u_c = jnp.asarray(u_cand, dtype=jnp.float64)
    c64 = jnp.asarray(c_mat, dtype=jnp.float64)
    r64 = jnp.asarray(r_vec, dtype=jnp.float64)
    lo = jnp.asarray(u_min, dtype=jnp.float64)
    hi = jnp.asarray(u_max, dtype=jnp.float64)
    eta = jnp.asarray(eta_step, dtype=jnp.float64)
    tau = jnp.asarray(tau_vec, dtype=jnp.float64)

    def primal_kkt_step(lam: Array, _: None) -> tuple[Array, None]:
        u_k = jnp.clip(u_c + c64.T @ lam, lo, hi)
        lam_next = jnp.maximum(lam + eta * (r64 - c64 @ u_k), 0.0)
        return lam_next, None

    lam0 = jnp.zeros_like(r64)
    lam_fin, _ = jax.lax.scan(primal_kkt_step, lam0, None, length=16)
    u_p = jnp.clip(u_c + c64.T @ lam_fin, lo, hi)

    abs_c = jnp.abs(c64)
    tol_p = HIGHAM_MULT_FP64 * (abs_c @ jnp.abs(u_p) + jnp.abs(r64)) + HIGHAM_FLOOR_FP64
    safe_p = jnp.all((c64 @ u_p - r64) >= tol_p)

    def cimmino_step(u_cur: Array, _: None) -> tuple[Array, None]:
        tol_cur = HIGHAM_MULT_FP64 * (abs_c @ jnp.abs(u_cur) + jnp.abs(r64)) + HIGHAM_FLOOR_FP64
        viol = jnp.maximum(r64 - c64 @ u_cur + tol_cur, 0.0)
        u_next = jnp.clip(u_cur + (tau * viol) @ c64, lo, hi)
        return u_next, None

    u_rep, _ = jax.lax.scan(cimmino_step, u_p, None, length=4)
    tol_r = HIGHAM_MULT_FP64 * (abs_c @ jnp.abs(u_rep) + jnp.abs(r64)) + HIGHAM_FLOOR_FP64
    safe_r = jnp.all((c64 @ u_rep - r64) >= tol_r)

    # Division-free single-facet box-extremum fallback (Eq. 7): guarantees 0 single-facet FP
    worst_idx = jnp.argmax(r64 - c64 @ u_rep)
    u_box = jnp.where(c64[worst_idx] >= 0.0, hi, lo)
    tol_b = HIGHAM_MULT_FP64 * (abs_c @ jnp.abs(u_box) + jnp.abs(r64)) + HIGHAM_FLOOR_FP64
    safe_b = jnp.all((c64 @ u_box - r64) >= tol_b)

    u_chosen = jnp.where(safe_p, u_p, jnp.where(safe_r, u_rep, u_box))
    status = jnp.where(
        safe_p,
        jnp.asarray(CERT_SAFE, dtype=jnp.int32),
        jnp.where(
            safe_r | safe_b,
            jnp.asarray(CERT_REPAIRED, dtype=jnp.int32),
            jnp.asarray(CERT_INFEASIBLE, dtype=jnp.int32),
        ),
    )

    bad = (
        jnp.any(jnp.isnan(u_c))
        | jnp.any(jnp.isnan(c64))
        | jnp.any(jnp.isnan(r64))
        | jnp.any(jnp.isnan(lo))
        | jnp.any(jnp.isnan(hi))
        | jnp.isnan(eta)
        | jnp.any(jnp.isnan(tau))
    )
    u_out = jnp.where(bad, jnp.nan, u_chosen)
    status_out = jnp.where(bad, jnp.asarray(CERT_INFEASIBLE, dtype=jnp.int32), status)
    return u_out, status_out


@jax.jit
def _solve_polytope_dcbf_jitted(
    u_cand: Array,
    c_mat: Array,
    r_vec: Array,
    u_min: Array,
    u_max: Array,
) -> tuple[Array, Array]:
    eta, tau = precompute_polytope_steps(c_mat)
    return solve_polytope_dcbf_kernel(u_cand, c_mat, r_vec, u_min, u_max, eta, tau)


def solve_polytope_dcbf(
    u_cand: np.ndarray[Any, np.dtype[np.float64]],
    c_mat: np.ndarray[Any, np.dtype[np.float64]],
    r_vec: np.ndarray[Any, np.dtype[np.float64]],
    u_min: np.ndarray[Any, np.dtype[np.float64]],
    u_max: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], int]:
    """Host-validated FP64 polytope DCBF enforcing M <= 16, u_min <= u_max, and finiteness."""
    require_float64(allow_float32=False)
    uc = check_finite_array(u_cand, "u_cand").reshape((-1,))
    cm = check_finite_array(c_mat, "c_mat")
    rv = check_finite_array(r_vec, "r_vec").reshape((-1,))
    lo = check_finite_array(u_min, "u_min").reshape((-1,))
    hi = check_finite_array(u_max, "u_max").reshape((-1,))

    if cm.ndim != 2 or cm.shape[1] != uc.shape[0] or cm.shape[0] != rv.shape[0]:
        raise ValueError(f"Shape mismatch: u_cand={uc.shape}, c_mat={cm.shape}, r_vec={rv.shape}")
    if cm.shape[0] > MAX_POLYTOPE_FACETS:
        raise ValueError(
            f"Polytope facet count {cm.shape[0]} exceeds hard cap M <= {MAX_POLYTOPE_FACETS}."
        )
    if lo.shape != uc.shape or hi.shape != uc.shape or np.any(lo > hi):
        raise ValueError("Invalid box bounds: require matching shapes and u_min <= u_max.")

    u_out, status = _solve_polytope_dcbf_jitted(
        jnp.asarray(uc, dtype=jnp.float64),
        jnp.asarray(cm, dtype=jnp.float64),
        jnp.asarray(rv, dtype=jnp.float64),
        jnp.asarray(lo, dtype=jnp.float64),
        jnp.asarray(hi, dtype=jnp.float64),
    )
    return np.asarray(u_out, dtype=np.float64), int(status)


def assert_zero_offblock_jacobian(
    step_fn: Callable[[Array, Array], Array],
    x_state: Array,
    u_ctrl: Array,
    obj_slice: slice,
    *,
    atol: float = 0.0,
) -> float:
    """Verify structural causal partitioning ||d x_obj,t+1 / d u_t||_inf <= atol via scan_jvp."""
    require_float64(allow_float32=False)
    x64 = jnp.asarray(x_state, dtype=jnp.float64)
    u64 = jnp.asarray(u_ctrl, dtype=jnp.float64)
    jac = np.asarray(scan_jvp_jacobian(lambda u: step_fn(x64, u), u64), dtype=np.float64)
    if not np.all(np.isfinite(jac)):
        raise ValueError("Non-finite Jacobian detected in assert_zero_offblock_jacobian.")
    offblock = jac[obj_slice, :]
    max_abs = 0.0 if offblock.size == 0 else float(np.max(np.abs(offblock)))
    if max_abs > float(atol):
        raise AssertionError(
            f"Structural causality violation: ||d x_obj / d u||_inf = {max_abs:.3e} > {atol:.3e}"
        )
    return max_abs


__all__ = [
    "CERT_INFEASIBLE",
    "CERT_REPAIRED",
    "CERT_SAFE",
    "EPS_MACH_FP64",
    "GAMMA_16_FP64",
    "HIGHAM_FLOOR_FP64",
    "HIGHAM_MULT_FP64",
    "MAX_POLYTOPE_FACETS",
    "U_MACH_FP64",
    "assert_zero_offblock_jacobian",
    "precompute_polytope_steps",
    "solve_polytope_dcbf",
    "solve_polytope_dcbf_kernel",
]
