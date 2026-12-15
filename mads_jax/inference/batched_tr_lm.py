"""Device-resident batched Trust-Region Levenberg-Marquardt (TR-LM) and padded vmap auditing.

Solves an arbitrary queue of box-constrained nonlinear least-squares problems with optional
diagonal Gaussian priors and anchors on a fixed-width accelerator batch:

    min_{u in [-B, B]^D} 0.5 ||r(u; data_idx)||_2^2
                       + 0.5 sum_j prior_prec_j u_j^2
                       + 0.5 sum_j anchor_prec_j (u_j - prior_mean_j)^2

All linear algebra (Gauss-Newton normal equations, active-set box projection, clipped Nielsen
damping, Armijo acceptance, Cauchy backtracking, stopping checks, and best-iterate tracking)
runs inside small flat ``@jax.jit`` kernels rather than a monolithic ``lax.while_loop``, while
completed slots dynamically refill by piggybacking initial residual and Jacobian evaluations
onto active batches with zero extra refill launches.

Every entry point enforces float64 precision via ``require_float64`` unless the caller
explicitly opts into float32, and refuses non-finite initial inputs loudly.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from mads_jax._precision import require_float64

Array = Any
PyTree = Any

STATUS_ACTIVE: int = 0
STATUS_CONV_GRAD: int = 1
STATUS_CONV_STEP: int = 2
STATUS_CONV_FTOL: int = 3
STATUS_STALLED: int = 4
STATUS_MAX_STEPS: int = 5
STATUS_CONV_CLARKE_KINK: int = 6

_STATUS_NAMES: dict[int, str] = {
    STATUS_ACTIVE: "active",
    STATUS_CONV_GRAD: "converged_grad",
    STATUS_CONV_STEP: "converged_step",
    STATUS_CONV_FTOL: "converged_ftol",
    STATUS_STALLED: "stalled",
    STATUS_MAX_STEPS: "max_steps",
    STATUS_CONV_CLARKE_KINK: "converged_clarke_kink",
}


@dataclass(frozen=True)
class BatchedTRLMConfig:
    """Hyperparameters for flat device-resident batched Trust-Region Levenberg-Marquardt.

    Use when: fitting many independent nonlinear least-squares tasks (multi-start runs,
    cross-validation folds, or multi-unit panels) through one compiled batched residual and
    Jacobian interface without Python thread-pool scheduling overhead.
    """

    max_steps: int = 50
    max_trials: int = 12
    max_step: float = 0.45
    tau_init: float = 1e-3
    mu_floor: float = 1e-12
    mu_max: float = 1e12
    gtol: float = 1e-6
    xtol: float = 1e-9
    ftol: float = 1e-10
    ftol_grad_guard: float = 1e-3
    eta_accept: float = 1e-4
    armijo_c1: float = 1e-4
    patience: int = 3
    box_limit: float = 3.0
    scale_diag: bool = True
    nu_backoff: float = 1.5
    use_cauchy_fallback: bool = True
    max_cauchy_backtracks: int = 8
    use_lbfgs_polish: bool = True
    lbfgs_maxiter: int = 35
    use_full_hgn_lbfgs: bool = True
    use_clarke_kink_bundle: bool = True
    clarke_tol: float = 1e-4
    clarke_raw_grad_cap: float = 2e-2
    allow_float32: bool = False


@dataclass(frozen=True)
class BatchedTRLMTask:
    """One optimization task queued into ``run_batched_tr_lm_pool``."""

    task_id: int
    data_idx: int
    u_init: np.ndarray[Any, Any]
    prior_prec: np.ndarray[Any, Any] | float = 0.0
    prior_mean: np.ndarray[Any, Any] | None = None
    anchor_prec: np.ndarray[Any, Any] | None = None


@dataclass(frozen=True)
class BatchedTRLMResult:
    """Outcome of one completed task from ``run_batched_tr_lm_pool``."""

    best_u: np.ndarray[Any, Any]
    init_loss: float
    final_loss: float
    init_data_loss: float
    final_data_loss: float
    init_grad_inf_norm: float
    final_grad_inf_norm: float
    final_step_norm: float
    final_mu: float
    last_gain_ratio: float
    n_accepted: int
    n_rejected: int
    n_jac_evals: int
    n_res_evals: int
    converged: bool
    status: str
    wall_seconds: float
    final_jacobian: np.ndarray[Any, Any]
    final_residuals: np.ndarray[Any, Any]
    clarke_grad_inf_norm: float | None = None


@dataclass(frozen=True)
class ClarkeKinkProbeResult:
    """Outcome of a two-point Wolfe bundle probe across a piecewise-linear kink."""

    t_star: float
    g_bar: np.ndarray[Any, Any]
    clarke_grad_inf: float
    raw_grad_inf: float
    kink_flipped: bool
    clarke_certified: bool
    escape_direction: np.ndarray[Any, Any]


class _SlotState(NamedTuple):
    """Device-resident state for ``B`` concurrent TR-LM slots."""

    u: Array
    r: Array
    j_mat: Array
    pen: Array
    data_loss: Array
    grad_inf: Array
    mu: Array
    nu: Array
    step: Array
    small_streak: Array
    n_acc: Array
    n_rej: Array
    n_res: Array
    n_jac: Array
    last_step_norm: Array
    last_rho: Array
    status: Array
    best_u: Array
    best_pen: Array
    best_data: Array
    best_grad_inf: Array
    best_r: Array
    best_j: Array


class BatchedTRLMKernels(NamedTuple):
    """Flat compiled linear-algebra kernels for device-resident batched TR-LM."""

    init_from_rj: Callable[..., _SlotState]
    prepare_step: Callable[..., tuple[Array, Array, Array, Array, Array]]
    propose_trial: Callable[..., tuple[Array, Array, Array]]
    update_trial: Callable[..., tuple[Any, ...]]
    cauchy_init: Callable[..., tuple[Array, Array, Array]]
    cauchy_propose: Callable[..., tuple[Array, Array, Array]]
    cauchy_update: Callable[..., tuple[Any, ...]]
    finalize_step: Callable[..., _SlotState]
    splice_slots: Callable[..., _SlotState]


def _check_finite_np(arr: np.ndarray[Any, Any], name: str) -> np.ndarray[Any, Any]:
    out = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"Non-finite values in {name}.")
    return out


def _as_dim_vec(
    val: np.ndarray[Any, Any] | float | None,
    d_dim: int,
    *,
    default: float,
    name: str,
) -> np.ndarray[Any, Any]:
    if val is None:
        return np.full((d_dim,), default, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    vec = np.full((d_dim,), float(arr), dtype=np.float64) if arr.ndim == 0 else arr.reshape(d_dim)
    return _check_finite_np(vec, name)


def scan_jvp_jacobian(
    fn: Callable[..., Array],
    u: Array,
    *extra_args: Any,
    tangent_basis: Array | None = None,
    allow_float32: bool = False,
) -> Array:
    """Compute exact ``[M, K]`` Jacobian via sequential ``lax.scan`` over forward-mode JVPs.

    Use when: differentiating a vector-valued residual function inside an outer ``jax.vmap``
    when ``fn`` itself uses an inner ``jax.vmap`` (e.g. batched countries x origins). Scanning
    over tangent directions avoids triple-nested ``jax.vmap`` around ``jax.jvp``, which
    silently corrupts GPU Jacobians in JAX/XLA, while keeping exact float64 parity, finite
    reverse-mode ``jax.grad``, and loud ``NaN`` propagation on non-finite inputs or outputs.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    u_arr = jnp.asarray(u, dtype=dtype)
    if u_arr.ndim != 1 or int(u_arr.shape[0]) < 1:
        raise ValueError(f"u must be a non-empty 1D array, got shape {u_arr.shape}.")
    d_dim = int(u_arr.shape[0])

    if tangent_basis is None:
        basis_arr = jnp.eye(d_dim, dtype=dtype)
    else:
        basis_arr = jnp.asarray(tangent_basis, dtype=dtype)
        if basis_arr.ndim != 2 or int(basis_arr.shape[1]) != d_dim or int(basis_arr.shape[0]) < 1:
            raise ValueError(
                f"tangent_basis must have shape [n_dirs>=1, {d_dim}], got {basis_arr.shape}."
            )

    bad_in = jnp.any(~jnp.isfinite(u_arr)) | jnp.any(~jnp.isfinite(basis_arr))
    safe_u = jnp.where(jnp.isfinite(u_arr), u_arr, 0.0)
    safe_basis = jnp.where(jnp.isfinite(basis_arr), basis_arr, 0.0)

    def _eval_u(u_val: Array) -> Array:
        return jnp.asarray(fn(u_val, *extra_args), dtype=dtype).reshape(-1)

    def _scan_step(_carry: None, tangent: Array) -> tuple[None, tuple[Array, Array]]:
        primal, jvp_col = jax.jvp(_eval_u, (safe_u,), (tangent,))
        return None, (primal, jvp_col)

    _, (primals, jac_t) = lax.scan(_scan_step, None, safe_basis)
    bad_out = bad_in | jnp.any(~jnp.isfinite(primals)) | jnp.any(~jnp.isfinite(jac_t))
    return jnp.where(bad_out, jnp.nan, jac_t.T)


def classify_convergence_status(
    grad_inf: float,
    mu: float,
    *,
    ftol_met: bool,
    gtol: float = 1e-6,
    ftol_grad_cap: float = 1e-3,
    mu_stall: float = 1e10,
    polish_ran: bool = False,
    polish_stalled: bool = False,
    clarke_grad_inf: float | None = None,
    clarke_kink_verified: bool = False,
    clarke_tol: float = 1e-4,
    clarke_raw_grad_cap: float = 2e-2,
) -> tuple[str, bool]:
    """Classify optimizer exit status without marking a high-gradient plateau converged.

    Certifies ``converged_clarke_kink`` only when a two-sided Wolfe bundle probe confirms
    ``0 in conv{g_left, g_right}`` below ``clarke_tol`` with raw gradient under
    ``clarke_raw_grad_cap``, keeping the raw one-sided gradient norm unmodified.
    """
    if not np.isfinite(grad_inf) or not np.isfinite(mu):
        return "non_finite", False
    if grad_inf < gtol:
        return "converged_grad", True
    if ftol_met and grad_inf < ftol_grad_cap:
        return "converged_ftol", True
    if (
        clarke_kink_verified
        and clarke_grad_inf is not None
        and np.isfinite(clarke_grad_inf)
        and clarke_grad_inf < clarke_tol
        and grad_inf < clarke_raw_grad_cap
    ):
        return "converged_clarke_kink", True
    if polish_ran:
        if polish_stalled:
            return "stalled", False
        return "max_steps", False
    if mu >= mu_stall:
        return "stalled", False
    if ftol_met:
        return "stalled_plateau", False
    return "max_steps", False


def projected_lbfgs_direction(
    u: np.ndarray[Any, Any],
    g: np.ndarray[Any, Any],
    s_hist: Sequence[np.ndarray[Any, Any]],
    y_hist: Sequence[np.ndarray[Any, Any]],
    *,
    box_limit: float = 3.0,
    diag_h0: np.ndarray[Any, Any] | None = None,
    h_gn_0: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Compute a full-Gauss-Newton-preconditioned box-projected two-loop L-BFGS step direction.

    When ``h_gn_0`` (the full symmetric positive-definite Gauss-Newton matrix
    ``J^T J + diag(P)``) is supplied, applies ``(H_gn_free + 1e-6 * diag_free)^{-1}`` as the
    L-BFGS base preconditioner ``H_0`` with unit scale, delivering fast superlinear convergence
    on rotated ill-conditioned non-zero-residual least-squares problems while enforcing strict
    descent (``g_free^T d < 0``). Rejects non-finite inputs loudly.
    """
    u_a = _check_finite_np(np.asarray(u, dtype=np.float64).reshape(-1), "u")
    g_a = _check_finite_np(np.asarray(g, dtype=np.float64).reshape(-1), "g")
    if u_a.shape != g_a.shape:
        raise ValueError(f"u shape {u_a.shape} != g shape {g_a.shape}.")
    if len(s_hist) != len(y_hist):
        raise ValueError(f"s_hist length {len(s_hist)} != y_hist length {len(y_hist)}.")

    bl = float(box_limit)
    at_lo = (u_a <= -bl + 1e-9) & (g_a > 0.0)
    at_hi = (u_a >= bl - 1e-9) & (g_a < 0.0)
    free = ~(at_lo | at_hi)
    g_free = np.where(free, g_a, 0.0)
    gn = float(np.linalg.norm(g_free))
    if gn < 1e-15:
        return np.zeros_like(u_a)

    h_sub_full: np.ndarray[Any, Any] | None = None
    h0_inv_diag: np.ndarray[Any, Any] = np.ones_like(u_a)
    if h_gn_0 is not None:
        h_mat = _check_finite_np(np.asarray(h_gn_0, dtype=np.float64), "h_gn_0")
        if h_mat.shape != (u_a.size, u_a.size):
            raise ValueError(f"h_gn_0 must have shape {(u_a.size, u_a.size)}, got {h_mat.shape}.")
        h_sym = 0.5 * (h_mat + h_mat.T)
        diag_h = np.maximum(np.diag(h_sym), 1e-4)
        h0_inv_diag = 1.0 / diag_h
        h_sub_full = np.where(free[:, None] & free[None, :], h_sym, 0.0) + np.diag(
            np.where(free, 1e-6 * diag_h, 1.0)
        )
    elif diag_h0 is not None:
        h0_arr = _check_finite_np(np.asarray(diag_h0, dtype=np.float64).reshape(-1), "diag_h0")
        if h0_arr.shape != u_a.shape:
            raise ValueError(f"diag_h0 must have shape {u_a.shape}, got {h0_arr.shape}.")
        h0_inv_diag = 1.0 / np.maximum(h0_arr, 1e-4)

    def _apply_h0_inv(v: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        v_f = np.where(free, v, 0.0)
        if h_sub_full is not None:
            try:
                sol = np.linalg.solve(h_sub_full, v_f)
                if bool(np.all(np.isfinite(sol))):
                    return np.where(free, sol, 0.0)
            except np.linalg.LinAlgError:
                pass
        return np.where(free, h0_inv_diag * v_f, 0.0)

    q = g_free.copy()
    m = len(s_hist)
    s_clean: list[np.ndarray[Any, Any]] = []
    y_clean: list[np.ndarray[Any, Any]] = []
    for i in range(m):
        si = _check_finite_np(np.asarray(s_hist[i], dtype=np.float64).reshape(-1), f"s_hist[{i}]")
        yi = _check_finite_np(np.asarray(y_hist[i], dtype=np.float64).reshape(-1), f"y_hist[{i}]")
        if si.shape != u_a.shape or yi.shape != u_a.shape:
            raise ValueError(f"History entry {i} shape mismatch against u shape {u_a.shape}.")
        s_clean.append(si)
        y_clean.append(yi)

    alphas: list[float] = [0.0] * m
    rhos: list[float] = [0.0] * m
    for i in range(m - 1, -1, -1):
        si = np.where(free, s_clean[i], 0.0)
        yi = np.where(free, y_clean[i], 0.0)
        sy = float(np.dot(si, yi))
        sn = float(np.linalg.norm(si))
        yn = float(np.linalg.norm(yi))
        if sy > 1e-14 * sn * yn and sy > 1e-30:
            rho = 1.0 / sy
            rhos[i] = rho
            a_i = rho * float(np.dot(si, q))
            alphas[i] = a_i
            q = q - a_i * yi

    if h_sub_full is not None:
        r_vec = _apply_h0_inv(q)
    else:
        gamma = 1.0
        for i in range(m - 1, -1, -1):
            if rhos[i] > 0.0:
                si = np.where(free, s_clean[i], 0.0)
                yi = np.where(free, y_clean[i], 0.0)
                yhy = float(np.dot(yi, h0_inv_diag * yi))
                if yhy > 1e-30:
                    gamma = float(np.dot(si, yi)) / yhy
                    break
        r_vec = gamma * _apply_h0_inv(q)

    for i in range(m):
        if rhos[i] > 0.0:
            si = np.where(free, s_clean[i], 0.0)
            yi = np.where(free, y_clean[i], 0.0)
            beta = rhos[i] * float(np.dot(yi, r_vec))
            r_vec = r_vec + si * (alphas[i] - beta)

    d = np.where(free, -r_vec, 0.0)
    dn = float(np.linalg.norm(d))
    if (not bool(np.all(np.isfinite(d)))) or float(np.dot(g_free, d)) >= -1e-14 * gn * dn:
        d = -_apply_h0_inv(g_free)
    d_inf = float(np.max(np.abs(d)))
    if d_inf > 1.0:
        d = d / d_inf
    return d


def clarke_kink_bundle_probe(
    u: np.ndarray[Any, Any],
    g_left: np.ndarray[Any, Any],
    g_right: np.ndarray[Any, Any],
    loss_left: float,
    loss_right: float,
    *,
    box_limit: float = 3.0,
    h_gn_0: np.ndarray[Any, Any] | None = None,
    clarke_tol: float = 1e-4,
    clarke_raw_grad_cap: float = 2e-2,
    require_nondecrease: bool = True,
) -> ClarkeKinkProbeResult:
    """Evaluate a two-point Wolfe Clarke subdifferential bundle across a piecewise-linear kink.

    Finds the minimum-Euclidean-norm convex combination ``g_bar = (1 - t*) g_left + t* g_right``
    on the box-free active set. Either certifies Clarke stationarity
    (``0 in conv{g_left, g_right}``) or returns a preconditioned ridge-escape descent direction
    along the kink valley. Rejects non-finite inputs loudly.
    """
    u_a = _check_finite_np(np.asarray(u, dtype=np.float64).reshape(-1), "u")
    g0 = _check_finite_np(np.asarray(g_left, dtype=np.float64).reshape(-1), "g_left")
    g1 = _check_finite_np(np.asarray(g_right, dtype=np.float64).reshape(-1), "g_right")
    if g0.shape != u_a.shape or g1.shape != u_a.shape:
        raise ValueError("u, g_left, and g_right must have identical shapes.")
    if not (np.isfinite(loss_left) and np.isfinite(loss_right)):
        raise ValueError("Non-finite loss_left or loss_right in clarke_kink_bundle_probe.")

    bl = float(box_limit)
    at_lo = (u_a <= -bl + 1e-9) & (g0 > 0.0)
    at_hi = (u_a >= bl - 1e-9) & (g0 < 0.0)
    free = ~(at_lo | at_hi)
    g0_f = np.where(free, g0, 0.0)
    g1_f = np.where(free, g1, 0.0)
    raw_grad_inf = float(np.max(np.abs(g0_f))) if g0_f.size > 0 else 0.0

    dg_f = g0_f - g1_f
    dg_sq = float(np.dot(dg_f, dg_f))
    t_star = (
        float(np.clip(float(np.dot(dg_f, g0_f)) / dg_sq, 0.0, 1.0)) if dg_sq > 1e-30 else 0.0
    )
    g_bar = (1.0 - t_star) * g0_f + t_star * g1_f
    clarke_inf = float(np.max(np.abs(g_bar))) if g_bar.size > 0 else 0.0
    slope_flipped = 0.01 < t_star < 0.99
    kink_flipped = slope_flipped and ((loss_right >= loss_left) if require_nondecrease else True)
    clarke_certified = (
        kink_flipped
        and (clarke_inf < float(clarke_tol))
        and (raw_grad_inf < float(clarke_raw_grad_cap))
    )

    if kink_flipped and (not clarke_certified) and (clarke_inf < 0.85 * raw_grad_inf):
        escape_dir = projected_lbfgs_direction(
            u_a,
            g_bar,
            [],
            [],
            box_limit=bl,
            h_gn_0=h_gn_0,
        )
    else:
        escape_dir = np.zeros_like(u_a)

    return ClarkeKinkProbeResult(
        t_star=t_star,
        g_bar=g_bar,
        clarke_grad_inf=clarke_inf,
        raw_grad_inf=raw_grad_inf,
        kink_flipped=kink_flipped,
        clarke_certified=clarke_certified,
        escape_direction=escape_dir,
    )


def batched_tr_lm_linear_step(
    u: Array,
    g: Array,
    h_gn: Array,
    mu: Array | float,
    *,
    box_limit: float = 3.0,
    max_step: float = 0.45,
    scale_diag: bool = True,
    blend_iso: bool = False,
) -> tuple[Array, Array]:
    """One active-set box-projected damped Gauss-Newton step ``(u_cand, s_eff)`` in pure JAX.

    Excludes box-bound coordinates whose negative gradient points outside
    ``[-box_limit, +box_limit]`` using static-shape diagonal projection so the linear solve
    stays fixed-shape under ``jax.jit`` and ``jax.vmap``. Propagates ``jnp.nan`` loudly on any
    non-finite or negative-damping input while keeping reverse-mode ``jax.grad`` finite at
    zero, interior, boundary, and discarded ``jnp.where`` branches.
    """
    dtype = jnp.asarray(u).dtype
    u_a = jnp.asarray(u, dtype=dtype)
    g_a = jnp.asarray(g, dtype=dtype)
    h_a = jnp.asarray(h_gn, dtype=dtype)
    mu_a = jnp.asarray(mu, dtype=dtype)
    bl = float(box_limit)
    ms = float(max_step)

    bad = (
        jnp.any(~jnp.isfinite(u_a))
        | jnp.any(~jnp.isfinite(g_a))
        | jnp.any(~jnp.isfinite(h_a))
        | (~jnp.isfinite(mu_a))
        | (mu_a < 0.0)
    )
    d_dim = int(u_a.shape[0])
    eye = jnp.eye(d_dim, dtype=dtype)
    u_s = jnp.where(jnp.isfinite(u_a), u_a, 0.0)
    g_s = jnp.where(jnp.isfinite(g_a), g_a, 0.0)
    h_s = jnp.where(jnp.isfinite(h_a), 0.5 * (h_a + h_a.T), eye)
    mu_s = jnp.where(jnp.isfinite(mu_a) & (mu_a > 1e-12), mu_a, 1e-12)

    at_lo = (u_s <= -bl + 1e-12) & (g_s > 0.0)
    at_hi = (u_s >= bl - 1e-12) & (g_s < 0.0)
    free = ~(at_lo | at_hi)
    free_f = free.astype(dtype)

    raw_diag = jnp.maximum(jnp.diag(h_s), 1e-8)
    med_all = jnp.maximum(jnp.median(raw_diag), 1e-8)
    if scale_diag:
        diag_eff = jnp.maximum(raw_diag, 0.1 * med_all)
        damp_diag = mu_s * (0.8 * diag_eff + 0.2 * med_all) if blend_iso else mu_s * diag_eff
    else:
        damp_diag = mu_s * jnp.ones((d_dim,), dtype=dtype)

    lhs_full = h_s + jnp.diag(damp_diag)
    mask_2d = free[:, None] & free[None, :]
    lhs_eff = jnp.where(mask_2d, lhs_full, eye)
    rhs_eff = jnp.where(free, -g_s, 0.0)

    d_raw = jnp.linalg.solve(lhs_eff, rhs_eff) * free_f
    sq_norm = jnp.sum(d_raw * d_raw)
    safe_norm = jnp.sqrt(jnp.where(sq_norm > 1e-24, sq_norm, 1e-24))
    step_scale = jnp.where(safe_norm > ms, ms / safe_norm, 1.0)
    d_capped = d_raw * step_scale
    u_cand = jnp.clip(u_s + d_capped, -bl, bl)
    s_eff = u_cand - u_s

    u_out = jnp.where(bad, jnp.nan, u_cand)
    s_out = jnp.where(bad, jnp.nan, s_eff)
    return u_out, s_out


def _box_proj_grad_batch(u_b: Array, g_b: Array, box_limit: float) -> Array:
    at_lo = (u_b <= -box_limit + 1e-12) & (g_b > 0.0)
    at_hi = (u_b >= box_limit - 1e-12) & (g_b < 0.0)
    return jnp.where(at_lo | at_hi, 0.0, g_b)


def _penalized_loss_batch(
    r_b: Array,
    u_b: Array,
    lam_b: Array,
    mu_b: Array,
    anc_b: Array,
) -> tuple[Array, Array]:
    data_l = 0.5 * jnp.sum(r_b * r_b, axis=1)
    du = u_b - mu_b
    pen_l = (
        data_l + 0.5 * jnp.sum(lam_b * u_b * u_b, axis=1) + 0.5 * jnp.sum(anc_b * du * du, axis=1)
    )
    return data_l, pen_l


def build_batched_tr_lm_kernels(*, d_dim: int, cfg: BatchedTRLMConfig) -> BatchedTRLMKernels:
    """Compile flat device-resident linear-algebra kernels for ``d_dim``-dimensional TR-LM.

    Enforces float64 precision unless ``cfg.allow_float32`` is True.
    """
    require_float64(allow_float32=cfg.allow_float32)
    dtype = jnp.float32 if cfg.allow_float32 else jnp.float64
    bl = float(cfg.box_limit)
    ms = float(cfg.max_step)
    tau_init = float(cfg.tau_init)
    mu_floor = float(cfg.mu_floor)
    mu_max = float(cfg.mu_max)
    gtol = float(cfg.gtol)
    xtol = float(cfg.xtol)
    ftol = float(cfg.ftol)
    ftol_guard = float(cfg.ftol_grad_guard)
    eta_acc = float(cfg.eta_accept)
    armijo_c1 = float(cfg.armijo_c1)
    patience = int(cfg.patience)
    max_steps = int(cfg.max_steps)
    nu_backoff = float(cfg.nu_backoff)
    scale_diag = bool(cfg.scale_diag)
    eye_d = jnp.eye(d_dim, dtype=dtype)

    step_no_blend: Callable[[Array, Array, Array, Array], tuple[Array, Array]] = jax.vmap(
        lambda u_i, g_i, h_i, m_i: batched_tr_lm_linear_step(
            u_i, g_i, h_i, m_i, box_limit=bl, max_step=ms, scale_diag=scale_diag, blend_iso=False
        )
    )
    step_blend: Callable[[Array, Array, Array, Array], tuple[Array, Array]] = jax.vmap(
        lambda u_i, g_i, h_i, m_i: batched_tr_lm_linear_step(
            u_i, g_i, h_i, m_i, box_limit=bl, max_step=ms, scale_diag=scale_diag, blend_iso=True
        )
    )

    @jax.jit
    def init_from_rj(
        u0_b: Array,
        r0_b: Array,
        j0_b: Array,
        lam_b: Array,
        mu_anc_b: Array,
        anc_b: Array,
        active_b: Array,
    ) -> _SlotState:
        bsz = int(u0_b.shape[0])
        u_c = jnp.clip(jnp.asarray(u0_b, dtype=dtype), -bl, bl)
        data0, pen0 = _penalized_loss_batch(r0_b, u_c, lam_b, mu_anc_b, anc_b)
        g0 = jnp.einsum("bmd,bm->bd", j0_b, r0_b) + lam_b * u_c + anc_b * (u_c - mu_anc_b)
        ginf0 = jnp.max(jnp.abs(_box_proj_grad_batch(u_c, g0, bl)), axis=1)
        if scale_diag:
            mu0 = jnp.full((bsz,), max(tau_init, mu_floor), dtype=dtype)
        else:
            h_diag0 = jnp.sum(j0_b * j0_b, axis=1) + lam_b + anc_b
            max_d0 = jnp.maximum(jnp.max(h_diag0, axis=1), 1e-6)
            mu0 = jnp.maximum(tau_init * max_d0, mu_floor)
        st0 = jnp.where(
            ~active_b,
            jnp.int32(STATUS_MAX_STEPS),
            jnp.where(ginf0 < gtol, jnp.int32(STATUS_CONV_GRAD), jnp.int32(STATUS_ACTIVE)),
        )
        ones_i = jnp.where(active_b, jnp.int32(1), jnp.int32(0))
        zeros_i = jnp.zeros((bsz,), dtype=jnp.int32)
        zeros_f = jnp.zeros((bsz,), dtype=dtype)
        return _SlotState(
            u=u_c,
            r=r0_b,
            j_mat=j0_b,
            pen=pen0,
            data_loss=data0,
            grad_inf=ginf0,
            mu=mu0,
            nu=jnp.full((bsz,), nu_backoff, dtype=dtype),
            step=zeros_i,
            small_streak=zeros_i,
            n_acc=zeros_i,
            n_rej=zeros_i,
            n_res=ones_i,
            n_jac=ones_i,
            last_step_norm=zeros_f,
            last_rho=zeros_f,
            status=st0,
            best_u=u_c,
            best_pen=pen0,
            best_data=data0,
            best_grad_inf=ginf0,
            best_r=r0_b,
            best_j=j0_b,
        )

    @jax.jit
    def prepare_step(
        st: _SlotState, lam_b: Array, mu_anc_b: Array, anc_b: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        hit_max_pre = (st.status == STATUS_ACTIVE) & (st.step >= max_steps)
        active = (st.status == STATUS_ACTIVE) & (st.step < max_steps)
        tot_prec = lam_b + anc_b
        h_gn = (
            jnp.einsum("bmi,bmj->bij", st.j_mat, st.j_mat)
            + tot_prec[:, :, None] * eye_d[None, :, :]
        )
        g_b = jnp.einsum("bmd,bm->bd", st.j_mat, st.r) + lam_b * st.u + anc_b * (st.u - mu_anc_b)
        at_lo = (st.u <= -bl + 1e-12) & (g_b > 0.0)
        at_hi = (st.u >= bl - 1e-12) & (g_b < 0.0)
        no_free = jnp.all(at_lo | at_hi, axis=1)
        status_now = jnp.where(hit_max_pre, jnp.int32(STATUS_MAX_STEPS), st.status)
        status_now = jnp.where(active & no_free, jnp.int32(STATUS_CONV_GRAD), status_now)
        active = active & (~no_free)
        raw_diag = jnp.maximum(jnp.diagonal(h_gn, axis1=1, axis2=2), 1e-8)
        med_diag = jnp.maximum(jnp.median(raw_diag, axis=1), 1e-8)
        mu_act_floor = jnp.full_like(med_diag, tau_init) if scale_diag else (tau_init * med_diag)
        return h_gn, g_b, mu_act_floor, status_now, active

    @jax.jit
    def propose_trial(
        u_b: Array,
        g_b: Array,
        h_gn: Array,
        mu_cur: Array,
        need: Array,
        blend_iso_flag: Array,
    ) -> tuple[Array, Array, Array]:
        u_c0, s_c0 = step_no_blend(u_b, g_b, h_gn, mu_cur)
        u_c1, s_c1 = step_blend(u_b, g_b, h_gn, mu_cur)
        u_cand = jnp.where(blend_iso_flag, u_c1, u_c0)
        s_cand = jnp.where(blend_iso_flag, s_c1, s_c0)
        u_eval = jnp.where(need[:, None], u_cand, u_b)
        return u_eval, u_cand, s_cand

    @jax.jit
    def update_trial(
        st: _SlotState,
        u_eval: Array,
        u_cand: Array,
        s_cand: Array,
        r_cand: Array,
        h_gn: Array,
        g_b: Array,
        mu_act_floor: Array,
        lam_b: Array,
        mu_anc_b: Array,
        anc_b: Array,
        need: Array,
        u_acc: Array,
        r_acc: Array,
        pen_acc: Array,
        data_acc: Array,
        mu_cur: Array,
        nu_cur: Array,
        rho_acc: Array,
        snorm_acc: Array,
        acc_flag: Array,
        n_rej_add: Array,
        n_res_add: Array,
    ) -> tuple[Any, ...]:
        n_res_add = n_res_add + jnp.where(need, jnp.int32(1), jnp.int32(0))
        r_ok = jnp.all(jnp.isfinite(r_cand), axis=1) & jnp.all(jnp.isfinite(u_cand), axis=1)
        data_c, pen_c = _penalized_loss_batch(
            jnp.where(r_ok[:, None], r_cand, st.r), u_eval, lam_b, mu_anc_b, anc_b
        )
        hs_c = jnp.einsum("bij,bj->bi", h_gn, s_cand)
        g_dot_s = jnp.sum(g_b * s_cand, axis=1)
        pred_red = -g_dot_s - 0.5 * jnp.sum(s_cand * hs_c, axis=1)
        act_red = st.pen - pen_c
        pred_safe = jnp.where(pred_red > 1e-30, pred_red, 1e-30)
        rho = jnp.where(pred_red > 1e-30, act_red / pred_safe, jnp.where(act_red > 0.0, 1.0, -1.0))
        s_norm = jnp.sqrt(jnp.sum(s_cand * s_cand, axis=1))
        armijo_ok = act_red >= armijo_c1 * jnp.maximum(-g_dot_s, 0.0)
        ok_accept = (
            need
            & r_ok
            & (s_norm > 0.0)
            & (g_dot_s < 0.0)
            & (act_red > 0.0)
            & ((rho >= eta_acc) | armijo_ok)
        )
        rejected = need & (~ok_accept)
        rho_clip = jnp.clip(rho, 0.0, 2.0)
        nielsen_fac = jnp.maximum(1.0 / 3.0, 1.0 - (2.0 * rho_clip - 1.0) ** 3)
        mu_on_acc = jnp.maximum(mu_floor, mu_cur * nielsen_fac)
        mu_on_rej = jnp.minimum(mu_max, jnp.maximum(mu_cur * nu_cur, mu_act_floor))
        mu_next = jnp.where(ok_accept, mu_on_acc, jnp.where(rejected, mu_on_rej, mu_cur))
        u_acc = jnp.where(ok_accept[:, None], u_cand, u_acc)
        r_acc = jnp.where(ok_accept[:, None], r_cand, r_acc)
        pen_acc = jnp.where(ok_accept, pen_c, pen_acc)
        data_acc = jnp.where(ok_accept, data_c, data_acc)
        rho_acc = jnp.where(ok_accept, rho, rho_acc)
        snorm_acc = jnp.where(ok_accept, s_norm, snorm_acc)
        acc_flag = acc_flag | ok_accept
        n_rej_add = n_rej_add + jnp.where(rejected, jnp.int32(1), jnp.int32(0))
        need_next = need & (~ok_accept)
        return (
            need_next,
            u_acc,
            r_acc,
            pen_acc,
            data_acc,
            mu_next,
            nu_cur,
            rho_acc,
            snorm_acc,
            acc_flag,
            n_rej_add,
            n_res_add,
            jnp.any(need_next),
        )

    @jax.jit
    def cauchy_init(
        u_b: Array, g_b: Array, h_gn: Array, need_cauchy: Array
    ) -> tuple[Array, Array, Array]:
        g_proj = _box_proj_grad_batch(u_b, g_b, bl)
        gp_sq = jnp.sum(g_proj * g_proj, axis=1)
        hgp = jnp.einsum("bij,bj->bi", h_gn, g_proj)
        curv = jnp.sum(g_proj * hgp, axis=1)
        alpha0 = jnp.where(curv > 1e-18, gp_sq / jnp.where(curv > 1e-18, curv, 1.0), 1.0)
        gp_norm = jnp.sqrt(jnp.where(gp_sq > 1e-24, gp_sq, 1e-24))
        alpha0 = jnp.minimum(alpha0, ms / gp_norm)
        need_c = need_cauchy & (gp_sq > 1e-24)
        return g_proj, alpha0, need_c

    @jax.jit
    def cauchy_propose(
        u_b: Array, g_proj: Array, alpha_c: Array, need_c: Array
    ) -> tuple[Array, Array, Array]:
        u_c = jnp.clip(u_b - alpha_c[:, None] * g_proj, -bl, bl)
        s_c = u_c - u_b
        u_ev = jnp.where(need_c[:, None], u_c, u_b)
        return u_ev, u_c, s_c

    @jax.jit
    def cauchy_update(
        st: _SlotState,
        u_ev: Array,
        u_c: Array,
        s_c: Array,
        r_c: Array,
        g_b: Array,
        lam_b: Array,
        mu_anc_b: Array,
        anc_b: Array,
        alpha_c: Array,
        need_c: Array,
        u_acc: Array,
        r_acc: Array,
        pen_acc: Array,
        data_acc: Array,
        rho_acc: Array,
        snorm_acc: Array,
        acc_flag: Array,
        n_res_add: Array,
    ) -> tuple[Any, ...]:
        n_res_add = n_res_add + jnp.where(need_c, jnp.int32(1), jnp.int32(0))
        r_ok = jnp.all(jnp.isfinite(r_c), axis=1)
        d_c, p_c = _penalized_loss_batch(
            jnp.where(r_ok[:, None], r_c, st.r), u_ev, lam_b, mu_anc_b, anc_b
        )
        gs_c = jnp.sum(g_b * s_c, axis=1)
        armijo_ok = need_c & r_ok & (gs_c < 0.0) & (p_c <= st.pen + armijo_c1 * gs_c)
        u_acc = jnp.where(armijo_ok[:, None], u_c, u_acc)
        r_acc = jnp.where(armijo_ok[:, None], r_c, r_acc)
        pen_acc = jnp.where(armijo_ok, p_c, pen_acc)
        data_acc = jnp.where(armijo_ok, d_c, data_acc)
        rho_acc = jnp.where(armijo_ok, 0.25, rho_acc)
        snorm_acc = jnp.where(armijo_ok, jnp.sqrt(jnp.sum(s_c * s_c, axis=1)), snorm_acc)
        acc_flag = acc_flag | armijo_ok
        need_next = need_c & (~armijo_ok)
        return (
            need_next,
            alpha_c * 0.25,
            u_acc,
            r_acc,
            pen_acc,
            data_acc,
            rho_acc,
            snorm_acc,
            acc_flag,
            n_res_add,
            jnp.any(need_next),
        )

    @jax.jit
    def finalize_step(
        st: _SlotState,
        status_now: Array,
        active: Array,
        u_acc: Array,
        r_acc: Array,
        j_new_all: Array,
        pen_acc: Array,
        data_acc: Array,
        mu_next: Array,
        nu_next: Array,
        rho_acc: Array,
        snorm_acc: Array,
        acc_flag: Array,
        n_rej_add: Array,
        n_res_add: Array,
        lam_b: Array,
        mu_anc_b: Array,
        anc_b: Array,
    ) -> _SlotState:
        j_next = jnp.where(acc_flag[:, None, None], j_new_all, st.j_mat)
        g_next = (
            jnp.einsum("bmd,bm->bd", j_next, r_acc) + lam_b * u_acc + anc_b * (u_acc - mu_anc_b)
        )
        ginf_next = jnp.max(jnp.abs(_box_proj_grad_batch(u_acc, g_next, bl)), axis=1)

        rel_drop = (st.pen - pen_acc) / jnp.maximum(jnp.abs(st.pen), 1.0)
        u_norm = jnp.sqrt(jnp.sum(u_acc * u_acc, axis=1))
        step_tiny = acc_flag & (snorm_acc < xtol * (u_norm + xtol)) & (ginf_next <= ftol_guard)
        small_now = acc_flag & (rel_drop < ftol) & (ginf_next <= ftol_guard)
        streak_next = jnp.where(
            acc_flag,
            jnp.where(small_now, st.small_streak + jnp.int32(1), jnp.int32(0)),
            st.small_streak,
        )
        step_next = st.step + jnp.where(active, jnp.int32(1), jnp.int32(0))
        stalled_raw = active & (~acc_flag)
        stalled_grad_ok = stalled_raw & (st.grad_inf < gtol)
        stalled_ftol_ok = stalled_raw & (~stalled_grad_ok) & (st.grad_inf <= ftol_guard)
        stalled_now = stalled_raw & (~stalled_grad_ok) & (~stalled_ftol_ok)
        conv_grad_now = (acc_flag & (ginf_next < gtol)) | stalled_grad_ok
        conv_ftol_now = (acc_flag & (streak_next >= patience)) | stalled_ftol_ok
        hit_max_now = active & acc_flag & (step_next >= max_steps)

        status_next = jnp.where(
            stalled_now,
            jnp.int32(STATUS_STALLED),
            jnp.where(
                conv_grad_now,
                jnp.int32(STATUS_CONV_GRAD),
                jnp.where(
                    step_tiny,
                    jnp.int32(STATUS_CONV_STEP),
                    jnp.where(
                        conv_ftol_now,
                        jnp.int32(STATUS_CONV_FTOL),
                        jnp.where(hit_max_now, jnp.int32(STATUS_MAX_STEPS), status_now),
                    ),
                ),
            ),
        )
        improved_best = acc_flag & (pen_acc < st.best_pen)
        return _SlotState(
            u=u_acc,
            r=r_acc,
            j_mat=j_next,
            pen=pen_acc,
            data_loss=data_acc,
            grad_inf=ginf_next,
            mu=mu_next,
            nu=nu_next,
            step=step_next,
            small_streak=streak_next,
            n_acc=st.n_acc + jnp.where(acc_flag, jnp.int32(1), jnp.int32(0)),
            n_rej=st.n_rej + n_rej_add,
            n_res=st.n_res + n_res_add,
            n_jac=st.n_jac + jnp.where(acc_flag, jnp.int32(1), jnp.int32(0)),
            last_step_norm=snorm_acc,
            last_rho=rho_acc,
            status=status_next,
            best_u=jnp.where(improved_best[:, None], u_acc, st.best_u),
            best_pen=jnp.where(improved_best, pen_acc, st.best_pen),
            best_data=jnp.where(improved_best, data_acc, st.best_data),
            best_grad_inf=jnp.where(improved_best, ginf_next, st.best_grad_inf),
            best_r=jnp.where(improved_best[:, None], r_acc, st.best_r),
            best_j=jnp.where(improved_best[:, None, None], j_next, st.best_j),
        )

    @jax.jit
    def splice_slots(old_st: _SlotState, new_st: _SlotState, mask_b: Array) -> _SlotState:
        def _sel(o: Array, n: Array) -> Array:
            m = mask_b
            while m.ndim < o.ndim:
                m = m[..., None]
            return jnp.where(m, n, o)

        return _SlotState(
            *[_sel(getattr(old_st, f), getattr(new_st, f)) for f in _SlotState._fields]
        )

    return BatchedTRLMKernels(
        init_from_rj=init_from_rj,
        prepare_step=prepare_step,
        propose_trial=propose_trial,
        update_trial=update_trial,
        cauchy_init=cauchy_init,
        cauchy_propose=cauchy_propose,
        cauchy_update=cauchy_update,
        finalize_step=finalize_step,
        splice_slots=splice_slots,
    )


def run_batched_tr_lm_pool(
    eval_res_batch: Callable[[Array, Array], Array],
    eval_jac_batch: Callable[[Array, Array], Array],
    tasks: Sequence[BatchedTRLMTask],
    *,
    pool_width: int,
    d_dim: int,
    cfg: BatchedTRLMConfig | None = None,
    kernels: BatchedTRLMKernels | None = None,
) -> tuple[dict[int, BatchedTRLMResult], dict[str, Any]]:
    """Run an arbitrary queue of TR-LM tasks device-resident with zero-overhead slot refill.

    ``eval_res_batch(u_batch, data_idx_batch)`` takes ``(W, D)`` and ``(W,)`` JAX arrays and
    returns ``(W, M)`` residuals; ``eval_jac_batch`` returns ``(W, M, D)`` Jacobians.
    Completed slots harvest in a single batched host transfer and immediately refill by
    piggybacking initial residual and Jacobian calls onto active steps.
    """
    eff_cfg = BatchedTRLMConfig() if cfg is None else cfg
    require_float64(allow_float32=eff_cfg.allow_float32)
    t0 = time.perf_counter()
    n_tasks = len(tasks)
    w = int(pool_width)
    if w < 1:
        raise ValueError(f"pool_width must be >= 1, got {pool_width!r}.")
    if d_dim < 1:
        raise ValueError(f"d_dim must be >= 1, got {d_dim!r}.")
    if n_tasks == 0:
        return {}, {
            "solver_mode": "batched_tr_lm",
            "pool_width": w,
            "n_tasks_completed": 0,
            "n_res_batches": 0,
            "n_jac_batches": 0,
            "total_res_slot_evals": 0,
            "total_jac_slot_evals": 0,
            "res_slot_duty_cycle": 1.0,
            "jac_slot_duty_cycle": 1.0,
            "n_polished": 0,
            "n_clarke_kink_certified": 0,
            "polish_wall_s": 0.0,
            "wall_s": 0.0,
        }

    seen_ids: set[int] = set()
    for tk in tasks:
        tid = int(tk.task_id)
        if tid in seen_ids:
            raise ValueError(f"Duplicate task_id={tid} in tasks.")
        seen_ids.add(tid)
        _check_finite_np(np.asarray(tk.u_init, dtype=np.float64).reshape(d_dim), f"task[{tid}].u")
        _as_dim_vec(tk.prior_prec, d_dim, default=0.0, name=f"task[{tid}].prior_prec")
        _as_dim_vec(tk.prior_mean, d_dim, default=0.0, name=f"task[{tid}].prior_mean")
        _as_dim_vec(tk.anchor_prec, d_dim, default=0.0, name=f"task[{tid}].anchor_prec")

    kern = kernels if kernels is not None else build_batched_tr_lm_kernels(d_dim=d_dim, cfg=eff_cfg)
    max_trials = int(eff_cfg.max_trials)
    use_cauchy = bool(eff_cfg.use_cauchy_fallback)
    max_cauchy = int(eff_cfg.max_cauchy_backtracks)
    np_dtype = np.float32 if eff_cfg.allow_float32 else np.float64

    queue_pos = 0
    slot_tasks: list[BatchedTRLMTask | None] = [None] * w
    slot_pending_init = np.zeros((w,), dtype=bool)
    slot_init_pen = np.zeros((w,), dtype=np.float64)
    slot_init_data = np.zeros((w,), dtype=np.float64)
    slot_init_ginf = np.zeros((w,), dtype=np.float64)
    slot_t0 = np.zeros((w,), dtype=np.float64)

    u_init_a = np.zeros((w, d_dim), dtype=np_dtype)
    idx_a = np.zeros((w,), dtype=np.int32)
    lam_a = np.zeros((w, d_dim), dtype=np_dtype)
    mu_a = np.zeros((w, d_dim), dtype=np_dtype)
    anc_a = np.zeros((w, d_dim), dtype=np_dtype)
    act_a = np.zeros((w,), dtype=bool)

    for si in range(min(w, n_tasks)):
        tk = tasks[queue_pos]
        slot_tasks[si] = tk
        slot_t0[si] = time.perf_counter()
        u_init_a[si] = np.asarray(tk.u_init, dtype=np_dtype).reshape(d_dim)
        idx_a[si] = int(tk.data_idx)
        lam_a[si] = _as_dim_vec(tk.prior_prec, d_dim, default=0.0, name="prior_prec").astype(
            np_dtype
        )
        mu_a[si] = _as_dim_vec(tk.prior_mean, d_dim, default=0.0, name="prior_mean").astype(
            np_dtype
        )
        anc_a[si] = _as_dim_vec(tk.anchor_prec, d_dim, default=0.0, name="anchor_prec").astype(
            np_dtype
        )
        act_a[si] = True
        queue_pos += 1

    u0_j = jnp.asarray(u_init_a)
    idx_j = jnp.asarray(idx_a)
    lam_j = jnp.asarray(lam_a)
    mu_j = jnp.asarray(mu_a)
    anc_j = jnp.asarray(anc_a)

    r0_j = eval_res_batch(u0_j, idx_j)
    j0_j = eval_jac_batch(u0_j, idx_j)
    st_dev = kern.init_from_rj(u0_j, r0_j, j0_j, lam_j, mu_j, anc_j, jnp.asarray(act_a))
    init_p_h, init_d_h, init_g_h = jax.device_get((st_dev.pen, st_dev.data_loss, st_dev.grad_inf))
    slot_init_pen[:] = np.asarray(init_p_h, dtype=np.float64)
    slot_init_data[:] = np.asarray(init_d_h, dtype=np.float64)
    slot_init_ginf[:] = np.asarray(init_g_h, dtype=np.float64)

    results: dict[int, BatchedTRLMResult] = {}
    task_by_id: dict[int, BatchedTRLMTask] = {int(tk.task_id): tk for tk in tasks}
    total_res_batches = 1
    total_jac_batches = 1
    total_res_slot_evals = int(np.sum(act_a))
    total_jac_slot_evals = int(np.sum(act_a))

    def _harvest_indices(done_indices: list[int]) -> None:
        if not done_indices:
            return
        idx_sel = jnp.asarray(done_indices, dtype=jnp.int32)
        (
            b_u,
            b_pen,
            b_data,
            b_ginf,
            b_r,
            b_j,
            b_st,
            b_sn,
            b_mu,
            b_rho,
            b_acc,
            b_rej,
            b_njac,
            b_nres,
        ) = jax.device_get(
            (
                st_dev.best_u[idx_sel],
                st_dev.best_pen[idx_sel],
                st_dev.best_data[idx_sel],
                st_dev.best_grad_inf[idx_sel],
                st_dev.best_r[idx_sel],
                st_dev.best_j[idx_sel],
                st_dev.status[idx_sel],
                st_dev.last_step_norm[idx_sel],
                st_dev.mu[idx_sel],
                st_dev.last_rho[idx_sel],
                st_dev.n_acc[idx_sel],
                st_dev.n_rej[idx_sel],
                st_dev.n_jac[idx_sel],
                st_dev.n_res[idx_sel],
            )
        )
        b_u_a = np.asarray(b_u, dtype=np.float64)
        b_pen_a = np.asarray(b_pen, dtype=np.float64)
        b_data_a = np.asarray(b_data, dtype=np.float64)
        b_ginf_a = np.asarray(b_ginf, dtype=np.float64)
        b_r_a = np.asarray(b_r, dtype=np.float64)
        b_j_a = np.asarray(b_j, dtype=np.float64)
        b_st_a = np.asarray(b_st, dtype=np.int32)
        b_sn_a = np.asarray(b_sn, dtype=np.float64)
        b_mu_a = np.asarray(b_mu, dtype=np.float64)
        b_rho_a = np.asarray(b_rho, dtype=np.float64)
        b_acc_a = np.asarray(b_acc, dtype=np.int32)
        b_rej_a = np.asarray(b_rej, dtype=np.int32)
        b_njac_a = np.asarray(b_njac, dtype=np.int32)
        b_nres_a = np.asarray(b_nres, dtype=np.int32)
        for pos, si in enumerate(done_indices):
            tk_done = slot_tasks[si]
            assert tk_done is not None
            st_code = int(b_st_a[pos])
            results[int(tk_done.task_id)] = BatchedTRLMResult(
                best_u=b_u_a[pos].copy(),
                init_loss=float(slot_init_pen[si]),
                final_loss=float(b_pen_a[pos]),
                init_data_loss=float(slot_init_data[si]),
                final_data_loss=float(b_data_a[pos]),
                init_grad_inf_norm=float(slot_init_ginf[si]),
                final_grad_inf_norm=float(b_ginf_a[pos]),
                final_step_norm=float(b_sn_a[pos]),
                final_mu=float(b_mu_a[pos]),
                last_gain_ratio=float(b_rho_a[pos]),
                n_accepted=int(b_acc_a[pos]),
                n_rejected=int(b_rej_a[pos]),
                n_jac_evals=int(b_njac_a[pos]),
                n_res_evals=int(b_nres_a[pos]),
                converged=st_code in (STATUS_CONV_GRAD, STATUS_CONV_STEP, STATUS_CONV_FTOL),
                status=_STATUS_NAMES.get(st_code, "max_steps"),
                wall_seconds=float(time.perf_counter() - slot_t0[si]),
                final_jacobian=b_j_a[pos].copy(),
                final_residuals=b_r_a[pos].copy(),
            )
            slot_tasks[si] = None
            slot_pending_init[si] = False

    while len(results) < n_tasks:
        status_host = np.asarray(jax.device_get(st_dev.status), dtype=np.int32)
        done_now = [
            si
            for si in range(w)
            if slot_tasks[si] is not None
            and (not slot_pending_init[si])
            and int(status_host[si]) != STATUS_ACTIVE
        ]
        if done_now:
            _harvest_indices(done_now)
            if len(results) >= n_tasks:
                break

        free_slots = [si for si in range(w) if slot_tasks[si] is None]
        assigned_any = False
        if queue_pos < n_tasks and free_slots:
            for si in free_slots:
                if queue_pos >= n_tasks:
                    break
                tk_q = tasks[queue_pos]
                slot_tasks[si] = tk_q
                slot_pending_init[si] = True
                slot_t0[si] = time.perf_counter()
                u_init_a[si] = np.asarray(tk_q.u_init, dtype=np_dtype).reshape(d_dim)
                idx_a[si] = int(tk_q.data_idx)
                lam_a[si] = _as_dim_vec(
                    tk_q.prior_prec, d_dim, default=0.0, name="prior_prec"
                ).astype(np_dtype)
                mu_a[si] = _as_dim_vec(
                    tk_q.prior_mean, d_dim, default=0.0, name="prior_mean"
                ).astype(np_dtype)
                anc_a[si] = _as_dim_vec(
                    tk_q.anchor_prec, d_dim, default=0.0, name="anchor_prec"
                ).astype(np_dtype)
                queue_pos += 1
                assigned_any = True
            if assigned_any:
                idx_j = jnp.asarray(idx_a)
                lam_j = jnp.asarray(lam_a)
                mu_j = jnp.asarray(mu_a)
                anc_j = jnp.asarray(anc_a)

        pending_slots = [si for si in range(w) if slot_pending_init[si]]
        has_pending = len(pending_slots) > 0
        pending_j = jnp.asarray(slot_pending_init) if has_pending else None
        u_init_j = jnp.asarray(u_init_a) if has_pending else None

        h_gn, g_b, mu_act_floor, status_now, active = kern.prepare_step(st_dev, lam_j, mu_j, anc_j)
        if has_pending:
            assert pending_j is not None
            active = active & (~pending_j)
        if not bool(jax.device_get(jnp.any(active))):
            st_dev = st_dev._replace(status=status_now)
            if has_pending:
                assert pending_j is not None and u_init_j is not None
                r0_nj = eval_res_batch(u_init_j, idx_j)
                j0_nj = eval_jac_batch(u_init_j, idx_j)
                st_new = kern.init_from_rj(u_init_j, r0_nj, j0_nj, lam_j, mu_j, anc_j, pending_j)
                p_new, d_new, g_new = jax.device_get(
                    (st_new.pen, st_new.data_loss, st_new.grad_inf)
                )
                for si in pending_slots:
                    slot_init_pen[si] = float(p_new[si])
                    slot_init_data[si] = float(d_new[si])
                    slot_init_ginf[si] = float(g_new[si])
                    slot_pending_init[si] = False
                st_dev = kern.splice_slots(st_dev, st_new, pending_j)
                total_res_batches += 1
                total_jac_batches += 1
                total_res_slot_evals += len(pending_slots)
                total_jac_slot_evals += len(pending_slots)
            continue

        need = active
        u_acc = st_dev.u
        r_acc = st_dev.r
        pen_acc = st_dev.pen
        data_acc = st_dev.data_loss
        mu_cur = st_dev.mu
        nu_cur = st_dev.nu
        rho_acc = st_dev.last_rho
        snorm_acc = st_dev.last_step_norm
        acc_flag = jnp.zeros((w,), dtype=jnp.bool_)
        n_rej_add = jnp.zeros((w,), dtype=jnp.int32)
        n_res_add = jnp.zeros((w,), dtype=jnp.int32)
        r0_piggyback: Array | None = None

        for t_idx in range(max_trials):
            u_eval, u_cand, s_cand = kern.propose_trial(
                st_dev.u, g_b, h_gn, mu_cur, need, jnp.asarray(t_idx > 0)
            )
            if t_idx == 0 and has_pending:
                assert pending_j is not None and u_init_j is not None
                u_eval = jnp.where(pending_j[:, None], u_init_j, u_eval)
            r_cand = eval_res_batch(u_eval, idx_j)
            total_res_batches += 1
            if t_idx == 0 and has_pending:
                r0_piggyback = r_cand
            (
                need,
                u_acc,
                r_acc,
                pen_acc,
                data_acc,
                mu_cur,
                nu_cur,
                rho_acc,
                snorm_acc,
                acc_flag,
                n_rej_add,
                n_res_add,
                any_more_j,
            ) = kern.update_trial(
                st_dev,
                u_eval,
                u_cand,
                s_cand,
                r_cand,
                h_gn,
                g_b,
                mu_act_floor,
                lam_j,
                mu_j,
                anc_j,
                need,
                u_acc,
                r_acc,
                pen_acc,
                data_acc,
                mu_cur,
                nu_cur,
                rho_acc,
                snorm_acc,
                acc_flag,
                n_rej_add,
                n_res_add,
            )
            if not bool(jax.device_get(any_more_j)):
                break

        if use_cauchy and max_cauchy > 0 and bool(jax.device_get(jnp.any(need))):
            g_proj, alpha_c, need_c = kern.cauchy_init(st_dev.u, g_b, h_gn, need)
            if bool(jax.device_get(jnp.any(need_c))):
                for _bt in range(max_cauchy):
                    u_ev, u_c, s_c = kern.cauchy_propose(st_dev.u, g_proj, alpha_c, need_c)
                    r_c = eval_res_batch(u_ev, idx_j)
                    total_res_batches += 1
                    (
                        need_c,
                        alpha_c,
                        u_acc,
                        r_acc,
                        pen_acc,
                        data_acc,
                        rho_acc,
                        snorm_acc,
                        acc_flag,
                        n_res_add,
                        any_c_j,
                    ) = kern.cauchy_update(
                        st_dev,
                        u_ev,
                        u_c,
                        s_c,
                        r_c,
                        g_b,
                        lam_j,
                        mu_j,
                        anc_j,
                        alpha_c,
                        need_c,
                        u_acc,
                        r_acc,
                        pen_acc,
                        data_acc,
                        rho_acc,
                        snorm_acc,
                        acc_flag,
                        n_res_add,
                    )
                    if not bool(jax.device_get(any_c_j)):
                        break

        n_acc_step, n_res_step = jax.device_get((jnp.sum(acc_flag), jnp.sum(n_res_add)))
        n_acc_i = int(n_acc_step)
        total_res_slot_evals += int(n_res_step) + (len(pending_slots) if has_pending else 0)
        if n_acc_i > 0 or has_pending:
            u_for_jac = (
                jnp.where(pending_j[:, None], u_init_j, u_acc)
                if (has_pending and pending_j is not None and u_init_j is not None)
                else u_acc
            )
            j_new_all = eval_jac_batch(u_for_jac, idx_j)
            total_jac_batches += 1
            total_jac_slot_evals += n_acc_i + (len(pending_slots) if has_pending else 0)
        else:
            j_new_all = st_dev.j_mat

        st_dev = kern.finalize_step(
            st_dev,
            status_now,
            active,
            u_acc,
            r_acc,
            j_new_all,
            pen_acc,
            data_acc,
            mu_cur,
            nu_cur,
            rho_acc,
            snorm_acc,
            acc_flag,
            n_rej_add,
            n_res_add,
            lam_j,
            mu_j,
            anc_j,
        )
        if has_pending:
            assert pending_j is not None and u_init_j is not None and r0_piggyback is not None
            st_new = kern.init_from_rj(
                u_init_j, r0_piggyback, j_new_all, lam_j, mu_j, anc_j, pending_j
            )
            p_new, d_new, g_new = jax.device_get((st_new.pen, st_new.data_loss, st_new.grad_inf))
            for si in pending_slots:
                slot_init_pen[si] = float(p_new[si])
                slot_init_data[si] = float(d_new[si])
                slot_init_ginf[si] = float(g_new[si])
                slot_pending_init[si] = False
            st_dev = kern.splice_slots(st_dev, st_new, pending_j)

    # Phase 2: zero-extra-compile fixed-width full-H_gn projected L-BFGS + Clarke-kink bundle
    n_polished = 0
    n_clarke_certified = 0
    polish_wall_s = 0.0
    if eff_cfg.use_lbfgs_polish and int(eff_cfg.max_steps) > 0 and int(eff_cfg.lbfgs_maxiter) > 0:
        stalled_tids = [tid for tid, res_i in results.items() if not res_i.converged]
        if stalled_tids:
            t_pol0 = time.perf_counter()
            bl = float(eff_cfg.box_limit)
            gtol = float(eff_cfg.gtol)
            ftol = float(eff_cfg.ftol)
            ftol_guard = float(eff_cfg.ftol_grad_guard)
            use_full_hgn = bool(eff_cfg.use_full_hgn_lbfgs)
            use_clarke = bool(eff_cfg.use_clarke_kink_bundle)
            clarke_tol = float(eff_cfg.clarke_tol)
            clarke_cap = float(eff_cfg.clarke_raw_grad_cap)
            eye_d_np = np.eye(d_dim, dtype=np.float64)
            alpha_grid = (
                1.0,
                0.5,
                0.25,
                0.125,
                0.0625,
                0.03125,
                0.015625,
                0.00390625,
                0.0009765625,
                0.000244140625,
                6.103515625e-5,
                1.52587890625e-5,
                1e-6,
                1e-8,
            )

            for chunk_start in range(0, len(stalled_tids), w):
                chunk_tids = stalled_tids[chunk_start : chunk_start + w]
                real_n = len(chunk_tids)
                pad_tids = list(chunk_tids) + [chunk_tids[-1]] * (w - real_n)

                u_p = np.zeros((w, d_dim), dtype=np.float64)
                idx_p = np.zeros((w,), dtype=np.int32)
                lam_p = np.zeros((w, d_dim), dtype=np.float64)
                mu_p = np.zeros((w, d_dim), dtype=np.float64)
                anc_p = np.zeros((w, d_dim), dtype=np.float64)
                r_p = np.stack([results[tid].final_residuals for tid in pad_tids], axis=0).astype(
                    np.float64
                )
                j_p = np.stack([results[tid].final_jacobian for tid in pad_tids], axis=0).astype(
                    np.float64
                )
                ploss_p = np.zeros((w,), dtype=np.float64)
                dloss_p = np.zeros((w,), dtype=np.float64)
                for si, tid in enumerate(pad_tids):
                    tk = task_by_id[tid]
                    r_prev = results[tid]
                    u_p[si] = r_prev.best_u
                    idx_p[si] = int(tk.data_idx)
                    lam_p[si] = _as_dim_vec(tk.prior_prec, d_dim, default=0.0, name="prior_prec")
                    mu_p[si] = _as_dim_vec(tk.prior_mean, d_dim, default=0.0, name="prior_mean")
                    anc_p[si] = _as_dim_vec(tk.anchor_prec, d_dim, default=0.0, name="anchor_prec")
                    ploss_p[si] = r_prev.final_loss
                    dloss_p[si] = r_prev.final_data_loss

                idx_pj = jnp.asarray(idx_p, dtype=jnp.int32)
                tot_prec_p = lam_p + anc_p
                g_p = (
                    np.einsum("bmi,bm->bi", j_p, r_p)
                    + lam_p * u_p
                    + anc_p * (u_p - mu_p)
                )
                h_gn_p = np.einsum("bmi,bmj->bij", j_p, j_p) + np.einsum(
                    "bi,ij->bij", tot_prec_p, eye_d_np
                )

                active_p = np.zeros((w,), dtype=bool)
                active_p[:real_n] = True
                s_hists: list[list[np.ndarray[Any, Any]]] = [[] for _ in range(w)]
                y_hists: list[list[np.ndarray[Any, Any]]] = [[] for _ in range(w)]
                override_dirs = np.zeros((w, d_dim), dtype=np.float64)
                use_override = np.zeros((w,), dtype=bool)
                kink_retries = np.zeros((w,), dtype=np.int32)
                micro_streak = np.zeros((w,), dtype=np.int32)
                clarke_inf_p = np.full((w,), np.nan, dtype=np.float64)
                clarke_ok_p = np.zeros((w,), dtype=bool)
                ftol_ok_p = np.zeros((w,), dtype=bool)
                stalled_p = np.zeros((w,), dtype=bool)
                add_acc = np.zeros((w,), dtype=np.int32)
                add_res = np.zeros((w,), dtype=np.int32)
                add_jac = np.zeros((w,), dtype=np.int32)
                last_sn_p = np.zeros((w,), dtype=np.float64)

                for _lb in range(int(eff_cfg.lbfgs_maxiter)):
                    if not bool(np.any(active_p)):
                        break
                    dirs_p = np.zeros((w, d_dim), dtype=np.float64)
                    g_dot_d = np.zeros((w,), dtype=np.float64)
                    for si in range(real_n):
                        if not active_p[si]:
                            continue
                        if use_override[si]:
                            dirs_p[si] = override_dirs[si]
                            use_override[si] = False
                        elif np.all(np.isfinite(u_p[si])) and np.all(np.isfinite(g_p[si])):
                            dirs_p[si] = projected_lbfgs_direction(
                                u_p[si],
                                g_p[si],
                                s_hists[si],
                                y_hists[si],
                                box_limit=bl,
                                h_gn_0=h_gn_p[si] if use_full_hgn else None,
                                diag_h0=None if use_full_hgn else np.diag(h_gn_p[si]),
                            )
                        g_dot_d[si] = float(np.dot(g_p[si], dirs_p[si]))

                    acc_lb = np.zeros((w,), dtype=bool)
                    u_next = u_p.copy()
                    r_next = r_p.copy()
                    pl_next = ploss_p.copy()
                    dl_next = dloss_p.copy()

                    for alpha in alpha_grid:
                        need_p = active_p & (~acc_lb)
                        if not bool(np.any(need_p)):
                            break
                        u_cand = u_next.copy()
                        for si in range(real_n):
                            if need_p[si]:
                                u_cand[si] = np.clip(u_p[si] + alpha * dirs_p[si], -bl, bl)
                        r_try = np.asarray(
                            jax.device_get(
                                eval_res_batch(jnp.asarray(u_cand, dtype=np_dtype), idx_pj)
                            ),
                            dtype=np.float64,
                        )
                        total_res_batches += 1
                        total_res_slot_evals += int(np.sum(need_p))
                        add_res += need_p.astype(np.int32)
                        r_fin = np.all(np.isfinite(r_try), axis=1)
                        dl_try = 0.5 * np.sum(np.where(r_fin[:, None], r_try, 0.0) ** 2, axis=1)
                        du_try = u_cand - mu_p
                        pl_try = (
                            dl_try
                            + 0.5 * np.sum(lam_p * u_cand * u_cand, axis=1)
                            + 0.5 * np.sum(anc_p * du_try * du_try, axis=1)
                        )
                        armijo_rhs = np.minimum(
                            ploss_p + float(eff_cfg.armijo_c1) * alpha * np.minimum(g_dot_d, 0.0),
                            ploss_p,
                        )
                        imp = need_p & r_fin & np.isfinite(pl_try) & (pl_try <= armijo_rhs)
                        for si in range(real_n):
                            if imp[si]:
                                u_next[si] = u_cand[si]
                                r_next[si] = r_try[si]
                                pl_next[si] = pl_try[si]
                                dl_next[si] = dl_try[si]
                                acc_lb[si] = True
                                add_acc[si] += 1
                                last_sn_p[si] = float(np.linalg.norm(u_cand[si] - u_p[si]))

                    reset_any = False
                    probe_need = np.zeros((w,), dtype=bool)
                    for si in range(real_n):
                        if active_p[si] and (not acc_lb[si]):
                            if s_hists[si]:
                                s_hists[si].clear()
                                y_hists[si].clear()
                                reset_any = True
                            elif use_clarke:
                                probe_need[si] = True
                            else:
                                active_p[si] = False
                                stalled_p[si] = True

                    if bool(np.any(probe_need)):
                        u_pr = u_p.copy()
                        for si in range(real_n):
                            if probe_need[si]:
                                dn = float(np.linalg.norm(dirs_p[si]))
                                step_pr = (
                                    (1e-6 / max(dn, 1e-12)) * dirs_p[si]
                                    if dn > 0.0
                                    else np.zeros_like(u_p[si])
                                )
                                u_pr[si] = np.clip(u_p[si] + step_pr, -bl, bl)
                        u_pr_j = jnp.asarray(u_pr, dtype=np_dtype)
                        r_pr = np.asarray(
                            jax.device_get(eval_res_batch(u_pr_j, idx_pj)), dtype=np.float64
                        )
                        j_pr = np.asarray(
                            jax.device_get(eval_jac_batch(u_pr_j, idx_pj)), dtype=np.float64
                        )
                        total_res_batches += 1
                        total_jac_batches += 1
                        n_pr = int(np.sum(probe_need))
                        total_res_slot_evals += n_pr
                        total_jac_slot_evals += n_pr
                        add_res += probe_need.astype(np.int32)
                        add_jac += probe_need.astype(np.int32)
                        dl_pr = 0.5 * np.sum(r_pr * r_pr, axis=1)
                        pl_pr = (
                            dl_pr
                            + 0.5 * np.sum(lam_p * u_pr * u_pr, axis=1)
                            + 0.5 * np.sum(anc_p * (u_pr - mu_p) ** 2, axis=1)
                        )
                        g_pr = (
                            np.einsum("bmi,bm->bi", j_pr, r_pr)
                            + lam_p * u_pr
                            + anc_p * (u_pr - mu_p)
                        )
                        for si in range(real_n):
                            if not probe_need[si]:
                                continue
                            if (
                                np.all(np.isfinite(g_pr[si]))
                                and np.isfinite(pl_pr[si])
                                and np.all(np.isfinite(g_p[si]))
                            ):
                                ck = clarke_kink_bundle_probe(
                                    u_p[si],
                                    g_p[si],
                                    g_pr[si],
                                    float(ploss_p[si]),
                                    float(pl_pr[si]),
                                    box_limit=bl,
                                    h_gn_0=h_gn_p[si] if use_full_hgn else None,
                                    clarke_tol=clarke_tol,
                                    clarke_raw_grad_cap=clarke_cap,
                                )
                                clarke_inf_p[si] = ck.clarke_grad_inf
                                if ck.clarke_certified:
                                    clarke_ok_p[si] = True
                                    active_p[si] = False
                                elif (
                                    float(np.linalg.norm(ck.escape_direction)) > 1e-12
                                    and int(kink_retries[si]) < 4
                                ):
                                    override_dirs[si] = ck.escape_direction
                                    use_override[si] = True
                                    kink_retries[si] += 1
                                    reset_any = True
                                else:
                                    active_p[si] = False
                                    stalled_p[si] = True
                            else:
                                active_p[si] = False
                                stalled_p[si] = True

                    if not bool(np.any(acc_lb)):
                        if reset_any:
                            continue
                        break

                    j_new = np.asarray(
                        jax.device_get(
                            eval_jac_batch(jnp.asarray(u_next, dtype=np_dtype), idx_pj)
                        ),
                        dtype=np.float64,
                    )
                    total_jac_batches += 1
                    total_jac_slot_evals += int(np.sum(acc_lb))
                    add_jac += acc_lb.astype(np.int32)
                    for si in range(real_n):
                        if not acc_lb[si]:
                            continue
                        j_p[si] = j_new[si]
                        g_new_i = (
                            j_new[si].T @ r_next[si]
                            + lam_p[si] * u_next[si]
                            + anc_p[si] * (u_next[si] - mu_p[si])
                        )
                        h_new_i = j_new[si].T @ j_new[si] + np.diag(tot_prec_p[si])
                        s_i = u_next[si] - u_p[si]
                        y_i = g_new_i - g_p[si]
                        sy_i = float(np.dot(s_i, y_i))
                        sn_i = float(np.linalg.norm(s_i))
                        yn_i = float(np.linalg.norm(y_i))
                        if sy_i > 1e-12 * sn_i * yn_i and sy_i > 1e-30:
                            s_hists[si].append(s_i)
                            y_hists[si].append(y_i)
                            if len(s_hists[si]) > 15:
                                s_hists[si].pop(0)
                                y_hists[si].pop(0)

                        rel_d = (ploss_p[si] - pl_next[si]) / max(abs(ploss_p[si]), 1.0)
                        at_lo_i = (u_next[si] <= -bl + 1e-9) & (g_new_i > 0.0)
                        at_hi_i = (u_next[si] >= bl - 1e-9) & (g_new_i < 0.0)
                        g_new_f = np.where(~(at_lo_i | at_hi_i), g_new_i, 0.0)
                        ginf_i = float(np.max(np.abs(g_new_f)))
                        micro_streak[si] = (micro_streak[si] + 1) if rel_d < 1e-7 else 0
                        if ginf_i < gtol or (rel_d < ftol and ginf_i <= ftol_guard):
                            if ginf_i <= ftol_guard:
                                ftol_ok_p[si] = True
                            active_p[si] = False
                        elif use_clarke and int(micro_streak[si]) >= 3:
                            ck_m = clarke_kink_bundle_probe(
                                u_next[si],
                                g_p[si],
                                g_new_i,
                                float(ploss_p[si]),
                                float(pl_next[si]),
                                box_limit=bl,
                                h_gn_0=h_new_i if use_full_hgn else None,
                                clarke_tol=clarke_tol,
                                clarke_raw_grad_cap=clarke_cap,
                                require_nondecrease=False,
                            )
                            if 0.01 < ck_m.t_star < 0.99:
                                clarke_inf_p[si] = ck_m.clarke_grad_inf
                                if ck_m.clarke_certified:
                                    clarke_ok_p[si] = True
                                    active_p[si] = False
                                elif (
                                    float(np.linalg.norm(ck_m.escape_direction)) > 1e-12
                                    and int(kink_retries[si]) < 4
                                ):
                                    override_dirs[si] = ck_m.escape_direction
                                    use_override[si] = True
                                    kink_retries[si] += 1
                                    micro_streak[si] = 0
                            elif (
                                int(micro_streak[si]) >= 4
                                and rel_d < 1e-9
                                and ginf_i <= ftol_guard
                            ):
                                ftol_ok_p[si] = True
                                active_p[si] = False

                        u_p[si] = u_next[si]
                        r_p[si] = r_next[si]
                        ploss_p[si] = pl_next[si]
                        dloss_p[si] = dl_next[si]
                        g_p[si] = g_new_i
                        h_gn_p[si] = h_new_i

                for si, tid in enumerate(chunk_tids):
                    r_prev = results[tid]
                    at_lo_i = (u_p[si] <= -bl + 1e-9) & (g_p[si] > 0.0)
                    at_hi_i = (u_p[si] >= bl - 1e-9) & (g_p[si] < 0.0)
                    ginf_fin = float(np.max(np.abs(np.where(~(at_lo_i | at_hi_i), g_p[si], 0.0))))
                    ck_val = float(clarke_inf_p[si]) if np.isfinite(clarke_inf_p[si]) else None
                    st_str, conv_b = classify_convergence_status(
                        ginf_fin,
                        r_prev.final_mu,
                        ftol_met=bool(ftol_ok_p[si]),
                        gtol=gtol,
                        ftol_grad_cap=ftol_guard,
                        polish_ran=True,
                        polish_stalled=bool(stalled_p[si]),
                        clarke_grad_inf=ck_val,
                        clarke_kink_verified=bool(clarke_ok_p[si]),
                        clarke_tol=clarke_tol,
                        clarke_raw_grad_cap=clarke_cap,
                    )
                    if np.isfinite(ploss_p[si]) and (
                        ploss_p[si] < r_prev.final_loss or conv_b
                    ):
                        results[tid] = BatchedTRLMResult(
                            best_u=u_p[si].copy(),
                            init_loss=r_prev.init_loss,
                            final_loss=float(ploss_p[si]),
                            init_data_loss=r_prev.init_data_loss,
                            final_data_loss=float(dloss_p[si]),
                            init_grad_inf_norm=r_prev.init_grad_inf_norm,
                            final_grad_inf_norm=ginf_fin,
                            final_step_norm=(
                                float(last_sn_p[si])
                                if int(add_acc[si]) > 0
                                else r_prev.final_step_norm
                            ),
                            final_mu=r_prev.final_mu,
                            last_gain_ratio=r_prev.last_gain_ratio,
                            n_accepted=r_prev.n_accepted + int(add_acc[si]),
                            n_rejected=r_prev.n_rejected,
                            n_jac_evals=r_prev.n_jac_evals + int(add_jac[si]),
                            n_res_evals=r_prev.n_res_evals + int(add_res[si]),
                            converged=conv_b,
                            status=st_str,
                            wall_seconds=r_prev.wall_seconds,
                            final_jacobian=j_p[si].copy(),
                            final_residuals=r_p[si].copy(),
                            clarke_grad_inf_norm=ck_val,
                        )
                        n_polished += 1
                        if st_str == "converged_clarke_kink":
                            n_clarke_certified += 1
            polish_wall_s = round(float(time.perf_counter() - t_pol0), 2)

    stats = {
        "solver_mode": "batched_tr_lm",
        "pool_width": w,
        "n_tasks_completed": len(results),
        "n_res_batches": total_res_batches,
        "n_jac_batches": total_jac_batches,
        "total_res_slot_evals": total_res_slot_evals,
        "total_jac_slot_evals": total_jac_slot_evals,
        "res_slot_duty_cycle": round(
            float(total_res_slot_evals) / float(max(total_res_batches * w, 1)), 4
        ),
        "jac_slot_duty_cycle": round(
            float(total_jac_slot_evals) / float(max(total_jac_batches * w, 1)), 4
        ),
        "n_polished": n_polished,
        "n_clarke_kink_certified": n_clarke_certified,
        "polish_wall_s": polish_wall_s,
        "wall_s": round(float(time.perf_counter() - t0), 2),
    }
    return results, stats


def run_cpu_audit(
    audit_fn: Callable[..., Any],
    *args: Any,
    allow_float32: bool = False,
    **kwargs: Any,
) -> Any:
    """Execute a post-hoc accounting or ledger audit on CPU when the CPU backend is enabled.

    Use when: running eager Python/JAX accounting checks (such as balance-sheet verification)
    on trajectories computed on GPU. Moving the audit tensors onto ``jax.devices('cpu')[0]``
    avoids hundreds of tiny synchronous GPU kernel launches while falling back seamlessly when
    ``JAX_PLATFORMS`` disables CPU.
    """
    require_float64(allow_float32=allow_float32)
    plats = str(os.environ.get("JAX_PLATFORMS", "")).lower().replace(" ", "")
    cpu_enabled = (plats == "") or ("cpu" in plats.split(","))
    target_dev = jax.devices("cpu")[0] if cpu_enabled else jax.devices()[0]

    def _move(tree: Any) -> Any:
        return jax.tree.map(
            lambda x: jax.device_put(jax.device_get(x), target_dev)
            if isinstance(x, jax.Array)
            else x,
            tree,
        )

    with jax.default_device(target_dev):
        args_c = tuple(_move(a) for a in args)
        kwargs_c = {k: _move(v) for k, v in kwargs.items()}
        return audit_fn(*args_c, **kwargs_c)


def merge_shard_results(
    shards: Sequence[Mapping[str, Any]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Merge disjoint metadata or result dictionaries from separate-process multi-GPU shards.

    Rejects duplicate keys across shards and missing expected keys loudly so multi-GPU
    campaigns never silently overwrite or drop a shard.
    """
    merged: dict[str, Any] = {}
    for shard_idx, shard in enumerate(shards):
        for key, val in shard.items():
            if key in merged:
                raise ValueError(f"Duplicate shard key {key!r} encountered in shard {shard_idx}.")
            merged[key] = val
    if expected_keys is not None:
        missing = [k for k in expected_keys if k not in merged]
        if missing:
            raise ValueError(f"Missing expected shard keys: {missing}.")
    return merged


def run_batched_vmap_audit(
    audit_fn: Callable[[PyTree], PyTree],
    items: Sequence[PyTree],
    *,
    chunk_size: int,
    allow_float32: bool = False,
) -> list[PyTree]:
    """Evaluate ``audit_fn`` across ``items`` using one fixed-width compiled ``jax.vmap`` kernel.

    Pads the final chunk by repeating the last item so XLA compiles exactly one graph of width
    ``chunk_size`` regardless of ``len(items)``, then trims the padded tail and returns one host
    PyTree per input item.
    """
    require_float64(allow_float32=allow_float32)
    n_items = len(items)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}.")
    if n_items == 0:
        return []

    vmap_compiled = jax.jit(jax.vmap(audit_fn))
    outputs: list[PyTree] = []
    for start in range(0, n_items, chunk_size):
        chunk = list(items[start : start + chunk_size])
        real_n = len(chunk)
        if real_n < chunk_size:
            chunk.extend([chunk[-1]] * (chunk_size - real_n))
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *chunk)
        batch_out = jax.device_get(vmap_compiled(stacked))
        for i in range(real_n):
            outputs.append(jax.tree.map(lambda a, idx=i: np.asarray(a[idx]), batch_out))
    return outputs


__all__ = [
    "BatchedTRLMConfig",
    "BatchedTRLMKernels",
    "BatchedTRLMResult",
    "BatchedTRLMTask",
    "ClarkeKinkProbeResult",
    "batched_tr_lm_linear_step",
    "build_batched_tr_lm_kernels",
    "clarke_kink_bundle_probe",
    "classify_convergence_status",
    "merge_shard_results",
    "projected_lbfgs_direction",
    "run_batched_tr_lm_pool",
    "run_batched_vmap_audit",
    "run_cpu_audit",
    "scan_jvp_jacobian",
]
