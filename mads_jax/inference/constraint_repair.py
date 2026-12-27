"""Constraint repair (PAL) and accelerated Gaussian variational inference in strict FP64 JAX.

Implements two ICLR 2027 methodological transfers for mads-jax:

1. Aebersold, Massoudi & Fuge (ICLR 2027, arXiv:2610.04572, "Only Project Once"):
   - Single-step detached Yamashita-Fukushima damped Levenberg-Marquardt constraint repair
     with exact Jacobians computed via sequential lax.scan forward-mode JVPs
     (scan_jvp_jacobian, banning triple-nested vmap around jvp) and residual damping
     lambda = max(delta * ||c_A||^2, lambda_min).
   - Multi-step inference projection via fixed-iteration lax.scan.
   - Log-gap Projection-Adaptive Loss (PAL) and adaptive multiplier update (Eqs. 1-2).
   - Normal-gradient attenuation diagnostic comparing unrolled LM projection
     (lambda / (sigma^2 + lambda) stall) against detached PAL pre-projection gradients.

2. Park, Jang & Chen (ICLR 2027, arXiv:2610.21020, "Acceleration and its Limits in Gaussian
   Variational Inference"):
   - Proposition C.2 closed-form Cholesky proximal covariance update with Frobenius-ball cap
     (paired_prox_cov_update) solved via safeguarded Newton-bisection in lax.scan, plus the
     paired second-order Cholesky GVI step (Algorithm 2).
   - Algorithm 3 Price-STL-proj symmetric-root projected Gaussian variational inference step
     using scan_jvp_jacobian Hessians and spectral box projection onto K_C.
   - Explicit Nesterov momentum batch-size guardrail (check_nesterov_batch_guard) refusing
     or flagging first-order STL momentum when batch size b < O(d), citing the Table 5
     132x to 17,800x KL gap blowup.

Never mutates JAX global precision on import; all public host entry points enforce float64
via mads_jax._precision.require_float64 and reject non-finite inputs loudly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from mads_jax._precision import require_float64
from mads_jax.inference._fp64_helpers import (
    Array,
    check_finite_array,
    check_positive_scalar,
    safe_norm,
)
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian

NDArray = np.ndarray[Any, Any]

DEFAULT_LM_DELTA: float = 1.0
DEFAULT_LM_LAMBDA_MIN: float = 1e-6
DEFAULT_PAL_TAU_C: float = 1e-4
DEFAULT_PAL_TAU_D: float = 1e-3
DEFAULT_PAL_GAMMA: float = 1e-2
DEFAULT_PAL_D_MAX: float = 2.0
DEFAULT_PAL_LOG_EPS: float = 1e-30
DEFAULT_PROX_MAX_ITERS: int = 40
MIN_PRICE_STL_BATCH: int = 16


class PALWeights(NamedTuple):
    """Adaptive log-gap penalty multipliers for Projection-Adaptive Loss (Eq. 2)."""

    w_c: Array  # (K,) non-negative per-constraint multipliers
    w_d: Array  # () non-negative displacement multiplier


class PALStepAux(NamedTuple):
    """Auxiliary detached repair diagnostics returned by pal_loss_with_aux."""

    y_repaired: Array
    r1: Array
    displacement: Array
    damping: Array


class PairedProxState(NamedTuple):
    """State of Algorithm 2 Cholesky proximal acceleration (Park et al., 2027)."""

    m: Array  # (d,) current mean iterate
    l_mat: Array  # (d, d) current lower-triangular Cholesky factor
    y_m: Array  # (d,) extrapolated mean query
    y_l: Array  # (d, d) extrapolated Cholesky query


class PriceSTLState(NamedTuple):
    """State of Algorithm 3 projected symmetric-root GVI (Park et al., 2027)."""

    m: Array  # (d,) current mean iterate
    c_mat: Array  # (d, d) current SPD square-root covariance in K_C
    v_m: Array  # (d,) dual-extrapolation mean sequence
    v_c: Array  # (d, d) dual-extrapolation factor sequence in K_C
    y_m: Array  # (d,) query mean
    y_c: Array  # (d, d) query factor in K_C


@dataclass(frozen=True)
class NormalGradientAttenuationReport:
    """Comparison of normal-subspace objective gradients under unrolled LM vs detached PAL."""

    damping: float
    sigma_min: float
    sigma_max: float
    theoretical_attenuation_min: float
    theoretical_attenuation_max: float
    normal_grad_unrolled_norm: float
    normal_grad_detached_norm: float
    observed_normal_attenuation: float
    tangent_grad_unrolled_norm: float
    tangent_grad_detached_norm: float
    tangent_grad_ratio: float
    stall_detected: bool

    def to_dict(self) -> dict[str, float | bool]:
        """Serialize diagnostic metrics to a plain JSON-compatible dictionary."""
        return {
            "damping": float(self.damping),
            "sigma_min": float(self.sigma_min),
            "sigma_max": float(self.sigma_max),
            "theoretical_attenuation_min": float(self.theoretical_attenuation_min),
            "theoretical_attenuation_max": float(self.theoretical_attenuation_max),
            "normal_grad_unrolled_norm": float(self.normal_grad_unrolled_norm),
            "normal_grad_detached_norm": float(self.normal_grad_detached_norm),
            "observed_normal_attenuation": float(self.observed_normal_attenuation),
            "tangent_grad_unrolled_norm": float(self.tangent_grad_unrolled_norm),
            "tangent_grad_detached_norm": float(self.tangent_grad_detached_norm),
            "tangent_grad_ratio": float(self.tangent_grad_ratio),
            "stall_detected": bool(self.stall_detected),
        }


@dataclass(frozen=True)
class NesterovBatchGuardReport:
    """Decision record for the Park et al. (2027) Table 5 Nesterov small-batch guardrail."""

    estimator: str
    dim: int
    batch_size: int
    min_required_batch: int
    theoretical_stl_batch: int
    accelerated: bool
    allowed: bool
    reason: str

    def to_dict(self) -> dict[str, str | int | bool]:
        """Serialize guard decision to a plain JSON-compatible dictionary."""
        return {
            "estimator": str(self.estimator),
            "dim": int(self.dim),
            "batch_size": int(self.batch_size),
            "min_required_batch": int(self.min_required_batch),
            "theoretical_stl_batch": int(self.theoretical_stl_batch),
            "accelerated": bool(self.accelerated),
            "allowed": bool(self.allowed),
            "reason": str(self.reason),
        }


# ---------------------------------------------------------------------------
# Part 1: Aebersold, Massoudi & Fuge (ICLR 2027, #14) - PAL & Damped LM Repair
# ---------------------------------------------------------------------------


def _constraint_active_and_violation(
    raw_c: Array,
    is_ineq: Array | None,
    dtype: Any,
) -> tuple[Array, Array, Array]:
    """Return (active_mask, signed_active_residual, nonnegative_violation)."""
    c_vec = jnp.asarray(raw_c, dtype=dtype).reshape(-1)
    if is_ineq is None:
        active = jnp.ones(c_vec.shape, dtype=jnp.bool_)
        c_signed = c_vec
        c_pos = jnp.abs(c_vec)
        return active, c_signed, c_pos
    ineq_mask = jnp.asarray(is_ineq, dtype=jnp.bool_).reshape(-1)
    if ineq_mask.shape != c_vec.shape:
        raise ValueError(
            f"is_ineq shape {ineq_mask.shape} must match constraint vector shape {c_vec.shape}."
        )
    active = (~ineq_mask) | (c_vec > 0.0)
    c_signed = jnp.where(active, c_vec, jnp.zeros_like(c_vec))
    c_pos = jnp.where(ineq_mask, jnp.maximum(c_vec, jnp.zeros_like(c_vec)), jnp.abs(c_vec))
    return active, c_signed, c_pos


def init_pal_weights(
    num_constraints: int,
    *,
    init_w_c: float = 0.0,
    init_w_d: float = 0.0,
    allow_float32: bool = False,
) -> PALWeights:
    """Initialize non-negative PAL penalty weights (Aebersold et al., Eq. 2)."""
    require_float64(allow_float32=allow_float32)
    if (
        isinstance(num_constraints, bool)
        or not isinstance(num_constraints, int)
        or num_constraints < 1
    ):
        raise ValueError(f"num_constraints must be a positive int, got {num_constraints!r}.")
    wc_val = float(init_w_c)
    wd_val = float(init_w_d)
    if not np.isfinite(wc_val) or wc_val < 0.0:
        raise ValueError(f"init_w_c must be finite and >= 0, got {init_w_c!r}.")
    if not np.isfinite(wd_val) or wd_val < 0.0:
        raise ValueError(f"init_w_d must be finite and >= 0, got {init_w_d!r}.")
    dtype = jnp.float32 if allow_float32 else jnp.float64
    return PALWeights(
        w_c=jnp.full((num_constraints,), wc_val, dtype=dtype),
        w_d=jnp.asarray(wd_val, dtype=dtype),
    )


def yamashita_fukushima_lm_step(
    y_hat: Array,
    constraint_fn: Callable[[Array], Array],
    *,
    is_ineq: Array | None = None,
    delta: float = DEFAULT_LM_DELTA,
    lambda_min: float = DEFAULT_LM_LAMBDA_MIN,
    detach: bool = True,
    allow_float32: bool = False,
) -> tuple[Array, Array]:
    """Single-step Yamashita-Fukushima damped LM constraint repair (Aebersold et al., Eq. 8).

    Computes active Jacobian J_A via sequential lax.scan forward-mode JVPs (scan_jvp_jacobian),
    residual damping lambda = max(delta * ||c_A||^2, lambda_min), and linear step
    y_tilde = y_hat - J_A^T (J_A J_A^T + lambda I)^{-1} c_A.

    When detach is True (default for PAL training), applies jax.lax.stop_gradient to the
    repaired point and damping so gradients never flow through the projector. Non-finite
    inputs propagate NaN loudly without masking.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    y_arr = jnp.asarray(y_hat, dtype=dtype)
    if y_arr.ndim != 1 or int(y_arr.shape[0]) < 1:
        raise ValueError(f"y_hat must be a non-empty 1D array, got shape {y_arr.shape}.")

    bad_in = jnp.any(~jnp.isfinite(y_arr))
    safe_y = jnp.where(jnp.isfinite(y_arr), y_arr, jnp.zeros_like(y_arr))

    raw_c = jnp.asarray(constraint_fn(safe_y), dtype=dtype).reshape(-1)
    k_dim = int(raw_c.shape[0])
    if k_dim < 1:
        raise ValueError("constraint_fn must return at least one constraint residual.")

    active, c_a, _ = _constraint_active_and_violation(raw_c, is_ineq, dtype)
    jac_full = scan_jvp_jacobian(constraint_fn, safe_y, allow_float32=allow_float32)
    bad_eval = bad_in | jnp.any(~jnp.isfinite(raw_c)) | jnp.any(~jnp.isfinite(jac_full))

    safe_c_a = jnp.where(jnp.isfinite(c_a), c_a, jnp.zeros_like(c_a))
    safe_jac = jnp.where(jnp.isfinite(jac_full), jac_full, jnp.zeros_like(jac_full))
    jac_a = jnp.where(active[:, None], safe_jac, jnp.zeros_like(safe_jac))

    c_norm_sq = jnp.sum(safe_c_a * safe_c_a)
    lam = jnp.maximum(jnp.asarray(delta, dtype=dtype) * c_norm_sq, jnp.asarray(lambda_min, dtype))
    eye_k = jnp.eye(k_dim, dtype=dtype)
    gram = jac_a @ jac_a.T + lam * eye_k
    dual = jnp.linalg.solve(gram, safe_c_a)
    step = -(jac_a.T @ dual)
    y_tilde = safe_y + step

    bad_out = bad_eval | jnp.any(~jnp.isfinite(y_tilde)) | ~jnp.isfinite(lam)
    y_out = jnp.where(bad_out, jnp.nan, y_tilde)
    lam_out = jnp.where(bad_out, jnp.nan, lam)
    if detach:
        y_out = lax.stop_gradient(y_out)
        lam_out = lax.stop_gradient(lam_out)
    return y_out, lam_out


def yamashita_fukushima_project(
    y_init: Array,
    constraint_fn: Callable[[Array], Array],
    *,
    n_steps: int = 10,
    is_ineq: Array | None = None,
    delta: float = DEFAULT_LM_DELTA,
    lambda_min: float = DEFAULT_LM_LAMBDA_MIN,
    detach: bool = True,
    allow_float32: bool = False,
) -> Array:
    """Multi-step Yamashita-Fukushima damped LM inference projection via lax.scan."""
    require_float64(allow_float32=allow_float32)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive int, got {n_steps!r}.")
    dtype = jnp.float32 if allow_float32 else jnp.float64
    y0 = jnp.asarray(y_init, dtype=dtype)
    if y0.ndim != 1 or int(y0.shape[0]) < 1:
        raise ValueError(f"y_init must be a non-empty 1D array, got shape {y0.shape}.")

    def _body(carry: Array, _unused: None) -> tuple[Array, None]:
        y_next, _ = yamashita_fukushima_lm_step(
            carry,
            constraint_fn,
            is_ineq=is_ineq,
            delta=delta,
            lambda_min=lambda_min,
            detach=detach,
            allow_float32=allow_float32,
        )
        return y_next, None

    y_final, _ = lax.scan(_body, y0, None, length=n_steps)
    return y_final


def pal_loss_with_aux(
    y_hat: Array,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    weights: PALWeights,
    *,
    is_ineq: Array | None = None,
    delta: float = DEFAULT_LM_DELTA,
    lambda_min: float = DEFAULT_LM_LAMBDA_MIN,
    allow_float32: bool = False,
) -> tuple[Array, PALStepAux]:
    """Compute Projection-Adaptive Loss (Eq. 1) and detached single-step repair metrics.

    L(y_hat, sg(y_tilde)) = f(y_hat) + sum_k w_c,k c_k(y_hat) + w_d ||y_hat - sg(y_tilde)||_2,
    where y_tilde is a single detached Yamashita-Fukushima damped LM projection step.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    y_arr = jnp.asarray(y_hat, dtype=dtype)
    w_c = lax.stop_gradient(jnp.asarray(weights.w_c, dtype=dtype).reshape(-1))
    w_d = lax.stop_gradient(jnp.asarray(weights.w_d, dtype=dtype))

    bad_in = jnp.any(~jnp.isfinite(y_arr)) | jnp.any(~jnp.isfinite(w_c)) | ~jnp.isfinite(w_d)
    safe_y = jnp.where(jnp.isfinite(y_arr), y_arr, jnp.zeros_like(y_arr))

    y_repaired, lam = yamashita_fukushima_lm_step(
        safe_y,
        constraint_fn,
        is_ineq=is_ineq,
        delta=delta,
        lambda_min=lambda_min,
        detach=True,
        allow_float32=allow_float32,
    )
    y_rep_det = lax.stop_gradient(y_repaired)

    f_val = jnp.asarray(objective_fn(safe_y), dtype=dtype).reshape(())
    raw_c_hat = jnp.asarray(constraint_fn(safe_y), dtype=dtype).reshape(-1)
    _, _, c_hat_pos = _constraint_active_and_violation(raw_c_hat, is_ineq, dtype)

    safe_y_rep = jnp.where(jnp.isfinite(y_rep_det), y_rep_det, jnp.zeros_like(y_rep_det))
    raw_c_rep = jnp.asarray(constraint_fn(safe_y_rep), dtype=dtype).reshape(-1)
    _, _, r1_pos = _constraint_active_and_violation(raw_c_rep, is_ineq, dtype)
    r1_det = lax.stop_gradient(r1_pos)

    displacement = safe_norm(safe_y - safe_y_rep)
    loss_clean = f_val + jnp.sum(w_c * c_hat_pos) + w_d * displacement

    bad_out = (
        bad_in
        | ~jnp.isfinite(f_val)
        | jnp.any(~jnp.isfinite(c_hat_pos))
        | jnp.any(~jnp.isfinite(y_rep_det))
        | jnp.any(~jnp.isfinite(r1_det))
        | ~jnp.isfinite(loss_clean)
    )
    loss_out = jnp.where(bad_out, jnp.nan, loss_clean)
    aux = PALStepAux(
        y_repaired=jnp.where(bad_out, jnp.nan, y_rep_det),
        r1=jnp.where(bad_out, jnp.nan, r1_det),
        displacement=jnp.where(bad_out, jnp.nan, lax.stop_gradient(displacement)),
        damping=jnp.where(bad_out, jnp.nan, lam),
    )
    return loss_out, aux


def pal_loss(
    y_hat: Array,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    weights: PALWeights,
    *,
    is_ineq: Array | None = None,
    delta: float = DEFAULT_LM_DELTA,
    lambda_min: float = DEFAULT_LM_LAMBDA_MIN,
    allow_float32: bool = False,
) -> Array:
    """Scalar Projection-Adaptive Loss (Aebersold et al., Eq. 1) for direct jax.grad calls."""
    loss_val, _ = pal_loss_with_aux(
        y_hat,
        objective_fn,
        constraint_fn,
        weights,
        is_ineq=is_ineq,
        delta=delta,
        lambda_min=lambda_min,
        allow_float32=allow_float32,
    )
    return loss_val


def pal_update_weights(
    weights: PALWeights,
    r1: Array,
    displacement: Array,
    *,
    tau_c: float = DEFAULT_PAL_TAU_C,
    tau_d: float = DEFAULT_PAL_TAU_D,
    gamma: float = DEFAULT_PAL_GAMMA,
    d_max: float = DEFAULT_PAL_D_MAX,
    allow_decay: bool = True,
    log_eps: float = DEFAULT_PAL_LOG_EPS,
    allow_float32: bool = False,
) -> PALWeights:
    """Log-gap adaptive penalty update (Aebersold et al., Eq. 2).

    w_c <- max(0, w_c + gamma * min(log10(R1 / tau_c), D_max))
    w_d <- max(0, w_d + gamma * min(log10(||Delta y|| / tau_d), D_max))

    Setting allow_decay=False reproduces the Appendix N.2 monotone-only safeguard against
    multiplier oscillations. Propagates NaN loudly on any non-finite inputs.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    w_c = jnp.asarray(weights.w_c, dtype=dtype).reshape(-1)
    w_d = jnp.asarray(weights.w_d, dtype=dtype).reshape(())
    r1_arr = jnp.asarray(r1, dtype=dtype).reshape(-1)
    disp_arr = jnp.asarray(displacement, dtype=dtype).reshape(())

    if w_c.shape != r1_arr.shape:
        raise ValueError(f"weights.w_c shape {w_c.shape} must match r1 shape {r1_arr.shape}.")

    tau_c_arr = jnp.asarray(tau_c, dtype=dtype).reshape(())
    tau_d_arr = jnp.asarray(tau_d, dtype=dtype).reshape(())
    gamma_arr = jnp.asarray(gamma, dtype=dtype).reshape(())
    d_max_arr = jnp.asarray(d_max, dtype=dtype).reshape(())
    log_eps_arr = jnp.asarray(log_eps, dtype=dtype).reshape(())

    bad = (
        jnp.any(~jnp.isfinite(w_c))
        | ~jnp.isfinite(w_d)
        | jnp.any(~jnp.isfinite(r1_arr))
        | ~jnp.isfinite(disp_arr)
        | ~jnp.isfinite(tau_c_arr)
        | ~jnp.isfinite(tau_d_arr)
        | ~jnp.isfinite(gamma_arr)
        | ~jnp.isfinite(d_max_arr)
        | ~jnp.isfinite(log_eps_arr)
        | (tau_c_arr <= 0.0)
        | (tau_d_arr <= 0.0)
        | (gamma_arr < 0.0)
        | (log_eps_arr <= 0.0)
    )
    one = jnp.asarray(1.0, dtype)
    zero = jnp.asarray(0.0, dtype)
    safe_tau_c = jnp.where(jnp.isfinite(tau_c_arr) & (tau_c_arr > 0.0), tau_c_arr, one)
    safe_tau_d = jnp.where(jnp.isfinite(tau_d_arr) & (tau_d_arr > 0.0), tau_d_arr, one)
    safe_gamma = jnp.where(jnp.isfinite(gamma_arr) & (gamma_arr >= 0.0), gamma_arr, zero)
    safe_d_max = jnp.where(jnp.isfinite(d_max_arr), d_max_arr, one)
    safe_log_eps = jnp.where(
        jnp.isfinite(log_eps_arr) & (log_eps_arr > 0.0), log_eps_arr, jnp.asarray(1e-12, dtype)
    )
    safe_r1 = jnp.where(jnp.isfinite(r1_arr), jnp.maximum(r1_arr, safe_log_eps), safe_log_eps)
    safe_disp = jnp.where(jnp.isfinite(disp_arr), jnp.maximum(disp_arr, safe_log_eps), safe_log_eps)
    safe_wc = jnp.where(jnp.isfinite(w_c), w_c, jnp.zeros_like(w_c))
    safe_wd = jnp.where(jnp.isfinite(w_d), w_d, jnp.zeros_like(w_d))

    gap_c = jnp.minimum(jnp.log10(safe_r1 / safe_tau_c), safe_d_max)
    gap_d = jnp.minimum(jnp.log10(safe_disp / safe_tau_d), safe_d_max)
    if not allow_decay:
        gap_c = jnp.maximum(gap_c, jnp.zeros_like(gap_c))
        gap_d = jnp.maximum(gap_d, jnp.zeros_like(gap_d))

    wc_next = jnp.maximum(jnp.zeros_like(safe_wc), safe_wc + safe_gamma * gap_c)
    wd_next = jnp.maximum(jnp.zeros_like(safe_wd), safe_wd + safe_gamma * gap_d)
    return PALWeights(
        w_c=jnp.where(bad, jnp.nan, wc_next),
        w_d=jnp.where(bad, jnp.nan, wd_next),
    )


def diagnose_normal_gradient_attenuation(
    y_hat: Any,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    *,
    is_ineq: Array | None = None,
    delta: float = DEFAULT_LM_DELTA,
    lambda_min: float = DEFAULT_LM_LAMBDA_MIN,
    stall_threshold: float = 0.05,
    allow_float32: bool = False,
) -> NormalGradientAttenuationReport:
    """Compare unrolled LM projection gradients against detached PAL pre-projection gradients.

    Quantifies the Appendix E normal-direction attenuation factor lambda / (sigma^2 + lambda)
    experienced when differentiating f(y_tilde^{(1)}) through a damped LM projector versus
    differentiating f(y_hat) directly as in PAL.
    """
    require_float64(allow_float32=allow_float32)
    check_positive_scalar(delta, "delta")
    check_positive_scalar(lambda_min, "lambda_min")
    check_positive_scalar(stall_threshold, "stall_threshold")
    y_np = check_finite_array(y_hat, "y_hat")
    if y_np.ndim != 1 or y_np.shape[0] < 1:
        raise ValueError(f"y_hat must be a non-empty 1D array, got shape {y_np.shape}.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    y_j = jnp.asarray(y_np, dtype=dtype)

    raw_c = jnp.asarray(constraint_fn(y_j), dtype=dtype).reshape(-1)
    active, c_a, _ = _constraint_active_and_violation(raw_c, is_ineq, dtype)
    jac_full = scan_jvp_jacobian(constraint_fn, y_j, allow_float32=allow_float32)
    jac_a = jnp.where(active[:, None], jac_full, jnp.zeros_like(jac_full))

    c_norm_sq = float(jnp.sum(c_a * c_a))
    lam = max(float(delta) * c_norm_sq, float(lambda_min))

    def _unrolled_obj(y: Array) -> Array:
        y_proj, _ = yamashita_fukushima_lm_step(
            y,
            constraint_fn,
            is_ineq=is_ineq,
            delta=delta,
            lambda_min=lambda_min,
            detach=False,
            allow_float32=allow_float32,
        )
        return jnp.asarray(objective_fn(y_proj), dtype=dtype).reshape(())

    def _detached_obj(y: Array) -> Array:
        return jnp.asarray(objective_fn(y), dtype=dtype).reshape(())

    g_unrolled = np.asarray(jax.grad(_unrolled_obj)(y_j), dtype=np.float64)
    g_detached = np.asarray(jax.grad(_detached_obj)(y_j), dtype=np.float64)
    check_finite_array(g_unrolled, "grad_unrolled")
    check_finite_array(g_detached, "grad_detached")

    jac_np = np.asarray(jac_a, dtype=np.float64)
    check_finite_array(jac_np, "active_jacobian")
    _, s_vals, vh = np.linalg.svd(jac_np, full_matrices=False)
    s_max_raw = float(s_vals[0]) if s_vals.size else 1.0
    rank_tol = max(jac_np.shape) * np.finfo(np.float64).eps * s_max_raw
    pos_s = s_vals[s_vals > rank_tol]
    if pos_s.size == 0:
        raise ValueError("Active constraint Jacobian has numerical rank 0 at y_hat.")

    sigma_max = float(pos_s[0])
    sigma_min = float(pos_s[-1])
    basis_normal = vh[: pos_s.size, :]  # (rank, D) orthonormal rows spanning row(J_A)

    g_un_norm_vec = basis_normal.T @ (basis_normal @ g_unrolled)
    g_det_norm_vec = basis_normal.T @ (basis_normal @ g_detached)
    g_un_tan_vec = g_unrolled - g_un_norm_vec
    g_det_tan_vec = g_detached - g_det_norm_vec

    un_n = float(np.linalg.norm(g_un_norm_vec))
    det_n = float(np.linalg.norm(g_det_norm_vec))
    un_t = float(np.linalg.norm(g_un_tan_vec))
    det_t = float(np.linalg.norm(g_det_tan_vec))

    obs_atten = un_n / det_n if det_n > 1e-15 else 1.0
    tan_ratio = un_t / det_t if det_t > 1e-15 else 1.0
    theo_min = lam / (sigma_max * sigma_max + lam)
    theo_max = lam / (sigma_min * sigma_min + lam)
    stall = bool(det_n > 1e-12 and obs_atten < stall_threshold)

    return NormalGradientAttenuationReport(
        damping=lam,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        theoretical_attenuation_min=theo_min,
        theoretical_attenuation_max=theo_max,
        normal_grad_unrolled_norm=un_n,
        normal_grad_detached_norm=det_n,
        observed_normal_attenuation=obs_atten,
        tangent_grad_unrolled_norm=un_t,
        tangent_grad_detached_norm=det_t,
        tangent_grad_ratio=tan_ratio,
        stall_detected=stall,
    )


# ---------------------------------------------------------------------------
# Part 2: Park, Jang & Chen (ICLR 2027, #36) - Paired-Prox & Price-STL-Proj
# ---------------------------------------------------------------------------


def _eval_l_gamma(
    y_tril: Array,
    gamma: Array,
    eta: Array,
) -> tuple[Array, Array, Array]:
    """Evaluate Proposition C.2 L(gamma), ||L(gamma)||_F^2, and d(||L(gamma)||_F^2)/dgamma."""
    d_dim = int(y_tril.shape[0])
    denom = 1.0 + gamma
    y_diag = jnp.diag(y_tril)
    disc = jnp.sqrt(y_diag * y_diag + 4.0 * eta * denom)
    # Double-where guards the discarded neg_root branch against 0/0 when disc == y_diag in FP64.
    is_pos = y_diag >= 0.0
    safe_neg_denom = jnp.where(is_pos, jnp.ones_like(disc), disc - y_diag)
    pos_root = (y_diag + disc) / (2.0 * denom)
    neg_root = (2.0 * eta) / safe_neg_denom
    l_diag = jnp.where(is_pos, pos_root, neg_root)

    strict_lower_mask = jnp.tril(jnp.ones((d_dim, d_dim), dtype=jnp.bool_), k=-1)
    l_off = jnp.where(strict_lower_mask, y_tril / denom, jnp.zeros_like(y_tril))
    l_mat = l_off + jnp.diag(l_diag)

    off_sq = jnp.sum(l_off * l_off)
    l_diag_sq = l_diag * l_diag
    diag_sq = jnp.sum(l_diag_sq)
    norm_sq = off_sq + diag_sq

    # Exact derivative from Park et al. Proposition C.2 proof (algebraically division-safe).
    d_off_sq = -2.0 * off_sq / denom
    d_diag_sq = jnp.sum(-2.0 * (l_diag_sq * l_diag_sq) / (denom * l_diag_sq + eta))
    d_norm_sq = d_off_sq + d_diag_sq
    return l_mat, norm_sq, d_norm_sq


def paired_prox_cov_update(
    y_mat: Array,
    eta: float | Array,
    alpha: float | Array,
    *,
    max_iters: int = DEFAULT_PROX_MAX_ITERS,
    allow_float32: bool = False,
) -> Array:
    """Closed-form Cholesky proximal covariance update (Park et al., Proposition C.2).

    Solves the strictly convex subproblem on lower-triangular positive-diagonal matrices:
        min_{L in T^d_{++}, ||L||_F^2 <= d / alpha}  -eta log det(L) + 0.5 ||L - Y||_F^2.

    Returns L(0) directly when ||L(0)||_F^2 <= d / alpha, and otherwise finds the unique
    multiplier gamma > 0 with ||L(gamma)||_F^2 = d / alpha via fixed-iteration safeguarded
    Newton-bisection in lax.scan (jit-, vmap-, and reverse-mode jax.grad-compatible).
    """
    require_float64(allow_float32=allow_float32)
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < 1:
        raise ValueError(f"max_iters must be a positive int, got {max_iters!r}.")
    dtype = jnp.float32 if allow_float32 else jnp.float64
    y_arr = jnp.asarray(y_mat, dtype=dtype)
    if y_arr.ndim != 2 or int(y_arr.shape[0]) != int(y_arr.shape[1]) or int(y_arr.shape[0]) < 1:
        raise ValueError(f"y_mat must be a non-empty square 2D array, got shape {y_arr.shape}.")

    d_dim = int(y_arr.shape[0])
    eta_arr = jnp.asarray(eta, dtype=dtype).reshape(())
    alpha_arr = jnp.asarray(alpha, dtype=dtype).reshape(())

    bad_in = (
        jnp.any(~jnp.isfinite(y_arr))
        | ~jnp.isfinite(eta_arr)
        | ~jnp.isfinite(alpha_arr)
        | (eta_arr <= 0.0)
        | (alpha_arr <= 0.0)
    )
    safe_y = jnp.tril(jnp.where(jnp.isfinite(y_arr), y_arr, jnp.zeros_like(y_arr)))
    safe_eta = jnp.where(jnp.isfinite(eta_arr) & (eta_arr > 0.0), eta_arr, jnp.asarray(1.0, dtype))
    safe_alpha = jnp.where(
        jnp.isfinite(alpha_arr) & (alpha_arr > 0.0), alpha_arr, jnp.asarray(1.0, dtype)
    )
    radius_sq = jnp.asarray(float(d_dim), dtype=dtype) / safe_alpha

    zero = jnp.asarray(0.0, dtype=dtype)
    l0, norm_sq_0, _ = _eval_l_gamma(safe_y, zero, safe_eta)
    active = norm_sq_0 > radius_sq

    # Analytic upper bracket gamma_hi guaranteeing ||L(gamma_hi)||_F^2 < radius_sq.
    y_off = jnp.tril(safe_y, k=-1)
    y_diag_pos = jnp.maximum(jnp.diag(safe_y), zero)
    s_quad = jnp.sum(y_off * y_off) + 2.0 * jnp.sum(y_diag_pos * y_diag_pos)
    u_quad = jnp.sqrt(2.0 * s_quad / radius_sq + 1.0)
    u_lin = 4.0 * safe_alpha * safe_eta
    hi_init = lax.stop_gradient(jnp.maximum(jnp.maximum(u_quad, u_lin), jnp.asarray(1.0, dtype)))
    lo_init = zero
    gamma_init = lax.stop_gradient(0.5 * hi_init)

    def _newton_step(
        carry: tuple[Array, Array, Array],
        _unused: None,
    ) -> tuple[tuple[Array, Array, Array], None]:
        lo, hi, g_cur = carry
        _, n_sq, dn_sq = _eval_l_gamma(safe_y, g_cur, safe_eta)
        f_val = n_sq - radius_sq
        lo_next = jnp.where(f_val > 0.0, g_cur, lo)
        hi_next = jnp.where(f_val <= 0.0, g_cur, hi)
        # dn_sq is strictly negative because safe_eta > 0 implies l_diag > 0.
        g_newton = g_cur - f_val / dn_sq
        in_bracket = (g_newton > lo_next) & (g_newton < hi_next)
        g_next = jnp.where(in_bracket, g_newton, 0.5 * (lo_next + hi_next))
        return (lo_next, hi_next, g_next), None

    (_, _, gamma_root), _ = lax.scan(_newton_step, (lo_init, hi_init, gamma_init), None, max_iters)
    gamma_star = jnp.where(active, gamma_root, zero)
    l_star, _, _ = _eval_l_gamma(safe_y, gamma_star, safe_eta)
    out = jnp.where(active, l_star, l0)
    return jnp.where(bad_in | jnp.any(~jnp.isfinite(out)), jnp.nan, out)


def paired_gvi_gradient(
    m: Array,
    l_mat: Array,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    zeta_batch: Array,
    *,
    allow_float32: bool = False,
) -> tuple[Array, Array]:
    """Second-order paired GVI gradient estimator G_paired (Park et al., Proposition C.5).

    Uses independent standard-normal batches (xi, zeta) and exact Hessians computed via
    scan_jvp_jacobian(grad(v_fn), x) inside lax.scan over the batch (zero nested vmap
    around jvp). Exact with zero variance on quadratic potentials V.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    m_arr = jnp.asarray(m, dtype=dtype)
    l_arr = jnp.tril(jnp.asarray(l_mat, dtype=dtype))
    xi_arr = jnp.asarray(xi_batch, dtype=dtype)
    zeta_arr = jnp.asarray(zeta_batch, dtype=dtype)

    if m_arr.ndim != 1 or l_arr.shape != (m_arr.shape[0], m_arr.shape[0]):
        raise ValueError(f"Expected m (d,) and l_mat (d, d), got {m_arr.shape} and {l_arr.shape}.")
    if xi_arr.ndim != 2 or zeta_arr.shape != xi_arr.shape or xi_arr.shape[1] != m_arr.shape[0]:
        raise ValueError(
            f"xi_batch and zeta_batch must have shape (b, {m_arr.shape[0]}), "
            f"got {xi_arr.shape} and {zeta_arr.shape}."
        )

    bad_in = (
        jnp.any(~jnp.isfinite(m_arr))
        | jnp.any(~jnp.isfinite(l_arr))
        | jnp.any(~jnp.isfinite(xi_arr))
        | jnp.any(~jnp.isfinite(zeta_arr))
    )
    safe_m = jnp.where(jnp.isfinite(m_arr), m_arr, jnp.zeros_like(m_arr))
    safe_l = jnp.where(jnp.isfinite(l_arr), l_arr, jnp.eye(int(m_arr.shape[0]), dtype=dtype))
    safe_xi = jnp.where(jnp.isfinite(xi_arr), xi_arr, jnp.zeros_like(xi_arr))
    safe_zeta = jnp.where(jnp.isfinite(zeta_arr), zeta_arr, jnp.zeros_like(zeta_arr))

    def _v_scalar(x: Array) -> Array:
        return jnp.asarray(v_fn(x), dtype=dtype).reshape(())

    grad_v = jax.grad(_v_scalar)

    def _sample_step(_carry: None, pair: tuple[Array, Array]) -> tuple[None, tuple[Array, Array]]:
        xi_i, zeta_i = pair
        x_xi = safe_m + safe_l @ xi_i
        x_zeta = safe_m + safe_l @ zeta_i
        g_v = grad_v(x_xi)
        h_v = scan_jvp_jacobian(grad_v, x_zeta, allow_float32=allow_float32)
        g_m_i = g_v - h_v @ (safe_l @ xi_i)
        g_l_i = jnp.tril(h_v @ safe_l)
        return None, (g_m_i, g_l_i)

    _, (gm_all, gl_all) = lax.scan(_sample_step, None, (safe_xi, safe_zeta))
    gm = jnp.mean(gm_all, axis=0)
    gl = jnp.mean(gl_all, axis=0)
    bad_out = bad_in | jnp.any(~jnp.isfinite(gm)) | jnp.any(~jnp.isfinite(gl))
    return jnp.where(bad_out, jnp.nan, gm), jnp.where(bad_out, jnp.nan, gl)


def paired_prox_gvi_step(
    state: PairedProxState,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    zeta_batch: Array,
    *,
    alpha: float,
    beta: float,
    accelerated: bool = True,
    eta: float | None = None,
    rho: float | None = None,
    allow_float32: bool = False,
) -> PairedProxState:
    """One Algorithm 2 Cholesky proximal GVI step with paired gradient estimator."""
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    alpha_f = check_positive_scalar(alpha, "alpha")
    beta_f = check_positive_scalar(beta, "beta")
    if beta_f < alpha_f:
        raise ValueError(
            f"Smoothness beta ({beta_f}) must be >= strong convexity alpha ({alpha_f})."
        )
    kappa = beta_f / alpha_f
    s_val = math.sqrt(max(kappa, 4.0))
    eta_default = 1.0 / (alpha_f * s_val * s_val)
    eta_val = eta_default if eta is None else check_positive_scalar(eta, "eta")
    rho_val = ((1.0 - 1.0 / s_val) / (1.0 + 1.0 / s_val)) if rho is None else float(rho)
    if not np.isfinite(rho_val) or rho_val < 0.0 or rho_val >= 1.0:
        raise ValueError(f"Momentum rho must be in [0, 1), got {rho_val!r}.")

    g_m, g_l = paired_gvi_gradient(
        state.y_m,
        state.y_l,
        v_fn,
        xi_batch,
        zeta_batch,
        allow_float32=allow_float32,
    )
    eta_j = jnp.asarray(eta_val, dtype=dtype)
    m_next = state.y_m - eta_j * g_m
    l_tilde = state.y_l - eta_j * g_l
    l_next = paired_prox_cov_update(
        l_tilde,
        eta_val,
        alpha_f,
        allow_float32=allow_float32,
    )
    if accelerated:
        rho_j = jnp.asarray(rho_val, dtype=dtype)
        y_m_next = m_next + rho_j * (m_next - state.m)
        y_l_next = l_next + rho_j * (l_next - state.l_mat)
    else:
        y_m_next = m_next
        y_l_next = l_next
    return PairedProxState(m=m_next, l_mat=l_next, y_m=y_m_next, y_l=y_l_next)


@jax.custom_vjp
def _spectral_clip_spd(c_sym: Array, c_min: Array, c_max: Array) -> Array:
    """Symmetric spectral box projection V diag(clip(lambda, c_min, c_max)) V^T."""
    evals, evecs = jnp.linalg.eigh(c_sym)
    evals_clip = jnp.clip(evals, c_min, c_max)
    c_proj = (evecs * evals_clip[None, :]) @ evecs.T
    return 0.5 * (c_proj + c_proj.T)


def _spectral_clip_spd_fwd(
    c_sym: Array, c_min: Array, c_max: Array
) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
    evals, evecs = jnp.linalg.eigh(c_sym)
    evals_clip = jnp.clip(evals, c_min, c_max)
    c_proj = (evecs * evals_clip[None, :]) @ evecs.T
    c_proj = 0.5 * (c_proj + c_proj.T)
    return c_proj, (evals, evals_clip, evecs, c_min, c_max)


def _spectral_clip_spd_bwd(
    res: tuple[Array, Array, Array, Array, Array], g_out: Array
) -> tuple[Array, Array, Array]:
    evals, evals_clip, evecs, c_min, c_max = res
    g_sym = 0.5 * (g_out + g_out.T)
    g_eig = evecs.T @ g_sym @ evecs

    # Daleckii-Krein / Loewner divided-difference matrix stays finite at repeated eigenvalues.
    diff_lam = evals[:, None] - evals[None, :]
    diff_phi = evals_clip[:, None] - evals_clip[None, :]
    close = jnp.abs(diff_lam) <= 1e-12
    safe_diff = jnp.where(close, jnp.ones_like(diff_lam), diff_lam)
    mid_lam = 0.5 * (evals[:, None] + evals[None, :])
    in_interior = (mid_lam > c_min) & (mid_lam < c_max)
    loewner = jnp.where(
        close,
        jnp.where(in_interior, jnp.ones_like(diff_lam), jnp.zeros_like(diff_lam)),
        diff_phi / safe_diff,
    )
    g_c = evecs @ (loewner * g_eig) @ evecs.T
    g_c = 0.5 * (g_c + g_c.T)

    diag_g = jnp.diag(g_eig)
    g_cmin = jnp.sum(jnp.where(evals < c_min, diag_g, jnp.zeros_like(diag_g)))
    g_cmax = jnp.sum(jnp.where(evals > c_max, diag_g, jnp.zeros_like(diag_g)))
    return g_c, g_cmin, g_cmax


_spectral_clip_spd.defvjp(_spectral_clip_spd_fwd, _spectral_clip_spd_bwd)


def project_spd_box(
    c_mat: Array,
    alpha: float | Array,
    beta: float | Array,
    *,
    allow_float32: bool = False,
) -> Array:
    """Euclidean spectral projection P_{K_C} onto [1/(2 sqrt(beta)) I, 2/sqrt(alpha) I]."""
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    c_arr = jnp.asarray(c_mat, dtype=dtype)
    if c_arr.ndim != 2 or int(c_arr.shape[0]) != int(c_arr.shape[1]) or int(c_arr.shape[0]) < 1:
        raise ValueError(f"c_mat must be a non-empty square 2D array, got shape {c_arr.shape}.")

    d_dim = int(c_arr.shape[0])
    alpha_arr = jnp.asarray(alpha, dtype=dtype).reshape(())
    beta_arr = jnp.asarray(beta, dtype=dtype).reshape(())
    bad = (
        jnp.any(~jnp.isfinite(c_arr))
        | ~jnp.isfinite(alpha_arr)
        | ~jnp.isfinite(beta_arr)
        | (alpha_arr <= 0.0)
        | (beta_arr < alpha_arr)
    )
    safe_alpha = jnp.where(
        jnp.isfinite(alpha_arr) & (alpha_arr > 0.0), alpha_arr, jnp.asarray(1.0, dtype)
    )
    safe_beta = jnp.where(jnp.isfinite(beta_arr) & (beta_arr >= safe_alpha), beta_arr, safe_alpha)
    c_sym = 0.5 * (c_arr + c_arr.T)
    safe_c = jnp.where(bad, jnp.eye(d_dim, dtype=dtype), c_sym)

    c_min = 1.0 / (2.0 * jnp.sqrt(safe_beta))
    c_max = 2.0 / jnp.sqrt(safe_alpha)
    c_proj = _spectral_clip_spd(safe_c, c_min, c_max)
    return jnp.where(bad | jnp.any(~jnp.isfinite(c_proj)), jnp.nan, c_proj)


def price_stl_gradient(
    m: Array,
    c_mat: Array,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    *,
    allow_float32: bool = False,
) -> tuple[Array, Array]:
    """Price-STL symmetric-root gradient estimator (Park et al., Section 4.2).

    G_Price-STL(m, C; xi) = (grad V(m + C xi) - C^{-1} xi, sym(grad^2 V(m + C xi) C) - C^{-1}).
    Hessians are computed with scan_jvp_jacobian inside lax.scan over the batch.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    m_arr = jnp.asarray(m, dtype=dtype)
    c_arr = jnp.asarray(c_mat, dtype=dtype)
    xi_arr = jnp.asarray(xi_batch, dtype=dtype)
    if m_arr.ndim != 1 or c_arr.shape != (m_arr.shape[0], m_arr.shape[0]):
        raise ValueError(f"Expected m (d,) and c_mat (d, d), got {m_arr.shape} and {c_arr.shape}.")
    if xi_arr.ndim != 2 or xi_arr.shape[1] != m_arr.shape[0] or int(xi_arr.shape[0]) < 1:
        raise ValueError(f"xi_batch must have shape (b>=1, {m_arr.shape[0]}), got {xi_arr.shape}.")

    d_dim = int(m_arr.shape[0])
    bad_in = (
        jnp.any(~jnp.isfinite(m_arr))
        | jnp.any(~jnp.isfinite(c_arr))
        | jnp.any(~jnp.isfinite(xi_arr))
    )
    safe_m = jnp.where(jnp.isfinite(m_arr), m_arr, jnp.zeros_like(m_arr))
    c_sym = 0.5 * (c_arr + c_arr.T)
    safe_c = jnp.where(jnp.isfinite(c_sym), c_sym, jnp.eye(d_dim, dtype=dtype))
    safe_xi = jnp.where(jnp.isfinite(xi_arr), xi_arr, jnp.zeros_like(xi_arr))
    c_inv = jnp.linalg.solve(safe_c, jnp.eye(d_dim, dtype=dtype))

    def _v_scalar(x: Array) -> Array:
        return jnp.asarray(v_fn(x), dtype=dtype).reshape(())

    grad_v = jax.grad(_v_scalar)

    def _sample_step(_carry: None, xi_i: Array) -> tuple[None, tuple[Array, Array]]:
        x_i = safe_m + safe_c @ xi_i
        g_v = grad_v(x_i)
        h_v = scan_jvp_jacobian(grad_v, x_i, allow_float32=allow_float32)
        hc = h_v @ safe_c
        g_m_i = g_v - c_inv @ xi_i
        g_c_i = 0.5 * (hc + hc.T) - c_inv
        return None, (g_m_i, g_c_i)

    _, (gm_all, gc_all) = lax.scan(_sample_step, None, safe_xi)
    gm = jnp.mean(gm_all, axis=0)
    gc = jnp.mean(gc_all, axis=0)
    bad_out = bad_in | jnp.any(~jnp.isfinite(gm)) | jnp.any(~jnp.isfinite(gc))
    return jnp.where(bad_out, jnp.nan, gm), jnp.where(bad_out, jnp.nan, gc)


def init_price_stl_state(
    m0: Any,
    c0: Any,
    *,
    alpha: float,
    beta: float,
    allow_float32: bool = False,
) -> PriceSTLState:
    """Validate and initialize Algorithm 3 Price-STL-proj state inside K_C."""
    require_float64(allow_float32=allow_float32)
    alpha_f = check_positive_scalar(alpha, "alpha")
    beta_f = check_positive_scalar(beta, "beta")
    if beta_f < alpha_f:
        raise ValueError(
            f"Smoothness beta ({beta_f}) must be >= strong convexity alpha ({alpha_f})."
        )
    m_np = check_finite_array(m0, "m0")
    c_np = check_finite_array(c0, "c0")
    if m_np.ndim != 1 or c_np.shape != (m_np.shape[0], m_np.shape[0]):
        raise ValueError(f"Expected m0 (d,) and c0 (d, d), got {m_np.shape} and {c_np.shape}.")
    dtype = jnp.float32 if allow_float32 else jnp.float64
    m_j = jnp.asarray(m_np, dtype=dtype)
    c_j = project_spd_box(
        jnp.asarray(c_np, dtype=dtype),
        alpha_f,
        beta_f,
        allow_float32=allow_float32,
    )
    return PriceSTLState(m=m_j, c_mat=c_j, v_m=m_j, v_c=c_j, y_m=m_j, y_c=c_j)


def price_stl_proj_step(
    state: PriceSTLState,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    *,
    alpha: float,
    beta: float,
    accelerated: bool = True,
    eta: float | None = None,
    s_param: float | None = None,
    allow_float32: bool = False,
) -> PriceSTLState:
    """One Algorithm 3 Price-STL-proj Gaussian variational inference step (Park et al., 2027).

    With default Theorem C.15 parameters s = sqrt(15 * kappa) and eta = 1 / (15 * beta):
        x_{k+1} = P_{K_C}(y_k - eta * g_k)
        v_{k+1} = P_{K_C}((1 - 1/s) v_k + (1/s) y_k - (1 / (alpha * s)) g_k)
        y_{k+1} = (x_{k+1} + (1/s) v_{k+1}) / (1 + 1/s).
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    alpha_f = check_positive_scalar(alpha, "alpha")
    beta_f = check_positive_scalar(beta, "beta")
    if beta_f < alpha_f:
        raise ValueError(
            f"Smoothness beta ({beta_f}) must be >= strong convexity alpha ({alpha_f})."
        )

    kappa = beta_f / alpha_f
    s_default = math.sqrt(15.0 * kappa)
    s_val = s_default if s_param is None else check_positive_scalar(s_param, "s_param")
    eta_val = (1.0 / (15.0 * beta_f)) if eta is None else check_positive_scalar(eta, "eta")

    g_m, g_c = price_stl_gradient(
        state.y_m,
        state.y_c,
        v_fn,
        xi_batch,
        allow_float32=allow_float32,
    )
    eta_j = jnp.asarray(eta_val, dtype=dtype)
    x_m_next = state.y_m - eta_j * g_m
    x_c_next = project_spd_box(
        state.y_c - eta_j * g_c,
        alpha_f,
        beta_f,
        allow_float32=allow_float32,
    )

    if accelerated:
        inv_s = jnp.asarray(1.0 / s_val, dtype=dtype)
        dual_step = jnp.asarray(1.0 / (alpha_f * s_val), dtype=dtype)
        v_m_next = (1.0 - inv_s) * state.v_m + inv_s * state.y_m - dual_step * g_m
        v_c_raw = (1.0 - inv_s) * state.v_c + inv_s * state.y_c - dual_step * g_c
        v_c_next = project_spd_box(v_c_raw, alpha_f, beta_f, allow_float32=allow_float32)
        y_m_next = (x_m_next + inv_s * v_m_next) / (1.0 + inv_s)
        y_c_next = (x_c_next + inv_s * v_c_next) / (1.0 + inv_s)
    else:
        v_m_next = x_m_next
        v_c_next = x_c_next
        y_m_next = x_m_next
        y_c_next = x_c_next

    return PriceSTLState(
        m=x_m_next,
        c_mat=x_c_next,
        v_m=v_m_next,
        v_c=v_c_next,
        y_m=y_m_next,
        y_c=y_c_next,
    )


def check_nesterov_batch_guard(
    dim: int,
    batch_size: int,
    *,
    estimator: str = "stl",
    accelerated: bool = True,
    strict: bool = True,
    practical_stl_scale: float = 1.0,
) -> NesterovBatchGuardReport:
    """Guard against Nesterov momentum blowup when Monte Carlo batch size b < O(d).

    Implements the Park et al. (ICLR 2027) Table 5 and Theorem C.15 safety rule:
    - First-order STL with Nesterov acceleration suffers severe variance amplification when
      b < O(d) (Table 5 reports ~132x worse KL gap on Banknote at b=64, d=1372 and ~17,800x
      worse KL gap on Sonar at b=8, d=208; Theorem C.15 proves sufficiency at b >= 8*d + 32).
    - Second-order Price-STL and Paired estimators require constant batch size b >= 16.

    When strict is True, raises ValueError on an unsafe accelerated batch configuration;
    when strict is False, returns a report with allowed=False.
    """
    require_float64()
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be a positive integer, got {dim!r}.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    scale = check_positive_scalar(practical_stl_scale, "practical_stl_scale")

    valid_estimators = {"stl", "price_stl", "paired", "fd"}
    est = estimator.lower().strip()
    if est not in valid_estimators:
        raise ValueError(f"estimator must be one of {sorted(valid_estimators)}, got {estimator!r}.")

    theoretical_stl = 8 * dim + 32
    if est == "stl":
        min_req = max(MIN_PRICE_STL_BATCH, math.ceil(scale * dim))
    elif est in {"price_stl", "paired"}:
        min_req = MIN_PRICE_STL_BATCH
    else:
        min_req = max(1, dim + 1)

    if not accelerated:
        return NesterovBatchGuardReport(
            estimator=est,
            dim=dim,
            batch_size=batch_size,
            min_required_batch=min_req,
            theoretical_stl_batch=theoretical_stl,
            accelerated=False,
            allowed=True,
            reason="Non-accelerated GVI step is exempt from Nesterov momentum variance blowup.",
        )

    if est == "stl" and batch_size < min_req:
        reason = (
            f"Refused Nesterov momentum on first-order STL GVI with batch_size={batch_size} "
            f"< O(d) threshold {min_req} for dim={dim} (Theorem C.15 floor: {theoretical_stl}). "
            "Park et al. (2027) Table 5 documents 132x (Banknote, b=64, d=1372) to 17,800x "
            "(Sonar, b=8, d=208) KL gap blowup under small-batch accelerated STL; either "
            "increase batch_size >= O(d), switch to Price-STL/Paired (b >= 16), or disable "
            "Nesterov acceleration."
        )
        if strict:
            raise ValueError(reason)
        return NesterovBatchGuardReport(
            estimator=est,
            dim=dim,
            batch_size=batch_size,
            min_required_batch=min_req,
            theoretical_stl_batch=theoretical_stl,
            accelerated=True,
            allowed=False,
            reason=reason,
        )

    if est in {"price_stl", "paired"} and batch_size < MIN_PRICE_STL_BATCH:
        reason = (
            f"Refused Nesterov momentum on {est} GVI with batch_size={batch_size} < "
            f"{MIN_PRICE_STL_BATCH} (Park et al., 2027 Section 4.2 requires b_Price >= 16)."
        )
        if strict:
            raise ValueError(reason)
        return NesterovBatchGuardReport(
            estimator=est,
            dim=dim,
            batch_size=batch_size,
            min_required_batch=min_req,
            theoretical_stl_batch=theoretical_stl,
            accelerated=True,
            allowed=False,
            reason=reason,
        )

    if est == "fd" and batch_size < min_req:
        reason = (
            f"Refused Nesterov momentum on finite-difference (fd) GVI with "
            f"batch_size={batch_size} < {min_req} (dim + 1 for dim={dim})."
        )
        if strict:
            raise ValueError(reason)
        return NesterovBatchGuardReport(
            estimator=est,
            dim=dim,
            batch_size=batch_size,
            min_required_batch=min_req,
            theoretical_stl_batch=theoretical_stl,
            accelerated=True,
            allowed=False,
            reason=reason,
        )

    return NesterovBatchGuardReport(
        estimator=est,
        dim=dim,
        batch_size=batch_size,
        min_required_batch=min_req,
        theoretical_stl_batch=theoretical_stl,
        accelerated=True,
        allowed=True,
        reason=(
            f"Approved accelerated {est} GVI with batch_size={batch_size} >= {min_req} (dim={dim})."
        ),
    )


__all__ = [
    "DEFAULT_LM_DELTA",
    "DEFAULT_LM_LAMBDA_MIN",
    "DEFAULT_PAL_D_MAX",
    "DEFAULT_PAL_GAMMA",
    "DEFAULT_PAL_LOG_EPS",
    "DEFAULT_PAL_TAU_C",
    "DEFAULT_PAL_TAU_D",
    "DEFAULT_PROX_MAX_ITERS",
    "MIN_PRICE_STL_BATCH",
    "NDArray",
    "NesterovBatchGuardReport",
    "NormalGradientAttenuationReport",
    "PALStepAux",
    "PALWeights",
    "PairedProxState",
    "PriceSTLState",
    "check_nesterov_batch_guard",
    "diagnose_normal_gradient_attenuation",
    "init_pal_weights",
    "init_price_stl_state",
    "paired_gvi_gradient",
    "paired_prox_cov_update",
    "paired_prox_gvi_step",
    "pal_loss",
    "pal_loss_with_aux",
    "pal_update_weights",
    "price_stl_gradient",
    "price_stl_proj_step",
    "project_spd_box",
    "yamashita_fukushima_lm_step",
    "yamashita_fukushima_project",
]
