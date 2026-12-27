"""Exterior confinement, 6-metric chaotic Jacobian audit, and hard-concrete L0 masks in FP64 JAX.

Implements Boussard, Debouchage & Saulus (ICLR 2027, arXiv:2609.37944, "Identifiability
Guarantees for Drivers and Dynamics of Delayed Physical Systems") transferred to mads-jax:

1. Exterior dissipative confinement-by-construction (Proposition 2 / Eq. 67):
   - confined_neural_rhs applies a C^1-smooth radial restoring dissipation strictly outside
     the safe radius r_safe while leaving interior trajectories exact to machine precision
     (zero perturbation for ||x - center|| <= r_safe).
   - compare_confinement_stability provides a negative-control rollout benchmark comparing
     unconfined blowup against confined long-horizon boundedness.

2. 6-metric chaotic Jacobian audit via sequential lax.scan forward-mode JVPs
   (scan_jvp_jacobian, banning triple-nested vmap around jvp):
   - Frobenius norm ||J||_F, spectral norm sigma_max(J), trace/divergence tr(J),
     symmetric strain norm ||0.5 (J + J^T)||_F, antisymmetric vorticity norm
     ||0.5 (J - J^T)||_F, and finite-time top Lyapunov proxy (instantaneous logarithmic
     norm at a point and Benettin tangent-vector FTLE along a trajectory).

3. Decoupled hard-concrete L0 driver mask (Louizos et al., 2018; Boussard et al., Section 3.6):
   - hard_concrete_l0_mask and closed-form expected complexity hard_concrete_l0_penalty.
   - compare_l0_vs_l1_driver_recovery demonstrating exact sparse support recovery without
     the active-weight shrinkage bias of L1 regularization (Figure 3).

Never mutates JAX global precision on import; all public host entry points enforce float64
via mads_jax._precision.require_float64 and reject non-finite inputs loudly.
"""

from __future__ import annotations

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
    adam_init,
    adam_step,
    check_finite_array,
    check_positive_scalar,
    safe_norm,
)
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian

NDArray = np.ndarray[Any, Any]

DEFAULT_HC_BETA: float = 0.33
DEFAULT_HC_GAMMA: float = -0.1
DEFAULT_HC_ZETA: float = 1.1
DEFAULT_HC_EPS: float = 1e-12
DEFAULT_TRANSITION_WIDTH: float = 1.0
DEFAULT_BLOWUP_THRESHOLD: float = 1e6


class PointJacobianMetrics(NamedTuple):
    """Six pointwise chaotic Jacobian diagnostics in strict FP64."""

    frobenius_norm: Array
    spectral_norm: Array
    trace_divergence: Array
    symmetric_strain_norm: Array
    antisymmetric_vorticity_norm: Array
    instantaneous_lyapunov_proxy: Array


@dataclass(frozen=True)
class ConfinementStabilityReport:
    """Negative-control stability comparison between unconfined and confined rollouts."""

    r_safe: float
    damping: float
    n_steps: int
    dt: float
    unconfined_max_radius: float
    confined_max_radius: float
    unconfined_final_radius: float
    confined_final_radius: float
    unconfined_diverged: bool
    confined_diverged: bool
    interior_steps_checked: int
    interior_max_abs_diff: float
    confinement_prevented_blowup: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        """Serialize stability comparison metrics to a JSON-compatible dictionary."""
        return {
            "r_safe": float(self.r_safe),
            "damping": float(self.damping),
            "n_steps": int(self.n_steps),
            "dt": float(self.dt),
            "unconfined_max_radius": float(self.unconfined_max_radius),
            "confined_max_radius": float(self.confined_max_radius),
            "unconfined_final_radius": float(self.unconfined_final_radius),
            "confined_final_radius": float(self.confined_final_radius),
            "unconfined_diverged": bool(self.unconfined_diverged),
            "confined_diverged": bool(self.confined_diverged),
            "interior_steps_checked": int(self.interior_steps_checked),
            "interior_max_abs_diff": float(self.interior_max_abs_diff),
            "confinement_prevented_blowup": bool(self.confinement_prevented_blowup),
        }


@dataclass(frozen=True)
class ChaoticJacobianAudit:
    """Trajectory-level 6-metric chaotic Jacobian audit report."""

    n_points: int
    dt: float
    mean_frobenius_norm: float
    max_frobenius_norm: float
    mean_spectral_norm: float
    max_spectral_norm: float
    mean_trace_divergence: float
    min_trace_divergence: float
    max_trace_divergence: float
    mean_symmetric_strain_norm: float
    mean_antisymmetric_vorticity_norm: float
    ftle_top_lyapunov: float
    mean_instantaneous_lyapunov_proxy: float
    max_orthogonality_residual: float

    def to_dict(self) -> dict[str, float | int]:
        """Serialize chaotic Jacobian audit metrics to a JSON-compatible dictionary."""
        return {
            "n_points": int(self.n_points),
            "dt": float(self.dt),
            "mean_frobenius_norm": float(self.mean_frobenius_norm),
            "max_frobenius_norm": float(self.max_frobenius_norm),
            "mean_spectral_norm": float(self.mean_spectral_norm),
            "max_spectral_norm": float(self.max_spectral_norm),
            "mean_trace_divergence": float(self.mean_trace_divergence),
            "min_trace_divergence": float(self.min_trace_divergence),
            "max_trace_divergence": float(self.max_trace_divergence),
            "mean_symmetric_strain_norm": float(self.mean_symmetric_strain_norm),
            "mean_antisymmetric_vorticity_norm": float(self.mean_antisymmetric_vorticity_norm),
            "ftle_top_lyapunov": float(self.ftle_top_lyapunov),
            "mean_instantaneous_lyapunov_proxy": float(self.mean_instantaneous_lyapunov_proxy),
            "max_orthogonality_residual": float(self.max_orthogonality_residual),
        }


@dataclass(frozen=True)
class L0VsL1ComparisonReport:
    """Comparison of decoupled hard-concrete L0 masking + refit against L1 regularization."""

    l0_shd: int
    l1_shd: int
    l0_active_weight_bias: float
    l1_active_weight_bias: float
    l0_mse: float
    l1_mse: float
    l0_shrinkage_ratio: float
    l1_shrinkage_ratio: float
    l0_beats_l1_on_bias: bool
    l0_beats_l1_on_mse: bool
    l0_weights: NDArray
    l1_weights: NDArray
    l0_mask: NDArray

    def to_dict(self) -> dict[str, float | int | bool]:
        """Serialize scalar comparison metrics to a JSON-compatible dictionary."""
        return {
            "l0_shd": int(self.l0_shd),
            "l1_shd": int(self.l1_shd),
            "l0_active_weight_bias": float(self.l0_active_weight_bias),
            "l1_active_weight_bias": float(self.l1_active_weight_bias),
            "l0_mse": float(self.l0_mse),
            "l1_mse": float(self.l1_mse),
            "l0_shrinkage_ratio": float(self.l0_shrinkage_ratio),
            "l1_shrinkage_ratio": float(self.l1_shrinkage_ratio),
            "l0_beats_l1_on_bias": bool(self.l0_beats_l1_on_bias),
            "l0_beats_l1_on_mse": bool(self.l0_beats_l1_on_mse),
        }


# ---------------------------------------------------------------------------
# Part 1: Exterior Dissipative Confinement-by-Construction (Boussard et al.)
# ---------------------------------------------------------------------------


def confined_neural_rhs(
    x: Array,
    rhs_fn: Callable[[Array], Array],
    *,
    r_safe: float | Array,
    damping: float | Array,
    center: Array | None = None,
    transition_width: float | Array = DEFAULT_TRANSITION_WIDTH,
    allow_float32: bool = False,
) -> Array:
    """Apply C^1-smooth radial exterior restoring dissipation strictly outside r_safe.

    For u = x - center and r = ||u||_2:
    - When r <= r_safe, returns rhs_fn(x) identically (zero perturbation to machine precision).
    - When r > r_safe, adds -damping * ((r - r_safe)^2 / (r - r_safe + delta)) * (u / r),
      which is C^1-smooth across r = r_safe and asymptotically linear (-damping * u) for
      large r, satisfying Khasminskii exterior dissipativity (Boussard et al., Prop. 2).

    Uses double-where guards so reverse-mode jax.grad is finite at u = 0, r = r_safe,
    interior points, and exterior points, while non-finite inputs propagate NaN loudly.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_arr = jnp.asarray(x, dtype=dtype)
    if x_arr.ndim != 1 or int(x_arr.shape[0]) < 1:
        raise ValueError(f"x must be a non-empty 1D array, got shape {x_arr.shape}.")

    zero_c = jnp.zeros_like(x_arr)
    c_arr = zero_c if center is None else jnp.asarray(center, dtype=dtype).reshape(-1)
    if c_arr.shape != x_arr.shape:
        raise ValueError(f"center shape {c_arr.shape} must match x shape {x_arr.shape}.")

    r_safe_arr = jnp.asarray(r_safe, dtype=dtype).reshape(())
    damp_arr = jnp.asarray(damping, dtype=dtype).reshape(())
    tw_arr = jnp.asarray(transition_width, dtype=dtype).reshape(())

    bad_in = (
        jnp.any(~jnp.isfinite(x_arr))
        | jnp.any(~jnp.isfinite(c_arr))
        | ~jnp.isfinite(r_safe_arr)
        | ~jnp.isfinite(damp_arr)
        | ~jnp.isfinite(tw_arr)
        | (r_safe_arr <= 0.0)
        | (damp_arr < 0.0)
        | (tw_arr <= 0.0)
    )
    safe_x = jnp.where(jnp.isfinite(x_arr), x_arr, jnp.zeros_like(x_arr))
    safe_c = jnp.where(jnp.isfinite(c_arr), c_arr, jnp.zeros_like(c_arr))
    safe_r_safe = jnp.where(
        jnp.isfinite(r_safe_arr) & (r_safe_arr > 0.0), r_safe_arr, jnp.asarray(1.0, dtype)
    )
    safe_damp = jnp.where(
        jnp.isfinite(damp_arr) & (damp_arr >= 0.0), damp_arr, jnp.asarray(0.0, dtype)
    )
    safe_tw = jnp.where(jnp.isfinite(tw_arr) & (tw_arr > 0.0), tw_arr, jnp.asarray(1.0, dtype))

    base_rhs = jnp.asarray(rhs_fn(safe_x), dtype=dtype)
    u = safe_x - safe_c
    radius = safe_norm(u)
    outside = radius > safe_r_safe

    # Double-where keeps both branches finite and C^1 at radius == r_safe and radius == 0.
    safe_excess = jnp.where(outside, radius - safe_r_safe, jnp.asarray(0.0, dtype))
    safe_radius = jnp.where(outside, radius, jnp.asarray(1.0, dtype))
    phi = (safe_excess * safe_excess) / (safe_excess + safe_tw)
    restoring = jnp.where(outside, -safe_damp * (phi / safe_radius) * u, jnp.zeros_like(u))

    out = base_rhs + restoring
    bad_out = bad_in | jnp.any(~jnp.isfinite(base_rhs)) | jnp.any(~jnp.isfinite(out))
    return jnp.where(bad_out, jnp.nan, out)


def make_confined_rhs(
    rhs_fn: Callable[[Array], Array],
    *,
    r_safe: float,
    damping: float,
    center: Array | None = None,
    transition_width: float = DEFAULT_TRANSITION_WIDTH,
    allow_float32: bool = False,
) -> Callable[[Array], Array]:
    """Return a confined RHS callable wrapping rhs_fn with exterior radial dissipation."""
    require_float64(allow_float32=allow_float32)
    r_safe_f = check_positive_scalar(r_safe, "r_safe")
    damp_f = float(damping)
    if not np.isfinite(damp_f) or damp_f < 0.0:
        raise ValueError(f"damping must be finite and >= 0, got {damping!r}.")
    tw_f = check_positive_scalar(transition_width, "transition_width")

    def _wrapped(x: Array) -> Array:
        return confined_neural_rhs(
            x,
            rhs_fn,
            r_safe=r_safe_f,
            damping=damp_f,
            center=center,
            transition_width=tw_f,
            allow_float32=allow_float32,
        )

    return _wrapped


def rk4_step_kernel(
    rhs_fn: Callable[[Array], Array],
    x: Array,
    dt: float | Array,
    *,
    allow_float32: bool = False,
) -> Array:
    """Single classical 4th-order Runge-Kutta step in strict FP64."""
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_arr = jnp.asarray(x, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype).reshape(())
    k1 = jnp.asarray(rhs_fn(x_arr), dtype=dtype)
    k2 = jnp.asarray(rhs_fn(x_arr + 0.5 * dt_arr * k1), dtype=dtype)
    k3 = jnp.asarray(rhs_fn(x_arr + 0.5 * dt_arr * k2), dtype=dtype)
    k4 = jnp.asarray(rhs_fn(x_arr + dt_arr * k3), dtype=dtype)
    x_next = x_arr + (dt_arr / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    bad = jnp.any(~jnp.isfinite(x_arr)) | ~jnp.isfinite(dt_arr) | jnp.any(~jnp.isfinite(x_next))
    return jnp.where(bad, jnp.nan, x_next)


def rk4_rollout_kernel(
    rhs_fn: Callable[[Array], Array],
    x0: Array,
    dt: float | Array,
    n_steps: int,
    *,
    allow_float32: bool = False,
) -> Array:
    """Roll out dx/dt = rhs_fn(x) for n_steps with RK4 via lax.scan, returning (n_steps+1, D)."""
    require_float64(allow_float32=allow_float32)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive int, got {n_steps!r}.")
    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_init = jnp.asarray(x0, dtype=dtype)

    def _step(carry: Array, _unused: None) -> tuple[Array, Array]:
        nxt = rk4_step_kernel(rhs_fn, carry, dt, allow_float32=allow_float32)
        return nxt, nxt

    _, traj_rest = lax.scan(_step, x_init, None, length=n_steps)
    return jnp.concatenate([x_init[None, :], traj_rest], axis=0)


def lorenz63_rhs(
    x: Array,
    *,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    allow_float32: bool = False,
) -> Array:
    """Canonical 3D chaotic Lorenz-63 vector field with constant divergence -(sigma+1+beta)."""
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_arr = jnp.asarray(x, dtype=dtype)
    if x_arr.shape != (3,):
        raise ValueError(f"lorenz63_rhs expects state of shape (3,), got {x_arr.shape}.")
    dx = sigma * (x_arr[1] - x_arr[0])
    dy = x_arr[0] * (rho - x_arr[2]) - x_arr[1]
    dz = x_arr[0] * x_arr[1] - beta * x_arr[2]
    return jnp.stack([dx, dy, dz])


def compare_confinement_stability(
    rhs_fn: Callable[[Array], Array],
    x0: Any,
    dt: float,
    n_steps: int,
    *,
    r_safe: float,
    damping: float,
    center: Any | None = None,
    transition_width: float = DEFAULT_TRANSITION_WIDTH,
    blowup_threshold: float = DEFAULT_BLOWUP_THRESHOLD,
    allow_float32: bool = False,
) -> ConfinementStabilityReport:
    """Negative control comparing unconfined vs exterior-confined rollout stability."""
    require_float64(allow_float32=allow_float32)
    dt_f = check_positive_scalar(dt, "dt")
    r_safe_f = check_positive_scalar(r_safe, "r_safe")
    damp_f = check_positive_scalar(damping, "damping")
    tw_f = check_positive_scalar(transition_width, "transition_width")
    thresh_f = check_positive_scalar(blowup_threshold, "blowup_threshold")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}.")

    x0_np = check_finite_array(x0, "x0")
    if x0_np.ndim != 1 or x0_np.shape[0] < 1:
        raise ValueError(f"x0 must be a non-empty 1D array, got shape {x0_np.shape}.")

    center_np = np.zeros_like(x0_np) if center is None else check_finite_array(center, "center")
    if center_np.shape != x0_np.shape:
        raise ValueError(f"center shape {center_np.shape} must match x0 shape {x0_np.shape}.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    x0_j = jnp.asarray(x0_np, dtype=dtype)
    center_j = jnp.asarray(center_np, dtype=dtype)

    confined_fn = make_confined_rhs(
        rhs_fn,
        r_safe=r_safe_f,
        damping=damp_f,
        center=center_j,
        transition_width=tw_f,
        allow_float32=allow_float32,
    )

    traj_un = np.asarray(
        rk4_rollout_kernel(rhs_fn, x0_j, dt_f, n_steps, allow_float32=allow_float32),
        dtype=np.float64,
    )
    traj_cf = np.asarray(
        rk4_rollout_kernel(confined_fn, x0_j, dt_f, n_steps, allow_float32=allow_float32),
        dtype=np.float64,
    )

    un_finite = bool(np.all(np.isfinite(traj_un)))
    cf_finite = bool(np.all(np.isfinite(traj_cf)))

    inf_rad = np.array([np.inf])
    rad_un = np.linalg.norm(traj_un - center_np[None, :], axis=-1) if un_finite else inf_rad
    rad_cf = np.linalg.norm(traj_cf - center_np[None, :], axis=-1) if cf_finite else inf_rad

    un_max = float(np.max(rad_un)) if un_finite else float("inf")
    cf_max = float(np.max(rad_cf)) if cf_finite else float("inf")
    un_fin = float(rad_un[-1]) if un_finite else float("inf")
    cf_fin = float(rad_cf[-1]) if cf_finite else float("inf")

    un_div = (not un_finite) or (un_max > thresh_f)
    cf_div = (not cf_finite) or (cf_max > thresh_f)

    # Measure bit/machine-precision parity strictly over the prefix inside r_safe.
    interior_count = 0
    interior_diff = 0.0
    for idx in range(traj_cf.shape[0]):
        if not (np.all(np.isfinite(traj_un[idx])) and np.all(np.isfinite(traj_cf[idx]))):
            break
        r_u = float(np.linalg.norm(traj_un[idx] - center_np))
        r_c = float(np.linalg.norm(traj_cf[idx] - center_np))
        if max(r_u, r_c) <= r_safe_f:
            interior_count += 1
            interior_diff = max(interior_diff, float(np.max(np.abs(traj_un[idx] - traj_cf[idx]))))
        else:
            break

    return ConfinementStabilityReport(
        r_safe=r_safe_f,
        damping=damp_f,
        n_steps=n_steps,
        dt=dt_f,
        unconfined_max_radius=un_max,
        confined_max_radius=cf_max,
        unconfined_final_radius=un_fin,
        confined_final_radius=cf_fin,
        unconfined_diverged=un_div,
        confined_diverged=cf_div,
        interior_steps_checked=interior_count,
        interior_max_abs_diff=interior_diff,
        confinement_prevented_blowup=bool(un_div and not cf_div),
    )


# ---------------------------------------------------------------------------
# Part 2: 6-Metric Chaotic Jacobian Audit via scan_jvp_jacobian
# ---------------------------------------------------------------------------


def point_jacobian_metrics(
    rhs_fn: Callable[[Array], Array],
    x: Array,
    *,
    allow_float32: bool = False,
) -> PointJacobianMetrics:
    """Compute all 6 pointwise Jacobian metrics via scan_jvp_jacobian in strict FP64.

    Metrics returned:
    1. frobenius_norm: ||J||_F
    2. spectral_norm: sigma_max(J)
    3. trace_divergence: tr(J)
    4. symmetric_strain_norm: ||0.5 (J + J^T)||_F
    5. antisymmetric_vorticity_norm: ||0.5 (J - J^T)||_F
    6. instantaneous_lyapunov_proxy: lambda_max(0.5 (J + J^T)) (logarithmic norm)

    Double-where guards with distinct-spectrum fallback matrices keep reverse-mode
    jax.grad finite even at zero Jacobian J = 0, while propagating NaN loudly.
    """
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_arr = jnp.asarray(x, dtype=dtype)
    if x_arr.ndim != 1 or int(x_arr.shape[0]) < 1:
        raise ValueError(f"x must be a non-empty 1D array, got shape {x_arr.shape}.")

    d_dim = int(x_arr.shape[0])
    jac = scan_jvp_jacobian(rhs_fn, x_arr, allow_float32=allow_float32)
    if jac.shape != (d_dim, d_dim):
        raise ValueError(f"rhs_fn must map R^{d_dim} -> R^{d_dim}, got Jacobian shape {jac.shape}.")

    bad = jnp.any(~jnp.isfinite(x_arr)) | jnp.any(~jnp.isfinite(jac))
    safe_j = jnp.where(jnp.isfinite(jac), jac, jnp.zeros_like(jac))
    strain = 0.5 * (safe_j + safe_j.T)
    vort = 0.5 * (safe_j - safe_j.T)

    frob = safe_norm(safe_j.reshape(-1))
    strain_norm = safe_norm(strain.reshape(-1))
    vort_norm = safe_norm(vort.reshape(-1))
    trace_val = jnp.trace(safe_j)

    # Distinct diagonal fallback prevents degenerate singular/eigenvalue NaNs in jax.grad.
    distinct_diag = jnp.diag(jnp.arange(1, d_dim + 1, dtype=dtype))
    j_is_zero = jnp.sum(safe_j * safe_j) <= 0.0
    safe_j_svd = jnp.where(j_is_zero, distinct_diag, safe_j)
    s_vals = jnp.linalg.svd(safe_j_svd, compute_uv=False)
    spec_norm = jnp.where(j_is_zero, jnp.asarray(0.0, dtype), s_vals[0])

    s_is_zero = jnp.sum(strain * strain) <= 0.0
    safe_s_eig = jnp.where(s_is_zero, distinct_diag, strain)
    eig_vals = jnp.linalg.eigvalsh(safe_s_eig)
    inst_lyap = jnp.where(s_is_zero, jnp.asarray(0.0, dtype), eig_vals[-1])

    return PointJacobianMetrics(
        frobenius_norm=jnp.where(bad, jnp.nan, frob),
        spectral_norm=jnp.where(bad, jnp.nan, spec_norm),
        trace_divergence=jnp.where(bad, jnp.nan, trace_val),
        symmetric_strain_norm=jnp.where(bad, jnp.nan, strain_norm),
        antisymmetric_vorticity_norm=jnp.where(bad, jnp.nan, vort_norm),
        instantaneous_lyapunov_proxy=jnp.where(bad, jnp.nan, inst_lyap),
    )


def benettin_ftle_kernel(
    rhs_fn: Callable[[Array], Array],
    trajectory: Array,
    dt: float | Array,
    v_init: Array | None = None,
    *,
    allow_float32: bool = False,
) -> Array:
    """Finite-time top Lyapunov exponent via Benettin RK4 tangent propagation in lax.scan."""
    require_float64(allow_float32=allow_float32)
    dtype = jnp.float32 if allow_float32 else jnp.float64
    traj = jnp.asarray(trajectory, dtype=dtype)
    if traj.ndim != 2 or int(traj.shape[0]) < 1 or int(traj.shape[1]) < 1:
        raise ValueError(f"trajectory must have shape (T>=1, D>=1), got {traj.shape}.")

    t_len, d_dim = int(traj.shape[0]), int(traj.shape[1])
    dt_arr = jnp.asarray(dt, dtype=dtype).reshape(())

    if v_init is None:
        v0_raw = jnp.ones((d_dim,), dtype=dtype) / jnp.sqrt(jnp.asarray(float(d_dim), dtype))
    else:
        v0_raw = jnp.asarray(v_init, dtype=dtype).reshape(-1)
        if v0_raw.shape != (d_dim,):
            raise ValueError(f"v_init must have shape ({d_dim},), got {v0_raw.shape}.")

    v0_norm = safe_norm(v0_raw)
    bad_in = (
        jnp.any(~jnp.isfinite(traj))
        | ~jnp.isfinite(dt_arr)
        | (dt_arr <= 0.0)
        | jnp.any(~jnp.isfinite(v0_raw))
        | (v0_norm <= 0.0)
    )
    safe_traj = jnp.where(jnp.isfinite(traj), traj, jnp.zeros_like(traj))
    safe_dt = jnp.where(jnp.isfinite(dt_arr) & (dt_arr > 0.0), dt_arr, jnp.asarray(1.0, dtype))
    safe_v0_denom = jnp.where(v0_norm > 0.0, v0_norm, jnp.asarray(1.0, dtype))
    v0_unit = jnp.where(
        v0_norm > 0.0,
        jnp.where(jnp.isfinite(v0_raw), v0_raw, jnp.zeros_like(v0_raw)) / safe_v0_denom,
        jnp.eye(1, d_dim, dtype=dtype)[0],
    )

    def _var_step(v_cur: Array, x_t: Array) -> tuple[Array, tuple[Array, Array]]:
        jac_t = scan_jvp_jacobian(rhs_fn, x_t, allow_float32=allow_float32)
        step_bad = jnp.any(~jnp.isfinite(jac_t))
        safe_j = jnp.where(jnp.isfinite(jac_t), jac_t, jnp.zeros_like(jac_t))
        # 4th-order RK4 variational propagator for dv/dt = J(x_t) v.
        k1 = safe_j @ v_cur
        k2 = safe_j @ (v_cur + 0.5 * safe_dt * k1)
        k3 = safe_j @ (v_cur + 0.5 * safe_dt * k2)
        k4 = safe_j @ (v_cur + safe_dt * k3)
        v_prop = v_cur + (safe_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        nrm = safe_norm(v_prop)
        is_pos = nrm > 0.0
        safe_nrm = jnp.where(is_pos, nrm, jnp.asarray(1.0, dtype))
        log_grow = jnp.where(is_pos, jnp.log(safe_nrm), jnp.asarray(0.0, dtype))
        v_next = jnp.where(is_pos, v_prop / safe_nrm, v_cur)
        return v_next, (log_grow, step_bad | ~is_pos)

    _, (log_grows, step_bads) = lax.scan(_var_step, v0_unit, safe_traj)
    ftle = jnp.sum(log_grows) / (jnp.asarray(float(t_len), dtype) * safe_dt)
    bad_out = bad_in | jnp.any(step_bads) | ~jnp.isfinite(ftle)
    return jnp.where(bad_out, jnp.nan, ftle)


def audit_chaotic_jacobians(
    rhs_fn: Callable[[Array], Array],
    trajectory: Any,
    dt: float,
    *,
    v_init: Any | None = None,
    allow_float32: bool = False,
) -> ChaoticJacobianAudit:
    """Run the full 6-metric chaotic Jacobian audit along a trajectory in strict FP64."""
    require_float64(allow_float32=allow_float32)
    dt_f = check_positive_scalar(dt, "dt")
    traj_np = check_finite_array(trajectory, "trajectory")
    if traj_np.ndim != 2 or traj_np.shape[0] < 1 or traj_np.shape[1] < 1:
        raise ValueError(f"trajectory must have shape (T>=1, D>=1), got {traj_np.shape}.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    traj_j = jnp.asarray(traj_np, dtype=dtype)
    v_j: Array | None = None
    if v_init is not None:
        v_np = check_finite_array(v_init, "v_init")
        if v_np.shape != (traj_np.shape[1],) or float(np.linalg.norm(v_np)) <= 0.0:
            raise ValueError(
                f"v_init must be non-zero with shape ({traj_np.shape[1]},), got {v_np.shape}."
            )
        v_j = jnp.asarray(v_np, dtype=dtype)

    def _scan_point(_carry: None, x_t: Array) -> tuple[None, PointJacobianMetrics]:
        return None, point_jacobian_metrics(rhs_fn, x_t, allow_float32=allow_float32)

    _, pts = lax.scan(_scan_point, None, traj_j)
    frob_np = check_finite_array(np.asarray(pts.frobenius_norm, dtype=np.float64), "frobenius")
    spec_np = check_finite_array(np.asarray(pts.spectral_norm, dtype=np.float64), "spectral")
    tr_np = check_finite_array(np.asarray(pts.trace_divergence, dtype=np.float64), "trace")
    st_np = check_finite_array(np.asarray(pts.symmetric_strain_norm, dtype=np.float64), "strain")
    vo_np = check_finite_array(
        np.asarray(pts.antisymmetric_vorticity_norm, dtype=np.float64), "vorticity"
    )
    inst_np = check_finite_array(
        np.asarray(pts.instantaneous_lyapunov_proxy, dtype=np.float64), "inst_lyapunov"
    )

    ftle_val = float(
        benettin_ftle_kernel(rhs_fn, traj_j, dt_f, v_init=v_j, allow_float32=allow_float32)
    )
    if not np.isfinite(ftle_val):
        raise ValueError("Non-finite finite-time Lyapunov exponent computed during Jacobian audit.")

    ortho_res = float(np.max(np.abs(frob_np * frob_np - st_np * st_np - vo_np * vo_np)))
    return ChaoticJacobianAudit(
        n_points=int(traj_np.shape[0]),
        dt=dt_f,
        mean_frobenius_norm=float(np.mean(frob_np)),
        max_frobenius_norm=float(np.max(frob_np)),
        mean_spectral_norm=float(np.mean(spec_np)),
        max_spectral_norm=float(np.max(spec_np)),
        mean_trace_divergence=float(np.mean(tr_np)),
        min_trace_divergence=float(np.min(tr_np)),
        max_trace_divergence=float(np.max(tr_np)),
        mean_symmetric_strain_norm=float(np.mean(st_np)),
        mean_antisymmetric_vorticity_norm=float(np.mean(vo_np)),
        ftle_top_lyapunov=ftle_val,
        mean_instantaneous_lyapunov_proxy=float(np.mean(inst_np)),
        max_orthogonality_residual=ortho_res,
    )


# ---------------------------------------------------------------------------
# Part 3: Decoupled Hard-Concrete L0 Driver Mask & L1 Shrinkage Comparison
# ---------------------------------------------------------------------------


def hard_concrete_l0_mask(
    log_alpha: Array,
    u_uniform: Array | None = None,
    *,
    beta: float = DEFAULT_HC_BETA,
    gamma_stretch: float = DEFAULT_HC_GAMMA,
    zeta_stretch: float = DEFAULT_HC_ZETA,
    deterministic: bool = False,
    hard_threshold: bool = False,
    eps: float = DEFAULT_HC_EPS,
    allow_float32: bool = False,
) -> Array:
    """Decoupled hard-concrete L0 gate mask (Louizos et al., 2018; Boussard et al., Sec. 3.6).

    In stochastic mode (deterministic=False), samples a stretched-and-clipped binary concrete
    gate from u_uniform in (0, 1). In deterministic mode, evaluates the clipped median gate
    sigmoid(log_alpha) * (zeta - gamma) + gamma, optionally thresholded at 0.5 for inference.
    """
    require_float64(allow_float32=allow_float32)
    beta_f = check_positive_scalar(beta, "beta")
    if not np.isfinite(gamma_stretch) or gamma_stretch >= 0.0:
        raise ValueError(f"gamma_stretch must be finite and < 0, got {gamma_stretch!r}.")
    if not np.isfinite(zeta_stretch) or zeta_stretch <= 1.0:
        raise ValueError(f"zeta_stretch must be finite and > 1, got {zeta_stretch!r}.")
    eps_f = check_positive_scalar(eps, "eps")
    if eps_f >= 0.5:
        raise ValueError(f"eps must be strictly less than 0.5, got {eps!r}.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    la = jnp.asarray(log_alpha, dtype=dtype)
    span = jnp.asarray(zeta_stretch - gamma_stretch, dtype=dtype)
    gam = jnp.asarray(gamma_stretch, dtype=dtype)

    if deterministic:
        bad = jnp.any(~jnp.isfinite(la))
        safe_la = jnp.where(jnp.isfinite(la), la, jnp.zeros_like(la))
        s_bar = jax.nn.sigmoid(safe_la) * span + gam
        z_soft = jnp.clip(s_bar, jnp.asarray(0.0, dtype), jnp.asarray(1.0, dtype))
        z_val = (
            jnp.where(z_soft >= 0.5, jnp.asarray(1.0, dtype), jnp.asarray(0.0, dtype))
            if hard_threshold
            else z_soft
        )
        return jnp.where(bad, jnp.nan, z_val)

    if u_uniform is None:
        raise ValueError("u_uniform must be provided when deterministic=False.")
    u_arr = jnp.asarray(u_uniform, dtype=dtype)
    if u_arr.shape != la.shape:
        raise ValueError(f"u_uniform shape {u_arr.shape} must match log_alpha shape {la.shape}.")

    bad = jnp.any(~jnp.isfinite(la)) | jnp.any(~jnp.isfinite(u_arr))
    safe_la = jnp.where(jnp.isfinite(la), la, jnp.zeros_like(la))
    safe_u = jnp.where(jnp.isfinite(u_arr), u_arr, jnp.full_like(u_arr, 0.5))
    u_clip = jnp.clip(safe_u, jnp.asarray(eps_f, dtype), jnp.asarray(1.0 - eps_f, dtype))
    logit_u = jnp.log(u_clip) - jnp.log(1.0 - u_clip)
    s_sample = jax.nn.sigmoid((logit_u + safe_la) / jnp.asarray(beta_f, dtype))
    s_bar = s_sample * span + gam
    z_out = jnp.clip(s_bar, jnp.asarray(0.0, dtype), jnp.asarray(1.0, dtype))
    return jnp.where(bad | jnp.any(~jnp.isfinite(z_out)), jnp.nan, z_out)


def hard_concrete_l0_penalty(
    log_alpha: Array,
    *,
    beta: float = DEFAULT_HC_BETA,
    gamma_stretch: float = DEFAULT_HC_GAMMA,
    zeta_stretch: float = DEFAULT_HC_ZETA,
    allow_float32: bool = False,
) -> Array:
    """Closed-form expected L0 norm sum_j P(z_j > 0) for hard-concrete gates."""
    require_float64(allow_float32=allow_float32)
    beta_f = check_positive_scalar(beta, "beta")
    if not np.isfinite(gamma_stretch) or gamma_stretch >= 0.0:
        raise ValueError(f"gamma_stretch must be finite and < 0, got {gamma_stretch!r}.")
    if not np.isfinite(zeta_stretch) or zeta_stretch <= 1.0:
        raise ValueError(f"zeta_stretch must be finite and > 1, got {zeta_stretch!r}.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    la = jnp.asarray(log_alpha, dtype=dtype)
    bad = jnp.any(~jnp.isfinite(la))
    safe_la = jnp.where(jnp.isfinite(la), la, jnp.zeros_like(la))
    offset = jnp.asarray(beta_f * float(np.log(-gamma_stretch / zeta_stretch)), dtype=dtype)
    expected_l0 = jnp.sum(jax.nn.sigmoid(safe_la - offset))
    return jnp.where(bad | ~jnp.isfinite(expected_l0), jnp.nan, expected_l0)


def compare_l0_vs_l1_driver_recovery(
    x_data: Any,
    y_target: Any,
    true_weights: Any,
    *,
    l0_penalty: float = 0.05,
    l1_penalty: float = 0.5,
    lr: float = 0.05,
    n_steps: int = 400,
    n_refit_steps: int = 150,
    n_mask_samples: int = 3,
    seed: int = 0,
    support_tol: float = 1e-2,
    allow_float32: bool = False,
) -> L0VsL1ComparisonReport:
    """Compare decoupled hard-concrete L0 masking + refit against L1 weight shrinkage.

    Reproduces the Boussard et al. (2027) Figure 3 mechanism: L1 regularization achieves
    sparsity only by shrinking active driver weights toward zero, whereas decoupled L0
    hard-concrete masking plus unpenalized post-mask fine-tuning recovers the exact
    support with negligible weight bias.
    """
    require_float64(allow_float32=allow_float32)
    l0_pen = check_positive_scalar(l0_penalty, "l0_penalty")
    l1_pen = check_positive_scalar(l1_penalty, "l1_penalty")
    lr_f = check_positive_scalar(lr, "lr")
    tol_f = check_positive_scalar(support_tol, "support_tol")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}.")
    if isinstance(n_refit_steps, bool) or not isinstance(n_refit_steps, int) or n_refit_steps < 1:
        raise ValueError(f"n_refit_steps must be a positive integer, got {n_refit_steps!r}.")
    if (
        isinstance(n_mask_samples, bool)
        or not isinstance(n_mask_samples, int)
        or n_mask_samples < 1
    ):
        raise ValueError(f"n_mask_samples must be a positive integer, got {n_mask_samples!r}.")

    x_np = check_finite_array(x_data, "x_data")
    y_np = check_finite_array(y_target, "y_target").reshape(-1)
    w_true_np = check_finite_array(true_weights, "true_weights").reshape(-1)
    if x_np.ndim != 2 or x_np.shape[0] < 1 or x_np.shape[1] != w_true_np.shape[0]:
        raise ValueError(
            f"x_data shape {x_np.shape} incompatible with true_weights shape {w_true_np.shape}."
        )
    if y_np.shape[0] != x_np.shape[0]:
        raise ValueError(f"y_target len {y_np.shape[0]} must match x_data rows {x_np.shape[0]}.")

    active_true = np.abs(w_true_np) > tol_f
    if not bool(np.any(active_true)):
        raise ValueError("true_weights must contain at least one active entry above support_tol.")

    dtype = jnp.float32 if allow_float32 else jnp.float64
    x_j = jnp.asarray(x_np, dtype=dtype)
    y_j = jnp.asarray(y_np, dtype=dtype)
    n_obs, d_dim = x_np.shape

    # 1. Exact proximal-gradient (ISTA) L1 regression.
    gram = (x_np.T @ x_np) / float(n_obs)
    lip = max(float(np.linalg.eigvalsh(gram)[-1]), 1e-6)
    ista_step = 0.9 / lip

    def _ista_body(w_cur: Array, _unused: None) -> tuple[Array, None]:
        resid = x_j @ w_cur - y_j
        grad_w = (x_j.T @ resid) / float(n_obs)
        u_w = w_cur - ista_step * grad_w
        thresh = ista_step * l1_pen
        w_next = jnp.sign(u_w) * jnp.maximum(jnp.abs(u_w) - thresh, jnp.asarray(0.0, dtype))
        return w_next, None

    w_l1_j, _ = lax.scan(_ista_body, jnp.zeros((d_dim,), dtype=dtype), None, length=n_steps)
    w_l1_np = np.asarray(w_l1_j, dtype=np.float64)

    # 2. Decoupled hard-concrete L0 masking + post-mask unpenalized refit.
    rng = np.random.default_rng(seed)
    u_draws = jnp.asarray(
        rng.uniform(0.01, 0.99, size=(n_steps, n_mask_samples, d_dim)),
        dtype=dtype,
    )

    def _l0_loss(params: tuple[Array, Array], u_step: Array) -> Array:
        w_p, la_p = params

        def _one_sample(u_s: Array) -> Array:
            mask = hard_concrete_l0_mask(la_p, u_s, allow_float32=allow_float32)
            pred = x_j @ (mask * w_p)
            return 0.5 * jnp.mean((pred - y_j) ** 2)

        data_losses = jax.vmap(_one_sample)(u_step)
        pen = hard_concrete_l0_penalty(la_p, allow_float32=allow_float32)
        return jnp.mean(data_losses) + jnp.asarray(l0_pen, dtype) * pen

    val_grad_l0 = jax.grad(_l0_loss)
    init_params = (jnp.zeros((d_dim,), dtype=dtype), jnp.full((d_dim,), 1.5, dtype=dtype))
    m0, v0 = adam_init(init_params)

    def _l0_step(
        carry: tuple[tuple[Array, Array], Any, Any, Array],
        u_step: Array,
    ) -> tuple[tuple[tuple[Array, Array], Any, Any, Array], None]:
        params, m_st, v_st, step_idx = carry
        grads = val_grad_l0(params, u_step)
        p_new, m_new, v_new = adam_step(params, grads, m_st, v_st, step_idx, lr_f)
        return (p_new, m_new, v_new, step_idx + 1.0), None

    (p_trained, _, _, _), _ = lax.scan(
        _l0_step, (init_params, m0, v0, jnp.asarray(0.0, dtype)), u_draws
    )
    w_pre, la_final = p_trained
    mask_j = hard_concrete_l0_mask(
        la_final,
        deterministic=True,
        hard_threshold=True,
        allow_float32=allow_float32,
    )

    # Unpenalized fine-tuning on the fixed binary support (Boussard et al., Appendix E.1).
    def _refit_loss(w_p: Array) -> Array:
        pred = x_j @ (mask_j * w_p)
        return 0.5 * jnp.mean((pred - y_j) ** 2)

    grad_refit = jax.grad(_refit_loss)
    rm0, rv0 = adam_init(w_pre)

    def _refit_step(
        carry: tuple[Array, Any, Any, Array],
        _unused: None,
    ) -> tuple[tuple[Array, Any, Any, Array], None]:
        w_cur, m_st, v_st, step_idx = carry
        g_w = grad_refit(w_cur)
        w_new, m_new, v_new = adam_step(w_cur, g_w, m_st, v_st, step_idx, lr_f)
        return (w_new, m_new, v_new, step_idx + 1.0), None

    (w_refit_j, _, _, _), _ = lax.scan(
        _refit_step, (w_pre, rm0, rv0, jnp.asarray(0.0, dtype)), None, length=n_refit_steps
    )
    mask_np = np.asarray(mask_j, dtype=np.float64)
    w_l0_np = np.asarray(mask_j * w_refit_j, dtype=np.float64)

    supp_l0 = mask_np >= 0.5
    supp_l1 = np.abs(w_l1_np) > tol_f
    l0_shd = int(np.sum(supp_l0 != active_true))
    l1_shd = int(np.sum(supp_l1 != active_true))

    l0_bias = float(np.linalg.norm(w_l0_np[active_true] - w_true_np[active_true]))
    l1_bias = float(np.linalg.norm(w_l1_np[active_true] - w_true_np[active_true]))
    l0_mse = float(np.mean((x_np @ w_l0_np - y_np) ** 2))
    l1_mse = float(np.mean((x_np @ w_l1_np - y_np) ** 2))
    l0_shrink = float(np.mean(np.abs(w_l0_np[active_true]) / np.abs(w_true_np[active_true])))
    l1_shrink = float(np.mean(np.abs(w_l1_np[active_true]) / np.abs(w_true_np[active_true])))

    return L0VsL1ComparisonReport(
        l0_shd=l0_shd,
        l1_shd=l1_shd,
        l0_active_weight_bias=l0_bias,
        l1_active_weight_bias=l1_bias,
        l0_mse=l0_mse,
        l1_mse=l1_mse,
        l0_shrinkage_ratio=l0_shrink,
        l1_shrinkage_ratio=l1_shrink,
        l0_beats_l1_on_bias=bool(l0_bias < l1_bias),
        l0_beats_l1_on_mse=bool(l0_mse < l1_mse),
        l0_weights=w_l0_np,
        l1_weights=w_l1_np,
        l0_mask=mask_np,
    )


__all__ = [
    "DEFAULT_BLOWUP_THRESHOLD",
    "DEFAULT_HC_BETA",
    "DEFAULT_HC_EPS",
    "DEFAULT_HC_GAMMA",
    "DEFAULT_HC_ZETA",
    "DEFAULT_TRANSITION_WIDTH",
    "ChaoticJacobianAudit",
    "ConfinementStabilityReport",
    "L0VsL1ComparisonReport",
    "NDArray",
    "PointJacobianMetrics",
    "audit_chaotic_jacobians",
    "benettin_ftle_kernel",
    "compare_confinement_stability",
    "compare_l0_vs_l1_driver_recovery",
    "confined_neural_rhs",
    "hard_concrete_l0_mask",
    "hard_concrete_l0_penalty",
    "lorenz63_rhs",
    "make_confined_rhs",
    "point_jacobian_metrics",
    "rk4_rollout_kernel",
    "rk4_step_kernel",
]
