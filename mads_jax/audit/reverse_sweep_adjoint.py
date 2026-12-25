"""Reverse-sweep local block adjoints for finite-depth nonlinear Gauss-Seidel solvers.

Implements Shu et al. (ICLR 2027, arXiv:2608.08559, "Differentiate the Solver, Not the
Equation: Reverse-Sweep Adjoints for Block Implicit Simulation") in strict FP64 JAX:
- 20-node (4x5 bipartite 2-color) nonlinear 3D spring-network block-implicit solver.
- Smooth (Eq. 13 / Appendix H) and hard step saturation with safe double-where gradients.
- State-dependent block Hessian with exact closed-form Stage-1 (gradient tangent) and
  Stage-2 (Hessian tangent, Eqs. 10-12) reverse-sweep jax.custom_vjp (zero global
  matrix assembly, 9 float64 = 72 bytes replay buffer per vertex per sweep).
- Three planted-defect toggles matching Section 3.5 / Table 2:
  (1) omit_saturation_jac,
  (2) omit_state_hessian_tangent,
  (3) asymmetric_validity_gate.
- certify_k1_adjoint(...) gate verifying forward parity (< 1e-15), K=1 custom-VJP vs
  unrolled jax.grad parity (< 1e-14), and equation-level IFT discrepancy at finite K.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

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

DEFAULT_N_ROWS: int = 4
DEFAULT_N_COLS: int = 5
DEFAULT_MASS_EFF: float = 25.0
DEFAULT_REG_TAU: float = 1e-6
DEFAULT_SAT_C: float = 0.1
DEFAULT_SAT_EPS: float = 1e-12
DEFAULT_REST_SPACING: float = 1.0
DEFAULT_GATE_THRESHOLD: float = 0.85


@dataclass(frozen=True)
class VBDConfig:
    """Static configuration for the 20-node nonlinear Gauss-Seidel block solver."""

    n_rows: int = DEFAULT_N_ROWS
    n_cols: int = DEFAULT_N_COLS
    num_sweeps: int = 1
    mass_eff: float = DEFAULT_MASS_EFF
    reg_tau: float = DEFAULT_REG_TAU
    sat_c: float = DEFAULT_SAT_C
    sat_eps: float = DEFAULT_SAT_EPS
    sat_mode: str = "smooth"
    rest_spacing: float = DEFAULT_REST_SPACING
    omit_saturation_jac: bool = False
    omit_state_hessian_tangent: bool = False
    asymmetric_validity_gate: bool = False
    gate_threshold: float = DEFAULT_GATE_THRESHOLD

    def validate(self) -> None:
        """Validate scalar solver hyperparameters."""
        if self.n_rows < 2 or self.n_cols < 2:
            raise ValueError(f"Grid must be at least 2x2, got {self.n_rows}x{self.n_cols}.")
        if self.num_sweeps < 1:
            raise ValueError(f"num_sweeps must be >= 1, got {self.num_sweeps}.")
        check_positive_scalar(self.mass_eff, "mass_eff")
        check_positive_scalar(self.reg_tau, "reg_tau")
        check_positive_scalar(self.sat_c, "sat_c")
        check_positive_scalar(self.sat_eps, "sat_eps")
        check_positive_scalar(self.rest_spacing, "rest_spacing")
        if self.sat_mode not in ("smooth", "hard"):
            raise ValueError(f"sat_mode must be 'smooth' or 'hard', got {self.sat_mode!r}.")
        if not np.isfinite(self.gate_threshold) or self.gate_threshold < 0.0:
            raise ValueError(
                f"gate_threshold must be finite and >= 0, got {self.gate_threshold!r}."
            )


@dataclass(frozen=True)
class K1AdjointCertResult:
    """Structured output of the finite-depth adjoint certification gate."""

    num_sweeps: int
    sat_mode: str
    defects: dict[str, bool]
    forward_rel_diff: float
    rel_err_x0: float
    rel_err_y: float
    rel_err_mu: float
    rel_err_lam: float
    max_custom_rel_err: float
    max_param_rel_err: float
    ift_rel_err_y: float
    ift_rel_err_mu: float
    ift_rel_err_lam: float
    max_ift_param_rel_err: float
    stationarity_residual_norm: float
    replay_bytes_per_vertex_per_sweep: int
    forward_tol: float
    grad_tol: float
    passed: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert certification result into a JSON-serializable dictionary."""
        return {
            "num_sweeps": int(self.num_sweeps),
            "sat_mode": str(self.sat_mode),
            "defects": {k: bool(v) for k, v in self.defects.items()},
            "forward_rel_diff": float(self.forward_rel_diff),
            "rel_err_x0": float(self.rel_err_x0),
            "rel_err_y": float(self.rel_err_y),
            "rel_err_mu": float(self.rel_err_mu),
            "rel_err_lam": float(self.rel_err_lam),
            "max_custom_rel_err": float(self.max_custom_rel_err),
            "max_param_rel_err": float(self.max_param_rel_err),
            "ift_rel_err_y": float(self.ift_rel_err_y),
            "ift_rel_err_mu": float(self.ift_rel_err_mu),
            "ift_rel_err_lam": float(self.ift_rel_err_lam),
            "max_ift_param_rel_err": float(self.max_ift_param_rel_err),
            "stationarity_residual_norm": float(self.stationarity_residual_norm),
            "replay_bytes_per_vertex_per_sweep": int(self.replay_bytes_per_vertex_per_sweep),
            "forward_tol": float(self.forward_tol),
            "grad_tol": float(self.grad_tol),
            "passed": bool(self.passed),
            "failure_reasons": list(self.failure_reasons),
        }


def _build_grid_topology(
    n_rows: int,
    n_cols: int,
    rest_spacing: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Construct static bipartite 2-color grid topology for n_rows x n_cols nodes."""
    n_nodes = n_rows * n_cols
    rest_pos = np.zeros((n_nodes, 3), dtype=np.float64)
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            rest_pos[idx, 0] = float(r) * rest_spacing
            rest_pos[idx, 1] = float(c) * rest_spacing
            rest_pos[idx, 2] = 0.0

    nbr_idx = np.zeros((n_nodes, 4), dtype=np.int32)
    nbr_mask = np.zeros((n_nodes, 4), dtype=np.float64)
    rest_vecs = np.zeros((n_nodes, 4, 3), dtype=np.float64)
    color0_list: list[int] = []
    color1_list: list[int] = []

    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            if (r + c) % 2 == 0:
                color0_list.append(idx)
            else:
                color1_list.append(idx)
            for slot, (dr, dc) in enumerate(offsets):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n_rows and 0 <= nc < n_cols:
                    jdx = nr * n_cols + nc
                    nbr_idx[idx, slot] = jdx
                    nbr_mask[idx, slot] = 1.0
                    rest_vecs[idx, slot] = rest_pos[idx] - rest_pos[jdx]
                else:
                    nbr_idx[idx, slot] = idx
                    nbr_mask[idx, slot] = 0.0
                    rest_vecs[idx, slot] = 0.0

    return (
        jnp.asarray(nbr_idx, dtype=jnp.int32),
        jnp.asarray(nbr_mask, dtype=jnp.float64),
        jnp.asarray(rest_vecs, dtype=jnp.float64),
        jnp.asarray(color0_list, dtype=jnp.int32),
        jnp.asarray(color1_list, dtype=jnp.int32),
    )


def make_default_problem(
    seed: int = 2027,
    n_rows: int = DEFAULT_N_ROWS,
    n_cols: int = DEFAULT_N_COLS,
    rest_spacing: float = DEFAULT_REST_SPACING,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float, float, np.ndarray[Any, Any]]:
    """Build a deterministic 20-node compressed-to-relaxed benchmark state.

    Initial positions x0 start compressed (stretch ratio ~0.78 < 0.85) with smooth 3D
    perturbations so that at K=1:
      - raw block Newton steps exceed sat_c = 0.1 (engaging step saturation),
      - quartic spring nonlinearity lambda = 4.0 engages Stage-2 Hessian tangents,
      - compressed edges cross gate_threshold = 0.85 (engaging Defect iii),
    while the inertial target y pulls the equilibrium toward relaxed stretch ratios > 0.95
    so large K converges cleanly with residual < 1e-10 and all three defect errors shrink.
    """
    require_float64()
    rng = np.random.default_rng(seed)
    n_nodes = n_rows * n_cols
    rest_pos = np.zeros((n_nodes, 3), dtype=np.float64)
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            rest_pos[idx, 0] = float(r) * rest_spacing
            rest_pos[idx, 1] = float(c) * rest_spacing
            rest_pos[idx, 2] = 0.0

    center = np.mean(rest_pos, axis=0, keepdims=True)
    x0 = center + 0.78 * (rest_pos - center) + 0.06 * rng.standard_normal((n_nodes, 3))
    y = center + 1.06 * (rest_pos - center) + 0.22 * rng.standard_normal((n_nodes, 3))
    y[:, 2] += 0.28 * np.sin(0.9 * rest_pos[:, 0] + 0.7 * rest_pos[:, 1])
    target = center + 1.02 * (rest_pos - center) + 0.12 * rng.standard_normal((n_nodes, 3))
    mu = 2.0
    lam = 4.0
    return x0, y, mu, lam, target


def _pack_sym3(h_mat: Array) -> Array:
    """Pack symmetric (..., 3, 3) blocks into 6 independent float64 entries."""
    return jnp.stack(
        [
            h_mat[..., 0, 0],
            h_mat[..., 0, 1],
            h_mat[..., 0, 2],
            h_mat[..., 1, 1],
            h_mat[..., 1, 2],
            h_mat[..., 2, 2],
        ],
        axis=-1,
    )


def _unpack_sym3(h6: Array) -> Array:
    """Unpack 6 independent float64 entries into symmetric (..., 3, 3) blocks."""
    row0 = jnp.stack([h6[..., 0], h6[..., 1], h6[..., 2]], axis=-1)
    row1 = jnp.stack([h6[..., 1], h6[..., 3], h6[..., 4]], axis=-1)
    row2 = jnp.stack([h6[..., 2], h6[..., 4], h6[..., 5]], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def saturate_step(u: Array, sat_c: float, sat_eps: float, sat_mode: str) -> Array:
    """Apply smooth (Shu et al. Eq. 13) or hard ball step saturation with safe double-where."""
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    if sat_mode == "smooth":
        r = safe_norm(u_arr, axis=-1, keepdims=True)
        return u_arr * (sat_c / (r + sat_c + sat_eps))
    if sat_mode == "hard":
        r_sq = jnp.sum(u_arr * u_arr, axis=-1, keepdims=True)
        is_clipped = r_sq > (sat_c * sat_c)
        safe_r_sq = jnp.where(is_clipped, r_sq, jnp.ones_like(r_sq))
        safe_r = jnp.sqrt(safe_r_sq)
        return jnp.where(is_clipped, u_arr * (sat_c / safe_r), u_arr)
    raise ValueError(f"Unsupported sat_mode: {sat_mode!r}")


def invert_smooth_saturation(dx_sat: Array, sat_c: float, sat_eps: float) -> Array:
    """Invert smooth step saturation exactly (Appendix H) to recover raw Newton step."""
    y_norm = safe_norm(dx_sat, axis=-1, keepdims=True)
    raw_denom = sat_c - y_norm
    # Preserve NaN loudness while preventing zero-division under extreme overflow inputs.
    denom = jnp.where(
        jnp.isfinite(raw_denom),
        jnp.maximum(raw_denom, 1e-300),
        jnp.nan,
    )
    return dx_sat * ((sat_c + sat_eps) / denom)


def apply_saturation_jacobian(
    v: Array,
    dx_raw: Array,
    dx_sat: Array,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
) -> Array:
    """Apply exact symmetric saturation Jacobian J_sat(dx_raw)^T v (Eq. 13 / hard ball)."""
    if sat_mode == "smooth":
        r_sq = jnp.sum(dx_raw * dx_raw, axis=-1)
        is_zero = r_sq <= 0.0
        safe_r = jnp.sqrt(jnp.where(is_zero, jnp.ones_like(r_sq), r_sq))
        r = jnp.where(is_zero, jnp.zeros_like(r_sq), safe_r)
        s = sat_c / (r + sat_c + sat_eps)
        coeff = jnp.where(is_zero, jnp.zeros_like(r_sq), 1.0 / (sat_c * safe_r))
        dot_dx_v = jnp.sum(dx_sat * v, axis=-1)
        return s[..., None] * v - (coeff * dot_dx_v)[..., None] * dx_sat
    if sat_mode == "hard":
        r_sq = jnp.sum(dx_raw * dx_raw, axis=-1)
        is_clipped = r_sq > (sat_c * sat_c)
        safe_r_sq = jnp.where(is_clipped, r_sq, jnp.ones_like(r_sq))
        safe_r = jnp.sqrt(safe_r_sq)
        dot_u_v = jnp.sum(dx_raw * v, axis=-1)
        proj = (sat_c / safe_r)[..., None] * (v - (dot_u_v / safe_r_sq)[..., None] * dx_raw)
        return jnp.where(is_clipped[..., None], proj, v)
    raise ValueError(f"Unsupported sat_mode: {sat_mode!r}")


def _color_forward_step(
    x: Array,
    y: Array,
    mu: Array,
    lam: Array,
    color_nodes: Array,
    nbr_idx: Array,
    nbr_mask: Array,
    rest_vecs: Array,
    mass_eff: float,
    reg_tau: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
) -> tuple[Array, Array, Array]:
    """Execute one parallel color-class block-implicit Gauss-Seidel update."""
    xi = x[color_nodes]  # (C, 3)
    yi = y[color_nodes]  # (C, 3)
    nbrs = nbr_idx[color_nodes]  # (C, 4)
    mask = nbr_mask[color_nodes]  # (C, 4)
    d_rest = rest_vecs[color_nodes]  # (C, 4, 3)

    xj = x[nbrs]  # (C, 4, 3)
    d = xi[:, None, :] - xj  # (C, 4, 3)
    d_sq = jnp.sum(d * d, axis=-1)  # (C, 4)

    # Edge force: f_e(d) = mu * (d - d_rest) + lam * ||d||^2 * d
    f_edge = mu * (d - d_rest) + (lam * d_sq)[:, :, None] * d  # (C, 4, 3)
    g_i = mass_eff * (xi - yi) + jnp.sum(mask[:, :, None] * f_edge, axis=1)  # (C, 3)

    # Edge Hessian: K_e(d) = (mu + lam * ||d||^2) I_3 + 2 * lam * d d^T
    eye3 = jnp.eye(3, dtype=jnp.float64)[None, None, :, :]
    outer_dd = d[:, :, :, None] * d[:, :, None, :]  # (C, 4, 3, 3)
    k_edge = (mu + lam * d_sq)[:, :, None, None] * eye3 + 2.0 * lam * outer_dd
    h_i = (mass_eff + reg_tau) * jnp.eye(3, dtype=jnp.float64)[None, :, :] + jnp.sum(
        mask[:, :, None, None] * k_edge, axis=1
    )  # (C, 3, 3)

    # Constant-size 3x3 local solve: H_i dx_raw = -g_i
    dx_raw = jnp.linalg.solve(h_i, (-g_i)[..., None])[..., 0]  # (C, 3)
    dx_sat = saturate_step(dx_raw, sat_c, sat_eps, sat_mode)  # (C, 3)

    x_next = x.at[color_nodes].add(dx_sat)
    # 9 float64 = 72 bytes per vertex per sweep: 3 for step + 6 symmetric Hessian entries.
    rec_dx = dx_sat if sat_mode == "smooth" else dx_raw
    rec_h6 = _pack_sym3(h_i)
    return x_next, rec_dx, rec_h6


def _color_reverse_step(
    x_post: Array,
    x_bar: Array,
    y_bar: Array,
    mu_bar: Array,
    lam_bar: Array,
    mu: Array,
    lam: Array,
    rec_dx: Array,
    rec_h6: Array,
    color_nodes: Array,
    nbr_idx: Array,
    nbr_mask: Array,
    rest_vecs: Array,
    mass_eff: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
    omit_saturation_jac: bool,
    omit_state_hessian_tangent: bool,
    asymmetric_validity_gate: bool,
    gate_threshold: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Execute one reverse-sweep local block VJP (Shu et al. Eqs. 8-13 & Appendix H)."""
    if sat_mode == "smooth":
        dx_sat = rec_dx
        dx_raw = invert_smooth_saturation(dx_sat, sat_c, sat_eps)
    else:
        dx_raw = rec_dx
        dx_sat = saturate_step(dx_raw, sat_c, sat_eps, sat_mode)

    # Undo forward update to reconstruct the exact local linearization state x_pre.
    x_pre = x_post.at[color_nodes].add(-dx_sat)
    h_i = _unpack_sym3(rec_h6)  # (C, 3, 3)

    # Incoming adjoint x_bar^+ for this color (identity branch retains untransformed x_bar).
    x_bar_plus = x_bar[color_nodes]  # (C, 3)

    # Defect (i): omit rank-one saturation Jacobian Eq. (13).
    if omit_saturation_jac:
        u_bar = x_bar_plus
    else:
        u_bar = apply_saturation_jacobian(x_bar_plus, dx_raw, dx_sat, sat_c, sat_eps, sat_mode)

    # Constant-size 3x3 local adjoint solve: H_i^T p_i = u_bar (H_i is symmetric).
    p_i = jnp.linalg.solve(h_i, u_bar[..., None])[..., 0]  # (C, 3)

    # Recompute local edge geometry at x_pre for Stage-1 and Stage-2 contractions.
    xi = x_pre[color_nodes]  # (C, 3)
    nbrs = nbr_idx[color_nodes]  # (C, 4)
    mask = nbr_mask[color_nodes]  # (C, 4)
    d_rest = rest_vecs[color_nodes]  # (C, 4, 3)
    xj = x_pre[nbrs]  # (C, 4, 3)
    d = xi[:, None, :] - xj  # (C, 4, 3)
    d_sq = jnp.sum(d * d, axis=-1)  # (C, 4)

    p_exp = p_i[:, None, :]  # (C, 1, 3)
    u_exp = dx_raw[:, None, :]  # (C, 1, 3)
    p_dot_d = jnp.sum(p_exp * d, axis=-1)  # (C, 4)
    p_dot_u = jnp.sum(p_i * dx_raw, axis=-1)[:, None]  # (C, 1)
    d_dot_u = jnp.sum(d * u_exp, axis=-1)  # (C, 4)

    # Stage-1 (gradient tangent): K_e(d) p_i
    ke_p = (mu + lam * d_sq)[:, :, None] * p_exp + (2.0 * lam * p_dot_d)[:, :, None] * d

    # Stage-2 (Hessian tangent Eq. 11): grad_d [p_i^T K_e(d) dx_raw]
    stage2_vec = (
        2.0
        * lam
        * (p_dot_u[:, :, None] * d + d_dot_u[:, :, None] * p_exp + p_dot_d[:, :, None] * u_exp)
    )

    # Defect (iii): asymmetric validity gate disabling Stage-2 on compressed springs.
    if asymmetric_validity_gate:
        rest_len_sq = jnp.sum(d_rest * d_rest, axis=-1)
        valid_slot = mask > 0.5
        safe_rest_len = jnp.sqrt(jnp.where(valid_slot, rest_len_sq, jnp.ones_like(rest_len_sq)))
        pos_d = valid_slot & (d_sq > 0.0)
        safe_d_sq = jnp.where(pos_d, d_sq, jnp.ones_like(d_sq))
        curr_len = jnp.where(pos_d, jnp.sqrt(safe_d_sq), jnp.zeros_like(d_sq))
        stretch_ratio = curr_len / safe_rest_len
        gate_mask = mask * jnp.where(stretch_ratio > gate_threshold, 1.0, 0.0)
    else:
        gate_mask = mask

    # Defect (ii): drop Stage-2 Hessian-tangent term from the state adjoint only.
    state_s2_mask = jnp.zeros_like(mask) if omit_state_hessian_tangent else gate_mask

    edge_flux = mask[:, :, None] * ke_p + state_s2_mask[:, :, None] * stage2_vec  # (C, 4, 3)

    # Self implicit update (direct identity branch x_bar_plus is already stored in x_bar).
    self_delta = -mass_eff * p_i - jnp.sum(edge_flux, axis=1)  # (C, 3)
    x_bar = x_bar.at[color_nodes].add(self_delta)
    # Scatter to opposite-color neighbors (invalid slots have edge_flux == 0).
    x_bar = x_bar.at[nbrs.reshape(-1)].add(edge_flux.reshape(-1, 3))

    # Inertial target adjoint: d g_i / d y_i = -mass_eff I => y_bar += +mass_eff p_i.
    y_bar = y_bar.at[color_nodes].add(mass_eff * p_i)

    # Material parameter adjoints Eq. (12): Stage-1 + Stage-2 contractions using dx_raw.
    param_s2_mask = gate_mask
    mu_stage1 = jnp.sum(mask * jnp.sum(p_exp * (d - d_rest), axis=-1))
    mu_stage2 = jnp.sum(param_s2_mask * p_dot_u)
    mu_bar = mu_bar - (mu_stage1 + mu_stage2)

    lam_stage1 = jnp.sum(mask * d_sq * p_dot_d)
    lam_stage2 = jnp.sum(param_s2_mask * (d_sq * p_dot_u + 2.0 * p_dot_d * d_dot_u))
    lam_bar = lam_bar - (lam_stage1 + lam_stage2)

    return x_pre, x_bar, y_bar, mu_bar, lam_bar


def _forward_sweeps_with_tape(
    x0: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int,
    n_cols: int,
    num_sweeps: int,
    mass_eff: float,
    reg_tau: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
    rest_spacing: float,
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Run K forward 2-color sweeps and return (x_final, replay_tape)."""
    nbr_idx, nbr_mask, rest_vecs, color0, color1 = _build_grid_topology(
        n_rows, n_cols, rest_spacing
    )

    def _sweep(x_curr: Array, _unused: None) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        x_mid, dx_c0, h_c0 = _color_forward_step(
            x_curr,
            y,
            mu,
            lam,
            color0,
            nbr_idx,
            nbr_mask,
            rest_vecs,
            mass_eff,
            reg_tau,
            sat_c,
            sat_eps,
            sat_mode,
        )
        x_next, dx_c1, h_c1 = _color_forward_step(
            x_mid,
            y,
            mu,
            lam,
            color1,
            nbr_idx,
            nbr_mask,
            rest_vecs,
            mass_eff,
            reg_tau,
            sat_c,
            sat_eps,
            sat_mode,
        )
        return x_next, (dx_c0, h_c0, dx_c1, h_c1)

    x_final, tape = lax.scan(_sweep, jnp.asarray(x0, dtype=jnp.float64), None, length=num_sweeps)
    return x_final, tape


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(4, 17)))
def _solve_vbd_custom_vjp_impl(
    x0: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int,
    n_cols: int,
    num_sweeps: int,
    mass_eff: float,
    reg_tau: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
    rest_spacing: float,
    omit_saturation_jac: bool,
    omit_state_hessian_tangent: bool,
    asymmetric_validity_gate: bool,
    gate_threshold: float,
) -> Array:
    """Internal 17-positional-arg custom_vjp kernel (always called positionally)."""
    del omit_saturation_jac, omit_state_hessian_tangent, asymmetric_validity_gate, gate_threshold
    x_final, _ = _forward_sweeps_with_tape(
        jnp.asarray(x0, dtype=jnp.float64),
        jnp.asarray(y, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(lam, dtype=jnp.float64),
        n_rows,
        n_cols,
        num_sweeps,
        mass_eff,
        reg_tau,
        sat_c,
        sat_eps,
        sat_mode,
        rest_spacing,
    )
    return x_final


def _vbd_fwd(
    x0: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int,
    n_cols: int,
    num_sweeps: int,
    mass_eff: float,
    reg_tau: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
    rest_spacing: float,
    omit_saturation_jac: bool,
    omit_state_hessian_tangent: bool,
    asymmetric_validity_gate: bool,
    gate_threshold: float,
) -> tuple[Array, tuple[Array, Array, Array, Array, Array, Array, Array]]:
    del omit_saturation_jac, omit_state_hessian_tangent, asymmetric_validity_gate, gate_threshold
    x0_f = jnp.asarray(x0, dtype=jnp.float64)
    y_f = jnp.asarray(y, dtype=jnp.float64)
    mu_f = jnp.asarray(mu, dtype=jnp.float64)
    lam_f = jnp.asarray(lam, dtype=jnp.float64)
    x_final, (dx_c0, h_c0, dx_c1, h_c1) = _forward_sweeps_with_tape(
        x0_f,
        y_f,
        mu_f,
        lam_f,
        n_rows,
        n_cols,
        num_sweeps,
        mass_eff,
        reg_tau,
        sat_c,
        sat_eps,
        sat_mode,
        rest_spacing,
    )
    return x_final, (x_final, mu_f, lam_f, dx_c0, h_c0, dx_c1, h_c1)


def _vbd_bwd(
    n_rows: int,
    n_cols: int,
    num_sweeps: int,
    mass_eff: float,
    reg_tau: float,
    sat_c: float,
    sat_eps: float,
    sat_mode: str,
    rest_spacing: float,
    omit_saturation_jac: bool,
    omit_state_hessian_tangent: bool,
    asymmetric_validity_gate: bool,
    gate_threshold: float,
    res: tuple[Array, Array, Array, Array, Array, Array, Array],
    x_bar_out: Array,
) -> tuple[Array, Array, Array, Array]:
    del num_sweeps, reg_tau  # Carried by tape leading dimension and packed H_i blocks.
    x_final, mu_f, lam_f, dx_c0, h_c0, dx_c1, h_c1 = res
    nbr_idx, nbr_mask, rest_vecs, color0, color1 = _build_grid_topology(
        n_rows, n_cols, rest_spacing
    )

    x_bar0 = jnp.asarray(x_bar_out, dtype=jnp.float64)
    y_bar0 = jnp.zeros_like(x_final, dtype=jnp.float64)
    mu_bar0 = jnp.zeros((), dtype=jnp.float64)
    lam_bar0 = jnp.zeros((), dtype=jnp.float64)

    rev_tape = (dx_c0[::-1], h_c0[::-1], dx_c1[::-1], h_c1[::-1])

    def _rev_sweep(
        carry: tuple[Array, Array, Array, Array, Array],
        step_tape: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        x_post, x_bar, y_bar, mu_bar, lam_bar = carry
        s_dx_c0, s_h_c0, s_dx_c1, s_h_c1 = step_tape

        # Reverse order: Color 1 first, then Color 0.
        x_mid, x_bar, y_bar, mu_bar, lam_bar = _color_reverse_step(
            x_post,
            x_bar,
            y_bar,
            mu_bar,
            lam_bar,
            mu_f,
            lam_f,
            s_dx_c1,
            s_h_c1,
            color1,
            nbr_idx,
            nbr_mask,
            rest_vecs,
            mass_eff,
            sat_c,
            sat_eps,
            sat_mode,
            omit_saturation_jac,
            omit_state_hessian_tangent,
            asymmetric_validity_gate,
            gate_threshold,
        )
        x_pre, x_bar, y_bar, mu_bar, lam_bar = _color_reverse_step(
            x_mid,
            x_bar,
            y_bar,
            mu_bar,
            lam_bar,
            mu_f,
            lam_f,
            s_dx_c0,
            s_h_c0,
            color0,
            nbr_idx,
            nbr_mask,
            rest_vecs,
            mass_eff,
            sat_c,
            sat_eps,
            sat_mode,
            omit_saturation_jac,
            omit_state_hessian_tangent,
            asymmetric_validity_gate,
            gate_threshold,
        )
        return (x_pre, x_bar, y_bar, mu_bar, lam_bar), None

    (_x_replayed, x0_bar, y_bar, mu_bar, lam_bar), _ = lax.scan(
        _rev_sweep,
        (x_final, x_bar0, y_bar0, mu_bar0, lam_bar0),
        rev_tape,
    )
    return x0_bar, y_bar, mu_bar, lam_bar


_solve_vbd_custom_vjp_impl.defvjp(_vbd_fwd, _vbd_bwd)


def solve_vbd_custom_kernel(
    x0: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int = DEFAULT_N_ROWS,
    n_cols: int = DEFAULT_N_COLS,
    num_sweeps: int = 1,
    mass_eff: float = DEFAULT_MASS_EFF,
    reg_tau: float = DEFAULT_REG_TAU,
    sat_c: float = DEFAULT_SAT_C,
    sat_eps: float = DEFAULT_SAT_EPS,
    sat_mode: str = "smooth",
    rest_spacing: float = DEFAULT_REST_SPACING,
    omit_saturation_jac: bool = False,
    omit_state_hessian_tangent: bool = False,
    asymmetric_validity_gate: bool = False,
    gate_threshold: float = DEFAULT_GATE_THRESHOLD,
) -> Array:
    """Zero-closure jittable/vmappable VBD solver with exact reverse-sweep custom_vjp."""
    return _solve_vbd_custom_vjp_impl(
        x0,
        y,
        mu,
        lam,
        int(n_rows),
        int(n_cols),
        int(num_sweeps),
        float(mass_eff),
        float(reg_tau),
        float(sat_c),
        float(sat_eps),
        str(sat_mode),
        float(rest_spacing),
        bool(omit_saturation_jac),
        bool(omit_state_hessian_tangent),
        bool(asymmetric_validity_gate),
        float(gate_threshold),
    )


def solve_vbd_unrolled_kernel(
    x0: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int = DEFAULT_N_ROWS,
    n_cols: int = DEFAULT_N_COLS,
    num_sweeps: int = 1,
    mass_eff: float = DEFAULT_MASS_EFF,
    reg_tau: float = DEFAULT_REG_TAU,
    sat_c: float = DEFAULT_SAT_C,
    sat_eps: float = DEFAULT_SAT_EPS,
    sat_mode: str = "smooth",
    rest_spacing: float = DEFAULT_REST_SPACING,
) -> Array:
    """Identical forward solver without custom_vjp, serving as exact unrolled AD reference."""
    x_final, _ = _forward_sweeps_with_tape(
        jnp.asarray(x0, dtype=jnp.float64),
        jnp.asarray(y, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(lam, dtype=jnp.float64),
        n_rows,
        n_cols,
        num_sweeps,
        mass_eff,
        reg_tau,
        sat_c,
        sat_eps,
        sat_mode,
        rest_spacing,
    )
    return x_final


def solve_vbd(
    x0: Any,
    y: Any,
    mu: float,
    lam: float,
    config: VBDConfig | None = None,
) -> Array:
    """Host-validated entry point for the 20-node nonlinear Gauss-Seidel block solver."""
    cfg = VBDConfig() if config is None else config
    cfg.validate()
    x0_np = check_finite_array(x0, "x0")
    y_np = check_finite_array(y, "y")
    mu_val = check_positive_scalar(mu, "mu")
    lam_val = check_positive_scalar(lam, "lam")
    n_nodes = cfg.n_rows * cfg.n_cols
    if x0_np.shape != (n_nodes, 3) or y_np.shape != (n_nodes, 3):
        raise ValueError(
            f"Expected x0 and y shapes ({n_nodes}, 3), got {x0_np.shape} and {y_np.shape}."
        )
    return solve_vbd_custom_kernel(
        jnp.asarray(x0_np, dtype=jnp.float64),
        jnp.asarray(y_np, dtype=jnp.float64),
        jnp.asarray(mu_val, dtype=jnp.float64),
        jnp.asarray(lam_val, dtype=jnp.float64),
        cfg.n_rows,
        cfg.n_cols,
        cfg.num_sweeps,
        cfg.mass_eff,
        cfg.reg_tau,
        cfg.sat_c,
        cfg.sat_eps,
        cfg.sat_mode,
        cfg.rest_spacing,
        cfg.omit_saturation_jac,
        cfg.omit_state_hessian_tangent,
        cfg.asymmetric_validity_gate,
        cfg.gate_threshold,
    )


def global_energy_grad(
    x: Array,
    y: Array,
    mu: Array,
    lam: Array,
    n_rows: int = DEFAULT_N_ROWS,
    n_cols: int = DEFAULT_N_COLS,
    mass_eff: float = DEFAULT_MASS_EFF,
    rest_spacing: float = DEFAULT_REST_SPACING,
) -> Array:
    """Exact global gradient grad_x G(x; y, mu, lam) of the incremental potential."""
    nbr_idx, nbr_mask, rest_vecs, _c0, _c1 = _build_grid_topology(n_rows, n_cols, rest_spacing)
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    y_arr = jnp.asarray(y, dtype=jnp.float64)
    xj = x_arr[nbr_idx]  # (N, 4, 3)
    d = x_arr[:, None, :] - xj  # (N, 4, 3)
    d_sq = jnp.sum(d * d, axis=-1)  # (N, 4)
    f_edge = mu * (d - rest_vecs) + (lam * d_sq)[:, :, None] * d
    return mass_eff * (x_arr - y_arr) + jnp.sum(nbr_mask[:, :, None] * f_edge, axis=1)


def equation_level_ift_adjoint(
    x_star: Any,
    y: Any,
    mu: float,
    lam: float,
    x_bar_out: Any,
    config: VBDConfig | None = None,
) -> tuple[Array, Array, Array, Array, float]:
    """Compute equation-level IFT adjoint via global Hessian solve at executed state x_star.

    Assumes grad_x G(x_star; y, mu, lam) = 0, matching Shu et al. Eq. (6) baseline.
    Returns (x0_bar_ift, y_bar_ift, mu_bar_ift, lam_bar_ift, stationarity_residual_norm).
    """
    cfg = VBDConfig() if config is None else config
    cfg.validate()
    x_np = check_finite_array(x_star, "x_star")
    y_np = check_finite_array(y, "y")
    xb_np = check_finite_array(x_bar_out, "x_bar_out")
    mu_val = check_positive_scalar(mu, "mu")
    lam_val = check_positive_scalar(lam, "lam")

    n_nodes = cfg.n_rows * cfg.n_cols
    x_arr = jnp.asarray(x_np, dtype=jnp.float64)
    y_arr = jnp.asarray(y_np, dtype=jnp.float64)
    xb_arr = jnp.asarray(xb_np, dtype=jnp.float64)
    mu_arr = jnp.asarray(mu_val, dtype=jnp.float64)
    lam_arr = jnp.asarray(lam_val, dtype=jnp.float64)

    grad_at_star = global_energy_grad(
        x_arr, y_arr, mu_arr, lam_arr, cfg.n_rows, cfg.n_cols, cfg.mass_eff, cfg.rest_spacing
    )
    residual_norm = float(jnp.linalg.norm(grad_at_star))

    def _grad_flat(xf: Array) -> Array:
        return global_energy_grad(
            xf.reshape(n_nodes, 3),
            y_arr,
            mu_arr,
            lam_arr,
            cfg.n_rows,
            cfg.n_cols,
            cfg.mass_eff,
            cfg.rest_spacing,
        ).reshape(-1)

    h_global = scan_jvp_jacobian(_grad_flat, x_arr.reshape(-1))
    lam_ift_flat = jnp.linalg.solve(h_global.T, xb_arr.reshape(-1, 1))[:, 0]
    lam_ift = lam_ift_flat.reshape(n_nodes, 3)

    nbr_idx, nbr_mask, rest_vecs, _c0, _c1 = _build_grid_topology(
        cfg.n_rows, cfg.n_cols, cfg.rest_spacing
    )
    d = x_arr[:, None, :] - x_arr[nbr_idx]
    d_sq = jnp.sum(d * d, axis=-1)
    dgrad_dmu = jnp.sum(nbr_mask[:, :, None] * (d - rest_vecs), axis=1)
    dgrad_dlam = jnp.sum(nbr_mask[:, :, None] * (d_sq[:, :, None] * d), axis=1)

    x0_bar_ift = jnp.zeros_like(x_arr)
    y_bar_ift = cfg.mass_eff * lam_ift
    mu_bar_ift = -jnp.sum(lam_ift * dgrad_dmu)
    lam_bar_ift = -jnp.sum(lam_ift * dgrad_dlam)
    return x0_bar_ift, y_bar_ift, mu_bar_ift, lam_bar_ift, residual_norm


def _relative_error(approx: Array, ref: Array) -> float:
    diff_norm = float(jnp.linalg.norm(approx - ref))
    ref_norm = float(jnp.linalg.norm(ref))
    denom = max(ref_norm, 1e-15)
    return diff_norm / denom


def certify_k1_adjoint(
    x0: Any,
    y: Any,
    mu: float,
    lam: float,
    target: Any,
    *,
    config: VBDConfig | None = None,
    forward_tol: float = 1e-15,
    grad_tol: float = 1e-14,
) -> K1AdjointCertResult:
    """Certify finite-depth reverse-sweep custom_vjp against unrolled AD and equation IFT.

    Enforces Shu et al. Section 6 pre-check (forward trajectory agreement <= forward_tol)
    and finite-depth gradient exactness (max relative gradient error <= grad_tol across
    x0, y, mu, lam) while measuring the equation-level IFT discrepancy at the same K.
    Rejects non-finite inputs loudly via ValueError.
    """
    require_float64()
    cfg = VBDConfig(num_sweeps=1) if config is None else config
    cfg.validate()
    x0_np = check_finite_array(x0, "x0")
    y_np = check_finite_array(y, "y")
    target_np = check_finite_array(target, "target")
    mu_val = check_positive_scalar(mu, "mu")
    lam_val = check_positive_scalar(lam, "lam")
    check_positive_scalar(forward_tol, "forward_tol")
    check_positive_scalar(grad_tol, "grad_tol")

    n_nodes = cfg.n_rows * cfg.n_cols
    for name, arr in (("x0", x0_np), ("y", y_np), ("target", target_np)):
        if arr.shape != (n_nodes, 3):
            raise ValueError(f"Expected '{name}' shape ({n_nodes}, 3), got {arr.shape}.")

    x0_j = jnp.asarray(x0_np, dtype=jnp.float64)
    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    mu_j = jnp.asarray(mu_val, dtype=jnp.float64)
    lam_j = jnp.asarray(lam_val, dtype=jnp.float64)
    target_j = jnp.asarray(target_np, dtype=jnp.float64)

    def _loss_custom(x0_a: Array, y_a: Array, mu_a: Array, lam_a: Array) -> Array:
        xf = solve_vbd_custom_kernel(
            x0_a,
            y_a,
            mu_a,
            lam_a,
            cfg.n_rows,
            cfg.n_cols,
            cfg.num_sweeps,
            cfg.mass_eff,
            cfg.reg_tau,
            cfg.sat_c,
            cfg.sat_eps,
            cfg.sat_mode,
            cfg.rest_spacing,
            cfg.omit_saturation_jac,
            cfg.omit_state_hessian_tangent,
            cfg.asymmetric_validity_gate,
            cfg.gate_threshold,
        )
        diff = xf - target_j
        return 0.5 * jnp.sum(diff * diff)

    def _loss_unrolled(x0_a: Array, y_a: Array, mu_a: Array, lam_a: Array) -> Array:
        xf = solve_vbd_unrolled_kernel(
            x0_a,
            y_a,
            mu_a,
            lam_a,
            cfg.n_rows,
            cfg.n_cols,
            cfg.num_sweeps,
            cfg.mass_eff,
            cfg.reg_tau,
            cfg.sat_c,
            cfg.sat_eps,
            cfg.sat_mode,
            cfg.rest_spacing,
        )
        diff = xf - target_j
        return 0.5 * jnp.sum(diff * diff)

    x_custom = solve_vbd_custom_kernel(
        x0_j,
        y_j,
        mu_j,
        lam_j,
        cfg.n_rows,
        cfg.n_cols,
        cfg.num_sweeps,
        cfg.mass_eff,
        cfg.reg_tau,
        cfg.sat_c,
        cfg.sat_eps,
        cfg.sat_mode,
        cfg.rest_spacing,
        cfg.omit_saturation_jac,
        cfg.omit_state_hessian_tangent,
        cfg.asymmetric_validity_gate,
        cfg.gate_threshold,
    )
    x_unrolled = solve_vbd_unrolled_kernel(
        x0_j,
        y_j,
        mu_j,
        lam_j,
        cfg.n_rows,
        cfg.n_cols,
        cfg.num_sweeps,
        cfg.mass_eff,
        cfg.reg_tau,
        cfg.sat_c,
        cfg.sat_eps,
        cfg.sat_mode,
        cfg.rest_spacing,
    )
    forward_rel_diff = _relative_error(x_custom, x_unrolled)

    grads_custom = jax.grad(_loss_custom, argnums=(0, 1, 2, 3))(x0_j, y_j, mu_j, lam_j)
    grads_unrolled = jax.grad(_loss_unrolled, argnums=(0, 1, 2, 3))(x0_j, y_j, mu_j, lam_j)

    x_bar_out = x_custom - target_j
    _gx0_ift, gy_ift, gmu_ift, glam_ift, res_norm = equation_level_ift_adjoint(
        x_custom, y_j, mu_val, lam_val, x_bar_out, config=cfg
    )

    rel_err_x0 = _relative_error(grads_custom[0], grads_unrolled[0])
    rel_err_y = _relative_error(grads_custom[1], grads_unrolled[1])
    rel_err_mu = _relative_error(grads_custom[2], grads_unrolled[2])
    rel_err_lam = _relative_error(grads_custom[3], grads_unrolled[3])
    max_custom_rel_err = max(rel_err_x0, rel_err_y, rel_err_mu, rel_err_lam)
    max_param_rel_err = max(rel_err_y, rel_err_mu, rel_err_lam)

    ift_rel_err_y = _relative_error(gy_ift, grads_unrolled[1])
    ift_rel_err_mu = _relative_error(gmu_ift, grads_unrolled[2])
    ift_rel_err_lam = _relative_error(glam_ift, grads_unrolled[3])
    max_ift_param_rel_err = max(ift_rel_err_y, ift_rel_err_mu, ift_rel_err_lam)

    reasons: list[str] = []
    all_finite = all(bool(jnp.all(jnp.isfinite(g))) for g in grads_custom) and np.isfinite(
        forward_rel_diff
    )
    if not all_finite:
        reasons.append("non_finite_gradient_or_forward_diff")
    if not (forward_rel_diff <= forward_tol):
        reasons.append(f"forward_parity_failed:{forward_rel_diff:.3e}>{forward_tol:.3e}")
    if not (max_custom_rel_err <= grad_tol):
        reasons.append(f"adjoint_parity_failed:{max_custom_rel_err:.3e}>{grad_tol:.3e}")

    return K1AdjointCertResult(
        num_sweeps=cfg.num_sweeps,
        sat_mode=cfg.sat_mode,
        defects={
            "omit_saturation_jac": cfg.omit_saturation_jac,
            "omit_state_hessian_tangent": cfg.omit_state_hessian_tangent,
            "asymmetric_validity_gate": cfg.asymmetric_validity_gate,
        },
        forward_rel_diff=forward_rel_diff,
        rel_err_x0=rel_err_x0,
        rel_err_y=rel_err_y,
        rel_err_mu=rel_err_mu,
        rel_err_lam=rel_err_lam,
        max_custom_rel_err=max_custom_rel_err,
        max_param_rel_err=max_param_rel_err,
        ift_rel_err_y=ift_rel_err_y,
        ift_rel_err_mu=ift_rel_err_mu,
        ift_rel_err_lam=ift_rel_err_lam,
        max_ift_param_rel_err=max_ift_param_rel_err,
        stationarity_residual_norm=res_norm,
        replay_bytes_per_vertex_per_sweep=9 * 8,
        forward_tol=forward_tol,
        grad_tol=grad_tol,
        passed=len(reasons) == 0,
        failure_reasons=tuple(reasons),
    )


__all__ = [
    "DEFAULT_GATE_THRESHOLD",
    "DEFAULT_MASS_EFF",
    "DEFAULT_N_COLS",
    "DEFAULT_N_ROWS",
    "DEFAULT_REG_TAU",
    "DEFAULT_REST_SPACING",
    "DEFAULT_SAT_C",
    "DEFAULT_SAT_EPS",
    "K1AdjointCertResult",
    "VBDConfig",
    "apply_saturation_jacobian",
    "certify_k1_adjoint",
    "equation_level_ift_adjoint",
    "global_energy_grad",
    "invert_smooth_saturation",
    "make_default_problem",
    "saturate_step",
    "solve_vbd",
    "solve_vbd_custom_kernel",
    "solve_vbd_unrolled_kernel",
]
