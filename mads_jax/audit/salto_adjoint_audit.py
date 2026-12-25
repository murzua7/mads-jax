"""Solver-Anchored Lifted Transfer Operators (SALTO) and adjoint amplification audit.

Implements Wang & Foster (ICLR 2027, arXiv:2610.21049, "SALTO: Solver-Anchored Lifted
Transfer Operators for Nonlinear Event Inference") in strict FP64 JAX:
- 1D periodic viscous Burgers simulator (N=64, K=25 steps, nu=0.1, T=1.5, quiescent
  base u_b=0) using Strang-split pseudo-spectral RK4 with 2/3 dealiasing.
- Exact FP64 linearized tangent propagator L = dN/dq|_{u_b} via sequential lax.scan
  forward-mode JVPs (replacing finite differences).
- Smooth 8-channel periodic 1D convolutional encoder with closed-form (C1) quadratic
  centering Phi_theta(q) = Phi_tilde(q) - Phi_tilde(0) - J_0 q (Eq. 5 / Appendix A.2).
- Bilevel closed-form ridge solver (Eq. 6) supporting:
  * Full SALTO (C1 quadratic centering + C2 solver-anchored L + C3 block triangularity),
  * Unconstrained 8-channel Koopman lift (none of C1-C3),
  * Ablation variants (C1-only centering, C2+C3-only anchoring).
- audit_surrogate_adjoint_amplification(...) diagnostic gate verifying forward rollout
  accuracy, exact small-amplitude sensor-adjoint consistency, origin bias, quadratic
  remainder scaling, and backward norm amplification ratio (Appendix C).
"""

from __future__ import annotations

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
    clip_pytree_grad_norm,
)
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian

DEFAULT_N_GRID: int = 64
DEFAULT_K_STEPS: int = 25
DEFAULT_HORIZON: float = 1.5
DEFAULT_NU: float = 0.1
DEFAULT_N_SUBSTEPS: int = 4
DEFAULT_CHANNELS: int = 8
DEFAULT_HIDDEN_CHANNELS: int = 8
DEFAULT_KERNEL_SIZE: int = 5


@dataclass(frozen=True)
class BurgersConfig:
    """Configuration for the 1D periodic viscous Burgers simulator."""

    n_grid: int = DEFAULT_N_GRID
    k_steps: int = DEFAULT_K_STEPS
    horizon: float = DEFAULT_HORIZON
    nu: float = DEFAULT_NU
    n_substeps: int = DEFAULT_N_SUBSTEPS

    def validate(self) -> None:
        """Validate Burgers discretization parameters."""
        if self.n_grid < 16 or (self.n_grid % 2 != 0):
            raise ValueError(f"n_grid must be an even integer >= 16, got {self.n_grid}.")
        if self.k_steps < 1:
            raise ValueError(f"k_steps must be >= 1, got {self.k_steps}.")
        if self.n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {self.n_substeps}.")
        check_positive_scalar(self.horizon, "horizon")
        check_positive_scalar(self.nu, "nu")

    @property
    def dt(self) -> float:
        """Macro time step size T / K."""
        return self.horizon / float(self.k_steps)


class ConvEncoderParams(NamedTuple):
    """Two-layer periodic 1D tanh convolutional encoder parameters."""

    w1: Array  # (5, 1, hidden_ch)
    b1: Array  # (hidden_ch,)
    w2: Array  # (5, hidden_ch, out_ch)
    b2: Array  # (out_ch,)


class LiftedOperatorModel(NamedTuple):
    """Fitted Koopman / SALTO lifted transfer operator in FP64."""

    encoder: ConvEncoderParams
    feature_scale: Array  # (d_phi,) positive RMS feature normalizers
    use_c1_centering: bool
    use_c2_c3_anchoring: bool
    # Block-triangular representation (active when use_c2_c3_anchoring=True):
    l_prop: Array  # (N, N)
    g_qphi: Array  # (N, d_phi)
    g_phiphi: Array  # (d_phi, d_phi)
    # Full dense representation (active when use_c2_c3_anchoring=False):
    g_full: Array  # (N + d_phi, N + d_phi)


@dataclass(frozen=True)
class SALTOAdjointAuditResult:
    """Structured output from audit_surrogate_adjoint_amplification."""

    model_name: str
    use_c1_centering: bool
    use_c2_c3_anchoring: bool
    forward_rollout_rel_err: float
    terminal_rollout_rel_err: float
    linear_baseline_rollout_rel_err: float
    exact_linear_adjoint_norm_ratio: float
    backward_state_norm_ratio: float
    backward_total_norm_ratio: float
    state_norm_amplification_vs_exact: float
    state_adjoint_rel_err: float
    small_amp_grad_rel_err: float
    origin_bias: float
    small_amp_meas_rel_err: float
    quadratic_remainder_slope: float
    passed: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert audit result into a JSON-serializable dictionary."""
        return {
            "model_name": str(self.model_name),
            "use_c1_centering": bool(self.use_c1_centering),
            "use_c2_c3_anchoring": bool(self.use_c2_c3_anchoring),
            "forward_rollout_rel_err": float(self.forward_rollout_rel_err),
            "terminal_rollout_rel_err": float(self.terminal_rollout_rel_err),
            "linear_baseline_rollout_rel_err": float(self.linear_baseline_rollout_rel_err),
            "exact_linear_adjoint_norm_ratio": float(self.exact_linear_adjoint_norm_ratio),
            "backward_state_norm_ratio": float(self.backward_state_norm_ratio),
            "backward_total_norm_ratio": float(self.backward_total_norm_ratio),
            "state_norm_amplification_vs_exact": float(self.state_norm_amplification_vs_exact),
            "state_adjoint_rel_err": float(self.state_adjoint_rel_err),
            "small_amp_grad_rel_err": float(self.small_amp_grad_rel_err),
            "origin_bias": float(self.origin_bias),
            "small_amp_meas_rel_err": float(self.small_amp_meas_rel_err),
            "quadratic_remainder_slope": float(self.quadratic_remainder_slope),
            "passed": bool(self.passed),
            "failure_reasons": list(self.failure_reasons),
        }


def periodic_grid(n_grid: int = DEFAULT_N_GRID) -> np.ndarray[Any, Any]:
    """Uniform periodic grid on [0, 2*pi)."""
    return np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False, dtype=np.float64)


def periodic_gaussian_bump(
    x_grid: np.ndarray[Any, Any],
    center: float,
    width: float,
    amplitude: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Periodic Gaussian pulse exp(-d_per(x, center)^2 / (2 * width^2))."""
    diff = (x_grid - center + np.pi) % (2.0 * np.pi) - np.pi
    return (amplitude * np.exp(-0.5 * (diff / width) ** 2)).astype(np.float64)


def make_sensor_kernel(
    n_grid: int = DEFAULT_N_GRID,
    center: float = 4.0,
    width: float = 0.25,
) -> np.ndarray[Any, Any]:
    """Localized Gaussian sensor kernel matching Wang & Foster Appendix C (x_m=4, sigma=0.25)."""
    return periodic_gaussian_bump(periodic_grid(n_grid), center=center, width=width, amplitude=1.0)


def burgers_step_kernel(
    u: Array,
    dt: float,
    nu: float,
    n_substeps: int = DEFAULT_N_SUBSTEPS,
) -> Array:
    """One macro step of 1D periodic viscous Burgers via Strang-split pseudo-spectral RK4."""
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    n_grid = int(u_arr.shape[0])
    sub_dt = dt / float(n_substeps)
    k = jnp.asarray(jnp.fft.rfftfreq(n_grid, d=1.0 / float(n_grid)), dtype=jnp.float64)
    dealias = jnp.where(k <= float(n_grid // 3), 1.0, 0.0)
    diff_half = jnp.exp(-nu * (k * k) * (0.5 * sub_dt))
    ik_dealias = (-0.5j) * k * dealias

    def _advect_rhs(state: Array) -> Array:
        u_sq_hat = jnp.fft.rfft(state * state)
        return jnp.fft.irfft(ik_dealias * u_sq_hat, n=n_grid)

    def _substep(state: Array, _unused: None) -> tuple[Array, None]:
        s1 = jnp.fft.irfft(diff_half * jnp.fft.rfft(state), n=n_grid)
        k1 = _advect_rhs(s1)
        k2 = _advect_rhs(s1 + 0.5 * sub_dt * k1)
        k3 = _advect_rhs(s1 + 0.5 * sub_dt * k2)
        k4 = _advect_rhs(s1 + sub_dt * k3)
        s2 = s1 + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s3 = jnp.fft.irfft(diff_half * jnp.fft.rfft(s2), n=n_grid)
        return s3, None

    u_next, _ = lax.scan(_substep, u_arr, None, length=n_substeps)
    return u_next


def burgers_rollout_kernel(
    u0: Array,
    k_steps: int,
    dt: float,
    nu: float,
    n_substeps: int = DEFAULT_N_SUBSTEPS,
) -> Array:
    """Roll out 1D viscous Burgers for k_steps macro steps; returns shape (k_steps + 1, N)."""
    u0_arr = jnp.asarray(u0, dtype=jnp.float64)

    def _step(u_curr: Array, _unused: None) -> tuple[Array, Array]:
        u_next = burgers_step_kernel(u_curr, dt, nu, n_substeps)
        return u_next, u_next

    _, traj_rest = lax.scan(_step, u0_arr, None, length=k_steps)
    return jnp.concatenate([u0_arr[None, :], traj_rest], axis=0)


def analytic_heat_propagator(cfg: BurgersConfig) -> np.ndarray[Any, Any]:
    """Exact discrete Fourier heat-equation propagator matrix for quiescent base u_b = 0."""
    cfg.validate()
    n_grid = cfg.n_grid
    k = np.fft.rfftfreq(n_grid, d=1.0 / float(n_grid))
    decay = np.exp(-cfg.nu * (k * k) * cfg.dt)
    eye = np.eye(n_grid, dtype=np.float64)
    cols = np.fft.irfft(decay[None, :] * np.fft.rfft(eye, axis=1), n=n_grid, axis=1)
    return cols.T.astype(np.float64)


def compute_linearized_propagator(
    base_state: Any,
    cfg: BurgersConfig | None = None,
) -> Array:
    """Exact FP64 tangent propagator L = dN/dq|_{base_state} via scan_jvp_jacobian."""
    require_float64()
    bcfg = BurgersConfig() if cfg is None else cfg
    bcfg.validate()
    base_np = check_finite_array(base_state, "base_state")
    if base_np.shape != (bcfg.n_grid,):
        raise ValueError(f"Expected base_state shape ({bcfg.n_grid},), got {base_np.shape}.")

    def _step(q: Array) -> Array:
        return burgers_step_kernel(q, bcfg.dt, bcfg.nu, bcfg.n_substeps)

    return jax.jit(lambda b: scan_jvp_jacobian(_step, b))(jnp.asarray(base_np, dtype=jnp.float64))


def generate_burgers_dataset(
    n_trajectories: int,
    *,
    seed: int = 2027,
    cfg: BurgersConfig | None = None,
    amp_min: float = 0.25,
    amp_max: float = 1.5,
    width_min: float = 0.48,
    width_max: float = 0.58,
    max_bumps: int = 3,
) -> np.ndarray[Any, Any]:
    """Generate deterministic 1-to-3 Gaussian bump Burgers trajectories of shape (B, K+1, N)."""
    require_float64()
    bcfg = BurgersConfig() if cfg is None else cfg
    bcfg.validate()
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}.")
    rng = np.random.default_rng(seed)
    x_grid = periodic_grid(bcfg.n_grid)
    u0_batch = np.zeros((n_trajectories, bcfg.n_grid), dtype=np.float64)
    for b_idx in range(n_trajectories):
        n_bumps = int(rng.integers(1, max_bumps + 1))
        field = np.zeros((bcfg.n_grid,), dtype=np.float64)
        for _ in range(n_bumps):
            center = float(rng.uniform(0.0, 2.0 * np.pi))
            width = float(rng.uniform(width_min, width_max))
            amp = float(rng.uniform(amp_min, amp_max)) / np.sqrt(float(n_bumps))
            field += periodic_gaussian_bump(x_grid, center=center, width=width, amplitude=amp)
        u0_batch[b_idx] = field

    rollout_batch = jax.jit(
        jax.vmap(
            lambda u0: burgers_rollout_kernel(u0, bcfg.k_steps, bcfg.dt, bcfg.nu, bcfg.n_substeps)
        )
    )
    trajs = rollout_batch(jnp.asarray(u0_batch, dtype=jnp.float64))
    return np.asarray(trajs, dtype=np.float64)


def init_conv_encoder(
    seed: int = 0,
    hidden_channels: int = DEFAULT_HIDDEN_CHANNELS,
    out_channels: int = DEFAULT_CHANNELS,
) -> ConvEncoderParams:
    """Initialize 2-layer periodic 1D tanh CNN with nonzero biases for quadratic features."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(
        0.0,
        0.5 / np.sqrt(float(DEFAULT_KERNEL_SIZE)),
        size=(DEFAULT_KERNEL_SIZE, 1, hidden_channels),
    )
    b1 = rng.normal(0.0, 0.7, size=(hidden_channels,))
    w2 = rng.normal(
        0.0,
        0.5 / np.sqrt(float(DEFAULT_KERNEL_SIZE * hidden_channels)),
        size=(DEFAULT_KERNEL_SIZE, hidden_channels, out_channels),
    )
    b2 = rng.normal(0.0, 0.7, size=(out_channels,))
    return ConvEncoderParams(
        w1=jnp.asarray(w1, dtype=jnp.float64),
        b1=jnp.asarray(b1, dtype=jnp.float64),
        w2=jnp.asarray(w2, dtype=jnp.float64),
        b2=jnp.asarray(b2, dtype=jnp.float64),
    )


def _circ_conv1d(x: Array, w: Array, b: Array) -> Array:
    """Exact circular 1D convolution over axis -2 with kernel size 5."""
    out = jnp.zeros((*x.shape[:-1], int(w.shape[-1])), dtype=jnp.float64)
    for k_idx, shift in enumerate((-2, -1, 0, 1, 2)):
        out = out + jnp.einsum("...i,io->...o", jnp.roll(x, shift, axis=-2), w[k_idx])
    return out + b


def encode_uncentered(params: ConvEncoderParams, q: Array) -> Array:
    """Uncentered 8-channel periodic 1D tanh CNN mapping (..., N) -> (..., 8*N)."""
    q_arr = jnp.asarray(q, dtype=jnp.float64)
    h1 = jnp.tanh(_circ_conv1d(q_arr[..., None], params.w1, params.b1))
    phi_raw = jnp.tanh(_circ_conv1d(h1, params.w2, params.b2))
    return phi_raw.reshape((*q_arr.shape[:-1], -1))


def encode_centered(params: ConvEncoderParams, q: Array) -> Array:
    """Closed-form (C1) quadratic-centered encoder Phi(q) = Phi_raw(q) - Phi_raw(0) - J_0 q.

    Guarantees Phi(0) = 0 and dPhi/dq|_0 = 0 identically to FP64 machine precision,
    so Phi(eps * v) = O(eps^2) (Wang & Foster Eq. 5 & Appendix A.2).
    """
    q_arr = jnp.asarray(q, dtype=jnp.float64)
    q_in = q_arr[..., None]
    h1 = jnp.tanh(_circ_conv1d(q_in, params.w1, params.b1))
    phi_raw = jnp.tanh(_circ_conv1d(h1, params.w2, params.b2))

    # Closed-form constant offset at q = 0 computed via the exact same _circ_conv1d
    # shape and reduction order so phi_raw(0) - phi_0 is bit-exact 0.0 in FP64.
    z1_0 = jnp.tanh(params.b1)
    d1_0 = 1.0 - z1_0 * z1_0
    h1_0 = jnp.broadcast_to(z1_0, h1.shape)
    phi_0 = jnp.tanh(_circ_conv1d(h1_0, params.w2, params.b2))
    d2_0 = 1.0 - phi_0 * phi_0

    # Closed-form linear tangent J_0 q via layerwise scaled linear convolutions.
    zero_b1 = jnp.zeros_like(params.b1)
    zero_b2 = jnp.zeros_like(params.b2)
    da1 = _circ_conv1d(q_in, params.w1, zero_b1)
    dz1 = da1 * d1_0
    da2 = _circ_conv1d(dz1, params.w2, zero_b2)
    j0_q = da2 * d2_0

    phi_centered = phi_raw - phi_0 - j0_q
    return phi_centered.reshape((*q_arr.shape[:-1], -1))


def encode_features(
    params: ConvEncoderParams,
    q: Array,
    *,
    use_c1_centering: bool,
) -> Array:
    """Dispatch centered (C1) vs uncentered encoder."""
    if use_c1_centering:
        return encode_centered(params, q)
    return encode_uncentered(params, q)


def _solve_inner_blocks(
    params: ConvEncoderParams,
    q_in: Array,
    q_next: Array,
    l_prop: Array,
    *,
    use_c1_centering: bool,
    use_c2_c3_anchoring: bool,
    ridge_rel: float,
) -> tuple[Array, Array, Array, Array]:
    """Closed-form FP64 ridge solve (Eq. 6) for SALTO or unconstrained blocks.

    Returns (feature_scale, g_qphi, g_phiphi, g_full).
    """
    n_grid = int(q_in.shape[-1])
    phi_in = encode_features(params, q_in, use_c1_centering=use_c1_centering)
    phi_next = encode_features(params, q_next, use_c1_centering=use_c1_centering)
    d_phi = int(phi_in.shape[-1])

    feature_scale = jnp.sqrt(jnp.mean(phi_in * phi_in, axis=0) + 1e-12)
    phi_in_n = phi_in / feature_scale[None, :]
    phi_next_n = phi_next / feature_scale[None, :]

    if use_c2_c3_anchoring:
        gamma = phi_in_n.T @ phi_in_n
        mean_diag = jnp.trace(gamma) / float(d_phi)
        reg = ridge_rel * mean_diag + 1e-12
        a_mat = gamma + reg * jnp.eye(d_phi, dtype=jnp.float64)
        res_q = q_next - (q_in @ l_prop.T)
        rhs = phi_in_n.T @ jnp.concatenate([res_q, phi_next_n], axis=1)
        sol = jnp.linalg.solve(a_mat, rhs)
        g_qphi = sol[:, :n_grid].T
        g_phiphi = sol[:, n_grid:].T
        # Build matching block-triangular dense matrix for uniform inspection if needed.
        top = jnp.concatenate([l_prop, g_qphi], axis=1)
        bot = jnp.concatenate([jnp.zeros((d_phi, n_grid), dtype=jnp.float64), g_phiphi], axis=1)
        g_full = jnp.concatenate([top, bot], axis=0)
        return feature_scale, g_qphi, g_phiphi, g_full

    # Unconstrained (or C1-only) dense Koopman propagator over Z = [q; phi_norm].
    q_scale = jnp.sqrt(jnp.mean(q_in * q_in, axis=0) + 1e-12)
    q_in_n = q_in / q_scale[None, :]
    q_next_n = q_next / q_scale[None, :]
    z_in_n = jnp.concatenate([q_in_n, phi_in_n], axis=1)
    z_next_n = jnp.concatenate([q_next_n, phi_next_n], axis=1)
    d_z = n_grid + d_phi

    gamma = z_in_n.T @ z_in_n
    mean_diag = jnp.trace(gamma) / float(d_z)
    reg = ridge_rel * mean_diag + 1e-12
    a_mat = gamma + reg * jnp.eye(d_z, dtype=jnp.float64)
    g_n = jnp.linalg.solve(a_mat, z_in_n.T @ z_next_n).T

    # Convert state block back to physical state units while keeping normalized feature units.
    d_conv = jnp.concatenate([q_scale, jnp.ones((d_phi,), dtype=jnp.float64)], axis=0)
    g_full = (d_conv[:, None] * g_n) / d_conv[None, :]
    g_qphi = g_full[:n_grid, n_grid:]
    g_phiphi = g_full[n_grid:, n_grid:]
    return feature_scale, g_qphi, g_phiphi, g_full


def rollout_lifted_states(
    q0_batch: Array,
    params: ConvEncoderParams,
    feature_scale: Array,
    l_prop: Array,
    g_qphi: Array,
    g_phiphi: Array,
    g_full: Array,
    *,
    num_steps: int,
    use_c1_centering: bool,
    use_c2_c3_anchoring: bool,
) -> Array:
    """Roll out lifted dynamics for num_steps from initial batch q0_batch (B, N)."""
    q0_arr = jnp.asarray(q0_batch, dtype=jnp.float64)
    n_grid = int(q0_arr.shape[-1])
    phi0_raw = encode_features(params, q0_arr, use_c1_centering=use_c1_centering)
    phi0 = phi0_raw / feature_scale[None, :]

    if use_c2_c3_anchoring:

        def _step_salto(
            carry: tuple[Array, Array], _unused: None
        ) -> tuple[tuple[Array, Array], Array]:
            q_c, phi_c = carry
            q_n = q_c @ l_prop.T + phi_c @ g_qphi.T
            phi_n = phi_c @ g_phiphi.T
            return (q_n, phi_n), q_n

        _, q_rest = lax.scan(_step_salto, (q0_arr, phi0), None, length=num_steps)
    else:
        z0 = jnp.concatenate([q0_arr, phi0], axis=1)

        def _step_dense(z_c: Array, _unused: None) -> tuple[Array, Array]:
            z_n = z_c @ g_full.T
            return z_n, z_n[:, :n_grid]

        _, q_rest = lax.scan(_step_dense, z0, None, length=num_steps)

    # q_rest has shape (num_steps, B, N); transpose to (B, num_steps + 1, N).
    q_rest_b = jnp.swapaxes(q_rest, 0, 1)
    return jnp.concatenate([q0_arr[:, None, :], q_rest_b], axis=1)


def compute_lifted_adjoint(
    model: LiftedOperatorModel,
    sensor: Array,
    k_steps: int,
) -> tuple[Array, Array]:
    """Propagate terminal sensor [e_j; 0] backward k_steps through G^T (Eq. 2)."""
    e_j = jnp.asarray(sensor, dtype=jnp.float64)
    n_grid = int(e_j.shape[0])
    d_phi = int(model.feature_scale.shape[0])

    if model.use_c2_c3_anchoring:

        def _bwd_salto(
            carry: tuple[Array, Array], _unused: None
        ) -> tuple[tuple[Array, Array], None]:
            zq, zphi = carry
            zq_next = model.l_prop.T @ zq
            zphi_next = model.g_qphi.T @ zq + model.g_phiphi.T @ zphi
            return (zq_next, zphi_next), None

        (zq_f, zphi_f), _ = lax.scan(
            _bwd_salto,
            (e_j, jnp.zeros((d_phi,), dtype=jnp.float64)),
            None,
            length=k_steps,
        )
        return zq_f, zphi_f

    z_init = jnp.concatenate([e_j, jnp.zeros((d_phi,), dtype=jnp.float64)], axis=0)

    def _bwd_dense(z_c: Array, _unused: None) -> tuple[Array, None]:
        return model.g_full.T @ z_c, None

    z_final, _ = lax.scan(_bwd_dense, z_init, None, length=k_steps)
    return z_final[:n_grid], z_final[n_grid:]


def predict_sensor_measurement(
    model: LiftedOperatorModel,
    z_q_adj: Array,
    z_phi_adj: Array,
    q0: Array,
) -> Array:
    """Evaluate duality functional m_hat(q0) = <Z_q^+, q0> + <Z_phi^+, Phi(q0)> (Eq. 3)."""
    q0_arr = jnp.asarray(q0, dtype=jnp.float64)
    phi_norm = (
        encode_features(model.encoder, q0_arr, use_c1_centering=model.use_c1_centering)
        / model.feature_scale
    )
    return jnp.dot(z_q_adj, q0_arr) + jnp.dot(z_phi_adj, phi_norm)


def fit_lifted_operator(
    train_trajectories: Any,
    l_prop: Any,
    *,
    use_c1_centering: bool = True,
    use_c2_c3_anchoring: bool = True,
    seed: int = 0,
    n_outer_steps: int = 18,
    ridge_rel: float = 1e-4,
    lr_init: float = 2e-3,
    lr_min: float = 2e-4,
    grad_clip: float = 5.0,
) -> tuple[LiftedOperatorModel, np.ndarray[Any, Any]]:
    """Train an 8-channel lifted operator via bilevel ridge + multi-step rollout Adam."""
    require_float64()
    q_np = check_finite_array(train_trajectories, "train_trajectories")
    l_np = check_finite_array(l_prop, "l_prop")
    check_positive_scalar(ridge_rel, "ridge_rel")
    check_positive_scalar(lr_init, "lr_init")
    check_positive_scalar(lr_min, "lr_min")
    check_positive_scalar(grad_clip, "grad_clip")
    if q_np.ndim != 3 or q_np.shape[1] < 2:
        raise ValueError(f"Expected train_trajectories shape (B, K+1>=2, N), got {q_np.shape}.")
    n_grid = int(q_np.shape[2])
    k_steps = int(q_np.shape[1] - 1)
    if l_np.shape != (n_grid, n_grid):
        raise ValueError(f"Expected l_prop shape ({n_grid}, {n_grid}), got {l_np.shape}.")
    if n_outer_steps < 0:
        raise ValueError(f"n_outer_steps must be >= 0, got {n_outer_steps}.")

    q_traj_j = jnp.asarray(q_np, dtype=jnp.float64)
    l_prop_j = jnp.asarray(l_np, dtype=jnp.float64)
    q_in_j = q_traj_j[:, :-1, :].reshape(-1, n_grid)
    q_next_j = q_traj_j[:, 1:, :].reshape(-1, n_grid)

    params = init_conv_encoder(seed=seed)
    loss_hist_chunks: list[np.ndarray[Any, Any]] = []

    if n_outer_steps > 0:
        m_state, v_state = adam_init(params)
        s1 = n_outer_steps // 3
        s2 = n_outer_steps // 3
        s3 = n_outer_steps - s1 - s2
        stage_specs = (
            (s1, max(2, k_steps // 3)),
            (s2, max(2, (2 * k_steps) // 3)),
            (s3, k_steps),
        )
        step_offset = 0
        total_steps_f = float(max(n_outer_steps - 1, 1))

        def _execute_stage(
            p_cur: ConvEncoderParams,
            m_cur: Any,
            v_cur: Any,
            idx_arr: Array,
            r_len: int,
        ) -> tuple[ConvEncoderParams, Any, Any, Array]:
            def _stage_loss(p: ConvEncoderParams) -> Array:
                f_scale, g_qp, g_pp, g_f = _solve_inner_blocks(
                    p,
                    q_in_j,
                    q_next_j,
                    l_prop_j,
                    use_c1_centering=use_c1_centering,
                    use_c2_c3_anchoring=use_c2_c3_anchoring,
                    ridge_rel=ridge_rel,
                )
                q_pred = rollout_lifted_states(
                    q_traj_j[:, 0, :],
                    p,
                    f_scale,
                    l_prop_j,
                    g_qp,
                    g_pp,
                    g_f,
                    num_steps=r_len,
                    use_c1_centering=use_c1_centering,
                    use_c2_c3_anchoring=use_c2_c3_anchoring,
                )
                q_true = q_traj_j[:, : r_len + 1, :]
                diff = q_pred - q_true
                return jnp.sum(diff * diff) / (jnp.sum(q_true * q_true) + 1e-12)

            val_and_grad = jax.value_and_grad(_stage_loss)

            def _run_stage(
                p_init: ConvEncoderParams,
                m_init: Any,
                v_init: Any,
                step_indices: Array,
            ) -> tuple[ConvEncoderParams, Any, Any, Array]:
                def _body(
                    carry: tuple[ConvEncoderParams, Any, Any],
                    step_idx: Array,
                ) -> tuple[tuple[ConvEncoderParams, Any, Any], Array]:
                    cur_p, cur_m, cur_v = carry
                    l_val, grads = val_and_grad(cur_p)
                    grads = clip_pytree_grad_norm(grads, grad_clip)
                    frac = jnp.asarray(step_idx, dtype=jnp.float64) / total_steps_f
                    lr_t = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + jnp.cos(jnp.pi * frac))
                    new_p, new_m, new_v = adam_step(cur_p, grads, cur_m, cur_v, step_idx, lr_t)
                    return (new_p, new_m, new_v), l_val

                (p_f, m_f, v_f), losses = lax.scan(_body, (p_init, m_init, v_init), step_indices)
                return p_f, m_f, v_f, losses

            result: tuple[ConvEncoderParams, Any, Any, Array] = jax.jit(_run_stage)(
                p_cur, m_cur, v_cur, idx_arr
            )
            return result

        for stage_steps, rollout_len in stage_specs:
            if stage_steps <= 0:
                continue
            idx_arr = jnp.arange(step_offset, step_offset + stage_steps, dtype=jnp.int32)
            params, m_state, v_state, stage_losses = _execute_stage(
                params, m_state, v_state, idx_arr, rollout_len
            )
            loss_hist_chunks.append(np.asarray(stage_losses, dtype=np.float64))
            step_offset += stage_steps

    feature_scale, g_qphi, g_phiphi, g_full = jax.jit(
        lambda p: _solve_inner_blocks(
            p,
            q_in_j,
            q_next_j,
            l_prop_j,
            use_c1_centering=use_c1_centering,
            use_c2_c3_anchoring=use_c2_c3_anchoring,
            ridge_rel=ridge_rel,
        )
    )(params)

    model = LiftedOperatorModel(
        encoder=params,
        feature_scale=feature_scale,
        use_c1_centering=use_c1_centering,
        use_c2_c3_anchoring=use_c2_c3_anchoring,
        l_prop=l_prop_j,
        g_qphi=g_qphi,
        g_phiphi=g_phiphi,
        g_full=g_full,
    )
    loss_hist = (
        np.concatenate(loss_hist_chunks, axis=0)
        if loss_hist_chunks
        else np.zeros((0,), dtype=np.float64)
    )
    check_finite_array(loss_hist, "loss_history")
    return model, loss_hist


def make_planted_blowup_surrogate(
    salto_model: LiftedOperatorModel,
    *,
    unstable_k: int = 13,
    eigenvalue: float = 1.55,
    sensor_center: float = 4.0,
) -> LiftedOperatorModel:
    """Plant a high-wavenumber unstable mode into G_full (negative control for audit).

    Reproduces Appendix C's pathology cleanly: smooth width-0.5 Gaussian rollouts barely
    change (mode k=13 has ~6.7e-10 energy in width-0.5 bumps), and origin bias remains
    zero, yet backward propagation of a localized width-0.25 sensor kernel at x=4.0
    amplifies strongly (> 100x at K=25).
    """
    n_grid = int(salto_model.l_prop.shape[0])
    x_grid = periodic_grid(n_grid)
    high_k_vec = np.cos(float(unstable_k) * (x_grid - sensor_center))
    high_k_vec = high_k_vec / np.linalg.norm(high_k_vec)
    v_j = jnp.asarray(high_k_vec, dtype=jnp.float64)

    l_np = np.asarray(salto_model.l_prop, dtype=np.float64)
    old_rayleigh = float(high_k_vec @ (l_np @ high_k_vec))
    delta_l = (eigenvalue - old_rayleigh) * jnp.outer(v_j, v_j)
    g_full_planted = salto_model.g_full.at[:n_grid, :n_grid].add(delta_l)

    return salto_model._replace(
        use_c2_c3_anchoring=False,
        g_full=g_full_planted,
    )


def audit_surrogate_adjoint_amplification(
    model: LiftedOperatorModel,
    test_trajectories: Any,
    l_prop: Any,
    sensor: Any,
    *,
    cfg: BurgersConfig | None = None,
    model_name: str = "lifted_model",
    small_amp_eps: float = 1e-4,
    small_amp_center: float = 2.5,
    small_amp_width: float = 0.5,
    max_state_adjoint_err: float = 1e-10,
    max_small_amp_grad_err: float = 1e-10,
    max_origin_bias: float = 1e-12,
    max_small_amp_meas_err: float = 1e-2,
    max_state_amp_vs_exact: float = 1.05,
    max_total_amp_ratio: float = 50.0,
) -> SALTOAdjointAuditResult:
    """Audit a lifted dynamical surrogate for backward adjoint amplification and small-amp bias.

    Rejects non-finite inputs loudly via ValueError and returns structured pass/fail metrics
    with explicit failure reasons whenever any SALTO adjoint consistency invariant breaks.
    """
    require_float64()
    bcfg = BurgersConfig() if cfg is None else cfg
    bcfg.validate()
    q_te_np = check_finite_array(test_trajectories, "test_trajectories")
    l_np = check_finite_array(l_prop, "l_prop")
    sens_np = check_finite_array(sensor, "sensor")
    check_positive_scalar(small_amp_eps, "small_amp_eps")
    check_positive_scalar(small_amp_width, "small_amp_width")
    check_positive_scalar(max_state_adjoint_err, "max_state_adjoint_err")
    check_positive_scalar(max_small_amp_grad_err, "max_small_amp_grad_err")
    check_positive_scalar(max_origin_bias, "max_origin_bias")
    check_positive_scalar(max_small_amp_meas_err, "max_small_amp_meas_err")
    check_positive_scalar(max_state_amp_vs_exact, "max_state_amp_vs_exact")
    check_positive_scalar(max_total_amp_ratio, "max_total_amp_ratio")

    if q_te_np.ndim != 3 or q_te_np.shape[1] != bcfg.k_steps + 1 or q_te_np.shape[2] != bcfg.n_grid:
        raise ValueError(
            f"Expected test_trajectories shape (B, {bcfg.k_steps + 1}, {bcfg.n_grid}), "
            f"got {q_te_np.shape}."
        )
    if l_np.shape != (bcfg.n_grid, bcfg.n_grid) or sens_np.shape != (bcfg.n_grid,):
        raise ValueError("l_prop or sensor shape mismatch with BurgersConfig.n_grid.")
    if float(np.linalg.norm(sens_np)) <= 0.0:
        raise ValueError("sensor vector must have strictly positive norm.")

    # Verify model arrays are finite before scoring.
    for leaf_idx, leaf in enumerate(jax.tree_util.tree_leaves(model)):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            check_finite_array(leaf, f"model_leaf_{leaf_idx}")

    q_te_j = jnp.asarray(q_te_np, dtype=jnp.float64)
    l_j = jnp.asarray(l_np, dtype=jnp.float64)
    sens_j = jnp.asarray(sens_np, dtype=jnp.float64)

    # 1. Forward rollout accuracy vs true nonlinear Burgers and pure linear baseline.
    q_pred = jax.jit(
        lambda q0: rollout_lifted_states(
            q0,
            model.encoder,
            model.feature_scale,
            model.l_prop,
            model.g_qphi,
            model.g_phiphi,
            model.g_full,
            num_steps=bcfg.k_steps,
            use_c1_centering=model.use_c1_centering,
            use_c2_c3_anchoring=model.use_c2_c3_anchoring,
        )
    )(q_te_j[:, 0, :])

    def _linear_rollout(q0_b: Array) -> Array:
        def _step(qc: Array, _unused: None) -> tuple[Array, Array]:
            qn = qc @ l_j.T
            return qn, qn

        _, rest = lax.scan(_step, q0_b, None, length=bcfg.k_steps)
        return jnp.concatenate([q0_b[:, None, :], jnp.swapaxes(rest, 0, 1)], axis=1)

    q_lin = jax.jit(_linear_rollout)(q_te_j[:, 0, :])

    true_norm = float(jnp.linalg.norm(q_te_j[:, 1:, :]))
    fwd_diff = float(jnp.linalg.norm(q_pred[:, 1:, :] - q_te_j[:, 1:, :]))
    fwd_rel_err = fwd_diff / max(true_norm, 1e-15)
    term_norm = float(jnp.linalg.norm(q_te_j[:, -1, :]))
    term_diff = float(jnp.linalg.norm(q_pred[:, -1, :] - q_te_j[:, -1, :]))
    term_rel_err = term_diff / max(term_norm, 1e-15)
    lin_rel_err = float(jnp.linalg.norm(q_lin[:, 1:, :] - q_te_j[:, 1:, :])) / max(true_norm, 1e-15)

    # 2. Exact linear adjoint q_L^+ = (L^T)^K e_j vs lifted adjoint Z^+ = (G^T)^K [e_j; 0].
    def _exact_lin_adj(e_vec: Array) -> Array:
        def _step(z: Array, _unused: None) -> tuple[Array, None]:
            return l_j.T @ z, None

        z_f, _ = lax.scan(_step, e_vec, None, length=bcfg.k_steps)
        return z_f

    q_l_adj = jax.jit(_exact_lin_adj)(sens_j)
    z_q_adj, z_phi_adj = jax.jit(lambda s: compute_lifted_adjoint(model, s, bcfg.k_steps))(sens_j)

    sens_norm = float(jnp.linalg.norm(sens_j))
    q_l_norm = float(jnp.linalg.norm(q_l_adj))
    z_q_norm = float(jnp.linalg.norm(z_q_adj))
    z_total_norm = float(jnp.sqrt(jnp.sum(z_q_adj * z_q_adj) + jnp.sum(z_phi_adj * z_phi_adj)))

    exact_lin_norm_ratio = q_l_norm / sens_norm
    bwd_state_norm_ratio = z_q_norm / sens_norm
    bwd_total_norm_ratio = z_total_norm / sens_norm
    state_amp_vs_exact = z_q_norm / max(q_l_norm, 1e-15)
    state_adjoint_rel_err = float(jnp.linalg.norm(z_q_adj - q_l_adj)) / max(q_l_norm, 1e-15)

    # 3. Exact small-amplitude gradient at q0 = 0 and origin bias m_hat(0).
    zeros_q = jnp.zeros((bcfg.n_grid,), dtype=jnp.float64)
    origin_bias = float(jnp.abs(predict_sensor_measurement(model, z_q_adj, z_phi_adj, zeros_q)))
    grad_at_zero = jax.grad(lambda q0: predict_sensor_measurement(model, z_q_adj, z_phi_adj, q0))(
        zeros_q
    )
    small_amp_grad_rel_err = float(jnp.linalg.norm(grad_at_zero - q_l_adj)) / max(q_l_norm, 1e-15)

    # 4. Small-amplitude measurement error at I_s = small_amp_eps and O(I_s^2) remainder slope.
    x_grid = periodic_grid(bcfg.n_grid)
    unit_bump = jnp.asarray(
        periodic_gaussian_bump(
            x_grid, center=small_amp_center, width=small_amp_width, amplitude=1.0
        ),
        dtype=jnp.float64,
    )

    def _true_meas(amp: float) -> float:
        traj = burgers_rollout_kernel(
            amp * unit_bump, bcfg.k_steps, bcfg.dt, bcfg.nu, bcfg.n_substeps
        )
        return float(jnp.dot(sens_j, traj[-1]))

    def _pred_meas(amp: float) -> float:
        return float(predict_sensor_measurement(model, z_q_adj, z_phi_adj, amp * unit_bump))

    eps1 = small_amp_eps
    eps2 = 10.0 * small_amp_eps
    m_true_1 = _true_meas(eps1)
    m_pred_1 = _pred_meas(eps1)
    small_amp_meas_rel_err = abs(m_pred_1 - m_true_1) / max(abs(m_true_1), 1e-15)

    m_lin_1 = eps1 * float(jnp.dot(q_l_adj, unit_bump))
    m_lin_2 = eps2 * float(jnp.dot(q_l_adj, unit_bump))
    rem_1 = abs(m_pred_1 - m_lin_1)
    rem_2 = abs(_pred_meas(eps2) - m_lin_2)
    if rem_1 > 1e-15 and rem_2 > 1e-15:
        quad_slope = float(np.log(rem_2 / rem_1) / np.log(eps2 / eps1))
    else:
        quad_slope = 2.0

    reasons: list[str] = []
    metrics_to_check = (
        fwd_rel_err,
        term_rel_err,
        lin_rel_err,
        exact_lin_norm_ratio,
        bwd_state_norm_ratio,
        bwd_total_norm_ratio,
        state_amp_vs_exact,
        state_adjoint_rel_err,
        small_amp_grad_rel_err,
        origin_bias,
        small_amp_meas_rel_err,
        quad_slope,
    )
    if not all(np.isfinite(val) for val in metrics_to_check):
        reasons.append("non_finite_audit_metric")
    if state_adjoint_rel_err > max_state_adjoint_err:
        reasons.append(
            f"state_adjoint_error_exceeded:{state_adjoint_rel_err:.3e}>{max_state_adjoint_err:.3e}"
        )
    if small_amp_grad_rel_err > max_small_amp_grad_err:
        reasons.append(
            f"small_amp_grad_error_exceeded:"
            f"{small_amp_grad_rel_err:.3e}>{max_small_amp_grad_err:.3e}"
        )
    if origin_bias > max_origin_bias:
        reasons.append(f"origin_bias_exceeded:{origin_bias:.3e}>{max_origin_bias:.3e}")
    if small_amp_meas_rel_err > max_small_amp_meas_err:
        reasons.append(
            f"small_amp_meas_floor_exceeded:"
            f"{small_amp_meas_rel_err:.3e}>{max_small_amp_meas_err:.3e}"
        )
    if state_amp_vs_exact > max_state_amp_vs_exact:
        reasons.append(
            f"backward_state_amplification_exceeded:"
            f"{state_amp_vs_exact:.3f}>{max_state_amp_vs_exact:.3f}"
        )
    if bwd_total_norm_ratio > max_total_amp_ratio:
        reasons.append(
            f"backward_total_amplification_exceeded:"
            f"{bwd_total_norm_ratio:.3f}>{max_total_amp_ratio:.3f}"
        )

    return SALTOAdjointAuditResult(
        model_name=model_name,
        use_c1_centering=model.use_c1_centering,
        use_c2_c3_anchoring=model.use_c2_c3_anchoring,
        forward_rollout_rel_err=fwd_rel_err,
        terminal_rollout_rel_err=term_rel_err,
        linear_baseline_rollout_rel_err=lin_rel_err,
        exact_linear_adjoint_norm_ratio=exact_lin_norm_ratio,
        backward_state_norm_ratio=bwd_state_norm_ratio,
        backward_total_norm_ratio=bwd_total_norm_ratio,
        state_norm_amplification_vs_exact=state_amp_vs_exact,
        state_adjoint_rel_err=state_adjoint_rel_err,
        small_amp_grad_rel_err=small_amp_grad_rel_err,
        origin_bias=origin_bias,
        small_amp_meas_rel_err=small_amp_meas_rel_err,
        quadratic_remainder_slope=quad_slope,
        passed=len(reasons) == 0,
        failure_reasons=tuple(reasons),
    )


__all__ = [
    "DEFAULT_CHANNELS",
    "DEFAULT_HIDDEN_CHANNELS",
    "DEFAULT_HORIZON",
    "DEFAULT_KERNEL_SIZE",
    "DEFAULT_K_STEPS",
    "DEFAULT_NU",
    "DEFAULT_N_GRID",
    "DEFAULT_N_SUBSTEPS",
    "BurgersConfig",
    "ConvEncoderParams",
    "LiftedOperatorModel",
    "SALTOAdjointAuditResult",
    "analytic_heat_propagator",
    "audit_surrogate_adjoint_amplification",
    "burgers_rollout_kernel",
    "burgers_step_kernel",
    "compute_lifted_adjoint",
    "compute_linearized_propagator",
    "encode_centered",
    "encode_features",
    "encode_uncentered",
    "fit_lifted_operator",
    "generate_burgers_dataset",
    "init_conv_encoder",
    "make_planted_blowup_surrogate",
    "make_sensor_kernel",
    "periodic_gaussian_bump",
    "periodic_grid",
    "predict_sensor_measurement",
    "rollout_lifted_states",
]
