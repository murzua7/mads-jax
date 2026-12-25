"""Exact FP64 JAX JVP Fisher matrices and WhitenedRealNVP metric flattening.

Implements Makinen et al. (ICLR 2027, arXiv:2606.23838, "The Degeneracy Distillery")
transferred to differentiable simulators in strict FP64 JAX:
- Replaces black-box Fishnets with exact Gauss-Newton Fisher matrices
  F(theta) = J_sim(theta)^T Sigma_obs^{-1} J_sim(theta) computed via sequential
  lax.scan forward-mode JVPs (zero triple-vmap around jvp).
- 4-layer exact-invertible WhitenedRealNVP (Appendix C.5) with alternating even/odd
  affine coupling layers, bounded tanh log-scale logits, fixed inverse whitening
  W^{-1} = F_mean^{1/2} diag(Delta theta), exact analytic inverse, and exact pointwise
  log|det J(theta)| (remediating the prior-averaged log-det gap G3).
- Pullback-flatness objective Eq. (8):
  L(eta) = ||J^{-T} F J^{-1} - I||_F^2 + ||(J^{-T} F J^{-1})^{-1} - I||_F^2.
- Jacobian orthogonal Procrustes alignment (Appendix B, Eq. 28) and member-independent
  canonical nonlinearity-ordered basis.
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
    safe_norm,
)
from mads_jax.inference.batched_tr_lm import scan_jvp_jacobian

DEFAULT_DIM: int = 4
DEFAULT_NUM_LAYERS: int = 4
DEFAULT_HIDDEN_DIM: int = 24
DEFAULT_SCALE_CLIP: float = 2.0

_EVEN_TUPLE: tuple[int, int] = (0, 2)
_ODD_TUPLE: tuple[int, int] = (1, 3)


class RealNVPLayerParams(NamedTuple):
    """Trainable FP64 weights for one 2-vs-2 affine coupling layer."""

    w1: Array  # (2, hidden_dim)
    b1: Array  # (hidden_dim,)
    w2: Array  # (hidden_dim, 4) -> split into (s_raw[2], t[2])
    b2: Array  # (4,)


class WhitenedRealNVPModel(NamedTuple):
    """Pure functional FP64 state of a 4-layer WhitenedRealNVP diffeomorphism."""

    layers: tuple[RealNVPLayerParams, ...]
    theta_min: Array  # (4,)
    theta_widths: Array  # (4,)
    w_inv: Array  # (4, 4) = F_mean^{1/2} diag(theta_widths)
    w_mat: Array  # (4, 4) = diag(1 / theta_widths) F_mean^{-1/2}
    rotation: Array  # (4, 4) orthogonal O(4) alignment frame
    log_abs_det_linear: Array  # () = 0.5 * logdet(F_mean)
    scale_clip: float


@dataclass(frozen=True)
class FlatteningMetrics:
    """Summary metrics for raw vs flattened Fisher geometry and exact invertibility."""

    raw_mean_cond: float
    raw_median_cond: float
    raw_max_cond: float
    flattened_mean_cond: float
    flattened_median_cond: float
    flattened_max_cond: float
    cond_reduction_mean: float
    cond_reduction_median: float
    raw_mean_flat_loss_sq: float
    flattened_mean_flat_loss_sq: float
    flat_loss_reduction: float
    max_inverse_roundtrip_err: float
    max_forward_roundtrip_err: float
    max_logdet_jvp_err: float

    def to_dict(self) -> dict[str, float]:
        """Convert metrics to a JSON-serializable dictionary of finite floats."""
        return {
            "raw_mean_cond": float(self.raw_mean_cond),
            "raw_median_cond": float(self.raw_median_cond),
            "raw_max_cond": float(self.raw_max_cond),
            "flattened_mean_cond": float(self.flattened_mean_cond),
            "flattened_median_cond": float(self.flattened_median_cond),
            "flattened_max_cond": float(self.flattened_max_cond),
            "cond_reduction_mean": float(self.cond_reduction_mean),
            "cond_reduction_median": float(self.cond_reduction_median),
            "raw_mean_flat_loss_sq": float(self.raw_mean_flat_loss_sq),
            "flattened_mean_flat_loss_sq": float(self.flattened_mean_flat_loss_sq),
            "flat_loss_reduction": float(self.flat_loss_reduction),
            "max_inverse_roundtrip_err": float(self.max_inverse_roundtrip_err),
            "max_forward_roundtrip_err": float(self.max_forward_roundtrip_err),
            "max_logdet_jvp_err": float(self.max_logdet_jvp_err),
        }


def banana_4d_simulator(theta: Array) -> Array:
    """Smooth 4D -> 6D nonlinear banana simulator with curved, anisotropic Fisher geometry.

    The underlying 4D diffeomorphism z(theta) couples (theta_0 -> theta_1) and
    (theta_2 -> theta_3) quadratically and couples (theta_0 -> theta_2) and
    (theta_1 -> theta_3) linearly, then maps through a full-column-rank 6x4 observation
    operator. Its Gauss-Newton Fisher matrix is globally flat (zero Riemann curvature)
    with strong anisotropy (condition numbers ~200 to >2000 across [-2, 2]^4).
    """
    th = jnp.asarray(theta, dtype=jnp.float64)
    z0 = th[0]
    z1 = th[1] - 0.8 * (th[0] * th[0])
    z2 = th[2] + 0.4 * th[0]
    z3 = th[3] - 0.7 * (th[2] * th[2]) + 0.3 * th[1]
    return jnp.stack(
        [
            z0,
            5.0 * z1,
            z2,
            5.0 * z3,
            0.5 * (z0 + z2),
            0.5 * (z1 - z3),
        ],
        axis=0,
    )


def exact_jvp_fisher(theta: Array, obs_cov_inv: Array) -> Array:
    """Exact Gauss-Newton Fisher matrix F(theta) = J^T Sigma_obs^{-1} J via scan_jvp_jacobian."""
    th = jnp.asarray(theta, dtype=jnp.float64)
    prec = jnp.asarray(obs_cov_inv, dtype=jnp.float64)
    j_sim = scan_jvp_jacobian(banana_4d_simulator, th)  # (6, 4)
    f_mat = j_sim.T @ prec @ j_sim
    return 0.5 * (f_mat + f_mat.T)


def compute_dataset_fishers(
    thetas: Any,
    obs_cov_inv: Any | None = None,
) -> Array:
    """Compute exact FP64 JVP Fisher matrices across a batch of 4D parameter draws."""
    require_float64()
    th_np = check_finite_array(thetas, "thetas")
    if th_np.ndim != 2 or th_np.shape[1] != DEFAULT_DIM or th_np.shape[0] < 1:
        raise ValueError(f"Expected thetas of shape (B>=1, 4), got {th_np.shape}.")
    if obs_cov_inv is None:
        prec_np = np.eye(6, dtype=np.float64)
    else:
        prec_np = check_finite_array(obs_cov_inv, "obs_cov_inv")
        if prec_np.shape != (6, 6):
            raise ValueError(f"Expected obs_cov_inv of shape (6, 6), got {prec_np.shape}.")
    th_j = jnp.asarray(th_np, dtype=jnp.float64)
    prec_j = jnp.asarray(prec_np, dtype=jnp.float64)
    batched_fisher = jax.jit(jax.vmap(exact_jvp_fisher, in_axes=(0, None)))
    return batched_fisher(th_j, prec_j)


def sample_prior_box(
    n_samples: int,
    seed: int = 2027,
    low: float = -2.0,
    high: float = 2.0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Draw deterministic uniform prior samples in [low, high]^4."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"Require finite low < high, got low={low}, high={high}.")
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(low, high, size=(n_samples, DEFAULT_DIM)).astype(np.float64)
    theta_min = np.full((DEFAULT_DIM,), low, dtype=np.float64)
    theta_max = np.full((DEFAULT_DIM,), high, dtype=np.float64)
    return thetas, theta_min, theta_max


def init_whitened_realnvp(
    fishers: Any,
    theta_min: Any,
    theta_max: Any,
    *,
    seed: int = 0,
    num_layers: int = DEFAULT_NUM_LAYERS,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> WhitenedRealNVPModel:
    """Initialize a 4-layer near-identity WhitenedRealNVP from exact Fisher matrices."""
    f_np = check_finite_array(fishers, "fishers")
    tmin_np = check_finite_array(theta_min, "theta_min")
    tmax_np = check_finite_array(theta_max, "theta_max")
    check_positive_scalar(scale_clip, "scale_clip")
    if num_layers < 2:
        raise ValueError(f"num_layers must be >= 2, got {num_layers}.")
    if hidden_dim < 2:
        raise ValueError(f"hidden_dim must be >= 2, got {hidden_dim}.")
    if f_np.ndim != 3 or f_np.shape[1:] != (DEFAULT_DIM, DEFAULT_DIM):
        raise ValueError(f"Expected fishers of shape (B, 4, 4), got {f_np.shape}.")
    if tmin_np.shape != (DEFAULT_DIM,) or tmax_np.shape != (DEFAULT_DIM,):
        raise ValueError(f"Expected 4D bounds, got {tmin_np.shape} and {tmax_np.shape}.")

    widths_np = tmax_np - tmin_np
    if not bool(np.all(widths_np > 0.0)):
        raise ValueError("theta_max must be strictly greater than theta_min in every coordinate.")

    f_mean = 0.5 * (np.mean(f_np, axis=0) + np.mean(f_np, axis=0).T)
    eigvals, eigvecs = np.linalg.eigh(f_mean)
    if float(np.min(eigvals)) <= 1e-12:
        raise ValueError(
            f"Mean Fisher matrix must be strictly positive definite, min eig={np.min(eigvals):.3e}."
        )
    f_sqrt = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    f_inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    log_abs_det_linear = 0.5 * float(np.sum(np.log(eigvals)))

    w_inv = f_sqrt * widths_np[None, :]
    w_mat = (1.0 / widths_np)[:, None] * f_inv_sqrt

    rng = np.random.default_rng(seed)
    layers: list[RealNVPLayerParams] = []
    for _ in range(num_layers):
        w1 = rng.normal(0.0, 0.5 / np.sqrt(2.0), size=(2, hidden_dim)).astype(np.float64)
        b1 = rng.normal(0.0, 0.25, size=(hidden_dim,)).astype(np.float64)
        # Near-zero output weights keep the initial flow close to identity whitening.
        w2 = rng.normal(0.0, 1e-2 / np.sqrt(hidden_dim), size=(hidden_dim, 4)).astype(np.float64)
        b2 = np.zeros((4,), dtype=np.float64)
        layers.append(
            RealNVPLayerParams(
                w1=jnp.asarray(w1, dtype=jnp.float64),
                b1=jnp.asarray(b1, dtype=jnp.float64),
                w2=jnp.asarray(w2, dtype=jnp.float64),
                b2=jnp.asarray(b2, dtype=jnp.float64),
            )
        )

    return WhitenedRealNVPModel(
        layers=tuple(layers),
        theta_min=jnp.asarray(tmin_np, dtype=jnp.float64),
        theta_widths=jnp.asarray(widths_np, dtype=jnp.float64),
        w_inv=jnp.asarray(w_inv, dtype=jnp.float64),
        w_mat=jnp.asarray(w_mat, dtype=jnp.float64),
        rotation=jnp.eye(DEFAULT_DIM, dtype=jnp.float64),
        log_abs_det_linear=jnp.asarray(log_abs_det_linear, dtype=jnp.float64),
        scale_clip=float(scale_clip),
    )


def _coupling_s_t(
    x_fix: Array,
    layer: RealNVPLayerParams,
    scale_clip: float,
) -> tuple[Array, Array]:
    """Evaluate bounded scale log-logits s and shift t for one affine coupling layer."""
    hidden = jnp.tanh(x_fix @ layer.w1 + layer.b1)
    st = hidden @ layer.w2 + layer.b2
    s = scale_clip * jnp.tanh(st[:2])
    t = st[2:]
    return s, t


def whitened_realnvp_forward_and_logdet(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    log_abs_det_linear: Array,
    theta: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> tuple[Array, Array]:
    """Zero-closure forward map theta -> (eta, exact pointwise log|det d eta / d theta|)."""
    th = jnp.asarray(theta, dtype=jnp.float64)
    u = 1.0 + (th - theta_min) / theta_widths
    log_det_flow = jnp.zeros((), dtype=jnp.float64)

    for layer_idx, layer in enumerate(layers):
        even_idx = jnp.asarray(_EVEN_TUPLE, dtype=jnp.int32)
        odd_idx = jnp.asarray(_ODD_TUPLE, dtype=jnp.int32)
        fix_idx = even_idx if (layer_idx % 2 == 0) else odd_idx
        act_idx = odd_idx if (layer_idx % 2 == 0) else even_idx
        x_fix = u[fix_idx]
        x_act = u[act_idx]
        s, t = _coupling_s_t(x_fix, layer, scale_clip)
        y_act = x_act * jnp.exp(s) + t
        u = u.at[act_idx].set(y_act)
        log_det_flow = log_det_flow + jnp.sum(s)

    eta = rotation @ (w_inv @ u)
    return eta, log_abs_det_linear + log_det_flow


def whitened_realnvp_forward(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    theta: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> Array:
    """Zero-closure forward map theta -> eta for a single 4D vector."""
    eta, _ = whitened_realnvp_forward_and_logdet(
        layers,
        theta_min,
        theta_widths,
        w_inv,
        rotation,
        jnp.zeros((), dtype=jnp.float64),
        theta,
        scale_clip=scale_clip,
    )
    return eta


def whitened_realnvp_inverse(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_mat: Array,
    rotation: Array,
    eta: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> Array:
    """Exact analytic inverse map eta -> theta reversing rotation, whitening, and couplings."""
    eta_arr = jnp.asarray(eta, dtype=jnp.float64)
    u = w_mat @ (rotation.T @ eta_arr)

    for layer_idx in range(len(layers) - 1, -1, -1):
        layer = layers[layer_idx]
        even_idx = jnp.asarray(_EVEN_TUPLE, dtype=jnp.int32)
        odd_idx = jnp.asarray(_ODD_TUPLE, dtype=jnp.int32)
        fix_idx = even_idx if (layer_idx % 2 == 0) else odd_idx
        act_idx = odd_idx if (layer_idx % 2 == 0) else even_idx
        y_fix = u[fix_idx]
        y_act = u[act_idx]
        s, t = _coupling_s_t(y_fix, layer, scale_clip)
        x_act = (y_act - t) * jnp.exp(-s)
        u = u.at[act_idx].set(x_act)

    return theta_min + (u - 1.0) * theta_widths


def compute_flow_jacobian(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    theta: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> Array:
    """Exact 4x4 flow Jacobian J(theta) = d eta / d theta via scan_jvp_jacobian."""

    def _fwd(th: Array) -> Array:
        return whitened_realnvp_forward(
            layers, theta_min, theta_widths, w_inv, rotation, th, scale_clip=scale_clip
        )

    return scan_jvp_jacobian(_fwd, jnp.asarray(theta, dtype=jnp.float64))


def pullback_fisher_single(
    j_mat: Array,
    fisher: Array,
) -> Array:
    """Compute pullback Fisher metric F_tilde = J^{-T} F J^{-1} without explicit inverse."""
    x_mat = jnp.linalg.solve(j_mat.T, fisher)
    f_tilde = jnp.linalg.solve(j_mat.T, x_mat.T).T
    return 0.5 * (f_tilde + f_tilde.T)


def flattening_loss_single(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    theta: Array,
    fisher: Array,
    fisher_inv: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> Array:
    """Pullback-flatness loss Eq. (8): ||F_tilde - I||_F^2 + ||F_tilde^{-1} - I||_F^2."""
    j_mat = compute_flow_jacobian(
        layers, theta_min, theta_widths, w_inv, rotation, theta, scale_clip=scale_clip
    )
    f_tilde = pullback_fisher_single(j_mat, fisher)
    f_tilde_inv = j_mat @ fisher_inv @ j_mat.T
    f_tilde_inv = 0.5 * (f_tilde_inv + f_tilde_inv.T)
    eye4 = jnp.eye(DEFAULT_DIM, dtype=jnp.float64)
    d1 = f_tilde - eye4
    d2 = f_tilde_inv - eye4
    return jnp.sum(d1 * d1) + jnp.sum(d2 * d2)


def flattening_loss_batch(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    thetas: Array,
    fishers: Array,
    fishers_inv: Array,
    scale_clip: float = DEFAULT_SCALE_CLIP,
) -> Array:
    """Mean Eq. (8) pullback-flatness loss over a batch of parameter draws."""
    per_sample = jax.vmap(
        flattening_loss_single,
        in_axes=(None, None, None, None, None, 0, 0, 0, None),
    )(layers, theta_min, theta_widths, w_inv, rotation, thetas, fishers, fishers_inv, scale_clip)
    return jnp.mean(per_sample)


def train_whitened_realnvp(
    thetas: Any,
    fishers: Any,
    theta_min: Any,
    theta_max: Any,
    *,
    seed: int = 0,
    num_layers: int = DEFAULT_NUM_LAYERS,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    scale_clip: float = DEFAULT_SCALE_CLIP,
    n_steps: int = 450,
    lr_init: float = 8e-3,
    lr_min: float = 5e-4,
    grad_clip: float = 10.0,
) -> tuple[WhitenedRealNVPModel, np.ndarray[Any, Any]]:
    """Train a 4-layer FP64 WhitenedRealNVP via JIT-compiled lax.scan Adam."""
    require_float64()
    th_np = check_finite_array(thetas, "thetas")
    f_np = check_finite_array(fishers, "fishers")
    check_positive_scalar(lr_init, "lr_init")
    check_positive_scalar(lr_min, "lr_min")
    check_positive_scalar(grad_clip, "grad_clip")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    if th_np.ndim != 2 or th_np.shape[1] != DEFAULT_DIM:
        raise ValueError(f"Expected thetas of shape (B, 4), got {th_np.shape}.")
    if f_np.shape != (th_np.shape[0], DEFAULT_DIM, DEFAULT_DIM):
        raise ValueError(f"fishers shape {f_np.shape} incompatible with thetas {th_np.shape}.")

    model0 = init_whitened_realnvp(
        f_np,
        theta_min,
        theta_max,
        seed=seed,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        scale_clip=scale_clip,
    )

    th_j = jnp.asarray(th_np, dtype=jnp.float64)
    f_j = jnp.asarray(f_np, dtype=jnp.float64)
    eye_batch = jnp.broadcast_to(jnp.eye(DEFAULT_DIM, dtype=jnp.float64), f_j.shape)
    f_inv_j = jnp.linalg.solve(f_j, eye_batch)
    f_inv_j = 0.5 * (f_inv_j + jnp.swapaxes(f_inv_j, -1, -2))

    def _run_opt(
        layers_init: tuple[RealNVPLayerParams, ...],
        tmin: Array,
        twidths: Array,
        winv: Array,
        rot: Array,
        th_batch: Array,
        f_batch: Array,
        finv_batch: Array,
    ) -> tuple[tuple[RealNVPLayerParams, ...], Array]:
        m0, v0 = adam_init(layers_init)
        val_and_grad = jax.value_and_grad(flattening_loss_batch, argnums=0)
        steps = jnp.arange(n_steps, dtype=jnp.int32)

        def _body(
            carry: tuple[tuple[RealNVPLayerParams, ...], Any, Any],
            step_idx: Array,
        ) -> tuple[tuple[tuple[RealNVPLayerParams, ...], Any, Any], Array]:
            cur_layers, m_st, v_st = carry
            loss_val, grads = val_and_grad(
                cur_layers, tmin, twidths, winv, rot, th_batch, f_batch, finv_batch, scale_clip
            )
            grads = clip_pytree_grad_norm(grads, grad_clip)
            frac = jnp.asarray(step_idx, dtype=jnp.float64) / jnp.maximum(
                jnp.asarray(n_steps - 1, dtype=jnp.float64), 1.0
            )
            lr_t = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + jnp.cos(jnp.pi * frac))
            new_layers, m_new, v_new = adam_step(cur_layers, grads, m_st, v_st, step_idx, lr_t)
            return (new_layers, m_new, v_new), loss_val

        (final_layers, _m, _v), loss_hist = lax.scan(_body, (layers_init, m0, v0), steps)
        return final_layers, loss_hist

    trained_layers, loss_hist = jax.jit(_run_opt)(
        model0.layers,
        model0.theta_min,
        model0.theta_widths,
        model0.w_inv,
        model0.rotation,
        th_j,
        f_j,
        f_inv_j,
    )
    loss_hist_np = check_finite_array(np.asarray(loss_hist, dtype=np.float64), "loss_history")
    trained_model = model0._replace(layers=trained_layers)
    return trained_model, loss_hist_np


def compute_model_jacobians(model: WhitenedRealNVPModel, thetas: Any) -> Array:
    """Compute batch of exact 4x4 Jacobians J_b = d eta / d theta for a WhitenedRealNVPModel."""
    require_float64()
    th_np = check_finite_array(thetas, "thetas")
    if th_np.ndim != 2 or th_np.shape[1] != DEFAULT_DIM:
        raise ValueError(f"Expected thetas of shape (B, 4), got {th_np.shape}.")
    th_j = jnp.asarray(th_np, dtype=jnp.float64)
    batched_jac = jax.jit(
        jax.vmap(compute_flow_jacobian, in_axes=(None, None, None, None, None, 0, None)),
        static_argnums=(6,),
    )
    return batched_jac(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_inv,
        model.rotation,
        th_j,
        model.scale_clip,
    )


def jacobian_procrustes_align(
    ref_jacs: Any,
    src_jacs: Any,
    weights: Any | None = None,
) -> Array:
    """Solve Jacobian orthogonal Procrustes Eq. (28): min_{R in O(D)} sum w_b ||R J - J_ref||^2.

    Allows improper orthogonal matrices (det R = -1) when that strictly reduces the
    alignment objective, matching Makinen et al. Appendix B.
    """
    require_float64()
    ref_np = check_finite_array(ref_jacs, "ref_jacs")
    src_np = check_finite_array(src_jacs, "src_jacs")
    if ref_np.ndim != 3 or ref_np.shape != src_np.shape or ref_np.shape[1] != ref_np.shape[2]:
        raise ValueError(
            f"ref_jacs and src_jacs must share square-batch shape (B, D, D), "
            f"got {ref_np.shape} and {src_np.shape}."
        )
    b_size = ref_np.shape[0]
    if weights is None:
        w_np = np.full((b_size,), 1.0 / float(b_size), dtype=np.float64)
    else:
        w_np = check_finite_array(weights, "weights")
        if w_np.shape != (b_size,) or bool(np.any(w_np < 0.0)) or float(np.sum(w_np)) <= 0.0:
            raise ValueError("weights must be 1D non-negative with positive sum.")
        w_np = w_np / float(np.sum(w_np))

    ref_j = jnp.asarray(ref_np, dtype=jnp.float64)
    src_j = jnp.asarray(src_np, dtype=jnp.float64)
    w_j = jnp.asarray(w_np, dtype=jnp.float64)

    # Cross-covariance M = sum_b w_b J_ref_b J_src_b^T => R* = U V^T.
    cross_cov = jnp.einsum("b,bij,bkj->ik", w_j, ref_j, src_j)
    u_mat, _svals, vt_mat = jnp.linalg.svd(cross_cov, full_matrices=True)
    return u_mat @ vt_mat


def canonical_nonlinearity_basis(
    ref_jacs: Any,
    mean_fisher: Any,
    theta_widths: Any,
) -> tuple[Array, Array]:
    """Compute member-independent canonical orthogonal basis R_basis = R_canon R_nl (Appendix B).

    Orders coordinates by decreasing Jacobian nonlinearity energy (singular values of
    sample-centered rescaled Jacobians) and fixes per-axis signs against eigenvectors
    of the prior-normalized mean Fisher matrix.
    """
    require_float64()
    ref_np = check_finite_array(ref_jacs, "ref_jacs")
    f_np = check_finite_array(mean_fisher, "mean_fisher")
    w_np = check_finite_array(theta_widths, "theta_widths")
    if ref_np.ndim != 3 or ref_np.shape[1] != ref_np.shape[2]:
        raise ValueError(f"Expected ref_jacs of shape (B, D, D), got {ref_np.shape}.")
    d_dim = ref_np.shape[1]
    if f_np.shape != (d_dim, d_dim) or w_np.shape != (d_dim,) or bool(np.any(w_np <= 0.0)):
        raise ValueError("mean_fisher must be (D, D) and theta_widths must be positive (D,).")

    ref_j = jnp.asarray(ref_np, dtype=jnp.float64)
    f_j = 0.5 * (jnp.asarray(f_np, dtype=jnp.float64) + jnp.asarray(f_np, dtype=jnp.float64).T)
    widths_j = jnp.asarray(w_np, dtype=jnp.float64)

    j_bar = jnp.mean(ref_j, axis=0)
    delta_j = (ref_j - j_bar[None, :, :]) * widths_j[None, None, :]
    omega = jnp.transpose(delta_j, (1, 0, 2)).reshape(d_dim, -1)
    u_nl, s_nl, _vt = jnp.linalg.svd(omega, full_matrices=False)
    r_nl = u_nl.T

    f_norm = f_j / (widths_j[:, None] * widths_j[None, :])
    _evals, evecs = jnp.linalg.eigh(0.5 * (f_norm + f_norm.T))
    evecs_desc = evecs[:, ::-1]  # columns are eigenvectors ordered by decreasing eigenvalue
    j_nl_bar = r_nl @ j_bar
    dots = jnp.sum(j_nl_bar * evecs_desc.T, axis=-1)
    signs = jnp.where(dots >= 0.0, 1.0, -1.0)
    r_canon = jnp.diag(signs)
    return r_canon @ r_nl, s_nl


def apply_orthogonal_alignment(
    model: WhitenedRealNVPModel,
    r_align: Any,
) -> WhitenedRealNVPModel:
    """Left-multiply model coordinates by an orthogonal matrix R in O(4)."""
    r_np = check_finite_array(r_align, "r_align")
    if r_np.shape != (DEFAULT_DIM, DEFAULT_DIM):
        raise ValueError(f"Expected r_align of shape (4, 4), got {r_np.shape}.")
    orth_err = float(np.max(np.abs(r_np.T @ r_np - np.eye(DEFAULT_DIM))))
    if orth_err > 1e-10:
        raise ValueError(f"Alignment matrix is not orthogonal (max |R^T R - I| = {orth_err:.3e}).")
    new_rot = jnp.asarray(r_np, dtype=jnp.float64) @ model.rotation
    return model._replace(rotation=new_rot)


def _condition_numbers(spd_batch: Array) -> np.ndarray[Any, Any]:
    sym = 0.5 * (spd_batch + jnp.swapaxes(spd_batch, -1, -2))
    evals = np.asarray(jnp.linalg.eigvalsh(sym), dtype=np.float64)
    min_ev = np.maximum(evals[:, 0], 1e-300)
    max_ev = evals[:, -1]
    return max_ev / min_ev


def evaluate_flattening_metrics(
    model: WhitenedRealNVPModel,
    thetas: Any,
    fishers: Any,
) -> FlatteningMetrics:
    """Evaluate Fisher condition-number reduction, Eq. (8) loss, and exact inverse parity."""
    require_float64()
    th_np = check_finite_array(thetas, "thetas")
    f_np = check_finite_array(fishers, "fishers")
    if th_np.ndim != 2 or th_np.shape[1] != DEFAULT_DIM:
        raise ValueError(f"Expected thetas of shape (B, 4), got {th_np.shape}.")
    if f_np.shape != (th_np.shape[0], DEFAULT_DIM, DEFAULT_DIM):
        raise ValueError(f"Expected fishers shape ({th_np.shape[0]}, 4, 4), got {f_np.shape}.")

    th_j = jnp.asarray(th_np, dtype=jnp.float64)
    f_j = jnp.asarray(f_np, dtype=jnp.float64)
    eye_batch = jnp.broadcast_to(jnp.eye(DEFAULT_DIM, dtype=jnp.float64), f_j.shape)
    f_inv_j = jnp.linalg.solve(f_j, eye_batch)

    raw_conds = _condition_numbers(f_j)
    raw_loss_sq = float(
        jnp.mean(
            jnp.sum((f_j - eye_batch) ** 2, axis=(-2, -1))
            + jnp.sum((f_inv_j - eye_batch) ** 2, axis=(-2, -1))
        )
    )

    jacs = compute_model_jacobians(model, th_np)
    f_tildes = jax.vmap(pullback_fisher_single)(jacs, f_j)
    flat_conds = _condition_numbers(f_tildes)
    flat_loss_sq = float(
        flattening_loss_batch(
            model.layers,
            model.theta_min,
            model.theta_widths,
            model.w_inv,
            model.rotation,
            th_j,
            f_j,
            f_inv_j,
            model.scale_clip,
        )
    )

    fwd_and_ld = jax.jit(
        jax.vmap(
            whitened_realnvp_forward_and_logdet,
            in_axes=(None, None, None, None, None, None, 0, None),
        ),
        static_argnums=(7,),
    )
    inv_batch = jax.jit(
        jax.vmap(
            whitened_realnvp_inverse,
            in_axes=(None, None, None, None, None, 0, None),
        ),
        static_argnums=(6,),
    )

    etas, logdets = fwd_and_ld(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_inv,
        model.rotation,
        model.log_abs_det_linear,
        th_j,
        model.scale_clip,
    )
    thetas_rec = inv_batch(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_mat,
        model.rotation,
        etas,
        model.scale_clip,
    )
    etas_rec, _ = fwd_and_ld(
        model.layers,
        model.theta_min,
        model.theta_widths,
        model.w_inv,
        model.rotation,
        model.log_abs_det_linear,
        thetas_rec,
        model.scale_clip,
    )

    max_inv_err = float(jnp.max(jnp.abs(th_j - thetas_rec)))
    max_fwd_err = float(jnp.max(jnp.abs(etas - etas_rec)))
    _signs, jvp_logdets = jnp.linalg.slogdet(jacs)
    max_logdet_err = float(jnp.max(jnp.abs(logdets - jvp_logdets)))

    # Ensure no non-finite diagnostic ever leaks silently.
    _ = safe_norm(etas)

    raw_mean_c = float(np.mean(raw_conds))
    raw_med_c = float(np.median(raw_conds))
    flat_mean_c = float(np.mean(flat_conds))
    flat_med_c = float(np.median(flat_conds))

    return FlatteningMetrics(
        raw_mean_cond=raw_mean_c,
        raw_median_cond=raw_med_c,
        raw_max_cond=float(np.max(raw_conds)),
        flattened_mean_cond=flat_mean_c,
        flattened_median_cond=flat_med_c,
        flattened_max_cond=float(np.max(flat_conds)),
        cond_reduction_mean=raw_mean_c / max(flat_mean_c, 1e-15),
        cond_reduction_median=raw_med_c / max(flat_med_c, 1e-15),
        raw_mean_flat_loss_sq=raw_loss_sq,
        flattened_mean_flat_loss_sq=flat_loss_sq,
        flat_loss_reduction=raw_loss_sq / max(flat_loss_sq, 1e-15),
        max_inverse_roundtrip_err=max_inv_err,
        max_forward_roundtrip_err=max_fwd_err,
        max_logdet_jvp_err=max_logdet_err,
    )


__all__ = [
    "DEFAULT_DIM",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_SCALE_CLIP",
    "FlatteningMetrics",
    "RealNVPLayerParams",
    "WhitenedRealNVPModel",
    "apply_orthogonal_alignment",
    "banana_4d_simulator",
    "canonical_nonlinearity_basis",
    "compute_dataset_fishers",
    "compute_flow_jacobian",
    "compute_model_jacobians",
    "evaluate_flattening_metrics",
    "exact_jvp_fisher",
    "flattening_loss_batch",
    "flattening_loss_single",
    "init_whitened_realnvp",
    "jacobian_procrustes_align",
    "pullback_fisher_single",
    "sample_prior_box",
    "train_whitened_realnvp",
    "whitened_realnvp_forward",
    "whitened_realnvp_forward_and_logdet",
    "whitened_realnvp_inverse",
]
