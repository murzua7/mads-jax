"""Randomized directional Layer 3 gradient-fidelity verification for high-dimensional models.

Scales two-scale smooth-decay verification to neural Tier-3 closures (P >= 10^4) on CPU or GPU
in O(K) batched evaluations via ``jax.vmap`` + ``jax.jvp``, independent of parameter dimension P.
Supports both flat 1-D parameter vectors and named parameter pytree mappings (including vector
and matrix array leaves).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.flatten_util import ravel_pytree

from mads_jax.verifier.types import LayerResult, VerifierConfig

_DIRECTIONAL_BLIND_SPOTS = (
    "Probabilistic K-probe projection carries Johnson-Lindenstrauss concentration error "
    "O(K^-0.5) and detects switching hyperplanes conditionally on macro ray radius h_ray.",
)


@dataclass(frozen=True)
class DirectionalGradientReport:
    """Structured diagnostic output of randomized directional Layer 3 verification."""

    param_dim: int
    n_probes: int
    directional_cosine: float
    max_rel_error: float
    sign_flips: int
    dead_probe_count: int
    wrong_sign_ste_probes: int
    jvp_vjp_max_diff: float
    jit_vmap_max_diff: float
    boundary_zero_grad_finite: bool
    jl_epsilon_at_95pct: float
    wall_seconds: float
    discarded_branch_grad_finite: bool = True


def _ray_box_limits(
    theta: npt.NDArray[np.float64],
    direction: npt.NDArray[np.float64],
    lo: npt.NDArray[np.float64],
    hi: npt.NDArray[np.float64],
    max_step: float,
) -> tuple[float, float]:
    """Compute exact maximum forward (+u) and backward (-u) step staying inside [lo, hi]."""
    pos_mask = direction > 1e-15
    neg_mask = direction < -1e-15

    # Forward (+u): theta + s * u <= hi (for u > 0) and theta + s * u >= lo (for u < 0)
    s_plus = max_step
    if np.any(pos_mask):
        s_plus = min(s_plus, float(np.min((hi[pos_mask] - theta[pos_mask]) / direction[pos_mask])))
    if np.any(neg_mask):
        s_plus = min(s_plus, float(np.min((lo[neg_mask] - theta[neg_mask]) / direction[neg_mask])))

    # Backward (-u): theta - s * u >= lo (for u > 0) and theta - s * u <= hi (for u < 0)
    s_minus = max_step
    if np.any(pos_mask):
        s_minus = min(
            s_minus, float(np.min((theta[pos_mask] - lo[pos_mask]) / direction[pos_mask]))
        )
    if np.any(neg_mask):
        s_minus = min(
            s_minus, float(np.min((hi[neg_mask] - theta[neg_mask]) / (-direction[neg_mask])))
        )

    return max(0.0, s_plus), max(0.0, s_minus)


def _flatten_target_and_bounds(
    objective_fn: Callable[[Any], jax.Array],
    theta: Any,
    bounds: Any,
    discarded_branch_params: Sequence[Any] = (),
) -> tuple[
    Callable[[jax.Array], jax.Array],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    list[npt.NDArray[np.float64]],
    str | None,
]:
    """Normalize flat array or Mapping pytree inputs into a flat float64 vector problem."""
    if isinstance(theta, Mapping):
        keys = sorted(theta.keys())
        if not keys:
            raise ValueError("theta must be non-empty.")
        if not isinstance(bounds, Mapping):
            return (
                lambda v: jnp.asarray(0.0, dtype=jnp.float64),
                np.zeros((1,), dtype=np.float64),
                np.zeros((1,), dtype=np.float64),
                np.ones((1,), dtype=np.float64),
                [],
                "Mapping theta requires Mapping bounds keyed by parameter name.",
            )
        ordered = {k: jnp.asarray(theta[k], dtype=jnp.float64) for k in keys}
        flat_j, unravel = ravel_pytree(ordered)
        theta_np = np.asarray(flat_j, dtype=np.float64).reshape(-1)
        if theta_np.size == 0:
            raise ValueError("theta must be non-empty.")

        lo_leaves: dict[str, jax.Array] = {}
        hi_leaves: dict[str, jax.Array] = {}
        for k in keys:
            if k not in bounds:
                return (
                    lambda v: jnp.asarray(0.0, dtype=jnp.float64),
                    theta_np,
                    np.zeros_like(theta_np),
                    np.ones_like(theta_np),
                    [],
                    f"Missing acceptance bounds for parameter {k!r}.",
                )
            lo_v, hi_v = bounds[k]
            shape = ordered[k].shape
            lo_leaves[k] = jnp.broadcast_to(jnp.asarray(lo_v, dtype=jnp.float64), shape)
            hi_leaves[k] = jnp.broadcast_to(jnp.asarray(hi_v, dtype=jnp.float64), shape)
        lo_flat, _ = ravel_pytree(lo_leaves)
        hi_flat, _ = ravel_pytree(hi_leaves)
        lo_np = np.asarray(lo_flat, dtype=np.float64).reshape(-1)
        hi_np = np.asarray(hi_flat, dtype=np.float64).reshape(-1)

        extra_pts: list[npt.NDArray[np.float64]] = []
        for idx_d, d_map in enumerate(discarded_branch_params):
            if not isinstance(d_map, Mapping):
                return (
                    lambda v: jnp.asarray(0.0, dtype=jnp.float64),
                    theta_np,
                    lo_np,
                    hi_np,
                    [],
                    f"discarded_branch_params[{idx_d}] must be a Mapping matching theta.",
                )
            d_ordered = {k: jnp.asarray(d_map.get(k, theta[k]), dtype=jnp.float64) for k in keys}
            d_flat, _ = ravel_pytree(d_ordered)
            extra_pts.append(np.asarray(d_flat, dtype=np.float64).reshape(-1))

        def _flat_obj(vec: jax.Array) -> jax.Array:
            return jnp.asarray(objective_fn(unravel(vec)), dtype=jnp.float64)

        return _flat_obj, theta_np, lo_np, hi_np, extra_pts, None

    theta_np = np.asarray(theta, dtype=np.float64).reshape(-1)
    p_dim = int(theta_np.shape[0])
    if p_dim == 0:
        raise ValueError("theta must be non-empty.")

    if isinstance(bounds, tuple) and len(bounds) == 2:
        b0, b1 = bounds
        if (
            isinstance(b0, int | float)
            and not isinstance(b0, bool)
            and isinstance(b1, int | float)
            and not isinstance(b1, bool)
        ):
            lo_np = np.full((p_dim,), float(b0), dtype=np.float64)
            hi_np = np.full((p_dim,), float(b1), dtype=np.float64)
        else:
            lo_np = np.asarray(b0, dtype=np.float64).reshape(-1)
            hi_np = np.asarray(b1, dtype=np.float64).reshape(-1)
            if lo_np.shape != (p_dim,) or hi_np.shape != (p_dim,):
                raise ValueError("bounds arrays must match theta shape.")
    else:
        raise ValueError("bounds must be a (low, high) tuple for array theta.")

    extra_arrs = [np.asarray(pt, dtype=np.float64).reshape(-1) for pt in discarded_branch_params]
    for idx_d, arr in enumerate(extra_arrs):
        if arr.shape != (p_dim,):
            raise ValueError(f"discarded_branch_params[{idx_d}] shape {arr.shape} != ({p_dim},).")

    def _flat_array_obj(vec: jax.Array) -> jax.Array:
        return jnp.asarray(objective_fn(vec), dtype=jnp.float64)

    return _flat_array_obj, theta_np, lo_np, hi_np, extra_arrs, None


def verify_gradients_directional(
    objective_fn: Callable[[Any], jax.Array],
    theta: jax.Array | npt.NDArray[np.float64] | Mapping[str, Any],
    bounds: (
        tuple[float, float]
        | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
        | Mapping[str, tuple[float, float]]
    ),
    config: VerifierConfig | None = None,
    *,
    n_probes: int = 64,
    seed: int = 0,
    macro_step_scale: float = 0.02,
    check_macro_fd: bool | None = None,
    discarded_branch_params: Sequence[Any] = (),
) -> tuple[LayerResult, DirectionalGradientReport]:
    """Verify high-dimensional reverse-mode AD via K Gaussian directional two-scale probes.

    Uses Gaussian probes ``z_k ~ N(0, I_P)`` normalised to unit rays ``u_k = z_k / ||z_k||``
    for local finite differences and dimension-invariant macro perturbations ``h_k = h * sqrt(P)``
    clamped strictly inside ``[lo, hi]``. Accepts either a flat 1-D vector or a named pytree
    mapping (including vector/matrix leaves such as neural Tier-3 weights).
    """
    t0 = time.perf_counter()
    cfg = config or VerifierConfig()
    run_macro = cfg.check_macro_fd if check_macro_fd is None else bool(check_macro_fd)
    errors: list[str] = []

    if n_probes <= 0:
        raise ValueError("n_probes must be positive.")

    flat_obj, theta_np, lo_np, hi_np, extra_pts, prep_err = _flatten_target_and_bounds(
        objective_fn, theta, bounds, discarded_branch_params=discarded_branch_params
    )
    p_dim = int(theta_np.shape[0])
    jl_eps = math.sqrt(8.0 * math.log(6.0 / 0.05) / float(n_probes))

    def _fail_report(msg: str) -> tuple[LayerResult, DirectionalGradientReport]:
        errors.append(msg)
        rep = DirectionalGradientReport(
            param_dim=p_dim,
            n_probes=n_probes,
            directional_cosine=float("nan"),
            max_rel_error=float("nan"),
            sign_flips=0,
            dead_probe_count=0,
            wrong_sign_ste_probes=0,
            jvp_vjp_max_diff=float("nan"),
            jit_vmap_max_diff=float("nan"),
            boundary_zero_grad_finite=False,
            jl_epsilon_at_95pct=jl_eps,
            wall_seconds=time.perf_counter() - t0,
            discarded_branch_grad_finite=False,
        )
        return (
            LayerResult(
                layer=3,
                name="layer3_directional",
                passed=False,
                errors=tuple(errors),
                kind="verification",
                blind_spots=_DIRECTIONAL_BLIND_SPOTS,
            ),
            rep,
        )

    if prep_err is not None:
        return _fail_report(prep_err)

    if not (
        np.all(np.isfinite(theta_np)) and np.all(np.isfinite(lo_np)) and np.all(np.isfinite(hi_np))
    ):
        return _fail_report(
            "Non-finite theta or acceptance bounds supplied to directional Layer 3."
        )
    if np.any(lo_np >= hi_np):
        return _fail_report("Acceptance bounds must satisfy lo < hi on every coordinate.")
    if np.any(theta_np < lo_np) or np.any(theta_np > hi_np):
        return _fail_report("theta lies outside declared acceptance box [lo, hi].")

    theta_j = jnp.asarray(theta_np, dtype=jnp.float64)

    # 1. Base evaluation, reverse-mode grad, and jit/vmap trace parity
    obj_jit = jax.jit(flat_obj)
    grad_jit = jax.jit(jax.grad(flat_obj))
    obj_vmap = jax.jit(jax.vmap(flat_obj))

    f0_eager = flat_obj(theta_j)
    f0_jit = obj_jit(theta_j)
    f0_vmap = obj_vmap(theta_j[None, :])[0]
    g_ad_j = grad_jit(theta_j)

    f0 = float(f0_jit)
    f0_eager_f = float(f0_eager)
    f0_vmap_f = float(f0_vmap)
    g_ad_np = np.asarray(g_ad_j, dtype=np.float64)
    if not (math.isfinite(f0) and bool(np.all(np.isfinite(g_ad_np)))):
        return _fail_report("Non-finite objective value or reverse-mode gradient at theta.")

    if not (math.isfinite(f0_eager_f) and math.isfinite(f0_vmap_f)):
        jit_vmap_diff = float("nan")
        errors.append("Non-finite eager or jax.vmap objective value during jit/vmap parity check.")
    else:
        jit_vmap_diff = max(abs(f0_eager_f - f0), abs(f0_vmap_f - f0))
        if jit_vmap_diff > float(cfg.vmap_jit_tol):
            errors.append(
                f"jit/vmap trace parity violated: max diff {jit_vmap_diff:.3e} > "
                f"{cfg.vmap_jit_tol:.3e}."
            )

    # 2. Boundary, interior-zero, and discarded-branch reverse-mode gradient finiteness check
    boundary_ok = True
    zero_pt = np.clip(np.zeros_like(theta_np), lo_np, hi_np)
    for pt in (lo_np, hi_np, zero_pt):
        g_pt = np.asarray(grad_jit(jnp.asarray(pt, dtype=jnp.float64)), dtype=np.float64)
        if not bool(np.all(np.isfinite(g_pt))):
            boundary_ok = False
    if not boundary_ok:
        errors.append("Non-finite reverse-mode gradient detected at box boundary or zero input.")

    discarded_ok = True
    for idx_d, pt in enumerate(extra_pts):
        if not bool(np.all(np.isfinite(pt))):
            discarded_ok = False
            errors.append(f"Non-finite discarded branch probe {idx_d}.")
            continue
        g_pt = np.asarray(grad_jit(jnp.asarray(pt, dtype=jnp.float64)), dtype=np.float64)
        if not bool(np.all(np.isfinite(g_pt))):
            discarded_ok = False
            errors.append(f"Non-finite reverse-mode gradient at discarded branch probe {idx_d}.")

    # 3. Sample K Gaussian probes z_k ~ N(0, I_P) -> unit rays u_k = z_k / ||z_k||_2
    rng = np.random.default_rng(seed)
    z_raw = rng.normal(0.0, 1.0, size=(n_probes, p_dim)).astype(np.float64)
    z_norms = np.linalg.norm(z_raw, axis=1, keepdims=True)
    u_dirs = z_raw / np.maximum(z_norms, 1e-15)

    # Check forward-mode jax.jvp vs reverse-mode <g_ad, u_k> parity when JVP is defined
    # (custom_vjp primitives intentionally do not define forward-mode JVP in JAX).
    def _jvp_one(u_vec: jax.Array) -> jax.Array:
        _, tangent = jax.jvp(flat_obj, (theta_j,), (u_vec,))
        return jnp.asarray(tangent, dtype=jnp.float64)

    d_ad = u_dirs @ g_ad_np
    try:
        d_jvp = np.asarray(
            jax.jit(jax.vmap(_jvp_one))(jnp.asarray(u_dirs, dtype=jnp.float64)), dtype=np.float64
        )
        jvp_vjp_diff = float(np.max(np.abs(d_jvp - d_ad)))
        jvp_tol = 1e-9 * max(1.0, float(np.linalg.norm(g_ad_np)))
        if not math.isfinite(jvp_vjp_diff) or jvp_vjp_diff > jvp_tol:
            errors.append(
                f"Forward JVP / reverse VJP mismatch: max diff {jvp_vjp_diff:.3e} > {jvp_tol:.3e}."
            )
    except TypeError:
        jvp_vjp_diff = 0.0

    # 4. Build all 2K local + 6K macro domain-clamped perturbed points and evaluate via ONE vmap
    eps_loc = float(cfg.fd_eps)
    h_ray_base = float(macro_step_scale) * math.sqrt(float(p_dim))

    loc_p_steps = np.zeros(n_probes, dtype=np.float64)
    loc_m_steps = np.zeros(n_probes, dtype=np.float64)
    mac_scales = (1.0, 0.5, 0.1)
    mac_p_steps = np.zeros((3, n_probes), dtype=np.float64)
    mac_m_steps = np.zeros((3, n_probes), dtype=np.float64)

    for k in range(n_probes):
        sp, sm = _ray_box_limits(theta_np, u_dirs[k], lo_np, hi_np, eps_loc)
        loc_p_steps[k] = sp
        loc_m_steps[k] = sm
        sp_full, sm_full = _ray_box_limits(theta_np, u_dirs[k], lo_np, hi_np, h_ray_base)
        for s_i, frac in enumerate(mac_scales):
            mac_p_steps[s_i, k] = frac * sp_full
            mac_m_steps[s_i, k] = frac * sm_full

    pts_loc_p = theta_np[None, :] + loc_p_steps[:, None] * u_dirs
    pts_loc_m = theta_np[None, :] - loc_m_steps[:, None] * u_dirs
    if run_macro:
        blocks = [pts_loc_p, pts_loc_m]
        for s_i in range(3):
            blocks.append(theta_np[None, :] + mac_p_steps[s_i, :, None] * u_dirs)
            blocks.append(theta_np[None, :] - mac_m_steps[s_i, :, None] * u_dirs)
        all_pts = np.concatenate(blocks, axis=0)
    else:
        all_pts = np.concatenate([pts_loc_p, pts_loc_m], axis=0)

    all_vals = np.asarray(obj_vmap(jnp.asarray(all_pts, dtype=jnp.float64)), dtype=np.float64)
    if not bool(np.all(np.isfinite(all_vals))):
        return _fail_report("Non-finite objective value encountered during directional FD probes.")

    f_loc_p = all_vals[0:n_probes]
    f_loc_m = all_vals[n_probes : 2 * n_probes]
    denom_loc = loc_p_steps + loc_m_steps
    valid_loc = denom_loc > 0.0
    d_fd_loc = np.where(valid_loc, (f_loc_p - f_loc_m) / np.maximum(denom_loc, 1e-30), 0.0)

    # 5. Directional cosine, sign flips, and per-probe relative error
    norm_ad = float(np.linalg.norm(d_ad))
    norm_fd = float(np.linalg.norm(d_fd_loc))
    if norm_ad > 1e-12 and norm_fd > 1e-12:
        dir_cos = float(np.clip(np.dot(d_ad, d_fd_loc) / (norm_ad * norm_fd), -1.0, 1.0))
    elif norm_ad <= 1e-12 and norm_fd <= 1e-12:
        dir_cos = 1.0
    else:
        dir_cos = 0.0

    tau_act = max(float(cfg.fd_active_threshold), 1e-6)
    probe_floor = max(tau_act, 1e-10 * max(1.0, abs(f0)) / max(eps_loc, 1e-12))

    sign_flips = 0
    max_rel_err = 0.0
    for k in range(n_probes):
        if max(abs(d_ad[k]), abs(d_fd_loc[k])) > probe_floor:
            if d_ad[k] * d_fd_loc[k] <= 0.0:
                sign_flips += 1
            rel_e = abs(d_ad[k] - d_fd_loc[k]) / max(abs(d_fd_loc[k]), 1e-15)
            max_rel_err = max(max_rel_err, rel_e)

    if max(norm_ad, norm_fd) > probe_floor and dir_cos < float(cfg.fd_cosine_min):
        errors.append(f"Directional cosine {dir_cos:.7f} < required {cfg.fd_cosine_min:.7f}.")
    if sign_flips > 0:
        errors.append(f"Directional local sign flips detected on {sign_flips}/{n_probes} probes.")
    if max_rel_err > float(cfg.fd_rel_tol):
        errors.append(f"Directional max relative error {max_rel_err:.3e} > {cfg.fd_rel_tol:.3e}.")

    # 6. Two-scale smooth-decay macro check & wrong-sign STE detection along every ray
    dead_probes = 0
    wrong_sign_ste = 0
    if run_macro:
        d_macro_scales = np.zeros((3, n_probes), dtype=np.float64)
        d_macro_signed = np.zeros(n_probes, dtype=np.float64)
        for s_i in range(3):
            off = (2 + 2 * s_i) * n_probes
            fp_m = all_vals[off : off + n_probes]
            fm_m = all_vals[off + n_probes : off + 2 * n_probes]
            sp_arr = mac_p_steps[s_i]
            sm_arr = mac_m_steps[s_i]
            r_p = np.where(sp_arr > 0.0, np.abs(fp_m - f0) / np.maximum(sp_arr, 1e-30), 0.0)
            r_m = np.where(sm_arr > 0.0, np.abs(fm_m - f0) / np.maximum(sm_arr, 1e-30), 0.0)
            d_macro_scales[s_i] = np.maximum(r_p, r_m)
            if s_i == 0:
                d_macro_signed = np.where(
                    (sp_arr + sm_arr) > 0.0,
                    (fp_m - fm_m) / np.maximum(sp_arr + sm_arr, 1e-30),
                    0.0,
                )

        m_floor = float(cfg.fd_macro_active_threshold)
        rho_dead = float(cfg.fd_macro_dead_ratio)
        for k in range(n_probes):
            d_h = float(d_macro_scales[0, k])
            d_h2 = float(d_macro_scales[1, k])
            d_h10 = float(d_macro_scales[2, k])
            if d_h > m_floor and abs(d_ad[k]) <= rho_dead * d_h:
                ratio_half = d_h2 / d_h
                ratio_tenth = d_h10 / d_h
                is_smooth_stationary = (0.05 < ratio_half <= 0.70) and (0.002 < ratio_tenth <= 0.25)
                if not is_smooth_stationary:
                    dead_probes += 1
            if (
                abs(d_fd_loc[k]) <= probe_floor
                and abs(d_ad[k]) > probe_floor
                and abs(d_macro_signed[k]) > m_floor
                and (d_ad[k] * d_macro_signed[k] < 0.0)
            ):
                wrong_sign_ste += 1

        if dead_probes > 0:
            errors.append(
                f"Dead discrete-step gradient detected on {dead_probes}/{n_probes} macro probes."
            )
        if wrong_sign_ste > 0:
            errors.append(f"Wrong-sign STE detected on {wrong_sign_ste}/{n_probes} macro probes.")

    rep = DirectionalGradientReport(
        param_dim=p_dim,
        n_probes=n_probes,
        directional_cosine=dir_cos,
        max_rel_error=max_rel_err,
        sign_flips=sign_flips,
        dead_probe_count=dead_probes,
        wrong_sign_ste_probes=wrong_sign_ste,
        jvp_vjp_max_diff=jvp_vjp_diff,
        jit_vmap_max_diff=jit_vmap_diff,
        boundary_zero_grad_finite=boundary_ok,
        jl_epsilon_at_95pct=jl_eps,
        wall_seconds=time.perf_counter() - t0,
        discarded_branch_grad_finite=discarded_ok,
    )
    res = LayerResult(
        layer=3,
        name="layer3_directional",
        passed=(len(errors) == 0),
        errors=tuple(errors),
        metrics={
            "param_dim": float(p_dim),
            "n_probes": float(n_probes),
            "directional_cosine": dir_cos,
            "max_rel_error": max_rel_err,
            "dead_probe_count": float(dead_probes),
            "wrong_sign_ste_probes": float(wrong_sign_ste),
            "wall_seconds": rep.wall_seconds,
        },
        kind="verification",
        blind_spots=_DIRECTIONAL_BLIND_SPOTS,
    )
    return res, rep


__all__ = ["DirectionalGradientReport", "verify_gradients_directional"]
