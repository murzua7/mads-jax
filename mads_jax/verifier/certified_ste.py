"""Certified Straight-Through Estimator (STE) verification mode for Layer 3.

Certifies a two-stage Smooth -> STE operator by verifying:
1. The underlying smooth surrogate backward operator passes strict Layer 3 fidelity.
2. The STE forward pass matches the exact sharp objective to float64 tolerance (<= 1e-12).
3. The STE gradient is finite (including boundary/zero), jit/vmap-consistent, and aligned
   positively with macro directional finite differences of the exact sharp objective L_0.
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

from mads_jax.verifier.directional import (
    _flatten_target_and_bounds,
    _ray_box_limits,
    verify_gradients_directional,
)
from mads_jax.verifier.types import LayerResult, VerifierConfig

_STE_BLIND_SPOTS = (
    "Certifies macro alignment and local sharp descent at the handoff parameter point, not "
    "global unbiasedness across subsequent optimization steps if switching margins vanish.",
)


@dataclass(frozen=True)
class CertifiedSTEReport:
    """Diagnostic report emitted by Layer 3 Certified STE verification."""

    param_dim: int
    smooth_layer3_passed: bool
    forward_sharp_parity_diff: float
    macro_cosine_with_sharp: float
    sharp_descent_verified: bool
    ste_vs_smooth_grad_rel_diff: float
    jit_vmap_max_diff: float
    boundary_zero_grad_finite: bool
    wall_seconds: float
    discarded_branch_grad_finite: bool = True


def verify_certified_ste(
    smooth_objective_fn: Callable[[Any], jax.Array],
    ste_objective_fn: Callable[[Any], jax.Array],
    sharp_objective_fn: Callable[[Any], jax.Array],
    theta: jax.Array | npt.NDArray[np.float64] | Mapping[str, Any],
    bounds: (
        tuple[float, float]
        | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
        | Mapping[str, tuple[float, float]]
    ),
    config: VerifierConfig | None = None,
    *,
    n_probes: int = 32,
    seed: int = 0,
    macro_step_scale: float = 0.05,
    min_macro_cosine: float = 0.10,
    discarded_branch_params: Sequence[Any] = (),
) -> tuple[LayerResult, CertifiedSTEReport]:
    """Verify a per-switch STE operator fail-closed against smooth backward and sharp macro FD.

    Supports both flat 1-D arrays and named pytree parameter mappings.
    """
    t0 = time.perf_counter()
    cfg = config or VerifierConfig()
    errors: list[str] = []

    flat_smooth, theta_np, lo_np, hi_np, extra_pts, prep_err = _flatten_target_and_bounds(
        smooth_objective_fn, theta, bounds, discarded_branch_params=discarded_branch_params
    )
    flat_ste, _, _, _, _, prep_err_ste = _flatten_target_and_bounds(ste_objective_fn, theta, bounds)
    flat_sharp, _, _, _, _, prep_err_sharp = _flatten_target_and_bounds(
        sharp_objective_fn, theta, bounds
    )
    p_dim = int(theta_np.shape[0])

    def _fail(msg: str, smooth_ok: bool = False) -> tuple[LayerResult, CertifiedSTEReport]:
        errors.append(msg)
        rep = CertifiedSTEReport(
            param_dim=p_dim,
            smooth_layer3_passed=smooth_ok,
            forward_sharp_parity_diff=float("nan"),
            macro_cosine_with_sharp=float("nan"),
            sharp_descent_verified=False,
            ste_vs_smooth_grad_rel_diff=float("nan"),
            jit_vmap_max_diff=float("nan"),
            boundary_zero_grad_finite=False,
            wall_seconds=time.perf_counter() - t0,
            discarded_branch_grad_finite=False,
        )
        return (
            LayerResult(
                layer=3,
                name="layer3_certified_ste",
                passed=False,
                errors=tuple(errors),
                kind="verification",
                blind_spots=_STE_BLIND_SPOTS,
            ),
            rep,
        )

    first_prep = prep_err or prep_err_ste or prep_err_sharp
    if first_prep is not None:
        return _fail(first_prep)

    if not (
        np.all(np.isfinite(theta_np)) and np.all(np.isfinite(lo_np)) and np.all(np.isfinite(hi_np))
    ):
        return _fail("Non-finite theta or bounds supplied to Certified STE verifier.")
    if np.any(lo_np >= hi_np):
        return _fail("Acceptance bounds must satisfy lo < hi on every coordinate.")
    if np.any(theta_np < lo_np) or np.any(theta_np > hi_np):
        return _fail("theta lies outside declared acceptance box [lo, hi].")

    # 1. Verify underlying smooth surrogate backward operator passes strict directional Layer 3
    smooth_res, _ = verify_gradients_directional(
        flat_smooth,
        theta_np,
        (lo_np, hi_np),
        cfg,
        n_probes=n_probes,
        seed=seed,
        check_macro_fd=True,
        discarded_branch_params=extra_pts,
    )
    if not smooth_res.passed:
        errors.append(
            "Underlying smooth surrogate failed strict Layer 3: " + "; ".join(smooth_res.errors)
        )

    theta_j = jnp.asarray(theta_np, dtype=jnp.float64)
    ste_jit = jax.jit(flat_ste)
    sharp_jit = jax.jit(flat_sharp)
    ste_grad_jit = jax.jit(jax.grad(flat_ste))
    smooth_grad_jit = jax.jit(jax.grad(flat_smooth))
    ste_vmap = jax.jit(jax.vmap(flat_ste))
    sharp_vmap = jax.jit(jax.vmap(flat_sharp))

    # 2. Forward parity between STE forward pass and exact sharp objective L_0
    f_ste_eager = float(flat_ste(theta_j))
    f_ste_jit = float(ste_jit(theta_j))
    f_ste_vmap = float(ste_vmap(theta_j[None, :])[0])
    f_sharp = float(sharp_jit(theta_j))
    g_ste = np.asarray(ste_grad_jit(theta_j), dtype=np.float64)
    g_smooth = np.asarray(smooth_grad_jit(theta_j), dtype=np.float64)

    if not (
        math.isfinite(f_ste_jit)
        and math.isfinite(f_sharp)
        and bool(np.all(np.isfinite(g_ste)))
        and bool(np.all(np.isfinite(g_smooth)))
    ):
        return _fail("Non-finite STE/sharp value or gradient.", smooth_ok=smooth_res.passed)

    fwd_diff = abs(f_ste_jit - f_sharp)
    if fwd_diff > float(cfg.vmap_jit_tol):
        errors.append(
            f"STE forward pass deviates from exact sharp objective by {fwd_diff:.3e} > "
            f"{cfg.vmap_jit_tol:.3e}."
        )

    if not (math.isfinite(f_ste_eager) and math.isfinite(f_ste_vmap)):
        jit_vmap_diff = float("nan")
        errors.append("Non-finite eager or jax.vmap STE objective during jit/vmap parity check.")
    else:
        jit_vmap_diff = max(abs(f_ste_eager - f_ste_jit), abs(f_ste_vmap - f_ste_jit))
        if jit_vmap_diff > float(cfg.vmap_jit_tol):
            errors.append(
                f"STE jit/vmap trace parity violated: {jit_vmap_diff:.3e} > {cfg.vmap_jit_tol:.3e}."
            )

    # 3. Boundary, zero, and discarded-branch reverse-mode gradient finiteness for STE
    boundary_ok = True
    for pt in (lo_np, hi_np, np.clip(np.zeros_like(theta_np), lo_np, hi_np)):
        g_pt = np.asarray(ste_grad_jit(jnp.asarray(pt, dtype=jnp.float64)), dtype=np.float64)
        if not bool(np.all(np.isfinite(g_pt))):
            boundary_ok = False
    if not boundary_ok:
        errors.append("Non-finite STE gradient at acceptance boundary or zero input.")

    discarded_ok = True
    for idx_d, pt in enumerate(extra_pts):
        if not bool(np.all(np.isfinite(pt))):
            discarded_ok = False
            errors.append(f"Non-finite discarded branch probe {idx_d}.")
            continue
        g_pt = np.asarray(ste_grad_jit(jnp.asarray(pt, dtype=jnp.float64)), dtype=np.float64)
        if not bool(np.all(np.isfinite(g_pt))):
            discarded_ok = False
            errors.append(f"Non-finite STE gradient at discarded branch probe {idx_d}.")

    # 4. Macro directional alignment between g_ste and exact sharp objective L_0
    rng = np.random.default_rng(seed + 17)
    z_raw = rng.normal(0.0, 1.0, size=(n_probes, p_dim)).astype(np.float64)
    u_dirs = z_raw / np.maximum(np.linalg.norm(z_raw, axis=1, keepdims=True), 1e-15)
    h_ray = float(macro_step_scale) * math.sqrt(float(p_dim))

    sp_arr = np.zeros(n_probes, dtype=np.float64)
    sm_arr = np.zeros(n_probes, dtype=np.float64)
    for k in range(n_probes):
        sp_arr[k], sm_arr[k] = _ray_box_limits(theta_np, u_dirs[k], lo_np, hi_np, h_ray)

    pts_p = theta_np[None, :] + sp_arr[:, None] * u_dirs
    pts_m = theta_np[None, :] - sm_arr[:, None] * u_dirs
    vals_pm = np.asarray(
        sharp_vmap(jnp.asarray(np.concatenate([pts_p, pts_m], axis=0), dtype=jnp.float64)),
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(vals_pm))):
        return _fail(
            "Non-finite sharp objective during STE macro alignment check.", smooth_res.passed
        )

    d_sharp_macro = np.where(
        (sp_arr + sm_arr) > 0.0,
        (vals_pm[:n_probes] - vals_pm[n_probes:]) / np.maximum(sp_arr + sm_arr, 1e-30),
        0.0,
    )
    d_ste = u_dirs @ g_ste
    norm_ste = float(np.linalg.norm(d_ste))
    norm_mac = float(np.linalg.norm(d_sharp_macro))
    if norm_ste > 1e-12 and norm_mac > 1e-12:
        macro_cos = float(np.clip(np.dot(d_ste, d_sharp_macro) / (norm_ste * norm_mac), -1.0, 1.0))
    else:
        macro_cos = 0.0

    if macro_cos < float(min_macro_cosine):
        errors.append(
            f"STE macro cosine with sharp objective is {macro_cos:.4f} < {min_macro_cosine:.4f}."
        )

    # 5. Direct sharp descent check along -g_ste / ||g_ste||
    g_norm = float(np.linalg.norm(g_ste))
    descent_ok = False
    if g_norm > 1e-12:
        step_dir = -g_ste / g_norm
        s_max, _ = _ray_box_limits(theta_np, step_dir, lo_np, hi_np, h_ray)
        trial_scales = [s_max * f for f in (1.0, 0.5, 0.2, 0.1, 0.02) if s_max * f > 0.0]
        if trial_scales:
            cand = np.stack([theta_np + s * step_dir for s in trial_scales], axis=0)
            cand_vals = np.asarray(
                sharp_vmap(jnp.asarray(cand, dtype=jnp.float64)), dtype=np.float64
            )
            if bool(np.all(np.isfinite(cand_vals))) and float(np.min(cand_vals)) <= f_sharp + 1e-12:
                descent_ok = True
    if not descent_ok:
        errors.append(
            "STE negative gradient direction failed to achieve non-increasing sharp objective L_0."
        )

    grad_rel_diff = float(
        np.linalg.norm(g_ste - g_smooth) / max(float(np.linalg.norm(g_smooth)), 1e-12)
    )

    rep = CertifiedSTEReport(
        param_dim=p_dim,
        smooth_layer3_passed=smooth_res.passed,
        forward_sharp_parity_diff=fwd_diff,
        macro_cosine_with_sharp=macro_cos,
        sharp_descent_verified=descent_ok,
        ste_vs_smooth_grad_rel_diff=grad_rel_diff,
        jit_vmap_max_diff=jit_vmap_diff,
        boundary_zero_grad_finite=boundary_ok,
        wall_seconds=time.perf_counter() - t0,
        discarded_branch_grad_finite=discarded_ok,
    )
    res = LayerResult(
        layer=3,
        name="layer3_certified_ste",
        passed=(len(errors) == 0),
        errors=tuple(errors),
        metrics={
            "param_dim": float(p_dim),
            "forward_sharp_parity_diff": fwd_diff,
            "macro_cosine_with_sharp": macro_cos,
            "ste_vs_smooth_grad_rel_diff": grad_rel_diff,
            "wall_seconds": rep.wall_seconds,
        },
        kind="verification",
        blind_spots=_STE_BLIND_SPOTS,
    )
    return res, rep


__all__ = ["CertifiedSTEReport", "verify_certified_ste"]
