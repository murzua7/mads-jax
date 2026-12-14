"""Layer 3 verifier: two-scale FD gradient fidelity, channel splits, restoration, and JAX checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mads_jax.verifier.types import (
    BranchActivationReport,
    ExactRuleRestorationReport,
    GradientFidelityReport,
    LayerResult,
    ParamChannel,
    VerifierConfig,
)

_LAYER3_BLIND_SPOTS = (
    "Conditional on macro step radius h: a discrete threshold farther than h from theta, or "
    "opposing discontinuities cancelling identically across (h, h/2, h/10), is not visible "
    "at a single parameter point.",
)


def _to_jax_params(params: Mapping[str, float]) -> dict[str, jax.Array]:
    return {k: jnp.asarray(float(v), dtype=jnp.float64) for k, v in params.items()}


def _flatten_dict(values: Mapping[str, Any], keys: Sequence[str]) -> npt.NDArray[np.float64]:
    return np.asarray(
        [float(np.asarray(values[k], dtype=np.float64)) for k in keys], dtype=np.float64
    )


def _clamped_fd_batch(
    vmapped_obj: Callable[[dict[str, jax.Array]], jax.Array],
    params: Mapping[str, float],
    f0: float,
    keys: Sequence[str],
    eps: float,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    max_bound_fraction: float | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute domain-clamped central and one-sided FD via a single batched jax.vmap call."""
    n = len(keys)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty

    h_plus = np.zeros(n, dtype=np.float64)
    h_minus = np.zeros(n, dtype=np.float64)
    plus_rows = {k: np.full(n, float(params[k]), dtype=np.float64) for k in keys}
    minus_rows = {k: np.full(n, float(params[k]), dtype=np.float64) for k in keys}

    for i, key in enumerate(keys):
        x0 = float(params[key])
        step = eps
        if bounds is not None and max_bound_fraction is not None and key in bounds:
            lo, hi = bounds[key]
            step = min(eps, max_bound_fraction * (hi - lo))
        if bounds is not None and key in bounds:
            lo, hi = bounds[key]
            hp = min(step, max(0.0, hi - x0))
            hm = min(step, max(0.0, x0 - lo))
        else:
            hp = step
            hm = step
        h_plus[i] = hp
        h_minus[i] = hm
        plus_rows[key][i] = x0 + hp
        minus_rows[key][i] = x0 - hm

    batch = {
        k: jnp.asarray(np.concatenate([plus_rows[k], minus_rows[k]]), dtype=jnp.float64)
        for k in keys
    }
    vals = np.asarray(vmapped_obj(batch), dtype=np.float64)
    f_plus = vals[:n]
    f_minus = vals[n:]

    central = np.zeros(n, dtype=np.float64)
    one_sided = np.zeros(n, dtype=np.float64)
    for i in range(n):
        hp = float(h_plus[i])
        hm = float(h_minus[i])
        fp = float(f_plus[i])
        fm = float(f_minus[i])
        if hp > 0.0 and hm > 0.0:
            central[i] = (fp - fm) / (hp + hm)
            one_sided[i] = max(abs(fp - f0) / hp, abs(fm - f0) / hm)
        elif hp > 0.0:
            central[i] = (fp - f0) / hp
            one_sided[i] = abs(fp - f0) / hp
        elif hm > 0.0:
            central[i] = (f0 - fm) / hm
            one_sided[i] = abs(f0 - fm) / hm
    return central, one_sided


def _cosine_and_errors(
    ad: npt.NDArray[np.float64],
    fd: npt.NDArray[np.float64],
    active_threshold: float,
    skip_mask: npt.NDArray[np.bool_],
    *,
    f0_abs: float = 0.0,
    fd_eps: float = 1e-6,
    fd_rel_tol: float = 1e-5,
) -> tuple[float, float, int, int]:
    keep = ~skip_mask
    ad_k = ad[keep]
    fd_k = fd[keep]
    if ad_k.size == 0:
        return 1.0, 0.0, 0, 0

    norm_ad = float(np.linalg.norm(ad_k))
    norm_fd = float(np.linalg.norm(fd_k))
    if norm_ad == 0.0 and norm_fd == 0.0:
        cosine = 1.0
    elif norm_ad == 0.0 or norm_fd == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.clip(np.dot(ad_k, fd_k) / (norm_ad * norm_fd), -1.0, 1.0))

    # Per-coordinate IEEE-754 float64 roundoff floors (no cross-coordinate scale_max masking):
    # central FD roundoff scales as u * |f0| / fd_eps. Sign fidelity holds whenever
    # max(|ad|, |fd|) >> roundoff, whereas 5-digit relative accuracy requires >> roundoff / rel_tol.
    eps64 = float(np.finfo(np.float64).eps)
    fd_roundoff = eps64 * f0_abs / max(fd_eps, 1e-18)
    sign_floor = max(active_threshold, 10.0 * fd_roundoff)
    rel_floor = max(active_threshold, 2.0 * fd_roundoff / max(fd_rel_tol, 1e-12))

    mag = np.maximum(np.abs(ad_k), np.abs(fd_k))
    sign_active = mag > sign_floor
    rel_active = mag > rel_floor
    n_active = int(np.sum(sign_active))
    if n_active == 0:
        return cosine, 0.0, 0, 0

    sign_flips = int(np.sum((ad_k[sign_active] * fd_k[sign_active]) <= 0.0))
    if np.any(rel_active):
        rel_errors = np.abs(ad_k[rel_active] - fd_k[rel_active]) / np.maximum(
            np.abs(fd_k[rel_active]), 1e-12
        )
        max_rel = float(np.max(rel_errors))
    else:
        max_rel = 0.0
    return cosine, max_rel, sign_flips, n_active


def verify_gradients(
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array],
    params: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    param_channels: Mapping[str, ParamChannel] | None = None,
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    discarded_branch_params: Sequence[Mapping[str, float]] = (),
) -> tuple[LayerResult, GradientFidelityReport]:
    """Run Layer 3 gradient-fidelity, channel-split, restoration, and JAX contract checks."""
    errors: list[str] = []
    warnings: list[str] = []
    keys = sorted(params.keys())

    if any(not np.isfinite(float(params[k])) for k in keys):
        errors.append("non-finite input parameter rejected by Layer 3")
        report = GradientFidelityReport(
            passed=False,
            cosine_similarity=float("nan"),
            max_relative_error=float("nan"),
            sign_flips=0,
            active_coordinates=0,
            channel_metrics={},
            jit_max_diff=float("nan"),
            vmap_max_diff=float("nan"),
            boundary_grad_finite=False,
            zero_grad_finite=False,
            discarded_branch_grad_finite=False,
            errors=tuple(errors),
        )
        return (
            LayerResult(
                layer=3,
                name="gradient_fidelity",
                passed=False,
                errors=tuple(errors),
                kind="verification",
                blind_spots=_LAYER3_BLIND_SPOTS,
            ),
            report,
        )

    p_jax = _to_jax_params(params)
    jitted_obj = jax.jit(objective_fn)
    vmapped_obj = jax.jit(jax.vmap(objective_fn))
    grad_fn = jax.jit(jax.grad(objective_fn))

    # 1. Eager objective (for jit parity), jitted reverse-mode gradient, and domain-clamped local FD
    eager_val = float(np.asarray(objective_fn(p_jax), dtype=np.float64))
    ad_dict = grad_fn(p_jax)
    ad_vec = _flatten_dict(ad_dict, keys)
    fd_vec, _ = _clamped_fd_batch(vmapped_obj, params, eager_val, keys, config.fd_eps, bounds)

    if not np.isfinite(eager_val):
        errors.append(f"non-finite objective value {eager_val!r}")
    if not np.all(np.isfinite(ad_vec)):
        errors.append("non-finite reverse-mode jax.grad detected at base parameters")
    if not np.all(np.isfinite(fd_vec)):
        errors.append("non-finite central finite-difference derivative detected")

    skip_set = set(config.declared_slope_departures)
    skip_mask = np.asarray([k in skip_set for k in keys], dtype=bool)

    if np.all(np.isfinite(ad_vec)) and np.all(np.isfinite(fd_vec)):
        cosine, max_rel, sign_flips, n_active = _cosine_and_errors(
            ad_vec,
            fd_vec,
            config.fd_active_threshold,
            skip_mask,
            f0_abs=abs(eager_val),
            fd_eps=config.fd_eps,
            fd_rel_tol=config.fd_rel_tol,
        )
        if n_active > 0 and cosine < config.fd_cosine_min:
            errors.append(f"FD cosine similarity {cosine:.8f} below bar {config.fd_cosine_min:.8f}")
        if sign_flips > 0:
            errors.append(f"detected {sign_flips} pathwise gradient sign flip(s) against FD")
        if n_active > 0 and max_rel > config.fd_rel_tol:
            errors.append(
                f"max relative AD/FD discrepancy {max_rel:.3e} exceeds bar {config.fd_rel_tol:.3e}"
            )
    else:
        cosine, max_rel, sign_flips, n_active = float("nan"), float("nan"), 0, 0

    # 1b. Two-scale + smooth-decay (h, h/2, h/10) macro FD gate: catches dead hard steps
    # (single jumps, symmetric double crossings, and multi-step staircases) and wrong-sign STEs
    # without falsely rejecting smooth C^2 stationary minima (including on narrow boxes).
    dead_coords: list[str] = []
    macro_sign_flips = 0
    macro_cosine: float | None = None
    if config.check_macro_fd and np.all(np.isfinite(ad_vec)) and np.isfinite(eager_val):
        fd_macro_c, d_full = _clamped_fd_batch(
            vmapped_obj,
            params,
            eager_val,
            keys,
            config.fd_macro_eps,
            bounds=bounds,
            max_bound_fraction=0.1,
        )
        _, d_half = _clamped_fd_batch(
            vmapped_obj,
            params,
            eager_val,
            keys,
            0.5 * config.fd_macro_eps,
            bounds=bounds,
            max_bound_fraction=0.05,
        )
        _, d_tenth = _clamped_fd_batch(
            vmapped_obj,
            params,
            eager_val,
            keys,
            0.1 * config.fd_macro_eps,
            bounds=bounds,
            max_bound_fraction=0.01,
        )
        if not (
            np.all(np.isfinite(fd_macro_c))
            and np.all(np.isfinite(d_full))
            and np.all(np.isfinite(d_half))
            and np.all(np.isfinite(d_tenth))
        ):
            errors.append("non-finite macro-scale finite-difference derivative detected")
        else:
            m_cos, _, _, _ = _cosine_and_errors(
                ad_vec, fd_macro_c, config.fd_macro_active_threshold, skip_mask
            )
            macro_cosine = m_cos
            m_floor = config.fd_macro_active_threshold
            for i, key in enumerate(keys):
                if skip_mask[i]:
                    continue
                a_val = float(ad_vec[i])
                c_val = float(fd_macro_c[i])
                full_var = float(d_full[i])
                half_var = float(d_half[i])
                tenth_var = float(d_tenth[i])
                if full_var > m_floor and abs(a_val) <= config.fd_macro_dead_ratio * full_var:
                    # Smooth C^2 stationary points decay monotonically as O(s):
                    # half_var / full_var in (0.05, 0.70] and
                    # tenth_var / full_var in (0.002, 0.25].
                    # Isolated hard steps vanish once s < delta or grow as O(1/s), and
                    # non-mimicking staircases violate the smooth-decay ratio band.
                    r_half = half_var / full_var
                    r_tenth = tenth_var / full_var
                    is_smooth_stationary = (0.05 < r_half <= 0.70) and (0.002 < r_tenth <= 0.25)
                    if not is_smooth_stationary:
                        dead_coords.append(key)
                if (
                    abs(float(fd_vec[i])) <= config.fd_active_threshold
                    and abs(a_val) > config.fd_active_threshold
                    and abs(c_val) > m_floor
                    and (a_val * c_val) < 0.0
                ):
                    errors.append(
                        f"two-scale FD gate detected wrong-sign surrogate on locally dead "
                        f"coordinate {key!r}"
                    )
                elif abs(c_val) > m_floor and (a_val * c_val) < 0.0:
                    macro_sign_flips += 1
            if dead_coords:
                errors.append(
                    "two-scale FD gate detected dead zero-gradient threshold coordinate(s): "
                    + ", ".join(dead_coords)
                )
            if macro_sign_flips > 0:
                warnings.append(
                    f"macro-scale FD differed in sign on {macro_sign_flips} coordinate(s) "
                    "(can occur near quadratic loss minima; local FD governs sign fidelity)"
                )

    # 2. Channel-split Jacobian metrics (continuous vs smooth_switch vs hybrid)
    channel_metrics: dict[str, dict[str, float]] = {}
    if param_channels is not None and np.all(np.isfinite(ad_vec)) and np.all(np.isfinite(fd_vec)):
        for channel in sorted(set(param_channels.values())):
            idx = np.asarray(
                [i for i, k in enumerate(keys) if param_channels.get(k) == channel], dtype=int
            )
            if idx.size == 0:
                continue
            ch_cos, ch_rel, ch_flips, ch_active = _cosine_and_errors(
                ad_vec[idx],
                fd_vec[idx],
                config.fd_active_threshold,
                skip_mask[idx],
                f0_abs=abs(eager_val),
                fd_eps=config.fd_eps,
                fd_rel_tol=config.fd_rel_tol,
            )
            channel_metrics[channel] = {
                "cosine": ch_cos,
                "max_relative_error": ch_rel,
                "sign_flips": float(ch_flips),
                "active_coordinates": float(ch_active),
            }

    # 3. Mandatory JAX contract: jit and vmap parity
    jitted_val = float(np.asarray(jitted_obj(p_jax), dtype=np.float64))
    jit_diff = abs(jitted_val - eager_val) if np.isfinite(jitted_val) else float("inf")
    if not np.isfinite(jit_diff) or jit_diff > config.vmap_jit_tol:
        errors.append(f"jax.jit parity failed: diff={jit_diff:.3e} > {config.vmap_jit_tol:.3e}")

    batched_params = {k: jnp.stack([p_jax[k], p_jax[k]], axis=0) for k in keys}
    vmap_vals = np.asarray(vmapped_obj(batched_params), dtype=np.float64)
    vmap_diff = (
        float(np.max(np.abs(vmap_vals - eager_val)))
        if np.all(np.isfinite(vmap_vals))
        else float("inf")
    )
    if not np.isfinite(vmap_diff) or vmap_diff > config.vmap_jit_tol:
        errors.append(f"jax.vmap parity failed: diff={vmap_diff:.3e} > {config.vmap_jit_tol:.3e}")

    # 4. Mandatory JAX contract: boundary, zero (when inside bounds), and discarded branch grads
    boundary_ok = True
    if bounds:
        low_p = {k: bounds[k][0] if k in bounds else params[k] for k in keys}
        high_p = {k: bounds[k][1] if k in bounds else params[k] for k in keys}
        for label, probe_p in (("lower_bound", low_p), ("upper_bound", high_p)):
            g = _flatten_dict(grad_fn(_to_jax_params(probe_p)), keys)
            if not np.all(np.isfinite(g)):
                boundary_ok = False
                errors.append(f"non-finite jax.grad at {label} parameter boundary")

    zero_p = {
        k: (0.0 if (k not in bounds or bounds[k][0] <= 0.0 <= bounds[k][1]) else bounds[k][0])
        for k in keys
    }
    zero_g = _flatten_dict(grad_fn(_to_jax_params(zero_p)), keys)
    zero_ok = bool(np.all(np.isfinite(zero_g)))
    if not zero_ok:
        errors.append("non-finite jax.grad at exact zero parameter inputs")

    discarded_ok = True
    for idx_d, d_params in enumerate(discarded_branch_params):
        dg = _flatten_dict(grad_fn(_to_jax_params(d_params)), keys)
        if not np.all(np.isfinite(dg)):
            discarded_ok = False
            errors.append(f"non-finite jax.grad at discarded branch probe {idx_d}")

    # 5. Exact-rule restoration check (smooth surrogate vs unsmoothed sharp discrete rule)
    restoration_report: ExactRuleRestorationReport | None = None
    if sharp_objective_fn is not None:
        sharp_val = float(np.asarray(sharp_objective_fn(p_jax), dtype=np.float64))
        if not np.isfinite(sharp_val):
            errors.append("non-finite sharp-rule objective in exact-rule restoration check")
        else:
            obj_diff = abs(eager_val - sharp_val)
            rel_obj_diff = obj_diff / max(abs(sharp_val), 1e-12)
            max_state_diff = obj_diff
            if smooth_trajectory_fn is not None and sharp_trajectory_fn is not None:
                sm_tr = np.asarray(smooth_trajectory_fn(p_jax), dtype=np.float64)
                sh_tr = np.asarray(sharp_trajectory_fn(p_jax), dtype=np.float64)
                if not (np.all(np.isfinite(sm_tr)) and np.all(np.isfinite(sh_tr))):
                    errors.append("non-finite trajectory in exact-rule restoration check")
                else:
                    max_state_diff = float(np.max(np.abs(sm_tr - sh_tr)))
            restoration_report = ExactRuleRestorationReport(
                max_state_diff=max_state_diff,
                objective_diff=obj_diff,
                relative_objective_diff=rel_obj_diff,
            )

    # 6. Branch activation log (flags dormant branches including saturated smooth sigmoids)
    branch_report: BranchActivationReport | None = None
    if branch_probe_fn is not None:
        raw_branches = branch_probe_fn(p_jax)
        activations: dict[str, float] = {}
        dormant: list[str] = []
        for bname, bmask in sorted(raw_branches.items()):
            arr = np.asarray(bmask, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                errors.append(f"non-finite branch activation mask for {bname!r}")
                continue
            frac = float(np.mean(arr))
            activations[bname] = frac
            if frac <= 1e-3 or frac >= 1.0 - 1e-3:
                dormant.append(bname)
                warnings.append(
                    f"branch {bname!r} has near-constant activation fraction {frac:.4f} "
                    "(one side was effectively never exercised in rollout)"
                )
        branch_report = BranchActivationReport(
            activations=activations, dormant_branches=tuple(dormant)
        )

    passed = len(errors) == 0
    report = GradientFidelityReport(
        passed=passed,
        cosine_similarity=cosine,
        max_relative_error=max_rel,
        sign_flips=sign_flips,
        active_coordinates=n_active,
        channel_metrics=channel_metrics,
        jit_max_diff=jit_diff,
        vmap_max_diff=vmap_diff,
        boundary_grad_finite=boundary_ok,
        zero_grad_finite=zero_ok,
        discarded_branch_grad_finite=discarded_ok,
        exact_rule_restoration=restoration_report,
        branch_activations=branch_report,
        dead_threshold_coordinates=tuple(dead_coords),
        macro_sign_flips=macro_sign_flips,
        macro_cosine_similarity=macro_cosine,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
    layer_res = LayerResult(
        layer=3,
        name="gradient_fidelity",
        passed=passed,
        errors=tuple(errors),
        warnings=tuple(warnings),
        metrics={
            "cosine_similarity": cosine,
            "max_relative_error": max_rel,
            "sign_flips": sign_flips,
            "active_coordinates": n_active,
            "dead_threshold_count": len(dead_coords),
            "macro_sign_flips": macro_sign_flips,
            "macro_cosine_similarity": macro_cosine,
            "jit_max_diff": jit_diff,
            "vmap_max_diff": vmap_diff,
            "boundary_grad_finite": boundary_ok,
            "zero_grad_finite": zero_ok,
            "discarded_branch_grad_finite": discarded_ok,
        },
        kind="verification",
        blind_spots=_LAYER3_BLIND_SPOTS,
    )
    return layer_res, report
