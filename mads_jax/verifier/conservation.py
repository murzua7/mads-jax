"""Layer 2 verifier: Tier-0 compile-time and runtime float64 invariant checks.

Conservation (double-entry balance sheets or conserved population groups) is one specific
family of Tier-0 invariant. Domain ontologies without conserved stocks may instead supply
callable Tier-0 invariant residual functions (such as ballot simplexes, chamber tally identities,
or bounded-domain checks) via ``verify_mads_invariants`` and ``verify_callable_invariants``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax.ledger import magnitudes as ledger_magnitudes
from mads_jax.ledger import rounding_bound
from mads_jax.ledger import totals as ledger_totals
from mads_jax.model import BuiltModel
from mads_jax.ontology import ConservedGroup, Flow, Ontology
from mads_jax.simulate import Trajectory, simulate
from mads_jax.verifier.types import LayerResult, VerifierConfig

_LAYER2_BLIND_SPOTS = (
    "Balance checks cannot catch a wrong economic or physical quantity booked with equal and "
    "opposite signs on both sides of a transfer, nor violations occurring only outside the "
    "sampled interior parameter draws.",
)


def _sample_parameter_draws(
    base_params: Mapping[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    n_draws: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate deterministic parameter draws spanning each parameter's acceptance domain."""
    rng = np.random.default_rng(seed)
    draws: list[dict[str, Any]] = [dict(base_params)]
    for _ in range(max(n_draws - 1, 0)):
        draw: dict[str, Any] = {}
        for k, v in base_params.items():
            arr = np.asarray(v, dtype=np.float64)
            if k in bounds:
                lo, hi = bounds[k]
                margin = 0.05 * (hi - lo)
                if arr.ndim == 0:
                    draw[k] = float(rng.uniform(lo + margin, hi - margin))
                else:
                    draw[k] = np.asarray(
                        rng.uniform(lo + margin, hi - margin, size=arr.shape), dtype=np.float64
                    )
            else:
                draw[k] = float(arr) if arr.ndim == 0 else arr.copy()
        draws.append(draw)
    return draws


def check_static_flow_balance(ontology: Ontology) -> tuple[list[str], int]:
    """Compile-time check that non-boundary transfer flows conserve every conserved group."""
    errors: list[str] = []
    groups = ontology.of_type(ConservedGroup)
    flows = ontology.of_type(Flow)
    checked = 0

    for gname, group in groups.items():
        members = set(group.members)
        for fname, flow in flows.items():
            if flow.kind != "transfer":
                continue
            touched = [(ref, coef) for ref, coef in flow.legs if ref in members]
            if not touched:
                continue
            checked += 1
            net = sum(float(coef) for _, coef in touched)
            if abs(net) > 1e-12:
                errors.append(
                    f"compile-time Tier-0 violation: transfer flow {fname!r} leaves net "
                    f"{net:+.6g} on conserved group {gname!r}"
                )
    return errors, checked


def verify_mads_conservation(
    model: BuiltModel,
    base_params: Mapping[str, Any],
    opening_state: dict[str, Any],
    statics: dict[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    steps: int,
    config: VerifierConfig,
    inputs: Mapping[str, Mapping[str, Any]] | None = None,
    dates: Sequence[str] | None = None,
) -> LayerResult:
    """Run compile-time and multi-draw runtime Tier-0 conservation checks on a BuiltModel."""
    errors, static_checked = check_static_flow_balance(model.ontology)
    draws = _sample_parameter_draws(base_params, bounds, config.n_conservation_draws, config.seed)
    max_abs_residual = 0.0
    max_stranded = 0.0

    for idx, draw in enumerate(draws):
        if any(not bool(np.all(np.isfinite(np.asarray(val)))) for val in draw.values()):
            errors.append(f"draw {idx}: non-finite parameter value rejected")
            continue
        p_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in draw.items()}
        init_totals = ledger_totals(model.layout, opening_state)
        init_mags = ledger_magnitudes(model.layout, opening_state)
        final_state, traj = simulate(
            model,
            p_jax,
            opening_state,
            statics,
            steps=steps,
            key=jax.random.PRNGKey(config.seed + idx),
            inputs=inputs,
            dates=dates,
        )
        assert isinstance(traj, Trajectory)
        final_mags = ledger_magnitudes(model.layout, final_state)
        for key, series in traj.totals.items():
            arr = np.asarray(series, dtype=np.float64)
            init_val = float(np.asarray(init_totals[key], dtype=np.float64))
            if not np.isfinite(init_val) or not np.all(np.isfinite(arr)):
                errors.append(f"draw {idx}: NaN or Inf detected in conserved total {key!r}")
                continue
            diff = float(np.max(np.abs(arr - init_val)))
            max_abs_residual = max(max_abs_residual, diff)
            m_sum = float(np.asarray(init_mags[key][0])) + float(np.asarray(final_mags[key][0]))
            n_terms = init_mags[key][1]
            bound = max(
                config.conservation_tol,
                float(np.asarray(rounding_bound(jnp.asarray(m_sum, dtype=jnp.float64), n_terms))),
            )
            if diff > bound:
                errors.append(
                    f"draw {idx}: conserved total {key!r} drifted by {diff:.3e} (limit {bound:.3e})"
                )
        for agent_name, stranded in traj.stranded.items():
            s_arr = np.asarray(stranded, dtype=np.float64)
            if not np.all(np.isfinite(s_arr)):
                errors.append(f"draw {idx}: NaN or Inf in stranded balance for {agent_name!r}")
                continue
            s_max = float(np.max(np.abs(s_arr)))
            max_stranded = max(max_stranded, s_max)
            if s_max > config.conservation_tol:
                errors.append(
                    f"draw {idx}: stranded balance {s_max:.3e} on {agent_name!r} "
                    f"(limit {config.conservation_tol:.3e})"
                )

    return LayerResult(
        layer=2,
        name="tier0_conservation",
        passed=len(errors) == 0,
        errors=tuple(errors),
        metrics={
            "static_flows_checked": static_checked,
            "runtime_draws_checked": len(draws),
            "max_abs_residual": max_abs_residual,
            "max_stranded": max_stranded,
            "tolerance": config.conservation_tol,
        },
        kind="verification",
        blind_spots=_LAYER2_BLIND_SPOTS,
    )


def verify_callable_conservation(
    ontology: Ontology,
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    base_params: Mapping[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
) -> LayerResult:
    """Run compile-time and multi-draw runtime Tier-0 conservation checks on any JAX simulator.

    The residual callable returns a mapping of named Tier-0 residual arrays across all timesteps
    (every entry must be identically zero within the configured conservation tolerance).
    The optional non-negative callable returns named stock or concentration arrays that must
    remain non-negative within the conservation tolerance at every step.
    """
    errors, static_checked = check_static_flow_balance(ontology)
    draws = _sample_parameter_draws(base_params, bounds, config.n_conservation_draws, config.seed)
    max_abs_residual = 0.0
    min_stock_value = float("inf")
    jitted_res = jax.jit(residual_fn)
    jitted_nonneg = jax.jit(nonnegative_fn) if nonnegative_fn is not None else None

    for idx, draw in enumerate(draws):
        if any(not bool(np.all(np.isfinite(np.asarray(val)))) for val in draw.values()):
            errors.append(f"draw {idx}: non-finite parameter value rejected")
            continue
        p_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in draw.items()}
        residuals = jitted_res(p_jax)
        if not residuals:
            errors.append(f"draw {idx}: residual_fn returned no conservation invariants")
            continue
        for name, val in residuals.items():
            arr = np.asarray(val, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                errors.append(f"draw {idx}: NaN or Inf in Tier-0 residual {name!r}")
                continue
            r_max = float(np.max(np.abs(arr)))
            max_abs_residual = max(max_abs_residual, r_max)
            if r_max > config.conservation_tol:
                errors.append(
                    f"draw {idx}: Tier-0 residual {name!r} = {r_max:.3e} "
                    f"exceeds limit {config.conservation_tol:.3e}"
                )

        if jitted_nonneg is not None:
            stocks = jitted_nonneg(p_jax)
            for name, val in stocks.items():
                arr = np.asarray(val, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    errors.append(f"draw {idx}: NaN or Inf in non-negative stock {name!r}")
                    continue
                s_min = float(np.min(arr))
                min_stock_value = min(min_stock_value, s_min)
                if s_min < -config.conservation_tol:
                    errors.append(f"draw {idx}: positivity violation on {name!r}: min={s_min:.3e}")

    return LayerResult(
        layer=2,
        name="tier0_conservation",
        passed=len(errors) == 0,
        errors=tuple(errors),
        metrics={
            "static_flows_checked": static_checked,
            "runtime_draws_checked": len(draws),
            "max_abs_residual": max_abs_residual,
            "min_stock_value": 0.0 if min_stock_value == float("inf") else min_stock_value,
            "tolerance": config.conservation_tol,
        },
        kind="verification",
        blind_spots=_LAYER2_BLIND_SPOTS,
    )


def verify_mads_invariants(
    model: BuiltModel,
    base_params: Mapping[str, Any],
    opening_state: dict[str, Any],
    statics: dict[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    steps: int,
    config: VerifierConfig,
    inputs: Mapping[str, Mapping[str, Any]] | None = None,
    dates: Sequence[str] | None = None,
    invariant_residual_fn: Callable[[dict[str, Any], Trajectory], Mapping[str, jax.Array]]
    | None = None,
) -> LayerResult:
    """Run compile-time and multi-draw runtime Tier-0 invariant checks on a BuiltModel.

    Verifies every conserved stock or group declared in the ontology AND any domain-specific
    Tier-0 constitutive invariants (such as exclusive-choice ballot simplexes or chamber tally
    identities) returned by ``invariant_residual_fn(final_state, trajectory)``.
    """
    errors, static_checked = check_static_flow_balance(model.ontology)
    draws = _sample_parameter_draws(base_params, bounds, config.n_conservation_draws, config.seed)
    max_abs_residual = 0.0
    max_stranded = 0.0
    invariants_checked = 0

    for idx, draw in enumerate(draws):
        if any(not bool(np.all(np.isfinite(np.asarray(val)))) for val in draw.values()):
            errors.append(f"draw {idx}: non-finite parameter value rejected")
            continue
        p_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in draw.items()}
        init_totals = ledger_totals(model.layout, opening_state)
        init_mags = ledger_magnitudes(model.layout, opening_state)
        final_state, traj = simulate(
            model,
            p_jax,
            opening_state,
            statics,
            steps=steps,
            key=jax.random.PRNGKey(config.seed + idx),
            inputs=inputs,
            dates=dates,
        )
        assert isinstance(traj, Trajectory)
        final_mags = ledger_magnitudes(model.layout, final_state)
        for key, series in traj.totals.items():
            arr = np.asarray(series, dtype=np.float64)
            init_val = float(np.asarray(init_totals[key], dtype=np.float64))
            if not np.isfinite(init_val) or not np.all(np.isfinite(arr)):
                errors.append(f"draw {idx}: NaN or Inf detected in conserved total {key!r}")
                continue
            diff = float(np.max(np.abs(arr - init_val)))
            max_abs_residual = max(max_abs_residual, diff)
            m_sum = float(np.asarray(init_mags[key][0])) + float(np.asarray(final_mags[key][0]))
            n_terms = init_mags[key][1]
            bound = max(
                config.conservation_tol,
                float(np.asarray(rounding_bound(jnp.asarray(m_sum, dtype=jnp.float64), n_terms))),
            )
            if diff > bound:
                errors.append(
                    f"draw {idx}: conserved total {key!r} drifted by {diff:.3e} (limit {bound:.3e})"
                )
        for agent_name, stranded in traj.stranded.items():
            s_arr = np.asarray(stranded, dtype=np.float64)
            if not np.all(np.isfinite(s_arr)):
                errors.append(f"draw {idx}: NaN or Inf in stranded balance for {agent_name!r}")
                continue
            s_max = float(np.max(np.abs(s_arr)))
            max_stranded = max(max_stranded, s_max)
            if s_max > config.conservation_tol:
                errors.append(
                    f"draw {idx}: stranded balance {s_max:.3e} on {agent_name!r} "
                    f"(limit {config.conservation_tol:.3e})"
                )
        if invariant_residual_fn is not None:
            inv_res = invariant_residual_fn(final_state, traj)
            if not inv_res:
                errors.append(f"draw {idx}: invariant_residual_fn returned no Tier-0 residuals")
            for inv_name, inv_val in inv_res.items():
                invariants_checked += 1
                arr = np.asarray(inv_val, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    errors.append(f"draw {idx}: NaN or Inf in Tier-0 invariant {inv_name!r}")
                    continue
                r_max = float(np.max(np.abs(arr)))
                max_abs_residual = max(max_abs_residual, r_max)
                if r_max > config.conservation_tol:
                    errors.append(
                        f"draw {idx}: Tier-0 invariant {inv_name!r} = {r_max:.3e} "
                        f"exceeds limit {config.conservation_tol:.3e}"
                    )

    return LayerResult(
        layer=2,
        name="tier0_invariants",
        passed=len(errors) == 0,
        errors=tuple(errors),
        metrics={
            "static_flows_checked": static_checked,
            "runtime_draws_checked": len(draws),
            "domain_invariants_checked": invariants_checked,
            "max_abs_residual": max_abs_residual,
            "max_stranded": max_stranded,
            "tolerance": config.conservation_tol,
        },
        kind="verification",
        blind_spots=_LAYER2_BLIND_SPOTS,
    )


def verify_callable_invariants(
    ontology: Ontology,
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    base_params: Mapping[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
) -> LayerResult:
    """Domain-general Tier-0 invariant verifier for any JAX simulator."""
    res = verify_callable_conservation(
        ontology,
        residual_fn,
        base_params,
        bounds,
        config,
        nonnegative_fn=nonnegative_fn,
    )
    return LayerResult(
        layer=res.layer,
        name="tier0_invariants",
        passed=res.passed,
        errors=res.errors,
        metrics=res.metrics,
        kind=res.kind,
        blind_spots=res.blind_spots,
    )
