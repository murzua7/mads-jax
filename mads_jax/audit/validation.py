"""Validation: Tier-2a/2b disjointness, three-stage reporting, and regularity sensitivities.

A regularity serves as a held-out validation target (Tier 2b) when ``role == "held_out"`` and
it names an observation map. Regularities with ``role == "soft_penalty"`` belong to Tier 2a and
are excluded from held-out validation so no regularity can occupy both roles simultaneously.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from mads_jax.model import BuiltModel
from mads_jax.ontology import Ontology, Regularity


@dataclass
class ValidationResult:
    regularity: str
    observation: str
    summary: str  # "end" or "mean"
    reference: float
    value: float
    gap: float  # value - reference


@dataclass(frozen=True)
class ThreeStageResult:
    """Three-stage Tier-2b diagnostic across opening, untrained rollout, and trained rollout."""

    regularity: str
    observation: str
    summary: str
    reference: float
    opening_value: float
    untrained_value: float
    trained_value: float
    opening_gap: float
    untrained_gap: float
    trained_gap: float
    changed_by_dynamics: bool


@dataclass(frozen=True)
class RegularitySensitivity:
    """Gradient sensitivity of a Tier-2 regularity with respect to Tier-3 parameters."""

    regularity: str
    grad_norm: float
    max_param_grad: float
    sensitive_params: tuple[str, ...]
    is_vacuous: bool


def check_tier2_disjointness(
    ontology: Ontology,
    *,
    soft_penalty_names: Sequence[str] = (),
    held_out_names: Sequence[str] = (),
) -> list[str]:
    """Verify Tier-2a soft penalties and Tier-2b held-out targets are strictly disjoint."""
    errors: list[str] = []
    soft_set = set(soft_penalty_names)
    held_set = set(held_out_names)
    for overlap in sorted(soft_set & held_set):
        errors.append(
            f"Tier-2a/2b disjointness violation: regularity {overlap!r} appears in both "
            "soft_penalty_names and held_out_names"
        )
    regs = ontology.of_type(Regularity)
    for name in sorted(soft_set):
        reg = regs.get(name)
        if reg is not None and reg.role == "held_out":
            errors.append(
                f"Tier-2a/2b disjointness violation: {name!r} is declared held_out (Tier 2b) "
                "in ontology but used as a soft penalty (Tier 2a)"
            )
    for name in sorted(held_set):
        reg = regs.get(name)
        if reg is not None and reg.role == "soft_penalty":
            errors.append(
                f"Tier-2a/2b disjointness violation: {name!r} is declared soft_penalty (Tier 2a) "
                "in ontology but scored as a held-out validation target (Tier 2b)"
            )
    return errors


def linked_regularities(
    model: BuiltModel, *, role: str | None = "held_out"
) -> dict[str, Regularity]:
    """The regularities that name an observation the model implements.

    Defaults to ``role="held_out"`` (Tier 2b) so Tier-2a soft-penalty regularities stay out of
    held-out validation. Pass ``role=None`` to list all linked regularities regardless of role.
    """
    implemented = {r.name for r in model.observations}
    return {
        n: g
        for n, g in model.ontology.of_type(Regularity).items()
        if g.observation and g.observation in implemented and (role is None or g.role == role)
    }


def _summarise_series(name: str, obs_name: str, summary: str, raw: Any) -> float:
    series = np.asarray(raw, dtype=np.float64)
    if series.ndim != 1 or series.size == 0:
        raise ValueError(
            f"regularity {name}: observation {obs_name!r} gives shape {series.shape}, "
            "expected non-empty 1-D series"
        )
    if not bool(np.all(np.isfinite(series))):
        raise ValueError(f"regularity {name}: non-finite values in observation {obs_name!r}")
    return float(series[-1] if summary == "end" else series.mean())


def validate(model: BuiltModel, trajectory: Any) -> list[ValidationResult]:
    """Each held-out Tier-2b regularity's observation summarised over ``trajectory``."""
    out = []
    for name, g in linked_regularities(model, role="held_out").items():
        value = _summarise_series(
            name, g.observation, g.summary, trajectory.observations[g.observation]
        )
        assert g.reference is not None  # the ontology check requires it
        out.append(
            ValidationResult(
                name, g.observation, g.summary, g.reference, value, value - g.reference
            )
        )
    return out


def validate_three_stage(
    model: BuiltModel,
    opening_observations: Mapping[str, Any],
    untrained_trajectory: Any,
    trained_trajectory: Any,
    *,
    change_tol: float = 1e-12,
) -> list[ThreeStageResult]:
    """Evaluate every held-out Tier-2b regularity at opening, untrained, and trained stages."""
    out: list[ThreeStageResult] = []
    for name, g in linked_regularities(model, role="held_out").items():
        if g.observation not in opening_observations:
            raise ValueError(
                f"regularity {name}: opening_observations missing observation {g.observation!r}"
            )
        op_arr = np.asarray(opening_observations[g.observation], dtype=np.float64)
        if op_arr.size != 1 or not bool(np.all(np.isfinite(op_arr))):
            raise ValueError(
                f"regularity {name}: opening value for {g.observation!r} must be a finite scalar"
            )
        op_val = float(op_arr.reshape(()))
        un_val = _summarise_series(
            name, g.observation, g.summary, untrained_trajectory.observations[g.observation]
        )
        tr_val = _summarise_series(
            name, g.observation, g.summary, trained_trajectory.observations[g.observation]
        )
        assert g.reference is not None
        moved = abs(un_val - op_val) > change_tol or abs(tr_val - op_val) > change_tol
        out.append(
            ThreeStageResult(
                regularity=name,
                observation=g.observation,
                summary=g.summary,
                reference=g.reference,
                opening_value=op_val,
                untrained_value=un_val,
                trained_value=tr_val,
                opening_gap=op_val - g.reference,
                untrained_gap=un_val - g.reference,
                trained_gap=tr_val - g.reference,
                changed_by_dynamics=moved,
            )
        )
    return out


def regularity_sensitivity(
    regularity_name: str,
    regularity_fn: Callable[[Any], jax.Array],
    params: Mapping[str, Any],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    active_threshold: float = 1e-8,
) -> RegularitySensitivity:
    """Compute reverse-mode gradient sensitivity of a regularity metric w.r.t. Tier-3 params.

    Fails closed on non-finite values or gradients, and flags vacuous regularities whose
    parameter gradient norm falls at or below ``active_threshold``.
    """
    keys = sorted(params.keys())
    if not keys:
        return RegularitySensitivity(
            regularity=regularity_name,
            grad_norm=0.0,
            max_param_grad=0.0,
            sensitive_params=(),
            is_vacuous=True,
        )
    p_jax = {k: jnp.asarray(params[k], dtype=jnp.float64) for k in keys}
    flat, unravel = ravel_pytree(p_jax)

    def _scalar(v: jax.Array) -> jax.Array:
        return jnp.asarray(regularity_fn(unravel(v)), dtype=jnp.float64).reshape(())

    val, grad_flat = jax.value_and_grad(_scalar)(flat)
    val_f = float(np.asarray(val, dtype=np.float64))
    g_np = np.asarray(grad_flat, dtype=np.float64)
    if not math.isfinite(val_f) or not bool(np.all(np.isfinite(g_np))):
        raise ValueError(
            f"non-finite value or gradient detected for regularity {regularity_name!r}"
        )
    grad_dict = unravel(jnp.asarray(g_np, dtype=jnp.float64))
    per_param_norms: dict[str, float] = {}
    scaled_vec: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for k in keys:
        scale = 1.0
        if bounds is not None and k in bounds:
            lo, hi = float(bounds[k][0]), float(bounds[k][1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                raise ValueError(f"invalid bounds ({lo}, {hi}) for parameter {k!r}")
            scale = max(hi - lo, 1e-12)
        leaf_g = np.asarray(grad_dict[k], dtype=np.float64) * scale
        per_param_norms[k] = float(np.linalg.norm(leaf_g))
        scaled_vec.append(leaf_g.reshape(-1))
    all_g = np.concatenate(scaled_vec)
    grad_norm = float(np.linalg.norm(all_g))
    max_g = float(np.max(np.abs(all_g))) if all_g.size else 0.0
    sensitive = tuple(k for k in keys if per_param_norms[k] > active_threshold)
    return RegularitySensitivity(
        regularity=regularity_name,
        grad_norm=grad_norm,
        max_param_grad=max_g,
        sensitive_params=sensitive,
        is_vacuous=(grad_norm <= active_threshold),
    )


__all__ = [
    "RegularitySensitivity",
    "ThreeStageResult",
    "ValidationResult",
    "check_tier2_disjointness",
    "linked_regularities",
    "regularity_sensitivity",
    "validate",
    "validate_three_stage",
]
