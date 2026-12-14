"""Layer 4 verifier: external empirical validation, Quinean swaps, and epistemic certificates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.flatten_util import ravel_pytree

from mads_jax.audit.validation import check_tier2_disjointness, regularity_sensitivity
from mads_jax.ontology import GapRegister, GoalOntologyError, Ontology
from mads_jax.verifier.types import (
    CausalLevel,
    ClaimType,
    EpistemicCertificate,
    GradientFidelityReport,
    LayerResult,
    ResultGrade,
    Tier1Entry,
    is_finite_number,
)

_LAYER4_BLIND_SPOTS = (
    "Empirical validation scores finite held-out samples under fixed auxiliary assumptions; "
    "in-regime fit does not establish out-of-regime causal invariance or rule out compensating "
    "errors shared across all tested runs.",
)


@dataclass(frozen=True)
class QuineSwapReport:
    """Measured sensitivity to swapping one fixed Tier-1 auxiliary assumption and refitting."""

    swap_name: str
    trajectory_shift: float
    rmse_delta: float
    param_shift_l2: float
    is_seed_control: bool = False


def compute_empirical_errors(
    predictions: Mapping[str, Any], targets: Mapping[str, Any]
) -> tuple[dict[str, float], list[str]]:
    """Compute RMSE and MAE per series while rejecting any NaN or Inf fail-closed."""
    errors: list[str] = []
    scores: dict[str, float] = {}
    if not targets:
        errors.append("empirical validation requires at least one target series")
        return scores, errors

    for key, target_val in sorted(targets.items()):
        if key not in predictions:
            errors.append(f"missing prediction series {key!r}")
            continue
        p_arr = np.asarray(predictions[key], dtype=np.float64)
        t_arr = np.asarray(target_val, dtype=np.float64)
        if p_arr.shape != t_arr.shape:
            errors.append(f"shape mismatch on {key!r}: pred {p_arr.shape} vs target {t_arr.shape}")
            continue
        if p_arr.size == 0 or t_arr.size == 0:
            errors.append(f"empty array rejected on series {key!r}")
            continue
        if not np.all(np.isfinite(p_arr)):
            errors.append(f"NaN or Inf rejected in prediction series {key!r}")
            continue
        if not np.all(np.isfinite(t_arr)):
            errors.append(f"NaN or Inf rejected in target series {key!r}")
            continue
        diff = p_arr - t_arr
        scores[f"{key}_rmse"] = float(np.sqrt(np.mean(diff**2)))
        scores[f"{key}_mae"] = float(np.mean(np.abs(diff)))

    if scores and not errors:
        rmses = [v for k, v in scores.items() if k.endswith("_rmse")]
        mean_rmse = float(np.mean(rmses))
        if not np.isfinite(mean_rmse):
            errors.append(f"non-finite mean_rmse rejected: {mean_rmse!r}")
        else:
            scores["mean_rmse"] = mean_rmse
    return scores, errors


def compute_three_stage_diagnostics(
    opening_predictions: Mapping[str, Any],
    untrained_predictions: Mapping[str, Any],
    trained_predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Compute fail-closed empirical diagnostics across opening, untrained, and trained stages."""
    out: dict[str, dict[str, float]] = {}
    for stage, preds in (
        ("opening", opening_predictions),
        ("untrained", untrained_predictions),
        ("trained", trained_predictions),
    ):
        scores, errs = compute_empirical_errors(preds, targets)
        if errs:
            raise ValueError(f"three-stage diagnostic stage {stage!r} failed: {'; '.join(errs)}")
        out[stage] = scores
    return out


def _param_l2_distance(base_params: Mapping[str, Any], alt_params: Mapping[str, Any]) -> float:
    keys = sorted(set(base_params.keys()) | set(alt_params.keys()))
    diffs: list[npt.NDArray[np.float64]] = []
    for k in keys:
        if k not in base_params or k not in alt_params:
            raise ValueError(f"Quinean swap parameter mismatch on key {k!r}")
        b_arr = np.asarray(base_params[k], dtype=np.float64).reshape(-1)
        a_arr = np.asarray(alt_params[k], dtype=np.float64).reshape(-1)
        if b_arr.shape != a_arr.shape:
            raise ValueError(f"Quinean swap parameter shape mismatch on {k!r}")
        if not (bool(np.all(np.isfinite(b_arr))) and bool(np.all(np.isfinite(a_arr)))):
            raise ValueError(f"Non-finite parameter value in Quinean swap on {k!r}")
        diffs.append(a_arr - b_arr)
    if not diffs:
        return 0.0
    return float(np.linalg.norm(np.concatenate(diffs)))


def run_quine_swaps(
    tier1_entries: Sequence[Tier1Entry],
    base_params: Mapping[str, Any],
    base_predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    refit_or_eval_fn: Callable[[str, float], tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    seed_control: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, QuineSwapReport], dict[str, Mapping[str, Any]], dict[str, float]]:
    """Run Quinean fixed-part swap sensitivity across Tier-1 measured_constant uncertainty bounds.

    For each ``Tier1Entry`` with ``kind == "measured_constant"`` and finite ordered
    ``[uncertainty_low, uncertainty_high]``, calls ``refit_or_eval_fn(entry.name, bound_value)``
    returning ``(swapped_params, swapped_predictions)`` and measures direct trajectory RMSE shift,
    scalar ``|Delta mean_rmse|``, and parameter L2 shift ``||Delta theta||_2``. Optionally scores
    an independent ``seed_control = (ctrl_params, ctrl_predictions)`` to separate genuine Quinean
    sensitivity from optimiser noise.
    """
    base_scores, base_errs = compute_empirical_errors(base_predictions, targets)
    if base_errs or "mean_rmse" not in base_scores:
        raise ValueError("Invalid base predictions in run_quine_swaps: " + "; ".join(base_errs))

    reports: dict[str, QuineSwapReport] = {}
    swap_outputs: dict[str, Mapping[str, Any]] = {}
    param_shifts: dict[str, float] = {}

    def _record(
        swap_name: str,
        alt_params: Mapping[str, Any],
        alt_preds: Mapping[str, Any],
        *,
        is_seed_control: bool = False,
    ) -> None:
        alt_scores, alt_errs = compute_empirical_errors(alt_preds, targets)
        if alt_errs or "mean_rmse" not in alt_scores:
            raise ValueError(f"Quine swap {swap_name!r} failed: " + "; ".join(alt_errs))
        traj_shifts: list[float] = []
        for key in sorted(targets.keys()):
            base_arr = np.asarray(base_predictions[key], dtype=np.float64)
            alt_arr = np.asarray(alt_preds[key], dtype=np.float64)
            traj_shifts.append(float(np.sqrt(np.mean((alt_arr - base_arr) ** 2))))
        t_shift = float(np.mean(traj_shifts)) if traj_shifts else 0.0
        r_delta = abs(alt_scores["mean_rmse"] - base_scores["mean_rmse"])
        p_shift = _param_l2_distance(base_params, alt_params)
        reports[swap_name] = QuineSwapReport(
            swap_name=swap_name,
            trajectory_shift=t_shift,
            rmse_delta=r_delta,
            param_shift_l2=p_shift,
            is_seed_control=is_seed_control,
        )
        swap_outputs[swap_name] = alt_preds
        param_shifts[swap_name] = p_shift

    for entry in tier1_entries:
        if entry.kind != "measured_constant":
            continue
        if entry.uncertainty_low is None or entry.uncertainty_high is None:
            continue
        if not (
            is_finite_number(entry.uncertainty_low) and is_finite_number(entry.uncertainty_high)
        ):
            raise ValueError(f"Non-finite uncertainty interval on Tier-1 entry {entry.name!r}")
        if float(entry.uncertainty_low) > float(entry.uncertainty_high):
            raise ValueError(f"Inverted uncertainty interval on Tier-1 entry {entry.name!r}")
        for tag, bound_val in (
            ("low", float(entry.uncertainty_low)),
            ("high", float(entry.uncertainty_high)),
        ):
            alt_p, alt_y = refit_or_eval_fn(entry.name, bound_val)
            _record(f"{entry.name}_{tag}", alt_p, alt_y, is_seed_control=False)

    if seed_control is not None:
        ctrl_p, ctrl_y = seed_control
        _record("seed_control", ctrl_p, ctrl_y, is_seed_control=True)

    return reports, swap_outputs, param_shifts


def jacobian_well_determined_count(
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    params: Mapping[str, Any],
    ratio_threshold: float = 0.1,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[int, int, npt.NDArray[np.float64]]:
    """Count Jacobian singular values above ratio_threshold times the largest singular value.

    When ``bounds`` is supplied, each parameter column is scaled by its acceptance-box width so
    singular values are invariant to parameter-unit choices (outputs remain in their natural
    units unless normalised by the caller).
    """
    keys = sorted(params.keys())
    if not keys:
        return 0, 0, np.zeros(0, dtype=np.float64)
    p_jax = {k: jnp.asarray(params[k], dtype=jnp.float64) for k in keys}
    flat, unravel = ravel_pytree(p_jax)
    jac = jax.jacfwd(lambda v: ravel_pytree(outputs_fn(unravel(v)))[0])(flat)
    jac_np = np.asarray(jac, dtype=np.float64)
    if bounds is not None and jac_np.ndim == 2:
        scale_leaves = {
            k: jnp.full(
                p_jax[k].shape,
                max(bounds[k][1] - bounds[k][0], 1e-12) if k in bounds else 1.0,
                dtype=jnp.float64,
            )
            for k in keys
        }
        scale_flat, _ = ravel_pytree(scale_leaves)
        scales = np.asarray(scale_flat, dtype=np.float64)
        if jac_np.shape[1] == scales.shape[0]:
            jac_np = jac_np * scales[None, :]
    if not np.all(np.isfinite(jac_np)):
        return 0, int(flat.shape[0]), np.full(int(flat.shape[0]), np.nan, dtype=np.float64)
    _, sv, _ = np.linalg.svd(jac_np, full_matrices=False)
    n_params = int(flat.shape[0])
    padded = np.zeros(n_params, dtype=np.float64)
    padded[: len(sv)] = sv
    well_det = int(np.sum(padded > ratio_threshold * padded[0])) if padded[0] > 0.0 else 0
    return well_det, n_params, padded


def verify_empirical_and_certify(
    *,
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    verification_passed: bool,
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    params: Mapping[str, Any],
    domain_of_acceptance: Mapping[str, tuple[float, float]],
    goal_counts: Mapping[str, int],
    weighted_goal_coverage: float | None,
    gradient_report: GradientFidelityReport | None,
    code_and_data_hashes: Mapping[str, str],
    three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
    quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
    rmse_bar: float | None = None,
    tier2a_penalty_names: Sequence[str] = (),
    ontology: Ontology | None = None,
    tier2b_metric_fns: Mapping[str, Callable[[dict[str, jax.Array]], jax.Array]] | None = None,
    quine_param_shifts: Mapping[str, float] | None = None,
    result_grade: ResultGrade = "fitted_conditional",
    claim_type: ClaimType = "forecast",
    causal_level: CausalLevel | None = None,
    what_if_boundary: Mapping[str, Any] | None = None,
    confinement_cost: Mapping[str, float] | None = None,
    gap_register: GapRegister | None = None,
    previous_gap_register: GapRegister | None = None,
    owner_ruling_id: str | None = None,
) -> tuple[LayerResult, EpistemicCertificate]:
    """Run Layer 4 empirical validation and emit a structured EpistemicCertificate."""
    scores, errors = compute_empirical_errors(predictions, targets)
    warnings: list[str] = []

    resolved_goal_version = goal_ontology_version
    resolved_goal_counts = dict(goal_counts)
    resolved_coverage = weighted_goal_coverage
    resolved_hashes = dict(code_and_data_hashes)
    extra_notes: list[str] = []

    if gap_register is not None:
        if goal_ontology_version and goal_ontology_version != gap_register.goal.version:
            errors.append(
                f"goal_ontology_version {goal_ontology_version!r} conflicts with "
                f"gap_register.goal.version {gap_register.goal.version!r}"
            )
        resolved_goal_version = gap_register.goal.version
        resolved_hashes.setdefault("goal_ontology_sha256", gap_register.goal.fingerprint())
        try:
            cov_rep = gap_register.coverage_report(
                previous=previous_gap_register, owner_ruling_id=owner_ruling_id
            )
            resolved_coverage = cov_rep.weighted_coverage
            resolved_goal_counts = gap_register.goal_counts()
            extra_notes.extend(cov_rep.notes)
        except GoalOntologyError as exc:
            errors.append(f"goal coverage monotonicity failed: {exc}")
            resolved_coverage = gap_register.weighted_coverage()
            resolved_goal_counts = gap_register.goal_counts()

    # Fail-closed Tier-2a / Tier-2b disjointness check
    overlap = sorted(set(tier2a_penalty_names) & set(tier2b_checks.keys()))
    for name in overlap:
        errors.append(
            f"Tier-2a/2b disjointness violation: regularity {name!r} used as both soft penalty "
            "and held-out Tier-2b check"
        )
    if ontology is not None:
        errors.extend(
            check_tier2_disjointness(
                ontology,
                soft_penalty_names=tier2a_penalty_names,
                held_out_names=tuple(sorted(tier2b_checks.keys())),
            )
        )

    if rmse_bar is not None:
        if not np.isfinite(rmse_bar) or rmse_bar <= 0.0:
            errors.append(f"invalid rmse_bar {rmse_bar!r}")
        elif "mean_rmse" not in scores or not np.isfinite(scores["mean_rmse"]):
            errors.append("missing or non-finite mean_rmse cannot satisfy rmse_bar")
        elif scores["mean_rmse"] > rmse_bar:
            errors.append(
                f"mean_rmse {scores['mean_rmse']:.4e} exceeds validation bar {rmse_bar:.4e}"
            )

    reg_results: dict[str, bool] = {}
    for reg_name, check_fn in sorted(tier2b_checks.items()):
        ok = bool(check_fn(predictions))
        reg_results[reg_name] = ok
        if not ok:
            errors.append(f"held-out Tier-2b regularity failed: {reg_name}")

    tier2b_sens: dict[str, float] = {}
    if tier2b_metric_fns:
        for reg_name, metric_fn in sorted(tier2b_metric_fns.items()):
            try:
                sens = regularity_sensitivity(
                    reg_name, metric_fn, params, bounds=domain_of_acceptance
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue
            tier2b_sens[reg_name] = sens.grad_norm
            if sens.is_vacuous:
                warnings.append(
                    f"Tier-2b regularity {reg_name!r} has near-zero Tier-3 gradient norm "
                    f"({sens.grad_norm:.3e}); check whether it is non-vacuous"
                )

    well_det, total_p, sv = jacobian_well_determined_count(
        outputs_fn, params, bounds=domain_of_acceptance
    )
    if not np.all(np.isfinite(sv)):
        errors.append("non-finite Jacobian singular values detected in Layer 4")

    quine_sens: dict[str, float] = {}
    quine_rmse_delta: dict[str, float] = {}
    if quine_swap_outputs:
        for swap_name, alt_preds in sorted(quine_swap_outputs.items()):
            alt_scores, alt_errs = compute_empirical_errors(alt_preds, targets)
            if alt_errs:
                errors.extend(f"quine swap {swap_name!r}: {e}" for e in alt_errs)
            elif "mean_rmse" in scores and "mean_rmse" in alt_scores:
                traj_shifts: list[float] = []
                for key in sorted(targets.keys()):
                    base_arr = np.asarray(predictions[key], dtype=np.float64)
                    alt_arr = np.asarray(alt_preds[key], dtype=np.float64)
                    traj_shifts.append(float(np.sqrt(np.mean((alt_arr - base_arr) ** 2))))
                quine_sens[swap_name] = float(np.mean(traj_shifts)) if traj_shifts else 0.0
                quine_rmse_delta[swap_name] = abs(alt_scores["mean_rmse"] - scores["mean_rmse"])

    clean_param_shifts: dict[str, float] = {}
    if quine_param_shifts:
        for k, v in sorted(quine_param_shifts.items()):
            if not is_finite_number(v):
                errors.append(f"non-finite quine_param_shifts[{k!r}] rejected: {v!r}")
            else:
                clean_param_shifts[k] = float(v)

    clean_confinement: dict[str, float] = {}
    if confinement_cost:
        for k, v in sorted(confinement_cost.items()):
            if not is_finite_number(v):
                errors.append(f"non-finite confinement_cost[{k!r}] rejected: {v!r}")
            else:
                clean_confinement[k] = float(v)

    restoration_gap: dict[str, float] | None = None
    dormant: tuple[str, ...] = ()
    if gradient_report is not None:
        if gradient_report.exact_rule_restoration is not None:
            r = gradient_report.exact_rule_restoration
            restoration_gap = {
                "max_state_diff": r.max_state_diff,
                "objective_diff": r.objective_diff,
                "relative_objective_diff": r.relative_objective_diff,
            }
        if gradient_report.branch_activations is not None:
            dormant = gradient_report.branch_activations.dormant_branches
            if dormant:
                warnings.append(f"dormant branches present: {', '.join(dormant)}")

    validation_passed = len(errors) == 0
    certificate = EpistemicCertificate(
        domain=domain,
        model_name=model_name,
        goal_ontology_version=resolved_goal_version,
        verification_passed=verification_passed,
        validation_passed=validation_passed,
        weighted_goal_coverage=resolved_coverage,
        goal_counts=resolved_goal_counts,
        empirical_reliability=dict(scores),
        tier2b_regularity_results=reg_results,
        three_stage_diagnostics=dict(three_stage_diagnostics or {}),
        jacobian_well_determined=well_det,
        jacobian_total_params=total_p,
        quine_swap_sensitivity=quine_sens,
        exact_rule_restoration_gap=restoration_gap,
        dormant_branches=dormant,
        domain_of_acceptance=dict(domain_of_acceptance),
        code_and_data_hashes=resolved_hashes,
        notes=(
            "Verification (Layers 1-3) certifies code against its declared specification; "
            "validation (Layer 4) reports empirical support separately.",
            *extra_notes,
        ),
        result_grade=result_grade,
        claim_type=claim_type,
        causal_level=causal_level,
        what_if_boundary=dict(what_if_boundary or {}),
        confinement_cost=clean_confinement,
        quine_rmse_delta=quine_rmse_delta,
        quine_param_shifts=clean_param_shifts,
        tier2b_sensitivities=tier2b_sens,
    )

    layer_res = LayerResult(
        layer=4,
        name="empirical_validation",
        passed=validation_passed,
        errors=tuple(errors),
        warnings=tuple(warnings),
        metrics={
            **scores,
            **{f"quine_rmse_delta_{k}": v for k, v in quine_rmse_delta.items()},
            "jacobian_well_determined": well_det,
            "jacobian_total_params": total_p,
            "tier2b_passed": sum(reg_results.values()),
            "tier2b_total": len(reg_results),
        },
        kind="validation",
        blind_spots=_LAYER4_BLIND_SPOTS,
    )
    return layer_res, certificate


__all__ = [
    "QuineSwapReport",
    "compute_empirical_errors",
    "compute_three_stage_diagnostics",
    "jacobian_well_determined_count",
    "run_quine_swaps",
    "verify_empirical_and_certify",
]
