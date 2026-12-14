"""Predicted-versus-rival misfit signature diagnosis for iterative model refinement.

Every simplified or absent goal element carries both a predicted misfit signature and a
rival confounding signature. Observed residuals that match a declared gap signature cleanly
point to the next goal element; residuals matching rival signatures equally well are flagged
as confounded; residuals matching no declared gap signature are classified fail-closed as
implementation faults.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from mads_jax.ontology.goal import ElementStatus, GapRegister, MisfitSignature


class DiagnosisKind(StrEnum):
    """Outcome of matching an observed residual vector against the gap register."""

    EXPECTED_GAP = "expected_gap"
    RIVAL_CONFOUNDED = "rival_confounded"
    IMPLEMENTATION_FAULT = "implementation_fault"
    WITHIN_TOLERANCE = "within_tolerance"


@dataclass(frozen=True)
class SignatureScore:
    """Alignment score of one goal element's predicted and rival signatures."""

    element_id: str
    predicted_alignment: float
    rival_alignment: float
    margin: float
    active_metrics_matched: int


@dataclass(frozen=True)
class MisfitDiagnosis:
    """Structured diagnosis of an observed residual vector against a GapRegister."""

    kind: DiagnosisKind
    best_element_id: str | None
    scores: tuple[SignatureScore, ...]
    max_abs_residual: float
    explanation: str


def _score_signature(
    residuals: Mapping[str, float],
    signature: MisfitSignature,
) -> tuple[float, int]:
    """Compute signed cosine-like alignment in [-1, 1] gated by activation magnitude."""
    num = 0.0
    sig_sq = 0.0
    res_sq = 0.0
    matched = 0
    for metric, expected in signature.target_metrics.items():
        sig_sq += expected * expected
        obs = residuals.get(metric, 0.0)
        if isinstance(obs, bool) or not math.isfinite(obs):
            raise ValueError(f"Non-finite residual observed for metric '{metric}': {obs}.")
        res_sq += obs * obs
        num += obs * expected
        if abs(obs) >= signature.min_magnitude and (obs * expected) > 0.0:
            matched += 1
    if sig_sq <= 0.0 or res_sq <= 0.0 or matched == 0:
        return 0.0, matched
    cos_val = num / math.sqrt(sig_sq * res_sq)
    return float(max(-1.0, min(1.0, cos_val))), matched


def diagnose_misfits(
    residuals: Mapping[str, float],
    register: GapRegister,
    *,
    noise_floor: float = 0.02,
    match_threshold: float = 0.55,
    rival_margin: float = 0.15,
) -> MisfitDiagnosis:
    """Diagnose observed residuals against every simplified or absent element in ``register``.

    Fails closed on NaN/Inf residuals. Distinguishes expected missing-element gaps from
    rival-confounded misfits and genuine implementation faults.
    """
    if isinstance(noise_floor, bool) or not math.isfinite(noise_floor) or noise_floor < 0.0:
        raise ValueError(f"noise_floor must be finite and >= 0, got {noise_floor}.")
    if not residuals:
        return MisfitDiagnosis(
            kind=DiagnosisKind.WITHIN_TOLERANCE,
            best_element_id=None,
            scores=(),
            max_abs_residual=0.0,
            explanation="No residual metrics supplied.",
        )
    max_abs = 0.0
    for key, val in residuals.items():
        if isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"Non-finite residual for '{key}': {val}. Refusing diagnosis.")
        max_abs = max(max_abs, abs(val))

    if max_abs < noise_floor:
        return MisfitDiagnosis(
            kind=DiagnosisKind.WITHIN_TOLERANCE,
            best_element_id=None,
            scores=(),
            max_abs_residual=max_abs,
            explanation=f"All residuals below noise floor ({max_abs:.4g} < {noise_floor:.4g}).",
        )

    emap = register.entry_map()
    scores: list[SignatureScore] = []
    for el in register.goal.elements:
        if emap[el.element_id].status == ElementStatus.IMPLEMENTED:
            continue
        if el.predicted_signature is None:
            continue
        pred_align, matched = _score_signature(residuals, el.predicted_signature)
        rival_align = 0.0
        if el.rival_signature is not None:
            rival_align, _ = _score_signature(residuals, el.rival_signature)
        scores.append(
            SignatureScore(
                element_id=el.element_id,
                predicted_alignment=pred_align,
                rival_alignment=rival_align,
                margin=pred_align - rival_align,
                active_metrics_matched=matched,
            )
        )

    scores.sort(key=lambda s: (-s.predicted_alignment, -s.margin, s.element_id))
    if not scores or scores[0].predicted_alignment < match_threshold:
        return MisfitDiagnosis(
            kind=DiagnosisKind.IMPLEMENTATION_FAULT,
            best_element_id=None,
            scores=tuple(scores),
            max_abs_residual=max_abs,
            explanation=(
                f"Residual magnitude {max_abs:.4g} matches no declared simplified/absent gap "
                f"signature (best alignment {scores[0].predicted_alignment:.3f} < "
                f"{match_threshold:.2f}). "
                "Treat as an implementation fault rather than tuning parameters."
            )
            if scores
            else (
                f"Residual magnitude {max_abs:.4g} occurs with no open gap signatures; "
                "treat as fault."
            ),
        )

    top = scores[0]
    if top.margin < rival_margin:
        return MisfitDiagnosis(
            kind=DiagnosisKind.RIVAL_CONFOUNDED,
            best_element_id=top.element_id,
            scores=tuple(scores),
            max_abs_residual=max_abs,
            explanation=(
                f"Misfit aligns with '{top.element_id}' ({top.predicted_alignment:.3f}) but "
                f"does not separate cleanly from its rival signature ({top.rival_alignment:.3f}, "
                f"margin {top.margin:.3f} < {rival_margin:.2f}). "
                "Run targeted discrimination before adoption."
            ),
        )

    return MisfitDiagnosis(
        kind=DiagnosisKind.EXPECTED_GAP,
        best_element_id=top.element_id,
        scores=tuple(scores),
        max_abs_residual=max_abs,
        explanation=(
            f"Misfit cleanly matches declared gap '{top.element_id}' "
            f"(predicted={top.predicted_alignment:.3f}, rival={top.rival_alignment:.3f}, "
            f"margin={top.margin:.3f})."
        ),
    )


__all__ = ["DiagnosisKind", "MisfitDiagnosis", "SignatureScore", "diagnose_misfits"]
