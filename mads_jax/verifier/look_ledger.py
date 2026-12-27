"""Append-only SHA-256 checking look ledger and pre-registered prediction records.

Pure-Python module enforcing rationed out-of-sample checking looks and immutable pre-registered
directional predictions without colliding with the double-entry accounting ``mads_jax.ledger``
package or ``mads_jax.LedgerError``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from mads_jax._errors import MadsError


class ChangeTag(StrEnum):
    """Reason tag required on every candidate change."""

    BLIND_ACCOUNTING = "blind_accounting"
    BLIND_STRUCTURE = "blind_structure"
    BLIND_DOMAIN = "blind_domain"
    BLIND_EVIDENCE = "blind_evidence"
    SIGHTED = "sighted"


class LookLedgerError(MadsError, RuntimeError):
    """Base error for fail-closed checking look ledger and prediction-gate refusals."""


class BudgetExceededError(LookLedgerError):
    """Raised fail-closed when a version or domain checking look budget is exhausted."""


class TamperDetectedError(LookLedgerError):
    """Raised fail-closed when the append-only SHA-256 hash chain does not verify."""


@dataclass(frozen=True)
class PredictionSpec:
    """Single pre-registered directional prediction written before executing a round."""

    metric: str
    expected_direction: int  # +1 (increase), -1 (decrease), 0 (no material change)
    expected_magnitude: float
    tolerance: float = 0.01

    def __post_init__(self) -> None:
        if not self.metric.strip():
            raise LookLedgerError("PredictionSpec.metric must be non-empty.")
        if isinstance(self.expected_direction, bool) or self.expected_direction not in (-1, 0, 1):
            raise LookLedgerError(
                f"expected_direction must be -1, 0, or +1, got {self.expected_direction}."
            )
        if (
            isinstance(self.expected_magnitude, bool)
            or not math.isfinite(self.expected_magnitude)
            or self.expected_magnitude < 0.0
        ):
            raise LookLedgerError(
                f"expected_magnitude must be finite and >= 0, got {self.expected_magnitude}."
            )
        if (
            isinstance(self.tolerance, bool)
            or not math.isfinite(self.tolerance)
            or self.tolerance < 0.0
        ):
            raise LookLedgerError(f"tolerance must be finite and >= 0, got {self.tolerance}.")


@dataclass(frozen=True)
class ScoredPrediction:
    """Immutable outcome of scoring one pre-registered PredictionSpec against observed deltas."""

    spec: PredictionSpec
    observed_delta: float
    direction_hit: bool
    magnitude_within_band: bool
    is_unpredicted_effect: bool = False


def score_predictions(
    predictions: tuple[PredictionSpec, ...],
    observed_deltas: Mapping[str, float],
    *,
    unpredicted_threshold: float = 0.05,
) -> tuple[ScoredPrediction, ...]:
    """Score pre-registered predictions and flag any large unpredicted side effects.

    Refuses NaN/Inf deltas fail-closed. Never mutates or rewords the input predictions.
    """
    if (
        isinstance(unpredicted_threshold, bool)
        or not math.isfinite(unpredicted_threshold)
        or unpredicted_threshold < 0.0
    ):
        raise LookLedgerError(
            f"unpredicted_threshold must be finite and >= 0, got {unpredicted_threshold!r}."
        )
    for key, val in observed_deltas.items():
        if isinstance(val, bool) or not math.isfinite(val):
            raise LookLedgerError(f"Non-finite observed delta for metric '{key}': {val}.")

    results: list[ScoredPrediction] = []
    predicted_metrics = {p.metric for p in predictions}
    for spec in predictions:
        if spec.metric not in observed_deltas:
            raise LookLedgerError(f"Predicted metric '{spec.metric}' missing from observed_deltas.")
        delta = float(observed_deltas[spec.metric])
        if spec.expected_direction == 0:
            dir_hit = abs(delta) <= spec.tolerance
        elif spec.expected_direction > 0:
            dir_hit = delta >= spec.tolerance
        else:
            dir_hit = delta <= -spec.tolerance
        lo = max(0.0, spec.expected_magnitude / 3.0 - spec.tolerance)
        hi = spec.expected_magnitude * 3.0 + spec.tolerance
        mag_ok = lo <= abs(delta) <= hi
        results.append(
            ScoredPrediction(
                spec=spec,
                observed_delta=delta,
                direction_hit=dir_hit,
                magnitude_within_band=mag_ok,
                is_unpredicted_effect=False,
            )
        )

    for metric, delta in sorted(observed_deltas.items()):
        if metric not in predicted_metrics and abs(delta) >= unpredicted_threshold:
            results.append(
                ScoredPrediction(
                    spec=PredictionSpec(
                        metric=metric,
                        expected_direction=0,
                        expected_magnitude=0.0,
                        tolerance=unpredicted_threshold,
                    ),
                    observed_delta=float(delta),
                    direction_hit=False,
                    magnitude_within_band=False,
                    is_unpredicted_effect=True,
                )
            )
    return tuple(results)


@dataclass(frozen=True)
class LookRecord:
    """One immutable checking-data look recorded in the append-only ledger."""

    look_id: int
    timestamp_utc: str
    domain: str
    model_version: str
    change_tag: ChangeTag
    score_table: dict[str, float]
    version_fingerprint: str
    data_fingerprint: str
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(payload: Mapping[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class AppendOnlyLookLedger:
    """Hash-chained append-only checking look ledger enforcing per-version and domain caps."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_looks_per_version: int = 2,
        max_looks_per_domain: int = 12,
    ) -> None:
        if max_looks_per_version < 1 or max_looks_per_domain < 1:
            raise LookLedgerError("Look budgets must be >= 1.")
        self.path = path
        self.max_looks_per_version = max_looks_per_version
        self.max_looks_per_domain = max_looks_per_domain
        self._records: list[LookRecord] = []
        if self.path is not None and self.path.exists():
            self._load_and_verify()

    def _load_and_verify(self) -> None:
        assert self.path is not None
        prev = "GENESIS"
        loaded: list[LookRecord] = []
        for idx, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("prev_hash") != prev:
                raise TamperDetectedError(
                    f"Hash chain broken at line {idx}: expected prev_hash={prev}, "
                    f"found {obj.get('prev_hash')}."
                )
            expected = _compute_entry_hash({k: v for k, v in obj.items() if k != "entry_hash"})
            if obj.get("entry_hash") != expected:
                raise TamperDetectedError(
                    f"Entry hash mismatch at line {idx}: expected {expected}, "
                    f"found {obj.get('entry_hash')}."
                )
            rec = LookRecord(
                look_id=int(obj["look_id"]),
                timestamp_utc=str(obj["timestamp_utc"]),
                domain=str(obj["domain"]),
                model_version=str(obj["model_version"]),
                change_tag=ChangeTag(obj["change_tag"]),
                score_table={str(k): float(v) for k, v in obj["score_table"].items()},
                version_fingerprint=str(obj["version_fingerprint"]),
                data_fingerprint=str(obj["data_fingerprint"]),
                prev_hash=str(obj["prev_hash"]),
                entry_hash=str(obj["entry_hash"]),
            )
            loaded.append(rec)
            prev = rec.entry_hash
        self._records = loaded

    @property
    def records(self) -> tuple[LookRecord, ...]:
        """Return immutable snapshot of all spent looks."""
        return tuple(self._records)

    def looks_used_for_domain(self, domain: str) -> int:
        """Count total looks spent in ``domain``."""
        return sum(1 for r in self._records if r.domain == domain)

    def looks_used_for_version(self, domain: str, model_version: str) -> int:
        """Count looks spent on ``(domain, model_version)``."""
        return sum(
            1 for r in self._records if r.domain == domain and r.model_version == model_version
        )

    def remaining_domain_budget(self, domain: str) -> int:
        """Return remaining checking looks available in ``domain``."""
        return max(0, self.max_looks_per_domain - self.looks_used_for_domain(domain))

    def verify_integrity(self) -> bool:
        """Verify the complete SHA-256 chain across all in-memory records."""
        prev = "GENESIS"
        for rec in self._records:
            if rec.prev_hash != prev:
                return False
            payload: dict[str, object] = {
                "look_id": rec.look_id,
                "timestamp_utc": rec.timestamp_utc,
                "domain": rec.domain,
                "model_version": rec.model_version,
                "change_tag": rec.change_tag.value,
                "score_table": rec.score_table,
                "version_fingerprint": rec.version_fingerprint,
                "data_fingerprint": rec.data_fingerprint,
                "prev_hash": rec.prev_hash,
            }
            if _compute_entry_hash(payload) != rec.entry_hash:
                return False
            prev = rec.entry_hash
        return True

    def spend_look(
        self,
        *,
        domain: str,
        model_version: str,
        change_tag: ChangeTag,
        score_table: Mapping[str, float],
        version_fingerprint: str,
        data_fingerprint: str,
        required_metrics: tuple[str, ...] = (),
    ) -> LookRecord:
        """Spend one checking look atomically, failing closed on overflow or partial tables."""
        if not score_table:
            raise LookLedgerError("A checking look must log a non-empty full score_table.")
        for k, v in score_table.items():
            if isinstance(v, bool) or not math.isfinite(v):
                raise LookLedgerError(f"Non-finite score for metric '{k}': {v}. Refusing look.")
        missing = [m for m in required_metrics if m not in score_table]
        if missing:
            raise LookLedgerError(
                f"Partial checking look refused: missing required registered metrics {missing}."
            )
        if self.looks_used_for_version(domain, model_version) >= self.max_looks_per_version:
            raise BudgetExceededError(
                f"Per-version look cap ({self.max_looks_per_version}) exhausted for "
                f"({domain}, {model_version})."
            )
        if self.looks_used_for_domain(domain) >= self.max_looks_per_domain:
            raise BudgetExceededError(
                f"Domain checking look cap ({self.max_looks_per_domain}) exhausted for '{domain}'."
            )

        prev_hash = self._records[-1].entry_hash if self._records else "GENESIS"
        look_id = len(self._records) + 1
        ts = datetime.now(UTC).isoformat()
        clean_scores = {str(k): float(v) for k, v in sorted(score_table.items())}
        payload: dict[str, object] = {
            "look_id": look_id,
            "timestamp_utc": ts,
            "domain": domain,
            "model_version": model_version,
            "change_tag": change_tag.value,
            "score_table": clean_scores,
            "version_fingerprint": version_fingerprint,
            "data_fingerprint": data_fingerprint,
            "prev_hash": prev_hash,
        }
        entry_hash = _compute_entry_hash(payload)
        rec = LookRecord(
            look_id=look_id,
            timestamp_utc=ts,
            domain=domain,
            model_version=model_version,
            change_tag=change_tag,
            score_table=clean_scores,
            version_fingerprint=version_fingerprint,
            data_fingerprint=data_fingerprint,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._records.append(rec)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            disk_obj = dict(payload)
            disk_obj["entry_hash"] = entry_hash
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(disk_obj, sort_keys=True) + "\n")
        return rec


@dataclass(frozen=True)
class RoundRecord:
    """Full audit record for one candidate iterative improvement round."""

    round_id: int
    domain: str
    model_version: str
    target_element_id: str
    change_tag: ChangeTag
    switch_name: str
    inner_loop_passed: bool
    adopted: bool
    building_loss: float
    checking_loss: float | None
    unseen_loss: float | None
    weighted_coverage: float
    scored_predictions: tuple[ScoredPrediction, ...] = field(default_factory=tuple)
    version_fingerprint: str = ""
    look_id: int | None = None
    rejection_reason: str = ""


__all__ = [
    "AppendOnlyLookLedger",
    "BudgetExceededError",
    "ChangeTag",
    "LookLedgerError",
    "LookRecord",
    "PredictionSpec",
    "RoundRecord",
    "ScoredPrediction",
    "TamperDetectedError",
    "score_predictions",
]
