"""Declarative simulator specification and fail-closed compilation exceptions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import numpy as np

from mads_jax._errors import MadsError
from mads_jax.ontology import GapRegister, Ontology
from mads_jax.verifier.types import LayerResult, Tier1Entry, Tier3Metadata


class CompilationError(MadsError, RuntimeError):
    """Raised fail-closed when a candidate simulator fails Layer 1, 2, or 3 compile checks."""

    def __init__(self, message: str, failed_layers: tuple[LayerResult, ...] = ()) -> None:
        super().__init__(message)
        self.failed_layers = failed_layers


@dataclass(frozen=True)
class SimulatorSpec:
    """Declarative input to ConservingCompiler bundling ontology, tiers, and JAX callables."""

    domain: str
    model_name: str
    goal_ontology_version: str
    ontology: Ontology
    tier1_entries: tuple[Tier1Entry, ...]
    tier3_metadata: tuple[Tier3Metadata, ...]
    default_params: Mapping[str, Any]
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]]
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array]
    outputs_fn: Callable[[dict[str, jax.Array]], Any]
    goal_counts: dict[str, int]
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None
    discarded_branch_params: Sequence[Mapping[str, Any]] = ()
    extra_hashes: dict[str, str] = field(default_factory=dict)
    gap_register: GapRegister | None = None

    def spec_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of declarative ontology, tier metadata, and params."""
        payload = {
            "domain": self.domain,
            "model_name": self.model_name,
            "goal_ontology_version": self.goal_ontology_version,
            "ontology_name": self.ontology.name,
            "ontology_entries": sorted(self.ontology.entries.keys()),
            "ontology_quantities": sorted(self.ontology.quantities.keys()),
            "tier1": [
                (
                    e.name,
                    e.kind,
                    e.unit,
                    e.source,
                    e.value,
                    e.uncertainty_low,
                    e.uncertainty_high,
                    e.validity_start,
                    e.validity_end,
                    e.regime,
                )
                for e in self.tier1_entries
            ],
            "tier3": [
                (
                    m.mechanism,
                    m.parameter_names,
                    m.joining_rule,
                    m.idealisations,
                    sorted((k, list(v)) for k, v in m.domain_of_acceptance.items()),
                    m.channel,
                )
                for m in self.tier3_metadata
            ],
            "default_params": [
                (
                    k,
                    float(v)
                    if isinstance(v, int | float) and not isinstance(v, bool)
                    else {
                        "shape": list(np.asarray(v, dtype=np.float64).shape),
                        "values": np.asarray(v, dtype=np.float64).tolist(),
                    },
                )
                for k, v in sorted(self.default_params.items())
            ],
            "goal_counts": sorted(self.goal_counts.items()),
        }
        if self.gap_register is not None:
            payload["gap_register_fingerprint"] = self.gap_register.goal.fingerprint()
            payload["gap_register_entries"] = [
                (e.element_id, e.status.value, e.partial_credit)
                for e in sorted(self.gap_register.entries, key=lambda x: x.element_id)
            ]
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
