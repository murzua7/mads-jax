"""Versioned goal ontology, dependency DAG, and gap register for iterative model building.

Pure-Python module (imports no JAX) implementing versioned target ontologies with an explicit
outside-scope boundary, acyclic dependency graph, per-element predicted and rival misfit
signatures, and fail-closed sensitivity-weighted coverage monotonicity checks.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from mads_jax._errors import OntologyError


class ElementStatus(StrEnum):
    """Implementation status of one goal-ontology element in a partial model version."""

    IMPLEMENTED = "implemented"
    SIMPLIFIED = "simplified"
    ABSENT = "absent"


class GoalOntologyError(OntologyError, ValueError):
    """Raised fail-closed when a goal ontology, dependency graph, or gap register is invalid."""


@dataclass(frozen=True)
class MisfitSignature:
    """Pre-registered output signature expected when a goal element is simplified or absent.

    Attributes:
        target_metrics: Mapping from diagnostic metric name to expected signed shift
            (positive means the simplified model over-predicts relative to truth;
            negative means it under-predicts relative to truth).
        min_magnitude: Minimum absolute shift required before the signature is considered active.
        description: Plain-language description of the mechanistic cause.
    """

    target_metrics: dict[str, float]
    min_magnitude: float = 0.02
    description: str = ""

    def __post_init__(self) -> None:
        if not self.target_metrics:
            raise GoalOntologyError("MisfitSignature.target_metrics must be non-empty.")
        if (
            isinstance(self.min_magnitude, bool)
            or not math.isfinite(self.min_magnitude)
            or self.min_magnitude < 0.0
        ):
            raise GoalOntologyError(
                f"MisfitSignature.min_magnitude must be finite and >= 0, got {self.min_magnitude}."
            )
        for key, val in self.target_metrics.items():
            if not key.strip():
                raise GoalOntologyError("MisfitSignature metric name must be non-empty.")
            if isinstance(val, bool) or not math.isfinite(val) or val == 0.0:
                raise GoalOntologyError(
                    f"MisfitSignature weight for '{key}' must be finite and non-zero, got {val}."
                )


@dataclass(frozen=True)
class GoalElement:
    """One element of a versioned goal ontology."""

    element_id: str
    name: str
    tier: int
    weight: float
    depends_on: tuple[str, ...] = ()
    predicted_signature: MisfitSignature | None = None
    rival_signature: MisfitSignature | None = None
    nesting_rule: str = ""
    evidence: str = ""
    identification_basis: str = ""
    is_pure_accounting: bool = False

    def __post_init__(self) -> None:
        if not self.element_id.strip():
            raise GoalOntologyError("GoalElement.element_id must be non-empty.")
        if isinstance(self.tier, bool) or self.tier not in (0, 1, 2, 3):
            raise GoalOntologyError(
                f"GoalElement '{self.element_id}' tier must be in {{0,1,2,3}}, got {self.tier}."
            )
        if isinstance(self.weight, bool) or not math.isfinite(self.weight) or self.weight <= 0.0:
            raise GoalOntologyError(
                f"GoalElement '{self.element_id}' weight must be finite and > 0, got {self.weight}."
            )


@dataclass(frozen=True)
class GoalOntology:
    """Finite, versioned target ontology with explicit boundary and dependency DAG."""

    version: str
    domain: str
    outside_scope: tuple[str, ...]
    elements: tuple[GoalElement, ...]

    def __post_init__(self) -> None:
        if not self.version.strip() or not self.domain.strip():
            raise GoalOntologyError("GoalOntology version and domain must be non-empty.")
        if not self.outside_scope:
            raise GoalOntologyError("GoalOntology must declare an explicit outside_scope boundary.")
        if not self.elements:
            raise GoalOntologyError("GoalOntology must contain at least one GoalElement.")
        by_id: dict[str, GoalElement] = {}
        for el in self.elements:
            if el.element_id in by_id:
                raise GoalOntologyError(f"Duplicate GoalElement id '{el.element_id}'.")
            by_id[el.element_id] = el
        for el in self.elements:
            for dep in el.depends_on:
                if dep not in by_id:
                    raise GoalOntologyError(
                        f"GoalElement '{el.element_id}' depends on unknown element '{dep}'."
                    )
        # Fail-closed cycle detection via Kahn's topological sort
        indeg: dict[str, int] = {el.element_id: len(el.depends_on) for el in self.elements}
        children: dict[str, list[str]] = {el.element_id: [] for el in self.elements}
        for el in self.elements:
            for dep in el.depends_on:
                children[dep].append(el.element_id)
        queue = [eid for eid, deg in indeg.items() if deg == 0]
        visited = 0
        while queue:
            cur = queue.pop()
            visited += 1
            for nxt in children[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        if visited != len(self.elements):
            raise GoalOntologyError(f"GoalOntology '{self.version}' contains a dependency cycle.")

    def element_map(self) -> dict[str, GoalElement]:
        """Return mapping from element_id to GoalElement."""
        return {el.element_id: el for el in self.elements}

    def total_weight(self) -> float:
        """Total sensitivity weight across all goal elements."""
        return float(sum(el.weight for el in self.elements))

    def fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of the goal ontology."""
        payload = {
            "version": self.version,
            "domain": self.domain,
            "outside_scope": list(self.outside_scope),
            "elements": [
                {
                    "id": el.element_id,
                    "tier": el.tier,
                    "weight": el.weight,
                    "depends_on": list(el.depends_on),
                    "nesting_rule": el.nesting_rule,
                }
                for el in self.elements
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class GapEntry:
    """Mapping of one goal element into a specific model version."""

    element_id: str
    status: ElementStatus
    reason: str
    partial_credit: float = 0.0
    switch_name: str | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise GoalOntologyError(f"GapEntry '{self.element_id}' requires a non-empty reason.")
        if (
            isinstance(self.partial_credit, bool)
            or not math.isfinite(self.partial_credit)
            or not (0.0 <= self.partial_credit <= 1.0)
        ):
            raise GoalOntologyError(
                f"GapEntry '{self.element_id}' partial_credit must be in [0, 1], "
                f"got {self.partial_credit}."
            )
        if self.status == ElementStatus.IMPLEMENTED and self.partial_credit != 1.0:
            raise GoalOntologyError(
                f"Implemented GapEntry '{self.element_id}' must carry partial_credit == 1.0."
            )
        if self.status == ElementStatus.ABSENT and self.partial_credit != 0.0:
            raise GoalOntologyError(
                f"Absent GapEntry '{self.element_id}' must carry partial_credit == 0.0."
            )
        if self.status == ElementStatus.SIMPLIFIED and not (0.0 < self.partial_credit < 1.0):
            raise GoalOntologyError(
                f"Simplified GapEntry '{self.element_id}' must carry partial_credit in (0, 1)."
            )


@dataclass(frozen=True)
class CoverageReport:
    """Separate goal-ontology coverage report (never blended with empirical accuracy)."""

    goal_version: str
    model_version: str
    weighted_coverage: float
    implemented_count: int
    simplified_count: int
    absent_count: int
    total_elements: int
    coverage_delta: float | None = None
    monotonicity_passed: bool = True
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GapRegister:
    """Complete mapping of a model version's partial ontology onto a GoalOntology."""

    model_version: str
    goal: GoalOntology
    entries: tuple[GapEntry, ...]

    def __post_init__(self) -> None:
        if not self.model_version.strip():
            raise GoalOntologyError("GapRegister.model_version must be non-empty.")
        goal_ids = {el.element_id for el in self.goal.elements}
        seen: dict[str, GapEntry] = {}
        for entry in self.entries:
            if entry.element_id not in goal_ids:
                raise GoalOntologyError(
                    f"GapRegister '{self.model_version}' references unknown element "
                    f"'{entry.element_id}' (add to goal ontology first)."
                )
            if entry.element_id in seen:
                raise GoalOntologyError(f"Duplicate GapEntry for element '{entry.element_id}'.")
            seen[entry.element_id] = entry
        missing = sorted(goal_ids - set(seen))
        if missing:
            raise GoalOntologyError(
                f"GapRegister '{self.model_version}' is incomplete; "
                f"missing goal elements: {missing}."
            )
        el_map = self.goal.element_map()
        for eid, entry in seen.items():
            if entry.status == ElementStatus.IMPLEMENTED:
                for dep in el_map[eid].depends_on:
                    if seen[dep].status == ElementStatus.ABSENT:
                        raise GoalOntologyError(
                            f"Dependency violation in '{self.model_version}': implemented "
                            f"element '{eid}' depends on absent element '{dep}'."
                        )

    def entry_map(self) -> dict[str, GapEntry]:
        """Return mapping from element_id to GapEntry."""
        return {e.element_id: e for e in self.entries}

    def goal_counts(self) -> dict[str, int]:
        """Return implemented, simplified, and absent element counts."""
        return {
            "implemented": sum(1 for e in self.entries if e.status == ElementStatus.IMPLEMENTED),
            "simplified": sum(1 for e in self.entries if e.status == ElementStatus.SIMPLIFIED),
            "absent": sum(1 for e in self.entries if e.status == ElementStatus.ABSENT),
        }

    def weighted_coverage(self) -> float:
        """Compute sensitivity-weighted coverage in [0, 1] against the named goal version."""
        el_map = self.goal.element_map()
        total_w = self.goal.total_weight()
        covered = sum(el_map[e.element_id].weight * e.partial_credit for e in self.entries)
        return float(covered / total_w)

    def coverage_report(
        self,
        previous: GapRegister | None = None,
        owner_ruling_id: str | None = None,
    ) -> CoverageReport:
        """Compute coverage summary and enforce monotonicity against previous frozen version."""
        cov = self.weighted_coverage()
        counts = self.goal_counts()
        notes: list[str] = []
        delta: float | None = None
        if previous is not None:
            if previous.goal.version != self.goal.version:
                notes.append(
                    f"Goal ontology version changed from '{previous.goal.version}' to "
                    f"'{self.goal.version}'; coverage reported separately."
                )
            else:
                prev_cov = previous.weighted_coverage()
                delta = cov - prev_cov
                prev_map = previous.entry_map()
                regressed: list[str] = []
                for e in self.entries:
                    pe = prev_map[e.element_id]
                    if (
                        pe.status == ElementStatus.IMPLEMENTED
                        and e.status != ElementStatus.IMPLEMENTED
                    ):
                        regressed.append(e.element_id)
                has_ruling = bool(owner_ruling_id and owner_ruling_id.strip())
                if (delta < -1e-12 or regressed) and not has_ruling:
                    raise GoalOntologyError(
                        f"Coverage monotonicity violated for '{self.model_version}': "
                        f"delta={delta:.6f}, regressed_elements={regressed}. "
                        "An explicit owner_ruling_id is required to reduce goal coverage."
                    )
                if regressed or delta < -1e-12:
                    notes.append(
                        f"Owner ruling '{owner_ruling_id}' authorized coverage regression "
                        f"(delta={delta:.6f}, regressed={regressed})."
                    )
        return CoverageReport(
            goal_version=self.goal.version,
            model_version=self.model_version,
            weighted_coverage=cov,
            implemented_count=counts["implemented"],
            simplified_count=counts["simplified"],
            absent_count=counts["absent"],
            total_elements=len(self.entries),
            coverage_delta=delta,
            monotonicity_passed=True,
            notes=tuple(notes),
        )

    def select_next_candidates(self) -> list[GoalElement]:
        """Return unimplemented/simplified goal elements whose dependencies are met."""
        emap = self.entry_map()
        candidates: list[tuple[float, GoalElement]] = []
        for el in self.goal.elements:
            entry = emap[el.element_id]
            if entry.status == ElementStatus.IMPLEMENTED:
                continue
            deps_ready = all(emap[dep].status != ElementStatus.ABSENT for dep in el.depends_on)
            if deps_ready:
                remaining_weight = el.weight * (1.0 - entry.partial_credit)
                candidates.append((remaining_weight, el))
        candidates.sort(key=lambda item: (-item[0], item[1].element_id))
        return [el for _, el in candidates]


def validate_dependency_order(
    goal: GoalOntology,
    ordered_additions: Sequence[str],
    initial_register: GapRegister,
) -> bool:
    """Return True iff adding elements in ``ordered_additions`` respects the goal DAG."""
    emap = {k: v.status for k, v in initial_register.entry_map().items()}
    el_map = goal.element_map()
    for eid in ordered_additions:
        if eid not in el_map:
            return False
        for dep in el_map[eid].depends_on:
            if emap[dep] == ElementStatus.ABSENT:
                return False
        emap[eid] = ElementStatus.IMPLEMENTED
    return True


__all__ = [
    "CoverageReport",
    "ElementStatus",
    "GapEntry",
    "GapRegister",
    "GoalElement",
    "GoalOntology",
    "GoalOntologyError",
    "MisfitSignature",
    "validate_dependency_order",
]
