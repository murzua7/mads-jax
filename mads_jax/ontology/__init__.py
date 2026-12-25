"""The ontology layer: a typed description of the simulated system, every entry tiered.

This layer imports nothing from JAX, so an ontology can be written, checked and
reviewed on a machine without it.
"""

from __future__ import annotations

from mads_jax.ontology.declarations import Credential, Declaration, Validity
from mads_jax.ontology.entries import (
    EPISTEMIC_STATUSES,
    INSTITUTION_KINDS,
    INVARIANT_KINDS,
    PARAM_CHANNELS,
    REGULARITY_KINDS,
    REGULARITY_ROLES,
    AgentType,
    Claim,
    ConservedGroup,
    CounterpartSpec,
    ExogenousInput,
    ExogenousSector,
    Flow,
    Institution,
    Invariant,
    Mechanism,
    Observation,
    Opening,
    Quantity,
    RegimeScope,
    Regularity,
    Relation,
    SourceAnchor,
)
from mads_jax.ontology.goal import (
    CoverageReport,
    ElementStatus,
    GapEntry,
    GapRegister,
    GoalElement,
    GoalOntology,
    GoalOntologyError,
    MisfitSignature,
    validate_dependency_order,
)
from mads_jax.ontology.ontology import Issue, Ontology

__all__ = [
    "EPISTEMIC_STATUSES",
    "INSTITUTION_KINDS",
    "INVARIANT_KINDS",
    "PARAM_CHANNELS",
    "REGULARITY_KINDS",
    "REGULARITY_ROLES",
    "AgentType",
    "Claim",
    "ConservedGroup",
    "CounterpartSpec",
    "CoverageReport",
    "Credential",
    "Declaration",
    "ElementStatus",
    "ExogenousInput",
    "ExogenousSector",
    "Flow",
    "GapEntry",
    "GapRegister",
    "GoalElement",
    "GoalOntology",
    "GoalOntologyError",
    "Institution",
    "Invariant",
    "Issue",
    "Mechanism",
    "MisfitSignature",
    "Observation",
    "Ontology",
    "Opening",
    "Quantity",
    "RegimeScope",
    "Regularity",
    "Relation",
    "SourceAnchor",
    "Validity",
    "validate_dependency_order",
]
