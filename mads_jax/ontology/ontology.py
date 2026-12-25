"""The Ontology builder.

Declaring an entry checks what can be checked locally at once: the name's
syntax, uniqueness, and that enumerated fields hold allowed values. Everything
that depends on other entries, and the tier rules, is checked by
``Ontology.issues()`` and ``Ontology.check()``, which report every problem
together instead of stopping at the first.

All named entries share one namespace, so a reference such as a claim's
``cause`` can never be ambiguous. Quantities are addressed by path.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from mads_jax._errors import OntologyError
from mads_jax.ontology.declarations import Credential, Declaration, Validity, placement_for_tier
from mads_jax.ontology.entries import (
    EPISTEMIC_STATUSES,
    FLOW_KINDS,
    INSTITUTION_KINDS,
    INVARIANT_KINDS,
    LAGS,
    PARAM_CHANNELS,
    QUANTITY_KINDS,
    REGULARITY_KINDS,
    REGULARITY_ROLES,
    RESERVED,
    RULE_KINDS,
    SIDES,
    SIGNS,
    WEIGHTS,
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

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

Entry = (
    AgentType
    | ConservedGroup
    | Invariant
    | Relation
    | Flow
    | Mechanism
    | Institution
    | ExogenousInput
    | ExogenousSector
    | Observation
    | Regularity
    | Claim
)


@dataclass(frozen=True)
class Issue:
    """One problem found in an ontology. Errors block ``check()``. Warnings are reported."""

    severity: str  # "error" or "warning"
    entry: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity.upper()} {self.entry}: {self.message}"


def _choice(value: str | None, allowed: tuple[str, ...], what: str, entry: str) -> None:
    if value not in allowed:
        raise OntologyError(f"{entry}: {what} {value!r} is not one of {', '.join(allowed)}")


def _legs(legs: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Legs sorted by reference, so declaration order never changes the content hash.

    Numbers become floats. Anything else is kept as given, for the checks to report.
    """
    out = []
    for ref, coef in legs.items():
        ok = isinstance(coef, int | float) and not isinstance(coef, bool)
        out.append((str(ref), float(coef) if ok else coef))
    return tuple(sorted(out, key=lambda leg: leg[0]))


def _opt_float(value: float | None, what: str, entry: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise OntologyError(f"{entry}: {what} {value!r} is not a number")
    return float(value)


def _credential(text: str, entry: str) -> Credential:
    try:
        return Credential.parse(text)
    except ValueError as e:
        raise OntologyError(f"{entry}: {e}") from None


class Ontology:
    """A typed description of the system to be simulated, with every entry tiered."""

    def __init__(self, name: str, register: Iterable[str] | None = None) -> None:
        if not _NAME_RE.match(name.replace("-", "_")):
            raise OntologyError(
                f"ontology name {name!r} must be lower case letters, digits, - or _"
            )
        self.name = name
        #: ontology-ledger ids that resolve, when the caller supplies the register
        self.register: frozenset[str] | None = None if register is None else frozenset(register)
        self.entries: dict[str, Entry] = {}
        self.quantities: dict[str, Quantity] = {}
        self.opening_provenance: Opening | None = None

    # ----------------------------------------------------------------------------- helpers
    def _add(self, entry: Entry) -> None:
        name = entry.name
        if not _NAME_RE.match(name):
            raise OntologyError(f"name {name!r} must match [a-z][a-z0-9_]*")
        if name in RESERVED:
            raise OntologyError(f"name {name!r} is reserved")
        if name in self.entries:
            kind = type(self.entries[name]).__name__
            raise OntologyError(f"name {name!r} is already declared, as a {kind}")
        self.entries[name] = entry

    def of_type[T](self, cls: type[T]) -> dict[str, T]:
        """The declared entries of one type, by name, in declaration order."""
        return {n: e for n, e in self.entries.items() if isinstance(e, cls)}

    # ----------------------------------------------------------------------------- structure
    def agent_type(
        self,
        name: str,
        capacity: int,
        opening_count: int | None = None,
        turnover_mechanism: str | None = None,
        description: str = "",
        count_rule: str = "",
    ) -> AgentType:
        """Declare a kind of agent with a fixed number of slots, and where the count comes from."""
        e = AgentType(
            name=name,
            capacity=capacity,
            opening_count=capacity if opening_count is None else opening_count,
            turnover_mechanism=turnover_mechanism,
            description=description,
            count_rule=count_rule,
        )
        self._add(e)
        return e

    def quantity(
        self,
        holder: str,
        name: str,
        kind: str,
        unit: str = "",
        shape: tuple[int, ...] = (),
        instrument: str | None = None,
        side: str | None = None,
        unconserved: bool = False,
        description: str = "",
    ) -> Quantity:
        """Declare a field of an agent type, or of a relation's edges."""
        path = f"{holder}.{name}"
        if not _NAME_RE.match(name):
            raise OntologyError(f"quantity name {name!r} must match [a-z][a-z0-9_]*")
        _choice(kind, QUANTITY_KINDS, "kind", path)
        if side is not None:
            _choice(side, SIDES, "side", path)
        if path in self.quantities:
            raise OntologyError(f"quantity {path} is already declared")
        q = Quantity(
            holder, name, kind, unit, tuple(shape), instrument, side, unconserved, description
        )
        self.quantities[path] = q
        return q

    def relation(
        self,
        name: str,
        src: str,
        dst: str,
        capacity: int,
        weights: str,
        mechanism: str | None = None,
        description: str = "",
        rule_kind: str | None = None,
        seed: str = "",
    ) -> Relation:
        """Declare a kind of edge between two agent types. A pooled relation has capacity 0."""
        _choice(weights, WEIGHTS, "weights", name)
        if rule_kind is not None:
            _choice(rule_kind, RULE_KINDS, "rule kind", name)
        e = Relation(name, src, dst, capacity, weights, mechanism, description, rule_kind, seed)
        self._add(e)
        return e

    def conserved(
        self,
        name: str,
        members: Iterable[str],
        credential: str,
        ledger: str = "none: an identity",
        generative_process: str = "",
        consequences: str = "",
        convention: str = "",
    ) -> ConservedGroup:
        """Declare stocks whose total no internal flow changes (a Tier-0 conservation invariant)."""
        d = Declaration(
            tier=0,
            credential=_credential(credential, name),
            placement="hard-constraint",
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
        )
        e = ConservedGroup(name, tuple(sorted(members)), d, convention)
        self._add(e)
        return e

    def invariant(
        self,
        name: str,
        reads: Iterable[str],
        credential: str,
        *,
        kind: str = "identity",
        expression: str = "",
        ledger: str = "none: a constitutive invariant",
        generative_process: str = "",
        consequences: str = "",
        description: str = "",
    ) -> Invariant:
        """Declare a domain-specific Tier-0 constitutive invariant (beyond conservation)."""
        _choice(kind, INVARIANT_KINDS, "invariant kind", name)
        d = Declaration(
            tier=0,
            credential=_credential(credential, name),
            placement="hard-constraint",
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
        )
        e = Invariant(name, tuple(sorted(reads)), d, kind, expression, description)
        self._add(e)
        return e

    def flow(
        self,
        name: str,
        legs: Mapping[str, float],
        mechanism: str,
        relation: str | None = None,
        kind: str = "transfer",
        counterparty: str | None = None,
        description: str = "",
        departure: str = "",
    ) -> Flow:
        """Declare a movement of quantities produced by a mechanism."""
        _choice(kind, FLOW_KINDS, "kind", name)
        e = Flow(name, _legs(legs), mechanism, relation, kind, counterparty, description, departure)
        self._add(e)
        return e

    # ----------------------------------------------------------------------------- tiered entries
    def mechanism(
        self,
        name: str,
        closures: Iterable[str],
        credential: str,
        generative_process: str,
        consequences: str,
        tier: int = 3,
        ledger: str = "none: not recorded",
        sets: Iterable[str] = (),
        joining_rule: str = "",
        idealisations: Iterable[str] = (),
        epistemic_status: str = "",
        channel: str = "",
    ) -> Mechanism:
        """Declare a behavioural hypothesis. Tier 3, or Tier 2 licensed by a ledger row."""
        if epistemic_status:
            _choice(epistemic_status, EPISTEMIC_STATUSES, "epistemic_status", name)
        if channel:
            _choice(channel, PARAM_CHANNELS, "channel", name)
        d = Declaration(
            tier=tier,
            credential=_credential(credential, name),
            placement="mechanism" if tier == 2 else placement_for_tier(tier),
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
        )
        e = Mechanism(
            name,
            tuple(closures),
            d,
            tuple(sorted(sets)),
            joining_rule,
            tuple(idealisations),
            epistemic_status,
            channel,
        )
        self._add(e)
        return e

    def institution(
        self,
        name: str,
        credential: str,
        start: str,
        regime: str,
        end: str | None = None,
        ledger: str = "none: an institutional fact",
        description: str = "",
        generative_process: str = "",
        consequences: str = "",
        kind: str = "enacted_rule",
        unit: str = "",
        value: float | None = None,
        uncertainty_low: float | None = None,
        uncertainty_high: float | None = None,
        applied_to: str = "",
    ) -> Institution:
        """Declare a dated institutional rule, measured constant, or dated input (Tier 1)."""
        _choice(kind, INSTITUTION_KINDS, "kind", name)
        val = _opt_float(value, "value", name)
        u_lo = _opt_float(uncertainty_low, "uncertainty_low", name)
        u_hi = _opt_float(uncertainty_high, "uncertainty_high", name)
        d = Declaration(
            tier=1,
            credential=_credential(credential, name),
            placement="dated-rule",
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
            validity=Validity(start=start, regime=regime, end=end),
        )
        e = Institution(name, d, description, kind, unit, val, u_lo, u_hi, applied_to)
        self._add(e)
        return e

    def regularity(
        self,
        name: str,
        credential: str,
        reference: float | None = None,
        statistic: str = "",
        ledger: str = "none: a validation target",
        generative_process: str = "",
        consequences: str = "",
        observation: str = "",
        summary: str = "end",
        role: str = "held_out",
        kind: str = "shape",
        source_anchor: SourceAnchor | None = None,
        regime_scope: RegimeScope | None = None,
    ) -> Regularity:
        """Declare a pattern that serves as a validation target or soft penalty (Tier 2)."""
        if isinstance(reference, bool):
            raise OntologyError(f"{name}: reference {reference!r} is not a number")
        if summary not in ("end", "mean"):
            raise OntologyError(f"{name}: summary {summary!r} is not 'end' or 'mean'")
        _choice(role, REGULARITY_ROLES, "role", name)
        _choice(kind, REGULARITY_KINDS, "kind", name)
        d = Declaration(
            tier=2,
            credential=_credential(credential, name),
            placement="validation-target",
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
        )
        # A float always, so reference=1 and reference=1.0 give the same bytes and hash.
        ref = None if reference is None else float(reference)
        e = Regularity(
            name,
            d,
            ref,
            statistic,
            observation,
            summary,
            role,
            kind,
            source_anchor,
            regime_scope,
        )
        self._add(e)
        return e

    def observation(
        self,
        name: str,
        reads: Iterable[str],
        credential: str,
        tier: int,
        scored: bool = True,
        start: str | None = None,
        regime: str | None = None,
        end: str | None = None,
        ledger: str = "none: a measurement definition",
        description: str = "",
        generative_process: str = "",
        consequences: str = "",
        published: bool = False,
        lags: Iterable[str] = (),
        construction_inputs: Iterable[str] = (),
    ) -> Observation:
        """Declare the map from state to an output that is scored or compared with data.

        ``published=True`` lets closures read it a step later; ``lags`` names observations
        whose previous-step value it reads."""
        validity = None
        if start is not None or regime is not None:
            validity = Validity(start=start or "", regime=regime or "", end=end)
        d = Declaration(
            tier=tier,
            credential=_credential(credential, name),
            placement=placement_for_tier(tier),
            ledger=ledger,
            generative_process=generative_process,
            consequences=consequences,
            validity=validity,
        )
        e = Observation(
            name,
            tuple(sorted(reads)),
            d,
            scored,
            description,
            published,
            tuple(sorted(lags)),
            tuple(sorted(construction_inputs)),
        )
        self._add(e)
        return e

    def claim(
        self,
        name: str,
        cause: str,
        effect: str,
        sign: str,
        lag: str,
        credential: str,
        source_anchor: SourceAnchor | None = None,
        counterpart: CounterpartSpec | None = None,
        regime_scope: RegimeScope | None = None,
    ) -> Claim:
        """Declare an expected causal link, checked later against the model's derivatives."""
        _choice(sign, SIGNS, "sign", name)
        _choice(lag, LAGS, "lag", name)
        d = Declaration(
            tier=3,
            credential=_credential(credential, name),
            placement="swappable-closure",
        )
        e = Claim(name, cause, effect, sign, lag, d, source_anchor, counterpart, regime_scope)
        self._add(e)
        return e

    # ----------------------------------------------------------------------------- provenance
    def exogenous_input(
        self, name: str, source: str, vintage: str, unit: str = "", description: str = ""
    ) -> ExogenousInput:
        """Declare a series that enters from outside the model."""
        e = ExogenousInput(name, source, vintage, unit, description)
        self._add(e)
        return e

    def exogenous_sector(self, name: str, description: str = "") -> ExogenousSector:
        """Declare a sector outside the model that boundary flows may cross to."""
        e = ExogenousSector(name, description)
        self._add(e)
        return e

    def opening(
        self,
        description: str,
        sources: Iterable[str] = (),
        vintage: str = "",
        imputations: str = "",
    ) -> Opening:
        """Declare how the opening state is built. One per ontology."""
        if self.opening_provenance is not None:
            raise OntologyError("the opening provenance is already declared")
        o = Opening(description, tuple(sources), vintage, imputations)
        self.opening_provenance = o
        return o

    # ----------------------------------------------------------------------------- checking
    def issues(self) -> list[Issue]:
        """Every problem the checks find, errors and warnings, in a stable order."""
        from mads_jax.ontology.checks import all_issues

        return all_issues(self)

    def check(self) -> list[Issue]:
        """Raise OntologyError listing every error. Return the warnings."""
        found = self.issues()
        errors = [i for i in found if i.severity == "error"]
        if errors:
            listing = "\n".join(f"  {i}" for i in errors)
            raise OntologyError(f"ontology {self.name!r} has {len(errors)} error(s):\n{listing}")
        return [i for i in found if i.severity == "warning"]


__all__ = ["Entry", "Issue", "Ontology"]
