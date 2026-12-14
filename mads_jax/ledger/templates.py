"""Posting templates compiled from an ontology's flows.

A template is the flow's legs resolved to arrays of the layout. Every leg posts
its fixed coefficient times the flow's one amount array. The ontology's checks
have already decided that each transfer balances, so compiling refuses an
ontology that does not pass them.

A flow along a pooled relation, a market with no stored links, has two amount
arrays, its margins: what each source pays (``amount_shape``) and what each
destination receives (``received_shape``). Its source legs post the first and its
destination legs the second.
"""

from __future__ import annotations

from dataclasses import dataclass

from mads_jax._errors import LedgerError
from mads_jax.core.layout import Layout
from mads_jax.ontology import AgentType, Flow, Ontology, Quantity, Relation
from mads_jax.ontology.checks import leg_quantity


@dataclass(frozen=True)
class Leg:
    """One coefficient on one array. ``target`` is self, src, dst or edge."""

    target: str
    section: str  # "agents" or "relations"
    holder: str
    quantity: str
    coef: float


@dataclass(frozen=True)
class Template:
    """A compiled flow: where its amount lives and which arrays its legs post to."""

    flow: str
    kind: str  # transfer, revaluation or boundary
    holder: str  # the agent type (flow within one agent) or the relation (flow along edges)
    relation: str | None
    amount_shape: tuple[int, ...]  # for a pooled flow, what each source pays
    legs: tuple[Leg, ...]
    received_shape: tuple[int, ...] | None = None  # a pooled flow only: what each destination gets
    departure: str = ""  # why a pooled flow's two margins may differ, from the ontology

    @property
    def pooled(self) -> bool:
        """True for a flow along a pooled relation, posted by its two margins."""
        return self.received_shape is not None


def compile_templates(onto: Ontology, layout: Layout) -> dict[str, Template]:
    """One template per flow. Raises OntologyError if the ontology fails its checks."""
    onto.check()
    out: dict[str, Template] = {}
    for name, f in onto.of_type(Flow).items():
        out[name] = _compile(onto, layout, f)
    return out


def _compile(onto: Ontology, layout: Layout, f: Flow) -> Template:
    legs: list[Leg] = []
    trailing: set[tuple[int, ...]] = set()
    rel = onto.entries[f.relation] if f.relation is not None else None
    holder = ""
    for ref, coef in f.legs:
        q = leg_quantity(onto, f, ref)
        if not isinstance(q, Quantity):  # pragma: no cover - check() has refused this already
            raise LedgerError(f"flow {f.name}: {q}")
        trailing.add(q.shape)
        if isinstance(rel, Relation):
            target = ref.partition(".")[0]
            section = "relations" if target == "edge" else "agents"
            holder = rel.name
        else:
            target, section, holder = "self", "agents", q.holder
            assert isinstance(onto.entries[q.holder], AgentType)
        legs.append(Leg(target, section, q.holder, q.name, float(coef)))
    if len(trailing) != 1:
        raise LedgerError(
            f"flow {f.name}: its legs post to quantities of different shapes {sorted(trailing)}, "
            "so one amount array cannot serve them all"
        )
    tail = trailing.pop()
    if isinstance(rel, Relation) and rel.weights == "pooled":
        return Template(
            f.name,
            f.kind,
            rel.name,
            f.relation,
            (layout.capacities[rel.src], *tail),
            tuple(legs),
            received_shape=(layout.capacities[rel.dst], *tail),
            departure=f.departure,
        )
    shape = (layout.capacities[holder], *tail)
    return Template(f.name, f.kind, holder, f.relation, shape, tuple(legs), departure=f.departure)


__all__ = ["Leg", "Template", "compile_templates"]
