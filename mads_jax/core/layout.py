"""The fixed state layout generated from an ontology (design Rule 2, section 4.3).

A model's state is two nested dictionaries of arrays, both pytrees:

``state``, carried and differentiable, float64:
    state["agents"][<type>][<quantity>]      shape (capacity, *quantity.shape)
    state["agents"][<type>]["alive"]         shape (capacity,), only for types with turnover
    state["relations"][<rel>][<quantity>]    shape (edge capacity, *quantity.shape)
    state["relations"][<rel>]["weight"]      shape (edge capacity,), except learned relations
    state["relations"][<rel>]["active"]      shape (edge capacity,)

``statics``, fixed through a run and never differentiated:
    statics["agents"][<type>][<const quantity>]
    statics["relations"][<rel>]["src"], ["dst"]   int32 slot indices of each edge's endpoints
    statics["relations"][<rel>][<const quantity>]

A roll adds ``state["agg"][<aggregate>]``, the aggregates computed at the end of each
step for the phases of the next, and ``state["obs"][<observation>]``, the carried values
of published and lagged observations. ``validate`` ignores both.

Masks are floats holding 0.0 or 1.0, so a whole state can be differentiated and a
mask can multiply an array directly. A learned relation's weights are Tier-3
parameters, so they live with the parameters, not in the state.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np

from mads_jax._errors import BuildError
from mads_jax._precision import require_float64
from mads_jax.ontology import AgentType, ConservedGroup, Ontology, Relation
from mads_jax.ontology import io as oio

State = dict[str, dict[str, dict[str, Any]]]
ALIVE, WEIGHT, ACTIVE, SRC, DST = "alive", "weight", "active", "src", "dst"
_RESERVED_FIELDS = frozenset({ALIVE, WEIGHT, ACTIVE, SRC, DST})


@dataclass(frozen=True)
class Field:
    """One array of the state or the statics."""

    section: str  # "agents" or "relations"
    holder: str
    name: str
    kind: str  # stock, signal, const, or mask, weight, index
    shape: tuple[int, ...]

    @property
    def path(self) -> str:
        return f"{self.holder}.{self.name}"


@dataclass(frozen=True)
class Layout:
    """Every array a model built from one ontology holds, with its shape and kind."""

    ontology_hash: str
    capacities: dict[str, int]
    relations: dict[str, tuple[str, str]]  # name -> (src type, dst type)
    fields: tuple[Field, ...]
    instruments: dict[str, tuple[tuple[str, str, str], ...]]  # name -> ((section, path, side), ...)
    groups: dict[str, tuple[tuple[str, str], ...]]  # name -> ((section, path), ...)
    openings: dict[str, int] = dc_field(default_factory=dict)  # type with turnover -> slots alive
    pooled: dict[str, tuple[str, str]] = dc_field(default_factory=dict)  # no edge slots

    @classmethod
    def from_ontology(cls, onto: Ontology) -> Layout:
        """The layout of a checked ontology. Raises OntologyError if the ontology has errors."""
        onto.check()
        capacities: dict[str, int] = {}
        fields: list[Field] = []
        relations: dict[str, tuple[str, str]] = {}
        openings: dict[str, int] = {}
        for name, a in onto.of_type(AgentType).items():
            capacities[name] = a.capacity
            if a.turnover_mechanism is not None:
                fields.append(Field("agents", name, ALIVE, "mask", (a.capacity,)))
                openings[name] = a.opening_count
        pooled: dict[str, tuple[str, str]] = {}
        for name, r in onto.of_type(Relation).items():
            if r.weights == "pooled":  # all-to-all, posted by margins: nothing stored per edge
                pooled[name] = (r.src, r.dst)
                continue
            capacities[name] = r.capacity
            relations[name] = (r.src, r.dst)
            fields.append(Field("relations", name, SRC, "index", (r.capacity,)))
            fields.append(Field("relations", name, DST, "index", (r.capacity,)))
            fields.append(Field("relations", name, ACTIVE, "mask", (r.capacity,)))
            if r.weights != "learned":
                fields.append(Field("relations", name, WEIGHT, "weight", (r.capacity,)))
        section_of = {n: "agents" for n in onto.of_type(AgentType)}
        section_of.update({n: "relations" for n in onto.of_type(Relation)})
        instruments: dict[str, list[tuple[str, str, str]]] = {}
        for path in sorted(onto.quantities):
            q = onto.quantities[path]
            if q.name in _RESERVED_FIELDS:
                raise BuildError(f"quantity {path}: the name {q.name!r} is reserved by the layout")
            section = section_of[q.holder]
            fields.append(
                Field(section, q.holder, q.name, q.kind, (capacities[q.holder], *q.shape))
            )
            if q.instrument is not None and q.side is not None:
                instruments.setdefault(q.instrument, []).append((section, path, q.side))
        groups = {
            n: tuple((section_of[p.split(".")[0]], p) for p in g.members)
            for n, g in onto.of_type(ConservedGroup).items()
        }
        return cls(
            ontology_hash=oio.content_hash(onto),
            capacities=capacities,
            relations=relations,
            fields=tuple(fields),
            instruments={k: tuple(v) for k, v in instruments.items()},
            groups=groups,
            openings=openings,
            pooled=pooled,
        )

    # --------------------------------------------------------------------------------- views
    def carried(self) -> tuple[Field, ...]:
        """Fields in the differentiable state."""
        return tuple(f for f in self.fields if f.kind in ("stock", "signal", "mask", "weight"))

    def fixed(self) -> tuple[Field, ...]:
        """Fields in the statics."""
        return tuple(f for f in self.fields if f.kind in ("const", "index"))

    def field(self, section: str, path: str) -> Field:
        holder, _, name = path.partition(".")
        for f in self.fields:
            if (f.section, f.holder, f.name) == (section, holder, name):
                return f
        raise KeyError(f"no field {section}/{path}")

    # --------------------------------------------------------------------------------- arrays
    def zeros(self, allow_float32: bool = False) -> tuple[State, State]:
        """A state and statics of the right shapes. Indices and values start at 0, and masks at
        1, except that a type with turnover has only its first ``opening_count`` slots alive."""
        require_float64(allow_float32)
        import jax.numpy as jnp

        state: State = {"agents": {}, "relations": {}}
        statics: State = {"agents": {}, "relations": {}}
        for h in self.capacities:
            section = "relations" if h in self.relations else "agents"
            state[section][h] = {}
            statics[section][h] = {}
        for f in self.carried():
            fill = 1.0 if f.kind in ("mask", "weight") else 0.0
            array = jnp.full(f.shape, fill, dtype=jnp.float64)
            if f.name == ALIVE and f.holder in self.openings:
                array = (jnp.arange(f.shape[0]) < self.openings[f.holder]).astype(jnp.float64)
            state[f.section][f.holder][f.name] = array
        for f in self.fixed():
            dtype = jnp.int32 if f.kind == "index" else jnp.float64
            statics[f.section][f.holder][f.name] = jnp.zeros(f.shape, dtype=dtype)
        return state, statics

    def validate(self, state: State, statics: State, allow_float32: bool = False) -> None:
        """Raise BuildError naming every array that is missing, extra, of the wrong shape or
        precision, or a mask holding anything but 0.0 and 1.0. Reads concrete values, so call
        it on a state outside a compiled function."""
        problems: list[str] = []
        # aggregates and carried observations, which a roll adds
        state = {k: v for k, v in state.items() if k not in ("agg", "obs")}
        for label, tree, fields in (
            ("state", state, self.carried()),
            ("statics", statics, self.fixed()),
        ):
            expected = {(f.section, f.holder, f.name): f for f in fields}
            present = {(s, h, n): tree[s][h][n] for s in tree for h in tree[s] for n in tree[s][h]}
            for key in sorted(set(expected) - set(present)):
                problems.append(f"{label} lacks {'/'.join(key)}")
            for key in sorted(set(present) - set(expected)):
                problems.append(f"{label} has an undeclared array {'/'.join(key)}")
            for key in sorted(set(expected) & set(present)):
                a, f = present[key], expected[key]
                if tuple(np.shape(a)) != f.shape:
                    problems.append(
                        f"{label} {'/'.join(key)} has shape {np.shape(a)}, not {f.shape}"
                    )
                kind = np.asarray(a).dtype.kind if not hasattr(a, "dtype") else a.dtype.kind
                if f.kind == "index" and kind not in "iu":
                    problems.append(f"{label} {'/'.join(key)} must hold integers")
                if f.kind != "index" and kind != "f":
                    problems.append(f"{label} {'/'.join(key)} must hold floats")
                elif f.kind != "index" and not allow_float32 and np.dtype(a.dtype) != np.float64:
                    problems.append(f"{label} {'/'.join(key)} must be float64, not {a.dtype}")
                if f.kind == "mask" and kind == "f":
                    values = np.asarray(a)
                    if not np.all((values == 0.0) | (values == 1.0)):
                        problems.append(f"{label} {'/'.join(key)} must hold only 0.0 and 1.0")
        problems.extend(self._index_problems(statics))
        if problems:
            raise BuildError("state does not match its layout:\n  " + "\n  ".join(problems))

    def validate_indices(self, statics: State) -> None:
        """Raise BuildError if any edge's endpoint index lies outside its agent type."""
        problems = self._index_problems(statics)
        if problems:
            raise BuildError("edge indices out of range:\n  " + "\n  ".join(problems))

    def _index_problems(self, statics: State) -> list[str]:
        problems: list[str] = []
        for rel, (src, dst) in self.relations.items():
            for end, typ in ((SRC, src), (DST, dst)):
                idx = statics.get("relations", {}).get(rel, {}).get(end)
                if idx is None:
                    continue
                arr = np.asarray(idx)
                if arr.size and (arr.min() < 0 or arr.max() >= self.capacities[typ]):
                    top = self.capacities[typ] - 1
                    problems.append(f"statics relations/{rel}/{end} points outside 0..{top}")
        return problems


__all__ = ["ACTIVE", "ALIVE", "DST", "SRC", "WEIGHT", "Field", "Layout", "State"]
