"""The audit: a model's row of the paper's Table 2, and the reason for each mark.

Marks follow the table's caption. ``●`` satisfied, ``∘`` partial, ``–`` absent.

- C0 (differentiable through discrete decisions): satisfied when every regime switch
  on a gradient path is a named stand-in. Partial when the model has no discrete
  decision at all, as the caption says, or when it keeps some decisions discrete on
  purpose (``keep`` sites). Absent when an unnamed regime switch reaches the gradient.
  A regime switch is a primitive in ``DISCRETE_PRIMITIVES`` (rounding, ordering, sign),
  a select chosen by a comparison of simulated quantities between values other than
  the two compared, a comparison cast into the arithmetic, a cast from float to an
  integer, a branch (``cond``) chosen by a simulated quantity, or a bare
  ``stop_gradient`` (an unnamed cut). Raw kinks (``KINKS``: a maximum, minimum,
  absolute value or clamp, and a select between the two values it compares, possibly
  clamped already) are continuous with a one-sided slope, so they are listed with their
  site and do not lower the mark. Named gradient cuts are listed and do not lower the
  mark, as DABS's declared cuts do not in the paper, and named numerical guards
  (``smooth.guard``) are listed as guards.
- C1 (agents of several types): satisfied with more than one agent type.
- C2 (several kinds of relation): satisfied with more than one relation kind with stored
  structure; pooled relations, all-to-all by definition, are listed as mean-field markets and
  not counted.
- C3 (feedback between agents and aggregates): satisfied when a phase reads a
  published observation or an aggregate, the statistics computed at the end of a step.
  Published observations and aggregates no phase reads are open loops, listed as
  ``obs.<name>`` and ``agg.<name>`` without lowering the mark.
- C4 (a structural prior ranked by certainty): every declared tier-0 invariant (whether a
  conservation law on stocks or a domain identity such as ballot exclusivity) is held by
  construction. Satisfied when at least one regularity serves as a validation target, meaning it
  names an observation the model implements, so that ``validate`` can compare the two. Partial
  otherwise, matching the caption's reason for DABS. Regularities that name no observation are
  listed. The reason says whether the comparison was run on a trajectory given to ``audit`` or
  rests on the declaration.
- C5 (learning confined to what the prior leaves open): satisfied when only tier-3
  parameters train, partial when temperatures train too.

The audit checks structure, not truth: a tier is the author's judgement, written down.
A model is a MADS when all six marks are satisfied, a partial instance when none is
absent, and not a MADS otherwise, as the table's last column reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend.core import Literal

from mads_jax.audit.validation import linked_regularities, validate
from mads_jax.core.layout import ALIVE
from mads_jax.model import BuiltModel, make_view
from mads_jax.model.builder import _Namespace, _spec
from mads_jax.model.jaxpr import _scan_counts, forward
from mads_jax.ontology import (
    AgentType,
    ConservedGroup,
    Flow,
    Invariant,
    Quantity,
    Regularity,
    Relation,
)

SATISFIED, PARTIAL, ABSENT = "●", "∘", "–"

_NAMED_PREFIXES = ("mads_smooth_", "mads_discrete__", "mads_cut__", "mads_guard__")

#: primitives that switch regime when they act on the differentiated path: their result is
#: piecewise constant in their input, so the slope through them is zero almost everywhere
DISCRETE_PRIMITIVES = frozenset(
    {"argmax", "argmin", "sort", "floor", "ceil", "round", "sign", "top_k"}
)
#: comparisons, which count only through what consumes them: a select between other values, a
#: cast into the arithmetic, or a branch (a select between the two values compared is a kink)
COMPARISONS = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
#: kinks: continuous, with a one-sided slope everywhere, so they are listed with their site and
#: do not lower C0
KINKS = frozenset({"max", "min", "abs", "clamp"})

#: primitives that pass a value through unchanged in kind, for telling which values a select
#: chooses between
_SAME_VALUE = frozenset({"broadcast_in_dim", "reshape", "squeeze", "expand_dims", "copy"})

Key = tuple[Any, ...]


def _literal_key(v: Any) -> Key:
    value = getattr(v, "val", None)
    try:
        return ("lit", float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ("lit-array", id(v))


def _members(k: Key) -> frozenset[Key]:
    """The values a key stands for: itself, and for a kink's output each value it chooses
    between, so a clamp of a clamped value is matched either way."""
    return frozenset({k}) | k[1] if k[0] == "kinked" else frozenset({k})


def _is_kink_select(eqn: Any, key: Any) -> bool:
    """A select between the two values its predicate compares, either of them possibly the
    output of another kink: ``where(x < lo, lo, x)``, or ``where(x < lo, lo, min(x, hi))``,
    or a two-sided clamp written with nested ``where`` calls. Such a select is continuous where
    the comparison flips."""
    if len(eqn.invars) != 3:
        return False
    pred = key(eqn.invars[0])
    if pred[0] != "cmp":
        return False
    a, b = (_members(key(v)) for v in eqn.invars[1:])
    return (pred[1] in a and pred[2] in b) or (pred[2] in a and pred[1] in b)


#: wrappers whose program's outputs are the call's outputs one for one, so keys found inside
#: carry out (a loop's are not: its outputs are later iterations, or stacked)
_CALLS = frozenset({"jit", "pjit", "closed_call", "core_call", "remat", "checkpoint"})


def _propagate(jaxpr: Any, env: dict[int, Key]) -> dict[int, Key]:
    """The key of every variable of a program, given its inputs' keys."""
    keys: dict[int, Key] = dict(env)

    def key(v: Any) -> Key:
        if isinstance(v, Literal):
            return _literal_key(v)
        return keys.get(id(v), ("v", id(v)))

    for eqn in jaxpr.eqns:
        for v, k in zip(eqn.outvars, _out_keys(eqn, key), strict=True):
            keys[id(v)] = k
    return keys


def _out_keys(eqn: Any, key: Any) -> list[Key]:
    """A key for each output: the same key as the input for a value passed through unchanged,
    ``("cmp", a, b)`` for an ordering comparison of a and b, ``("kinked", {values})`` for a
    maximum, a minimum or a kink select, and a fresh key otherwise."""
    prim = str(eqn.primitive.name)
    inexact_cast = prim == "convert_element_type" and jnp.issubdtype(
        eqn.params.get("new_dtype", jnp.float64), jnp.inexact
    )
    if prim in _SAME_VALUE or inexact_cast:
        return [key(eqn.invars[0])]
    if prim in ("lt", "le", "gt", "ge"):
        return [("cmp", key(eqn.invars[0]), key(eqn.invars[1]))]
    if prim in ("max", "min") or (prim == "select_n" and _is_kink_select(eqn, key)):
        values = eqn.invars if prim != "select_n" else eqn.invars[1:]
        return [("kinked", frozenset().union(*(_members(key(v)) for v in values)))]
    subs = _subprograms(eqn) if prim in _CALLS else []
    if len(subs) == 1 and len(subs[0].invars) == len(eqn.invars):
        sub = subs[0]
        inner = _propagate(
            sub, {id(sv): key(v) for sv, v in zip(sub.invars, eqn.invars, strict=True)}
        )
        return [
            _literal_key(v) if isinstance(v, Literal) else inner.get(id(v), ("v", id(ov)))
            for v, ov in zip(sub.outvars, eqn.outvars, strict=True)
        ]
    return [("v", id(v)) for v in eqn.outvars]


def _discrete_kind(eqn: Any, ins: list[bool], key: Any) -> tuple[str, str] | None:
    """("switch" or "kink", label) for an equation on the reached inputs, or None."""
    prim = str(eqn.primitive.name)
    if prim == "select_n":
        if not ins[0]:
            return None
        if _is_kink_select(eqn, key):
            return ("kink", "select between the values it compares")
        return ("switch", "select_n")
    if prim in KINKS:
        return ("kink", prim)
    if prim in DISCRETE_PRIMITIVES:
        return ("switch", prim)
    if prim == "convert_element_type":
        src = getattr(eqn.invars[0].aval, "dtype", None)
        dst = eqn.params.get("new_dtype")
        if src is None or dst is None:
            return None
        if jnp.issubdtype(src, jnp.floating) and not jnp.issubdtype(dst, jnp.inexact):
            return ("switch", f"convert_element_type to {jnp.dtype(dst).name}")
        if src == jnp.bool_ and ins[0]:
            return ("switch", "a comparison cast into the arithmetic")
        return None
    if prim == "cond":
        return ("switch", "cond") if ins[0] else None
    if prim == "stop_gradient":
        return ("switch", "stop_gradient (an unnamed cut)")
    return None


@dataclass
class Audit:
    """The audit of one built model."""

    row: dict[str, tuple[str, str]]  # characteristic -> (mark, reason)
    verdict: str  # "MADS", "partial instance" or "not a MADS"
    departures: dict[str, list[Any]] = field(default_factory=dict)
    model_hash: str = ""

    def table_row(self) -> str:
        marks = " ".join(f"{c} {m}" for c, (m, _) in self.row.items())
        return f"{marks}  ({self.verdict})"


def _dependent_reads(model: BuiltModel) -> tuple[set[str], set[str]]:
    """(read paths some gradient-trained parameter reaches over the steps, trained parameter
    names). A mechanism's outputs are reached when its phase sees a trained parameter or reads a
    reached path; an aggregate when it reads one; institutions and inputs never are.
    Coarse in one direction only: every output of a reached phase counts as reached."""
    onto = model.ontology
    trained = set(model.split(model.init_params())[0])

    def written(mech: str) -> set[str]:
        out: set[str] = set()
        for name, f in onto.of_type(Flow).items():
            if f.mechanism == mech:
                out |= {f"{leg.holder}.{leg.quantity}" for leg in model.templates[name].legs}
        m = onto.entries[mech]
        out |= set(getattr(m, "sets", ()))
        for rname, r in onto.of_type(Relation).items():
            if r.mechanism == mech and r.weights == "state":
                out.add(f"rel.{rname}")
        for aname, a in onto.of_type(AgentType).items():
            if a.turnover_mechanism == mech:
                out.add(f"{aname}.{ALIVE}")
        return out

    dependent: set[str] = set()
    while True:
        before = len(dependent)
        for mech, closures, _ in model.steps:
            sees = {
                n
                for n, sp in model.params.items()
                if (sp.mechanism == mech or sp.temperature) and n in trained
            }
            if sees or any(r in dependent for c in closures for r in c.reads):
                dependent |= written(mech)
        for agg in model.aggregates:
            if any(r in dependent for r in agg.reads):
                dependent.add(f"agg.{agg.name}")
        for obs in model.observations:
            # a lag reads the observation it names, as carried from the step before
            reads = [f"obs.{r[4:]}" if r.startswith("lag.") else r for r in obs.reads]
            if any(r in dependent for r in reads):
                dependent.add(f"obs.{obs.name}")
        if len(dependent) == before:
            return dependent, trained


def _scan_phase(
    model: BuiltModel, phase: Any, reach: tuple[set[str], set[str]] | None = None
) -> tuple[set[str], set[str], set[str]]:
    """(named calls met, unnamed regime switches and raw kinks reached from the phase's float
    inputs). With ``reach`` (dependent reads, trained parameters), only those are reached."""
    abstract = {p: model.read_shapes[p] for p in phase.reads}
    visible = {
        n: _spec(jnp.shape(jnp.asarray(s.init)), jnp.int32 if s.discrete else jnp.float64)
        for n, s in model.params.items()
        if s.mechanism == phase.mechanism or s.temperature
    }
    key = jax.eval_shape(lambda: jax.random.key(0))
    t = _spec((), jnp.int32)

    def run(reads: dict[str, Any], pvals: dict[str, Any], k: Any, step: Any) -> dict[str, Any]:
        view = make_view(phase.label, reads, k, step, model.layout)
        return dict(phase.fn(view, _Namespace("p", pvals, phase.label)))

    closed = jax.make_jaxpr(run)(abstract, visible, key, t)
    n_float = len(jax.tree.leaves((abstract, visible)))
    if reach is None:
        on = [True] * n_float
    else:
        dependent, trained = reach
        on = [p in dependent for p in sorted(abstract) for _ in jax.tree.leaves(abstract[p])]
        on += [n in trained for n in sorted(visible) for _ in jax.tree.leaves(visible[n])]
    floats = []
    for i, v in enumerate(closed.jaxpr.invars):
        dtype = getattr(v.aval, "dtype", None)
        floats.append(
            i < n_float
            and on[i]
            and dtype is not None
            and bool(jnp.issubdtype(dtype, jnp.floating))
        )
    named: set[str] = set()
    found: dict[str, set[str]] = {"switch": set(), "kink": set()}
    _analyse(closed.jaxpr, floats, [True] * len(closed.jaxpr.outvars), named, found)
    return named, found["switch"], found["kink"]


def _named_call(eqn: Any) -> str | None:
    name = str(eqn.params.get("name", ""))
    if eqn.primitive.name in ("jit", "pjit") and name.startswith(_NAMED_PREFIXES):
        return name
    return None


def _ends_path(eqn: Any) -> bool:
    """A kept discrete site or a named cut: the gradient path ends here. A smooth stand-in or a
    guard is opaque to the scan (its inside is not searched) but stays on the path."""
    name = _named_call(eqn)
    return name is not None and name.startswith(("mads_discrete__", "mads_cut__"))


def _analyse(
    jaxpr: Any,
    reached_in: list[bool],
    live_out: list[bool],
    named: set[str],
    found: dict[str, set[str]],
    env: dict[int, Key] | None = None,
    sites: list[tuple[str, str, str]] | None = None,
    outer_site: str = "",
) -> None:
    """Record named calls met, and discrete primitives that are both reached from the float
    inputs and live towards the outputs, where a kept discrete site or a named cut ends both
    the forward and the backward path. A discrete operation whose result feeds only a
    ``keep`` site is therefore not flagged, while one on either side of a smooth stand-in is.

    ``env`` carries the keys of a nested program's inputs from the program that calls it, so a
    select inside ``jnp.where``'s own program is matched with the comparison outside it. Values
    are matched by identity (through broadcasts, reshapes and float casts), so a clamp whose bound
    is computed twice, as two separate equations, counts as a switch."""
    keys = _propagate(jaxpr, dict(env or {}))

    def key(v: Any) -> Key:
        if isinstance(v, Literal):
            return _literal_key(v)
        return keys.get(id(v), ("v", id(v)))

    reached = {id(v) for v, r in zip(jaxpr.invars, reached_in, strict=True) if r}
    for eqn in jaxpr.eqns:
        if not any(not isinstance(v, Literal) and id(v) in reached for v in eqn.invars):
            continue
        name = _named_call(eqn)
        if name is not None:
            named.add(name)
        if not _ends_path(eqn):
            reached.update(id(v) for v in eqn.outvars)
    live = {
        id(v)
        for v, lv in zip(jaxpr.outvars, live_out, strict=True)
        if lv and not isinstance(v, Literal)
    }
    for eqn in reversed(jaxpr.eqns):
        if _ends_path(eqn) or not any(id(v) in live for v in eqn.outvars):
            continue
        live.update(id(v) for v in eqn.invars if not isinstance(v, Literal))
    for eqn in jaxpr.eqns:
        ins = [not isinstance(v, Literal) and id(v) in reached for v in eqn.invars]
        outs = [id(v) in live for v in eqn.outvars]
        if not any(ins) or not any(outs) or _named_call(eqn) is not None:
            continue
        kind = _discrete_kind(eqn, ins, key)
        site = (_where(eqn) or outer_site) if sites is not None else ""
        if kind is not None:
            found[kind[0]].add(kind[1])
            if sites is not None:
                sites.append((kind[0], kind[1], site))
        for sub in _subprograms(eqn):
            exact_map = len(sub.invars) == len(eqn.invars) and len(sub.outvars) == len(eqn.outvars)
            sub_in = ins if exact_map else [True] * len(sub.invars)
            if exact_map and eqn.primitive.name == "scan":
                sub_in = _carry_fixed_point(eqn, sub, ins)
            sub_out = outs if exact_map else [True] * len(sub.outvars)
            sub_env = (
                {id(sv): key(v) for sv, v in zip(sub.invars, eqn.invars, strict=True)}
                if exact_map
                else None
            )
            _analyse(sub, sub_in, sub_out, named, found, sub_env, sites, site)


def _blocks(eqn: Any) -> str | None:
    """A kept discrete site or a named cut, as a blocker for ``forward``."""
    return "end" if _ends_path(eqn) else None


def _carry_fixed_point(eqn: Any, body: Any, ins: list[bool]) -> list[bool]:
    """The inputs of a scan's body that the differentiated inputs reach over its iterations: a
    carry is reached once any iteration's carry out is, so a parameter added to the carry in the
    first iteration reaches a switch on it in the second."""
    counts = _scan_counts(eqn.params)
    if counts is None:  # an unknown layout: every input counts as reached
        return [True] * len(body.invars)
    nc, ncar = counts
    reached = list(ins)
    while True:
        outs, _ = forward(body, reached, _blocks)
        new = list(reached)
        for j in range(ncar):
            new[nc + j] = new[nc + j] or outs[j]
        if new == reached:
            return reached
        reached = new


def _where(eqn: Any) -> str:
    """The user source line an equation came from, as JAX records it, or "" if unknown."""
    try:
        from jax._src import source_info_util

        frame = source_info_util.user_frame(eqn.source_info.traceback)
    except Exception:  # an internal JAX interface: a site is a convenience, never required
        return ""
    return "" if frame is None else f"{frame.file_name}:{frame.start_line} ({frame.function_name})"


@dataclass
class Scan:
    """The C0 scan of one function: what the audit would find on its differentiated path."""

    named: list[str]  # named stand-ins, kept sites, cuts and guards met
    switches: list[tuple[str, str]]  # (regime switch, source line), unnamed
    kinks: list[tuple[str, str]]  # (raw kink, source line)


def scan_function(fn: Any, *args: Any, differentiated: Sequence[bool] | None = None) -> Scan:
    """Run the audit's C0 scan over ``fn(*args)``, with every output live.

    The floating leaves of the arguments flagged in ``differentiated`` (all of them if it is
    omitted) are the differentiated inputs, normally the trained parameters, and the scan
    follows them through loop carries. A switch they do not reach is not listed.

    Use when: a function outside a built model must be read the way the audit reads a phase,
    such as a step of an existing simulator before it is ported.
    """
    flags = [True] * len(args) if differentiated is None else list(differentiated)
    if len(flags) != len(args):
        raise ValueError(f"differentiated has {len(flags)} flags for {len(args)} arguments")
    per_leaf = [f for a, f in zip(args, flags, strict=True) for _ in jax.tree.leaves(a)]
    closed = jax.make_jaxpr(fn)(*args)
    dtypes = [getattr(v.aval, "dtype", None) for v in closed.jaxpr.invars]
    floats = [
        d is not None and bool(jnp.issubdtype(d, jnp.floating)) and on
        for d, on in zip(dtypes, per_leaf, strict=True)
    ]
    named: set[str] = set()
    found: dict[str, set[str]] = {"switch": set(), "kink": set()}
    sites: list[tuple[str, str, str]] = []
    _analyse(closed.jaxpr, floats, [True] * len(closed.jaxpr.outvars), named, found, None, sites)
    return Scan(
        sorted(named),
        sorted({(label, where) for kind, label, where in sites if kind == "switch"}),
        sorted({(label, where) for kind, label, where in sites if kind == "kink"}),
    )


def _subprograms(eqn: Any) -> list[Any]:
    subs = []
    for value in eqn.params.values():
        for v in value if isinstance(value, list | tuple) else [value]:
            if hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                subs.append(v.jaxpr)
            elif hasattr(v, "eqns") and hasattr(v, "invars"):
                subs.append(v)
    return subs


def _tier1_smoothed_sites(model: BuiltModel) -> list[str]:
    """Smooth stand-in sites reached from Tier-1 institution reads or institution parameters."""
    tier1_params = {n for n, sp in model.params.items() if sp.institution is not None}
    tier1_reads = {p for p in model.read_shapes if p.startswith("institution.")}
    if not tier1_params and not tier1_reads:
        return []
    sites: set[str] = set()
    reach = (tier1_reads, tier1_params)
    for _, closures, choice in model.steps:
        for phase in closures:
            if choice not in ("search", phase.closure):
                continue
            named, _, _ = _scan_phase(model, phase, reach)
            for nm in named:
                if nm.startswith("mads_smooth_"):
                    sites.add(f"{phase.label}: {nm}")
    return sorted(sites)


def audit(model: BuiltModel, trajectory: Any = None) -> Audit:
    """The model's Table 2 row, its verdict, and every named departure from the class.

    With a ``trajectory`` from a run of the model, the linked regularities are validated on it
    and the C4 reason gives the gaps. Without one, the C4 reason says the mark rests on the
    declaration only and no comparison was run."""
    onto = model.ontology
    named: set[str] = set()
    unnamed: list[str] = []
    independent: list[str] = []
    kinks: list[str] = []
    reach = _dependent_reads(model)
    for _, closures, choice in model.steps:
        for phase in closures:
            if choice not in ("search", phase.closure):
                continue
            n, every, k = _scan_phase(model, phase)
            _, d, _ = _scan_phase(model, phase, reach)
            named |= n
            unnamed.extend(f"{phase.label}: {p}" for p in sorted(d))
            independent.extend(f"{phase.label}: {p}" for p in sorted(every - d))
            kinks.extend(f"{phase.label}: {p}" for p in sorted(k))
    stand_ins = sorted(x for x in named if x.startswith("mads_smooth_"))
    discrete_sites = sorted(x for x in named if x.startswith("mads_discrete__"))
    cuts = sorted(x for x in named if x.startswith("mads_cut__"))
    guards = sorted(x for x in named if x.startswith("mads_guard__"))

    if unnamed:
        c0 = (ABSENT, f"unnamed regime switches reach the gradient: {unnamed}")
    elif discrete_sites:
        c0 = (PARTIAL, f"decisions kept discrete on purpose: {discrete_sites}")
    elif not stand_ins:
        c0 = (PARTIAL, "differentiable, with no discrete decision to smooth")
    else:
        c0 = (SATISFIED, f"{len(stand_ins)} named stand-in site(s), no unnamed discrete operation")

    agent_types = list(model.layout.capacities.keys() - model.layout.relations.keys())
    c1 = (
        (SATISFIED, f"agent types {sorted(agent_types)}")
        if len(agent_types) > 1
        else (ABSENT, f"one agent type {agent_types}")
    )
    # A pooled relation is all-to-all, a mean field with no structure, so it does not count
    # toward C2; it is listed as a mean-field market instead.
    rels = sorted(model.layout.relations)
    markets = sorted(model.layout.pooled)
    pooled_note = f"; mean-field markets, not counted: {markets}" if markets else ""
    c2 = (
        (SATISFIED, f"relation kinds {rels}{pooled_note}")
        if len(rels) > 1
        else (ABSENT, f"relation kinds {rels}{pooled_note}")
    )

    read_stats = {
        p
        for _, closures, _ in model.steps
        for c in closures
        for p in c.reads
        if p.startswith(("agg.", "obs."))
    }
    published = {
        f"obs.{r.name}"
        for r in model.observations
        if getattr(onto.entries.get(r.name), "published", False)
    }
    all_stats = {f"agg.{a.name}" for a in model.aggregates} | published
    open_loops = sorted(all_stats - read_stats)
    c3 = (
        (SATISFIED, f"phases read published observations and aggregates {sorted(read_stats)}")
        if read_stats
        else (ABSENT, "no phase reads a published observation or an aggregate")
    )

    invariants = sorted(onto.of_type(Invariant))
    has_conserved_stocks = bool(onto.of_type(ConservedGroup)) or any(
        isinstance(q, Quantity) and q.kind == "stock" and not q.unconserved
        for q in onto.quantities.values()
    )
    if invariants and has_conserved_stocks:
        tier0_prefix = (
            f"tier-0 invariants {invariants} and conserved stocks enforced by construction"
        )
    elif invariants:
        tier0_prefix = f"tier-0 invariants {invariants} enforced by construction"
    elif has_conserved_stocks:
        tier0_prefix = "conserved stock changes booked by construction"
    else:
        tier0_prefix = "tier-0 structure declared (no conserved stocks)"

    targets = sorted(linked_regularities(model))
    unlinked = sorted(
        n for n, g in onto.of_type(Regularity).items() if g.role == "held_out" and n not in targets
    )
    soft_penalties = sorted(
        n for n, g in onto.of_type(Regularity).items() if g.role == "soft_penalty"
    )
    validation = validate(model, trajectory) if trajectory is not None and targets else []
    if not targets:
        c4 = (
            PARTIAL,
            f"{tier0_prefix}, but no regularity names an observation the "
            "model implements, so none serves as a validation target",
        )
    elif trajectory is None:
        c4 = (
            SATISFIED,
            f"{tier0_prefix}, validation targets {targets}; the mark rests "
            "on the declaration, and no comparison was run (pass a trajectory to run it)",
        )
    else:
        gaps = {r.regularity: round(r.gap, 6) for r in validation}
        c4 = (
            SATISFIED,
            f"{tier0_prefix}, validation targets {targets}, validated on "
            f"the run given with gaps to their references {gaps}",
        )

    trained_temps = sorted(
        n for n, s in model.params.items() if s.temperature and s.train != "held"
    )
    c5 = (
        (PARTIAL, f"temperatures train: {trained_temps}")
        if trained_temps
        else (SATISFIED, "only tier-3 parameters train")
    )

    row = {"C0": c0, "C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5}
    marks = [m for m, _ in row.values()]
    verdict = (
        "MADS"
        if all(m == SATISFIED for m in marks)
        else ("partial instance" if ABSENT not in marks else "not a MADS")
    )
    unconserved = sorted(
        p for p, q in onto.quantities.items() if isinstance(q, Quantity) and q.unconserved
    )
    boundary = sorted(n for n, f in onto.of_type(Flow).items() if f.kind == "boundary")
    revaluations = sorted(n for n, f in onto.of_type(Flow).items() if f.kind == "revaluation")
    departures: dict[str, list[Any]] = {
        "stand-ins": stand_ins,
        "temperatures held": sorted(
            n for n, s in model.params.items() if s.temperature and s.train == "held"
        ),
        "temperatures trained": trained_temps,
        "gradient cuts": cuts,
        "guards": guards,
        "discrete sites": discrete_sites,
        "unnamed discrete operations": unnamed,
        "raw kinks": kinks,
        "discrete, parameter-independent": independent,
        "unconserved stocks": unconserved,
        "mean-field markets": markets,
        "assumed relations": sorted(
            n for n, r in onto.of_type(Relation).items() if r.weights == "assumed"
        ),
        "declared flow departures": sorted(n for n, f in onto.of_type(Flow).items() if f.departure),
        "boundary flows": boundary,
        "revaluations": revaluations,
        "open loops": open_loops,
        "regularities without an observation": unlinked,
        "soft-penalty regularities": soft_penalties,
        "validation": validation,
        "tier-0 invariants": invariants,
        "tier-1 smoothed sites": _tier1_smoothed_sites(model),
        "unused reads": [f"{k}: {v}" for k, v in model.report.unused_reads.items()],
    }
    return Audit(row, verdict, departures, model.hash)


__all__ = [
    "ABSENT",
    "COMPARISONS",
    "DISCRETE_PRIMITIVES",
    "KINKS",
    "PARTIAL",
    "SATISFIED",
    "Audit",
    "Scan",
    "audit",
    "scan_function",
]
