"""The model builder: phase code attached to an ontology, checked at build time (design 4.3, 5).

A modeller writes each mechanism's closure as a small function of a read view ``q``
and a parameter view ``p``:

    @m.implements("transmission", closure="threshold",
                  reads=("people.s", "people.i", "rel.household", "institution.lockdown"))
    def infection(q, p):
        contact = q.rel.household.push(q.people.i)
        risk = mads.smooth.step("infection_threshold", contact * p.beta, 0.5, p.tau)
        return {"infection": risk * q.people.s}

Reads name what the function may see: a quantity (``people.s``), an alive mask
(``people.alive``), a relation's edges (``rel.household``), a published observation
from the previous step (``obs.prevalence``), an aggregate from the previous step
(``agg.prevalence``), an institution's value this step (``institution.lockdown``) or
an exogenous input (``input.policy_rate``). Anything else is refused when the
function touches it. The returned dictionary may hold the amounts of the flows the
ontology assigns to the mechanism (for a flow along a pooled relation, its two
margins as ``Margins(paid=..., received=...)``), the signals the mechanism sets, the
weights and active mask of the relations it moves, and the alive mask of the agent
types whose turnover it runs. Nothing else.

An observation's map reads its declared quantities and, as ``lag.<name>``, the
previous step's value of each observation it lags. Observations and aggregates are
computed at the end of the step, after the last mechanism, so a closure's read of
either is always of the previous step. The build report lists every such read with
its reader's and writer's step positions.

A signal is written by the mechanism that sets it, at that mechanism's place in the
step. A closure after the writer reads this step's value. A closure before it, or the
writer itself, reads last step's value, and must say so in ``previous_step``. The
build lists every closure read of a signal with its timing and refuses an undeclared
previous-step read, or a declared one that is in fact of the same step.

``build`` traces every function once with abstract arrays and reads its jaxpr. It
refuses captured or literal arrays, host callbacks, outputs the mechanism does not
own, and outputs of the wrong shape, and it warns about declared reads that reach
no output.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp

from mads_jax._errors import BuildError
from mads_jax.core import ACTIVE, ALIVE, DST, SRC, WEIGHT, Layout, State
from mads_jax.ledger import Margins, Template, compile_templates
from mads_jax.model.jaxpr import REFUSED_PRIMITIVES, all_consts, primitives, used_inputs
from mads_jax.model.params import ParamSpec
from mads_jax.ontology import (
    AgentType,
    ConservedGroup,
    ExogenousInput,
    Flow,
    Institution,
    Mechanism,
    Observation,
    Ontology,
    Relation,
)
from mads_jax.ontology import io as oio
from mads_jax.relations import Edges

Array = Any
PhaseFn = Callable[[Any, Any], Mapping[str, Array]]
SPECIAL = ("agg", "institution", "input", "rel")


def _spec(shape: tuple[int, ...], dtype: Any) -> Any:
    """An abstract array, for tracing without values."""
    return jax.ShapeDtypeStruct(shape, dtype)  # type: ignore[no-untyped-call]


# ------------------------------------------------------------------------------------ views
class _Namespace:
    """Attribute access to a fixed set of arrays. Any other name is a refused read."""

    def __init__(self, label: str, values: Mapping[str, Any], owner: str) -> None:
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "_values", dict(values))
        object.__setattr__(self, "_owner", owner)

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        label = object.__getattribute__(self, "_label")
        owner = object.__getattribute__(self, "_owner")
        raise BuildError(f"{owner} reads {label}.{name}, which it did not declare")


class ReadView:
    """What a phase sees: its declared reads, its random key and the step index."""

    def __init__(self, owner: str, reads: Mapping[str, Any], key: Any, t: Any) -> None:
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_reads", dict(reads))
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "t", t)

    def __getattr__(self, name: str) -> Any:
        reads = object.__getattribute__(self, "_reads")
        owner = object.__getattribute__(self, "_owner")
        prefix = name + "."
        values = {k[len(prefix) :]: v for k, v in reads.items() if k.startswith(prefix)}
        if not values:
            raise BuildError(f"{owner} reads {name}.*, but declared no read under {name!r}")
        return _Namespace(name, values, owner)


# ------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class Phase:
    """One closure of one mechanism, as the step runs it."""

    mechanism: str
    closure: str
    reads: tuple[str, ...]
    fn: PhaseFn
    #: signals among the reads that the closure knowingly reads at last step's value
    previous_step: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.mechanism}/{self.closure}"


@dataclass(frozen=True)
class Readout:
    """An aggregate (carried to the next step) or an observation (saved each step)."""

    name: str
    reads: tuple[str, ...]
    fn: Callable[[Any], Array]


@dataclass(frozen=True)
class StatisticRead:
    """A closure's read of a statistic: a published observation or an aggregate.

    Statistics are written at the end of the step, after the last mechanism, so the writer's
    position is the number of mechanisms and every read is of the previous step's value."""

    reader: str  # mechanism/closure
    position: int  # the reader's mechanism's place in the step, from 0
    statistic: str  # obs.<name> or agg.<name>
    writer_position: int  # where the statistic is written: after every mechanism

    def __str__(self) -> str:
        when = "previous step" if self.position < self.writer_position else "same step"
        return (
            f"{self.reader} (position {self.position}) reads {self.statistic}, written at the end "
            f"of the step (position {self.writer_position}): the {when}'s value"
        )


@dataclass(frozen=True)
class SignalRead:
    """A closure's read of a signal, with the positions of the mechanisms that write it.

    The read is of the same step when some writer runs earlier in the step, and of the previous
    step otherwise: when every writer runs later, or the reader is the writer."""

    reader: str  # mechanism/closure
    position: int  # the reader's mechanism's place in the step, from 0
    signal: str  # holder.name
    writers: tuple[str, ...]  # the mechanisms that set it
    writer_positions: tuple[int, ...]
    timing: str  # "same step" or "previous step"
    declared: bool  # whether the closure names it in previous_step

    def __str__(self) -> str:
        by = ", ".join(
            f"{w} (position {p})" for w, p in zip(self.writers, self.writer_positions, strict=True)
        )
        value = "this step's value" if self.timing == "same step" else "last step's value"
        note = ", declared" if self.declared else ""
        return (
            f"{self.reader} (position {self.position}) reads {self.signal}, written by {by}: "
            f"{value}{note}"
        )


@dataclass
class BuildReport:
    """What the build found that is not an error."""

    warnings: list[str] = field(default_factory=list)
    unused_reads: dict[str, list[str]] = field(default_factory=dict)
    #: every closure read of a published observation or an aggregate, in step order
    statistic_reads: list[StatisticRead] = field(default_factory=list)
    #: every closure read of a signal, with its timing, in step order
    signal_reads: list[SignalRead] = field(default_factory=list)


# ------------------------------------------------------------------------------------ builder
class Model:
    """Collects phase code, parameters, aggregates and observations for one ontology."""

    def __init__(self, onto: Ontology, train_temperatures: bool = False) -> None:
        onto.check()
        self.ontology = onto
        #: training a smooth stand-in's temperature is a departure from C5, allowed only here
        self.train_temperatures = train_temperatures
        self.layout = Layout.from_ontology(onto)
        self.templates = compile_templates(onto, self.layout)
        self.params: dict[str, ParamSpec] = {}
        self._impls: list[Phase] = []
        self._aggregates: dict[str, Readout] = {}
        self._observations: dict[str, Readout] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}

    # ---------------------------------------------------------------------------- declaring
    def param(
        self,
        name: str,
        init: Any,
        domain: str = "real",
        lo: float | None = None,
        hi: float | None = None,
        options: int | None = None,
        mechanism: str | None = None,
        institution: str | None = None,
        temperature: bool = False,
        train: str | None = None,
    ) -> ParamSpec:
        """Declare a parameter. Its tier, and so whether it may train, follows its owner."""
        if name in self.params:
            raise BuildError(f"parameter {name} is declared twice")
        if mechanism is not None and not isinstance(
            self.ontology.entries.get(mechanism), Mechanism
        ):
            raise BuildError(f"parameter {name}: mechanism {mechanism!r} is not in the ontology")
        if institution is not None and not isinstance(
            self.ontology.entries.get(institution), Institution
        ):
            raise BuildError(
                f"parameter {name}: institution {institution!r} is not in the ontology"
            )
        discrete = domain in ("integer", "categorical")
        if train is None:
            train = "held" if (temperature or institution is not None or discrete) else "gradient"
        spec = ParamSpec(
            name, init, domain, lo, hi, options, mechanism, institution, temperature, train
        )
        spec.check()
        if temperature and train != "held" and not self.train_temperatures:
            raise BuildError(
                f"parameter {name}: training a temperature changes the approximation, not the "
                "model, so it needs Model(..., train_temperatures=True), which the audit reports"
            )
        if institution is not None and train != "held":
            raise BuildError(f"parameter {name}: an institution's parameter is tier 1 and is held")
        if mechanism is not None:
            m = self.ontology.entries[mechanism]
            assert isinstance(m, Mechanism)
            if m.declaration.tier != 3 and train != "held":
                raise BuildError(
                    f"parameter {name}: mechanism {mechanism} is tier {m.declaration.tier}, and "
                    "confined learning trains only tier-3 parameters"
                )
        self.params[name] = spec
        return spec

    def implements(
        self,
        mechanism: str,
        closure: str | None = None,
        reads: Iterable[str] = (),
        previous_step: Iterable[str] = (),
    ) -> Callable[[PhaseFn], PhaseFn]:
        """Attach a function as one closure of a mechanism. ``previous_step`` names the signals
        among ``reads`` that the closure reads at last step's value: those its own mechanism
        writes, and those a mechanism later in the step writes."""
        m = self.ontology.entries.get(mechanism)
        if not isinstance(m, Mechanism):
            raise BuildError(f"{mechanism!r} is not a mechanism of the ontology")
        chosen = m.closures[0] if closure is None else closure
        if chosen not in m.closures:
            raise BuildError(f"{mechanism} has no closure {chosen!r}, only {list(m.closures)}")
        if any(p.mechanism == mechanism and p.closure == chosen for p in self._impls):
            raise BuildError(f"{mechanism}/{chosen} is implemented twice")
        reads, previous = tuple(reads), tuple(previous_step)
        for path in previous:
            if path not in reads:
                raise BuildError(
                    f"{mechanism}/{chosen} declares previous_step {path!r}, which is not among "
                    "its reads"
                )

        def register(fn: PhaseFn) -> PhaseFn:
            self._impls.append(Phase(mechanism, chosen, reads, fn, previous))
            return fn

        return register

    def aggregate(self, name: str, fn: Callable[[Any], Array], reads: Iterable[str]) -> None:
        """Declare a quantity computed at the end of each step and read by phases next step."""
        if name in self._aggregates:
            raise BuildError(f"aggregate {name} is declared twice")
        self._aggregates[name] = Readout(name, tuple(reads), fn)

    def observe(self, name: str, fn: Callable[[Any], Array]) -> None:
        """Implement an observation map of the ontology, reading its declared reads."""
        o = self.ontology.entries.get(name)
        if not isinstance(o, Observation):
            raise BuildError(f"{name!r} is not an observation of the ontology")
        lags = tuple(f"lag.{lag}" for lag in o.lags)
        self._observations[name] = Readout(name, (*o.reads, *lags), fn)

    def shape(self, path: str, shape: tuple[int, ...]) -> None:
        """The per-step shape of an institution or exogenous input (scalar by default)."""
        if not path.startswith(("institution.", "input.")):
            raise BuildError(f"shape() is for institution.* and input.* reads, not {path!r}")
        self._shapes[path] = tuple(shape)

    # ---------------------------------------------------------------------------- building
    def build(self, select: Mapping[str, str] | None = None) -> BuiltModel:
        """Check every declaration against the ontology and the jaxprs, and freeze the model."""
        select = dict(select or {})
        onto = self.ontology
        report = BuildReport()
        errors: list[str] = []

        implemented: dict[str, list[Phase]] = {}
        for p in self._impls:
            implemented.setdefault(p.mechanism, []).append(p)
        for name in onto.of_type(Mechanism):
            if name not in implemented and self._owned(name):
                errors.append(f"mechanism {name} produces outputs but has no implementation")
        for name, o in onto.of_type(Observation).items():
            if o.scored and name not in self._observations:
                errors.append(f"scored observation {name} has no implementation (use observe())")
            elif o.published and name not in self._observations:
                errors.append(f"published observation {name} has no implementation (use observe())")
            if name in self._observations:
                for lag in o.lags:
                    if lag not in self._observations:
                        errors.append(f"{name} lags {lag}, which has no implementation")
        for mech, choice in select.items():
            if mech not in implemented:
                errors.append(f"select names {mech}, which has no implementation")
            elif choice != "search" and choice not in {p.closure for p in implemented[mech]}:
                errors.append(f"select picks {mech}/{choice}, which is not implemented")
        if errors:
            raise BuildError(
                "the model does not conform to its ontology:\n  " + "\n  ".join(errors)
            )

        params = dict(self.params)
        steps: list[tuple[str, list[Phase], str]] = []  # (mechanism, closures, choice)
        seen: set[str] = set()
        for p in self._impls:
            if p.mechanism in seen:
                continue
            seen.add(p.mechanism)
            closures = implemented[p.mechanism]
            choice = select.get(p.mechanism, closures[0].closure)
            if choice == "search":
                pname = f"{p.mechanism}__closure"
                params[pname] = ParamSpec(
                    pname,
                    0,
                    "categorical",
                    options=len(closures),
                    mechanism=p.mechanism,
                    train="search",
                )
            steps.append((p.mechanism, closures, choice))

        shapes = self._read_shapes()
        for readout in self._aggregates.values():
            self._check_reads(readout.name, readout.reads, shapes, allow_dynamic=False)
        agg_shapes: dict[str, Any] = {}
        for readout in self._aggregates.values():
            agg_shapes[f"agg.{readout.name}"] = self._trace_readout(readout, shapes, report)
        shapes.update(agg_shapes)
        observation_shapes = self._trace_observations(shapes, report)
        observations = onto.of_type(Observation)
        for name, aval in observation_shapes.items():
            if observations[name].published:
                shapes[f"obs.{name}"] = aval

        for position, (_, closures, _) in enumerate(steps):
            for phase in closures:
                for path in phase.reads:
                    if path.startswith(("obs.", "agg.")):
                        report.statistic_reads.append(
                            StatisticRead(phase.label, position, path, len(steps))
                        )
        self._schedule_signal_reads(steps, report)
        for mech, closures, _ in steps:
            structure = None
            for phase in closures:
                self._check_reads(phase.label, phase.reads, shapes, allow_dynamic=True)
                out = self._trace_phase(phase, shapes, params, report)
                if structure is None:
                    structure = out
                elif out != structure:
                    raise BuildError(
                        f"closures of {mech} return different outputs ({sorted(structure)} against "
                        f"{sorted(out)}), so they cannot be switched"
                    )

        config = repr(
            (
                oio.content_hash(onto),
                sorted(select.items()),
                [(p.label, p.reads, p.previous_step) for p in self._impls],
                sorted((k, v) for k, v in self._shapes.items()),
                sorted(s.digest() for s in params.values()),
                sorted(self._aggregates),
                sorted(self._observations),
                self.train_temperatures,
            )
        )
        return BuiltModel(
            ontology=onto,
            layout=self.layout,
            templates=self.templates,
            params=params,
            steps=tuple((m, tuple(c), ch) for m, c, ch in steps),
            aggregates=tuple(self._aggregates.values()),
            observations=tuple(self._observations.values()),
            read_shapes=shapes,
            report=report,
            ontology_hash=oio.content_hash(onto),
            config_hash=hashlib.sha256(config.encode()).hexdigest(),
            train_temperatures=self.train_temperatures,
            exits={
                a: self.exit_stocks(a)
                for a, t in onto.of_type(AgentType).items()
                if t.turnover_mechanism
            },
            observation_shapes={n: tuple(v.shape) for n, v in observation_shapes.items()},
            carry=self._carried(),
        )

    # ---------------------------------------------------------------------------- helpers
    def _owned(self, mech: str) -> bool:
        onto = self.ontology
        m = onto.entries[mech]
        assert isinstance(m, Mechanism)
        return bool(
            m.sets
            or any(f.mechanism == mech for f in onto.of_type(Flow).values())
            or any(
                r.mechanism == mech and r.weights == "state"
                for r in onto.of_type(Relation).values()
            )
            or any(a.turnover_mechanism == mech for a in onto.of_type(AgentType).values())
        )

    def allowed_outputs(self, mech: str) -> dict[str, Any]:
        """The outputs a closure of ``mech`` may return, with their shapes. A flow along a
        pooled relation returns its two margins, so its entry is ``Margins(paid shape,
        received shape)``."""
        onto, lay = self.ontology, self.layout
        out: dict[str, Any] = {}
        for name, f in onto.of_type(Flow).items():
            if f.mechanism == mech:
                t = self.templates[name]
                out[name] = (
                    Margins(t.amount_shape, t.received_shape) if t.pooled else t.amount_shape
                )
        m = onto.entries[mech]
        assert isinstance(m, Mechanism)
        for path in m.sets:
            section = (
                "relations"
                if isinstance(onto.entries.get(path.split(".")[0]), Relation)
                else "agents"
            )
            out[path] = lay.field(section, path).shape
        for name, r in onto.of_type(Relation).items():
            if r.mechanism == mech and r.weights == "state":
                out[f"{name}.{WEIGHT}"] = (r.capacity,)
                out[f"{name}.{ACTIVE}"] = (r.capacity,)
        for name, a in onto.of_type(AgentType).items():
            if a.turnover_mechanism == mech:
                out[f"{name}.{ALIVE}"] = (a.capacity,)
        return out

    def _read_shapes(self) -> dict[str, Any]:
        """Abstract arrays for every path a read may name, except aggregates."""
        onto, lay = self.ontology, self.layout
        f64 = jnp.float64
        shapes: dict[str, Any] = {}
        for f in lay.fields:
            if f.kind == "index":
                continue
            shapes[f"{f.holder}.{f.name}"] = _spec(f.shape, f64)
        for name, r in onto.of_type(Relation).items():
            if r.weights == "learned":
                continue
            e = (r.capacity,)
            shapes[f"rel.{name}"] = {
                SRC: _spec(e, jnp.int32),
                DST: _spec(e, jnp.int32),
                WEIGHT: _spec(e, f64),
                ACTIVE: _spec(e, f64),
            }
        for name in onto.of_type(Institution):
            path = f"institution.{name}"
            shapes[path] = _spec(self._shapes.get(path, ()), f64)
        for name in onto.of_type(ExogenousInput):
            path = f"input.{name}"
            shapes[path] = _spec(self._shapes.get(path, ()), f64)
        return shapes

    def _check_reads(
        self, owner: str, reads: tuple[str, ...], shapes: Mapping[str, Any], allow_dynamic: bool
    ) -> None:
        observations = self.ontology.of_type(Observation)
        for path in reads:
            if not allow_dynamic and path.startswith(("institution.", "input.", "agg.", "obs.")):
                raise BuildError(f"{owner} is a readout and may read only the state, not {path}")
            if path.startswith("agg.") and allow_dynamic:
                if path[4:] not in self._aggregates:
                    raise BuildError(f"{owner} reads {path}, which is not a declared aggregate")
                continue
            if path.startswith("obs.") and allow_dynamic:
                name = path[4:]
                if name not in observations:
                    raise BuildError(f"{owner} reads {path}, which is not an observation")
                if not observations[name].published:
                    raise BuildError(
                        f"{owner} reads {path}, but observation {name} is not published, so no "
                        "mechanism may read it (declare it published=True in the ontology)"
                    )
                if name not in self._observations:
                    raise BuildError(f"{owner} reads {path}, which the model does not implement")
                continue
            if path not in shapes:
                if path.startswith("rel.") and path[4:] in self.ontology.of_type(Relation):
                    raise BuildError(
                        f"{owner} reads {path}: learned relation weights arrive in a later stage"
                    )
                raise BuildError(f"{owner} reads {path}, which the ontology does not declare")

    def _abstract_reads(self, reads: tuple[str, ...], shapes: Mapping[str, Any]) -> dict[str, Any]:
        return {path: shapes[path] for path in reads}

    def _trace_readout(
        self, readout: Readout, shapes: Mapping[str, Any], report: BuildReport
    ) -> Any:
        abstract = self._abstract_reads(readout.reads, shapes)

        def run(reads: dict[str, Any]) -> Array:
            return readout.fn(make_view(readout.name, reads, None, None, self.layout))

        closed = jax.make_jaxpr(run)(abstract)
        self._inspect(readout.name, closed, abstract, report)
        return jax.eval_shape(run, abstract)

    def _trace_phase(
        self,
        phase: Phase,
        shapes: Mapping[str, Any],
        params: Mapping[str, ParamSpec],
        report: BuildReport,
    ) -> dict[str, Any]:
        abstract = self._abstract_reads(phase.reads, shapes)
        visible = {
            n: _spec(jnp.shape(jnp.asarray(s.init)), jnp.int32 if s.discrete else jnp.float64)
            for n, s in params.items()
            if s.mechanism == phase.mechanism or s.temperature
        }
        key = jax.eval_shape(lambda: jax.random.key(0))
        t = _spec((), jnp.int32)

        def run(
            reads: dict[str, Any], pvals: dict[str, Any], k: Any, step: Any
        ) -> dict[str, Array]:
            view = make_view(phase.label, reads, k, step, self.layout)
            return dict(phase.fn(view, _Namespace("p", pvals, phase.label)))

        closed = jax.make_jaxpr(run)(abstract, visible, key, t)
        self._inspect(phase.label, closed, abstract, report)
        out_shapes = jax.eval_shape(run, abstract, visible, key, t)
        allowed = self.allowed_outputs(phase.mechanism)
        for name, aval in out_shapes.items():
            if name not in allowed:
                raise BuildError(
                    f"{phase.label} returns {name!r}, which mechanism {phase.mechanism} "
                    "does not own "
                    f"in the ontology. It may return {sorted(allowed)}"
                )
            want = allowed[name]
            if isinstance(want, Margins):
                if not isinstance(aval, Margins):
                    raise BuildError(
                        f"{phase.label} returns {name} as one array, but {name} runs along the "
                        f"pooled relation {self.templates[name].relation}, so it returns "
                        f"Margins(paid={want.paid}, received={want.received})"
                    )
                for side in ("paid", "received"):
                    got = tuple(getattr(aval, side).shape)
                    if got != getattr(want, side):
                        raise BuildError(
                            f"{phase.label} returns {name} with {side} of shape {got}, "
                            f"not {getattr(want, side)}"
                        )
            elif isinstance(aval, Margins):
                raise BuildError(
                    f"{phase.label} returns {name} as Margins, but only a flow along a pooled "
                    "relation has two margins"
                )
            elif tuple(aval.shape) != want:
                raise BuildError(
                    f"{phase.label} returns {name} with shape {tuple(aval.shape)}, not {want}"
                )
        self._check_exits(phase, set(out_shapes))
        return {
            k: (tuple(v.paid.shape), tuple(v.received.shape))
            if isinstance(v, Margins)
            else tuple(v.shape)
            for k, v in out_shapes.items()
        }

    def _schedule_signal_reads(
        self, steps: list[tuple[str, list[Phase], str]], report: BuildReport
    ) -> None:
        """List every closure read of a signal with its timing, and refuse an undeclared
        previous-step read or a declared one that is of the same step."""
        onto = self.ontology
        writers: dict[str, list[tuple[str, int]]] = {}
        for position, (mech, _, _) in enumerate(steps):
            m = onto.entries[mech]
            assert isinstance(m, Mechanism)
            for path in m.sets:
                writers.setdefault(path, []).append((mech, position))
        problems: list[str] = []
        for position, (_, closures, _) in enumerate(steps):
            for phase in closures:
                for path in phase.reads:
                    q = onto.quantities.get(path)
                    if q is None or q.kind != "signal":
                        continue
                    by = writers.get(path, [])
                    same = any(p < position for _, p in by)
                    declared = path in phase.previous_step
                    read = SignalRead(
                        phase.label,
                        position,
                        path,
                        tuple(w for w, _ in by),
                        tuple(p for _, p in by),
                        "same step" if same else "previous step",
                        declared,
                    )
                    report.signal_reads.append(read)
                    names = ", ".join(f"{w} at position {p}" for w, p in by) or "no mechanism"
                    if not same and not declared:
                        problems.append(
                            f"{phase.label} (position {position}) reads {path}, written by "
                            f"{names}, so it reads last step's value: declare it in "
                            "previous_step if that is intended"
                        )
                    if same and declared:
                        problems.append(
                            f"{phase.label} declares {path} in previous_step, but {names} writes "
                            "it earlier in the step, so it reads the same step's value"
                        )
        if problems:
            raise BuildError("signal reads:\n  " + "\n  ".join(problems))

    def _trace_observations(self, shapes: Mapping[str, Any], report: BuildReport) -> dict[str, Any]:
        """Each observation's output shape. A lag reads an observation's own output, so the
        shapes are found by tracing with a guess for every lag, scalar at first, until the
        guesses match what the traces return."""
        guess: dict[str, Any] = {name: _spec((), jnp.float64) for name in self._observations}
        for _ in range(4):
            found: dict[str, Any] = {}
            for readout in self._observations.values():
                lagged = {p: guess[p[4:]] for p in readout.reads if p.startswith("lag.")}
                found[readout.name] = self._trace_readout(
                    readout, {**shapes, **lagged}, report if _ == 0 else BuildReport()
                )
            if all(
                (tuple(found[n].shape), found[n].dtype) == (tuple(guess[n].shape), guess[n].dtype)
                for n in found
            ):
                return found
            guess = {n: _spec(tuple(v.shape), v.dtype) for n, v in found.items()}
        raise BuildError(
            "the shapes of the lagged observations do not settle: an observation's shape must not "
            "depend on the shape of a lag it reads"
        )

    def _carried(self) -> tuple[str, ...]:
        """Observations whose end-of-step value the roll carries: published or lagged."""
        observations = self.ontology.of_type(Observation)
        lagged = {lag for n in self._observations for lag in observations[n].lags}
        return tuple(n for n in self._observations if observations[n].published or n in lagged)

    def exit_stocks(self, agent_type: str) -> tuple[str, ...]:
        """The conserved and financial stocks of an agent type, which leaving agents must settle."""
        grouped = {p for g in self.ontology.of_type(ConservedGroup).values() for p in g.members}
        return tuple(
            q.name
            for path, q in sorted(self.ontology.quantities.items())
            if q.holder == agent_type
            and q.kind == "stock"
            and (q.instrument is not None or path in grouped)
        )

    def _check_exits(self, phase: Phase, outputs: set[str]) -> None:
        """A closure that writes an alive mask must also post flows to every stock leaving agents
        would otherwise strand."""
        for name in outputs:
            holder, _, field_name = name.partition(".")
            if field_name != ALIVE:
                continue
            posted: set[str] = set()
            for flow in outputs & set(self.templates):
                for leg in self.templates[flow].legs:
                    if leg.section == "agents" and leg.holder == holder:
                        posted.add(leg.quantity)
            missing = [q for q in self.exit_stocks(holder) if q not in posted]
            if missing:
                raise BuildError(
                    f"{phase.label} writes {holder}.alive but posts no flow to {holder}.{missing}: "
                    "agents leaving would strand those balances. Return an exit flow for each, a "
                    "transfer to remaining agents or a boundary flow out of the model"
                )

    def _inspect(
        self, owner: str, closed: Any, abstract: Mapping[str, Any], report: BuildReport
    ) -> None:
        if all_consts(closed):
            raise BuildError(
                f"{owner} uses {len(all_consts(closed))} array constant(s) that are not declared "
                "reads: a "
                "captured array or an array literal. Declare the numbers as a const quantity, an "
                "institution, an exogenous input or a parameter, or write them as Python numbers"
            )
        refused = primitives(closed.jaxpr) & REFUSED_PRIMITIVES
        if refused:
            raise BuildError(
                f"{owner} calls back to the host ({', '.join(sorted(refused))}), which is refused"
            )
        # The reads come first among the jaxpr's inputs, flattened in JAX's order (sorted keys).
        leaves, _ = jax.tree_util.tree_flatten_with_path(dict(abstract))
        used = used_inputs(closed.jaxpr)[: len(leaves)]
        reached: dict[str, bool] = {}
        for (path_keys, _), u in zip(leaves, used, strict=True):
            top = str(path_keys[0].key)
            reached[top] = reached.get(top, False) or u
        unused = [p for p in abstract if not reached.get(p, False)]
        if unused:
            report.unused_reads[owner] = unused
            report.warnings.append(f"{owner} declares reads it never uses: {unused}")


def make_view(owner: str, reads: Mapping[str, Any], key: Any, t: Any, layout: Layout) -> ReadView:
    """A read view in which each ``rel.<name>`` read is an Edges object over its edge arrays."""
    flat: dict[str, Any] = {}
    for path, value in reads.items():
        if path.startswith("rel."):
            name = path[4:]
            src_type, dst_type = layout.relations[name]
            flat[path] = Edges(
                name,
                value[SRC],
                value[DST],
                value[WEIGHT],
                value[ACTIVE],
                layout.capacities[src_type],
                layout.capacities[dst_type],
            )
        else:
            flat[path] = value
    return ReadView(owner, flat, key, t)


# ------------------------------------------------------------------------------------ built model
@dataclass(frozen=True)
class BuiltModel:
    """A frozen model: its ontology, layout, templates, parameters and checked phases."""

    ontology: Ontology
    layout: Layout
    templates: Mapping[str, Template]
    params: Mapping[str, ParamSpec]
    steps: tuple[tuple[str, tuple[Phase, ...], str], ...]
    aggregates: tuple[Readout, ...]
    observations: tuple[Readout, ...]
    read_shapes: Mapping[str, Any]
    report: BuildReport
    ontology_hash: str
    config_hash: str
    train_temperatures: bool = False
    exits: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: every implemented observation's output shape
    observation_shapes: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    #: observations whose end-of-step value the roll carries in state["obs"]
    carry: tuple[str, ...] = ()

    @property
    def opening_inputs(self) -> tuple[str, ...]:
        """Carried observations that lag an observation: their opening values depend on the step
        before the opening, so the opening state alone cannot give them."""
        observations = self.ontology.of_type(Observation)
        return tuple(n for n in self.carry if observations[n].lags)

    @property
    def hash(self) -> str:
        """Identifies the ontology and the configuration together."""
        return hashlib.sha256((self.ontology_hash + self.config_hash).encode()).hexdigest()

    def init_params(self) -> dict[str, Array]:
        """Every parameter's raw starting value."""
        return {n: s.raw_init() for n, s in self.params.items()}

    def split(
        self, raw: Mapping[str, Array]
    ) -> tuple[dict[str, Array], dict[str, Array], dict[str, Array]]:
        """(gradient set, searched set, held set) of raw parameters."""
        out: tuple[dict[str, Array], dict[str, Array], dict[str, Array]] = ({}, {}, {})
        index = {"gradient": 0, "search": 1, "held": 2}
        for n, s in self.params.items():
            out[index[s.train]][n] = raw[n]
        return out

    def merge(self, *parts: Mapping[str, Array]) -> dict[str, Array]:
        """Join raw parameter sets back into one."""
        merged: dict[str, Array] = {}
        for p in parts:
            merged.update(p)
        missing = set(self.params) - set(merged)
        if missing:
            raise BuildError(f"parameters missing: {sorted(missing)}")
        return merged

    def values(self, raw: Mapping[str, Array]) -> dict[str, Array]:
        """Every parameter's value from its raw coordinate."""
        return {n: s.value(raw[n]) for n, s in self.params.items()}

    def zeros(self) -> tuple[State, State]:
        return self.layout.zeros()

    def search_options(self) -> tuple[tuple[str, int], ...]:
        """The categorical searched parameters and their numbers of options."""
        return tuple(
            (n, int(s.options))
            for n, s in self.params.items()
            if s.train == "search" and s.domain == "categorical" and s.options
        )

    def search_bounds(self) -> tuple[tuple[str, int, int], ...]:
        """The integer searched parameters and their bounds."""
        return tuple(
            (n, int(s.lo or 0), int(s.hi or 0))
            for n, s in self.params.items()
            if s.train == "search" and s.domain == "integer"
        )


__all__ = [
    "BuildReport",
    "BuiltModel",
    "Model",
    "Phase",
    "ReadView",
    "Readout",
    "SignalRead",
    "StatisticRead",
    "make_view",
]
