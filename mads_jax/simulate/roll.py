"""The roll: a model stepped forward in time with ``lax.scan``.

Each step runs the mechanisms in declaration order. A mechanism reads the state as
the mechanisms before it left it, its flows are posted through the ledger, and its
signals, relation weights and alive masks are written to the state. At the end of
the step the aggregates are computed (phases read them next step), the
observations are computed and recorded, and the conserved totals are recorded so
that conservation can be checked at every step.

The roll carries, in ``state["obs"]``, the end-of-step value of every observation
that is published (closures read it next step as ``obs.<name>``) or lagged (an
observation reads it next step as ``lag.<name>``). ``with_observations`` gives the
opening's values: computed from the opening state for an observation without lags,
and given by the caller for one with lags, whose value depends on the step before.

``window=k`` cuts the reverse pass at steps k, 2k and so on, never at step 0, so
quantities of the opening state keep their gradient through the first block
(review change 6). ``remat=True`` recomputes each step during the reverse pass
instead of storing it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from mads_jax._errors import BuildError
from mads_jax._precision import require_float64
from mads_jax.core import ACTIVE, ALIVE, DST, SRC, WEIGHT, State
from mads_jax.ledger import journal_keys, post, totals
from mads_jax.model import BuiltModel, Phase, make_view
from mads_jax.model.builder import _Namespace
from mads_jax.ontology import Institution

Array = Any
Inputs = Mapping[str, Mapping[str, Array]]  # {"institutions": {...}, "exogenous": {...}}


@dataclass(frozen=True)
class Trajectory:
    """What a roll records at every step, each with a leading axis of length ``steps``."""

    observations: dict[str, Array]
    aggregates: dict[str, Array]
    totals: dict[str, Array]
    journal: dict[str, Array]
    saved: dict[str, Array]
    stranded: dict[str, Array]  # per agent type with turnover: balances left on departing agents


jax.tree_util.register_dataclass(
    Trajectory,
    data_fields=["observations", "aggregates", "totals", "journal", "saved", "stranded"],
    meta_fields=[],
)


def _section(model: BuiltModel, holder: str) -> str:
    return "relations" if holder in model.layout.relations else "agents"


def _gather(
    model: BuiltModel,
    paths: Sequence[str],
    state: State,
    statics: State,
    inputs: Inputs,
    t: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in paths:
        head, _, tail = path.partition(".")
        if head == "rel":
            out[path] = {
                SRC: statics["relations"][tail][SRC],
                DST: statics["relations"][tail][DST],
                WEIGHT: state["relations"][tail][WEIGHT],
                ACTIVE: state["relations"][tail][ACTIVE],
            }
        elif head == "agg":
            out[path] = state["agg"][tail]
        elif head in ("obs", "lag"):  # the value carried from the end of the previous step
            out[path] = state["obs"][tail]
        elif head == "institution":
            out[path] = inputs["institutions"][tail][t]
        elif head == "input":
            out[path] = inputs["exogenous"][tail][t]
        else:
            section = _section(model, head)
            source = state if tail in state[section][head] else statics
            out[path] = source[section][head][tail]
    return out


def _readouts(model: BuiltModel, which: str, state: State, statics: State) -> dict[str, Array]:
    out: dict[str, Array] = {}
    for r in getattr(model, which):
        reads = _gather(model, r.reads, state, statics, {}, None)
        out[r.name] = r.fn(make_view(r.name, reads, None, None, model.layout))
    return out


def with_aggregates(model: BuiltModel, state: State, statics: State) -> State:
    """The state with its aggregates computed from it, as the first step's phases read them."""
    new = dict(state)
    new["agg"] = _readouts(model, "aggregates", state, statics)
    return new


def with_observations(
    model: BuiltModel, state: State, statics: State, given: Mapping[str, Array] | None = None
) -> State:
    """The state with the opening values of the observations the roll carries.

    An observation without lags is computed from the opening state. One with lags reads the
    step before the opening, which the opening state does not hold, so its opening value comes
    in ``given``. A given value for any other observation is refused, so that the carried values
    cannot disagree with the opening state without notice.
    """
    given = dict(given or {})
    carried, needed = set(model.carry), set(model.opening_inputs)
    problems: list[str] = []
    for name in sorted(given):
        if name not in carried:
            problems.append(
                f"{name} carries no value from step to step (it is neither published nor lagged "
                "by an implemented observation), so it takes no opening value"
            )
        elif name not in needed:
            problems.append(
                f"{name} has no lags, so its opening value is computed from the opening state "
                "and takes no given value"
            )
    missing = sorted(needed - set(given))
    if missing:
        problems.append(
            f"the opening needs the values of {missing}: they read last step's values, which "
            "the opening state does not hold"
        )
    values: dict[str, Array] = {}
    for name in sorted(needed & set(given)):
        value = jnp.asarray(given[name], dtype=jnp.float64)
        want = tuple(model.observation_shapes[name])
        if tuple(value.shape) != want:
            problems.append(f"{name}: the given value has shape {tuple(value.shape)}, not {want}")
        values[name] = value
    if problems:
        raise BuildError("with_observations: " + "; ".join(problems))
    for r in model.observations:
        if r.name in carried and r.name not in needed:
            reads = _gather(model, r.reads, state, statics, {}, None)
            values[r.name] = r.fn(make_view(r.name, reads, None, None, model.layout))
    new = dict(state)
    new["obs"] = {name: values[name] for name in model.carry}
    return new


def _run_closure(
    model: BuiltModel,
    phase: Phase,
    reads: Mapping[str, Any],
    pvals: Mapping[str, Any],
    key: Any,
    t: Any,
) -> dict[str, Array]:
    view = make_view(phase.label, reads, key, t, model.layout)
    return dict(phase.fn(view, _Namespace("p", pvals, phase.label)))


def _apply(
    model: BuiltModel, state: State, statics: State, outs: Mapping[str, Array]
) -> tuple[State, dict[str, Array]]:
    amounts = {k: v for k, v in outs.items() if k in model.templates}
    state, journal = post(model.layout, model.templates, state, statics, amounts)
    sets = {k: v for k, v in outs.items() if k not in model.templates}
    if sets:
        new = {s: dict(state[s]) for s in state}
        for path, value in sets.items():
            holder, _, name = path.partition(".")
            section = _section(model, holder)
            new[section][holder] = dict(new[section][holder])
            new[section][holder][name] = value
        state = new
    return state, journal


def _check_inputs(
    model: BuiltModel, inputs: Inputs, steps: int, dates: Sequence[str] | None
) -> None:
    reads = {p for _, closures, _ in model.steps for c in closures for p in c.reads}
    for path in sorted(p for p in reads if p.startswith(("institution.", "input."))):
        group = "institutions" if path.startswith("institution.") else "exogenous"
        name = path.split(".", 1)[1]
        series = inputs.get(group, {}).get(name)
        if series is None:
            raise BuildError(f"a phase reads {path}, but inputs[{group!r}] has no {name!r}")
        want = tuple(model.read_shapes[path].shape)
        if jnp.shape(series)[0] < steps or tuple(jnp.shape(series)[1:]) != want:
            raise BuildError(
                f"inputs[{group!r}][{name!r}] has shape {jnp.shape(series)}, "
                f"needs ({steps}, *{want})"
            )
        if group == "institutions" and dates is None:
            raise BuildError(
                f"a phase reads {path}: pass dates, one ISO date per step, so the roll can check "
                "the institution's validity window (rule O3)"
            )
        if group == "institutions" and dates is not None:
            inst = model.ontology.entries[name]
            assert isinstance(inst, Institution) and inst.declaration.validity is not None
            v = inst.declaration.validity
            for d in dates[:steps]:
                if d < v.start or (v.end is not None and d > v.end):
                    raise BuildError(
                        f"step dated {d} reads institution {name}, valid only from {v.start} to "
                        f"{v.end or 'open'} (regime {v.regime}): rule O3 refuses an undated fact"
                    )


def simulate(
    model: BuiltModel,
    params: Mapping[str, Array],
    state: State,
    statics: State,
    steps: int,
    key: Array,
    inputs: Inputs | None = None,
    dates: Sequence[str] | None = None,
    save: Sequence[str] = (),
    remat: bool = False,
    window: int = 0,
    allow_float32: bool = False,
    step_offset: int = 0,
) -> tuple[State, Trajectory]:
    """Roll the model ``steps`` steps from ``state``. ``params`` are raw parameter values.

    Step ``i`` of the roll draws its random numbers from ``fold_in(key, step_offset + i)``, so
    a roll of ``k`` steps started from the state after step ``t`` of a longer roll, with
    ``step_offset=t`` and the same key, draws what the longer roll drew. ``inputs`` and
    ``dates`` are read from their start either way.
    """
    require_float64(allow_float32)
    if steps < 1:
        raise BuildError(f"steps {steps} must be at least 1")
    if window < 0:
        raise BuildError(f"window {window} must be 0 or positive")
    inputs = inputs or {}
    _check_inputs(model, inputs, steps, dates)
    if not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(statics)):
        model.layout.validate_indices(statics)
    if dates is not None and len(dates) < steps:
        raise BuildError(f"{len(dates)} dates for {steps} steps")
    values = model.values(params)
    if "agg" not in state:
        state = with_aggregates(model, state, statics)
    if model.carry and "obs" not in state:
        if model.opening_inputs:
            raise BuildError(
                f"observations {sorted(model.opening_inputs)} read last step's values, so the "
                "opening state alone cannot open them: pass their opening values with "
                "with_observations(model, state, statics, given={...})"
            )
        state = with_observations(model, state, statics)
    keys = [key for name, t in model.templates.items() for key in journal_keys(name, t)]

    def body(carry: State, t: Any) -> tuple[State, dict[str, Any]]:
        if window > 0:
            cut = (t > 0) & (t % window == 0)
            carry = jax.tree.map(lambda x: jnp.where(cut, lax.stop_gradient(x), x), carry)
        st = carry
        step_key = jax.random.fold_in(key, t + step_offset)
        journal = {f: jnp.zeros((), jnp.float64) for f in keys}
        stranded = {a: jnp.zeros((), jnp.float64) for a in model.exits}
        for k, (mech, closures, choice) in enumerate(model.steps):
            pvals = {
                n: values[n]
                for n, s in model.params.items()
                if (s.mechanism == mech or s.temperature) and not n.endswith("__closure")
            }
            phase_key = jax.random.fold_in(step_key, k)
            if choice == "search":
                union = sorted({p for c in closures for p in c.reads})
                reads = _gather(model, union, st, statics, inputs, t)
                branches = [
                    (
                        lambda r, c=c, pv=pvals, pk=phase_key: _run_closure(
                            model, c, {p: r[p] for p in c.reads}, pv, pk, t
                        )
                    )
                    for c in closures
                ]
                outs = lax.switch(jnp.asarray(values[f"{mech}__closure"]), branches, reads)
            else:
                phase = next(c for c in closures if c.closure == choice)
                reads = _gather(model, phase.reads, st, statics, inputs, t)
                outs = _run_closure(model, phase, reads, pvals, phase_key, t)
            before = {a: st["agents"][a][ALIVE] for a in model.exits}
            st, posted = _apply(model, st, statics, outs)
            journal.update(posted)
            for a, alive0 in before.items():
                left = alive0 * (1.0 - st["agents"][a][ALIVE])
                for q in model.exits[a]:
                    held = jnp.abs(st["agents"][a][q])
                    stranded[a] = stranded[a] + jnp.sum(
                        held * left.reshape(left.shape + (1,) * (held.ndim - 1))
                    )
        st = dict(st)
        st["agg"] = _readouts(model, "aggregates", st, statics)
        observed = _readouts(model, "observations", st, statics)  # lags read st["obs"], last step's
        if model.carry:
            st["obs"] = {name: observed[name] for name in model.carry}
        record = {
            "observations": observed,
            "aggregates": st["agg"],
            "totals": totals(model.layout, st),
            "journal": journal,
            "saved": _gather(model, list(save), st, statics, inputs, t),
            "stranded": stranded,
        }
        return st, record

    step_fn = jax.checkpoint(body) if remat else body
    final, rec = lax.scan(step_fn, state, jnp.arange(steps, dtype=jnp.int32))
    return final, Trajectory(**rec)


__all__ = ["Trajectory", "simulate", "with_aggregates", "with_observations"]
