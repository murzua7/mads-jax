"""Causal claims of the ontology, checked against the model's derivatives.

A claim says that raising one quantity moves another with a given sign, within the
step or across steps. Each claim is read over a sample of states along a trajectory,
not at one state, and in two modes, because smooth stand-ins give slopes where the
exact model has none (review of v2, answer 6):

- smooth mode: the directional derivative of the effect along the direction that
  raises the cause, by forward-mode differentiation;
- exact mode: a central finite difference of the effect along the same direction,
  with every stand-in exact.

Each end of a claim is an observation, ``sum(path)``, ``mean(path)`` or
``path[slot]``. ``within_step`` reads the effect at the end of the step that starts
from the perturbed state, ``across_step`` at the end of the following step. The
derivative is total, so it includes indirect paths, and the report says so. A
derivative within ``tolerance`` of zero counts as unknown, never as a contradiction,
and each agreement share is over the samples that decided (``nan`` when none did).

The perturbed state's aggregates are recomputed from it, since the phases of the next
step read aggregates of the state they start from. The sampled states are those of
``simulate(model, params, state, statics, steps, key)``, and each perturbed run draws
the random numbers that roll drew over the same steps, so for a stochastic model the
derivative is along the user's own realisation, and the unperturbed and perturbed runs
share it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mads_jax.model import BuiltModel, make_view
from mads_jax.ontology import Claim, Observation
from mads_jax.simulate import simulate, with_observations
from mads_jax.smooth import exact

_AGG_RE = re.compile(r"^(sum|mean)\((\w+)\.(\w+)\)$")
_SLOT_RE = re.compile(r"^(\w+)\.(\w+)\[(\d+)\]$")


@dataclass
class ClaimResult:
    claim: str
    sign: str
    smooth_agree: float  # share of decided smooth-mode samples with the claimed sign
    exact_agree: float  # share of decided exact-mode samples with the claimed sign
    unknown: int  # smooth-mode samples within tolerance of zero
    samples: int
    decided: int  # smooth-mode samples outside tolerance of zero
    exact_unknown: int  # exact-mode samples within tolerance of zero
    note: str = "total derivative: indirect paths included"


def _section(model: BuiltModel, holder: str) -> str:
    """Where a holder's quantities live: an agent type's in ``agents``, a relation's edge
    quantities in ``relations``."""
    return "relations" if holder in model.layout.relations else "agents"


def _read(model: BuiltModel, st: Any, path: str) -> Any:
    holder, q = path.split(".")
    return st[_section(model, holder)][holder][q]


def _end(model: BuiltModel, end: str) -> tuple[str, str, Any]:
    """(holder, quantity, function of the state) for one end of a claim."""
    m = _AGG_RE.match(end)
    if m:
        agg, holder, q = m.groups()
        reduce = jnp.sum if agg == "sum" else jnp.mean
        return holder, q, lambda st: reduce(_read(model, st, f"{holder}.{q}"))
    m = _SLOT_RE.match(end)
    if m:
        holder, q, slot = m.groups()
        return holder, q, lambda st: _read(model, st, f"{holder}.{q}")[int(slot)]
    obs = model.ontology.entries.get(end)
    if isinstance(obs, Observation):
        readout = next(r for r in model.observations if r.name == end)
        holder, q = obs.reads[0].split(".")

        def value(st: Any) -> Any:
            # a lag reads the value the roll carries from the step before
            reads = {
                p: st["obs"][p[4:]] if p.startswith("lag.") else _read(model, st, p)
                for p in readout.reads
            }
            return readout.fn(make_view(end, reads, None, None, model.layout))

        return holder, q, value
    raise ValueError(f"claim end {end!r} is not an observation, sum(...), mean(...) or path[slot]")


def check_claims(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    steps: int,
    key: Any,
    sample_every: int = 1,
    inputs: Any = None,
    dates: Sequence[str] | None = None,
    h: float = 1e-6,
    tolerance: float = 1e-10,
) -> list[ClaimResult]:
    """Every claim of the model's ontology, read at sampled states along a trajectory."""
    claims = model.ontology.of_type(Claim)
    if not claims:
        return []
    states = [state]
    for t in range(steps):
        states.append(_replay(model, params, states[-1], statics, t, 1, key, inputs, dates))
    results = []
    for name, c in claims.items():
        c_holder, c_q, cause = _end(model, c.cause)
        _, _, effect = _end(model, c.effect)
        k = 1 if c.lag == "within_step" else 2
        agree_s = agree_e = unknown = unknown_e = n = 0
        for t in range(0, steps - k + 1, sample_every):
            st = states[t]
            direction = jax.grad(
                lambda x, st=st, f=cause, h=c_holder, q=c_q: f(_with(model, st, h, q, x))
            )(_read(model, st, f"{c_holder}.{c_q}"))
            direction = direction / jnp.maximum(jnp.linalg.norm(direction), 1e-300)

            def outcome(
                eps: Any,
                st: Any = st,
                t: int = t,
                d: Any = direction,
                h_: str = c_holder,
                q_: str = c_q,
                k: int = k,
                effect: Any = effect,
            ) -> Any:
                moved = _with(model, st, h_, q_, _read(model, st, f"{h_}.{q_}") + eps * d)
                return effect(_replay(model, params, moved, statics, t, k, key, inputs, dates))

            _, slope = jax.jvp(outcome, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
            with exact():
                fd = (outcome(jnp.asarray(h)) - outcome(jnp.asarray(-h))) / (2 * h)
            want = 1.0 if c.sign == "+" else -1.0
            n += 1
            if abs(float(slope)) <= tolerance:
                unknown += 1
            else:
                agree_s += float(slope) * want > 0
            if abs(float(fd)) <= tolerance:
                unknown_e += 1
            else:
                agree_e += float(fd) * want > 0
        decided, decided_e = n - unknown, n - unknown_e
        results.append(
            ClaimResult(
                name,
                c.sign,
                agree_s / decided if decided else float("nan"),
                agree_e / decided_e if decided_e else float("nan"),
                unknown,
                n,
                decided,
                unknown_e,
            )
        )
    return results


def _replay(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    t: int,
    k: int,
    key: Any,
    inputs: Any,
    dates: Sequence[str] | None,
) -> Any:
    """``k`` steps from ``state`` taken as the state after step ``t``: step ``t + j`` draws
    what step ``t + j`` of ``simulate(..., key)`` draws and reads the trajectory's inputs and
    dates, and the aggregates are recomputed from ``state`` rather than carried in it."""
    end = {name: v for name, v in state.items() if name not in ("agg", "obs")}
    if "obs" in state:  # recomputed from the perturbed state where it can be, kept where lagged
        end = with_observations(
            model, end, statics, given={n: state["obs"][n] for n in model.opening_inputs}
        )
    for j in range(k):
        end, _ = simulate(
            model,
            params,
            end,
            statics,
            1,
            key,
            inputs=_shift(inputs, t + j),
            dates=None if dates is None else dates[t + j :],
            step_offset=t + j,
        )
    return end


def _with(model: BuiltModel, st: Any, holder: str, q: str, value: Any) -> Any:
    section = _section(model, holder)
    new = dict(st)
    new[section] = dict(st[section])
    new[section][holder] = dict(st[section][holder])
    new[section][holder][q] = value
    return new


def _shift(inputs: Any, t: int) -> Any:
    if inputs is None:
        return None
    return {g: {n: v[t:] for n, v in series.items()} for g, series in inputs.items()}


__all__ = ["ClaimResult", "check_claims"]
