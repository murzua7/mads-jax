"""The epidemic model, built against its ontology with the package's tools.

Two closures of transmission are implemented side by side, as rule O5 of the
tiering document asks where theory disagrees: a threshold response to contacts,
and the frequency-dependent form 1 - exp(-beta * contacts). ``select`` picks one,
or "search" lets gradient-free search choose between them during training.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mads_jax.smooth as S
from mads_jax.model import BuiltModel, Model
from mads_jax.ontology import Ontology

READS = ("people.s", "people.i", "rel.household", "rel.work", "institution.stay_at_home")


def build_model(onto: Ontology, select: Mapping[str, str] | None = None) -> BuiltModel:
    m = Model(onto)
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("threshold", 0.5, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.param("tau_infection", 0.1, "positive", temperature=True)

    def contacts(q: Any) -> jax.Array:
        at_work = q.rel.work.push(q.people.i) * (1.0 - q.institution.stay_at_home)
        return q.rel.household.push(q.people.i) + at_work

    @m.implements("transmission", closure="threshold", reads=READS)
    def threshold(q: Any, p: Any) -> dict[str, jax.Array]:
        # A band step is exact outside [threshold - tau, threshold + tau], so a person with no
        # infected contacts is never infected, unlike the logistic step's tail.
        risk = S.step_cubic(
            "infection_threshold", p.beta * contacts(q), p.threshold, p.tau_infection
        )
        return {"infection": risk * q.people.s}

    @m.implements("transmission", closure="frequency_dependent", reads=READS)
    def frequency_dependent(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": (1.0 - jnp.exp(-p.beta * contacts(q))) * q.people.s}

    @m.implements("recovery", reads=("people.i",))
    def recover(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"recovering": p.gamma * q.people.i}

    m.aggregate("prevalence", lambda q: jnp.mean(q.people.i), reads=("people.i",))
    m.aggregate("susceptible_share", lambda q: jnp.mean(q.people.s), reads=("people.s",))
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    m.observe("recovered_share", lambda q: jnp.mean(q.people.r))
    return m.build(select=select)


def opening(
    model: BuiltModel, seed: int = 0, infected: int = 10, work_links: int = 5
) -> tuple[dict, dict]:
    """Households of four, ``work_links`` random workplace contacts each, and ``infected``
    people ill at the start."""
    rng = np.random.default_rng(seed)
    n = model.layout.capacities["people"]
    state, statics = model.zeros()

    def edges(pairs: np.ndarray, capacity: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        src = np.zeros(capacity, dtype=np.int32)
        dst = np.zeros(capacity, dtype=np.int32)
        active = np.zeros(capacity)
        src[: len(pairs)], dst[: len(pairs)], active[: len(pairs)] = pairs[:, 0], pairs[:, 1], 1.0
        return jnp.asarray(src), jnp.asarray(dst), jnp.asarray(active)

    people = np.arange(n)
    house = people // 4
    home = np.array([(a, b) for a in people for b in people[house == house[a]] if a != b][: 4 * n])
    work = np.stack(
        [np.repeat(people, work_links), rng.integers(0, n, size=n * work_links)], axis=1
    )
    work = work[work[:, 0] != work[:, 1]]
    for name, pairs in (("household", home), ("work", work)):
        cap = model.layout.capacities[name]
        src, dst, active = edges(pairs, cap)
        statics["relations"][name]["src"] = src
        statics["relations"][name]["dst"] = dst
        state["relations"][name]["active"] = active
    ill = rng.choice(n, size=infected, replace=False)
    i = np.zeros(n)
    i[ill] = 1.0
    state["agents"]["people"]["s"] = jnp.asarray(1.0 - i)
    state["agents"]["people"]["i"] = jnp.asarray(i)
    return state, statics


def lockdown_schedule(
    steps: int, start: int = 10, end: int = 18
) -> dict[str, dict[str, jax.Array]]:
    """The institution's weekly values: stay at home from week ``start`` to ``end``."""
    weeks = np.arange(steps)
    return {"institutions": {"stay_at_home": jnp.asarray(((weeks >= start) & (weeks < end)) * 1.0)}}


def weekly_dates(steps: int, first: str = "2020-01-06") -> list[str]:
    start = np.datetime64(first)
    return [str(start + np.timedelta64(7 * k, "D")) for k in range(steps)]
