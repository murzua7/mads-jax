"""Bounded-confidence opinion dynamics, built against its ontology.

Each step, every agent moves part of the way towards the opinions of its contacts
that lie within a confidence bound of its own. Two named stand-ins smooth the two
discrete operations: the size of a gap, ``abs_logcosh`` (exactly zero when two
opinions agree), and the test that the gap is within the bound, ``step_cubic``
(exact outside a band around the bound).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mads_jax.smooth as S
from mads_jax.model import BuiltModel, Model
from mads_jax.ontology import Ontology


def build_model(onto: Ontology) -> BuiltModel:
    m = Model(onto)
    m.param("mu", 0.3, "unit", mechanism="bounded_confidence")
    m.param("epsilon", 0.2, "positive", mechanism="bounded_confidence")
    m.param("tau_gap", 0.01, "positive", temperature=True)
    m.param("tau_bound", 0.02, "positive", temperature=True)

    @m.implements(
        "bounded_confidence",
        reads=("agents.opinion", "rel.contacts"),
        previous_step=("agents.opinion",),  # opinions move from where last step left them
    )
    def converge(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.contacts
        diff = edges.at_src(q.agents.opinion) - edges.at_dst(q.agents.opinion)
        gap = S.abs_logcosh("opinion_gap", diff, p.tau_gap)
        close = S.step_cubic("within_bound", -gap, -p.epsilon, p.tau_bound)
        pull = edges.sum_at_dst(close * diff) / S.guard(
            "contact_count", edges.in_strength(), "an agent with no contacts divides by 1"
        )
        return {"agents.opinion": q.agents.opinion + p.mu * pull}

    m.observe("dispersion", lambda q: jnp.var(q.agents.opinion))
    return m.build()


def opening(model: BuiltModel, seed: int = 0, links: int = 4) -> tuple[dict, dict]:
    """Opinions uniform on [0, 1], each agent heard by ``links`` random others."""
    rng = np.random.default_rng(seed)
    n = model.layout.capacities["agents"]
    cap = model.layout.capacities["contacts"]
    state, statics = model.zeros()
    src = rng.integers(0, n, size=n * links)
    dst = np.repeat(np.arange(n), links)
    keep = src != dst
    m = int(keep.sum())
    s, d, a = np.zeros(cap, np.int32), np.zeros(cap, np.int32), np.zeros(cap)
    s[:m], d[:m], a[:m] = src[keep], dst[keep], 1.0
    statics["relations"]["contacts"]["src"] = jnp.asarray(s)
    statics["relations"]["contacts"]["dst"] = jnp.asarray(d)
    state["relations"]["contacts"]["active"] = jnp.asarray(a)
    state["agents"]["agents"]["opinion"] = jnp.asarray(rng.uniform(0.0, 1.0, n))
    return state, statics
