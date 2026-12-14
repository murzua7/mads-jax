"""Ontology of bounded-confidence opinion dynamics, a system with no conserved stocks.

Agents hold an opinion on a line and move towards the opinions of the contacts
they meet when the two are close enough. No quantity is conserved, so the
ontology declares no stock and no conserved group. Tier 0 holds domain-specific
constitutive invariants rather than requiring conservation; a non-conserved
system declares only the constitutive invariants its ontology requires (here,
bounded opinions on [0, 1], or none).
"""

from __future__ import annotations

from mads_jax.ontology import Ontology

N_AGENTS = 1_000


def build_ontology(n_agents: int = N_AGENTS) -> Ontology:
    onto = Ontology("opinion-dynamics")
    onto.agent_type("agents", capacity=n_agents)
    onto.quantity("agents", "opinion", kind="signal", unit="position on [0, 1]")
    onto.relation("contacts", "agents", "agents", capacity=4 * n_agents, weights="observed")
    onto.mechanism(
        "bounded_confidence",
        closures=["deffuant_weisbuch"],
        credential="rank 3: Deffuant, Neau, Amblard and Weisbuch (2000), bounded-confidence model",
        sets=["agents.opinion"],
        generative_process=(
            "People adjust their views towards those they talk with, but only when the other "
            "view is close enough to their own to be taken seriously. Each meeting moves both "
            "opinions part of the way towards their midpoint if they differ by less than a "
            "confidence bound. The pattern holds while people meet through stable contacts."
        ),
        consequences=(
            "Clusters form around a few opinions. A wide bound collapses everyone to one view "
            "and a "
            "narrow one leaves many isolated opinions that never move."
        ),
    )
    onto.observation(
        "dispersion",
        reads=["agents.opinion"],
        credential="rank 1: dispersion is defined as the variance of opinions",
        tier=0,
    )
    onto.opening("opinions drawn uniformly on [0, 1]", sources=["synthetic"])
    return onto
