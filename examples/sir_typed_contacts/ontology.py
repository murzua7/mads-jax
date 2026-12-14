"""Ontology of an epidemic among people who meet at home and at work.

Each person holds three stocks, the probability of being susceptible, infected
or recovered, and the three always sum to one person: that is the conserved
group, at Tier 0. Infection and recovery are behavioural mechanisms at Tier 3.
A stay-at-home rule is a dated institution at Tier 1. Sources marked
"illustrative" are placeholders for an example, not citations.
"""

from __future__ import annotations

from mads_jax.ontology import Ontology

N_PEOPLE = 10_000


def build_ontology(n_people: int = N_PEOPLE) -> Ontology:
    onto = Ontology("sir-typed-contacts")
    onto.agent_type("people", capacity=n_people, description="individuals")
    for c in ("s", "i", "r"):
        onto.quantity("people", c, kind="stock", unit="persons")

    onto.conserved(
        "population",
        ["people.s", "people.i", "people.r"],
        credential="rank 1: the compartments partition each person's state",
    )
    onto.relation("household", "people", "people", capacity=4 * n_people, weights="observed")
    onto.relation("work", "people", "people", capacity=8 * n_people, weights="observed")

    onto.mechanism(
        "transmission",
        closures=["threshold", "frequency_dependent"],
        credential=(
            "rank 3: illustrative, contact-based transmission in household and workplace studies"
        ),
        generative_process=(
            "Infection passes between people in close contact. A susceptible person's chance of "
            "infection in a step rises with the number of infected people met at home and at work, "
            "weighted by how long they meet. The pattern holds while the pathogen spreads by close "
            "contact and contact patterns are stable."
        ),
        consequences=(
            "Opens the epidemic loop: more infected people raise every neighbour's risk. Damped by "
            "recovery and by the shrinking pool of susceptible people."
        ),
    )
    onto.mechanism(
        "recovery",
        closures=["constant_rate"],
        credential="rank 3: illustrative, a constant recovery hazard",
        generative_process=(
            "Infected people recover after an illness whose length varies little across people, so "
            "a constant hazard of recovery per step approximates the population's exit from the "
            "infected state. The pattern holds while treatment and the pathogen do not change."
        ),
        consequences=(
            "Closes the epidemic loop by removing infected people. A rate set too low lets the "
            "epidemic run until almost everyone has been infected."
        ),
    )
    onto.flow("infection", {"people.s": -1, "people.i": +1}, mechanism="transmission")
    onto.flow("recovering", {"people.i": -1, "people.r": +1}, mechanism="recovery")

    onto.institution(
        "stay_at_home",
        credential="rank 2: illustrative, a national emergency law and its decrees",
        start="2020-01-01",
        end="2020-12-31",
        regime="covid-2020",
        description="1 in the weeks a stay-at-home decree suspends workplace contacts, else 0",
    )
    onto.observation(
        "prevalence",
        reads=["people.i"],
        credential="rank 1: prevalence is defined as the infected share of the population",
        tier=0,
    )
    onto.observation(
        "recovered_share",
        reads=["people.r"],
        credential="rank 1: the recovered share of the population, by definition",
        tier=0,
        scored=False,
    )
    onto.regularity(
        "final_size",
        credential="rank 3: illustrative, final sizes of comparable outbreaks",
        reference=0.4,
        statistic="share of people recovered at the end of the outbreak",
        observation="recovered_share",
        summary="end",
    )
    onto.claim(
        "infection_depletes_susceptibles",
        cause="mean(people.i)",
        effect="mean(people.s)",
        sign="-",
        lag="across_step",
        credential="rank 1: infection moves people out of the susceptible state",
    )
    onto.opening(
        "a fully susceptible population with ten people infected at random",
        sources=["synthetic"],
    )
    return onto
