"""Regression tests for audit, identifiability and claim checks.

Written before the fixes and seen to fail, then the fixes were made. Finding 3 (C4 partial for
any unconserved stock) was kept with a reason: changes to an unconserved stock are still booked
through named flows, and the audit lists the stock (see docs/verification/stage-4.md).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import REPO

from mads_jax.audit import ABSENT, audit, check_claims, identifiability
from mads_jax.inference import CategoricalSearch, lm_refit, make_lm_hybrid_step
from mads_jax.inference.hybrid import LMState
from mads_jax.model import Model
from mads_jax.simulate import with_aggregates

jax.config.update("jax_enable_x64", True)
N = 200


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EPI_ONTO = load("examples/sir_typed_contacts/ontology.py", "r4_epi_onto")


def model_with(
    transmission: Any, reads: tuple[str, ...], aggregate: bool = False, within: bool = False
) -> Any:
    onto = EPI_ONTO.build_ontology(N)
    if within:
        onto.claim(
            "infection_depletes_now",
            cause="mean(people.i)",
            effect="mean(people.s)",
            sign="-",
            lag="within_step",
            credential="rank 1: infection moves people out of the susceptible state",
        )
    m = Model(onto)
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.implements("transmission", reads=reads)(transmission)

    @m.implements("recovery", reads=("people.i",))
    def recover(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"recovering": p.gamma * q.people.i}

    if aggregate:
        m.aggregate("prevalence", lambda q: jnp.mean(q.people.i), reads=("people.i",))
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    return m.build()


def opening(bm: Any) -> tuple[dict, dict]:
    s, k = bm.zeros()
    i = jnp.zeros(N).at[:5].set(1.0)
    s["agents"]["people"]["i"] = i
    s["agents"]["people"]["s"] = 1.0 - i
    return s, k


# --- finding 1: the claim check recomputes aggregates after the perturbation ----------------
def test_f1_claims_follow_paths_through_aggregates() -> None:
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {
            "infection": p.beta * q.agg.prevalence * q.people.s
        }  # mixing through the aggregate only

    # Within the step, infection reaches the susceptibles only through the aggregate, so a stale
    # aggregate in the perturbed state would give a zero derivative and an unknown verdict.
    bm = model_with(infection, ("people.s", "agg.prevalence"), aggregate=True, within=True)
    s, k = opening(bm)
    s = with_aggregates(bm, s, k)  # a state carrying aggregates, as a trajectory's states do
    results = {r.claim: r for r in check_claims(bm, bm.init_params(), s, k, 4, jax.random.key(0))}
    r = results["infection_depletes_now"]
    assert r.unknown == 0 and r.smooth_agree == 1.0 and r.exact_agree == 1.0, r


# --- finding 2: the scan sees casts, random comparisons, branches and bare cuts -------------
@pytest.mark.parametrize(
    "kind",
    ["cast", "bernoulli", "cond", "bare_cut"],
)
def test_f2_more_discrete_operations_are_flagged(kind: str) -> None:
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        x = q.people.i
        if kind == "cast":
            g = (x * 3.0).astype(jnp.int32).astype(jnp.float64)
        elif kind == "bernoulli":
            g = jax.random.bernoulli(q.key, jnp.clip(x, 0.0, 1.0)).astype(jnp.float64)
        elif kind == "cond":
            g = jax.lax.cond(jnp.sum(x) > 1.0, lambda v: v * 2.0, lambda v: v, x)
        else:
            g = jax.lax.stop_gradient(x)
        return {"infection": 0.01 * p.beta * g * q.people.s}

    a = audit(model_with(infection, ("people.s", "people.i")))
    assert a.row["C0"][0] == ABSENT, a.row["C0"]


def test_f2_relation_helpers_are_not_flagged() -> None:
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": 0.01 * p.beta * q.rel.household.mean_in(q.people.i) * q.people.s}

    a = audit(model_with(infection, ("people.s", "people.i", "rel.household")))
    assert a.row["C0"][0] != ABSENT, a.departures["unnamed discrete operations"]


# --- finding 4: unknown samples never count against a claim ---------------------------------
def test_f4_agreement_is_over_the_samples_that_decide() -> None:
    # Within one step, recovered people do not reach the susceptibles, so every sample is
    # unknown: no evidence for or against, which a share over all samples would report as 0.
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": p.beta * q.people.s * q.people.i}

    onto = EPI_ONTO.build_ontology(N)
    onto.claim(
        "recovery_spares_now",
        cause="mean(people.r)",
        effect="mean(people.s)",
        sign="+",
        lag="within_step",
        credential="rank 4: a placebo claim for the test",
    )
    m = Model(onto)
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.implements("transmission", reads=("people.s", "people.i"))(infection)
    m.implements("recovery", reads=("people.i",))(lambda q, p: {"recovering": p.gamma * q.people.i})
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    bm = m.build()
    s, k = opening(bm)
    results = {r.claim: r for r in check_claims(bm, bm.init_params(), s, k, 3, jax.random.key(0))}
    r = results["recovery_spares_now"]
    assert r.decided == 0 and r.unknown == r.samples == 3, r
    assert np.isnan(r.smooth_agree) and np.isnan(r.exact_agree), r
    agree = results["infection_depletes_susceptibles"]
    assert agree.decided == agree.samples and agree.smooth_agree == 1.0, agree


# --- finding 9: a replay from a trajectory state draws the trajectory's own noise ----------
def test_f9_replay_reproduces_a_stochastic_trajectory() -> None:
    from mads_jax.audit.claims import _replay

    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        shock = 1.0 + 0.2 * jax.random.normal(q.key, q.people.s.shape)
        return {"infection": p.beta * q.people.s * jnp.mean(q.people.i) * shock}

    bm = model_with(infection, ("people.s", "people.i"))
    s, k = opening(bm)
    params, key = bm.init_params(), jax.random.key(3)
    states = [s]
    for t in range(4):
        states.append(_replay(bm, params, states[-1], k, t, 1, key, None, None))
    again = _replay(bm, params, states[1], k, 1, 2, key, None, None)
    moved = np.asarray(states[3]["agents"]["people"]["s"] - states[2]["agents"]["people"]["s"])
    assert np.std(moved[moved != 0.0]) > 0.0  # the noise reaches the susceptibles
    np.testing.assert_array_equal(
        np.asarray(again["agents"]["people"]["s"]), np.asarray(states[3]["agents"]["people"]["s"])
    )


# --- finding 6 and 7: identifiability names entries and mechanisms properly -----------------
def test_f6_array_parameters_are_named_by_multi_index() -> None:
    rep = identifiability(lambda p: p["W"].ravel() * jnp.arange(1.0, 7.0), {"W": jnp.ones((2, 3))})
    assert "['W'][1, 2]" in rep.names


def test_f7_nested_parameters_keep_their_mechanism() -> None:
    rep = identifiability(
        lambda p: jnp.stack([p["grp"]["a"], 2 * p["grp"]["b"]]),
        {"grp": {"a": jnp.asarray(1.0), "b": jnp.asarray(1.0)}},
        mechanisms={"['grp']['a']": "transmission"},
    )
    assert rep.mechanisms["['grp']['a']"] == "transmission"
    assert rep.mechanisms["['grp']['b']"] == ""


# --- finding 8: mu stays finite under endless rejection -------------------------------------
def test_f8_mu_is_capped() -> None:
    # A residual no step can improve: every step is rejected and mu rises by 4 each time. 4**600
    # overflows to inf, after which the damped system gives NaN steps and fitting never resumes.
    strategy = CategoricalSearch(options=(("closure", 2),), learning_rate=1.0, population=4)
    state = LMState({"w": jnp.zeros(2)}, jnp.asarray(1.0), strategy.init())
    step = make_lm_hybrid_step(lambda g, s: jnp.ones(3) + 0.0 * g["w"][0], strategy)
    info: dict = {}
    for key in jax.random.split(jax.random.key(0), 600):
        state, info = step(state, key)
    assert np.isfinite(float(info["mu"])) and float(info["mu"]) <= 1e12


def test_f8_refit_recovers_after_a_long_rejection() -> None:
    # A kink at the start rejects the first steps; once mu is capped a small step still helps.
    out = lm_refit(
        lambda g, s: jnp.array([g["w"] - 3.0]),
        {"w": jnp.asarray(1.0)},
        None,
        iterations=5,
        mu=1e300,
    )
    assert float(out["w"]) > 1.0


# --- decisions next to a stand-in are still decisions -----------------------------------------
@pytest.mark.parametrize("where", ["after", "before"])
def test_decisions_next_to_a_smooth_stand_in_are_flagged(where: str) -> None:
    from mads_jax import smooth as S

    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        x = q.people.i
        if where == "after":  # a regime switch on a stand-in's output (a clamp
            y = S.relu("floor_after", x - 0.1, 0.05)  # here would be a listed kink instead)
            g = jnp.where(y > 0.05, y, 1.0)
        else:  # a raw rounding feeding a stand-in
            g = S.relu("floor_before", jnp.round(3.0 * x) - 0.1, 0.05)
        return {"infection": 0.01 * p.beta * g * q.people.s}

    a = audit(model_with(infection, ("people.s", "people.i")))
    assert a.row["C0"][0] == ABSENT, a.row["C0"]


def test_a_comparison_on_a_kept_value_is_not_flagged() -> None:
    from mads_jax import smooth as S

    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        count = S.keep("infected_count", jnp.round(jnp.sum(q.people.i)), "an exact headcount")
        scale = jnp.where(count > 3.0, 1.0, 0.5)  # a decision on a value kept exact on purpose
        return {"infection": p.beta * scale * q.people.s * jnp.mean(q.people.i)}

    a = audit(model_with(infection, ("people.s", "people.i")))
    assert a.row["C0"][0] != ABSENT, a.departures["unnamed discrete operations"]
