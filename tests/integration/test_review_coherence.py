"""Regression tests for the whole-package coherence review of 0.1.0 (ten findings, 2026-11-07).

Written before the fixes and seen to fail. Findings 8 and 10 were wording only, in the guide, a
docstring and a verification note.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import REPO, economy, mechanism

from mads_jax import OntologyError
from mads_jax.audit import ABSENT, PARTIAL, SATISFIED, audit, check_claims
from mads_jax.core import Layout
from mads_jax.model import Model
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)
N = 200


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EPI_ONTO = load("examples/sir_typed_contacts/ontology.py", "rc_epi_onto")
ECO_ONTO = load("examples/small_sfc_economy/ontology.py", "rc_eco_onto")
ECO = load("examples/small_sfc_economy/economy_model.py", "rc_eco_model")


def epidemic(transmission: Any, reads: tuple[str, ...], onto: Any = None) -> Any:
    m = Model(onto if onto is not None else EPI_ONTO.build_ontology(N))
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.implements("transmission", reads=reads)(transmission)
    m.implements("recovery", reads=("people.i",))(lambda q, p: {"recovering": p.gamma * q.people.i})
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    if any(o == "recovered_share" for o in m.ontology.entries):
        m.observe("recovered_share", lambda q: jnp.mean(q.people.r))
    return m.build()


def opening(bm: Any) -> tuple[dict, dict]:
    s, k = bm.zeros()
    i = jnp.zeros(N).at[:5].set(1.0)
    s["agents"]["people"]["i"] = i
    s["agents"]["people"]["s"] = 1.0 - i
    return s, k


# --- 1: a raw maximum or minimum is listed -------------------------------------------------
@pytest.mark.parametrize("op", ["maximum", "minimum", "abs"])
def test_1_raw_kinks_are_listed(op: str) -> None:
    # Raw continuous kinks are listed with their site without lowering C0.
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        x = jnp.mean(q.people.i) - 0.1
        g = {"maximum": jnp.maximum(x, 0.0), "minimum": jnp.minimum(x, 0.0), "abs": jnp.abs(x)}[op]
        return {"infection": p.beta * g * q.people.s}

    a = audit(epidemic(infection, ("people.s", "people.i")))
    prim = {"maximum": "max", "minimum": "min", "abs": "abs"}[op]
    assert any(k.endswith(prim) for k in a.departures["raw kinks"]), a.departures["raw kinks"]
    assert a.row["C0"][0] != ABSENT, a.row["C0"]


# --- 2: the economy's firms never pay out more money than they hold -------------------------
def test_2_firms_never_overdraw() -> None:
    bm = ECO.build_model(ECO_ONTO.build_ontology())
    s, k = ECO.opening(bm)
    raw = dict(bm.init_params(), wage_level=jnp.log(10.0), repayment_rate=jnp.asarray(2.0))
    final, _ = simulate(bm, raw, s, k, 10, jax.random.key(0))
    for holder in ("firms", "households"):
        assert float(final["agents"][holder]["deposits"].min()) >= -1e-9, holder


# --- 3: the claim check follows the user's own trajectory -----------------------------------
def test_3_replay_matches_a_users_simulate() -> None:
    from mads_jax.audit.claims import _replay

    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        shock = 1.0 + 0.2 * jax.random.normal(q.key, q.people.s.shape)
        return {"infection": p.beta * q.people.s * jnp.mean(q.people.i) * shock}

    bm = epidemic(infection, ("people.s", "people.i"))
    s, k = opening(bm)
    params, key = bm.init_params(), jax.random.key(7)
    users, _ = simulate(bm, params, s, k, 3, key)
    replayed = s
    for t in range(3):
        replayed = _replay(bm, params, replayed, k, t, 1, key, None, None)
    np.testing.assert_array_equal(
        np.asarray(replayed["agents"]["people"]["s"]), np.asarray(users["agents"]["people"]["s"])
    )


# --- 4: a regularity is a validation target only when it names an observation ---------------
def _epi_onto(link: str | None) -> Any:
    """The epidemic ontology with its final-size regularity linked to ``link`` (or to nothing).
    The entry is rewired in place, for the test only."""
    onto = EPI_ONTO.build_ontology(N)
    onto.entries["final_size"] = dataclasses.replace(
        onto.entries["final_size"], observation=link or ""
    )
    return onto


def _infection(q: Any, p: Any) -> dict[str, jax.Array]:
    return {"infection": p.beta * q.people.s * jnp.mean(q.people.i)}


def test_4_a_regularity_names_an_observation_that_exists() -> None:
    with pytest.raises(OntologyError, match="no_such_observation"):
        _epi_onto("no_such_observation").check()


def test_4_c4_needs_a_regularity_linked_to_an_implemented_observation() -> None:
    unlinked = audit(epidemic(_infection, ("people.s", "people.i"), _epi_onto(None)))
    linked = audit(epidemic(_infection, ("people.s", "people.i"), _epi_onto("recovered_share")))
    assert unlinked.row["C4"][0] == PARTIAL, unlinked.row["C4"]
    assert unlinked.departures["regularities without an observation"] == ["final_size"]
    assert linked.row["C4"][0] == SATISFIED, linked.row["C4"]


def test_4_validate_reads_the_linked_observation_against_its_reference() -> None:
    from mads_jax.audit import validate

    bm = epidemic(_infection, ("people.s", "people.i"), _epi_onto("recovered_share"))
    s, k = opening(bm)
    _, traj = simulate(bm, bm.init_params(), s, k, 20, jax.random.key(0))
    (r,) = validate(bm, traj)
    end = float(traj.observations["recovered_share"][-1])
    assert (r.regularity, r.observation, r.summary) == ("final_size", "recovered_share", "end")
    assert r.value == pytest.approx(end) and r.gap == pytest.approx(end - 0.4)
    unlinked = epidemic(_infection, ("people.s", "people.i"), _epi_onto(None))
    assert (
        validate(
            unlinked, simulate(unlinked, unlinked.init_params(), s, k, 2, jax.random.key(0))[1]
        )
        == []
    )


# --- 5: only the opening count of slots starts alive ----------------------------------------
def test_5_only_the_opening_slots_start_alive() -> None:
    o = economy()
    mechanism(o, "entry_exit")
    o.agent_type("startups", capacity=6, opening_count=3, turnover_mechanism="entry_exit")
    state, _ = Layout.from_ontology(o).zeros()
    np.testing.assert_array_equal(
        np.asarray(state["agents"]["startups"]["alive"]), [1, 1, 1, 0, 0, 0]
    )


# --- 6: a simulated state validates against its layout --------------------------------------
def test_6_a_simulated_state_validates() -> None:
    bm = ECO.build_model(ECO_ONTO.build_ontology())
    s, k = ECO.opening(bm)
    final, _ = simulate(bm, bm.init_params(), s, k, 2, jax.random.key(0))
    bm.layout.validate(final, k)


# --- 7: claims may end on relation quantities -----------------------------------------------
def test_7_a_claim_on_an_edge_stock_is_checked() -> None:
    onto = ECO_ONTO.build_ontology()
    onto.claim(
        "credit_raises_principal",
        cause="sum(banks.deposit_liabilities)",
        effect="sum(lending.principal)",
        sign="+",
        lag="across_step",
        credential="rank 2: banks lend a share of their deposit base",
    )
    assert onto.check() == []
    bm = ECO.build_model(onto)
    s, k = ECO.opening(bm)
    results = {r.claim: r for r in check_claims(bm, bm.init_params(), s, k, 4, jax.random.key(0))}
    assert results["credit_raises_principal"].decided > 0
