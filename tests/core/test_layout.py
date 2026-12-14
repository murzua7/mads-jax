"""The state layout generated from an ontology."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from builders import economy, load_example, mechanism

from mads_jax import BuildError, OntologyError
from mads_jax.core import Layout

jax.config.update("jax_enable_x64", True)


def test_epidemic_layout() -> None:
    lay = Layout.from_ontology(load_example("sir_typed_contacts").build_ontology())
    assert lay.capacities["people"] == 10_000
    assert lay.field("agents", "people.s").shape == (10_000,)
    assert lay.field("relations", "household.src").kind == "index"
    assert lay.field("relations", "work.weight").shape == (80_000,)
    assert lay.groups == {
        "population": (("agents", "people.i"), ("agents", "people.r"), ("agents", "people.s"))
    }
    assert not any(f.name == "alive" for f in lay.fields)


def test_economy_layout_instruments_and_turnover() -> None:
    o = economy()
    mechanism(o, "entry_exit")
    o.agent_type("startups", capacity=4, opening_count=2, turnover_mechanism="entry_exit")
    lay = Layout.from_ontology(o)
    assert lay.field("agents", "startups.alive").kind == "mask"
    assert dict((p, s) for _, p, s in lay.instruments["loan"]) == {
        "banks.loans": "asset",
        "firms.debt": "liability",
    }


def test_learned_relation_keeps_its_weights_out_of_the_state() -> None:
    o = economy()
    o.relation("ties", "firms", "firms", capacity=3, weights="learned", mechanism="pricing")
    lay = Layout.from_ontology(o)
    names = {(f.holder, f.name) for f in lay.fields}
    assert ("ties", "active") in names and ("ties", "weight") not in names


def test_zeros_have_the_layout_and_validate() -> None:
    lay = Layout.from_ontology(economy())
    state, statics = lay.zeros()
    lay.validate(state, statics)
    assert state["agents"]["banks"]["loans"].dtype == jnp.float64
    assert float(state["relations"]["lending"]["active"].sum()) == 5.0
    assert statics["relations"]["lending"]["src"].dtype == jnp.int32


def test_validate_names_every_problem() -> None:
    lay = Layout.from_ontology(economy())
    state, statics = lay.zeros()
    state["agents"]["banks"]["loans"] = jnp.zeros(3)
    del state["agents"]["firms"]["price"]
    state["agents"]["firms"]["colour"] = jnp.zeros(5)
    statics["relations"]["lending"]["src"] = jnp.array([0, 1, 2, 0, 1], dtype=jnp.int32)
    statics["relations"]["lending"]["dst"] = jnp.zeros(5)
    with pytest.raises(BuildError) as info:
        lay.validate(state, statics)
    text = str(info.value)
    assert "agents/banks/loans has shape (3,)" in text
    assert "lacks agents/firms/price" in text
    assert "undeclared array agents/firms/colour" in text
    assert "relations/lending/src points outside 0..1" in text
    assert "relations/lending/dst must hold integers" in text


def test_reserved_quantity_name_refused() -> None:
    o = economy()
    o.quantity("lending", "weight", "signal")
    mechanism(o, "weighting", sets=["lending.weight"])
    with pytest.raises(BuildError, match="reserved by the layout"):
        Layout.from_ontology(o)


def test_layout_refuses_an_ontology_with_errors() -> None:
    o = economy()
    o.quantity("firms", "inventory", "stock")
    with pytest.raises(OntologyError):
        Layout.from_ontology(o)
