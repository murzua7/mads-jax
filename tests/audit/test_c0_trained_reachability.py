"""Regression tests for trained-parameter reachability in C0.

The differentiated inputs for C0 are the trained parameters, traced through the roll: a regime
switch whose operands no trained parameter reaches (a clock, an exogenous schedule) is listed as
discrete and parameter-independent and does not lower C0.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
from builders import REPO

from mads_jax.audit import ABSENT, audit, scan_function
from mads_jax.model import Model

jax.config.update("jax_enable_x64", True)
N = 200


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EPI_ONTO = load("examples/sir_typed_contacts/ontology.py", "r42_epi_onto")


def epidemic(transmission: Any, reads: tuple[str, ...]) -> Any:
    m = Model(EPI_ONTO.build_ontology(N))
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.implements("transmission", reads=reads)(transmission)
    m.implements("recovery", reads=("people.i",))(lambda q, p: {"recovering": p.gamma * q.people.i})
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    m.observe("recovered_share", lambda q: jnp.mean(q.people.r))
    return m.build()


def test_a_switch_on_an_exogenous_schedule_does_not_lower_c0() -> None:
    # The stay-at-home value is an institution supplied each step: no trained value reaches it.
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        at_home = jnp.where(q.institution.stay_at_home > 0.5, 0.2, 1.0)  # a switch on a schedule
        return {"infection": p.beta * at_home * q.people.s * jnp.mean(q.people.i)}

    a = audit(epidemic(infection, ("people.s", "people.i", "institution.stay_at_home")))
    assert a.row["C0"][0] != ABSENT, a.row["C0"]
    assert any("select_n" in d for d in a.departures["discrete, parameter-independent"])


def test_a_switch_on_state_a_parameter_reaches_still_lowers_c0() -> None:
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        surge = jnp.where(jnp.mean(q.people.i) > 0.05, 2.0, 1.0)  # infected share depends on beta
        return {"infection": p.beta * surge * q.people.s * jnp.mean(q.people.i)}

    a = audit(epidemic(infection, ("people.s", "people.i")))
    assert a.row["C0"][0] == ABSENT, a.row["C0"]


def test_scan_function_follows_a_parameter_through_a_loop_carry() -> None:
    # The switch acts on the carry, which the parameter reaches only from the second iteration.
    def roll(state: jax.Array, theta: jax.Array) -> jax.Array:
        def body(c: jax.Array, _: Any) -> tuple[jax.Array, None]:
            return jnp.where(c > 1.0, 0.0, c) + theta, None

        return jax.lax.scan(body, state, None, length=3)[0]

    trained_only = scan_function(roll, jnp.ones(2), jnp.asarray(0.1), differentiated=(False, True))
    assert [label for label, _ in trained_only.switches] == ["select_n"]


def test_scan_function_lists_nothing_when_no_trained_value_reaches_the_switch() -> None:
    def clock(age: jax.Array, theta: jax.Array) -> jax.Array:
        aged = age + 0.25
        retired = aged >= 64.0
        return jnp.where(retired, aged - 48.0, aged) + 0.0 * theta

    every = scan_function(clock, jnp.ones(3), jnp.asarray(1.0))
    trained_only = scan_function(clock, jnp.ones(3), jnp.asarray(1.0), differentiated=(False, True))
    assert every.switches and not trained_only.switches
