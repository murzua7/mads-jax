"""Regression tests for model building, simulation and inference.

Written before the fixes and seen to fail, then the fixes were made.
"""

from __future__ import annotations

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import CONSEQUENCES, GENERATIVE, REPO, load_example

import mads_jax.smooth as S
from mads_jax import BuildError
from mads_jax.inference import zero_gradient_report
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(REPO / "examples" / "sir_typed_contacts"))
import sir_model as epidemic  # noqa: E402

N = 400


def onto():  # type: ignore[no-untyped-def]
    return load_example("sir_typed_contacts").build_ontology(N)


def recovery_model(phase: Any) -> Model:
    m = Model(onto())
    m.param("gamma", 0.1, "unit", mechanism="recovery")

    @m.implements("transmission", reads=("people.s",))
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": 0.0 * q.people.s}

    m.implements("recovery", reads=("people.i",))(phase)
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    return m


# --- finding 1: debug callbacks are host callbacks ------------------------------------------
@pytest.mark.parametrize("kind", ["print", "callback"])
def test_f1_debug_callbacks_are_refused(kind: str) -> None:
    def phase(q: Any, p: Any) -> dict[str, jax.Array]:
        if kind == "print":
            jax.debug.print("i={}", q.people.i[0])
        else:
            jax.debug.callback(lambda v: None, q.people.i[0])
        return {"recovering": p.gamma * q.people.i}

    with pytest.raises(BuildError, match="calls back to the host"):
        recovery_model(phase).build()


# --- finding 2: agents leave through flows, never by a bare mask write ------------------------
def migration_ontology() -> Ontology:
    o = Ontology("migration")
    o.agent_type("people", capacity=6, opening_count=6, turnover_mechanism="exit_rule")
    o.quantity("people", "s", "stock", unit="persons")
    o.quantity("people", "abroad", "stock", unit="persons", unconserved=True)
    o.conserved("population", ["people.s"], credential="rank 1")
    o.exogenous_sector("rest_of_world")
    for name in ("exit_rule", "stay"):
        o.mechanism(
            name,
            closures=["only"],
            credential="rank 3: s",
            generative_process=GENERATIVE,
            consequences=CONSEQUENCES,
        )
    o.flow(
        "emigration",
        {"people.s": -1},
        mechanism="exit_rule",
        kind="boundary",
        counterparty="rest_of_world",
    )
    o.flow("record", {"people.abroad": 1}, mechanism="stay")
    o.observation("total", reads=["people.s"], credential="rank 1", tier=0)
    o.opening("synthetic")
    return o


def migration_model(empties: float | None) -> Model:
    m = Model(migration_ontology())

    @m.implements("exit_rule", reads=("people.s", "people.alive"))
    def leave(q: Any, p: Any) -> dict[str, jax.Array]:
        go = jnp.where(jnp.arange(6) < 2, 1.0, 0.0)
        out = {"people.alive": q.people.alive * (1.0 - go)}
        if empties is not None:
            out["emigration"] = empties * go * q.people.s
        return out

    @m.implements("stay", reads=("people.s",))
    def stay(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"record": 0.0 * q.people.s}

    m.observe("total", lambda q: jnp.sum(q.people.s))
    return m


def test_f2_a_bare_alive_write_is_refused() -> None:
    o = migration_ontology()
    m = Model(o)

    @m.implements("exit_rule", reads=("people.alive",))
    def leave(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"people.alive": q.people.alive * 0.0}

    @m.implements("stay", reads=("people.s",))
    def stay(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"record": 0.0 * q.people.s}

    m.observe("total", lambda q: jnp.sum(q.people.s))
    with pytest.raises(BuildError, match="strand"):
        m.build()


def test_f2_departures_are_checked_for_stranded_balances() -> None:
    for empties, stranded in ((1.0, 0.0), (0.5, 1.0)):
        bm = migration_model(empties).build()
        s, k = bm.zeros()
        s["agents"]["people"]["s"] = jnp.ones(6)
        _, traj = simulate(bm, bm.init_params(), s, k, 1, jax.random.key(0))
        assert float(traj.stranded["people"][0]) == pytest.approx(stranded)


# --- finding 3: institution reads need dates -------------------------------------------------
def test_f3_institution_reads_without_dates_are_refused() -> None:
    bm = epidemic.build_model(onto(), select={"transmission": "frequency_dependent"})
    s, k = epidemic.opening(bm)
    with pytest.raises(BuildError, match="pass dates"):
        simulate(
            bm, bm.init_params(), s, k, 5, jax.random.key(0), inputs=epidemic.lockdown_schedule(5)
        )


# --- finding 4: the zero-gradient cause is read inside loops and jit -------------------------
@pytest.mark.parametrize("wrap", ["scan", "jit"])
def test_f4_zero_gradient_cause_is_found_inside_loops_and_jit(wrap: str) -> None:
    def inner(a: jax.Array) -> jax.Array:
        return S.keep("headcount", jnp.round(a), "whole people")

    def loss(g: dict, s: dict) -> jax.Array:
        if wrap == "scan":
            total, _ = jax.lax.scan(lambda c, _: (c + inner(g["a"]), None), 0.0, None, length=3)
        else:
            total = jax.jit(inner)(g["a"])
        return (total - 3.0) ** 2 + (g["b"] - 1.0) ** 2 + 0.0 * s["c"].sum()

    report = zero_gradient_report(
        loss, {"a": jnp.asarray(1.2), "b": jnp.asarray(0.0)}, {"c": jnp.zeros((2, 1))}
    )
    assert report["['a']"].startswith("behind mads_discrete__headcount"), report


# --- finding 5: captured arrays are refused inside nested jit --------------------------------
def test_f5_a_captured_array_inside_a_nested_jit_is_refused() -> None:
    captured = jnp.full(N, 0.1)

    def phase(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"recovering": jax.jit(lambda x: x * captured)(q.people.i) * p.gamma}

    with pytest.raises(BuildError, match="array constant"):
        recovery_model(phase).build()


# --- finding 6: temperatures train only with the explicit flag --------------------------------
def test_f6_training_a_temperature_needs_the_flag() -> None:
    with pytest.raises(BuildError, match="train_temperatures"):
        Model(onto()).param("tau", 0.1, "positive", temperature=True, train="gradient")
    m = Model(onto(), train_temperatures=True)
    assert m.param("tau", 0.1, "positive", temperature=True, train="gradient").train == "gradient"


# --- finding 7: the example's threshold closure infects nobody without contacts --------------
def test_f7_threshold_closure_with_no_contacts_infects_nobody() -> None:
    bm = epidemic.build_model(onto(), select={"transmission": "threshold"})
    s, k = epidemic.opening(bm)
    for rel in ("household", "work"):
        s["relations"][rel]["active"] = jnp.zeros_like(s["relations"][rel]["active"])
    _, traj = simulate(
        bm,
        bm.init_params(),
        s,
        k,
        3,
        jax.random.key(0),
        inputs=epidemic.lockdown_schedule(3),
        dates=epidemic.weekly_dates(3),
    )
    np.testing.assert_array_equal(np.asarray(traj.journal["infection"]), 0.0)


# --- finding 8: the constant rule, spelled out -----------------------------------------------
def test_f8_broadcast_python_numbers_and_index_ranges_are_allowed() -> None:
    recovery_model(lambda q, p: {"recovering": jnp.full(N, 0.1) * q.people.i}).build()
    recovery_model(lambda q, p: {"recovering": 0.0 * jnp.arange(N) + p.gamma * q.people.i}).build()
    with pytest.raises(BuildError, match="array constant"):
        recovery_model(lambda q, p: {"recovering": jnp.array([0.1] * N) * q.people.i}).build()


# --- finding 9: the roll validates edge indices ----------------------------------------------
def test_f9_out_of_range_edge_index_is_refused() -> None:
    bm = epidemic.build_model(onto(), select={"transmission": "frequency_dependent"})
    s, k = epidemic.opening(bm)
    k["relations"]["work"]["dst"] = k["relations"]["work"]["dst"].at[0].set(N + 3)
    with pytest.raises(BuildError, match="points outside"):
        simulate(
            bm,
            bm.init_params(),
            s,
            k,
            2,
            jax.random.key(0),
            inputs=epidemic.lockdown_schedule(2),
            dates=epidemic.weekly_dates(2),
        )
