"""Regression tests for C0 raw kinks and C4 validation reporting.

(a) A C4 mark says whether a validation was actually run on a given trajectory, or rests on the
declaration only. (b) Raw kinks (a maximum, minimum, absolute value, clamp, or a select between
the two values it compares) are listed with their site and do not lower C0. Only regime switches do.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from builders import REPO

from mads_jax.audit import ABSENT, SATISFIED, audit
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


EPI_ONTO = load("examples/sir_typed_contacts/ontology.py", "r37_epi_onto")


def epidemic(transmission: Any) -> Any:
    m = Model(EPI_ONTO.build_ontology(N))
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")
    m.implements("transmission", reads=("people.s", "people.i"))(transmission)
    m.implements("recovery", reads=("people.i",))(lambda q, p: {"recovering": p.gamma * q.people.i})
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    m.observe("recovered_share", lambda q: jnp.mean(q.people.r))
    return m.build()


KINKS = {
    "maximum": lambda x: jnp.maximum(x, 0.0),
    "minimum": lambda x: jnp.minimum(x, 0.5),
    "abs": lambda x: jnp.abs(x),
    "clip": lambda x: jnp.clip(x, 0.0, 0.5),
    "clamp_where": lambda x: jnp.where(x < 0.0, 0.0, x),
    # the bound is one computed value: the scan matches a clamp by identity of values, so two
    # separate computations of the same mean would count as different values, a switch
    "clamp_where_var": lambda x: (lambda m: jnp.where(x < m, m, x))(jnp.mean(x)),
    # nested two-sided clamp: a clamp of a clamp is still a kink
    "clamp_nested": lambda x: jnp.where(x < 0.0, 0.0, jnp.where(x > 0.5, 0.5, x)),
    "clamp_of_max": lambda x: jnp.where(x > 0.5, 0.5, jnp.maximum(x, 0.0)),
    # a clamp of an already clamped value, compared as that value
    "clamp_of_clamped": lambda x: (lambda c: jnp.where(c < 0.0, 0.0, c))(
        jnp.where(x < 0.1, 0.1, x)
    ),
}
SWITCHES = {
    "where_other_value": lambda x: jnp.where(x > 0.0, x, 2.0),
    "step": lambda x: jnp.where(x > 0.0, 1.0, 0.0),
    "cast_comparison": lambda x: (x > 0.0).astype(jnp.float64) * x,
}


def _with(op: Any) -> Any:
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": p.beta * op(q.people.i - 0.1) * q.people.s}

    return infection


@pytest.mark.parametrize("kind", sorted(KINKS))
def test_b_kinks_are_listed_and_do_not_lower_c0(kind: str) -> None:
    a = audit(epidemic(_with(KINKS[kind])))
    assert a.row["C0"][0] != ABSENT, a.row["C0"]
    assert a.departures["raw kinks"], a.departures
    assert a.departures["unnamed discrete operations"] == []


@pytest.mark.parametrize("kind", sorted(SWITCHES))
def test_b_regime_switches_lower_c0(kind: str) -> None:
    a = audit(epidemic(_with(SWITCHES[kind])))
    assert a.row["C0"][0] == ABSENT, a.row["C0"]


def test_a_c4_says_whether_a_validation_was_run() -> None:
    bm = epidemic(lambda q, p: {"infection": p.beta * q.people.s * jnp.mean(q.people.i)})
    s, k = bm.zeros()
    i = jnp.zeros(N).at[:5].set(1.0)
    s["agents"]["people"]["i"], s["agents"]["people"]["s"] = i, 1.0 - i
    _, traj = simulate(bm, bm.init_params(), s, k, 10, jax.random.key(0))
    declared, run = audit(bm), audit(bm, trajectory=traj)
    assert declared.row["C4"][0] == run.row["C4"][0] == SATISFIED
    assert "no comparison was run" in declared.row["C4"][1]
    assert "validated on the run given" in run.row["C4"][1]
    assert declared.departures["validation"] == []
    assert [r.regularity for r in run.departures["validation"]] == ["final_size"]


def test_scan_function_reads_any_function_with_sites() -> None:
    from mads_jax.audit import scan_function

    def step(x: jax.Array) -> jax.Array:
        clamped = jnp.where(x < 0.0, 0.0, x)  # a kink
        return jnp.where(clamped > 0.5, 1.0, clamped) + jnp.round(x)  # two switches

    out = scan_function(step, jnp.ones(3))
    assert {label for label, _ in out.switches} == {"select_n", "round"}
    assert [label for label, _ in out.kinks] == ["select between the values it compares"]
    assert all("test_c0_raw_kinks.py" in where for _, where in out.switches + out.kinks)
