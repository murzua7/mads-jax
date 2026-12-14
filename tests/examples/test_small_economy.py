"""Tests for the small double-entry economy with a bilateral loan relation."""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import REPO

from mads_jax.audit import SATISFIED, audit, check_claims
from mads_jax.ledger import rounding_bound
from mads_jax.ontology import io as oio
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)
T = 20


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ONTO = load("examples/small_sfc_economy/ontology.py", "eco_onto_test")
MODEL = load("examples/small_sfc_economy/economy_model.py", "eco_model_test")


@pytest.fixture(scope="module")
def economy():  # type: ignore[no-untyped-def]
    bm = MODEL.build_model(ONTO.build_ontology())
    s, k = MODEL.opening(bm)
    return bm, s, k


def test_the_ontology_passes_and_round_trips() -> None:
    o = ONTO.build_ontology()
    assert o.check() == []
    assert oio.content_hash(oio.from_toml(oio.to_toml(o))) == oio.content_hash(o)


def test_the_opening_is_consistent(economy) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = economy
    bm.layout.validate(s, k)
    deposits = float(
        s["agents"]["households"]["deposits"].sum() + s["agents"]["firms"]["deposits"].sum()
    )
    assert deposits == pytest.approx(float(s["agents"]["banks"]["deposit_liabilities"].sum()))
    assert float(s["relations"]["lending"]["principal"].sum()) == float(
        s["agents"]["firms"]["debt"].sum()
    )


def test_both_instruments_balance_at_every_step(economy) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = economy
    _, traj = simulate(bm, bm.init_params(), s, k, T, jax.random.key(0))
    scale = float(jnp.sum(jnp.abs(s["agents"]["banks"]["deposit_liabilities"]))) * 2
    bound = float(rounding_bound(jnp.asarray(scale * 2), 60))
    for key in ("instrument:deposit", "instrument:loan"):
        np.testing.assert_array_less(np.abs(np.asarray(traj.totals[key])), bound)
    assert (
        float(traj.journal["origination"].sum()) > 0 and float(traj.journal["repaying"].sum()) > 0
    )


def test_it_is_a_full_mads(economy) -> None:  # type: ignore[no-untyped-def]
    bm, _, _ = economy
    a = audit(bm)
    assert all(m == SATISFIED for m, _ in a.row.values()), a.row
    assert a.verdict == "MADS"
    assert a.departures["unconserved stocks"] == ["firms.inventory"]


def test_the_wage_claim_agrees(economy) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = economy
    (r,) = check_claims(bm, bm.init_params(), s, k, 6, jax.random.key(0), sample_every=2)
    assert r.smooth_agree == 1.0 and r.exact_agree == 1.0


def test_gradients_are_finite(economy) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = economy
    raw = bm.init_params()

    def loss(p: dict) -> jax.Array:
        return jnp.sum(
            simulate(bm, p, s, k, T, jax.random.key(0))[1].observations["household_deposits"]
        )

    grads = jax.grad(loss)(raw)
    assert all(np.isfinite(float(v)) for v in grads.values())
    assert float(grads["propensity"]) != 0.0
