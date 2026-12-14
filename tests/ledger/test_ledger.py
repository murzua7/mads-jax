"""Posting templates, the functional ledger, and conserved totals under jit, vmap and grad."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import economy, load_example, mechanism
from hypothesis import given, settings
from hypothesis import strategies as st

from mads_jax import LedgerError, OntologyError
from mads_jax.core import Layout
from mads_jax.ledger import compile_templates, post, residuals, rounding_bound, totals
from mads_jax.ontology import Ontology

jax.config.update("jax_enable_x64", True)

# Bank 0 lends to firms 0, 1, 2 and bank 1 to firms 3, 4.
SRC = jnp.array([0, 0, 0, 1, 1], dtype=jnp.int32)
DST = jnp.array([0, 1, 2, 3, 4], dtype=jnp.int32)


def _economy(turnover: bool = False) -> tuple[Ontology, Layout, dict, dict, dict]:
    o = economy()
    if turnover:
        o = Ontology("tiny-economy-turnover")
        o.agent_type("banks", capacity=2)
        mechanism(o, "entry_exit")
        o.agent_type("firms", capacity=5, opening_count=3, turnover_mechanism="entry_exit")
        src = economy()
        for q in src.quantities.values():
            o.quantity(q.holder, q.name, q.kind, q.unit, q.shape, q.instrument, q.side)
        for name in (
            "lending",
            "credit",
            "pricing",
            "origination",
            "write_off",
            "recovery",
            "total_credit",
        ):
            o._add(src.entries[name])
        o.opening("synthetic")
    lay = Layout.from_ontology(o)
    state, statics = lay.zeros()
    statics["relations"]["lending"]["src"] = SRC
    statics["relations"]["lending"]["dst"] = DST
    for path in ("banks.loans", "firms.debt", "firms.deposits", "banks.deposit_liabilities"):
        h, _, q = path.partition(".")
        state["agents"][h][q] = jnp.full_like(state["agents"][h][q], 100.0)
    return o, lay, compile_templates(o, lay), state, statics


def test_templates_compile_with_their_legs() -> None:
    _, _, t, _, _ = _economy()
    orig = t["origination"]
    assert orig.amount_shape == (5,) and orig.relation == "lending"
    assert {(leg.target, leg.holder, leg.quantity, leg.coef) for leg in orig.legs} == {
        ("src", "banks", "loans", 1.0),
        ("dst", "firms", "debt", 1.0),
        ("dst", "firms", "deposits", 1.0),
        ("src", "banks", "deposit_liabilities", 1.0),
    }


def test_one_legged_template_is_refused() -> None:
    o = economy()
    o.flow("phantom", {"src.loans": 1}, mechanism="credit", relation="lending")
    with pytest.raises(OntologyError, match="unbalanced"):
        compile_templates(o, Layout.from_ontology(economy()))


def test_legs_of_different_shapes_are_refused() -> None:
    o = Ontology("shapes")
    o.agent_type("a", capacity=2)
    o.quantity("a", "x", "stock", unconserved=True)
    o.quantity("a", "y", "stock", shape=(3,), unconserved=True)
    mechanism(o, "m")
    o.flow("f", {"a.x": -1, "a.y": 1}, mechanism="m")
    o.observation("p", reads=["a.x"], credential="rank 1", tier=0)
    o.opening("synthetic")
    with pytest.raises(LedgerError, match="different shapes"):
        compile_templates(o, Layout.from_ontology(o))


def test_edge_flow_posts_to_the_right_agents() -> None:
    _, lay, t, s, k = _economy()
    amount = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    new, journal = post(lay, t, s, k, {"origination": amount})
    np.testing.assert_allclose(new["agents"]["banks"]["loans"], [106.0, 109.0])
    np.testing.assert_allclose(new["agents"]["firms"]["deposits"], [101, 102, 103, 104, 105])
    assert float(journal["origination"]) == 15.0
    for change, bound in residuals(lay, s, new).values():
        assert abs(float(change)) <= float(bound)


def test_inactive_edges_and_departed_agents_post_nothing() -> None:
    _, lay, t, s, k = _economy(turnover=True)
    s["relations"]["lending"]["active"] = jnp.array([1.0, 0.0, 1.0, 1.0, 1.0])
    s["agents"]["firms"]["alive"] = jnp.array([1.0, 1.0, 1.0, 0.0, 1.0])
    new, journal = post(lay, t, s, k, {"origination": jnp.ones(5)})
    np.testing.assert_allclose(new["agents"]["firms"]["deposits"], [101, 100, 101, 100, 101])
    np.testing.assert_allclose(new["agents"]["banks"]["loans"], [102.0, 101.0])
    assert float(journal["origination"]) == 3.0


def test_the_journal_records_each_flows_signed_sum_beside_its_gross_amount() -> None:
    """The gross amount (the sum of absolute values posted) cannot say which way a flow moved, so
    the journal also records ``<flow>.net``, the signed sum of what was posted after the gates: an
    audit of sector balances or of boundary crossings needs the sign."""
    _, lay, t, s, k = _economy(turnover=True)
    s["relations"]["lending"]["active"] = jnp.array([1.0, 0.0, 1.0, 1.0, 1.0])
    s["agents"]["firms"]["alive"] = jnp.array([1.0, 1.0, 1.0, 0.0, 1.0])
    amount = jnp.array([2.0, 5.0, -3.0, 7.0, 0.5])
    _, journal = post(lay, t, s, k, {"origination": amount})
    # edge 1 is inactive and edge 3's firm has departed, so 2, -3 and 0.5 are posted
    assert float(journal["origination"]) == 5.5
    assert float(journal["origination.net"]) == -0.5


def test_a_one_sided_flows_signed_sum_is_journalled() -> None:
    o = economy()
    o.exogenous_sector("rest_of_world")
    o.flow(
        "exports",
        {"firms.deposits": 1},
        mechanism="credit",
        kind="boundary",
        counterparty="rest_of_world",
    )
    lay = Layout.from_ontology(o)
    t = compile_templates(o, lay)
    s, k = lay.zeros()
    new, journal = post(lay, t, s, k, {"exports": jnp.array([1.0, -4.0, 0.0, 2.0, 0.25])})
    np.testing.assert_allclose(new["agents"]["firms"]["deposits"], [1.0, -4.0, 0.0, 2.0, 0.25])
    assert float(journal["exports"]) == 7.25
    assert float(journal["exports.net"]) == -0.75


def test_within_agent_flow_conserves_the_epidemic_population() -> None:
    o = load_example("sir_typed_contacts").build_ontology()
    lay = Layout.from_ontology(o)
    t = compile_templates(o, lay)
    s, k = lay.zeros()
    s["agents"]["people"]["s"] = jnp.ones(10_000)
    key1, key2 = jax.random.split(jax.random.key(0))
    new, _ = post(
        lay,
        t,
        s,
        k,
        {
            "infection": jax.random.uniform(key1, (10_000,)) * 0.3,
            "recovering": jax.random.uniform(key2, (10_000,)) * 0.1,
        },
    )
    change, bound = residuals(lay, s, new)["group:population"]
    assert abs(float(change)) <= float(bound)
    assert float(totals(lay, new)["group:population"]) == pytest.approx(10_000.0, rel=1e-14)


def test_unknown_flow_and_wrong_shape_are_refused() -> None:
    _, lay, t, s, k = _economy()
    with pytest.raises(LedgerError, match="no flow named 'gift'"):
        post(lay, t, s, k, {"gift": jnp.ones(5)})
    with pytest.raises(LedgerError, match=r"shape \(4,\)"):
        post(lay, t, s, k, {"origination": jnp.ones(4)})


def test_revaluation_moves_the_instrument_and_the_bound_sees_it() -> None:
    o = economy()
    o.flow("mark_down", {"banks.loans": -1}, mechanism="credit", kind="revaluation")
    lay = Layout.from_ontology(o)
    t = compile_templates(o, lay)
    s, k = lay.zeros()
    s["agents"]["banks"]["loans"] = jnp.full(2, 1000.0)
    new, _ = post(lay, t, s, k, {"mark_down": jnp.full(2, 1e-6)})
    change, bound = residuals(lay, s, new)["instrument:loan"]
    assert float(change) == pytest.approx(-2e-6, rel=1e-6)
    assert abs(float(change)) > float(bound)  # a leak of one part in a billion is still caught


def test_rounding_bound_is_far_tighter_than_one_in_a_million() -> None:
    assert float(rounding_bound(jnp.asarray(1.0), 1000)) < 1e-12


amounts = st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=5, max_size=5)
programs = st.lists(
    st.tuples(st.sampled_from(["origination", "write_off", "recovery"]), amounts),
    min_size=1,
    max_size=6,
)


@settings(max_examples=40, deadline=None)
@given(program=programs)
def test_random_transfer_programs_conserve_under_jit(
    program: list[tuple[str, list[float]]],
) -> None:
    _, lay, t, s, k = _economy()
    flows = [f for f, _ in program]
    arrays = [jnp.asarray(a) for _, a in program]

    @jax.jit
    def run(state: dict, xs: list[jax.Array]) -> dict:
        for f, x in zip(flows, xs, strict=True):
            state, _ = post(lay, t, state, k, {f: x})
        return state

    end = run(s, arrays)
    for change, bound in residuals(lay, s, end).values():
        assert abs(float(change)) <= float(bound)


def test_conservation_under_vmap_and_grad() -> None:
    _, lay, t, s, k = _economy()
    batch = jax.random.normal(jax.random.key(3), (16, 3, 5)) * 1e3

    def run(x: jax.Array) -> dict:
        state = s
        for i, f in enumerate(("origination", "write_off", "recovery")):
            state, _ = post(lay, t, state, k, {f: x[i]})
        return totals(lay, state)

    out = jax.vmap(run)(batch)
    start = totals(lay, s)
    for key in start:
        np.testing.assert_allclose(np.asarray(out[key]), float(start[key]), atol=1e-8)
    for key in start:
        g = jax.grad(lambda x, key=key: run(x)[key])(batch[0])
        assert float(jnp.max(jnp.abs(g))) == 0.0
