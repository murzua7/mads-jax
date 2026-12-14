"""Flows along pooled relations, posted by their two margins.

A pooled relation is all-to-all with no stored links, as a market is. A flow along it is posted
by its two margins: what each source pays and what each destination receives. A closure returns
both as ``Margins(paid=..., received=...)``. The two totals should agree, and the journal records
their difference, the flow's imbalance, beside the rounding bound. A flow that declares a
departure says why its margins may differ, so an imbalance there is expected, and anywhere else
it is a fault.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import mechanism

from mads_jax import BuildError
from mads_jax.core import Layout
from mads_jax.ledger import (
    Margins,
    compile_templates,
    journal_keys,
    margin_imbalances,
    post,
    residuals,
    totals,
)
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)

KEY = jax.random.key(0)
DEPARTURE = "test site: firms pay the wage bill they planned, households receive what they earned"


def market(turnover: bool = False) -> Ontology:
    """Four households buy from three firms, and the firms pay them wages, both through markets."""
    o = Ontology("pooled-market")
    if turnover:
        mechanism(o, "entry_exit")
        o.agent_type("households", capacity=4, turnover_mechanism="entry_exit")
    else:
        o.agent_type("households", capacity=4)
    o.agent_type("firms", capacity=3)
    o.quantity("households", "money", "stock", unit="eur")
    o.quantity("firms", "money", "stock", unit="eur")
    o.conserved("money", ["households.money", "firms.money"], credential="rank 1: an identity")
    o.relation("households_to_firms", "households", "firms", capacity=0, weights="pooled")
    o.relation("firms_to_households", "firms", "households", capacity=0, weights="pooled")
    mechanism(o, "spending")
    mechanism(o, "wages")
    o.flow(
        "purchases",
        {"src.money": -1, "dst.money": 1},
        mechanism="spending",
        relation="households_to_firms",
    )
    o.flow(
        "wage_bill",
        {"src.money": -1, "dst.money": 1},
        mechanism="wages",
        relation="firms_to_households",
        departure=DEPARTURE,
    )
    o.observation("household_money", reads=["households.money"], credential="rank 1", tier=0)
    o.opening("synthetic", sources=["synthetic"])
    return o


def books(turnover: bool = False) -> tuple[Layout, dict[str, Any], Any, Any]:
    o = market(turnover)
    lay = Layout.from_ontology(o)
    state, statics = lay.zeros()
    state["agents"]["households"]["money"] = jnp.full(4, 10.0)
    return lay, compile_templates(o, lay), state, statics


PAID = jnp.asarray([1.0, 2.0, 3.0, 4.0])


# --------------------------------------------------------------------------------- templates
def test_a_pooled_flow_compiles_to_its_two_margins() -> None:
    _, t, _, _ = books()
    purchases = t["purchases"]
    assert purchases.pooled and purchases.relation == "households_to_firms"
    assert purchases.amount_shape == (4,) and purchases.received_shape == (3,)
    assert {(leg.target, leg.holder, leg.quantity, leg.coef) for leg in purchases.legs} == {
        ("src", "households", "money", -1.0),
        ("dst", "firms", "money", 1.0),
    }
    assert purchases.departure == "" and t["wage_bill"].departure == DEPARTURE


# ---------------------------------------------------------------------------------- posting
def test_each_margin_posts_to_its_own_side() -> None:
    lay, t, s, k = books()
    received = jnp.asarray([5.0, 3.0, 2.0])
    new, journal = post(lay, t, s, k, {"purchases": Margins(paid=PAID, received=received)})
    np.testing.assert_allclose(new["agents"]["households"]["money"], [9.0, 8.0, 7.0, 6.0])
    np.testing.assert_allclose(new["agents"]["firms"]["money"], [5.0, 3.0, 2.0])
    assert float(journal["purchases"]) == 10.0
    assert float(journal["purchases.imbalance"]) == 0.0
    for change, bound in residuals(lay, s, new).values():
        assert abs(float(change)) <= float(bound)


def test_each_margins_signed_sum_is_journalled() -> None:
    """``<flow>.paid`` and ``<flow>.received`` are the signed sums of the two margins as posted,
    and the imbalance is their difference, so a margin's direction and its lag against the other
    margin can be read from the journal."""
    lay, t, s, k = books()
    paid = jnp.asarray([1.0, -2.0, 4.0, 0.5])
    received = jnp.asarray([3.0, -1.0, 0.25])
    _, journal = post(lay, t, s, k, {"purchases": Margins(paid=paid, received=received)})
    assert float(journal["purchases.paid"]) == 3.5
    assert float(journal["purchases.received"]) == 2.25
    assert float(journal["purchases.imbalance"]) == 1.25
    assert float(journal["purchases"]) == 7.5  # the gross amount paid, as before


def test_a_posted_flow_writes_exactly_its_journal_keys() -> None:
    """``journal_keys`` names what ``post`` writes, for a pooled flow and for one along edges or
    within agents, so the roll's opening journal and a posted flow's never disagree."""
    lay, t, s, k = books()
    _, journal = post(lay, t, s, k, {"purchases": Margins(paid=PAID, received=jnp.ones(3))})
    assert set(journal) == set(journal_keys("purchases", t["purchases"]))
    o = market()
    o.exogenous_sector("rest_of_world")
    o.flow(
        "grants",
        {"households.money": 1},
        mechanism="wages",
        kind="boundary",
        counterparty="rest_of_world",
    )
    lay = Layout.from_ontology(o)
    t = compile_templates(o, lay)
    s, k = lay.zeros()
    _, journal = post(lay, t, s, k, {"grants": jnp.ones(4)})
    assert set(journal) == set(journal_keys("grants", t["grants"])) == {"grants", "grants.net"}


def test_unequal_margins_are_journalled_as_the_flows_imbalance() -> None:
    lay, t, s, k = books()
    received = jnp.asarray([5.0, 3.0, 1.0])  # one euro paid reaches no firm
    new, journal = post(lay, t, s, k, {"purchases": Margins(paid=PAID, received=received)})
    assert float(journal["purchases.imbalance"]) == pytest.approx(1.0, abs=1e-15)
    assert 0.0 < float(journal["purchases.bound"]) < 1e-12
    change, bound = residuals(lay, s, new)["group:money"]
    assert float(change) == pytest.approx(-1.0) and abs(float(change)) > float(bound)


def test_an_imbalance_is_expected_on_a_declared_departure_and_a_fault_elsewhere() -> None:
    lay, t, s, k = books()
    s["agents"]["firms"]["money"] = jnp.full(3, 10.0)
    _, journal = post(
        lay,
        t,
        s,
        k,
        {
            "purchases": Margins(paid=PAID, received=jnp.asarray([5.0, 3.0, 1.0])),
            "wage_bill": Margins(paid=jnp.ones(3), received=jnp.full(4, 0.5)),
        },
    )
    report = margin_imbalances(t, journal)
    assert set(report) == {"purchases", "wage_bill"}
    assert report["purchases"].exceeds and report["purchases"].fault
    assert report["wage_bill"].exceeds and not report["wage_bill"].fault
    assert report["wage_bill"].departure == DEPARTURE


def test_departed_agents_neither_pay_nor_receive() -> None:
    """A closure that leaves the departed payer out of both margins posts exactly as given."""
    lay, t, s, k = books(turnover=True)
    s["agents"]["households"]["alive"] = jnp.asarray([1.0, 0.0, 1.0, 1.0])
    margins = Margins(paid=jnp.asarray([1.0, 0.0, 1.0, 1.0]), received=jnp.ones(3))
    new, journal = post(lay, t, s, k, {"purchases": margins})
    np.testing.assert_allclose(new["agents"]["households"]["money"], [9.0, 10.0, 9.0, 9.0])
    np.testing.assert_array_equal(new["agents"]["firms"]["money"], [1.0, 1.0, 1.0])
    assert float(journal["purchases"]) == 3.0
    assert float(journal["purchases.imbalance"]) == 0.0


def test_a_closure_that_drops_a_departed_payer_from_one_margin_only_shows_an_imbalance() -> None:
    """Margins are read as a pool among all agents. A closure that leaves the departed payer in
    paid but out of received has given margins that disagree. The pool then shrinks once more, and
    the journal shows the difference as an imbalance above its bound, which margin_imbalances
    reports as a fault on a flow with no declared departure."""
    lay, t, s, k = books(turnover=True)
    s["agents"]["households"]["alive"] = jnp.asarray([1.0, 0.0, 1.0, 1.0])
    margins = Margins(paid=jnp.ones(4), received=jnp.ones(3))
    _, journal = post(lay, t, s, k, {"purchases": margins})
    assert float(journal["purchases.imbalance"]) == pytest.approx(0.75, rel=1e-15)
    report = margin_imbalances(t, {k_: v[None] for k_, v in journal.items()})
    assert report["purchases"].exceeds and report["purchases"].fault


def test_a_departed_payer_creates_no_money_when_received_comes_from_ungated_paid() -> None:
    """The closure computes received from every payer's amount, the departed one's included.
    The departed payer pays nothing, and the pool
    shrinks with it: the receivers share what the live payers paid, so no money appears."""
    lay, t, s, k = books(turnover=True)
    s["agents"]["households"]["alive"] = jnp.asarray([1.0, 0.0, 1.0, 1.0])
    paid = jnp.ones(4)
    received = jnp.full(3, jnp.sum(paid) / 3.0)  # 4/3 each, from all four payments
    new, journal = post(lay, t, s, k, {"purchases": Margins(paid=paid, received=received)})
    np.testing.assert_allclose(new["agents"]["households"]["money"], [9.0, 10.0, 9.0, 9.0])
    np.testing.assert_allclose(new["agents"]["firms"]["money"], [1.0, 1.0, 1.0], rtol=1e-15)
    assert float(totals(lay, new)["group:money"]) == pytest.approx(40.0, rel=1e-15)
    assert abs(float(journal["purchases.imbalance"])) <= float(journal["purchases.bound"])


def test_a_departed_receiver_destroys_no_money_when_paid_ignores_it() -> None:
    """The same on the other side: the payers computed what they pay for four receivers, one of
    whom has left. Nobody pays a departed receiver, so the payers pay the live receivers' share."""
    lay, t, s, k = books(turnover=True)
    s["agents"]["households"]["alive"] = jnp.asarray([1.0, 0.0, 1.0, 1.0])
    s["agents"]["firms"]["money"] = jnp.full(3, 10.0)
    paid = jnp.ones(3)
    received = jnp.full(4, jnp.sum(paid) / 4.0)  # 3/4 each, the departed household's included
    new, journal = post(lay, t, s, k, {"wage_bill": Margins(paid=paid, received=received)})
    np.testing.assert_allclose(new["agents"]["households"]["money"], [10.75, 10.0, 10.75, 10.75])
    np.testing.assert_allclose(new["agents"]["firms"]["money"], [9.25, 9.25, 9.25], rtol=1e-15)
    assert float(totals(lay, new)["group:money"]) == pytest.approx(70.0, rel=1e-15)
    assert abs(float(journal["wage_bill.imbalance"])) <= float(journal["wage_bill.bound"])


def test_with_every_agent_alive_the_margins_post_exactly_as_given() -> None:
    """The pool shrinks only when an agent has left. With all alive, a declared imbalance is
    posted and journalled exactly as the closure gives it."""
    lay, t, s, k = books(turnover=True)
    received = jnp.asarray([5.0, 3.0, 2.0])  # 10 received against 10 paid, then one more paid
    new, journal = post(lay, t, s, k, {"purchases": Margins(paid=PAID + 0.25, received=received)})
    np.testing.assert_array_equal(new["agents"]["firms"]["money"], received)
    np.testing.assert_array_equal(new["agents"]["households"]["money"], 10.0 - (PAID + 0.25))
    assert float(journal["purchases.imbalance"]) == 1.0


def test_shrinking_the_pool_keeps_the_gradient_finite() -> None:
    lay, t, s, k = books(turnover=True)
    s["agents"]["households"]["alive"] = jnp.asarray([1.0, 0.0, 1.0, 1.0])

    def firms_money(x: Any) -> Any:
        margins = Margins(paid=x * PAID, received=jnp.full(3, jnp.sum(x * PAID) / 3.0))
        new, _ = post(lay, t, s, k, {"purchases": margins})
        return jnp.sum(new["agents"]["firms"]["money"])

    # the live payers pay 1 + 3 + 4 = 8 per unit of x, and the firms receive exactly that
    assert float(jax.grad(firms_money)(jnp.asarray(2.0))) == pytest.approx(8.0, rel=1e-14)
    # at zero volume no live share is defined, so the share is 1: the value is right (nothing
    # flows) and the derivative counts the departed payer too, 10 rather than 8, but stays finite
    assert float(jax.grad(firms_money)(jnp.asarray(0.0))) == pytest.approx(10.0, rel=1e-14)


def test_a_pooled_flow_refuses_a_plain_amount_and_wrong_shapes() -> None:
    from mads_jax import LedgerError

    lay, t, s, k = books()
    with pytest.raises(LedgerError, match=r"purchases.*Margins"):
        post(lay, t, s, k, {"purchases": PAID})
    with pytest.raises(LedgerError, match=r"received.*\(2,\).*\(3,\)"):
        post(lay, t, s, k, {"purchases": Margins(paid=PAID, received=jnp.ones(2))})


def test_margin_posting_carries_the_gradient() -> None:
    lay, t, s, k = books()

    def firms_money(x: Any) -> Any:
        new, _ = post(lay, t, s, k, {"purchases": Margins(paid=x * PAID, received=x * jnp.ones(3))})
        return jnp.sum(new["agents"]["firms"]["money"])

    assert float(jax.grad(firms_money)(jnp.asarray(2.0))) == 3.0


# ------------------------------------------------------------------------------- the model layer
def market_model(paid_shape: int = 4, plain: bool = False) -> Model:
    m = Model(market())

    @m.implements("spending", reads=("households.money",))
    def spending(q: Any, p: Any) -> dict[str, Any]:
        paid = 0.1 * q.households.money
        if plain:
            return {"purchases": paid}
        received = jnp.full(3, jnp.sum(paid) / 3.0)
        return {"purchases": Margins(paid=jnp.ones(paid_shape) * paid[0], received=received)}

    @m.implements("wages", reads=("firms.money",))
    def wages(q: Any, p: Any) -> dict[str, Any]:
        paid = 0.2 * q.firms.money
        return {"wage_bill": Margins(paid=paid, received=jnp.full(4, jnp.sum(paid) / 4.0))}

    m.observe("household_money", lambda q: jnp.sum(q.households.money))
    return m


def test_the_build_checks_both_margins_of_a_pooled_flow() -> None:
    with pytest.raises(BuildError, match=r"purchases.*pooled.*Margins"):
        market_model(plain=True).build()
    with pytest.raises(BuildError, match=r"purchases.*paid.*\(3,\).*\(4,\)"):
        market_model(paid_shape=3).build()


def test_a_roll_with_balanced_margins_conserves_money() -> None:
    m = Model(market())

    @m.implements("spending", reads=("households.money",))
    def spending(q: Any, p: Any) -> dict[str, Any]:
        paid = 0.1 * q.households.money
        return {"purchases": Margins(paid=paid, received=jnp.full(3, jnp.sum(paid) / 3.0))}

    @m.implements("wages", reads=("firms.money",))
    def wages(q: Any, p: Any) -> dict[str, Any]:
        paid = 0.2 * q.firms.money
        return {"wage_bill": Margins(paid=paid, received=jnp.full(4, jnp.sum(paid) / 4.0))}

    m.observe("household_money", lambda q: jnp.sum(q.households.money))
    bm = m.build()
    state, statics = bm.zeros()
    state["agents"]["households"]["money"] = jnp.asarray([10.0, 20.0, 30.0, 40.0])
    _, traj = simulate(bm, bm.init_params(), state, statics, 5, KEY)
    net = np.asarray(traj.totals["group:money"])
    np.testing.assert_allclose(net, np.full(5, 100.0), rtol=1e-15)
    report = margin_imbalances(bm.templates, traj.journal)
    assert not any(r.exceeds for r in report.values())
    assert float(totals(bm.layout, state)["group:money"]) == 100.0


def test_a_flow_no_closure_posts_reads_zero_under_every_journal_key() -> None:
    """A roll opens each step's journal at zero under every key the ledger writes for a posted
    flow, so a flow that a step leaves unposted (a switched-off fix's flow, say) reads zero under
    the same keys: a reader of the journal finds them whichever flows a run posts."""
    o = market()
    o.exogenous_sector("rest_of_world")
    o.flow(
        "grants",
        {"households.money": 1},
        mechanism="wages",
        kind="boundary",
        counterparty="rest_of_world",
    )
    m = Model(o)

    @m.implements("spending", reads=("households.money",))
    def spending(q: Any, p: Any) -> dict[str, Any]:
        paid = 0.1 * q.households.money
        return {"purchases": Margins(paid=paid, received=jnp.full(3, jnp.sum(paid) / 3.0))}

    @m.implements("wages", reads=("firms.money",))
    def wages(q: Any, p: Any) -> dict[str, Any]:
        return {}  # neither the wage bill nor the grants are posted

    m.observe("household_money", lambda q: jnp.sum(q.households.money))
    bm = m.build()
    state, statics = bm.zeros()
    state["agents"]["households"]["money"] = jnp.asarray([10.0, 20.0, 30.0, 40.0])
    _, traj = simulate(bm, bm.init_params(), state, statics, 3, KEY)
    paid = {k for k in traj.journal if k.startswith("purchases")}
    posted = {k.replace("purchases", "wage_bill") for k in paid}
    assert posted == {k for k in traj.journal if k.startswith("wage_bill")}
    for key in [*sorted(posted), "grants", "grants.net"]:
        np.testing.assert_array_equal(np.asarray(traj.journal[key]), 0.0, err_msg=key)
    assert float(np.asarray(traj.journal["purchases.paid"])[0]) == 10.0
