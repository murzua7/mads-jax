"""The small economy, built against its ontology.

Nobody pays out more than they hold. Households spend a share of their deposits.
Firms deliver at most the goods they have, and pay wages and repayments at most from
the deposits they have, each by proportional rationing (``smooth.ration``), which never
pays more than is available and never a negative amount. So deposits and inventories
stay at or above zero at every step. Banks spread new credit over their borrowers with
smooth shares. Pricing reads last step's average price, so the model closes the loop
between agents and the aggregate they produce.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import mads_jax.smooth as S
from mads_jax.model import BuiltModel, Model
from mads_jax.ontology import Ontology


def build_model(onto: Ontology) -> BuiltModel:
    m = Model(onto)
    m.param("wage_level", 1.0, "positive", mechanism="wage_setting")
    m.param("propensity", 0.3, "unit", mechanism="consumption")
    m.param("productivity", 2.0, "positive", mechanism="production")
    m.param("markup", 0.2, "positive", mechanism="pricing")
    m.param("credit_share", 0.02, "unit", mechanism="credit")
    m.param("repayment_rate", 0.05, "unit", mechanism="repayment")
    m.param("tau_stock", 0.05, "positive", temperature=True)
    m.param("tau_credit", 1.0, "positive", temperature=True)
    m.param("tau_cash", 0.05, "positive", temperature=True)

    def paid_share(site: str, owed: jax.Array, holding: jax.Array, tau: jax.Array) -> jax.Array:
        """The share of what each agent owes that it can pay from what it holds."""
        paid = S.ration(site, owed[:, None], holding, tau)[:, 0]
        return paid / S.guard(f"{site}_owed", owed, "an agent that owes nothing pays all of it")

    @m.implements(
        "wage_setting",
        reads=("firms.wage", "firms.deposits", "rel.employment"),
        previous_step=("firms.wage",),  # the rule updates last step's wage
    )
    def pay(q: Any, p: Any) -> dict[str, jax.Array]:
        # Wages adjust halfway towards the target level each step, so last step's wage matters.
        wage = q.firms.wage + 0.5 * (p.wage_level - q.firms.wage)
        edges = q.rel.employment
        bill = edges.flow_out(edges.at_src(wage))
        share = paid_share("wage_bill", bill, q.firms.deposits, p.tau_cash)
        return {"firms.wage": wage, "wages": edges.at_src(wage * share)}

    @m.implements(
        "consumption",
        reads=("households.deposits", "firms.price", "firms.inventory", "rel.shopping"),
        previous_step=("firms.price",),  # households buy before firms reprice, at last step's price
    )
    def spend(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.shopping
        budget = p.propensity * q.households.deposits  # deposits never fall below zero
        share = edges.share_out("shop_choice", 0.0 * edges.at_src(budget), 1.0)
        wanted = edges.at_src(budget) * share / edges.at_dst(q.firms.price)
        fill = paid_share("stock_limit", edges.flow_in(wanted), q.firms.inventory, p.tau_stock)
        units = wanted * edges.at_dst(fill)
        return {"deliveries": units, "purchases": units * edges.at_dst(q.firms.price)}

    @m.implements("production", reads=("rel.employment",))
    def produce(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"output": p.productivity * q.rel.employment.out_strength()}

    @m.implements(
        "pricing",
        reads=("firms.price", "firms.wage", "agg.mean_price"),
        previous_step=("firms.price",),  # the rule moves last step's price; the wage is this step's
    )
    def set_prices(q: Any, p: Any) -> dict[str, jax.Array]:
        target = (1.0 + p.markup) * q.firms.wage
        price = (
            q.firms.price
            + 0.2 * (target - q.firms.price)
            + 0.1 * (q.agg.mean_price - q.firms.price)
        )
        return {"firms.price": price}

    @m.implements("credit", reads=("banks.deposit_liabilities", "rel.lending"))
    def lend(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.lending
        share = edges.share_out(
            "loan_split", 0.0 * edges.at_src(q.banks.deposit_liabilities), p.tau_credit
        )
        return {"origination": p.credit_share * edges.at_src(q.banks.deposit_liabilities) * share}

    @m.implements("repayment", reads=("lending.principal", "firms.deposits", "rel.lending"))
    def repay(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.lending
        due = p.repayment_rate * q.lending.principal
        share = paid_share("repayment_cash", edges.flow_in(due), q.firms.deposits, p.tau_cash)
        return {"repaying": due * edges.at_dst(share)}

    m.aggregate("mean_price", lambda q: jnp.mean(q.firms.price), reads=("firms.price",))
    m.observe("household_deposits", lambda q: jnp.sum(q.households.deposits))
    m.observe("mean_price", lambda q: jnp.mean(q.firms.price))
    m.observe(
        "household_deposit_share",
        lambda q: (
            jnp.sum(q.households.deposits)
            / (jnp.sum(q.households.deposits) + jnp.sum(q.firms.deposits))
        ),
    )
    return m.build()


def opening(model: BuiltModel) -> tuple[dict, dict]:
    """Consistent balance sheets: bank liabilities equal all deposits, and firm debt equals
    principal."""
    caps = model.layout.capacities
    h, f, b = caps["households"], caps["firms"], caps["banks"]
    state, statics = model.zeros()

    def wire(name: str, src: np.ndarray, dst: np.ndarray) -> None:
        cap = caps[name]
        s, d, a = np.zeros(cap, np.int32), np.zeros(cap, np.int32), np.zeros(cap)
        s[: len(src)], d[: len(src)], a[: len(src)] = src, dst, 1.0
        statics["relations"][name]["src"] = jnp.asarray(s)
        statics["relations"][name]["dst"] = jnp.asarray(d)
        state["relations"][name]["active"] = jnp.asarray(a)

    people = np.arange(h)
    wire("employment", people % f, people)
    wire("shopping", np.repeat(people, 3), (np.repeat(people, 3) + np.tile(np.arange(3), h)) % f)
    wire("lending", np.arange(f) % b, np.arange(f))
    principal = np.full(caps["lending"], 5.0)
    hh = np.full(h, 10.0)
    firm_dep = np.full(f, 20.0)
    total = hh.sum() + firm_dep.sum()
    state["agents"]["households"]["deposits"] = jnp.asarray(hh)
    state["agents"]["firms"]["deposits"] = jnp.asarray(firm_dep)
    state["agents"]["banks"]["deposit_liabilities"] = jnp.full(b, total / b)
    state["agents"]["firms"]["debt"] = jnp.asarray(
        np.bincount(np.arange(f), weights=principal[:f], minlength=f)
    )
    state["relations"]["lending"]["principal"] = jnp.asarray(principal)
    state["agents"]["firms"]["inventory"] = jnp.full(f, 10.0)
    state["agents"]["firms"]["price"] = jnp.full(f, 1.2)
    state["agents"]["firms"]["wage"] = jnp.full(f, 1.0)
    return state, statics
