"""Ontology of a small stock-flow consistent economy: households, firms and banks.

Money is bank deposits: an asset of households and firms, a liability of banks.
Loans live on the lending relation's edges, one principal per bank-firm link,
matched by the firm's debt. Every movement of money or credit is a double-entry
flow, so both instruments balance at every step. Goods are an inventory that
production creates and sales destroy, declared unconserved. Sources marked
"illustrative" are placeholders for an example, not citations.
"""

from __future__ import annotations

from mads_jax.ontology import Ontology

GENERATIVE = (
    "{who} follow a simple behavioural rule of thumb, adjusting to the conditions they "
    "faced last period rather than solving an optimisation problem. The rule holds while "
    "the institutional setting and the agents' information stay as they are in this example."
)
CONSEQUENCES = (
    "Feeds the circular flow of income: {effect}. Damped by the finite stocks of deposits "
    "and goods that every flow draws on."
)


def _mechanism(
    onto: Ontology, name: str, who: str, effect: str, sets: tuple[str, ...] = ()
) -> None:
    onto.mechanism(
        name,
        closures=["rule_of_thumb"],
        credential="rank 3: illustrative, stock-flow consistent agent-based models",
        generative_process=GENERATIVE.format(who=who),
        consequences=CONSEQUENCES.format(effect=effect),
        sets=sets,
    )


def build_ontology(households: int = 40, firms: int = 8, banks: int = 2) -> Ontology:
    o = Ontology("small-sfc-economy")
    o.agent_type("households", capacity=households)
    o.agent_type("firms", capacity=firms)
    o.agent_type("banks", capacity=banks)

    o.quantity("households", "deposits", "stock", unit="eur", instrument="deposit", side="asset")
    o.quantity("firms", "deposits", "stock", unit="eur", instrument="deposit", side="asset")
    o.quantity(
        "banks", "deposit_liabilities", "stock", unit="eur", instrument="deposit", side="liability"
    )
    o.quantity("firms", "debt", "stock", unit="eur", instrument="loan", side="liability")
    o.quantity("firms", "inventory", "stock", unit="units", unconserved=True)
    o.quantity("firms", "price", "signal", unit="eur per unit")
    o.quantity("firms", "wage", "signal", unit="eur per worker")

    o.relation("employment", "firms", "households", capacity=households, weights="observed")
    o.relation("shopping", "households", "firms", capacity=3 * households, weights="observed")
    o.relation("lending", "banks", "firms", capacity=firms, weights="observed")
    o.quantity("lending", "principal", "stock", unit="eur", instrument="loan", side="asset")

    _mechanism(o, "wage_setting", "Firms", "wages raise households' deposits", sets=("firms.wage",))
    _mechanism(
        o, "consumption", "Households", "spending moves deposits to firms and goods to households"
    )
    _mechanism(o, "production", "Firms", "employment turns into goods")
    _mechanism(
        o,
        "pricing",
        "Firms",
        "prices follow a markup over wages and the average price",
        sets=("firms.price",),
    )
    _mechanism(o, "credit", "Banks", "new loans create deposits for the borrowing firms")
    _mechanism(o, "repayment", "Firms", "repayment destroys deposits and loans together")

    o.flow(
        "wages",
        {"src.deposits": -1, "dst.deposits": 1},
        mechanism="wage_setting",
        relation="employment",
    )
    o.flow(
        "purchases",
        {"src.deposits": -1, "dst.deposits": 1},
        mechanism="consumption",
        relation="shopping",
    )
    o.flow("deliveries", {"dst.inventory": -1}, mechanism="consumption", relation="shopping")
    o.flow("output", {"firms.inventory": 1}, mechanism="production")
    o.flow(
        "origination",
        {"edge.principal": 1, "dst.debt": 1, "dst.deposits": 1, "src.deposit_liabilities": 1},
        mechanism="credit",
        relation="lending",
    )
    o.flow(
        "repaying",
        {"edge.principal": -1, "dst.debt": -1, "dst.deposits": -1, "src.deposit_liabilities": -1},
        mechanism="repayment",
        relation="lending",
    )

    o.observation(
        "household_deposits", reads=["households.deposits"], credential="rank 1: definition", tier=0
    )
    o.observation("mean_price", reads=["firms.price"], credential="rank 1: definition", tier=0)
    o.observation(
        "household_deposit_share",
        reads=["households.deposits", "firms.deposits"],
        credential="rank 1: definition",
        tier=0,
        scored=False,
    )
    o.regularity(
        "deposit_share_of_households",
        credential="rank 3: illustrative, household deposits in stock-flow consistent models",
        reference=0.6,
        statistic="household deposits as a share of all deposits",
        observation="household_deposit_share",
        summary="mean",
    )
    o.claim(
        "wages_raise_deposits",
        cause="mean(firms.wage)",
        effect="household_deposits",
        sign="+",
        lag="within_step",
        credential="rank 1: wages are paid into household deposits",
    )
    o.opening("synthetic balance sheets, consistent by construction", sources=["synthetic"])
    return o
