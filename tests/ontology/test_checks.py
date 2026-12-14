"""The structural checks, one minimal failing ontology per rule.

Each test starts from the valid ``economy()`` of conftest, breaks one thing, and
asserts the specific error. ``test_base_economy_is_clean`` pins that the base
has no issue at all, so every error below comes from the break.
"""

from __future__ import annotations

import math

import pytest
from conftest import economy, errors, has, mechanism, warnings
from hypothesis import given
from hypothesis import strategies as st

from mads_jax import OntologyError
from mads_jax.ontology import Ontology


def test_base_economy_is_clean() -> None:
    assert economy().issues() == []


# --------------------------------------------------------------------------- declaration time
@pytest.mark.parametrize("bad", ["Firms", "2firms", "firm-s", ""])
def test_bad_names_refused_at_once(bad: str) -> None:
    with pytest.raises(OntologyError, match="must match"):
        economy().agent_type(bad, capacity=1)


@pytest.mark.parametrize("reserved", ["src", "dst", "edge", "agg"])
def test_reserved_names_refused(reserved: str) -> None:
    with pytest.raises(OntologyError, match="reserved"):
        economy().agent_type(reserved, capacity=1)


def test_duplicate_name_across_kinds_refused() -> None:
    o = economy()
    with pytest.raises(OntologyError, match="already declared, as a Mechanism"):
        o.agent_type("credit", capacity=1)


def test_duplicate_quantity_and_bad_enum_refused() -> None:
    o = economy()
    with pytest.raises(OntologyError, match="already declared"):
        o.quantity("firms", "price", "signal")
    with pytest.raises(OntologyError, match="kind 'flow'"):
        o.quantity("firms", "sales", "flow")
    with pytest.raises(OntologyError, match="weights 'fixed'"):
        o.relation("supply", "firms", "firms", capacity=3, weights="fixed")
    with pytest.raises(OntologyError, match="not of the form"):
        o.regularity("zipf", credential="strong evidence")


def test_opening_declared_once() -> None:
    with pytest.raises(OntologyError, match="already declared"):
        economy().opening("again")


def test_check_raises_with_every_error_listed() -> None:
    o = economy()
    o.quantity("firms", "inventory", "stock", unconserved=True)
    o.quantity("firms", "markup", "signal")
    with pytest.raises(OntologyError, match="2 error") as info:
        o.check()
    assert "firms.inventory" in str(info.value) and "firms.markup" in str(info.value)


# --------------------------------------------------------------------------- tier rules
def test_mechanism_filed_as_identity_or_institution() -> None:
    o = economy()
    o.mechanism(
        "taylor_rule",
        closures=["linear"],
        credential="rank 1",
        generative_process="g" * 200,
        consequences="c" * 100,
        tier=0,
    )
    assert has(errors(o), "taylor_rule", "a mechanism is behaviour, so tier 2 or 3")


def test_mechanism_needs_its_prose() -> None:
    o = economy()
    o.mechanism(
        "thin", closures=["a"], credential="rank 3: s", generative_process="x", consequences="y"
    )
    assert has(errors(o), "thin", "generative process has 1 characters")


def test_regularity_from_one_study_refused() -> None:
    o = economy()
    o.regularity("firm_size_tail", credential="rank 4: one study of one country")
    assert has(errors(o), "firm_size_tail", "does not make a tier-2 regularity")


def test_tier_2_mechanism_resolves_against_supplied_register() -> None:
    o = Ontology("t", register={"OL-001"})
    o.agent_type("a", capacity=1)
    o.quantity("a", "x", "signal")
    mechanism(o, "m", tier=2, ledger="OL-002", sets=["a.x"])
    assert has(errors(o), "m", "does not resolve")


def test_institution_outside_iso_dates() -> None:
    o = economy()
    o.institution("tax_rate", credential="rank 2: statute", start="2020-13-01", regime="r")
    assert has(errors(o), "tax_rate", "not an ISO 8601 calendar date")


# --------------------------------------------------------------------------- structure
def test_agent_type_rules() -> None:
    o = economy()
    o.agent_type("households", capacity=0)
    o.agent_type("workers", capacity=4, opening_count=3)
    o.agent_type("entrants", capacity=4, opening_count=2, turnover_mechanism="nowhere")
    e = errors(o)
    assert has(e, "households", "capacity 0")
    assert has(e, "workers", "opening count must equal the capacity")
    assert has(e, "entrants", "turnover mechanism 'nowhere' is not declared")


def test_turnover_pool_is_valid() -> None:
    o = economy()
    mechanism(o, "entry_exit")
    o.agent_type("startups", capacity=10, opening_count=6, turnover_mechanism="entry_exit")
    assert errors(o) == []


def test_relation_rules() -> None:
    o = economy()
    o.relation("supply", "firms", "plants", capacity=3, weights="observed")
    o.relation("links", "firms", "firms", capacity=3, weights="state")
    o.relation("trade", "firms", "firms", capacity=3, weights="observed", mechanism="credit")
    e = errors(o)
    assert has(e, "supply", "destination 'plants' is not a declared agent type")
    assert has(e, "links", "state weights need a declared mechanism")
    assert has(e, "trade", "observed weights take no mechanism")


def test_quantity_rules() -> None:
    o = economy()
    o.quantity("plants", "output", "signal")
    o.quantity("firms", "slots", "const", shape=(7, 0))
    o.quantity("firms", "bonds", "stock", instrument="bond")
    o.quantity("firms", "rate", "signal", instrument="loan", side="asset")
    e = errors(o)
    assert has(e, "plants.output", "holder 'plants' is not an agent type or a relation")
    assert has(e, "firms.slots", "shape (7, 0)")
    assert has(e, "firms.bonds", "names both an instrument and a side")
    assert has(e, "firms.rate", "only a stock can be a financial instrument")


def test_mechanism_rules() -> None:
    o = economy()
    mechanism(o, "empty", closures=[])
    mechanism(o, "twice", closures=["a", "a"])
    mechanism(o, "ghost", sets=["firms.colour"])
    mechanism(o, "hoarder", sets=["firms.deposits"])
    e = errors(o)
    assert has(e, "empty", "at least one closure")
    assert has(e, "twice", "closure names repeat")
    assert has(e, "ghost", "sets 'firms.colour', which is not declared")
    assert has(e, "hoarder", "A stock changes only through flows")


# --------------------------------------------------------------------------- flows
def test_flow_reference_rules() -> None:
    o = economy()
    o.flow("a", {"firms.deposits": 1}, mechanism="nobody")
    o.flow("b", {"src.loans": 1}, mechanism="credit", relation="nowhere")
    o.flow("c", {"firms.deposits": 0}, mechanism="credit")
    o.flow("d", {"firms.deposits": math.inf}, mechanism="credit")
    o.flow("e", {"firms.cash": 1}, mechanism="credit")
    o.flow("f", {"lender.loans": 1}, mechanism="credit", relation="lending")
    o.flow("g", {"firms.price": 1}, mechanism="credit")
    o.flow("h", {}, mechanism="credit")
    e = errors(o)
    assert has(e, "a", "mechanism 'nobody' is not declared")
    assert has(e, "b", "relation 'nowhere' is not declared")
    assert has(e, "c", "not a finite nonzero number")
    assert has(e, "d", "not a finite nonzero number")
    assert has(e, "e", "names no declared quantity")
    assert has(e, "f", "must start with src., dst. or edge.")
    assert has(e, "g", "flows post only to stocks")
    assert has(e, "h", "at least one leg")


def test_flow_within_one_agent_must_stay_on_one_type() -> None:
    o = economy()
    o.flow("leak", {"firms.deposits": -1, "banks.loans": -1}, mechanism="credit")
    assert has(errors(o), "leak", "must post to one agent type")


def test_boundary_and_counterparty_rules() -> None:
    o = economy()
    o.flow("exports", {"firms.deposits": 1}, mechanism="credit", kind="boundary")
    o.flow("gift", {"firms.deposits": 1}, mechanism="credit", counterparty="world")
    e = errors(o)
    assert has(e, "exports", "needs a declared exogenous sector")
    assert has(e, "gift", "a transfer flow takes no counterparty")


def test_declared_boundary_flow_may_be_one_sided() -> None:
    o = economy()
    o.exogenous_sector("rest_of_world")
    o.flow(
        "exports",
        {"firms.deposits": 1},
        mechanism="credit",
        kind="boundary",
        counterparty="rest_of_world",
    )
    assert errors(o) == []


# --------------------------------------------------------------------------- balance rule
def test_credit_creation_write_off_and_recovery_balance() -> None:
    # The three flows of economy(): four +1 legs, two -1 legs, two -1 legs.
    assert errors(economy()) == []


def test_one_legged_loan_is_unbalanced() -> None:
    o = economy()
    o.flow("phantom_loan", {"src.loans": 1}, mechanism="credit", relation="lending")
    assert has(errors(o), "phantom_loan", "instrument 'loan' is unbalanced")


def test_revaluation_may_break_an_instrument() -> None:
    o = economy()
    o.flow("mark_to_market", {"banks.loans": -1}, mechanism="credit", kind="revaluation")
    assert errors(o) == []


def test_edge_held_loan_balances_against_the_borrower() -> None:
    o = economy()
    o.quantity("lending", "principal", "stock", unit="eur", instrument="loan", side="asset")
    o.flow(
        "edge_origination",
        {"edge.principal": 1, "dst.debt": 1},
        mechanism="credit",
        relation="lending",
    )
    assert errors(o) == []


def test_edge_held_stock_needs_its_relation() -> None:
    o = economy()
    o.quantity("lending", "principal", "stock", unit="eur", instrument="loan", side="asset")
    o.flow("stray", {"lending.principal": 1, "firms.debt": 1}, mechanism="credit")
    assert has(errors(o), "stray", "the flow must name that relation")


def _compartments() -> Ontology:
    o = Ontology("c")
    o.agent_type("people", capacity=3)
    for c in ("s", "i", "r"):
        o.quantity("people", c, "stock", unit="persons")
    o.conserved("population", ["people.s", "people.i", "people.r"], credential="rank 1")
    mechanism(o, "m")
    o.flow("move", {"people.s": -1, "people.i": 1}, mechanism="m")
    o.flow("move2", {"people.i": -1, "people.r": 1}, mechanism="m")
    o.observation("p", reads=["people.i"], credential="rank 1", tier=0)
    o.opening("synthetic")
    return o


def test_compartment_transition_conserves_and_a_leak_does_not() -> None:
    assert _compartments().issues() == []
    o = _compartments()
    o.flow("deaths", {"people.i": -1}, mechanism="m")
    assert has(errors(o), "deaths", "conserved group 'population' changes by -1")


def test_revaluation_cannot_change_a_conserved_total() -> None:
    o = _compartments()
    o.flow("recount", {"people.s": 2}, mechanism="m", kind="revaluation")
    assert has(errors(o), "recount", "a revaluation changes the total of conserved group")


coef = st.floats(min_value=-5, max_value=5, allow_nan=False).filter(lambda c: abs(c) > 1e-3)


@given(cs=st.lists(coef, min_size=1, max_size=3))
def test_conserved_group_balance_matches_arithmetic(cs: list[float]) -> None:
    o = _compartments()
    legs = dict(zip(["people.s", "people.i", "people.r"], cs, strict=False))
    o.flow("random", legs, mechanism="m")
    flagged = has(errors(o), "random", "conserved group 'population'")
    assert flagged == (abs(sum(cs)) > 1e-12 * max(1.0, sum(abs(c) for c in cs)))


@given(a=coef, li=coef)
def test_instrument_balance_matches_arithmetic(a: float, li: float) -> None:
    o = economy()
    o.flow("random", {"src.loans": a, "dst.debt": li}, mechanism="credit", relation="lending")
    flagged = has(errors(o), "random", "instrument 'loan' is unbalanced")
    assert flagged == (abs(a - li) > 1e-12 * max(1.0, abs(a) + abs(li)))


# --------------------------------------------------------------------------- accounting
def test_instrument_without_a_liability_side() -> None:
    o = economy()
    o.quantity("firms", "bonds", "stock", unit="eur", instrument="bond", side="asset")
    mechanism(o, "issuance")
    o.flow("buy", {"firms.bonds": 1, "firms.deposits": -1}, mechanism="issuance")
    assert has(errors(o), "instrument bond", "has no liability side")


def test_units_must_agree() -> None:
    o = economy()
    o.quantity("banks", "usd_loans", "stock", unit="usd", instrument="loan", side="asset")
    mechanism(o, "fx")
    o.flow("fx_loan", {"banks.usd_loans": 1, "banks.loans": -1}, mechanism="fx")
    assert has(errors(o), "instrument loan", "different units")


def test_conserved_group_member_rules() -> None:
    o = _compartments()
    o.conserved("bad", ["people.x", "people.s"], credential="rank 1")
    o.quantity("people", "age", "signal")
    o.conserved("mixed", ["people.age"], credential="rank 1")
    e = errors(o)
    assert has(e, "bad", "member 'people.x' is not declared")
    assert has(e, "mixed", "is a signal, not a stock")


# --------------------------------------------------------------------------- reachability
def test_unmoved_stock_and_unset_signal() -> None:
    o = economy()
    o.quantity("firms", "inventory", "stock")
    o.quantity("firms", "markup", "signal")
    o.quantity("firms", "founding_year", "const")
    e = errors(o)
    assert has(e, "firms.inventory", "no flow moves this stock")
    assert has(e, "firms.markup", "no mechanism sets this signal")
    assert not any(i.entry == "firms.founding_year" for i in e)


def test_idle_mechanism_is_a_warning() -> None:
    o = economy()
    mechanism(o, "idle")
    assert has(warnings(o), "idle", "produces no flow")
    assert errors(o) == []


# --------------------------------------------------------------------------- observables
def test_observation_and_claim_rules() -> None:
    o = economy()
    o.observation("ghost", reads=["firms.colour"], credential="rank 1", tier=0)
    o.claim(
        "vague",
        cause="firms.price",
        effect="total_credit",
        sign="+",
        lag="within_step",
        credential="rank 3: s",
    )
    o.claim(
        "far",
        cause="firms.price[9]",
        effect="total_credit",
        sign="+",
        lag="within_step",
        credential="rank 3: s",
    )
    o.claim(
        "loop",
        cause="total_credit",
        effect="total_credit",
        sign="+",
        lag="across_step",
        credential="rank 3: s",
    )
    e = errors(o)
    assert has(e, "ghost", "reads 'firms.colour'")
    assert has(e, "vague", "must say whose derivative it means")
    assert has(e, "far", "slot 9, beyond capacity 5")
    assert has(e, "loop", "cause and effect are the same")


def test_valid_claim_ends() -> None:
    o = economy()
    for i, cause in enumerate(["mean(firms.price)", "sum(firms.deposits)", "firms.price[4]"]):
        o.claim(
            f"c{i}",
            cause=cause,
            effect="total_credit",
            sign="-",
            lag="across_step",
            credential="rank 3: s",
        )
    assert errors(o) == []


def test_no_scored_observation_is_a_warning() -> None:
    o = Ontology("t")
    o.agent_type("a", capacity=1)
    o.opening("synthetic")
    assert has(warnings(o), "ontology", "no scored observation")


# --------------------------------------------------------------------------- provenance
def test_exogenous_input_needs_source_and_vintage() -> None:
    o = economy()
    o.exogenous_input("policy_rate", source="", vintage="")
    e = errors(o)
    assert has(e, "policy_rate", "needs a source")
    assert has(e, "policy_rate", "needs a vintage")


def test_missing_opening_provenance_is_a_warning() -> None:
    o = Ontology("t")
    o.agent_type("a", capacity=1)
    assert has(warnings(o), "ontology", "provenance is not declared")
