"""Tests for published observations, assumed relations and pooled relations.

A. Observations may be published (read by closures a step later) and may read the previous step's
   value of observations (lags).
B. Relations whose links are fixed by a stated rule have weights "assumed", with a rule kind
   (deterministic or seeded) and, when seeded, the seed. Agent types may state their count rule.
C. Relations with weights "pooled" are all-to-all with no stored edges: capacity 0, no mechanism,
   no edge quantities, no edge slots in the layout, and not counted toward C2. A flow along one
   may declare a departure, the reason its two margins may differ at run time.
"""

from __future__ import annotations

import pytest
from conftest import errors, has, mechanism

from mads_jax._errors import OntologyError
from mads_jax.core import Layout
from mads_jax.ontology import Ontology, Relation
from mads_jax.ontology import io as oio
from mads_jax.ontology.entries import RESERVED, WEIGHTS


def two_sectors() -> Ontology:
    """Households pay firms through a pooled market; nothing else."""
    o = Ontology("two-sectors")
    o.agent_type("households", capacity=4, count_rule="assumed: four, for the test")
    o.agent_type("firms", capacity=3)
    for holder in ("households", "firms"):
        o.quantity(holder, "deposits", "stock", unit="eur", instrument="deposit", side="asset")
    o.agent_type("banks", capacity=1)
    o.quantity(
        "banks", "deposit_liabilities", "stock", unit="eur", instrument="deposit", side="liability"
    )
    o.relation("market", "households", "firms", capacity=0, weights="pooled")
    mechanism(o, "spending")
    o.flow(
        "purchases",
        {"src.deposits": -1, "dst.deposits": 1},
        mechanism="spending",
        relation="market",
        departure="buyers pay at budgets, sellers are credited at their own prices (test site:1)",
    )
    o.exogenous_sector("outside", "where the opening's money came from")
    o.flow(
        "endowment",
        {"banks.deposit_liabilities": 1},
        mechanism="spending",
        kind="boundary",
        counterparty="outside",
    )
    o.observation("deposits_held", reads=["firms.deposits"], credential="rank 1: sum", tier=0)
    o.opening("synthetic", sources=["synthetic"])
    return o


# ----------------------------------------------------------------------------- A: publication
def test_published_observations_and_lags_are_recorded_and_round_trip() -> None:
    o = two_sectors()
    o.observation(
        "level",
        reads=["firms.deposits"],
        credential="rank 1: sum",
        tier=0,
        scored=False,
        published=True,
    )
    o.observation(
        "growth",
        reads=["firms.deposits"],
        credential="rank 1: log change against last step's level",
        tier=0,
        published=True,
        lags=["level"],
    )
    assert errors(o) == []
    back = oio.from_toml(oio.to_toml(o))
    assert back.entries["growth"].lags == ("level",)
    assert back.entries["level"].published is True
    assert oio.content_hash(back) == oio.content_hash(o)


def test_a_lag_must_name_a_declared_observation() -> None:
    o = two_sectors()
    o.observation(
        "growth", reads=["firms.deposits"], credential="rank 1: x", tier=0, lags=["nowhere"]
    )
    assert has(errors(o), "growth", "lag 'nowhere' is not a declared observation")


def test_an_observation_may_lag_itself() -> None:
    o = two_sectors()
    o.observation(
        "stock_measure",
        reads=["firms.deposits"],
        credential="rank 1: x",
        tier=0,
        lags=["stock_measure"],
    )
    assert errors(o) == []


def test_obs_and_lag_are_reserved_names() -> None:
    assert {"obs", "lag"} <= RESERVED


def test_defaults_leave_old_files_byte_identical() -> None:
    """A field at its default is not written, so an ontology using none of the new fields saves
    exactly as before and keeps its content hash."""
    text = oio.to_toml(two_sectors())
    for new in ("published", "lags"):
        assert new not in text


# ----------------------------------------------------------------------------- B: assumed links
def test_weights_include_assumed_and_pooled() -> None:
    assert {"assumed", "pooled"} <= set(WEIGHTS)


def test_an_assumed_relation_needs_a_rule_kind() -> None:
    o = two_sectors()
    o.relation("assigned", "firms", "banks", capacity=3, weights="assumed")
    assert has(errors(o), "assigned", "assumed weights need a rule kind")


def test_a_seeded_assumed_relation_needs_its_seed() -> None:
    o = two_sectors()
    o.relation("placed", "households", "banks", capacity=4, weights="assumed", rule_kind="seeded")
    assert has(errors(o), "placed", "a seeded rule needs its seed")
    o2 = two_sectors()
    o2.relation(
        "placed",
        "households",
        "banks",
        capacity=4,
        weights="assumed",
        rule_kind="seeded",
        seed="42",
    )
    assert errors(o2) == []


def test_rule_kind_is_deterministic_or_seeded() -> None:
    o = two_sectors()
    with pytest.raises(OntologyError, match="rule kind"):
        o.relation("x", "firms", "banks", capacity=3, weights="assumed", rule_kind="random")


def test_rule_kind_and_seed_belong_to_assumed_relations_only() -> None:
    o = two_sectors()
    o.relation(
        "obs_links", "firms", "banks", capacity=3, weights="observed", rule_kind="seeded", seed="1"
    )
    assert has(errors(o), "obs_links", "only assumed weights take a rule kind")


def test_an_assumed_relation_takes_no_mechanism() -> None:
    o = two_sectors()
    o.relation(
        "assigned",
        "firms",
        "banks",
        capacity=3,
        weights="assumed",
        rule_kind="deterministic",
        mechanism="spending",
    )
    assert has(errors(o), "assigned", "assumed weights take no mechanism")


def test_count_rule_is_recorded_and_round_trips() -> None:
    o = two_sectors()
    back = oio.from_toml(oio.to_toml(o))
    assert back.entries["households"].count_rule == "assumed: four, for the test"
    assert "count_rule" not in oio.to_toml(back).split("[agent_types.firms]")[1].split("[")[0]


# ----------------------------------------------------------------------------- C: pooled links
def test_a_pooled_relation_passes_with_capacity_zero() -> None:
    assert errors(two_sectors()) == []


def test_a_pooled_relation_refuses_a_capacity() -> None:
    o = two_sectors()
    o.relation("market2", "households", "firms", capacity=5, weights="pooled")
    assert has(errors(o), "market2", "a pooled relation stores no edges, so its capacity is 0")


def test_capacity_zero_is_still_refused_elsewhere() -> None:
    o = two_sectors()
    o.relation("observed_links", "firms", "banks", capacity=0, weights="observed")
    assert has(errors(o), "observed_links", "capacity 0 must be at least 1")


def test_a_pooled_relation_takes_no_mechanism() -> None:
    o = two_sectors()
    o.relation("market2", "households", "firms", capacity=0, weights="pooled", mechanism="spending")
    assert has(errors(o), "market2", "pooled weights take no mechanism")


def test_a_pooled_relation_holds_no_edge_quantities() -> None:
    o = two_sectors()
    o.quantity("market", "volume", "signal", unit="eur")
    assert has(errors(o), "market.volume", "a pooled relation stores no edges")


def test_a_departure_is_declared_only_on_a_pooled_flow() -> None:
    o = two_sectors()
    o.flow(
        "inside",
        {"firms.deposits": 1},
        mechanism="spending",
        kind="boundary",
        counterparty=None,
        departure="no reason",
    )
    assert has(errors(o), "inside", "only a flow along a pooled relation declares a departure")


def test_a_pooled_flows_departure_round_trips() -> None:
    o = two_sectors()
    back = oio.from_toml(oio.to_toml(o))
    assert back.entries["purchases"].departure.startswith("buyers pay at budgets")


def test_the_layout_gives_a_pooled_relation_no_edge_slots() -> None:
    lay = Layout.from_ontology(two_sectors())
    assert "market" not in lay.relations
    assert "market" not in lay.capacities
    assert lay.pooled == {"market": ("households", "firms")}
    assert not [f for f in lay.fields if f.holder == "market"]


def test_relation_entries_keep_their_fields() -> None:
    r = two_sectors().entries["market"]
    assert isinstance(r, Relation) and r.weights == "pooled" and r.capacity == 0


def test_the_audit_lists_pooled_relations_as_markets_and_does_not_count_them() -> None:
    """The epidemic has two observed contact relations; a pooled one added beside them must not
    change C2's count and must appear among the mean-field markets."""
    import importlib.util

    import jax
    from builders import REPO, load_example

    from mads_jax.audit import audit

    jax.config.update("jax_enable_x64", True)  # as the model tests do
    spec = importlib.util.spec_from_file_location(
        "sir_model_ext", REPO / "examples/sir_typed_contacts/sir_model.py"
    )
    assert spec is not None and spec.loader is not None
    sir = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sir)
    onto = load_example("sir_typed_contacts").build_ontology(50)
    onto.relation("mixing", "people", "people", capacity=0, weights="pooled")
    a = audit(sir.build_model(onto, select={"transmission": "frequency_dependent"}))
    assert a.departures["mean-field markets"] == ["mixing"]
    assert "mixing" not in a.row["C2"][1].split(";")[0]
    assert "mean-field markets, not counted: ['mixing']" in a.row["C2"][1]
