"""Regression tests for ontology declaration and check edge cases.

Each test is named after the finding it pins. They were written before the fixes and
seen to fail, then the fixes were made.
"""

from __future__ import annotations

import pytest
from conftest import economy, errors, has, mechanism, warnings

from mads_jax.ontology import Ontology
from mads_jax.ontology import io as oio
from mads_jax.ontology.declarations import Credential, Declaration, Validity, declaration_problems


# --- finding 1: every stock says how it is conserved -----------------------------------------
def test_f1_ungrouped_nonfinancial_stock_is_refused_unless_marked_unconserved() -> None:
    o = economy()
    o.quantity("firms", "inventory", "stock", unit="units")
    o.flow("produce", {"firms.inventory": 1}, mechanism="pricing")
    assert has(errors(o), "firms.inventory", "say how this stock is conserved")

    o = economy()
    o.quantity("firms", "inventory", "stock", unit="units", unconserved=True)
    o.flow("produce", {"firms.inventory": 1}, mechanism="pricing")
    assert errors(o) == []


def test_f1_unconserved_cannot_also_be_financial_or_grouped() -> None:
    o = economy()
    o.quantity("firms", "bonds", "stock", instrument="loan", side="asset", unconserved=True)
    o.quantity("firms", "workers", "stock", unit="persons", unconserved=True)
    o.conserved("labour_force", ["firms.workers"], credential="rank 1")
    e = errors(o)
    assert has(e, "firms.bonds", "cannot be both a financial instrument and unconserved")
    assert has(e, "labour_force", "member firms.workers is marked unconserved")


# --- finding 2: an entry's tier and placement follow from its kind, also after loading -------
def _edited(old: str, new: str) -> Ontology:
    o = economy()
    o.regularity("zipf", credential="rank 2: many countries", reference=1.0)
    o.institution("vat", credential="rank 2: statute", start="2014-01-01", regime="r")
    o.quantity("firms", "workers", "stock", unit="persons")
    o.quantity("firms", "applicants", "stock", unit="persons")
    o.conserved("labour", ["firms.applicants", "firms.workers"], credential="rank 1")
    o.flow("hire", {"firms.applicants": -1, "firms.workers": 1}, mechanism="pricing")
    text = oio.to_toml(o)
    assert old in text, old
    return oio.from_toml(text.replace(old, new, 1))


@pytest.mark.parametrize(
    ("old", "new", "entry"),
    [
        (
            '[regularities.zipf.declaration]\ntier = 2\ncredential = "rank 2: many countries"\n'
            'placement = "validation-target"',
            '[regularities.zipf.declaration]\ntier = 3\ncredential = "rank 2: many countries"\n'
            'placement = "swappable-closure"',
            "zipf",
        ),
        (
            '[institutions.vat.declaration]\ntier = 1\ncredential = "rank 2: statute"\n'
            'placement = "dated-rule"',
            '[institutions.vat.declaration]\ntier = 2\ncredential = "rank 2: statute"\n'
            'placement = "validation-target"',
            "vat",
        ),
        (
            '[mechanisms.credit.declaration]\ntier = 3\ncredential = "rank 3: test source"\n'
            'placement = "swappable-closure"',
            '[mechanisms.credit.declaration]\ntier = 3\ncredential = "rank 3: test source"\n'
            'placement = "mechanism"',
            "credit",
        ),
    ],
)
def test_f2_tier_and_placement_must_match_the_entry_kind(old: str, new: str, entry: str) -> None:
    assert has(errors(_edited(old, new)), entry, "must have")


def test_f2_conserved_group_cannot_be_moved_off_tier_0() -> None:
    old = (
        '[conserved.labour.declaration]\ntier = 0\ncredential = "rank 1"\n'
        'placement = "hard-constraint"\nledger = "none: an identity"\n'
    )
    new = (
        '[conserved.labour.declaration]\ntier = 1\ncredential = "rank 2: x"\n'
        'placement = "dated-rule"\nledger = "none: an identity"\n\n'
        '[conserved.labour.declaration.validity]\nstart = "2020-01-01"\nregime = "r"\n'
    )
    assert has(errors(_edited(old, new)), "labour", "must have tier 0")


# --- finding 3: an unresolved ledger id is reported when no register is supplied -------------
def test_f3_tier_2_mechanism_without_a_register_warns() -> None:
    o = Ontology("t")
    o.agent_type("a", capacity=1)
    o.quantity("a", "x", "signal")
    mechanism(o, "m", tier=2, ledger="OL-999", sets=["a.x"])
    o.observation("p", reads=["a.x"], credential="rank 1", tier=0)
    o.opening("synthetic")
    assert errors(o) == []
    assert has(warnings(o), "m", "not resolved: no register was supplied")


# --- finding 5: an ontology that passes its checks also round-trips --------------------------
def test_f5_empty_opening_description_round_trips() -> None:
    o = economy()
    o.opening_provenance = None
    o.opening("")
    back = oio.from_toml(oio.to_toml(o))
    assert oio.content_hash(back) == oio.content_hash(o)


def test_f5_empty_required_strings_round_trip() -> None:
    o = economy()
    o.exogenous_input("policy_rate", source="", vintage="")
    back = oio.from_toml(oio.to_toml(o))
    assert back.entries["policy_rate"] == o.entries["policy_rate"]


# --- finding 6: equal content gives an equal hash --------------------------------------------
def test_f6_integer_and_float_reference_hash_equally() -> None:
    a, b = economy(), economy()
    a.regularity("zipf", credential="rank 2: s", reference=1)
    b.regularity("zipf", credential="rank 2: s", reference=1.0)
    assert oio.content_hash(a) == oio.content_hash(b)


# --- finding 7: a boolean is not a coefficient -----------------------------------------------
def test_f7_boolean_coefficient_refused() -> None:
    o = economy()
    o.flow("odd", {"src.loans": True, "dst.debt": 1}, mechanism="credit", relation="lending")
    assert has(errors(o), "odd", "not a finite nonzero number")


# --- finding 8: ISO calendar dates only ------------------------------------------------------
@pytest.mark.parametrize("date", ["2020-W11-2", "2020-077", "20200317"])
def test_f8_week_and_ordinal_dates_refused(date: str) -> None:
    d = Declaration(1, Credential(2, "s"), "dated-rule", validity=Validity(date, "r"))
    assert any("not an ISO 8601 calendar date" in p for p in declaration_problems(d))


# --- finding 9: prose may be recorded on every tiered component ------------------------------
def test_f9_institution_regularity_observation_record_prose() -> None:
    o = economy()
    o.institution(
        "vat",
        credential="rank 2: statute",
        start="2014-01-01",
        regime="r",
        generative_process="g",
        consequences="c",
    )
    o.regularity("zipf", credential="rank 2: s", generative_process="g", consequences="c")
    o.observation("gdp", reads=["firms.deposits"], credential="rank 1", tier=0, consequences="c")
    back = oio.from_toml(oio.to_toml(o))
    for name in ("vat", "zipf", "gdp"):
        assert back.entries[name] == o.entries[name]
    assert o.entries["vat"].declaration.generative_process == "g"  # type: ignore[union-attr]
