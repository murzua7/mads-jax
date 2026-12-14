"""TOML round trips, the content hash, and refusals on load."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import economy, mechanism
from hypothesis import given, settings
from hypothesis import strategies as st

from mads_jax import OntologyError
from mads_jax.ontology import Ontology
from mads_jax.ontology import io as oio

EXAMPLES = ["sir_typed_contacts", "opinion_dynamics"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_round_trip_with_identical_hash(
    name: str, example: Callable[[str], Ontology]
) -> None:
    o = example(name)
    back = oio.from_toml(oio.to_toml(o))
    assert oio.canonical(back) == oio.canonical(o)
    assert oio.content_hash(back) == oio.content_hash(o)
    assert back.issues() == o.issues()


def test_economy_round_trips() -> None:
    o = economy()
    back = oio.from_toml(oio.to_toml(o))
    assert oio.content_hash(back) == oio.content_hash(o)
    assert back.issues() == []


def test_save_and_load(tmp_path: Path) -> None:
    o = economy()
    path = tmp_path / "economy.toml"
    h = oio.save(o, path)
    assert h == oio.content_hash(o)
    assert oio.content_hash(oio.load(path)) == h


def test_hash_follows_content() -> None:
    a, b = economy(), economy()
    assert oio.content_hash(a) == oio.content_hash(b)
    b.quantity("firms", "markup", "signal")
    assert oio.content_hash(a) != oio.content_hash(b)


def test_register_and_declaration_survive_the_round_trip() -> None:
    o = Ontology("t", register={"OL-003", "OL-001"})
    o.agent_type("a", capacity=1)
    o.quantity("a", "x", "signal")
    mechanism(o, "m", tier=2, ledger="OL-003", sets=["a.x"])
    o.institution("rule", credential="rank 2: statute", start="2021-01-01", regime="r")
    back = oio.from_toml(oio.to_toml(o))
    assert back.register == frozenset({"OL-001", "OL-003"})
    assert back.entries["m"] == o.entries["m"]
    assert back.entries["rule"] == o.entries["rule"]


def test_scored_false_is_kept() -> None:
    o = economy()
    o.observation("diagnostic", reads=["firms.debt"], credential="rank 1", tier=0, scored=False)
    back = oio.from_toml(oio.to_toml(o))
    assert back.entries["diagnostic"] == o.entries["diagnostic"]


@settings(max_examples=30)
@given(order=st.permutations(range(4)))
def test_declaration_order_does_not_change_the_hash(order: list[int]) -> None:
    def build(seq: list[int]) -> Ontology:
        o = Ontology("perm")
        o.agent_type("people", capacity=2)
        steps = [
            lambda: o.quantity("people", "s", "stock", unit="p"),
            lambda: o.quantity("people", "i", "stock", unit="p"),
            lambda: o.conserved("pop", ["people.i", "people.s"], credential="rank 1"),
            lambda: mechanism(o, "m"),
        ]
        for k in seq:
            steps[k]()
        o.flow("f", {"people.i": 1, "people.s": -1}, mechanism="m")
        return o

    assert oio.content_hash(build(order)) == oio.content_hash(build([0, 1, 2, 3]))


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda t: t.replace("schema_version = 1", "schema_version = 2"), "schema_version 2"),
        (lambda t: t + "\n[gadgets.x]\nk = 1\n", "unknown section"),
        (
            lambda t: t.replace('kind = "signal"', 'kind = "signal"\ncolour = "red"'),
            "unknown field",
        ),
        (
            lambda t: t.replace('[quantities."firms.price"]', '[quantities."firms.cost"]'),
            "does not match",
        ),
        (lambda t: t + "\n[[[", "not valid TOML"),
    ],
)
def test_load_refuses(mutate: Callable[[str], str], fragment: str) -> None:
    text = mutate(oio.to_toml(economy()))
    with pytest.raises(OntologyError, match=fragment):
        oio.from_toml(text)
