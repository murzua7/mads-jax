"""The tier rules, one minimal failing declaration per rule."""

from __future__ import annotations

import pytest

from mads_jax.ontology.declarations import (
    CONSEQUENCES_MIN,
    GENERATIVE_PROCESS_MIN,
    Credential,
    Declaration,
    Validity,
    declaration_problems,
)


def decl(tier: int, rank: int, placement: str, **kw: object) -> Declaration:
    source = kw.pop("source", "a source")
    return Declaration(tier, Credential(rank, str(source)), placement, **kw)  # type: ignore[arg-type]


def problems(d: Declaration, **kw: object) -> str:
    return " | ".join(declaration_problems(d, **kw))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "rank", "source"),
    [
        ("rank 1", 1, ""),
        ("rank 2: Decree 2020-260", 2, "Decree 2020-260"),
        ("Rank 4, one study", 4, "one study"),
    ],
)
def test_credential_parses(text: str, rank: int, source: str) -> None:
    c = Credential.parse(text)
    assert (c.rank, c.source) == (rank, source)
    assert Credential.parse(str(c)) == c


@pytest.mark.parametrize("text", ["rank 5: x", "tier 1", "", "rank: 2"])
def test_credential_refuses_other_shapes(text: str) -> None:
    with pytest.raises(ValueError):
        Credential.parse(text)


def test_consistent_declarations_have_no_problems() -> None:
    assert problems(decl(0, 1, "hard-constraint", source="")) == ""
    v = Validity("2020-03-17", "lockdown-1", "2020-05-11")
    assert problems(decl(1, 2, "dated-rule", validity=v)) == ""
    assert problems(decl(2, 3, "validation-target")) == ""
    assert problems(decl(2, 3, "mechanism", ledger="OL-004"), register=frozenset({"OL-004"})) == ""
    assert problems(decl(3, 4, "swappable-closure")) == ""


def test_tier_0_needs_rank_1_and_a_hard_constraint() -> None:
    assert "tier 0 needs credential rank 1" in problems(decl(0, 2, "hard-constraint"))
    assert "tier 0 needs placement hard-constraint" in problems(decl(0, 1, "dated-rule"))


def test_tier_1_needs_rank_2_a_dated_rule_and_a_validity() -> None:
    v = Validity("2020-01-01", "r")
    assert "rank 2 or better" in problems(decl(1, 3, "dated-rule", validity=v))
    assert "placement dated-rule" in problems(decl(1, 2, "hard-constraint", validity=v))
    assert "tier 1 needs a validity" in problems(decl(1, 2, "dated-rule"))


@pytest.mark.parametrize(
    ("validity", "fragment"),
    [
        (Validity("17/03/2020", "r"), "not an ISO 8601 calendar date"),
        (Validity("2020-05-11", "r", "2020-03-17"), "ends (2020-03-17) before it starts"),
        (Validity("2020-03-17", "  "), "empty regime"),
    ],
)
def test_validity_problems(validity: Validity, fragment: str) -> None:
    assert fragment in problems(decl(1, 2, "dated-rule", validity=validity))


def test_tier_2_mechanism_needs_a_ledger_id_that_resolves_when_a_register_is_given() -> None:
    assert "needs a ledger id" in problems(decl(2, 3, "mechanism"))
    d = decl(2, 3, "mechanism", ledger="OL-099")
    assert problems(d) == ""  # no register here: the ontology check warns instead (finding 3)
    assert "does not resolve" in problems(d, register=frozenset({"OL-001"}))


def test_rank_4_never_supports_a_constraint_or_a_dated_rule() -> None:
    assert "rank 4 cannot support placement hard-constraint" in problems(
        decl(3, 4, "hard-constraint")
    )
    v = Validity("2020-01-01", "r")
    assert "rank 4 cannot support placement dated-rule" in problems(
        decl(3, 4, "dated-rule", validity=v)
    )


def test_ranks_2_to_4_need_a_source() -> None:
    assert "needs a source" in problems(decl(3, 3, "swappable-closure", source=""))


def test_ledger_field_grammar() -> None:
    assert "neither an id" in problems(decl(3, 3, "swappable-closure", ledger="OL-1"))
    assert "neither an id" in problems(decl(3, 3, "swappable-closure", ledger="none:"))


def test_unknown_placement_and_tier() -> None:
    assert "placement 'closure'" in problems(decl(3, 3, "closure"))
    assert "tier 7" in problems(decl(7, 3, "swappable-closure"))


def test_prose_minima_when_required() -> None:
    short = decl(3, 3, "swappable-closure", generative_process="g", consequences="c")
    text = problems(short, needs_prose=True)
    assert f"at least {GENERATIVE_PROCESS_MIN}" in text
    assert f"at least {CONSEQUENCES_MIN}" in text
    assert problems(short) == ""
