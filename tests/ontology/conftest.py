"""Fixtures and issue helpers for the ontology tests. The builders live in tests/builders.py."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from builders import CONSEQUENCES, GENERATIVE, REPO, economy, load_example, mechanism

from mads_jax.ontology import Issue, Ontology

__all__ = [
    "CONSEQUENCES",
    "GENERATIVE",
    "REPO",
    "economy",
    "errors",
    "has",
    "mechanism",
    "warnings",
]


def errors(onto: Ontology) -> list[Issue]:
    return [i for i in onto.issues() if i.severity == "error"]


def warnings(onto: Ontology) -> list[Issue]:
    return [i for i in onto.issues() if i.severity == "warning"]


def has(issues: list[Issue], entry: str, fragment: str) -> bool:
    return any(i.entry == entry and fragment in i.message for i in issues)


@pytest.fixture
def example() -> Callable[[str], Ontology]:
    def build(name: str) -> Ontology:
        onto: Ontology = load_example(name).build_ontology()
        return onto

    return build
