"""Shared builders for every test folder: a small valid economy and the example loader.

Importable as ``builders`` because pyproject.toml puts ``tests`` on pytest's path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from mads_jax.ontology import Ontology

REPO = Path(__file__).resolve().parents[1]

GENERATIVE = (
    "Banks lend to firms that ask for credit when the expected return on the loan covers its "
    "risk, and firms repay out of their deposits. The pattern holds while banks price risk from "
    "firms' balance sheets and no rationing rule overrides their lending decisions."
)
CONSEQUENCES = (
    "Opens a credit loop: lending raises firms' deposits and spending. Damped by repayment and "
    "by banks' capital limits on new lending."
)


def mechanism(onto: Ontology, name: str, **kw: object) -> None:
    onto.mechanism(
        name,
        closures=kw.pop("closures", ["only"]),  # type: ignore[arg-type]
        credential=kw.pop("credential", "rank 3: test source"),  # type: ignore[arg-type]
        generative_process=GENERATIVE,
        consequences=CONSEQUENCES,
        **kw,  # type: ignore[arg-type]
    )


def economy() -> Ontology:
    """Banks lend to firms along a relation whose links change during the run.

    Credit creation, a write-off and a recovery payment are each one flow, and
    each balances by the instrument rule.
    """
    o = Ontology("tiny-economy")
    o.agent_type("banks", capacity=2)
    o.agent_type("firms", capacity=5)
    o.quantity("banks", "loans", "stock", unit="eur", instrument="loan", side="asset")
    o.quantity("firms", "debt", "stock", unit="eur", instrument="loan", side="liability")
    o.quantity("firms", "deposits", "stock", unit="eur", instrument="deposit", side="asset")
    o.quantity(
        "banks", "deposit_liabilities", "stock", unit="eur", instrument="deposit", side="liability"
    )
    o.quantity("firms", "price", "signal", unit="eur per unit")
    o.relation("lending", "banks", "firms", capacity=5, weights="state", mechanism="credit")
    mechanism(o, "credit")
    mechanism(o, "pricing", sets=["firms.price"])
    o.flow(
        "origination",
        {"src.loans": 1, "dst.debt": 1, "dst.deposits": 1, "src.deposit_liabilities": 1},
        mechanism="credit",
        relation="lending",
    )
    o.flow("write_off", {"src.loans": -1, "dst.debt": -1}, mechanism="credit", relation="lending")
    o.flow(
        "recovery",
        {"dst.deposits": -1, "src.deposit_liabilities": -1},
        mechanism="credit",
        relation="lending",
    )
    o.observation("total_credit", reads=["banks.loans"], credential="rank 1: definition", tier=0)
    o.opening("synthetic balance sheets", sources=["synthetic"])
    return o


def load_example(name: str) -> ModuleType:
    path = REPO / "examples" / name / "ontology.py"
    spec = importlib.util.spec_from_file_location(f"example_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
