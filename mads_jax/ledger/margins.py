"""The two margins of a flow along a pooled relation, and the check of their imbalance.

A pooled relation is all-to-all with no stored links, as a market is. A flow along it is
posted by its two margins: what each source pays and what each
destination receives, which a closure returns as ``Margins(paid=..., received=...)``. In
exact arithmetic the two totals agree whenever the flow balances. The journal records their
difference beside the rounding bound of that difference, and ``margin_imbalances`` reads it.
A difference beyond the bound is expected on a flow that declares a departure, since the
departure says why its margins differ, and is a fault on any other flow.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np


class Margins(NamedTuple):
    """What each source of a pooled flow pays and what each destination receives.

    Closures return both margins over all agents, ungated, and the ledger applies departures:
    an agent that has left neither pays nor receives, and the pool shrinks with it. A closure
    that applies alive masks to one margin and not the other is counted twice (the ledger
    shrinks the pool again, so money is destroyed), and ``margin_imbalances`` reports it as a
    fault. Gating both margins does no harm: the live share is then 1.
    """

    paid: Any
    received: Any


@dataclass(frozen=True)
class MarginImbalance:
    """One pooled flow's largest imbalance in a journal, and the rounding bound at that point."""

    flow: str
    worst: float  # the largest |total paid - total received| the journal holds
    bound: float  # the rounding bound where the worst imbalance occurred
    exceeds: bool  # whether the imbalance passes its rounding bound anywhere in the journal
    departure: str  # the flow's declared reason for unequal margins, empty if it has none

    @property
    def fault(self) -> bool:
        """An imbalance beyond rounding on a flow that declares no departure."""
        return self.exceeds and not self.departure


def margin_imbalances(
    templates: Mapping[str, Any], journal: Mapping[str, Any]
) -> dict[str, MarginImbalance]:
    """For each pooled flow the journal records, its imbalance against the rounding bound.

    ``journal`` is what ``ledger.post`` returns, or a trajectory's journal, whose entries carry
    a leading axis of steps (and any batch axes): the worst step is reported.
    """
    out: dict[str, MarginImbalance] = {}
    for name, t in templates.items():
        if not getattr(t, "pooled", False) or f"{name}.imbalance" not in journal:
            continue
        imbalance = np.abs(np.asarray(journal[f"{name}.imbalance"], dtype=np.float64))
        bound = np.broadcast_to(
            np.asarray(journal[f"{name}.bound"], dtype=np.float64), imbalance.shape
        )
        where = int(np.argmax(imbalance)) if imbalance.size else 0
        out[name] = MarginImbalance(
            flow=name,
            worst=float(imbalance.flat[where]) if imbalance.size else 0.0,
            bound=float(bound.flat[where]) if bound.size else 0.0,
            exceeds=bool(np.any(imbalance > bound)),
            departure=t.departure,
        )
    return out


__all__ = ["MarginImbalance", "Margins", "margin_imbalances"]
