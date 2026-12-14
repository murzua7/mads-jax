"""Applying postings to a state, functionally.

``post`` takes the amounts of any number of flows and returns a new state with
every leg applied, plus a journal of each flow's gross amount (the sum of absolute
values posted) and its signed sum, ``<flow>.net``, so that an audit can tell which
way a flow moved. All postings read
the same input state, so their order does not matter. It is a pure function of
arrays and works under ``jit``, ``vmap`` and ``grad``.

Masks gate every posting. A flow within one agent posts nothing for a slot whose
alive mask is 0. A flow along a relation posts nothing on an inactive edge, nor
on an edge whose source or destination agent is not alive, so a departed agent
can never receive or pay.

A flow along a pooled relation arrives as ``Margins(paid, received)``. Each margin
is gated by its own side's alive mask, and the pool shrinks with a departed agent:
each side is scaled by the live share of the other side's gross volume. A closure
that computes one margin from the other without gating, such as received from
every payer's amount, can then neither create nor destroy money.
With every agent alive nothing is scaled, and at zero gross volume the share is 1.
The journal records, beside the gross amount paid, the signed totals of the two
margins as posted, ``<flow>.paid`` and ``<flow>.received``, ``<flow>.imbalance``
(the total paid minus the total received) and ``<flow>.bound`` (the rounding bound
of that difference), so that an imbalance can be told from rounding (design
section 17). ``journal_keys`` lists a flow's keys; a roll opens each step's journal at
zero under all of them, so a flow no closure posts reads zero under the same keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from mads_jax._errors import LedgerError
from mads_jax.core.layout import ACTIVE, ALIVE, DST, SRC, Layout, State
from mads_jax.ledger.balance import rounding_bound
from mads_jax.ledger.margins import Margins
from mads_jax.ledger.templates import Template

Array = Any


def _expand(mask: Array, ndim: int) -> Array:
    return mask.reshape(mask.shape + (1,) * (ndim - 1))


def _alive(state: State, agent_type: str) -> Array | None:
    return state["agents"][agent_type].get(ALIVE)


_SIDE = {"src": "paid", "dst": "received"}  # which margin a pooled flow's leg posts


def _live_share(amount: Array, mask: Array | None) -> Array | float:
    """The live agents' share of one margin's gross volume. It is exactly 1 when no agent of
    that side has left, so nothing changes, and 1 at zero volume, where no share is defined: there
    the value is right (nothing flows) but the derivative counts the departed agents' share."""
    if mask is None:
        return 1.0
    weight = jnp.abs(amount)
    gross = jnp.sum(weight)
    live = jnp.sum(weight * _expand(mask, amount.ndim))
    some = gross > 0.0
    share = jnp.where(some, live / jnp.where(some, gross, 1.0), 1.0)
    return jnp.where(jnp.all(mask == 1.0), 1.0, share)


def journal_keys(flow: str, template: Template) -> tuple[str, ...]:
    """The journal's keys for one flow: those ``post`` writes when the flow is posted, and those
    a roll opens at zero each step, so that a flow no closure posts reads zero under the same
    keys."""
    if template.pooled:
        return (flow, *(f"{flow}.{k}" for k in ("paid", "received", "imbalance", "bound")))
    return (flow, f"{flow}.net")


def post(
    layout: Layout,
    templates: Mapping[str, Template],
    state: State,
    statics: State,
    amounts: Mapping[str, Array],
) -> tuple[State, dict[str, Array]]:
    """Apply every flow in ``amounts``. Returns (new state, {flow: gross amount posted})."""
    deltas: dict[tuple[str, str, str], Array] = {}
    journal: dict[str, Array] = {}

    def add(key: tuple[str, str, str], value: Array) -> None:
        deltas[key] = value if key not in deltas else deltas[key] + value

    def gated(amount: Array, agent_type: str) -> Array:
        mask = _alive(state, agent_type)
        return amount if mask is None else amount * _expand(mask, amount.ndim)

    for flow, raw in amounts.items():
        t = templates.get(flow)
        if t is None:
            raise LedgerError(f"no flow named {flow!r} in this model's ontology")
        if t.pooled:
            if not isinstance(raw, Margins):
                raise LedgerError(
                    f"flow {flow} runs along the pooled relation {t.relation}, so its amount is "
                    f"Margins(paid=<{t.amount_shape}>, received=<{t.received_shape}>), "
                    "not one array"
                )
            src_type, dst_type = layout.pooled[str(t.relation)]
            sides: dict[str, Array] = {}
            share: dict[str, Array | float] = {}
            for side, value, want, typ in (
                ("paid", raw.paid, t.amount_shape, src_type),
                ("received", raw.received, t.received_shape, dst_type),
            ):
                arr = jnp.asarray(value, dtype=jnp.float64)
                if tuple(arr.shape) != want:
                    raise LedgerError(
                        f"flow {flow}: {side} has shape {tuple(arr.shape)}, "
                        f"the template needs {want}"
                    )
                sides[side] = gated(arr, typ)
                share[side] = _live_share(arr, _alive(state, typ))
            # the pool shrinks with a departed agent on either side
            sides = {
                "paid": sides["paid"] * share["received"],
                "received": sides["received"] * share["paid"],
            }
            for leg in t.legs:
                add(("agents", leg.holder, leg.quantity), leg.coef * sides[_SIDE[leg.target]])
            paid, received = sides["paid"], sides["received"]
            magnitude = jnp.sum(jnp.abs(paid)) + jnp.sum(jnp.abs(received))
            journal[flow] = jax.lax.stop_gradient(jnp.sum(jnp.abs(paid)))
            journal[f"{flow}.paid"] = jax.lax.stop_gradient(jnp.sum(paid))
            journal[f"{flow}.received"] = jax.lax.stop_gradient(jnp.sum(received))
            journal[f"{flow}.imbalance"] = jax.lax.stop_gradient(jnp.sum(paid) - jnp.sum(received))
            journal[f"{flow}.bound"] = jax.lax.stop_gradient(
                rounding_bound(magnitude, int(paid.size + received.size))
            )
            continue
        amount = jnp.asarray(raw, dtype=jnp.float64)
        if tuple(amount.shape) != t.amount_shape:
            raise LedgerError(
                f"flow {flow}: amount has shape {tuple(amount.shape)}, the template needs "
                f"{t.amount_shape}"
            )
        if t.relation is None:
            within = gated(amount, t.holder)
            for leg in t.legs:
                add(("agents", leg.holder, leg.quantity), leg.coef * within)
            journal[flow] = jax.lax.stop_gradient(jnp.sum(jnp.abs(within)))
            journal[f"{flow}.net"] = jax.lax.stop_gradient(jnp.sum(within))
        else:
            src_type, dst_type = layout.relations[t.relation]
            src = statics["relations"][t.relation][SRC]
            dst = statics["relations"][t.relation][DST]
            gate = state["relations"][t.relation][ACTIVE]
            for typ, idx in ((src_type, src), (dst_type, dst)):
                alive = _alive(state, typ)
                if alive is not None:
                    gate = gate * alive[idx]
            along = amount * _expand(gate, amount.ndim)
            for leg in t.legs:
                value = leg.coef * along
                if leg.target == "edge":
                    add(("relations", t.relation, leg.quantity), value)
                else:
                    idx, typ = (src, src_type) if leg.target == "src" else (dst, dst_type)
                    summed = jax.ops.segment_sum(value, idx, num_segments=layout.capacities[typ])
                    add(("agents", leg.holder, leg.quantity), summed)
            journal[flow] = jax.lax.stop_gradient(jnp.sum(jnp.abs(along)))
            journal[f"{flow}.net"] = jax.lax.stop_gradient(jnp.sum(along))

    # Copy only what changes, so other parts of the state (a model's aggregates) pass through.
    new: State = dict(state)
    for (section, holder, quantity), delta in deltas.items():
        if new[section] is state[section]:
            new[section] = dict(state[section])
        if new[section][holder] is state[section][holder]:
            new[section][holder] = dict(state[section][holder])
        new[section][holder][quantity] = state[section][holder][quantity] + delta
    return new, journal


__all__ = ["journal_keys", "post"]
