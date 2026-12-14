"""Operations on a relation's edges.

A relation is a fixed list of edge slots. Slot e joins source agent ``src[e]`` to
destination agent ``dst[e]``, carries a weight ``weight[e]``, and counts only when
``active[e]`` is 1. Every operation multiplies by weight times active, so an
inactive slot contributes nothing, and a relation whose links change during a run
only has to move its active mask and weights.

``Edges`` holds those arrays for one relation. The model builds one for each
relation a phase reads and hands it to the phase as ``q.rel.<name>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mads_jax.smooth import choice_segment, guard

Array = Any


def _expand(v: Array, ndim: int) -> Array:
    return v.reshape(v.shape + (1,) * (ndim - 1))


@dataclass(frozen=True)
class Edges:
    """The edge arrays of one relation, and the sizes of its two agent types."""

    name: str
    src: Array  # int32, (E,)
    dst: Array  # int32, (E,)
    weight: Array  # float, (E,)
    active: Array  # float 0/1, (E,)
    n_src: int
    n_dst: int

    @property
    def strength(self) -> Array:
        """weight times active, the factor every operation applies to an edge."""
        return self.weight * self.active

    def push(self, x_src: Array) -> Array:
        """For each destination agent, the sum over its incoming edges of strength * x[src].

        Use for exposure along a relation: infected contacts met, orders received from
        buyers, deposits held at a bank.
        """
        x_src = jnp.asarray(x_src)
        values = _expand(self.strength, x_src.ndim) * x_src[self.src]
        return jax.ops.segment_sum(values, self.dst, num_segments=self.n_dst)

    def pull(self, x_dst: Array) -> Array:
        """For each source agent, the sum over its outgoing edges of strength * x[dst]."""
        x_dst = jnp.asarray(x_dst)
        values = _expand(self.strength, x_dst.ndim) * x_dst[self.dst]
        return jax.ops.segment_sum(values, self.src, num_segments=self.n_src)

    def sum_at_dst(self, edge_values: Array) -> Array:
        """For each destination agent, the sum over its incoming edges of strength * value."""
        edge_values = jnp.asarray(edge_values)
        values = _expand(self.strength, edge_values.ndim) * edge_values
        return jax.ops.segment_sum(values, self.dst, num_segments=self.n_dst)

    def sum_at_src(self, edge_values: Array) -> Array:
        """For each source agent, the sum over its outgoing edges of strength * value."""
        edge_values = jnp.asarray(edge_values)
        values = _expand(self.strength, edge_values.ndim) * edge_values
        return jax.ops.segment_sum(values, self.src, num_segments=self.n_src)

    def flow_out(self, edge_amounts: Array) -> Array:
        """The total a flow of these per-edge amounts moves out of each source agent.

        The ledger posts a flow on active edges only, unscaled by weight, so this sums
        ``active * amount``, not ``strength * amount``. Use it to bound what a source pays out,
        such as a firm's wage bill over its employment links.
        """
        values = _expand(self.active, jnp.ndim(edge_amounts)) * jnp.asarray(edge_amounts)
        return jax.ops.segment_sum(values, self.src, num_segments=self.n_src)

    def flow_in(self, edge_amounts: Array) -> Array:
        """The total a flow of these per-edge amounts moves into each destination agent,
        summed as the ledger posts it (active edges only, unscaled by weight)."""
        values = _expand(self.active, jnp.ndim(edge_amounts)) * jnp.asarray(edge_amounts)
        return jax.ops.segment_sum(values, self.dst, num_segments=self.n_dst)

    def at_src(self, x_src: Array) -> Array:
        """Each edge's value of a source-agent quantity."""
        return jnp.asarray(x_src)[self.src]

    def at_dst(self, x_dst: Array) -> Array:
        """Each edge's value of a destination-agent quantity."""
        return jnp.asarray(x_dst)[self.dst]

    def in_strength(self) -> Array:
        """Each destination agent's total incoming strength."""
        return jax.ops.segment_sum(self.strength, self.dst, num_segments=self.n_dst)

    def out_strength(self) -> Array:
        """Each source agent's total outgoing strength."""
        return jax.ops.segment_sum(self.strength, self.src, num_segments=self.n_src)

    def mean_in(self, x_src: Array) -> Array:
        """The strength-weighted mean of x[src] over each destination's incoming edges.

        A destination with no active incoming edge gets 0.
        """
        total = self.push(x_src)
        s = self.in_strength()
        safe = guard(
            "mean_in_divisor", s, "a destination with no active incoming edge divides by 1"
        )
        return total / _expand(safe, total.ndim)

    def share_out(self, site: str, scores: Array, tau: Array) -> Array:
        """Each edge's share of its source agent's total, a logit over the source's active edges.

        Use to split what a source agent has across its links, such as a bank's new
        lending over the firms linked to it. Multiply by ``at_src(total)`` to get each
        edge's amount, which is then a flow along the relation. The shares are a named
        stand-in, ``choice_segment``.
        """
        return choice_segment(site, scores, self.src, self.active, tau, self.n_src)


__all__ = ["Edges"]
