"""Smooth ranking and sorting along the last axis.

Order matters in markets with priority: the highest bidder is served first, the
best-paid vacancy is filled first, the cheapest seller sells out first. The exact
operations are piecewise constant (ranks) or permutation-valued (sorting), and
these stand-ins replace them with continuous ones. Both cost memory in n^2 for n
agents, so use them for groups of up to a few thousand, or sort within groups.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mads_jax.smooth._core import Array, StandIn, check_positive, finish, is_exact, named, register


def _rank(x: Array, tau: Array, exact_mode: bool) -> Array:
    x = jnp.asarray(x)
    d = x[..., :, None] - x[..., None, :]
    soft = jnp.sum(jax.nn.sigmoid(d / tau), axis=-1) - 0.5
    hard = jnp.sum(d > 0, axis=-1) + 0.5 * (jnp.sum(d == 0, axis=-1) - 1)
    return finish(hard.astype(soft.dtype), soft, exact_mode)


def rank(site: str, x: Array, tau: Array) -> Array:
    """Smooth ascending rank from 0, the sum over others of sigmoid((x_i - x_j) / tau).

    Use when: a rule depends on an agent's position in a queue, such as a seller
    serving buyers in order of their bids, or a firm hiring the best-ranked
    applicants first.
    Why: each pairwise comparison is a logistic step, so the rank moves smoothly as
    values pass each other. Ties share the middle rank, as in the exact convention
    used here (half a place for each tied rival).
    """
    check_positive(tau, "tau")
    return named("rank", site, _rank)(x, tau, exact_mode=is_exact())


register(
    "rank", StandIn("order", "rank among the others", "a tie", None, "either", False, "exponential")
)


def _sort(s: Array, tau: Array, exact_mode: bool) -> Array:
    s = jnp.asarray(s)
    n = s.shape[-1]
    a = jnp.abs(s[..., :, None] - s[..., None, :])
    b = jnp.sum(a, axis=-1)
    scale = (n + 1 - 2 * jnp.arange(1, n + 1)).astype(s.dtype)
    logits = scale[:, None] * s[..., None, :] - b[..., None, :]
    p = jax.nn.softmax(logits / tau, axis=-1)
    soft = jnp.einsum("...ij,...j->...i", p, s)
    return finish(-jnp.sort(-s, axis=-1), soft, exact_mode)


def sort(site: str, s: Array, tau: Array) -> Array:
    """Smooth descending sort by the NeuralSort relaxation (Grover et al. 2019).

    Use when: a quantity depends on order statistics, such as the price of the
    marginal unit in a merit-order market, or the k-th highest bid, or when agents
    are matched in order of a score.
    Why: each sorted entry is a weighted average of the inputs, with weights from a
    relaxed permutation matrix whose rows are softmaxes, so it stays within the
    range of the inputs and becomes the exact sort as tau falls.
    """
    check_positive(tau, "tau")
    return named("sort", site, _sort)(s, tau, exact_mode=is_exact())


register("sort", StandIn("order", "descending sort", "a tie", None, "either", False, "exponential"))

__all__ = ["rank", "sort"]
