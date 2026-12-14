"""Smooth choice among options: the share of each option, in place of a one-hot argmax.

The exact operation picks the best option, a one-hot vector at the argmax. Every
stand-in here returns shares that are non-negative and sum to one along the axis,
so they can split a quantity (a household's spending, a worker's applications)
across options without creating or losing any of it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax.smooth._core import Array, StandIn, check_positive, finish, is_exact, named, register


def _one_hot(x: Array, axis: int) -> Array:
    n = x.shape[axis]
    hot = jax.nn.one_hot(jnp.argmax(x, axis=axis), n, dtype=jnp.result_type(x))
    return jnp.moveaxis(hot, -1, axis)


def _choice_logit(u: Array, tau: Array, axis: int, exact_mode: bool) -> Array:
    u = jnp.asarray(u)
    return finish(_one_hot(u, axis), jax.nn.softmax(u / tau, axis=axis), exact_mode)


def choice_logit(site: str, utilities: Array, tau: Array, axis: int = -1) -> Array:
    """Softmax shares, the multinomial logit: share_i proportional to exp(u_i / tau).

    Use when: agents choose among options and their choices vary for reasons the
    model does not track, such as households spreading demand across sellers by
    price and taste, or workers applying across firms by wage.
    Why: it is exactly the random-utility model with Gumbel taste shocks of scale
    tau, the workhorse of discrete-choice economics, so tau has a behavioural
    meaning and not only a numerical one. Every option keeps a positive share,
    which keeps gradients alive but means no option is ever fully dropped.
    """
    check_positive(tau, "tau")
    return named("choice_logit", site, _choice_logit, static=("axis",))(
        utilities, tau, axis=axis, exact_mode=is_exact()
    )


register(
    "choice_logit",
    StandIn("choice", "one-hot argmax", "a tie for best", None, "inside", False, "exponential"),
)


def _sparsemax_last(z: Array) -> Array:
    # Sparsemax is unchanged by adding a constant, so subtract the largest entry first.
    # Equal inputs then become exact zeros, and large scales lose no precision.
    z = z - jax.lax.stop_gradient(jnp.max(z, axis=-1, keepdims=True))
    n = z.shape[-1]
    zs = -jnp.sort(-z, axis=-1)
    k = jnp.arange(1, n + 1, dtype=z.dtype)
    cum = jnp.cumsum(zs, axis=-1)
    support = (1.0 + k * zs) > cum
    k_z = jnp.sum(support, axis=-1, keepdims=True)
    tau_z = (jnp.take_along_axis(cum, k_z.astype(jnp.int32) - 1, axis=-1) - 1.0) / k_z
    return jnp.maximum(z - tau_z, 0.0)


def _choice_sparse(u: Array, tau: Array, axis: int, exact_mode: bool) -> Array:
    u = jnp.asarray(u)
    soft = jnp.moveaxis(_sparsemax_last(jnp.moveaxis(u / tau, axis, -1)), -1, axis)
    return finish(_one_hot(u, axis), soft, exact_mode)


def choice_sparse(site: str, utilities: Array, tau: Array, axis: int = -1) -> Array:
    """Sparsemax shares (Martins and Astudillo 2016): the Euclidean projection of u / tau
    onto the simplex, which gives clearly worse options a share of exactly zero.

    Use when: most options should get nothing, such as a household that buys from
    a handful of the hundreds of sellers it could reach, or a bank that lends to a
    few of many applicants.
    Why: shares outside the support are exactly zero, so the model keeps a sparse
    network of links instead of a dense web of tiny ones, while staying piecewise
    linear and differentiable almost everywhere. An option with zero share gets no
    gradient, so the optimiser cannot learn that it was close. When the best option
    leads the second by at least tau, the shares are exactly the one-hot argmax.
    """
    check_positive(tau, "tau")
    return named("choice_sparse", site, _choice_sparse, static=("axis",))(
        utilities, tau, axis=axis, exact_mode=is_exact()
    )


register(
    "choice_sparse",
    StandIn("choice", "one-hot argmax", "a tie for best", None, "inside", True, "none"),
)


def _choice_gumbel(logits: Array, tau: Array, key: Array, axis: int, exact_mode: bool) -> Array:
    logits = jnp.asarray(logits)
    u = jax.random.uniform(
        key,
        logits.shape,
        dtype=jnp.result_type(logits),
        minval=np.finfo(np.dtype(logits.dtype)).tiny,
    )
    noisy = logits - jnp.log(-jnp.log(u))
    return finish(_one_hot(noisy, axis), jax.nn.softmax(noisy / tau, axis=axis), exact_mode)


def choice_gumbel(site: str, logits: Array, tau: Array, key: Array, axis: int = -1) -> Array:
    """A Gumbel-softmax sample (Jang, Gu and Poole 2017; Maddison, Mnih and Teh 2017):
    a smooth, random one-hot draw from the logit choice probabilities.

    Use when: each agent must make one actual, random discrete choice, not hold
    fractional shares, such as a worker accepting exactly one of several offers, or
    a firm picking one supplier, and the draws must stay differentiable.
    Why: as tau falls the sample approaches a one-hot draw from softmax(logits),
    and in exact mode the forward pass is exactly one-hot with smooth gradients
    behind it (the straight-through estimator). Its gradients are biased, and noisy
    from draw to draw, so average over draws or seeds.
    """
    check_positive(tau, "tau")
    return named("choice_gumbel", site, _choice_gumbel, static=("axis",))(
        logits, tau, key, axis=axis, exact_mode=is_exact()
    )


register(
    "choice_gumbel",
    StandIn(
        "choice",
        "one-hot argmax of noisy logits",
        "a tie for best",
        None,
        "inside",
        False,
        "exponential",
    ),
)


def _choice_segment(
    scores: Array, groups: Array, mask: Array, tau: Array, n_groups: int, exact_mode: bool
) -> Array:
    scores = jnp.asarray(scores)
    mask = jnp.asarray(mask, dtype=scores.dtype)
    masked = jnp.where(mask > 0, scores, -jnp.inf)
    top = jax.ops.segment_max(masked, groups, num_segments=n_groups)
    top = jnp.where(jnp.isfinite(top), top, 0.0)
    shifted = jnp.where(mask > 0, (scores - jax.lax.stop_gradient(top[groups])) / tau, -jnp.inf)
    weights = jnp.exp(shifted)
    total = jax.ops.segment_sum(weights, groups, num_segments=n_groups)
    soft = weights / jnp.where(total > 0, total, 1.0)[groups]
    # exact: the best active member of each group takes the whole share (ties to the first)
    n = scores.shape[0]
    idx = jnp.arange(n, dtype=jnp.int32)
    best = jnp.full((n_groups,), -(n + 1), dtype=jnp.int32)  # below every candidate -idx
    is_top = (masked == top[groups]) & (mask > 0)
    best = best.at[groups].max(jnp.where(is_top, -idx, -(n + 1)))
    hard = jnp.where(is_top & (-idx == best[groups]), 1.0, 0.0).astype(scores.dtype)
    return finish(hard, soft, exact_mode)


def choice_segment(
    site: str, scores: Array, groups: Array, mask: Array, tau: Array, n_groups: int
) -> Array:
    """Logit shares within groups: each member's share of its group, from its score.

    Use when: each agent splits something across its own links, and agents have
    different numbers of links, such as a bank spreading its lending over the firms
    it is linked to, or a household spreading demand over the shops it can reach.
    ``groups`` gives each member's group (for links, the source agent), and ``mask``
    marks the members that exist (active links).
    Why: it is ``choice_logit`` computed separately for every group, so shares are
    non-negative and sum to one within each group that has an active member, and
    to zero in a group with none. Inactive members get nothing. In exact mode the
    best active member of each group takes everything.
    """
    check_positive(tau, "tau")
    return named("choice_segment", site, _choice_segment, static=("n_groups",))(
        scores, groups, mask, tau, n_groups=n_groups, exact_mode=is_exact()
    )


register(
    "choice_segment",
    StandIn(
        "choice",
        "one-hot argmax within each group",
        "a tie for best",
        None,
        "inside",
        False,
        "exponential",
    ),
)

__all__ = ["choice_gumbel", "choice_logit", "choice_segment", "choice_sparse"]
