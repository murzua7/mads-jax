"""Smooth rationing, built from the stand-ins above."""

from __future__ import annotations

import jax.numpy as jnp

from mads_jax.smooth._core import Array, StandIn, check_positive, finish, is_exact, named, register

_NO_DEMAND_RATIO = 1e30  # stands in for supply / 0, so no 1 / 0 reaches the chain rule


def _ration(demand: Array, supply: Array, tau: Array, axis: int, exact_mode: bool) -> Array:
    demand = jnp.asarray(demand)
    total = jnp.sum(demand, axis=axis, keepdims=True)
    has_demand = total > 0
    safe_total = jnp.where(has_demand, total, 1.0)
    supply = jnp.expand_dims(jnp.asarray(supply, dtype=demand.dtype), axis)
    ratio = jnp.where(has_demand, supply / safe_total, _NO_DEMAND_RATIO)
    # The fill rate is the power smooth min of 1 and the ratio, (1 + ratio^-p)^(-1/p) with
    # p = 1 / tau, computed in logs. It lies in [0, min(1, ratio)], so no claimant ever
    # receives a negative amount, and it is 0 at no supply. The log of the ratio is log supply
    # minus log total: a total near the smallest double overflows supply / total to inf, and
    # the log form would then take inf - inf.
    positive = ratio > 0
    safe_supply = jnp.where(positive & has_demand, supply, 1.0)
    log_r = jnp.where(
        has_demand, jnp.log(safe_supply) - jnp.log(safe_total), jnp.log(_NO_DEMAND_RATIO)
    )
    log_r = jnp.where(positive, log_r, 0.0)
    fill = jnp.where(positive, jnp.exp(log_r - tau * jnp.logaddexp(log_r / tau, 0.0)), 0.0)
    return finish(demand * jnp.minimum(1.0, ratio), demand * fill, exact_mode)


def ration(site: str, demand: Array, supply: Array, tau: Array, axis: int = -1) -> Array:
    """Proportional rationing: each claimant receives demand * smin(1, supply / total demand).

    Use when: a seller, lender or employer faces more claims than it can meet and
    serves every claimant the same fraction, such as goods rationed across buyers,
    credit across borrowers, or hours across workers. ``supply`` has the shape of
    ``demand`` without ``axis``.
    Why: the fill rate is a power smooth minimum of 1 and supply over demand,
    (1 + ratio^(-1/tau))^(-tau), which lies between 0 and the exact fill rate, so
    no claimant receives more than it asked for, none receives a negative amount,
    and the total delivered never exceeds supply. At a ratio of exactly 1 the fill
    rate is 2^(-tau), about 1 - tau * log 2 for small tau. No supply delivers
    nothing, and a total demand of zero delivers zero with finite gradients.
    """
    check_positive(tau, "tau")
    return named("ration", site, _ration, static=("axis",))(
        demand, supply, tau, axis=axis, exact_mode=is_exact()
    )


register(
    "ration",
    StandIn(
        "rationing",
        "demand * min(1, supply / total)",
        "supply = total demand",
        None,
        "below",
        False,
        "exponential",
    ),
)

__all__ = ["ration"]
