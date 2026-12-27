"""Smooth minimum and maximum, of two values or along an axis.

A minimum appears wherever one quantity is limited by another: sales cannot
exceed stock, hires cannot exceed applicants, production cannot exceed what the
scarcest input allows. In those uses the smooth minimum must never exceed the
exact one, or the model sells goods it does not have. ``smin``, ``smin_poly``,
``smin_power`` and ``smin_n`` all stay at or below the exact minimum, and the
matching maxima stay at or above the exact maximum.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from mads_jax.smooth._core import (
    LOG2,
    Array,
    StandIn,
    check_positive,
    finish,
    is_exact,
    named,
    register,
)


def _smin(a: Array, b: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.minimum(a, b), -tau * jnp.logaddexp(-a / tau, -b / tau), exact_mode)


def smin(site: str, a: Array, b: Array, tau: Array) -> Array:
    """Log-sum-exp smooth min(a, b). The DABS default.

    Use when: one quantity caps another and the cap must never be exceeded, such as
    sales = smin(demand, stock) or hires = smin(vacancies, applicants).
    Why: it never exceeds the exact minimum, so feasibility holds by construction,
    and both inputs always receive gradient, so the optimiser learns about the
    slack input too. At a tie it lies tau * log 2 below the minimum, and far from
    a tie the gap falls exponentially.
    """
    check_positive(tau, "tau")
    return named("smin", site, _smin)(a, b, tau, exact_mode=is_exact())


register(
    "smin", StandIn("min", "min(a, b)", "a = b", lambda t: -t * LOG2, "below", False, "exponential")
)


def _smax(a: Array, b: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.maximum(a, b), tau * jnp.logaddexp(a / tau, b / tau), exact_mode)


def smax(site: str, a: Array, b: Array, tau: Array) -> Array:
    """Log-sum-exp smooth max(a, b).

    Use when: a quantity is the larger of two candidates and must never fall short
    of either, such as a price floor max(cost-plus price, minimum price), or a
    requirement that is the larger of two regulatory limits.
    Why: it never falls below the exact maximum. At a tie it lies tau * log 2
    above it, and far from a tie the gap falls exponentially.
    """
    check_positive(tau, "tau")
    return named("smax", site, _smax)(a, b, tau, exact_mode=is_exact())


register(
    "smax", StandIn("max", "max(a, b)", "a = b", lambda t: t * LOG2, "above", False, "exponential")
)


def _smin_poly(a: Array, b: Array, tau: Array, exact_mode: bool) -> Array:
    diff = a - b
    in_band = jnp.abs(diff) <= tau
    # Exact algebraic form inside |a - b| <= tau: |a - b| cancels identically, giving exact
    # C^1 derivative (0.5, 0.5) under jax.grad at the tie a == b.
    band_val = 0.5 * (a + b) - 0.25 * tau - (diff * diff) / (4.0 * tau)
    soft = jnp.where(in_band, band_val, jnp.minimum(a, b))
    return finish(jnp.minimum(a, b), soft, exact_mode)


def smin_poly(site: str, a: Array, b: Array, tau: Array) -> Array:
    """Polynomial smooth min: exactly min(a, b) when the inputs differ by more than tau.

    Use when: the cap usually binds clearly or clearly does not, and exactness in
    those regimes matters, such as a firm whose stock is either plentiful or
    sold out on most days.
    Why: the blend only acts within tau of a tie, where it is once differentiable
    and lies at most tau / 4 below the minimum. Outside the band it is the exact
    minimum, so only the input that binds receives gradient, as in the exact model.
    """
    check_positive(tau, "tau")
    return named("smin_poly", site, _smin_poly)(a, b, tau, exact_mode=is_exact())


register(
    "smin_poly", StandIn("min", "min(a, b)", "a = b", lambda t: -t / 4.0, "below", True, "none")
)


def _smax_poly(a: Array, b: Array, tau: Array, exact_mode: bool) -> Array:
    diff = a - b
    in_band = jnp.abs(diff) <= tau
    band_val = 0.5 * (a + b) + 0.25 * tau + (diff * diff) / (4.0 * tau)
    soft = jnp.where(in_band, band_val, jnp.maximum(a, b))
    return finish(jnp.maximum(a, b), soft, exact_mode)


def smax_poly(site: str, a: Array, b: Array, tau: Array) -> Array:
    """Polynomial smooth max: exactly max(a, b) when the inputs differ by more than tau.

    Use when: as for ``smin_poly``, with a maximum, such as a price that is either
    clearly above its floor or clearly at it.
    Why: exact outside the band, once differentiable, at most tau / 4 above the
    maximum inside it.
    """
    check_positive(tau, "tau")
    return named("smax_poly", site, _smax_poly)(a, b, tau, exact_mode=is_exact())


register(
    "smax_poly", StandIn("max", "max(a, b)", "a = b", lambda t: t / 4.0, "above", True, "none")
)


def _smin_power(a: Array, b: Array, p: Array, exact_mode: bool) -> Array:
    soft = jnp.exp(-jnp.logaddexp(-p * jnp.log(a), -p * jnp.log(b)) / p)
    return finish(jnp.minimum(a, b), soft, exact_mode)


def smin_power(site: str, a: Array, b: Array, p: Array) -> Array:
    """Power smooth min of positive inputs, (a^-p + b^-p)^(-1/p). Sharper as p grows.

    Use when: the inputs are positive quantities on very different scales, or the
    minimum has an economic reading of its own. It is the Leontief limit of a CES
    aggregate (a production or matching function with elasticity 1 / (1 + p)), and
    it has the form of the matching function used by den Haan, Ramey and Watson
    (2000), m = u v / (u^p + v^p)^(1/p).
    Why: it is homogeneous of degree one, so doubling both inputs doubles the
    result and the approximation error is relative, not absolute. It never exceeds
    the exact minimum. At a tie it equals a * 2^(-1/p), a relative bias of
    2^(-1/p) - 1, which depends on the input, so the catalogue gives no fixed bias.
    Inputs must be positive.
    """
    check_positive(p, "p")
    return named("smin_power", site, _smin_power)(a, b, p, exact_mode=is_exact())


register(
    "smin_power", StandIn("min", "min(a, b), a, b > 0", "a = b", None, "below", False, "polynomial")
)


def _smin_n(x: Array, tau: Array, axis: int, exact_mode: bool) -> Array:
    soft = -tau * jax.nn.logsumexp(-x / tau, axis=axis)
    return finish(jnp.min(x, axis=axis), soft, exact_mode)


def smin_n(site: str, x: Array, tau: Array, axis: int = -1) -> Array:
    """Log-sum-exp smooth min along an axis.

    Use when: the binding constraint is the smallest of many, such as Leontief
    production limited by the scarcest of n inputs, or the lowest price among the
    sellers a buyer can reach.
    Why: it never exceeds the exact minimum. With n equal values it lies
    tau * log n below them, so the bias grows with the number of candidates and
    tau should shrink as n grows.
    """
    check_positive(tau, "tau")
    return named("smin_n", site, _smin_n, static=("axis",))(
        x, tau, axis=axis, exact_mode=is_exact()
    )


register(
    "smin_n",
    StandIn("min", "min along an axis", "equal values", None, "below", False, "exponential"),
)


def _smax_n(x: Array, tau: Array, axis: int, exact_mode: bool) -> Array:
    soft = tau * jax.nn.logsumexp(x / tau, axis=axis)
    return finish(jnp.max(x, axis=axis), soft, exact_mode)


def smax_n(site: str, x: Array, tau: Array, axis: int = -1) -> Array:
    """Log-sum-exp smooth max along an axis.

    Use when: an aggregate is the largest of many, such as the best wage offer a
    worker receives or the highest bid in an auction.
    Why: it never falls below the exact maximum, and with n equal values it lies
    tau * log n above them.
    """
    check_positive(tau, "tau")
    return named("smax_n", site, _smax_n, static=("axis",))(
        x, tau, axis=axis, exact_mode=is_exact()
    )


register(
    "smax_n",
    StandIn("max", "max along an axis", "equal values", None, "above", False, "exponential"),
)


def n_way_bias(n: int, tau: float) -> float:
    """The bias of ``smax_n`` with n equal values. ``smin_n`` has the negative."""
    return tau * math.log(n)


__all__ = ["n_way_bias", "smax", "smax_n", "smax_poly", "smin", "smin_n", "smin_poly", "smin_power"]
