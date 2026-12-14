"""Smooth magnitude, sign and rounding."""

from __future__ import annotations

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


def _abs_smooth(x: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.abs(x), jnp.hypot(x, tau), exact_mode)


def abs_smooth(site: str, x: Array, tau: Array) -> Array:
    """sqrt(x^2 + tau^2), a smooth |x| that never falls below it (pseudo-Huber).

    Use when: a magnitude must never be understated, such as a gross flow that
    feeds a transaction cost, or a distance used as a denominator.
    Why: it is at least |x| everywhere and never zero, so dividing by it is safe.
    Its bias is tau at zero and falls like tau^2 / (2 |x|) away from it.
    """
    check_positive(tau, "tau")
    return named("abs_smooth", site, _abs_smooth)(x, tau, exact_mode=is_exact())


register(
    "abs_smooth", StandIn("magnitude", "|x|", "x = 0", lambda t: t, "above", False, "polynomial")
)


def _abs_logcosh(x: Array, tau: Array, exact_mode: bool) -> Array:
    soft = tau * (jnp.logaddexp(x / tau, -x / tau) - LOG2)
    return finish(jnp.abs(x), soft, exact_mode)


def abs_logcosh(site: str, x: Array, tau: Array) -> Array:
    """tau * log cosh(x / tau), a smooth |x| that is exact at zero and never above |x|.

    Use when: a distance should be exactly zero when two values agree, such as the
    gap between two agents' opinions in a bounded-confidence model, or the size of
    a price change for a menu cost that is zero when the price does not move.
    Why: it is zero at zero and below |x| everywhere, approaching |x| - tau * log 2
    far away. Near zero it is quadratic, like a squared error, and far away linear,
    like an absolute error, which makes it a robust loss as well.
    """
    check_positive(tau, "tau")
    return named("abs_logcosh", site, _abs_logcosh)(x, tau, exact_mode=is_exact())


register(
    "abs_logcosh",
    StandIn("magnitude", "|x|", "x = 0", lambda t: 0.0, "below", False, "exponential"),
)


def _sign(x: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.sign(x), jnp.tanh(x / tau), exact_mode)


def sign(site: str, x: Array, tau: Array) -> Array:
    """tanh(x / tau), a smooth sign.

    Use when: only the direction of a gap matters, such as whether a firm raises or
    cuts its price given excess demand, or whether a trader buys or sells.
    Why: it is exactly zero at zero, odd, and bounded by one in magnitude, so a
    direction never overshoots. Its tails are exponential.
    """
    check_positive(tau, "tau")
    return named("sign", site, _sign)(x, tau, exact_mode=is_exact())


register("sign", StandIn("sign", "sign(x)", "x = 0", lambda t: 0.0, "inside", False, "exponential"))


def _round(x: Array, tau: Array, exact_mode: bool) -> Array:
    f = jnp.floor(x)
    r = x - f - 0.5
    soft = f + 0.5 + jnp.tanh(r / tau) / (2.0 * jnp.tanh(0.5 / tau))
    return finish(jnp.floor(x + 0.5), soft, exact_mode)


def round_(site: str, x: Array, tau: Array) -> Array:
    """A smooth round to the nearest integer, exact at integers (soft rounding).

    Use when: a quantity is indivisible, such as a headcount, a number of houses or
    a lot size, and the model must not hire 3.4 workers.
    Why: it passes through every integer exactly, flattens between them as tau
    falls, and becomes the identity as tau grows, so tau sets how strongly the
    model feels indivisibility. This form follows Agustsson and Theis (2020). At a
    half-integer it equals the half-integer, a bias of -0.5 against rounding half
    up, the exact form used here.
    """
    check_positive(tau, "tau")
    return named("round", site, _round)(x, tau, exact_mode=is_exact())


register(
    "round",
    StandIn(
        "round", "floor(x + 1/2)", "x = k + 1/2", lambda t: -0.5, "either", False, "exponential"
    ),
)

__all__ = ["abs_logcosh", "abs_smooth", "round_", "sign"]
