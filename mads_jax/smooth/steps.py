"""Smooth steps: 1 where x >= threshold, else 0, made continuous.

A step is the hardest discrete operation to smooth, because the exact value jumps
and its derivative is zero almost everywhere. Every smooth step here equals 0.5 at
the threshold, a bias of -0.5 against the exact convention H(0) = 1. The choice
between them is about the tails. Light tails are close to exact away from the
threshold but give the optimiser almost no gradient there. Heavy tails keep a
gradient far from the threshold but are biased there. A band step is exact
outside its band.

Several of these have a reading as a probability: a smooth step at threshold c
with temperature tau is the chance that x plus noise of scale tau exceeds c. The
noise distribution is logistic for ``step``, normal for ``step_probit`` and Cauchy
for ``step_arctan``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

from mads_jax.smooth._core import Array, StandIn, check_positive, finish, is_exact, named, register


def _hard(x: Array, threshold: Array, like: Array) -> Array:
    return jnp.where(x >= threshold, 1.0, 0.0).astype(jnp.result_type(like))


def _step(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    soft = jax.nn.sigmoid((x - threshold) / tau)
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Logistic step, sigmoid((x - threshold) / tau). The DABS default.

    Use when: a binary decision depends on a threshold and a logit reading fits,
    such as a household taking up a loan when its expected gain exceeds a cost,
    with logistic taste noise across households.
    Why: it is the probability that x plus logistic noise of scale tau exceeds the
    threshold, the same model as a binary logit choice. Its tails are exponential,
    a fair compromise between exactness and gradient far from the threshold.
    """
    check_positive(tau, "tau")
    return named("step", site, _step)(x, threshold, tau, exact_mode=is_exact())


def _half(_: float) -> float:
    return -0.5


register("step", StandIn("step", "1 if x >= c", "x = c", _half, "inside", False, "exponential"))


def _step_probit(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    soft = ndtr((x - threshold) / tau)
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step_probit(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Normal-CDF step, Phi((x - threshold) / tau).

    Use when: the threshold test is made on a quantity measured with normal noise,
    such as a firm defaulting when the market value of its assets, seen with
    Gaussian error, falls below its debt, in the manner of a Merton model.
    Why: it is the probability that x plus normal noise of standard deviation tau
    exceeds the threshold. Its tails are Gaussian, lighter than the logistic's, so
    it is closer to exact away from the threshold and gives less gradient there.
    """
    check_positive(tau, "tau")
    return named("step_probit", site, _step_probit)(x, threshold, tau, exact_mode=is_exact())


register("step_probit", StandIn("step", "1 if x >= c", "x = c", _half, "inside", False, "gaussian"))


def _step_arctan(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    soft = 0.5 + jnp.arctan((x - threshold) / tau) / math.pi
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step_arctan(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Arctangent step, 1/2 + arctan((x - threshold) / tau) / pi.

    Use when: training starts far from the threshold and needs a gradient there,
    such as a policy trigger that the initial parameters place well away from
    where the data says it binds.
    Why: its slope falls only like tau / x^2, so agents far from the threshold
    still pull on the parameters. The price is a bias that also falls only like
    tau / x, so it is a poor final approximation. Use it early in training, or
    where the Cauchy noise reading (heavy-tailed shocks) is the intended model.
    """
    check_positive(tau, "tau")
    return named("step_arctan", site, _step_arctan)(x, threshold, tau, exact_mode=is_exact())


register(
    "step_arctan", StandIn("step", "1 if x >= c", "x = c", _half, "inside", False, "polynomial")
)


def _step_algebraic(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    z = (x - threshold) / tau
    soft = 0.5 * (1.0 + z / jnp.hypot(1.0, z))  # hypot does not overflow for large |z|
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step_algebraic(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Algebraic step, (1 + z / sqrt(1 + z^2)) / 2 with z = (x - threshold) / tau.

    Use when: a smooth step is evaluated for very many agents every step and must
    be cheap and overflow-free, such as a participation decision for each of
    hundreds of thousands of individuals.
    Why: one square root, no exponential, so it cannot overflow. Its tails are
    polynomial (the gap to exact falls like tau^2 / x^2), between the logistic and
    the arctangent.
    """
    check_positive(tau, "tau")
    return named("step_algebraic", site, _step_algebraic)(x, threshold, tau, exact_mode=is_exact())


register(
    "step_algebraic", StandIn("step", "1 if x >= c", "x = c", _half, "inside", False, "polynomial")
)


def _band(x: Array, threshold: Array, tau: Array) -> Array:
    return jnp.clip((x - threshold) / (2.0 * tau) + 0.5, 0.0, 1.0)


def _step_cubic(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    t = _band(x, threshold, tau)
    soft = t * t * (3.0 - 2.0 * t)
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step_cubic(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Cubic smoothstep on [threshold - tau, threshold + tau], exact outside it.

    Use when: the rule is exact except near its threshold, such as a means test
    that applies in full to everyone whose income is clearly above or below the
    limit.
    Why: it is exactly 0 or 1 outside the band, so no bias leaks to agents far from
    the threshold, and it is once differentiable. Its gradient is zero outside the
    band, as for the exact step, so only agents near the threshold inform training.
    """
    check_positive(tau, "tau")
    return named("step_cubic", site, _step_cubic)(x, threshold, tau, exact_mode=is_exact())


register("step_cubic", StandIn("step", "1 if x >= c", "x = c", _half, "inside", True, "none"))


def _step_ramp(x: Array, threshold: Array, tau: Array, exact_mode: bool) -> Array:
    soft = _band(x, threshold, tau)
    return finish(_hard(x, threshold, soft), soft, exact_mode)


def step_ramp(site: str, x: Array, threshold: Array, tau: Array) -> Array:
    """Linear ramp on [threshold - tau, threshold + tau], exact outside it.

    Use when: the institution itself phases in linearly, such as a benefit that is
    withdrawn at a fixed rate over an income band, or a tax credit that phases in
    over a range. There the ramp is not an approximation at all: it is the rule.
    Why: it is the simplest band step, continuous but with corners at the band's
    edges, where its derivative jumps. Prefer ``step_cubic`` when the ramp is only
    an approximation and those corners matter.
    """
    check_positive(tau, "tau")
    return named("step_ramp", site, _step_ramp)(x, threshold, tau, exact_mode=is_exact())


register("step_ramp", StandIn("step", "1 if x >= c", "x = c", _half, "inside", True, "none"))

__all__ = ["step", "step_algebraic", "step_arctan", "step_cubic", "step_probit", "step_ramp"]
