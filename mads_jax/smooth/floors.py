"""Floors, bounds and kinked schedules: smooth versions of max(x, 0), clip and piecewise lines.

Choosing among the floors comes down to two questions. Must the result never go
below zero? Then use ``relu``, ``relu_square`` or ``relu_quadratic``, which all
stay above the exact floor. Must the result be exact away from the kink? Then use
``relu_quadratic``, which equals max(x, 0) outside [-tau, tau]. ``relu_swish`` is
the one floor with no bias at zero, and the price is that it dips below zero.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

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


# ------------------------------------------------------------------------------------- relu
def _relu(x: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.maximum(x, 0.0), tau * jnp.logaddexp(0.0, x / tau), exact_mode)


def relu(site: str, x: Array, tau: Array) -> Array:
    """Softplus, tau * log(1 + exp(x / tau)), a smooth max(x, 0). The DABS default.

    Use when: a stock or flow is floored at zero and must stay strictly positive,
    for instance because a later step divides by it or takes its log, such as an
    inventory, a wage bill or a quantity demanded.
    Why: it never touches zero and its slope is the logistic function, so the
    gradient never dies. The cost is a bias of tau * log 2 at zero that never
    vanishes for finite tau, so a stock that should rest at zero rests slightly
    above it, and the bias accumulates when the floor is applied every step.
    """
    check_positive(tau, "tau")
    return named("relu", site, _relu)(x, tau, exact_mode=is_exact())


register(
    "relu",
    StandIn("floor", "max(x, 0)", "x = 0", lambda t: t * LOG2, "above", False, "exponential"),
)


def _relu_square(x: Array, tau: Array, exact_mode: bool) -> Array:
    soft = 0.5 * (x + jnp.hypot(x, 2.0 * tau))  # hypot does not overflow for large |x|
    return finish(jnp.maximum(x, 0.0), soft, exact_mode)


def relu_square(site: str, x: Array, tau: Array) -> Array:
    """Squareplus, (x + sqrt(x^2 + 4 tau^2)) / 2, an algebraic smooth max(x, 0).

    Use when: the same job as ``relu`` but the input can be very large or very
    negative, or the floor sits in a hot loop over many agents.
    Why: it needs one square root and no exponential or log, so it cannot overflow
    and is cheap. Its tails are polynomial (the gap to max(x, 0) falls like
    tau^2 / |x|), so far from zero it is a little less exact than softplus, and
    its bias at zero is tau.
    """
    check_positive(tau, "tau")
    return named("relu_square", site, _relu_square)(x, tau, exact_mode=is_exact())


register(
    "relu_square", StandIn("floor", "max(x, 0)", "x = 0", lambda t: t, "above", False, "polynomial")
)


def _relu_quadratic(x: Array, tau: Array, exact_mode: bool) -> Array:
    soft = jnp.where(x <= -tau, 0.0, jnp.where(x >= tau, x, (x + tau) ** 2 / (4.0 * tau)))
    return finish(jnp.maximum(x, 0.0), soft, exact_mode)


def relu_quadratic(site: str, x: Array, tau: Array) -> Array:
    """A quadratic blend on [-tau, tau], exactly max(x, 0) outside it (once differentiable).

    Use when: the floor is usually far from binding, and exactness there matters,
    such as a capacity floor that only binds in a crisis, or a bankruptcy floor on
    equity that most agents never approach.
    Why: outside the band it is the exact floor, so no bias leaks into the normal
    state, and inside the band the bias is at most tau / 4. Like the exact floor,
    its gradient is zero below -tau, so an agent deep below the floor gives the
    optimiser no signal.
    """
    check_positive(tau, "tau")
    return named("relu_quadratic", site, _relu_quadratic)(x, tau, exact_mode=is_exact())


register(
    "relu_quadratic",
    StandIn("floor", "max(x, 0)", "x = 0", lambda t: t / 4.0, "above", True, "none"),
)


def _relu_swish(x: Array, tau: Array, exact_mode: bool) -> Array:
    return finish(jnp.maximum(x, 0.0), x * jax.nn.sigmoid(x / tau), exact_mode)


def relu_swish(site: str, x: Array, tau: Array) -> Array:
    """Swish, x * sigmoid(x / tau): zero bias at zero, but it dips below zero.

    Use when: an unbiased value at the kink matters more than staying non-negative,
    such as a desired adjustment that should be zero when there is no gap and may
    briefly turn slightly negative without breaking an accounting identity.
    Why: it is exactly zero at x = 0, unlike every other floor here. Its minimum is
    about -0.278 tau near x = -1.28 tau, so never apply it to a stock that must
    stay non-negative.
    """
    check_positive(tau, "tau")
    return named("relu_swish", site, _relu_swish)(x, tau, exact_mode=is_exact())


register(
    "relu_swish",
    StandIn("floor", "max(x, 0)", "x = 0", lambda t: 0.0, "either", False, "exponential"),
)


# ------------------------------------------------------------------------------------- bounds
def _clip(x: Array, lo: Array, hi: Array, tau: Array, exact_mode: bool) -> Array:
    soft = lo + tau * jnp.logaddexp(0.0, (x - lo) / tau) - tau * jnp.logaddexp(0.0, (x - hi) / tau)
    return finish(jnp.clip(x, lo, hi), soft, exact_mode)


def clip(site: str, x: Array, lo: Array, hi: Array, tau: Array) -> Array:
    """A smooth clip to [lo, hi], built from two softplus floors.

    Use when: a quantity has hard bounds on both sides, such as a share, a
    utilisation rate, a loan-to-value cap or a probability computed by a rule
    that could otherwise leave [0, 1].
    Why: the result always stays strictly inside (lo, hi), so a bounded quantity
    never leaves its range, and the slope is positive everywhere, so an agent
    pinned at a bound still feels a gradient. Near each bound the bias is about
    tau * log 2 inward.
    """
    check_positive(tau, "tau")
    return named("clip", site, _clip)(x, lo, hi, tau, exact_mode=is_exact())


register(
    "clip",
    StandIn("bound", "clip(x, lo, hi)", "x = lo and x = hi", None, "inside", False, "exponential"),
)


def _piecewise_linear(x: Array, knots: Array, slopes: Array, tau: Array, exact_mode: bool) -> Array:
    x = jnp.asarray(x)
    knots = jnp.asarray(knots)
    slopes = jnp.asarray(slopes)
    steps = slopes[1:] - slopes[:-1]
    gap = x[..., None] - knots

    def soft_floor(v: Array) -> Array:
        return tau * jnp.logaddexp(0.0, v / tau)

    # Each floor minus its value at x = 0, so the schedule passes through 0 for any knots.
    soft = slopes[0] * x + jnp.sum(steps * (soft_floor(gap) - soft_floor(-knots)), axis=-1)
    hard_terms = jnp.maximum(gap, 0.0) - jnp.maximum(-knots, 0.0)
    hard = slopes[0] * x + jnp.sum(steps * hard_terms, axis=-1)
    return finish(hard, soft, exact_mode)


def piecewise_linear(site: str, x: Array, knots: Array, slopes: Array, tau: Array) -> Array:
    """A smooth piecewise-linear schedule through 0, with slopes[k] between knots k-1 and k.

    Use when: an institution defines a schedule by brackets, such as an income-tax
    schedule with marginal rates, a benefit that tapers above an earnings
    threshold, or a tiered interest rate. ``slopes`` has one more entry than
    ``knots``, and the schedule passes through 0 at x = 0.
    Why: the schedule is a sum of floors, one per bracket threshold, so each kink
    is smoothed by its own softplus. The institution itself is exactly piecewise
    linear (a tier-1 fact), so the smoothing only matters near a threshold, and
    there each kink adds a bias of tau * log 2 times its change in slope.
    """
    check_positive(tau, "tau")
    if len(slopes) != len(knots) + 1:
        raise ValueError(f"{len(knots)} knots need {len(knots) + 1} slopes, got {len(slopes)}")
    if not isinstance(knots, jax.core.Tracer):
        k = np.asarray(knots)
        if k.size > 1 and not np.all(np.diff(k) > 0):
            raise ValueError(f"knots {k.tolist()} must be strictly increasing")
    return named("piecewise_linear", site, _piecewise_linear)(
        x, knots, slopes, tau, exact_mode=is_exact()
    )


register(
    "piecewise_linear",
    StandIn(
        "schedule", "sum of max(x - knot, 0)", "each knot", None, "either", False, "exponential"
    ),
)

def bounded_exp_tanh_floor(
    h: Array,
    *,
    r_ref: float = 1e-3,
    s: float = 6.0,
    kappa_min: float = 0.0,
    depth: Array | None = None,
    h_min: float = 10.0,
) -> Array:
    """Strictly positive, finitely bounded drag/dissipation floor (HCTide Eqs. 4-5).

    Computes ``r_ref * exp(s * tanh(h / s))`` (and optionally divides by
    ``max(depth, h_min)`` and adds ``kappa_min``) in exact FP64. Propagates NaN
    loudly and refuses Python booleans or non-positive scale parameters.
    """
    if isinstance(h, bool) or isinstance(depth, bool):
        raise ValueError("bounded_exp_tanh_floor does not accept boolean inputs.")
    if isinstance(r_ref, bool) or float(r_ref) <= 0.0 or not np.isfinite(float(r_ref)):
        raise ValueError(f"r_ref must be finite and strictly positive, got {r_ref!r}")
    if isinstance(s, bool) or float(s) <= 0.0 or not np.isfinite(float(s)):
        raise ValueError(f"s must be finite and strictly positive, got {s!r}")
    if isinstance(kappa_min, bool) or float(kappa_min) < 0.0 or not np.isfinite(float(kappa_min)):
        raise ValueError(f"kappa_min must be finite and >= 0, got {kappa_min!r}")
    if isinstance(h_min, bool) or float(h_min) <= 0.0 or not np.isfinite(float(h_min)):
        raise ValueError(f"h_min must be finite and strictly positive, got {h_min!r}")

    h64 = jnp.asarray(h, dtype=jnp.float64)
    r_val = jnp.asarray(r_ref, dtype=jnp.float64) * jnp.exp(
        jnp.asarray(s, dtype=jnp.float64) * jnp.tanh(h64 / jnp.asarray(s, dtype=jnp.float64))
    )
    if depth is not None:
        d64 = jnp.asarray(depth, dtype=jnp.float64)
        eff_depth = jnp.maximum(d64, jnp.asarray(h_min, dtype=jnp.float64))
        out = r_val / eff_depth + jnp.asarray(kappa_min, dtype=jnp.float64)
        return jnp.where(jnp.isnan(h64) | jnp.isnan(d64), jnp.nan, out)
    out = r_val + jnp.asarray(kappa_min, dtype=jnp.float64)
    return jnp.where(jnp.isnan(h64), jnp.nan, out)


__all__ = [
    "bounded_exp_tanh_floor",
    "clip",
    "piecewise_linear",
    "relu",
    "relu_quadratic",
    "relu_square",
    "relu_swish",
]
