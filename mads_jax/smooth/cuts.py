"""Named gradient cuts, discrete sites kept exact on purpose, and numerical guards."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mads_jax.smooth._core import Array, named


def _cut(x: Array, exact_mode: bool) -> Array:
    return jax.lax.stop_gradient(x)


def cut(site: str, x: Array, reason: str) -> Array:
    """Stop the gradient through ``x``: a named, reasoned departure from differentiability.

    Use when: a value must enter the forward pass but its gradient is meaningless
    or harmful, such as a diagnostic, a lagged expectation the model treats as
    given, or a quantity whose derivative is known to be numerical noise.
    Why: every cut breaks the paper's first characteristic for the paths through
    it, so the package makes each one a named call that the audit can list, and
    refuses a cut without a reason.
    """
    if not reason.strip():
        raise ValueError(f"cut {site!r} needs a reason")
    return named("cut", site, _cut)(x, exact_mode=False)


def keep(site: str, value: Array, reason: str) -> Array:
    """Keep ``value`` exactly discrete: no smoothing, and no gradient through it.

    Use when: an operation must stay exact because a smooth version would misstate
    the model, such as an integer headcount, an exact default event, or which of a
    mechanism's alternative closures is active. Compute the value with ordinary
    exact operations, then pass it through ``keep``.
    Why: the derivative of an exact discrete operation is zero almost everywhere,
    and a zero read as evidence says the parameters upstream do not matter, which
    is false. ``keep`` stops the gradient, so nothing pretends otherwise, and names
    the site (``mads_discrete__<site>`` in the jaxpr) so the audit lists it. The
    parameters that act only through such sites are trained by gradient-free
    search (``mads_jax.inference``), and the zero-gradient report finds them.
    """
    if not reason.strip():
        raise ValueError(f"discrete site {site!r} needs a reason")
    return named("discrete", site, _cut)(value, exact_mode=False)


def _guard(x: Array, fill: Array, exact_mode: bool) -> Array:
    return jnp.where(x > 0, x, fill)


def guard(site: str, x: Array, reason: str, fill: float = 1.0) -> Array:
    """``x`` where it is positive and ``fill`` elsewhere, as a named numerical guard.

    Use when: a comparison only protects arithmetic, such as a divisor that is zero
    for an agent with no links or no stock, and is not a decision of the model.
    Why: the audit counts every comparison on a simulated quantity as a discrete
    decision, so an unnamed ``jnp.where(n > 0, n, 1.0)`` lowers the first
    characteristic. A guard is a named call (``mads_guard__<site>``), which the audit
    lists separately from decisions. Its slope is 1 where ``x`` is positive and 0
    elsewhere. A guard that changes the model's behaviour is a decision in disguise,
    and belongs in a smooth stand-in or ``keep``.
    """
    if not reason.strip():
        raise ValueError(f"guard {site!r} needs a reason")
    return named("guard", site, _guard)(x, jnp.asarray(fill, jnp.result_type(x)), exact_mode=False)


__all__ = ["cut", "guard", "keep"]
