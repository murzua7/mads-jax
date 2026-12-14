"""Conserved totals and the rounding bound they are held to.

Two kinds of total stay fixed under every transfer:

- for each financial instrument, the sum of its asset-side stocks minus the sum
  of its liability-side stocks;
- for each conserved group, the sum of its members.

In real arithmetic they do not move at all. In float64 they move by rounding, and
``rounding_bound`` gives the tolerance: 4 n u M, where u = 2^-53 is the unit
roundoff of float64, n the number of elements summed and M the sum of their
absolute values before and after. The constant 4 covers the four sums in a
difference of two totals, each within the recursive-summation bound of about
n u times the summed magnitude (derived, see the module tests), which is about
nine orders of magnitude tighter than a 1e-6 relative tolerance.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from mads_jax.core.layout import Layout, State

Array = Any
UNIT_ROUNDOFF = 2.0**-53


def _array(state: State, section: str, path: str) -> Array:
    holder, _, name = path.partition(".")
    return state[section][holder][name]


def totals(layout: Layout, state: State) -> dict[str, Array]:
    """``instrument:<name>`` (assets minus liabilities) and ``group:<name>`` (sum of members)."""
    out: dict[str, Array] = {}
    for name, legs in layout.instruments.items():
        net = jnp.zeros((), dtype=jnp.float64)
        for section, path, side in legs:
            s = jnp.sum(_array(state, section, path))
            net = net + s if side == "asset" else net - s
        out[f"instrument:{name}"] = net
    for name, members in layout.groups.items():
        out[f"group:{name}"] = sum(
            (jnp.sum(_array(state, s, p)) for s, p in members), start=jnp.zeros((), jnp.float64)
        )
    return out


def magnitudes(layout: Layout, state: State) -> dict[str, tuple[Array, int]]:
    """For each total: the sum of absolute values it adds up, and the number of elements."""
    out: dict[str, tuple[Array, int]] = {}
    for key, members in [
        *(
            (f"instrument:{n}", [(s, p) for s, p, _ in legs])
            for n, legs in layout.instruments.items()
        ),
        *((f"group:{n}", list(m)) for n, m in layout.groups.items()),
    ]:
        arrays = [_array(state, s, p) for s, p in members]
        mag = sum((jnp.sum(jnp.abs(a)) for a in arrays), start=jnp.zeros((), jnp.float64))
        out[key] = (mag, sum(int(a.size) for a in arrays))
    return out


def rounding_bound(magnitude: Array, n_terms: int) -> Array:
    """The largest change of a conserved total that rounding alone can explain."""
    return 4.0 * max(n_terms, 1) * UNIT_ROUNDOFF * magnitude


def residuals(layout: Layout, before: State, after: State) -> dict[str, tuple[Array, Array]]:
    """For each conserved total: (change from ``before`` to ``after``, rounding bound)."""
    t0, t1 = totals(layout, before), totals(layout, after)
    m0, m1 = magnitudes(layout, before), magnitudes(layout, after)
    return {k: (t1[k] - t0[k], rounding_bound(m0[k][0] + m1[k][0], m0[k][1])) for k in t0}


__all__ = ["UNIT_ROUNDOFF", "magnitudes", "residuals", "rounding_bound", "totals"]
