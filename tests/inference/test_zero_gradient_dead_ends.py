"""Found by the coherence check: the zero-gradient report blamed blocks on dead-end branches.

In the small economy, credit moves only firms' deposits, which nothing observed reads, so the
gradient of the credit parameters is exactly zero. The report said they were behind a
``stop_gradient``, because the parameters reached one on a branch that never reaches the loss.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import mads_jax.smooth as S
from mads_jax.inference import zero_gradient_report

jax.config.update("jax_enable_x64", True)
X = {"x": jnp.zeros((2, 1))}


def test_a_block_on_a_dead_end_does_not_make_a_parameter_a_search_candidate() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        _diagnostic = S.cut("diagnostic", g["a"] * 2.0, "a readout that the loss never uses")
        return (g["b"] - 1.0) ** 2 + 0.0 * s["x"].sum()

    report = zero_gradient_report(loss, {"a": jnp.asarray(1.0), "b": jnp.asarray(0.0)}, X)
    assert report == {"['a']": "unused: the loss does not depend on it"}


def test_only_the_blocks_on_a_path_to_the_loss_are_named() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        _diagnostic = S.cut("side_readout", g["a"] * 2.0, "a readout that the loss never uses")
        headcount = S.keep("headcount2", jnp.round(g["a"]), "workers are whole people")
        return (headcount - 3.0) ** 2 + (g["b"] - 1.0) ** 2 + 0.0 * s["x"].sum()

    report = zero_gradient_report(loss, {"a": jnp.asarray(1.2), "b": jnp.asarray(0.0)}, X)
    assert report["['a']"] == "behind mads_discrete__headcount2: a candidate for search"
