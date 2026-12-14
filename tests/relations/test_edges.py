"""Edge operations against a dense adjacency matrix, with inactive slots and empty agents."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax.relations import Edges

jax.config.update("jax_enable_x64", True)

# 3 sources, 4 destinations, 6 slots, the last slot inactive.
SRC = jnp.array([0, 0, 1, 2, 2, 1], dtype=jnp.int32)
DST = jnp.array([0, 1, 1, 2, 0, 3], dtype=jnp.int32)
W = jnp.array([1.0, 2.0, 0.5, 3.0, 1.5, 9.0])
ACTIVE = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
E = Edges("r", SRC, DST, W, ACTIVE, 3, 4)


def dense() -> np.ndarray:
    a = np.zeros((3, 4))
    for s, d, w, on in zip(SRC.tolist(), DST.tolist(), W.tolist(), ACTIVE.tolist(), strict=True):
        a[s, d] += w * on
    return a


def test_push_and_pull_match_the_dense_matrix() -> None:
    x_src = jnp.array([1.0, 2.0, 3.0])
    x_dst = jnp.array([1.0, -1.0, 2.0, 5.0])
    np.testing.assert_allclose(np.asarray(E.push(x_src)), dense().T @ np.asarray(x_src))
    np.testing.assert_allclose(np.asarray(E.pull(x_dst)), dense() @ np.asarray(x_dst))


def test_push_carries_trailing_dimensions() -> None:
    x = jnp.arange(6.0).reshape(3, 2)
    np.testing.assert_allclose(np.asarray(E.push(x)), dense().T @ np.asarray(x))


def test_inactive_slot_contributes_nothing() -> None:
    assert (
        float(E.push(jnp.ones(3))[3]) == 0.0
    )  # destination 3 is reached only by the inactive slot
    assert float(E.in_strength()[3]) == 0.0


def test_mean_in_is_zero_for_an_agent_with_no_active_edge() -> None:
    m = np.asarray(E.mean_in(jnp.array([1.0, 2.0, 3.0])))
    assert m[3] == 0.0
    assert m[0] == pytest.approx((1.0 * 1 + 1.5 * 3) / 2.5)


def test_share_out_splits_each_source_total_across_its_active_edges() -> None:
    shares = np.asarray(E.share_out("t_share", jnp.zeros(6), 1.0))
    totals = np.zeros(3)
    np.add.at(totals, np.asarray(SRC), shares)
    np.testing.assert_allclose(totals, [1.0, 1.0, 1.0])
    assert shares[5] == 0.0
    amounts = shares * np.asarray(E.at_src(jnp.array([10.0, 4.0, 6.0])))
    np.testing.assert_allclose(amounts, [5.0, 5.0, 4.0, 3.0, 3.0, 0.0])
