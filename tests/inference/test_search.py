"""Gradient-free strategies: their estimates, their convergence on problems with known answers,
and the EGGROLL perturbation's structure."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax.inference import CategoricalSearch, Eggroll, IntegerSearch, OpenES, centred_ranks

jax.config.update("jax_enable_x64", True)

TARGET = jnp.array([1.0, -2.0, 0.5])


def quadratic(p: dict) -> jax.Array:
    return jnp.sum((p["a"] - TARGET) ** 2)


def run(strategy, state, loss, steps: int, seed: int):  # type: ignore[no-untyped-def]
    @jax.jit
    def step(state, key):  # type: ignore[no-untyped-def]
        members, noise = strategy.ask(state, key)
        return strategy.tell(state, noise, jax.vmap(loss)(members))

    for key in jax.random.split(jax.random.key(seed), steps):
        state = step(state, key)
    return state


def test_centred_ranks_reward_the_lowest_loss() -> None:
    u = np.asarray(centred_ranks(jnp.array([3.0, 1.0, 2.0, 0.0])))
    np.testing.assert_allclose(u, [-0.5, 1 / 6, -1 / 6, 0.5])
    assert u.sum() == pytest.approx(0.0)


def test_openes_estimate_matches_the_gradient_of_a_linear_loss() -> None:
    """Without shaping, the estimate is unbiased for the gradient of the smoothed loss, which
    for a linear loss equals its gradient."""
    w = jnp.array([0.3, -1.2, 2.0])
    es = OpenES(sigma=0.5, learning_rate=0.1, population=20_000, shaping=False)
    state = es.init({"a": jnp.zeros(3)})
    members, noise = es.ask(state, jax.random.key(0))
    losses = jax.vmap(lambda p: jnp.dot(w, p["a"]))(members)
    g = np.asarray(es.gradient(state, noise, losses)["a"])
    np.testing.assert_allclose(g, np.asarray(w), atol=0.05)


def test_openes_converges_on_a_quadratic() -> None:
    es = OpenES(sigma=0.05, learning_rate=0.02, population=32)
    state = run(es, es.init({"a": jnp.zeros(3)}), quadratic, 1500, 1)
    assert float(quadratic(es.mean(state))) < 0.01


def test_guided_openes_keeps_total_variance_and_tilts_towards_the_guide() -> None:
    es = OpenES(sigma=1.0, learning_rate=0.1, population=40_000, guide_weight=0.5)
    state = es.init({"a": jnp.zeros(4)})
    guide = {"a": jnp.array([1.0, 0.0, 0.0, 0.0])}
    _, noise = es.ask(state, jax.random.key(2), guide)
    var = np.asarray(jnp.var(noise, axis=0))
    assert var.sum() == pytest.approx(4.0, rel=0.03)  # isotropic noise has total variance d
    assert var[0] == pytest.approx(0.5 + 0.5 * 4, rel=0.05)  # (1 - w) + w d along the guide
    np.testing.assert_allclose(var[1:], 0.5, rtol=0.05)


def test_eggroll_perturbation_is_low_rank_with_unit_variance() -> None:
    eg = Eggroll(sigma=1.0, learning_rate=0.1, population=4000, rank=2)
    state = eg.init({"W": jnp.zeros((5, 3)), "b": jnp.zeros(2)})
    _, noise = eg.ask(state, jax.random.key(3))
    ranks = [int(np.linalg.matrix_rank(np.asarray(e))) for e in noise["W"][:20]]
    assert max(ranks) <= 2
    assert float(jnp.var(noise["W"])) == pytest.approx(1.0, rel=0.05)
    np.testing.assert_array_equal(np.asarray(noise["W"][:2000]), -np.asarray(noise["W"][2000:]))


def test_eggroll_converges_on_a_matrix_target() -> None:
    target = jax.random.normal(jax.random.key(4), (6, 4))

    def loss(p: dict) -> jax.Array:
        return jnp.sum((p["W"] - target) ** 2) + jnp.sum((p["b"] - 1.0) ** 2)

    eg = Eggroll(sigma=0.05, learning_rate=0.02, population=64, rank=1)
    state = eg.init({"W": jnp.zeros((6, 4)), "b": jnp.zeros(2)})
    start = float(loss(eg.mean(state)))
    state = run(eg, state, loss, 1500, 5)
    assert float(loss(eg.mean(state))) < 1e-3 * start


def test_categorical_search_finds_the_best_option_under_noise() -> None:
    cs = CategoricalSearch(
        options=(("closure", 3), ("scheme", 2)), learning_rate=1.0, population=16
    )
    table = jnp.array([[2.0, 2.5], [0.5, 1.5], [1.0, 1.2]])
    noise_key = jax.random.key(6)

    def loss(p: dict) -> jax.Array:
        jitter = 0.2 * jax.random.normal(
            jax.random.fold_in(noise_key, p["closure"] * 7 + p["scheme"])
        )
        return table[p["closure"], p["scheme"]] + jitter

    state = run(cs, cs.init(), loss, 150, 7)
    best = cs.mean(state)
    assert (int(best["closure"]), int(best["scheme"])) == (1, 0)
    probs = cs.probabilities(state)
    assert float(probs["closure"].sum()) == pytest.approx(1.0)
    assert float(probs["closure"][1]) > 0.9


def test_integer_search_finds_the_optimum_and_stays_in_bounds() -> None:
    isr = IntegerSearch(bounds=(("lag", 0, 40),), sigma=2.0, learning_rate=4.0, population=16)
    state = isr.init({"lag": 3})
    seen: list[int] = []

    def loss(p: dict) -> jax.Array:
        return (p["lag"] - 17.0) ** 2

    members, _ = isr.ask(state, jax.random.key(8))
    seen.extend(np.asarray(members["lag"]).tolist())
    state = run(isr, state, loss, 200, 9)
    assert int(isr.mean(state)["lag"]) == 17
    assert all(isinstance(v, int) and 0 <= v <= 40 for v in seen)


@pytest.mark.parametrize("n", [1, 3])
def test_population_rules(n: int) -> None:
    with pytest.raises(ValueError, match="population"):
        OpenES(sigma=0.1, learning_rate=0.1, population=n).init({"a": jnp.zeros(1)})
