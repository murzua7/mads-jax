"""CMA-ES against its golden reference trajectory, CMA-ES in the hybrid step, and the
Levenberg-Marquardt hybrid."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mads_jax.inference import (
    CMAES,
    CategoricalSearch,
    cma_settings,
    init_hybrid,
    lm_refit,
    make_hybrid_step,
    make_lm_hybrid_step,
)
from mads_jax.inference.hybrid import LMState

jax.config.update("jax_enable_x64", True)
REF = json.loads((Path(__file__).parent / "data" / "cma_reference.json").read_text())
A = np.array([1.0, 4.0, 9.0, 0.5])
X0 = np.array([0.3, -0.2, 0.1, 0.7])


def test_cma_reproduces_reference() -> None:
    """Every generation's mean, sigma and covariance matrix C must match the golden reference
    trajectory (Hansen defaults, n=4, seed=3, sigma0=0.1, 12 generations).

    Different BLAS backends can differ by one unit in the last place (2.8e-17 absolute in the
    mean). A one-unit nudge grows to at most 3.1e-12 relative over these 12 generations, so the
    test allows a relative 1e-10, far below any change to the algorithm, such as reversed
    recombination weights."""
    es = CMAES(sigma0=REF["sigma0"], seed=REF["seed"])
    state = es.init({"x": jnp.zeros(REF["n"])})
    assert es.settings(state).pop == REF["pop"] and es.settings(state).parents == REF["parents"]
    for want in REF["generations"]:
        members, steps = es.ask(state)
        losses = np.sum(A * (np.asarray(members["x"]) - X0) ** 2, axis=1)
        state = es.tell(state, steps, losses)
        assert state.generation == want["generation"]
        np.testing.assert_allclose(state.mean, np.asarray(want["mean"]), rtol=1e-10, atol=1e-15)
        assert state.sigma == pytest.approx(want["sigma"], rel=1e-10)
        np.testing.assert_allclose(state.C, np.asarray(want["C"]), rtol=1e-10, atol=1e-15)


def test_cma_settings_follow_hansen_defaults() -> None:
    k = cma_settings(10)
    assert (k.pop, k.parents) == (4 + int(3 * np.log(10)), (4 + int(3 * np.log(10))) // 2)
    assert k.weights.sum() == pytest.approx(1.0)
    assert np.all(np.diff(k.weights) < 0)


def test_cma_converges_on_a_badly_scaled_quadratic() -> None:
    scale = np.array([1.0, 100.0, 0.01, 10.0])
    es = CMAES(sigma0=0.5, seed=0)
    state = es.init({"x": jnp.zeros(4)})
    for _ in range(400):
        members, steps = es.ask(state)
        losses = np.sum(scale * (np.asarray(members["x"]) - 1.0) ** 2, axis=1)
        state = es.tell(state, steps, losses)
    assert float(np.sum(scale * (np.asarray(es.mean(state)["x"]) - 1.0) ** 2)) < 1e-8


def test_cma_runs_in_the_hybrid_step() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        return (g["a"] - 2.0) ** 2 + jnp.sum((s["x"] - jnp.array([0.5, -1.0])) ** 2)

    es = CMAES(sigma0=0.3, seed=1)
    opt = optax.adam(0.05)
    state = init_hybrid(es, opt, {"a": jnp.asarray(0.0)}, {"x": jnp.zeros(2)})
    step = make_hybrid_step(loss, es, opt)
    for key in jax.random.split(jax.random.key(0), 200):
        state, info = step(state, key)
    assert float(info["loss_at_mean"]) < 1e-3


def test_lm_hybrid_fits_a_linear_model_and_picks_its_closure() -> None:
    x = jnp.linspace(0.0, 1.0, 30)
    y = 1.5 * x + 0.3  # closure 0, slope 1.5 and intercept 0.3

    def residual(g: dict, s: dict) -> jax.Array:
        forms = jnp.stack([g["w"][0] * x + g["w"][1], g["w"][0] * x**2 + g["w"][1]])
        return forms[s["closure"]] - y

    strategy = CategoricalSearch(options=(("closure", 2),), learning_rate=1.0, population=8)
    state = LMState({"w": jnp.zeros(2)}, jnp.asarray(1.0), strategy.init())
    step = make_lm_hybrid_step(residual, strategy, step_cap=1.0)
    losses = []
    for key in jax.random.split(jax.random.key(1), 60):
        state, info = step(state, key)
        losses.append(float(info["loss_mean"]))
    assert float(strategy.probabilities(state.search_state)["closure"][0]) > 0.9
    # The gradient half moved: the members' loss fell by orders of magnitude and the slope came
    # close to 1.5 (a gradient half that never steps leaves w at zero and fails here).
    assert losses[-1] < 1e-2 * losses[0]
    assert abs(float(state.grad_params["w"][0]) - 1.5) < 0.5
    # Limit (a) of the review: the hybrid fits the loss averaged over the search distribution,
    # so while the other closure keeps some probability the slope is pulled away from 1.5 ...
    assert abs(float(state.grad_params["w"][0]) - 1.5) > 1e-3
    # ... and a refit at the chosen closure recovers it.
    fitted = lm_refit(residual, state.grad_params, strategy.mean(state.search_state))
    np.testing.assert_allclose(np.asarray(fitted["w"]), [1.5, 0.3], atol=1e-8)


def test_lm_hybrid_refuses_a_host_strategy() -> None:
    with pytest.raises(ValueError, match="host strategy"):
        make_lm_hybrid_step(lambda g, s: g, CMAES(sigma0=0.1, seed=0))
