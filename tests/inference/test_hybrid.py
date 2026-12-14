"""Hybrid training: gradient and gradient-free halves in one step, and the two diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import mads_jax.smooth as S
from mads_jax.inference import (
    CategoricalSearch,
    IntegerSearch,
    OpenES,
    init_hybrid,
    make_hybrid_step,
    surrogate_check,
    surrogate_curve,
    zero_gradient_report,
)

jax.config.update("jax_enable_x64", True)

X = jnp.linspace(0.0, 1.0, 50)
Y = 2.0 * jnp.sin(3.0 * X)  # the truth: closure 1 (the sine) with theta = 2


def closure_loss(g: dict, s: dict) -> jax.Array:
    branches = jnp.stack([g["theta"] * X, g["theta"] * jnp.sin(3.0 * X), g["theta"] * X**2])
    return jnp.mean((branches[s["closure"]] - Y) ** 2)


def test_hybrid_step_recovers_both_the_continuous_value_and_the_closure() -> None:
    strategy = CategoricalSearch(options=(("closure", 3),), learning_rate=1.0, population=16)
    opt = optax.adam(0.05)
    state = init_hybrid(strategy, opt, {"theta": jnp.asarray(0.5)}, None)
    step = make_hybrid_step(closure_loss, strategy, opt)
    for key in jax.random.split(jax.random.key(0), 300):
        state, info = step(state, key)
    assert float(state.grad_params["theta"]) == pytest.approx(2.0, abs=1e-3)
    assert float(strategy.probabilities(state.search_state)["closure"][1]) > 0.95
    assert float(info["loss_min"]) < 1e-6


def test_the_gradient_half_uses_the_average_over_members() -> None:
    """One step from a known state: the Optax update must equal the update of the mean of the
    members' gradients, computed by hand."""
    strategy = IntegerSearch(bounds=(("k", 0, 10),), sigma=2.0, learning_rate=1.0, population=8)

    def loss(g: dict, s: dict) -> jax.Array:
        return (g["w"] - s["k"]) ** 2

    opt = optax.sgd(0.1)
    state = init_hybrid(strategy, opt, {"w": jnp.asarray(1.0)}, {"k": 5})
    key = jax.random.key(1)
    members, _ = strategy.ask(state.search_state, key)
    expected_grad = float(jnp.mean(2.0 * (1.0 - members["k"])))
    new, _ = make_hybrid_step(loss, strategy, opt)(state, key)
    assert float(new.grad_params["w"]) == pytest.approx(1.0 - 0.1 * expected_grad, rel=1e-12)


def test_guided_search_runs_and_improves() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        return (g["a"] - 1.0) ** 2 + jnp.sum((s["t"] - jnp.array([0.5, -0.5])) ** 2)

    strategy = OpenES(sigma=0.05, learning_rate=0.02, population=16, guide_weight=0.5)
    opt = optax.adam(0.05)
    state = init_hybrid(strategy, opt, {"a": jnp.asarray(0.0)}, {"t": jnp.zeros(2)})
    step = make_hybrid_step(loss, strategy, opt)
    start = float(loss(state.grad_params, strategy.mean(state.search_state)))
    for key in jax.random.split(jax.random.key(2), 400):
        state, _ = step(state, key)
    assert float(loss(state.grad_params, strategy.mean(state.search_state))) < 0.05 * start


def test_zero_gradient_report_names_a_parameter_behind_a_discrete_site() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        headcount = S.keep("headcount", jnp.round(g["a"]), "workers are whole people")
        return (headcount - 3.0) ** 2 + (g["b"] - 1.0) ** 2 + 0.0 * s["c"].sum()

    report = zero_gradient_report(
        loss, {"a": jnp.asarray(1.2), "b": jnp.asarray(0.0)}, {"c": jnp.zeros((4, 2))}
    )
    assert list(report) == ["['a']"]
    assert report["['a']"].startswith("behind mads_discrete__headcount")


def test_zero_gradient_report_tells_a_structural_zero_from_a_discrete_site() -> None:
    """A parameter multiplied by a factor frozen at zero is reported as a structural zero."""

    def loss(g: dict, s: dict) -> jax.Array:
        frozen_mpc = 0.0
        unused = 0.0 * g["c"]
        return (
            (frozen_mpc * g["share"] - 1.0) ** 2 + (g["b"] - 1.0) ** 2 + unused + 0.0 * s["x"].sum()
        )

    params = {"b": jnp.asarray(0.0), "c": jnp.asarray(1.0), "share": jnp.asarray(0.3)}
    report = zero_gradient_report(loss, params, {"x": jnp.zeros((2, 1))})
    assert set(report) == {"['c']", "['share']"}
    assert report["['share']"].startswith("structural zero")


def test_zero_gradient_report_names_an_unused_parameter() -> None:
    def loss(g: dict, s: dict) -> jax.Array:
        return (g["b"] - 1.0) ** 2 + 0.0 * s["x"].sum()

    report = zero_gradient_report(
        loss, {"b": jnp.asarray(0.0), "z": jnp.asarray(2.0)}, {"x": jnp.zeros((2, 1))}
    )
    assert report == {"['z']": "unused: the loss does not depend on it"}


def test_hybrid_step_reports_the_loss_at_the_search_mean() -> None:
    strategy = CategoricalSearch(options=(("closure", 3),), learning_rate=1.0, population=16)
    opt = optax.adam(0.05)
    state = init_hybrid(strategy, opt, {"theta": jnp.asarray(0.5)}, None)
    state, info = make_hybrid_step(closure_loss, strategy, opt)(state, jax.random.key(9))
    expected = closure_loss(state.grad_params, strategy.mean(state.search_state))
    assert float(info["loss_at_mean"]) == pytest.approx(float(expected), rel=1e-12)


def test_surrogate_curve_sweeps_sigma_with_common_directions() -> None:
    def loss(p: dict) -> jax.Array:
        return jnp.sum(S.relu("srg_curve", p["w"] * X - 0.3, 0.05))

    curve = surrogate_curve(
        loss, {"w": jnp.asarray(1.0)}, jax.random.key(5), (0.001, 0.01, 0.1), 2000
    )
    assert [round(s, 3) for s, _, _ in curve] == [0.001, 0.01, 0.1]
    assert all(np.isfinite(c) and np.isfinite(r) for _, c, r in curve)


def test_discrete_site_is_named_and_needs_a_reason() -> None:
    text = str(jax.make_jaxpr(lambda v: S.keep("headcount", jnp.round(v), "whole people"))(1.0))
    assert "mads_discrete__headcount" in text
    with pytest.raises(ValueError, match="needs a reason"):
        S.keep("headcount", 1.0, "")


def test_surrogate_check_agrees_away_from_kinks_and_reports_the_bias() -> None:
    def loss(p: dict) -> jax.Array:
        return jnp.sum(S.relu("srg_relu", p["w"] * X - 0.3, 0.05))

    out = surrogate_check(loss, {"w": jnp.asarray(1.0)}, jax.random.key(3), 0.01, 4000)
    assert float(out["all:cosine"]) > 0.99
    assert 0.9 < float(out["all:norm_ratio"]) < 1.2


def test_surrogate_check_flags_a_stand_in_that_misleads() -> None:
    """A step whose smooth slope points one way while the exact loss, here flat, has none:
    the smooth gradient is non-zero and the exact estimate is about zero."""

    def loss(p: dict) -> jax.Array:
        return jnp.sum(S.step("srg_step", p["w"] * X, 10.0, 5.0))

    out = surrogate_check(loss, {"w": jnp.asarray(1.0)}, jax.random.key(4), 0.01, 2000)
    assert float(out["all:norm_ratio"]) < 0.05
    assert np.isfinite(float(out["all:cosine"]))
