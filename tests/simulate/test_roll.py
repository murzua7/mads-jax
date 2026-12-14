"""The roll: conservation at every step, gradients, the truncation window, inputs and dates,
and hybrid training that searches over closures."""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from builders import REPO, load_example

from mads_jax import BuildError
from mads_jax.inference import CategoricalSearch, init_hybrid, make_hybrid_step
from mads_jax.ledger import rounding_bound
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(REPO / "examples" / "sir_typed_contacts"))
import sir_model as epidemic  # noqa: E402

N, T = 400, 30
KEY = jax.random.key(0)
INPUTS = epidemic.lockdown_schedule(T)


@pytest.fixture(scope="module")
def setup():  # type: ignore[no-untyped-def]
    bm = epidemic.build_model(
        load_example("sir_typed_contacts").build_ontology(N),
        select={"transmission": "frequency_dependent"},
    )
    state, statics = epidemic.opening(bm, infected=8)
    return bm, state, statics


def run(bm, state, statics, params, **kw):  # type: ignore[no-untyped-def]
    kw.setdefault("dates", epidemic.weekly_dates(T))
    return simulate(bm, params, state, statics, kw.pop("steps", T), KEY, inputs=INPUTS, **kw)


def test_population_is_conserved_at_every_step(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    _, traj = jax.jit(lambda p: run(bm, s, k, p))(bm.init_params())
    pop = np.asarray(traj.totals["group:population"])
    bound = float(rounding_bound(jnp.asarray(2.0 * N), 3 * N))
    assert pop.shape == (T,)
    assert np.max(np.abs(pop - N)) <= bound
    assert float(traj.observations["prevalence"].max()) > 0.05  # the epidemic actually spreads


def test_gradient_matches_finite_differences(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    raw = bm.init_params()

    def loss(beta_raw: jax.Array) -> jax.Array:
        p = dict(raw, beta=beta_raw)
        return jnp.sum(run(bm, s, k, p)[1].observations["prevalence"] ** 2)

    g = float(jax.grad(loss)(raw["beta"]))
    h = 1e-5
    fd = (float(loss(raw["beta"] + h)) - float(loss(raw["beta"] - h))) / (2 * h)
    assert g == pytest.approx(fd, rel=1e-5)


def test_window_cuts_later_blocks_but_keeps_the_opening_gradient(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    params = bm.init_params()

    def at(step: int, window: int):  # type: ignore[no-untyped-def]
        def f(i0: jax.Array) -> jax.Array:
            st = dict(s)
            st["agents"] = dict(s["agents"])
            st["agents"]["people"] = dict(s["agents"]["people"], i=i0)
            return run(bm, st, k, params, window=window)[1].observations["prevalence"][step]

        return float(jnp.sum(jnp.abs(jax.grad(f)(s["agents"]["people"]["i"]))))

    assert at(3, window=5) > 0.0  # inside the first block, the opening keeps its gradient
    assert at(12, window=5) == 0.0  # beyond a cut, the opening receives none
    assert at(12, window=0) > 0.0  # without a window, it does


def test_remat_gives_the_same_gradient(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    params = bm.init_params()

    def loss(p, remat):  # type: ignore[no-untyped-def]
        return jnp.sum(run(bm, s, k, p, remat=remat)[1].observations["prevalence"])

    a = jax.grad(lambda p: loss(p, False))(params)
    b = jax.grad(lambda p: loss(p, True))(params)
    for name in params:
        assert float(a[name]) == pytest.approx(float(b[name]), rel=1e-12, abs=1e-15)


def test_missing_inputs_and_out_of_window_dates_are_refused(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    params = bm.init_params()
    with pytest.raises(BuildError, match="has no 'stay_at_home'"):
        simulate(bm, params, s, k, T, KEY)
    simulate(bm, params, s, k, T, KEY, inputs=INPUTS, dates=epidemic.weekly_dates(T))
    late = epidemic.weekly_dates(T, first="2020-11-02")
    with pytest.raises(BuildError, match="rule O3 refuses an undated fact"):
        simulate(bm, params, s, k, T, KEY, inputs=INPUTS, dates=late)


def test_vmap_over_parameters(setup) -> None:  # type: ignore[no-untyped-def]
    bm, s, k = setup
    raw = bm.init_params()
    betas = jnp.log(jnp.array([0.1, 0.3, 0.6]))
    peaks = jax.vmap(
        lambda b: run(bm, s, k, dict(raw, beta=b))[1].observations["prevalence"].max()
    )(betas)
    assert float(peaks[0]) < float(peaks[1]) < float(peaks[2])


def test_hybrid_training_finds_the_closure_that_generated_the_data() -> None:
    """Data from the frequency-dependent closure with beta = 0.25. Search picks the closure,
    gradients fit the continuous parameters, in one hybrid loop."""
    o = load_example("sir_typed_contacts").build_ontology(N)
    truth = epidemic.build_model(o, select={"transmission": "frequency_dependent"})
    s, k = epidemic.opening(truth, infected=8)
    raw = dict(truth.init_params(), beta=jnp.log(0.25))
    target = run(truth, s, k, raw)[1].observations["prevalence"]

    bm = epidemic.build_model(o, select={"transmission": "search"})
    grad, search, held = bm.split(bm.init_params())

    def loss(g: dict, sr: dict) -> jax.Array:
        p = bm.merge(g, sr, held)
        return jnp.mean((run(bm, s, k, p)[1].observations["prevalence"] - target) ** 2)

    strategy = CategoricalSearch(options=bm.search_options(), learning_rate=1.0, population=8)
    opt = optax.adam(0.05)
    state = init_hybrid(strategy, opt, grad, search)
    step = make_hybrid_step(loss, strategy, opt)
    for key in jax.random.split(jax.random.key(1), 120):
        state, info = step(state, key)
    probs = strategy.probabilities(state.search_state)["transmission__closure"]
    assert float(probs[1]) > 0.9  # frequency_dependent is the second implemented closure
    assert float(jnp.exp(state.grad_params["beta"])) == pytest.approx(0.25, rel=0.05)
    assert float(info["loss_at_mean"]) < 1e-5


def test_one_step_matches_a_hand_calculation(setup) -> None:  # type: ignore[no-untyped-def]
    """An ill person has no susceptible share left, so only recovery moves them: after one step
    their infected share is 1 - gamma and their recovered share is gamma."""
    bm, s, k = setup
    params = bm.init_params()
    gamma = float(bm.values(params)["gamma"])
    ill = int(np.argmax(np.asarray(s["agents"]["people"]["i"])))
    final, _ = run(bm, s, k, params, steps=1)
    assert float(final["agents"]["people"]["i"][ill]) == pytest.approx(1.0 - gamma, rel=1e-12)
    assert float(final["agents"]["people"]["r"][ill]) == pytest.approx(gamma, rel=1e-12)
