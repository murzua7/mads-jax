"""Published observations: statistics computed at the end of a step that closures read a step later.

An observation can be marked ``published``, so that mechanisms read it as agents read
a published statistic, and can read last step's value of an observation through ``lags``.
These tests cover the model layer's behaviour:

- a closure reads ``obs.<name>`` and sees the value computed at the end of the previous step;
- an observation reads ``lag.<name>``, the previous step's value of an observation it lags;
- at the opening, an observation without lags is computed from the opening state, and one with
  lags needs its opening value given, since that value depends on the quarter before;
- the build lists every closure read of a statistic with the step position of its writer, which
  is the end of the step, so every such read is of the previous step;
- the audit counts a read of a published observation toward C3 and lists published observations
  no closure reads as open loops.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import mechanism

from mads_jax import BuildError
from mads_jax.audit import ABSENT, SATISFIED, audit
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.simulate import simulate, with_observations

jax.config.update("jax_enable_x64", True)

KEY = jax.random.key(0)
OPENING_PRICES = (1.0, 2.0, 3.0)
SPEED = 0.1
DEFINITION = "rank 1: definition"


def prices_ontology() -> Ontology:
    """Three firms whose prices rise each step by a share of the last published mean price."""
    o = Ontology("published-prices")
    o.agent_type("firms", capacity=3)
    o.quantity("firms", "price", "signal", unit="eur")
    mechanism(o, "pricing", sets=["firms.price"])
    o.observation(
        "mean_price", reads=["firms.price"], credential=DEFINITION, tier=0, published=True
    )
    o.observation(
        "inflation",
        reads=["firms.price"],
        credential=DEFINITION,
        tier=0,
        scored=False,
        published=True,
        lags=["mean_price"],
    )
    o.observation(
        "cumulative",
        reads=["firms.price"],
        credential=DEFINITION,
        tier=0,
        scored=False,
        lags=["cumulative"],
    )
    o.observation("level", reads=["firms.price"], credential=DEFINITION, tier=0, scored=False)
    o.observation(
        "growth", reads=["firms.price"], credential=DEFINITION, tier=0, scored=False, lags=["level"]
    )
    o.opening("synthetic prices", sources=["synthetic"])
    return o


def model(
    reads: tuple[str, ...] = ("firms.price", "obs.mean_price"),
    observe: tuple[str, ...] = ("mean_price", "inflation", "cumulative"),
) -> Model:
    m = Model(prices_ontology())
    m.param("speed", SPEED, "positive", mechanism="pricing")

    def pricing(q: Any, p: Any) -> dict[str, Any]:
        published = q.obs.mean_price if "obs.mean_price" in reads else jnp.mean(q.firms.price)
        return {"firms.price": q.firms.price + p.speed * published}

    # the rule moves last step's price, which it also writes
    m.implements("pricing", reads=reads, previous_step=("firms.price",))(pricing)
    maps = {
        "mean_price": lambda q: jnp.mean(q.firms.price),
        "inflation": lambda q: jnp.mean(q.firms.price) / q.lag.mean_price - 1.0,
        "cumulative": lambda q: q.lag.cumulative + jnp.mean(q.firms.price),
        "level": lambda q: jnp.mean(q.firms.price),
        "growth": lambda q: jnp.mean(q.firms.price) / q.lag.level - 1.0,
    }
    for name in observe:
        m.observe(name, maps[name])
    return m


def opening(bm: Any, given: dict[str, float] | None = None) -> tuple[Any, Any]:
    state, statics = bm.zeros()
    state["agents"]["firms"]["price"] = jnp.asarray(OPENING_PRICES)
    if given is not None:
        state = with_observations(bm, state, statics, given=given)
    return state, statics


GIVEN = {"inflation": 0.0, "cumulative": 10.0}


def hand_means(steps: int) -> list[float]:
    """The mean price at the opening and after each step, by hand: every step adds SPEED times the
    mean published at the end of the step before, the opening's at the first step."""
    prices = np.asarray(OPENING_PRICES)
    means = [float(prices.mean())]
    for _ in range(steps):
        prices = prices + SPEED * means[-1]
        means.append(float(prices.mean()))
    return means


# ------------------------------------------------------------------------- reading a step later
def test_a_closure_reads_a_published_observation_a_step_later() -> None:
    bm = model().build()
    state, statics = opening(bm, GIVEN)
    _, traj = simulate(bm, bm.init_params(), state, statics, 3, KEY)
    means = hand_means(3)  # 2.0, 2.2, 2.42, 2.662: a stale opening value would give 2.2, 2.4, 2.6
    np.testing.assert_allclose(traj.observations["mean_price"], means[1:], rtol=1e-14)


def test_a_lag_reads_the_previous_steps_value() -> None:
    bm = model().build()
    state, statics = opening(bm, GIVEN)
    _, traj = simulate(bm, bm.init_params(), state, statics, 3, KEY)
    means = hand_means(3)
    growth = [means[i + 1] / means[i] - 1.0 for i in range(3)]
    np.testing.assert_allclose(traj.observations["inflation"], growth, rtol=1e-13)
    np.testing.assert_allclose(
        traj.observations["cumulative"], 10.0 + np.cumsum(means[1:]), rtol=1e-14
    )


def test_a_roll_continued_from_its_final_state_matches_one_long_roll() -> None:
    bm = model().build()
    params = bm.init_params()
    state, statics = opening(bm, GIVEN)
    _, whole = simulate(bm, params, state, statics, 4, KEY)
    middle, first = simulate(bm, params, state, statics, 2, KEY)
    _, second = simulate(bm, params, middle, statics, 2, KEY, step_offset=2)
    for name in ("mean_price", "inflation", "cumulative"):
        joined = jnp.concatenate([first.observations[name], second.observations[name]])
        np.testing.assert_array_equal(whole.observations[name], joined)


def test_the_published_read_carries_the_gradient() -> None:
    bm = model().build()
    state, statics = opening(bm, GIVEN)
    raw = bm.init_params()

    def last_mean(speed_raw: Any) -> Any:
        params = dict(raw)
        params["speed"] = speed_raw
        _, traj = simulate(bm, params, state, statics, 3, KEY)
        return traj.observations["mean_price"][-1]

    x0, h = jnp.asarray(raw["speed"], jnp.float64), 1e-6
    exact = jax.grad(last_mean)(x0)
    central = (last_mean(x0 + h) - last_mean(x0 - h)) / (2 * h)
    np.testing.assert_allclose(exact, central, rtol=1e-7)


def test_the_layout_accepts_a_state_that_carries_observations() -> None:
    bm = model().build()
    state, statics = opening(bm, GIVEN)
    final, _ = simulate(bm, bm.init_params(), state, statics, 2, KEY)
    assert set(final["obs"]) == {"mean_price", "inflation", "cumulative"}
    bm.layout.validate(final, statics)


# ------------------------------------------------------------------------------ opening values
def test_an_observation_without_lags_opens_from_the_opening_state() -> None:
    bm = model().build()
    state, _ = opening(bm, GIVEN)
    assert float(state["obs"]["mean_price"]) == 2.0
    assert float(state["obs"]["cumulative"]) == 10.0


def test_an_observation_with_lags_needs_its_opening_value() -> None:
    bm = model().build()
    state, statics = opening(bm)
    with pytest.raises(BuildError, match=r"cumulative.*inflation.*with_observations"):
        simulate(bm, bm.init_params(), state, statics, 1, KEY)
    with pytest.raises(BuildError, match=r"needs.*inflation"):
        with_observations(bm, state, statics, given={"cumulative": 10.0})


def test_opening_values_are_refused_where_they_would_not_be_used() -> None:
    bm = model().build()
    state, statics = opening(bm)
    with pytest.raises(BuildError, match=r"mean_price.*opening state"):
        with_observations(bm, state, statics, given={**GIVEN, "mean_price": 5.0})
    with pytest.raises(BuildError, match=r"level.*carries no value"):
        with_observations(bm, state, statics, given={**GIVEN, "level": 1.0})
    with pytest.raises(BuildError, match=r"inflation.*shape"):
        with_observations(bm, state, statics, given={**GIVEN, "inflation": jnp.zeros(3)})


# ------------------------------------------------------------------------------ build refusals
def test_reading_an_unpublished_observation_is_refused() -> None:
    m = model(reads=("firms.price", "obs.cumulative"))
    with pytest.raises(BuildError, match=r"obs\.cumulative.*not published"):
        m.build()


def test_reading_something_that_is_not_an_observation_is_refused() -> None:
    m = model(reads=("firms.price", "obs.median_price"))
    with pytest.raises(BuildError, match=r"obs\.median_price.*not an observation"):
        m.build()


def test_a_published_observation_needs_an_implementation() -> None:
    m = model(observe=("mean_price", "cumulative"))
    with pytest.raises(BuildError, match=r"published observation inflation has no implementation"):
        m.build()


def test_an_observation_whose_lag_has_no_implementation_is_refused() -> None:
    m = model(observe=("mean_price", "inflation", "cumulative", "growth"))
    with pytest.raises(BuildError, match=r"growth lags level, which has no implementation"):
        m.build()


def test_a_readout_may_not_read_a_published_observation() -> None:
    m = model()
    m.aggregate("echo", lambda q: q.obs.mean_price, reads=("obs.mean_price",))
    with pytest.raises(BuildError, match=r"may read only the state"):
        m.build()


# ------------------------------------------------------------------------ the read schedule
def test_the_build_lists_every_read_of_a_statistic_with_its_writer() -> None:
    bm = model().build()
    rows = [
        (r.reader, r.position, r.statistic, r.writer_position) for r in bm.report.statistic_reads
    ]
    assert rows == [("pricing/only", 0, "obs.mean_price", 1)]
    assert all(r.position < r.writer_position for r in bm.report.statistic_reads)
    assert "previous step" in str(bm.report.statistic_reads[0])


# ------------------------------------------------------------------------------------ the audit
def test_the_audit_counts_a_published_read_toward_c3() -> None:
    a = audit(model().build())
    mark, reason = a.row["C3"]
    assert mark == SATISFIED and "obs.mean_price" in reason
    assert "obs.inflation" in a.departures["open loops"]


def test_without_a_published_read_c3_is_absent() -> None:
    a = audit(model(reads=("firms.price",)).build())
    assert a.row["C3"][0] == ABSENT
    assert {"obs.mean_price", "obs.inflation"} <= set(a.departures["open loops"])
