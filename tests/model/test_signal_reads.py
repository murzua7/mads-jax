"""When a closure reads a signal, this step's value or last step's.

A signal is set by one mechanism, at that mechanism's place in the step. A closure that runs after
the writer reads this step's value. A closure that runs before it, or the writer itself, reads the
value the writer left last step. The second kind is easy to get wrong silently, so the build lists
every closure read of a signal with the reader's and the writers' positions, and refuses a
previous-step read unless the closure declares it in ``previous_step``.

The example is a wage anchor: a targets phase reads a consumer price index that a closing
aggregation phase writes at the end of the quarter, so the anchor reads last quarter's
index.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import mechanism

from mads_jax import BuildError
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)

KEY = jax.random.key(0)


def anchor_ontology() -> Ontology:
    """Firms set a wage anchor from the price index, then their prices, and the index is
    computed from the prices last."""
    o = Ontology("wage-anchor")
    o.agent_type("public", capacity=1)
    o.agent_type("firms", capacity=3)
    o.quantity("public", "cpi", "signal", unit="index")
    o.quantity("firms", "wage_anchor", "signal", unit="index")
    o.quantity("firms", "price", "signal", unit="eur")
    mechanism(o, "targets", sets=["firms.wage_anchor"])
    mechanism(o, "pricing", sets=["firms.price"])
    mechanism(o, "aggregation", sets=["public.cpi"])
    o.observation("anchor", reads=["firms.wage_anchor"], credential="rank 1: definition", tier=0)
    o.opening("synthetic", sources=["synthetic"])
    return o


def anchor_model(
    targets_declares: tuple[str, ...] = ("public.cpi",),
    pricing_declares: tuple[str, ...] = ("firms.price",),
    aggregation_declares: tuple[str, ...] = (),
) -> Model:
    m = Model(anchor_ontology())

    @m.implements("targets", reads=("public.cpi",), previous_step=targets_declares)
    def targets(q: Any, p: Any) -> dict[str, Any]:
        return {"firms.wage_anchor": jnp.full(3, q.public.cpi[0])}

    @m.implements("pricing", reads=("firms.price",), previous_step=pricing_declares)
    def pricing(q: Any, p: Any) -> dict[str, Any]:
        return {"firms.price": 1.1 * q.firms.price}

    @m.implements("aggregation", reads=("firms.price",), previous_step=aggregation_declares)
    def aggregation(q: Any, p: Any) -> dict[str, Any]:
        return {"public.cpi": jnp.mean(q.firms.price)[None]}

    m.observe("anchor", lambda q: jnp.mean(q.firms.wage_anchor))
    return m


def test_the_wage_anchor_reads_last_quarters_price_index() -> None:
    bm = anchor_model().build()
    state, statics = bm.zeros()
    state["agents"]["firms"]["price"] = jnp.asarray([1.0, 2.0, 3.0])
    state["agents"]["public"]["cpi"] = jnp.asarray([2.0])
    _, traj = simulate(bm, bm.init_params(), state, statics, 3, KEY)
    # by hand: the index is 2.0 at the opening, then 2.2, 2.42 and 2.662 after each step, and the
    # anchor set at the start of each step holds the index of the step before: 2.0, 2.2, 2.42
    np.testing.assert_allclose(traj.observations["anchor"], [2.0, 2.2, 2.42], rtol=1e-14)


def test_the_build_lists_every_signal_read_with_its_timing() -> None:
    bm = anchor_model().build()
    rows = [
        (r.reader, r.position, r.signal, r.writer_positions, r.timing, r.declared)
        for r in bm.report.signal_reads
    ]
    assert rows == [
        ("targets/only", 0, "public.cpi", (2,), "previous step", True),
        ("pricing/only", 1, "firms.price", (1,), "previous step", True),
        ("aggregation/only", 2, "firms.price", (1,), "same step", False),
    ]
    assert "aggregation" in str(bm.report.signal_reads[0])
    assert "last step's value" in str(bm.report.signal_reads[0])


def test_an_undeclared_read_of_a_signal_written_later_is_refused() -> None:
    with pytest.raises(BuildError, match=r"targets/only.*public\.cpi.*aggregation.*previous_step"):
        anchor_model(targets_declares=()).build()


def test_an_undeclared_read_of_a_closures_own_signal_is_refused() -> None:
    with pytest.raises(BuildError, match=r"pricing/only.*firms\.price.*previous_step"):
        anchor_model(pricing_declares=()).build()


def test_a_same_step_read_declared_as_previous_is_refused() -> None:
    with pytest.raises(BuildError, match=r"aggregation/only.*firms\.price.*same step"):
        anchor_model(aggregation_declares=("firms.price",)).build()


def test_previous_step_names_only_declared_reads() -> None:
    m = Model(anchor_ontology())
    with pytest.raises(BuildError, match=r"previous_step.*public\.index.*not among its reads"):
        m.implements("targets", reads=("public.cpi",), previous_step=("public.index",))
