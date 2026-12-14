"""The model builder: what it accepts, and every build-time refusal."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import REPO, load_example

from mads_jax import BuildError
from mads_jax.model import BuiltModel, Model

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(REPO / "examples" / "sir_typed_contacts"))
import sir_model as epidemic  # noqa: E402

N = 400


def onto():  # type: ignore[no-untyped-def]
    return load_example("sir_typed_contacts").build_ontology(N)


def base(phase: Callable[..., Any] | None = None, reads: tuple[str, ...] = ("people.i",)) -> Model:
    """A model of the epidemic ontology whose recovery closure is ``phase``."""
    m = Model(onto())
    m.param("beta", 0.3, "positive", mechanism="transmission")
    m.param("gamma", 0.1, "unit", mechanism="recovery")

    @m.implements("transmission", reads=("people.s", "people.i", "rel.household"))
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": 0.1 * q.rel.household.push(q.people.i) * q.people.s * p.beta}

    m.implements("recovery", reads=reads)(
        phase or (lambda q, p: {"recovering": p.gamma * q.people.i})
    )
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    return m


def test_the_epidemic_model_builds_cleanly() -> None:
    bm = epidemic.build_model(onto())
    assert isinstance(bm, BuiltModel)
    assert bm.report.warnings == []
    assert [m for m, _, _ in bm.steps] == ["transmission", "recovery"]
    assert len(bm.hash) == 64


def test_parameters_split_by_how_they_train() -> None:
    bm = epidemic.build_model(onto())
    grad, search, held = bm.split(bm.init_params())
    assert set(grad) == {"beta", "threshold", "gamma"}
    assert search == {}
    assert set(held) == {"tau_infection"}
    assert set(bm.merge(grad, search, held)) == set(bm.params)


def test_search_over_closures_adds_a_categorical_parameter() -> None:
    bm = epidemic.build_model(onto(), select={"transmission": "search"})
    assert bm.search_options() == (("transmission__closure", 2),)
    assert bm.params["transmission__closure"].train == "search"


def test_every_value_of_a_large_parameter_enters_the_hash() -> None:
    """numpy prints an array of more than 1,000 values in short, so two starting values that
    differ in one element printed alike and gave one hash: the hash must read every value."""

    def hash_with(value: float) -> str:
        m = base()
        weights = np.zeros(2000)
        weights[1000] = value
        m.param("weights", weights, mechanism="recovery", train="held")
        return m.build().hash

    assert hash_with(0.0) == hash_with(0.0)
    assert hash_with(0.0) != hash_with(1.0)


def test_configurations_get_different_hashes() -> None:
    a = epidemic.build_model(onto(), select={"transmission": "threshold"})
    b = epidemic.build_model(onto(), select={"transmission": "frequency_dependent"})
    assert a.ontology_hash == b.ontology_hash and a.hash != b.hash


# --------------------------------------------------------------------------- refusals
def test_an_undeclared_read_is_refused() -> None:
    m = base(lambda q, p: {"recovering": p.gamma * q.people.i + 0.0 * q.people.r})
    with pytest.raises(BuildError, match=r"reads people\.r, which it did not declare"):
        m.build()


def test_a_read_the_ontology_lacks_is_refused() -> None:
    m = base(reads=("people.i", "people.age"))
    with pytest.raises(BuildError, match=r"reads people\.age, which the ontology does not declare"):
        m.build()


def test_an_output_the_mechanism_does_not_own_is_refused() -> None:
    m = base(lambda q, p: {"recovering": p.gamma * q.people.i, "infection": q.people.i})
    with pytest.raises(BuildError, match="does not own"):
        m.build()


def test_a_direct_stock_write_is_refused() -> None:
    m = base(lambda q, p: {"people.i": q.people.i * 0.9})
    with pytest.raises(BuildError, match=r"'people\.i', which mechanism recovery"):
        m.build()


def test_an_output_of_the_wrong_shape_is_refused() -> None:
    m = base(lambda q, p: {"recovering": jnp.sum(q.people.i)})
    with pytest.raises(BuildError, match=r"shape \(\), not \(400,\)"):
        m.build()


def test_a_captured_array_is_refused() -> None:
    captured = jnp.full(N, 0.1)
    m = base(lambda q, p: {"recovering": captured * q.people.i})
    with pytest.raises(BuildError, match="array constant"):
        m.build()


def test_an_array_literal_is_refused_but_python_numbers_are_fine() -> None:
    m = base(lambda q, p: {"recovering": jnp.array([0.1])[0] * q.people.i})
    with pytest.raises(BuildError, match="array constant"):
        m.build()
    base(lambda q, p: {"recovering": 0.1 * q.people.i}).build()


def test_a_host_callback_is_refused() -> None:
    def phase(q: Any, p: Any) -> dict[str, jax.Array]:
        shape = jax.ShapeDtypeStruct((N,), jnp.float64)
        return {"recovering": jax.pure_callback(lambda v: v, shape, q.people.i)}

    with pytest.raises(BuildError, match="calls back to the host"):
        base(phase).build()


def test_an_unused_read_is_a_warning() -> None:
    bm = base(reads=("people.i", "people.s")).build()
    assert bm.report.unused_reads == {"recovery/constant_rate": ["people.s"]}


def test_a_missing_implementation_is_refused() -> None:
    m = Model(onto())

    @m.implements("transmission", reads=("people.s",))
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": 0.0 * q.people.s}

    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    with pytest.raises(BuildError, match="recovery produces outputs but has no implementation"):
        m.build()


def test_a_missing_observation_is_refused() -> None:
    m = base()
    m._observations.clear()
    with pytest.raises(BuildError, match="scored observation prevalence has no implementation"):
        m.build()


def test_unknown_mechanism_and_closure_are_refused() -> None:
    m = Model(onto())
    with pytest.raises(BuildError, match="not a mechanism"):
        m.implements("contagion")
    with pytest.raises(BuildError, match="no closure 'logistic'"):
        m.implements("transmission", closure="logistic")


def test_parameter_rules_follow_confined_learning() -> None:
    m = Model(onto())
    with pytest.raises(BuildError, match="tier 1 and is held"):
        m.param("rate", 0.5, "unit", institution="stay_at_home", train="gradient")
    with pytest.raises(BuildError, match="cannot be trained by gradient"):
        m.param("lag", 2, "integer", lo=0, hi=8, mechanism="recovery", train="gradient")
    with pytest.raises(BuildError, match="starts above 0"):
        m.param("beta", -1.0, "positive", mechanism="transmission")
    with pytest.raises(BuildError, match="exactly one"):
        m.param("loose", 1.0)
    assert m.param("tau", 0.1, "positive", temperature=True).train == "held"


def test_the_digest_reads_every_field_exactly() -> None:
    """Review of pull request #5: a bound or option table differing in one of 2,000 values, a
    start of another number type, and an integer start above 2**53 each change the digest; minus
    zero and zero differ too, which is strict and intended."""
    from mads_jax.model.params import ParamSpec

    def digest(**kw: Any) -> str:
        fields = {"name": "w", "init": 0.0, "mechanism": "recovery", "train": "held", **kw}
        return ParamSpec(**fields).digest()

    lo = np.zeros(2000)
    other = lo.copy()
    other[1000] = 1.0
    assert digest(lo=lo) == digest(lo=lo.copy())
    assert digest(lo=lo) != digest(lo=other)
    assert digest(init=np.asarray(1, np.int64)) != digest(init=np.asarray(1.0))
    big = 2**53
    assert digest(init=np.asarray(big, np.int64)) != digest(init=np.asarray(big + 1, np.int64))
    assert digest(init=-0.0) != digest(init=0.0)


def test_the_digest_refuses_a_field_of_python_objects() -> None:
    """An array of Python objects (an options tuple mixing strings and numbers, say)
    would hash memory addresses, which change from run to run, so the digest refuses it by name."""
    from mads_jax.model.params import ParamSpec

    mixed = np.asarray(["a", 1], dtype=object)
    spec = ParamSpec("w", 0.0, options=mixed, mechanism="recovery", train="held")  # type: ignore[arg-type]
    with pytest.raises(BuildError, match="parameter w: options"):
        spec.digest()
