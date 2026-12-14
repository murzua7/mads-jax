"""Audit rows, identifiability, parameter recovery and causal claims."""

from __future__ import annotations

import importlib.util
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from builders import REPO

import mads_jax.smooth as S
from mads_jax.audit import (
    ABSENT,
    PARTIAL,
    SATISFIED,
    audit,
    check_claims,
    identifiability,
    model_mechanisms,
)
from mads_jax.inference import lm_refit
from mads_jax.model import Model
from mads_jax.simulate import simulate

jax.config.update("jax_enable_x64", True)
N, T = 400, 30


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EPI_ONTO = load("examples/sir_typed_contacts/ontology.py", "audit_epi_onto")
EPI = load("examples/sir_typed_contacts/sir_model.py", "audit_epi_model")
OP_ONTO = load("examples/opinion_dynamics/ontology.py", "audit_op_onto")
OP = load("examples/opinion_dynamics/opinion_model.py", "audit_op_model")


def marks(model: Any) -> dict[str, str]:
    return {c: m for c, (m, _) in audit(model).row.items()}


def test_opinion_model_row() -> None:
    a = audit(OP.build_model(OP_ONTO.build_ontology(200)))
    assert {c: m for c, (m, _) in a.row.items()} == {
        "C0": SATISFIED,
        "C1": ABSENT,
        "C2": ABSENT,
        "C3": ABSENT,
        "C4": PARTIAL,
        "C5": SATISFIED,
    }
    assert a.verdict == "not a MADS"
    assert a.departures["stand-ins"] == [
        "mads_smooth_abs_logcosh__opinion_gap",
        "mads_smooth_step_cubic__within_bound",
    ]


def test_epidemic_rows_depend_on_the_chosen_closure() -> None:
    o = EPI_ONTO.build_ontology(N)
    threshold = marks(EPI.build_model(o, select={"transmission": "threshold"}))
    frequency = marks(EPI.build_model(o, select={"transmission": "frequency_dependent"}))
    assert threshold["C0"] == SATISFIED and frequency["C0"] == PARTIAL
    assert threshold["C2"] == SATISFIED and threshold["C4"] == SATISFIED
    assert threshold["C1"] == ABSENT and threshold["C3"] == ABSENT


def _recovery(phase: Any, **kw: Any) -> Any:
    m = Model(EPI_ONTO.build_ontology(N), **kw)
    m.param("gamma", 0.1, "unit", mechanism="recovery")

    @m.implements("transmission", reads=("people.s",))
    def infection(q: Any, p: Any) -> dict[str, jax.Array]:
        return {"infection": 0.0 * q.people.s}

    m.implements("recovery", reads=("people.i",))(phase)
    m.observe("prevalence", lambda q: jnp.mean(q.people.i))
    return m


def test_an_unnamed_discrete_operation_makes_c0_absent() -> None:
    m = _recovery(
        lambda q, p: {"recovering": jnp.where(q.people.i > 0.5, p.gamma, 0.0) * q.people.i}
    )
    a = audit(m.build())
    assert a.row["C0"][0] == ABSENT
    assert any("select_n" in u for u in a.departures["unnamed discrete operations"])


def test_a_discrete_site_makes_c0_partial() -> None:
    def phase(q: Any, p: Any) -> dict[str, jax.Array]:
        sick = S.keep("sick", jnp.round(q.people.i), "a person is ill or not")
        return {"recovering": p.gamma * sick * q.people.i}

    a = audit(_recovery(phase).build())
    assert a.row["C0"][0] == PARTIAL
    assert a.departures["discrete sites"] == ["mads_discrete__sick"]


def test_a_trained_temperature_makes_c5_partial() -> None:
    m = _recovery(lambda q, p: {"recovering": p.gamma * q.people.i}, train_temperatures=True)
    m.param("tau", 0.1, "positive", temperature=True, train="gradient")
    a = audit(m.build())
    assert a.row["C5"][0] == PARTIAL
    assert a.departures["temperatures trained"] == ["tau"]


@pytest.fixture(scope="module")
def epidemic():  # type: ignore[no-untyped-def]
    bm = EPI.build_model(EPI_ONTO.build_ontology(N), select={"transmission": "frequency_dependent"})
    s, k = EPI.opening(bm, infected=8)
    inputs, dates = EPI.lockdown_schedule(T), EPI.weekly_dates(T)
    return bm, s, k, inputs, dates


def test_parameter_recovery_with_an_identifiability_report(epidemic) -> None:  # type: ignore[no-untyped-def]
    """Data from beta = 0.25 and gamma = 0.15. Levenberg-Marquardt recovers both from the
    prevalence path, and the identifiability report names the parameter the data cannot see."""
    bm, s, k, inputs, dates = epidemic
    raw = bm.init_params()
    truth = dict(raw, beta=jnp.log(0.25), gamma=jnp.log(0.15 / 0.85))

    def path(p: dict) -> jax.Array:
        return simulate(bm, p, s, k, T, jax.random.key(0), inputs=inputs, dates=dates)[
            1
        ].observations["prevalence"]

    target = path(truth)
    grad, _, held = bm.split(raw)
    fitted = lm_refit(lambda g, h: path({**g, **h}) - target, grad, held, iterations=40)
    values = bm.values({**fitted, **held})
    assert float(values["beta"]) == pytest.approx(0.25, rel=1e-6)
    assert float(values["gamma"]) == pytest.approx(0.15, rel=1e-6)

    report = identifiability(lambda g: path({**g, **held}), fitted, model_mechanisms(bm))
    assert report.above_tenth == 2  # beta and gamma move the path; threshold does not
    assert report.singular_values[-1] == pytest.approx(0.0, abs=1e-12)
    assert report.weak[0][0][0] == "['threshold']"


def test_causal_claim_agrees_in_both_modes(epidemic) -> None:  # type: ignore[no-untyped-def]
    bm, s, k, inputs, dates = epidemic
    results = check_claims(
        bm,
        bm.init_params(),
        s,
        k,
        12,
        jax.random.key(0),
        sample_every=3,
        inputs=inputs,
        dates=dates,
    )
    (r,) = results
    assert r.claim == "infection_depletes_susceptibles" and r.samples > 0
    assert r.smooth_agree >= 0.75 and r.exact_agree >= 0.75


def test_opinions_converge(epidemic) -> None:  # type: ignore[no-untyped-def]
    bm = OP.build_model(OP_ONTO.build_ontology(300))
    s, k = OP.opening(bm)
    _, traj = simulate(bm, bm.init_params(), s, k, 30, jax.random.key(0))
    d = np.asarray(traj.observations["dispersion"])
    assert d[-1] < 0.85 * d[0]


def test_identifiability_counts_against_a_tenth_of_the_largest() -> None:
    """Known singular values 1, 0.05 and 1e-6: only the first is above a tenth of the largest."""
    report = identifiability(
        lambda p: jnp.stack([p["a"], 0.05 * p["b"], 1e-6 * p["c"]]),
        {"a": jnp.asarray(1.0), "b": jnp.asarray(1.0), "c": jnp.asarray(1.0)},
    )
    np.testing.assert_allclose(report.singular_values, [1.0, 0.05, 1e-6], rtol=1e-12)
    assert report.above_tenth == 1
    assert report.weak[0][0][0] == "['c']"
