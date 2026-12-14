"""Unit and planted-fault tests for Phase 2 audit upgrades (identify, validation, Tier-1 smooth)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax._precision import enable_float64
from mads_jax.audit import (
    PARTIAL,
    audit,
    channel_identifiability,
    check_tier2_disjointness,
    identifiability,
    linked_regularities,
    regularity_sensitivity,
    validate,
    validate_three_stage,
)
from mads_jax.model import Model
from mads_jax.ontology import Ontology
from mads_jax.simulate import simulate
from mads_jax.smooth import step

enable_float64()

_GEN = (
    "Agents transfer conserved units between compartments using a thresholded behavioural rule "
    "whose sensitivity to the institutional floor can be audited through traced jaxpr analysis "
    "across every simulated period."
)
_CON = (
    "Preserves exact compartment conservation while providing a minimal testbed for Tier-1 "
    "smoothing audits and Tier-2a versus Tier-2b separation."
)


def _toy_model(*, smooth_tier1: bool = False) -> tuple[Ontology, object]:
    onto = Ontology("audit-phase2")
    onto.agent_type("pool", capacity=2, description="Two agents.")
    onto.quantity("pool", "a", "stock", unit="u")
    onto.quantity("pool", "b", "stock", unit="u")
    onto.conserved("mass", ["pool.a", "pool.b"], credential="rank 1: identity")
    onto.institution(
        "cap_rule",
        credential="rank 2: enacted cap",
        start="2020-01-01",
        regime="baseline",
        kind="enacted_rule",
        unit="u",
    )
    onto.mechanism(
        "transfer",
        closures=["base"],
        credential="rank 3: behavioural transfer",
        generative_process=_GEN,
        consequences=_CON,
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="transfer")
    onto.observation("mean_b", reads=["pool.b"], credential="rank 1: mean", tier=0)
    onto.regularity(
        "target_b",
        credential="rank 3: held-out target",
        reference=0.5,
        observation="mean_b",
        role="held_out",
        kind="response",
    )
    onto.regularity(
        "penalty_b",
        credential="rank 3: training penalty",
        reference=0.5,
        observation="mean_b",
        role="soft_penalty",
        kind="shape",
    )
    onto.opening("Toy opening.", sources=("synthetic",), vintage="2026-01-01")

    m = Model(onto)
    m.param("rate", 0.3, "interval", lo=0.05, hi=0.95, mechanism="transfer")
    m.param("tau", 0.05, "positive", temperature=True)

    @m.implements("transfer", reads=("pool.a", "institution.cap_rule"))
    def _transfer(q: object, p: object) -> dict[str, jax.Array]:
        cap = q.institution.cap_rule  # type: ignore[attr-defined]
        a = q.pool.a  # type: ignore[attr-defined]
        if smooth_tier1:
            gate = step("tier1_cap_gate", a, cap, p.tau)  # type: ignore[attr-defined]
            return {"move": p.rate * gate * a}  # type: ignore[attr-defined]
        return {"move": p.rate * a + 0.0 * cap}  # type: ignore[attr-defined]

    m.observe("mean_b", lambda q: jnp.mean(q.pool.b))
    return onto, m.build()


def test_bounds_scaled_identifiability_is_unit_invariant_and_rejects_nan() -> None:
    """Scaling parameter units leaves bounds-scaled singular values invariant; NaN fails closed."""
    params_a = {"x": 0.5, "y": 500.0}
    bounds_a = {"x": (0.0, 1.0), "y": (0.0, 1000.0)}
    params_b = {"x": 0.5, "y": 0.5}
    bounds_b = {"x": (0.0, 1.0), "y": (0.0, 1.0)}

    def out_a(p: dict[str, jax.Array]) -> jax.Array:
        return jnp.asarray([p["x"], 1e-3 * p["y"]], dtype=jnp.float64)

    def out_b(p: dict[str, jax.Array]) -> jax.Array:
        return jnp.asarray([p["x"], p["y"]], dtype=jnp.float64)

    raw_a = identifiability(out_a, params_a)
    assert raw_a.above_tenth == 1  # unscaled y appears 1000x weaker!
    assert not raw_a.scaled

    scaled_a = identifiability(out_a, params_a, bounds=bounds_a)
    scaled_b = identifiability(out_b, params_b, bounds=bounds_b)
    assert scaled_a.scaled
    assert scaled_a.above_tenth == 2
    assert np.allclose(scaled_a.singular_values, scaled_b.singular_values, rtol=1e-12)

    # NaN Jacobian must fail closed
    with pytest.raises(ValueError, match="non-finite Jacobian"):
        identifiability(lambda p: jnp.sqrt(p["x"]), {"x": jnp.asarray(-1.0)})


def test_channel_identifiability_detects_opposing_channel_cancellation() -> None:
    """Channel-split Jacobian catches parameter cancelled in aggregate total."""

    def channels(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {
            "households": jnp.asarray([p["a"] + p["b"]], dtype=jnp.float64),
            "firms": jnp.asarray([p["a"] - p["b"]], dtype=jnp.float64),
        }

    rep = channel_identifiability(
        channels,
        {"a": jnp.asarray(1.0), "b": jnp.asarray(1.0)},
        bounds={"a": (0.0, 2.0), "b": (0.0, 2.0)},
    )
    assert rep.aggregate.above_tenth == 1
    assert rep.by_channel["households"].above_tenth == 1
    assert "['b']" in rep.masked_parameters
    assert "['a']" not in rep.masked_parameters


def test_tier2_disjointness_three_stage_and_regularity_sensitivity() -> None:
    """Tier-2a soft penalties are excluded from held-out validate(); 3-stage and grad work."""
    onto, bm = _toy_model(smooth_tier1=False)
    assert list(linked_regularities(bm, role="held_out").keys()) == ["target_b"]
    assert sorted(linked_regularities(bm, role=None).keys()) == ["penalty_b", "target_b"]

    # Disjointness check rejects cross-role misuse
    errs = check_tier2_disjointness(
        onto, soft_penalty_names=("target_b",), held_out_names=("penalty_b",)
    )
    assert len(errs) == 2

    state, statics = bm.layout.zeros()
    state["agents"]["pool"]["a"] = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    inputs = {"institutions": {"cap_rule": jnp.full((4,), 0.4, dtype=jnp.float64)}}
    dates = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"]
    p0 = bm.init_params()
    _, traj_un = simulate(bm, p0, state, statics, 4, jax.random.key(0), inputs=inputs, dates=dates)
    p1 = dict(p0, rate=jnp.asarray(1.2, dtype=jnp.float64))
    _, traj_tr = simulate(bm, p1, state, statics, 4, jax.random.key(0), inputs=inputs, dates=dates)

    val_res = validate(bm, traj_tr)
    assert [r.regularity for r in val_res] == ["target_b"]

    stages = validate_three_stage(bm, {"mean_b": 0.0}, traj_un, traj_tr)
    assert len(stages) == 1
    assert stages[0].opening_value == 0.0
    assert stages[0].changed_by_dynamics
    assert stages[0].trained_value > stages[0].untrained_value

    # NaN in opening fails closed
    with pytest.raises(ValueError, match="finite scalar"):
        validate_three_stage(bm, {"mean_b": float("nan")}, traj_un, traj_tr)

    # Regularity gradient sensitivity distinguishes active vs vacuous & refuses NaN
    sens_act = regularity_sensitivity(
        "target_b",
        lambda p: 2.0 * p["rate"] + 0.0 * p["unused"],
        {"rate": 0.3, "unused": 0.1},
        bounds={"rate": (0.0, 1.0), "unused": (0.0, 1.0)},
    )
    assert not sens_act.is_vacuous
    assert sens_act.sensitive_params == ("rate",)

    sens_vac = regularity_sensitivity(
        "vacuous_reg",
        lambda p: jnp.asarray(1.0, dtype=jnp.float64) + 0.0 * p["rate"],
        {"rate": 0.3},
    )
    assert sens_vac.is_vacuous

    with pytest.raises(ValueError, match="non-finite"):
        regularity_sensitivity("nan_reg", lambda p: jnp.sqrt(p["x"]), {"x": -1.0})


def test_audit_reports_tier1_smoothed_sites_and_soft_penalties() -> None:
    """audit() discloses smooth stand-ins reached from Tier-1 institution reads."""
    _, clean_bm = _toy_model(smooth_tier1=False)
    a_clean = audit(clean_bm)
    assert a_clean.departures["tier-1 smoothed sites"] == []
    assert a_clean.departures["soft-penalty regularities"] == ["penalty_b"]
    assert a_clean.row["C0"][0] == PARTIAL  # no discrete decision smoothed

    _, smooth_bm = _toy_model(smooth_tier1=True)
    a_smooth = audit(smooth_bm)
    assert a_smooth.departures["tier-1 smoothed sites"] == [
        "transfer/base: mads_smooth_step__tier1_cap_gate"
    ]
