"""Unit and planted-fault tests for Phase 2 optional epistemological ontology fields."""

from __future__ import annotations

import math

import pytest

from mads_jax import OntologyError
from mads_jax.ontology import Ontology
from mads_jax.ontology import io as oio

_GEN = (
    "Agents decide each step how much of a conserved stock to move into the second compartment "
    "as a smooth bounded fraction of their current holding, governed by a calibrated behavioural "
    "rate parameter inside a finite domain of acceptance."
)
_CON = (
    "Total conserved stock remains invariant across steps while producing differentiable "
    "trajectories suitable for gradient-based calibration and external validation."
)


def _base_ontology(*, with_epistemic_fields: bool = False) -> Ontology:
    onto = Ontology("epistemic-fields-test")
    onto.agent_type("pool", capacity=2, description="Two agents.")
    onto.quantity("pool", "a", "stock", unit="units")
    onto.quantity("pool", "b", "stock", unit="units")
    onto.conserved(
        "mass",
        ["pool.a", "pool.b"],
        credential="rank 1: double-entry compartment identity",
        convention="finite-volume float64" if with_epistemic_fields else "",
    )
    onto.mechanism(
        "move_rule",
        closures=["smooth"],
        credential="rank 3: behavioural hypothesis",
        generative_process=_GEN,
        consequences=_CON,
        joining_rule="Sequential transfer applied once per step." if with_epistemic_fields else "",
        idealisations=("Well-mixed homogeneous pools.",) if with_epistemic_fields else (),
        epistemic_status="possible_mechanism" if with_epistemic_fields else "",
        channel="smooth_switch" if with_epistemic_fields else "",
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="move_rule")
    onto.institution(
        "diffusion_rate",
        credential="rank 2: textbook measurement",
        start="2020-01-01",
        regime="lab",
        kind="measured_constant" if with_epistemic_fields else "enacted_rule",
        unit="mm2/h" if with_epistemic_fields else "",
        value=0.25 if with_epistemic_fields else None,
        uncertainty_low=0.15 if with_epistemic_fields else None,
        uncertainty_high=0.40 if with_epistemic_fields else None,
        applied_to="individual" if with_epistemic_fields else "",
    )
    onto.observation(
        "total_b",
        reads=["pool.b"],
        credential="rank 1: sum of stock b",
        tier=0,
        construction_inputs=["mass"] if with_epistemic_fields else (),
    )
    onto.regularity(
        "growth_shape",
        credential="rank 3: cross-regime shape pattern",
        reference=0.5,
        observation="total_b",
        role="soft_penalty" if with_epistemic_fields else "held_out",
        kind="response" if with_epistemic_fields else "shape",
    )
    onto.opening("Unit test opening.", sources=("synthetic",), vintage="2026-01-01")
    return onto


def test_optional_epistemic_fields_round_trip_and_omit_defaults() -> None:
    """New fields round-trip in TOML while default values are omitted for legacy byte-parity."""
    legacy = _base_ontology(with_epistemic_fields=False)
    assert legacy.check() == []
    legacy_toml = oio.to_toml(legacy)
    for key in (
        "convention",
        "joining_rule",
        "idealisations",
        "epistemic_status",
        "channel",
        "uncertainty_low",
        "applied_to",
        "construction_inputs",
        "role",
    ):
        assert key not in legacy_toml

    rich = _base_ontology(with_epistemic_fields=True)
    assert rich.check() == []
    rich_toml = oio.to_toml(rich)
    assert "schema_version = 1" in rich_toml
    assert 'kind = "measured_constant"' in rich_toml
    assert 'role = "soft_penalty"' in rich_toml
    assert 'epistemic_status = "possible_mechanism"' in rich_toml
    back = oio.from_toml(rich_toml)
    assert oio.content_hash(back) == oio.content_hash(rich)
    assert back.entries == rich.entries


def test_measured_constant_uncertainty_and_observation_tier_checks_fail_closed() -> None:
    """Planted faults: missing/inverted/out-of-range uncertainty and overly strong obs tier."""
    # 1. measured_constant missing uncertainty interval fails check()
    o1 = _base_ontology(with_epistemic_fields=False)
    o1.institution(
        "bad_const",
        credential="rank 2: source",
        start="2020-01-01",
        regime="lab",
        kind="measured_constant",
        value=0.3,
    )
    with pytest.raises(OntologyError, match="measured_constant requires finite"):
        o1.check()

    # 2. Value outside uncertainty interval or NaN fails check()
    o2 = _base_ontology(with_epistemic_fields=False)
    o2.institution(
        "oob_const",
        credential="rank 2: source",
        start="2020-01-01",
        regime="lab",
        kind="measured_constant",
        value=0.9,
        uncertainty_low=0.1,
        uncertainty_high=0.5,
    )
    with pytest.raises(OntologyError, match="outside uncertainty interval"):
        o2.check()

    o3 = _base_ontology(with_epistemic_fields=False)
    o3.institution(
        "nan_const",
        credential="rank 2: source",
        start="2020-01-01",
        regime="lab",
        kind="measured_constant",
        value=math.nan,
        uncertainty_low=0.1,
        uncertainty_high=0.5,
    )
    with pytest.raises(OntologyError, match="finite number"):
        o3.check()

    # 3. Observation carrying tier 0 while constructed from tier 3 mechanism fails check()
    o4 = _base_ontology(with_epistemic_fields=False)
    o4.observation(
        "bad_obs_tier",
        reads=["pool.b"],
        credential="rank 1: misclassified formula",
        tier=0,
        construction_inputs=["move_rule"],
    )
    with pytest.raises(OntologyError, match="stronger than construction input"):
        o4.check()

    # 4. Invalid role/status rejected immediately at declaration time
    with pytest.raises(OntologyError, match="role"):
        o4.regularity("bad_reg", credential="rank 3: study", role="both")
    with pytest.raises(OntologyError, match="epistemic_status"):
        o4.mechanism(
            "bad_m",
            closures=["c"],
            credential="rank 3: study",
            generative_process=_GEN,
            consequences=_CON,
            epistemic_status="proven_fact",
        )
