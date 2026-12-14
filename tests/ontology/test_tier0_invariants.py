"""Tests for domain-general Tier-0 constitutive invariants beyond stock conservation."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

import mads_jax
import mads_jax.smooth as S
from mads_jax._errors import OntologyError
from mads_jax.audit import audit
from mads_jax.model import Model
from mads_jax.ontology import Invariant, Ontology
from mads_jax.ontology.io import content_hash, from_toml, to_toml
from mads_jax.verifier import VerifierConfig, verify_mads_invariants

mads_jax.enable_float64()


def _build_mini_political_mads() -> tuple[Ontology, Any]:
    """Minimal non-conservation multi-agent political MADS passing C0..C5 with Tier-0 invariants."""
    o = Ontology("mini-political-invariants")
    o.agent_type("voters", capacity=6, count_rule="synthetic 6 district blocs")
    o.agent_type("lawmakers", capacity=4, count_rule="synthetic 4 legislators")

    o.quantity("voters", "support", "signal", unit="share in [0,1]")
    o.quantity("voters", "oppose", "signal", unit="share in [0,1]")
    o.quantity("lawmakers", "vote_yes", "signal", unit="probability in [0,1]")
    o.quantity("lawmakers", "vote_no", "signal", unit="probability in [0,1]")

    o.relation("represents", "voters", "lawmakers", capacity=6, weights="observed")
    o.relation("caucus", "lawmakers", "lawmakers", capacity=8, weights="observed")

    o.invariant(
        "voter_simplex",
        reads=["voters.support", "voters.oppose"],
        credential="rank 1: exclusive binary voter alignment sums identically to 1",
        kind="simplex",
        expression="voters.support + voters.oppose == 1.0",
    )
    o.invariant(
        "ballot_simplex",
        reads=["lawmakers.vote_yes", "lawmakers.vote_no"],
        credential="rank 1: each lawmaker casts one exclusive ballot summing to 1",
        kind="simplex",
        expression="lawmakers.vote_yes + lawmakers.vote_no == 1.0",
    )
    o.institution(
        "majority_threshold",
        credential="rank 2: illustrative constitutional simple majority rule",
        start="2026-01-01",
        regime="demo_legislature",
        value=0.5,
    )
    o.mechanism(
        "voter_updating",
        closures=["social_cue"],
        credential="rank 3: illustrative voter approval update",
        sets=("voters.support", "voters.oppose"),
        generative_process=(
            "District voter blocs update their support share smoothly each step in response to "
            "published chamber support and their own baseline tendency, staying strictly on the "
            "unit simplex without inventing any conserved monetary stock."
        ),
        consequences=(
            "Moves aggregate public support smoothly and feeds back into lawmakers' district "
            "incentives on the next period."
        ),
    )
    o.mechanism(
        "roll_call_voting",
        closures=["spatial_vote"],
        credential="rank 3: illustrative spatial roll-call voting rule",
        sets=("lawmakers.vote_yes", "lawmakers.vote_no"),
        generative_process=(
            "Lawmakers combine constituent support sent along the constituency graph with caucus "
            "peer positions and pass the result through a named smooth step around the majority "
            "threshold so every discrete vote threshold stays differentiable."
        ),
        consequences=(
            "Produces smooth yes and no probabilities summing to one and updates the published "
            "chamber yes share read by both lawmakers and voters."
        ),
    )
    o.observation(
        "chamber_yes_share",
        reads=["lawmakers.vote_yes"],
        credential="rank 1: arithmetic mean of member yes ballots",
        tier=0,
        published=True,
    )
    o.regularity(
        "historical_passage_band",
        credential="rank 3: illustrative cross-session passage regularity",
        reference=0.55,
        statistic="mean chamber yes share",
        observation="chamber_yes_share",
        summary="mean",
    )
    o.opening("synthetic district and legislator opening signals", sources=["synthetic"])
    o.check()

    m = Model(o)
    m.param("voter_inertia", 0.7, "unit", mechanism="voter_updating")
    m.param("district_weight", 0.6, "unit", mechanism="roll_call_voting")
    m.param("tau_vote", 0.15, "positive", temperature=True)

    @m.implements(
        "voter_updating",
        reads=("voters.support", "obs.chamber_yes_share"),
        previous_step=("voters.support",),
    )
    def update_voters(q: Any, p: Any) -> dict[str, jax.Array]:
        sup = p.voter_inertia * q.voters.support + (1.0 - p.voter_inertia) * q.obs.chamber_yes_share
        sup = jnp.clip(sup, 0.0, 1.0)
        return {"voters.support": sup, "voters.oppose": 1.0 - sup}

    @m.implements(
        "roll_call_voting",
        reads=(
            "voters.support",
            "lawmakers.vote_yes",
            "rel.represents",
            "rel.caucus",
            "institution.majority_threshold",
        ),
        previous_step=("lawmakers.vote_yes",),
    )
    def vote(q: Any, p: Any) -> dict[str, jax.Array]:
        dist_sig = q.rel.represents.push(q.voters.support) / S.guard(
            "dist_deg", q.rel.represents.in_strength(), "every lawmaker has at least one district"
        )
        peer_sig = q.rel.caucus.push(q.lawmakers.vote_yes) / S.guard(
            "peer_deg", q.rel.caucus.in_strength(), "every lawmaker has at least one caucus peer"
        )
        score = p.district_weight * dist_sig + (1.0 - p.district_weight) * peer_sig
        yes = S.step("floor_vote", score, 0.5 * q.institution.majority_threshold, p.tau_vote)
        return {"lawmakers.vote_yes": yes, "lawmakers.vote_no": 1.0 - yes}

    m.observe("chamber_yes_share", lambda q: jnp.mean(q.lawmakers.vote_yes))
    return o, m.build()


def test_invariant_toml_roundtrip_and_validation() -> None:
    o, _ = _build_mini_political_mads()
    invs = o.of_type(Invariant)
    assert sorted(invs) == ["ballot_simplex", "voter_simplex"]
    raw_toml = to_toml(o)
    rebuilt = from_toml(raw_toml)
    rebuilt.check()
    assert content_hash(rebuilt) == content_hash(o)
    assert sorted(rebuilt.of_type(Invariant)) == ["ballot_simplex", "voter_simplex"]


def test_invariant_rejects_rank2_and_undeclared_read() -> None:
    o = Ontology("bad-invariant")
    o.agent_type("a", capacity=2)
    o.quantity("a", "x", "signal")
    o.invariant("rank2_inv", reads=["a.x"], credential="rank 2: not constitutive", kind="bounds")
    o.invariant("missing_read", reads=["a.missing"], credential="rank 1: proof", kind="bounds")
    msgs = [str(i) for i in o.issues()]
    assert any("rank 1" in m for m in msgs)
    assert any("a.missing" in m for m in msgs)
    with pytest.raises(OntologyError):
        o.invariant("bad_kind", reads=["a.x"], credential="rank 1: proof", kind="bogus")


def test_non_conservation_political_model_passes_full_mads_audit_and_verifier() -> None:
    _o, model = _build_mini_political_mads()
    rep = audit(model)
    assert rep.verdict == "MADS", rep.row
    assert rep.departures["tier-0 invariants"] == ["ballot_simplex", "voter_simplex"]
    assert "tier-0 invariants" in rep.row["C4"][1]

    state, statics = model.zeros()
    statics["relations"]["represents"]["src"] = jnp.asarray([0, 1, 2, 3, 4, 5], dtype=jnp.int32)
    statics["relations"]["represents"]["dst"] = jnp.asarray([0, 0, 1, 2, 3, 3], dtype=jnp.int32)
    state["relations"]["represents"]["active"] = jnp.ones(6)
    statics["relations"]["caucus"]["src"] = jnp.asarray([0, 1, 2, 3, 1, 2, 3, 0], dtype=jnp.int32)
    statics["relations"]["caucus"]["dst"] = jnp.asarray([1, 2, 3, 0, 0, 1, 2, 3], dtype=jnp.int32)
    state["relations"]["caucus"]["active"] = jnp.ones(8)
    state["agents"]["voters"]["support"] = jnp.full(6, 0.55)
    state["agents"]["voters"]["oppose"] = jnp.full(6, 0.45)
    state["agents"]["lawmakers"]["vote_yes"] = jnp.full(4, 0.52)
    state["agents"]["lawmakers"]["vote_no"] = jnp.full(4, 0.48)

    cfg = VerifierConfig(n_conservation_draws=3, conservation_tol=1e-11, seed=7)
    bounds = {"voter_inertia": (0.2, 0.9), "district_weight": (0.2, 0.9)}

    def _good_invariants(final_state: dict[str, Any], _traj: Any) -> dict[str, jax.Array]:
        voters = final_state["agents"]["voters"]
        v_sum = voters["support"] + voters["oppose"]
        l_sum = (
            final_state["agents"]["lawmakers"]["vote_yes"]
            + final_state["agents"]["lawmakers"]["vote_no"]
        )
        return {"voter_simplex": v_sum - 1.0, "ballot_simplex": l_sum - 1.0}

    ok = verify_mads_invariants(
        model,
        model.init_params(),
        state,
        statics,
        bounds,
        steps=4,
        config=cfg,
        inputs={"institutions": {"majority_threshold": jnp.full(4, 0.5)}},
        dates=["2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01"],
        invariant_residual_fn=_good_invariants,
    )
    assert ok.passed, ok.errors
    assert ok.name == "tier0_invariants"
    assert ok.metrics["domain_invariants_checked"] == 6
    assert ok.metrics["max_abs_residual"] <= 1e-12

    def _bad_invariants(final_state: dict[str, Any], _traj: Any) -> dict[str, jax.Array]:
        return {"ballot_simplex": final_state["agents"]["lawmakers"]["vote_yes"] * 0.0 + 1e-2}

    bad = verify_mads_invariants(
        model,
        model.init_params(),
        state,
        statics,
        bounds,
        steps=2,
        config=cfg,
        inputs={"institutions": {"majority_threshold": jnp.full(2, 0.5)}},
        dates=["2026-01-01", "2026-04-01"],
        invariant_residual_fn=_bad_invariants,
    )
    assert not bad.passed
    assert any("Tier-0 invariant 'ballot_simplex'" in e for e in bad.errors)
