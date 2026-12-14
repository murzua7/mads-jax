"""The parts together: each example goes ontology -> saved file -> model -> roll -> fit -> audit ->
identifiability -> claims, and the parts must agree with each other at every hand-over.

The model is built from the ontology as loaded back from its saved file, not from the object in
memory, so the file is shown to be a complete description. Each test then checks that what one
part reports about the model matches what another part holds: the audit's hash is the model's,
its unconserved stocks are the ontology's, every stand-in it names is in the catalogue, every
trained parameter belongs to a tier-3 mechanism of the ontology, identifiability names exactly the
trained entries, and conserved totals hold over the whole roll.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from builders import REPO

from mads_jax.audit import ABSENT, PARTIAL, SATISFIED, audit, check_claims, identifiability
from mads_jax.audit.identify import model_mechanisms
from mads_jax.core import Layout
from mads_jax.inference import zero_gradient_report
from mads_jax.ledger import residuals
from mads_jax.ontology import Mechanism, Quantity
from mads_jax.ontology import io as oio
from mads_jax.simulate import simulate
from mads_jax.smooth import CATALOGUE

jax.config.update("jax_enable_x64", True)


def load(rel: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Case:
    name: str
    onto: Any  # the ontology module
    model: Any  # the model module
    size: dict[str, int]
    steps: int
    row: dict[str, str]
    build: dict[str, Any]
    run: dict[str, Any]


S, P, A = SATISFIED, PARTIAL, ABSENT
EPI_DATES = None


def _epi_run(mod: Any, steps: int) -> dict[str, Any]:
    return {"inputs": mod.lockdown_schedule(steps), "dates": mod.weekly_dates(steps)}


CASES = {
    "epidemic": (
        "examples/sir_typed_contacts",
        "sir",
        {"n_people": 400},
        16,
        {"C0": S, "C1": A, "C2": S, "C3": A, "C4": S, "C5": S},
        {"select": {"transmission": "threshold"}},
    ),
    "opinion": (
        "examples/opinion_dynamics",
        "opinion",
        {"n_agents": 200},
        12,
        {"C0": S, "C1": A, "C2": A, "C3": A, "C4": P, "C5": S},
        {},
    ),
    "economy": (
        "examples/small_sfc_economy",
        "economy",
        {},
        10,
        {"C0": S, "C1": S, "C2": S, "C3": S, "C4": S, "C5": S},
        {},
    ),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def chain(request: Any) -> dict[str, Any]:
    """Every stage of the chain for one example, run once."""
    name = request.param
    folder, stem, size, steps, row, build_kw = CASES[name]
    onto_mod = load(f"{folder}/ontology.py", f"coh_{stem}_onto")
    model_mod = load(f"{folder}/{stem}_model.py", f"coh_{stem}_model")
    onto = onto_mod.build_ontology(**size)
    text = oio.to_toml(onto)
    loaded = oio.from_toml(text)
    model = model_mod.build_model(loaded, **build_kw)
    state, statics = model_mod.opening(model)
    run_kw = _epi_run(model_mod, steps) if name == "epidemic" else {}
    raw = model.init_params()
    final, traj = simulate(model, raw, state, statics, steps, jax.random.key(0), **run_kw)
    return {
        "name": name, "onto": onto, "text": text, "loaded": loaded, "model": model,
        "state": state, "statics": statics, "steps": steps, "row": row, "run": run_kw,
        "raw": raw, "final": final, "traj": traj, "audit": audit(model),
    }  # fmt: skip


def _loss_fn(c: dict[str, Any], held: dict[str, Any], target: Any) -> Any:
    model, s, k, steps = c["model"], c["state"], c["statics"], c["steps"]

    def path(grad: dict[str, Any]) -> Any:
        obs = simulate(model, {**grad, **held}, s, k, steps, jax.random.key(0), **c["run"])[1]
        return jnp.concatenate([jnp.ravel(v) for _, v in sorted(obs.observations.items())])

    return path if target is None else (lambda g: jnp.sum((path(g) - target) ** 2))


# --- ontology and file -----------------------------------------------------------------------
def test_the_saved_file_is_canonical_and_complete(chain: dict[str, Any]) -> None:
    assert chain["onto"].check() == []
    assert oio.content_hash(chain["loaded"]) == oio.content_hash(chain["onto"])
    assert oio.to_toml(chain["loaded"]) == chain["text"]


def test_the_model_carries_the_files_hash(chain: dict[str, Any]) -> None:
    model = chain["model"]
    assert model.ontology_hash == oio.content_hash(chain["onto"])
    assert chain["audit"].model_hash == model.hash


def test_the_layout_is_the_ontologys(chain: dict[str, Any]) -> None:
    model, onto = chain["model"], chain["onto"]
    fresh = Layout.from_ontology(onto)
    assert fresh.capacities == model.layout.capacities
    model.layout.validate(chain["state"], chain["statics"])


# --- roll ------------------------------------------------------------------------------------
def test_conserved_totals_hold_over_the_whole_roll(chain: dict[str, Any]) -> None:
    for key, (change, bound) in residuals(
        chain["model"].layout, chain["state"], chain["final"]
    ).items():
        assert abs(float(change)) <= chain["steps"] * float(bound) + 1e-300, key


def test_observations_are_finite_and_nothing_is_stranded(chain: dict[str, Any]) -> None:
    traj = chain["traj"]
    for name, v in traj.observations.items():
        assert np.isfinite(np.asarray(v)).all(), name
    for agent, v in traj.stranded.items():
        assert float(np.abs(np.asarray(v)).sum()) == 0.0, agent


# --- fit -------------------------------------------------------------------------------------
def test_gradient_training_lowers_the_loss_on_synthetic_data(chain: dict[str, Any]) -> None:
    model = chain["model"]
    grad, _, held = model.split(chain["raw"])
    truth = jax.tree.map(lambda x: x + 0.1, grad)
    target = _loss_fn(chain, held, None)(truth)
    loss = jax.jit(_loss_fn(chain, held, target))
    opt = optax.adam(0.02)
    g, st = grad, opt.init(grad)
    first = float(loss(g))
    for _ in range(15):
        updates, st = opt.update(jax.grad(loss)(g), st)
        g = optax.apply_updates(g, updates)
    assert first > 0.0 and float(loss(g)) < 0.5 * first


def test_the_zero_gradient_report_agrees_with_the_audit(chain: dict[str, Any]) -> None:
    model = chain["model"]
    grad, _, held = model.split(chain["raw"])
    loss = _loss_fn(chain, held, jnp.zeros(()))
    report = zero_gradient_report(lambda g, m: loss(g), grad, jnp.zeros((1,)))
    blocked = [k for k, v in report.items() if "candidate for search" in v]
    # no example keeps a discrete site or cuts a gradient, so nothing can be blocked behind one
    assert chain["audit"].departures["discrete sites"] == []
    assert chain["audit"].departures["gradient cuts"] == []
    assert blocked == []


# --- audit -----------------------------------------------------------------------------------
def test_the_audit_row_is_the_expected_one(chain: dict[str, Any]) -> None:
    got = {c: m for c, (m, _) in chain["audit"].row.items()}
    assert got == chain["row"]


def test_the_audit_lists_what_the_ontology_declares(chain: dict[str, Any]) -> None:
    onto, dep = chain["onto"], chain["audit"].departures
    unconserved = sorted(
        p for p, q in onto.quantities.items() if isinstance(q, Quantity) and q.unconserved
    )
    assert dep["unconserved stocks"] == unconserved
    for name in dep["stand-ins"]:
        kind = name.removeprefix("mads_smooth_").split("__")[0]
        assert kind in CATALOGUE, name


def test_only_tier_3_mechanisms_train(chain: dict[str, Any]) -> None:
    model, onto = chain["model"], chain["onto"]
    mechanisms = onto.of_type(Mechanism)
    grad, _, _ = model.split(chain["raw"])
    for name in grad:
        spec = model.params[name]
        assert spec.mechanism in mechanisms, name
        assert mechanisms[spec.mechanism].declaration.tier == 3, name


def test_every_mechanism_of_the_ontology_is_implemented(chain: dict[str, Any]) -> None:
    built = {mech for mech, _, _ in chain["model"].steps}
    assert built == set(chain["onto"].of_type(Mechanism))


# --- identifiability and claims --------------------------------------------------------------
def test_identifiability_names_exactly_the_trained_entries(chain: dict[str, Any]) -> None:
    model = chain["model"]
    grad, _, held = model.split(chain["raw"])
    rep = identifiability(_loss_fn(chain, held, None), grad, model_mechanisms(model))
    assert np.isfinite(rep.singular_values).all() and rep.above_tenth >= 1
    assert sorted(rep.names) == sorted(f"['{n}']" for n in grad)
    mechanisms = set(chain["onto"].of_type(Mechanism))
    assert set(rep.mechanisms.values()) <= mechanisms


def test_every_claim_is_decided_and_agrees(chain: dict[str, Any]) -> None:
    from mads_jax.ontology import Claim

    claims = chain["onto"].of_type(Claim)
    results = check_claims(
        chain["model"], chain["raw"], chain["state"], chain["statics"], 6, jax.random.key(0),
        sample_every=2, **chain["run"],
    )  # fmt: skip
    assert {r.claim for r in results} == set(claims)
    for r in results:
        assert r.decided > 0 and r.smooth_agree >= 0.75, r
        # Exact mode may see no slope at all, as a hard threshold has none almost everywhere: that
        # is no evidence (nan), but a decided exact-mode sample must not contradict the claim.
        if r.samples > r.exact_unknown:
            assert r.exact_agree >= 0.75, r


def test_every_linked_regularity_is_validated_on_the_roll(chain: dict[str, Any]) -> None:
    from mads_jax.audit import linked_regularities, validate
    from mads_jax.ontology import Regularity

    results = validate(chain["model"], chain["traj"])
    linked = linked_regularities(chain["model"])
    assert {r.regularity for r in results} == set(linked)
    # C4 is satisfied exactly when something was validated
    assert (chain["audit"].row["C4"][0] == SATISFIED) == bool(results)
    assert set(linked) | set(
        chain["audit"].departures["regularities without an observation"]
    ) == set(chain["onto"].of_type(Regularity))
    for r in results:
        assert np.isfinite(r.value) and r.gap == r.value - r.reference
