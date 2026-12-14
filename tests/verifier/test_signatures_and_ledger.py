"""Unit and planted-fault tests for signatures, AppendOnlyLookLedger, and compiler GapRegister."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mads_jax import LedgerError as AccountingLedgerError
from mads_jax import MadsError
from mads_jax._precision import enable_float64
from mads_jax.compiler import ConservingCompiler, SimulatorSpec
from mads_jax.ontology import (
    ElementStatus,
    GapEntry,
    GapRegister,
    GoalElement,
    GoalOntology,
    MisfitSignature,
    Ontology,
)
from mads_jax.verifier import (
    AppendOnlyLookLedger,
    BudgetExceededError,
    ChangeTag,
    DiagnosisKind,
    LookLedgerError,
    PredictionSpec,
    TamperDetectedError,
    Tier1Entry,
    Tier3Metadata,
    VerifierConfig,
    diagnose_misfits,
    score_predictions,
)

enable_float64()


def _goal_and_registers() -> tuple[GoalOntology, GapRegister, GapRegister]:
    goal = GoalOntology(
        version="goal-v1.0-toy",
        domain="toy",
        outside_scope=("out-of-scope",),
        elements=(
            GoalElement("E0", "Conservation", tier=0, weight=0.4, is_pure_accounting=True),
            GoalElement(
                "E1",
                "Spatial",
                tier=3,
                weight=0.6,
                depends_on=("E0",),
                predicted_signature=MisfitSignature(
                    {"rebound_err": -0.25, "slope_err": -0.20}, min_magnitude=0.03
                ),
                rival_signature=MisfitSignature(
                    {"nadir_err": 0.25, "acute_err": 0.20}, min_magnitude=0.03
                ),
            ),
        ),
    )
    reg1 = GapRegister(
        model_version="v1.0",
        goal=goal,
        entries=(
            GapEntry("E0", ElementStatus.IMPLEMENTED, "Exact conservation", 1.0),
            GapEntry("E1", ElementStatus.ABSENT, "Deferred", 0.0),
        ),
    )
    reg2 = GapRegister(
        model_version="v2.0",
        goal=goal,
        entries=(
            GapEntry("E0", ElementStatus.IMPLEMENTED, "Exact conservation", 1.0),
            GapEntry("E1", ElementStatus.IMPLEMENTED, "Added spatial block", 1.0),
        ),
    )
    return goal, reg1, reg2


def test_diagnose_misfits_separates_gap_rival_fault_and_rejects_nan() -> None:
    """Signature diagnosis distinguishes expected gaps, rival confounds, faults, and NaN."""
    _, reg1, _ = _goal_and_registers()

    d_tol = diagnose_misfits({"rebound_err": 0.005}, reg1)
    assert d_tol.kind == DiagnosisKind.WITHIN_TOLERANCE

    d_gap = diagnose_misfits({"rebound_err": -0.22, "slope_err": -0.18}, reg1)
    assert d_gap.kind == DiagnosisKind.EXPECTED_GAP
    assert d_gap.best_element_id == "E1"

    d_rival = diagnose_misfits(
        {"rebound_err": -0.20, "slope_err": -0.15, "nadir_err": 0.25, "acute_err": 0.20},
        reg1,
    )
    assert d_rival.kind == DiagnosisKind.RIVAL_CONFOUNDED

    d_fault = diagnose_misfits({"unexpected_bug_metric": 0.50}, reg1)
    assert d_fault.kind == DiagnosisKind.IMPLEMENTATION_FAULT
    assert d_fault.best_element_id is None

    with pytest.raises(ValueError, match="Non-finite"):
        diagnose_misfits({"rebound_err": float("nan")}, reg1)


def test_append_only_look_ledger_caps_tamper_and_predictions(tmp_path: Path) -> None:
    """AppendOnlyLookLedger enforces caps, tamper detection, NaN refusal, and error separation."""
    assert issubclass(LookLedgerError, MadsError)
    assert LookLedgerError is not AccountingLedgerError

    ledger_path = tmp_path / "looks.jsonl"
    ledger = AppendOnlyLookLedger(ledger_path, max_looks_per_version=2, max_looks_per_domain=3)

    # NaN score refused fail-closed
    with pytest.raises(LookLedgerError, match="Non-finite"):
        ledger.spend_look(
            domain="toy",
            model_version="v1",
            change_tag=ChangeTag.BLIND_STRUCTURE,
            score_table={"rmse": float("nan")},
            version_fingerprint="fp1",
            data_fingerprint="dfp1",
        )

    # Partial table refused fail-closed
    with pytest.raises(LookLedgerError, match="Partial checking look"):
        ledger.spend_look(
            domain="toy",
            model_version="v1",
            change_tag=ChangeTag.BLIND_STRUCTURE,
            score_table={"other": 0.1},
            version_fingerprint="fp1",
            data_fingerprint="dfp1",
            required_metrics=("rmse",),
        )

    # 2 looks on v1 pass; 3rd on v1 raises BudgetExceededError
    for _ in range(2):
        ledger.spend_look(
            domain="toy",
            model_version="v1",
            change_tag=ChangeTag.BLIND_STRUCTURE,
            score_table={"rmse": 0.12},
            version_fingerprint="fp1",
            data_fingerprint="dfp1",
            required_metrics=("rmse",),
        )
    with pytest.raises(BudgetExceededError, match="Per-version"):
        ledger.spend_look(
            domain="toy",
            model_version="v1",
            change_tag=ChangeTag.SIGHTED,
            score_table={"rmse": 0.11},
            version_fingerprint="fp1",
            data_fingerprint="dfp1",
        )

    # 3rd total look on v2 succeeds; 4th hits domain cap
    ledger.spend_look(
        domain="toy",
        model_version="v2",
        change_tag=ChangeTag.SIGHTED,
        score_table={"rmse": 0.09},
        version_fingerprint="fp2",
        data_fingerprint="dfp1",
    )
    assert ledger.remaining_domain_budget("toy") == 0
    assert ledger.verify_integrity()
    with pytest.raises(BudgetExceededError, match="Domain checking look cap"):
        ledger.spend_look(
            domain="toy",
            model_version="v3",
            change_tag=ChangeTag.SIGHTED,
            score_table={"rmse": 0.08},
            version_fingerprint="fp3",
            data_fingerprint="dfp1",
        )

    # Reload verifies intact chain; tampering any byte raises TamperDetectedError
    reloaded = AppendOnlyLookLedger(ledger_path, max_looks_per_version=2, max_looks_per_domain=3)
    assert len(reloaded.records) == 3
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["score_table"]["rmse"] = 0.001
    lines[0] = json.dumps(tampered, sort_keys=True)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(TamperDetectedError):
        AppendOnlyLookLedger(ledger_path)

    # Pre-registered prediction scoring + unpredicted side effect + NaN refusal
    preds = (
        PredictionSpec("rmse", expected_direction=-1, expected_magnitude=0.05, tolerance=0.01),
    )
    scored = score_predictions(preds, {"rmse": -0.04, "side_metric": 0.12})
    assert scored[0].direction_hit and scored[0].magnitude_within_band
    assert scored[1].is_unpredicted_effect and scored[1].spec.metric == "side_metric"
    with pytest.raises(LookLedgerError, match="Non-finite"):
        score_predictions(preds, {"rmse": float("nan")})


def test_compiler_and_layer4_enforce_gap_register_coverage_monotonicity() -> None:
    """SimulatorSpec(gap_register=...) populates coverage/hash and enforces monotonicity in L4."""
    _, reg1, reg2 = _goal_and_registers()
    onto = Ontology("toy-gap-compiler")
    onto.agent_type("pool", capacity=1, description="Two conserving pools.")
    onto.quantity("pool", "a", kind="stock", unit="u")
    onto.quantity("pool", "b", kind="stock", unit="u")
    onto.conserved("mass", ["pool.a", "pool.b"], credential="rank 1: identity")
    onto.mechanism(
        "move_rule",
        closures=["smooth"],
        credential="rank 3: behavioural transfer",
        generative_process=(
            "Pool A transfers a bounded smooth fraction of conserved mass into Pool B at each "
            "step while staying strictly positive across interior acceptance draws so the "
            "compiler and gap register can be validated end-to-end."
        ),
        consequences=(
            "Conserves total mass identically and exposes exact gradients for Layer 3 and "
            "coverage-monotonicity checks in Layer 4."
        ),
    )
    onto.flow("move", {"pool.a": -1, "pool.b": 1}, mechanism="move_rule")

    base_spec = SimulatorSpec(
        domain="toy",
        model_name="toy-gap",
        goal_ontology_version="goal-v1.0-toy",
        ontology=onto,
        tier1_entries=(
            Tier1Entry(
                name="dt",
                kind="enacted_rule",
                unit="step",
                source="test",
                value=1.0,
                validity_start="2026-01-01",
                regime="unit",
            ),
        ),
        tier3_metadata=(
            Tier3Metadata(
                mechanism="move_rule",
                parameter_names=("rate",),
                joining_rule="Single step.",
                idealisations=("Well-mixed.",),
                domain_of_acceptance={"rate": (0.05, 0.85)},
                channel="continuous",
            ),
        ),
        default_params={"rate": 0.4},
        residual_fn=lambda p: {"mass": ((1.0 - p["rate"]) + p["rate"]) - 1.0},
        nonnegative_fn=lambda p: {"a": 1.0 - p["rate"], "b": p["rate"]},
        objective_fn=lambda p: (p["rate"] - 0.3) ** 2,
        outputs_fn=lambda p: {"b": jnp.asarray([p["rate"]], dtype=jnp.float64)},
        goal_counts={"implemented": 1, "simplified": 0, "absent": 1},
        gap_register=reg2,
    )
    compiled = ConservingCompiler(VerifierConfig(n_conservation_draws=2)).compile(base_spec)
    preds = {"b": np.asarray([0.4], dtype=np.float64)}
    l4_ok, cert_ok = compiled.validate_and_certify(
        predictions=preds,
        targets=preds,
        tier2b_checks={"pos": lambda pr: float(pr["b"][0]) > 0.0},
        previous_gap_register=reg1,
    )
    assert l4_ok.passed, l4_ok.errors
    assert cert_ok.weighted_goal_coverage == pytest.approx(1.0)
    assert cert_ok.goal_counts == {"implemented": 2, "simplified": 0, "absent": 0}
    assert cert_ok.code_and_data_hashes["goal_ontology_sha256"] == reg2.goal.fingerprint()

    # Regressing from reg2 -> reg1 without owner ruling fails Layer 4 closed
    regressed_spec = replace(base_spec, gap_register=reg1)
    compiled_reg = ConservingCompiler(VerifierConfig(n_conservation_draws=2)).compile(
        regressed_spec
    )
    l4_fail, cert_fail = compiled_reg.validate_and_certify(
        predictions=preds,
        targets=preds,
        tier2b_checks={"pos": lambda pr: float(pr["b"][0]) > 0.0},
        previous_gap_register=reg2,
    )
    assert not l4_fail.passed
    assert not cert_fail.validation_passed
    assert any("monotonicity" in e for e in l4_fail.errors)
