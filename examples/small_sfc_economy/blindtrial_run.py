"""Deterministic BlindTrial audit runner for the small stock-flow consistent economy."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

import mads_jax
from examples.small_sfc_economy.economy_model import build_model, opening
from examples.small_sfc_economy.ontology import build_ontology
from mads_jax.simulate import simulate
from mads_jax.smooth import relu


def smooth_relu_probe(x: jax.Array) -> jax.Array:
    """Single-array smooth stand-in wrapper for BlindTrial automatic-differentiation probes."""
    return jnp.sum(relu("blindtrial_probe", x, 0.1))


def run_economy(data_path: Path, seed: int, steps: int = 12) -> dict[str, float]:
    """Run the small stock-flow consistent economy and return conserved summary metrics."""
    mads_jax.enable_float64()
    with data_path.open("r", encoding="utf-8", newline="") as handle:
        deposits = [float(row["initial_deposit"]) for row in csv.DictReader(handle)]
    if not deposits:
        raise ValueError("Input CSV must contain at least one cohort row.")
    mean_initial_deposit = sum(deposits) / len(deposits)

    onto = build_ontology(households=40, firms=8, banks=2)
    model = build_model(onto)
    state, statics = opening(model)

    hh_count = model.layout.capacities["households"]
    bank_count = model.layout.capacities["banks"]
    hh_deposits = jnp.full(hh_count, mean_initial_deposit, dtype=jnp.float64)
    firm_deposits = state["agents"]["firms"]["deposits"]
    total_deposits = jnp.sum(hh_deposits) + jnp.sum(firm_deposits)
    state["agents"]["households"]["deposits"] = hh_deposits
    state["agents"]["banks"]["deposit_liabilities"] = jnp.full(
        bank_count, total_deposits / bank_count, dtype=jnp.float64
    )

    final, traj = simulate(
        model,
        model.init_params(),
        state,
        statics,
        steps=steps,
        key=jax.random.key(seed),
    )

    hh_end = jnp.sum(final["agents"]["households"]["deposits"])
    firm_end = jnp.sum(final["agents"]["firms"]["deposits"])
    bank_liab = jnp.sum(final["agents"]["banks"]["deposit_liabilities"])
    deposit_residual = float(jnp.abs((hh_end + firm_end) - bank_liab))

    firm_debt = jnp.sum(final["agents"]["firms"]["debt"])
    loan_principal = jnp.sum(final["relations"]["lending"]["principal"])
    debt_residual = float(jnp.abs(firm_debt - loan_principal))

    obs: dict[str, Any] = traj.observations
    return {
        "household_deposit_share": float(obs["household_deposit_share"][-1]),
        "mean_price": float(obs["mean_price"][-1]),
        "max_deposit_residual": deposit_residual,
        "max_debt_residual": debt_residual,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    metrics = run_economy(args.data, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
