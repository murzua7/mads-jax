"""CMA-ES, the evolution strategy with covariance matrix adaptation.

The constants are the defaults of Hansen's tutorial (2016) for n dimensions, and the
update follows Hansen's standard ``cma_settings`` and ``cma_update`` rules
``scripts/jax_job/reverse_stress.py``. The draws follow
``scripts/jax_job/optimiser_compare.py``: each generation draws its standard normals
from ``numpy.random.default_rng([seed, generation])``, ranks candidates by loss with
a stable sort (ties go to the earlier draw), and keeps the best half. A test pins
the trajectory against a golden reference on a fixed quadratic problem: to the last bit on
the machine that wrote the reference, and within a relative 1e-10 on machines whose
matrix routines round differently.

Use when: a few dozen continuous values must be fitted without gradients and their
scales or correlations are unknown. CMA-ES learns the covariance of good steps, so
it adapts to badly scaled and correlated problems where plain evolution strategies
stall.

It runs in NumPy on the host, not inside a compiled JAX function.
The same ``init``, ``ask``, ``tell`` and ``mean`` interface as the other strategies
lets it serve in ``make_hybrid_step``, which runs a host strategy's two calls outside
the compiled part. ``ask`` ignores the JAX key: the seed and the generation fix the
draws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

PyTree = Any


@dataclass(frozen=True)
class CMASettings:
    """Hansen's (2016) default constants for n dimensions."""

    n: int
    pop: int
    parents: int
    weights: np.ndarray
    mueff: float
    cc: float
    cs: float
    c1: float
    cmu: float
    damps: float
    chi: float


def cma_settings(n: int) -> CMASettings:
    pop = 4 + int(3.0 * math.log(n))
    parents = pop // 2
    weights = math.log((pop + 1) / 2) - np.log(np.arange(1, parents + 1))
    weights = weights / weights.sum()
    mueff = 1.0 / np.sum(weights**2)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    return CMASettings(
        n,
        pop,
        parents,
        weights,
        mueff,
        (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n),
        cs,
        c1,
        min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff)),
        1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs,
        math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
    )


def cma_update(
    k: CMASettings,
    mean: np.ndarray,
    sigma: float,
    C: np.ndarray,
    pc: np.ndarray,
    ps: np.ndarray,
    chosen: np.ndarray,
    generation: int,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """One generation's update from the chosen steps, best first.

    Returns (mean, sigma, C, pc, ps).
    """
    vals, B = np.linalg.eigh(C)
    roots = np.sqrt(np.maximum(vals, 0.0))
    step = k.weights @ chosen
    mean = mean + sigma * step
    ps = (1.0 - k.cs) * ps + math.sqrt(k.cs * (2.0 - k.cs) * k.mueff) * (
        B @ ((B.T @ step) / np.maximum(roots, 1e-300))
    )
    lifted = (
        np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - k.cs) ** (2.0 * generation))
        < (1.4 + 2.0 / (k.n + 1.0)) * k.chi
    )
    pc = (1.0 - k.cc) * pc + (math.sqrt(k.cc * (2.0 - k.cc) * k.mueff) * step if lifted else 0.0)
    C = (
        (1.0 - k.c1 - k.cmu) * C
        + k.c1 * (np.outer(pc, pc) + (0.0 if lifted else k.cc * (2.0 - k.cc)) * C)
        + k.cmu * (chosen.T * k.weights) @ chosen
    )
    sigma = sigma * math.exp((k.cs / k.damps) * (np.linalg.norm(ps) / k.chi - 1.0))
    return mean, sigma, C, pc, ps


@dataclass(frozen=True)
class CMAState:
    mean: np.ndarray
    sigma: float
    C: np.ndarray
    pc: np.ndarray
    ps: np.ndarray
    generation: int
    unravel: Any


@dataclass(frozen=True)
class CMAES:
    """CMA-ES with Hansen's default constants, draws and ranking (host strategy; see module)."""

    sigma0: float
    seed: int
    host: bool = True

    def init(self, params: PyTree) -> CMAState:
        flat, unravel = ravel_pytree(params)
        n = int(flat.shape[0])
        if n < 1:
            raise ValueError("CMA-ES needs at least one parameter")
        mean = np.asarray(flat, dtype=np.float64)
        return CMAState(mean, float(self.sigma0), np.eye(n), np.zeros(n), np.zeros(n), 0, unravel)

    def settings(self, state: CMAState) -> CMASettings:
        return cma_settings(state.mean.shape[0])

    def ask(self, state: CMAState, key: Any = None) -> tuple[PyTree, np.ndarray]:
        k = self.settings(state)
        vals, B = np.linalg.eigh(state.C)
        rng = np.random.default_rng([self.seed, state.generation])
        steps = (rng.standard_normal((k.pop, k.n)) * np.sqrt(np.maximum(vals, 0.0))) @ B.T
        drawn = state.mean + state.sigma * steps
        members = _unravel_rows(state.unravel, drawn)
        return members, steps

    def tell(self, state: CMAState, steps: np.ndarray, losses: Any) -> CMAState:
        k = self.settings(state)
        order = np.argsort(np.asarray(losses, dtype=np.float64), kind="stable")
        chosen = steps[order[: k.parents]]
        mean, sigma, C, pc, ps = cma_update(
            k, state.mean, state.sigma, state.C, state.pc, state.ps, chosen, state.generation + 1
        )
        return CMAState(mean, float(sigma), C, pc, ps, state.generation + 1, state.unravel)

    def mean(self, state: CMAState) -> PyTree:
        return state.unravel(jnp.asarray(state.mean))


def _unravel_rows(unravel: Any, rows: np.ndarray) -> PyTree:
    """A pytree with a leading member axis from a matrix of flat parameter rows."""
    trees = [unravel(jnp.asarray(r)) for r in rows]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)


__all__ = ["CMAES", "CMASettings", "CMAState", "cma_settings", "cma_update"]
