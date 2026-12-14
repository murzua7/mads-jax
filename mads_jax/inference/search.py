"""Gradient-free search strategies.

Every strategy is a frozen dataclass of settings with four pure methods, so its
state is a pytree and a step can be compiled with ``jax.jit``:

    state = strategy.init(params)              # params: the searched parameters, a pytree
    members, noise = strategy.ask(state, key)  # members: the same pytree with a leading axis N
    state = strategy.tell(state, noise, losses)   # losses: shape (N,), lower is better
    point = strategy.mean(state)               # the current best estimate

All strategies minimise a loss. Fitness, as the evolution-strategies literature
uses the word, is minus the loss. With ``shaping=True`` the losses are replaced by
centred ranks in [-0.5, 0.5] (Salimans et al. 2017), so a few extreme losses
cannot dominate a step and the step size does not depend on the loss's scale.

Choosing a strategy:

- ``OpenES`` for continuous parameters that cannot or should not be
  differentiated, such as a temperature whose gradient is rounding noise.
- ``Eggroll`` for matrix-shaped parameters, such as the weights of a neural
  closure, where full-rank noise per member costs too much memory.
- ``CategoricalSearch`` for a choice among a few options, such as which of a
  mechanism's alternative closures fits the data.
- ``IntegerSearch`` for an integer over a wide range, such as a lag length or a
  number of slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

Array = Any
PyTree = Any


def centred_ranks(losses: Array) -> Array:
    """Utilities in [-0.5, 0.5]: the lowest loss gets +0.5 and the highest -0.5."""
    n = losses.shape[0]
    ranks = jnp.argsort(jnp.argsort(-losses)).astype(jnp.float64)
    return ranks / max(n - 1, 1) - 0.5


def utilities(losses: Array, shaping: bool) -> Array:
    """What each member contributes to the step: higher for lower loss, mean zero."""
    if shaping:
        return centred_ranks(losses)
    return -(losses - jnp.mean(losses))


def _check_population(n: int, antithetic: bool) -> None:
    if n < 2 or (antithetic and n % 2):
        raise ValueError(f"population {n} must be at least 2, and even with antithetic pairs")


# ----------------------------------------------------------------------------------- OpenES
@dataclass(frozen=True)
class OpenESState:
    mean: Array  # flat vector
    unravel: Any


jax.tree_util.register_dataclass(OpenESState, data_fields=["mean"], meta_fields=["unravel"])


@dataclass(frozen=True)
class OpenES:
    """Gaussian evolution strategies with antithetic pairs (Salimans et al. 2017).

    Use when: continuous parameters must be trained without their gradient, because
    the model is not differentiable in them, or their gradient is noise, or the
    modeller will not risk it.
    Why: it estimates the gradient of the loss smoothed by Gaussian noise of scale
    ``sigma`` from forward evaluations alone, so it works through exact discrete
    operations. Antithetic pairs cancel the noise's first-order error.

    ``guide_weight`` in [0, 1) mixes in noise along a guide direction, usually a
    surrogate gradient from the smoothed model, as in guided evolution strategies
    (Maheswaranathan et al. 2019). The covariance becomes
    (1 - w) I + w d u u^T with u the unit guide and d the dimension, which keeps the
    total variance of isotropic noise. The step then estimates the covariance times
    the smoothed gradient, a descent direction tilted towards the guide.
    """

    sigma: float
    learning_rate: float
    population: int
    shaping: bool = True
    guide_weight: float = 0.0

    def init(self, params: PyTree) -> OpenESState:
        _check_population(self.population, True)
        flat, unravel = ravel_pytree(params)
        return OpenESState(jnp.asarray(flat, dtype=jnp.float64), unravel)

    def ask(
        self, state: OpenESState, key: Array, guide: PyTree | None = None
    ) -> tuple[PyTree, Array]:
        d = state.mean.shape[0]
        half = self.population // 2
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (half, d), dtype=jnp.float64)
        if guide is not None and self.guide_weight > 0:
            g, _ = ravel_pytree(guide)
            u = g / jnp.maximum(jnp.linalg.norm(g), 1e-300)
            s = jax.random.normal(k2, (half, 1), dtype=jnp.float64)
            w = self.guide_weight
            z = math.sqrt(1.0 - w) * z + jnp.sqrt(w * d) * s * u
        eps = jnp.concatenate([z, -z], axis=0)
        members = jax.vmap(state.unravel)(state.mean + self.sigma * eps)
        return members, eps

    def gradient(self, state: OpenESState, noise: Array, losses: Array) -> PyTree:
        """The estimated gradient of the smoothed loss, as a pytree like the parameters.

        Feed it to any Optax optimiser in place of ``tell``, for instance Adam, as
        Salimans et al. (2017) did. With shaping on, it estimates the gradient of a
        rank-transformed loss, which points the same way but has no fixed scale.
        """
        u = utilities(losses, self.shaping)
        return state.unravel(-(noise.T @ u) / (self.population * self.sigma))

    def tell(self, state: OpenESState, noise: Array, losses: Array) -> OpenESState:
        step, _ = ravel_pytree(self.gradient(state, noise, losses))
        return OpenESState(state.mean - self.learning_rate * step, state.unravel)

    def mean(self, state: OpenESState) -> PyTree:
        return state.unravel(state.mean)


# ----------------------------------------------------------------------------------- EGGROLL
@dataclass(frozen=True)
class EggrollState:
    params: PyTree


jax.tree_util.register_dataclass(EggrollState, data_fields=["params"], meta_fields=[])


@dataclass(frozen=True)
class Eggroll:
    """Low-rank evolution strategies for matrix parameters (EGGROLL, Sarkar et al. 2026,
    arXiv 2511.16652, Algorithm 1 and equation 6).

    Use when: the searched parameters include large matrices, such as the weights of
    a neural module inside a behavioural closure, or a model that runs in integer
    arithmetic and so has no gradient at all.
    Why: each member perturbs a matrix M of shape (m, n) by E = A B^T / sqrt(r), with
    A of shape (m, r) and B of shape (n, r) drawn independently, so the noise per
    member costs r (m + n) numbers instead of m n. The update averages the members'
    E weighted by their utilities, a matrix of rank up to N r. Leaves that are not
    matrices get full Gaussian noise, as in ``OpenES``.

    Equation 6 evaluates each member at W = M + sigma E_i and ascends the fitness f:
    M <- M + (alpha / N) sum_i E_i f(M + sigma E_i), with 1 / sigma absorbed into
    alpha. Here the fitness is minus the loss. The entries of A and B need only be
    independent, zero-mean, symmetric, with unit variance and finite fourth moments
    (the paper's Assumption 1), and Gaussian is the choice made here. The paper
    approximates the score of the low-rank distribution by minus E (its equation
    5), which is exact only as r grows, so at finite r the update is not an
    unbiased gradient of the evolution-strategies objective for that distribution.

    Two departures from equation 6, both from Salimans et al. (2017): antithetic
    pairs (E and -E) and rank shaping are on by default, and the step is divided by
    ``sigma``, so equation 6's step size alpha equals ``learning_rate / sigma``. The
    generic version here builds each member's matrix M + sigma E. The paper's speed
    comes from applying x A B^T separately inside the forward pass, which needs the
    model's matrix products written for it.
    """

    sigma: float
    learning_rate: float
    population: int
    rank: int = 1
    shaping: bool = True
    antithetic: bool = True

    def init(self, params: PyTree) -> EggrollState:
        _check_population(self.population, self.antithetic)
        if self.rank < 1:
            raise ValueError(f"rank {self.rank} must be at least 1")
        return EggrollState(jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float64), params))

    def _noise_leaf(self, key: Array, leaf: Array) -> Array:
        n = self.population // 2 if self.antithetic else self.population
        if leaf.ndim == 2:
            m, k = leaf.shape
            ka, kb = jax.random.split(key)
            a = jax.random.normal(ka, (n, m, self.rank), dtype=jnp.float64)
            b = jax.random.normal(kb, (n, k, self.rank), dtype=jnp.float64)
            e = jnp.einsum("imr,ikr->imk", a, b) / math.sqrt(self.rank)
        else:
            e = jax.random.normal(key, (n, *leaf.shape), dtype=jnp.float64)
        return jnp.concatenate([e, -e], axis=0) if self.antithetic else e

    def ask(self, state: EggrollState, key: Array) -> tuple[PyTree, PyTree]:
        leaves, treedef = jax.tree.flatten(state.params)
        keys = jax.random.split(key, len(leaves))
        noise = jax.tree.unflatten(
            treedef, [self._noise_leaf(k, x) for k, x in zip(keys, leaves, strict=True)]
        )
        members = jax.tree.map(lambda x, e: x[None] + self.sigma * e, state.params, noise)
        return members, noise

    def gradient(self, state: EggrollState, noise: PyTree, losses: Array) -> PyTree:
        """The estimated gradient of the smoothed loss, for any Optax optimiser."""
        u = utilities(losses, self.shaping)
        scale = 1.0 / (self.population * self.sigma)
        return jax.tree.map(lambda e: -scale * jnp.tensordot(u, e, axes=(0, 0)), noise)

    def tell(self, state: EggrollState, noise: PyTree, losses: Array) -> EggrollState:
        g = self.gradient(state, noise, losses)
        return EggrollState(jax.tree.map(lambda x, d: x - self.learning_rate * d, state.params, g))

    def mean(self, state: EggrollState) -> PyTree:
        return state.params


# ----------------------------------------------------------------------------------- categorical
@dataclass(frozen=True)
class CategoricalState:
    logits: dict[str, Array]


jax.tree_util.register_dataclass(CategoricalState, data_fields=["logits"], meta_fields=[])


@dataclass(frozen=True)
class CategoricalSearch:
    """A categorical distribution over each choice, trained by the score-function estimate.

    Use when: a parameter is one of a few named options, such as which of a
    mechanism's alternative closures is active (rule O5 of the tiering document:
    contending closures are adjudicated by training), or which of several
    expectation schemes agents use.
    Why: each member draws one option per choice, and the logits move towards the
    options of members with low loss: the step for a choice is the average over
    members of (one-hot of its draw minus the current probabilities) times its
    utility. Options are never smoothed into each other, so every evaluated model
    is a real configuration. ``options`` maps each choice to its number of options.
    """

    options: tuple[tuple[str, int], ...]
    learning_rate: float
    population: int
    shaping: bool = True

    def init(self, params: PyTree | None = None) -> CategoricalState:
        _check_population(self.population, False)
        return CategoricalState({name: jnp.zeros(n, dtype=jnp.float64) for name, n in self.options})

    def ask(self, state: CategoricalState, key: Array) -> tuple[dict[str, Array], dict[str, Array]]:
        keys = jax.random.split(key, len(self.options))
        draws = {
            name: jax.random.categorical(k, state.logits[name], shape=(self.population,))
            for k, (name, _) in zip(keys, self.options, strict=True)
        }
        return draws, draws

    def tell(
        self, state: CategoricalState, noise: dict[str, Array], losses: Array
    ) -> CategoricalState:
        u = utilities(losses, self.shaping)
        new = {}
        for name, n in self.options:
            p = jax.nn.softmax(state.logits[name])
            hot = jax.nn.one_hot(noise[name], n, dtype=jnp.float64)
            new[name] = state.logits[name] + self.learning_rate * jnp.mean(
                (hot - p) * u[:, None], axis=0
            )
        return CategoricalState(new)

    def mean(self, state: CategoricalState) -> dict[str, Array]:
        """The most probable option of each choice."""
        return {name: jnp.argmax(state.logits[name]) for name, _ in self.options}

    def probabilities(self, state: CategoricalState) -> dict[str, Array]:
        return {name: jax.nn.softmax(state.logits[name]) for name, _ in self.options}


# ----------------------------------------------------------------------------------- integer
@dataclass(frozen=True)
class IntegerState:
    mean: dict[str, Array]


jax.tree_util.register_dataclass(IntegerState, data_fields=["mean"], meta_fields=[])


@dataclass(frozen=True)
class IntegerSearch:
    """Evolution strategies on a continuous mean, with every member evaluated at an integer.

    Use when: a parameter is an integer over a range too wide to list as options,
    such as a lag length, a number of loan slots or a minimum firm size.
    Why: a Gaussian mean moves by evolution strategies, while each member is rounded
    and clipped to ``[lo, hi]`` before it is evaluated, so the model only ever runs
    with valid integers. The step uses the unrounded noise, which keeps the
    estimate of the smoothed gradient. ``bounds`` maps each parameter to (lo, hi).
    """

    bounds: tuple[tuple[str, int, int], ...]
    sigma: float
    learning_rate: float
    population: int
    shaping: bool = True

    def init(self, params: dict[str, Array]) -> IntegerState:
        _check_population(self.population, True)
        return IntegerState(
            {name: jnp.asarray(params[name], dtype=jnp.float64) for name, _, _ in self.bounds}
        )

    def ask(self, state: IntegerState, key: Array) -> tuple[dict[str, Array], dict[str, Array]]:
        keys = jax.random.split(key, len(self.bounds))
        half = self.population // 2
        members, noise = {}, {}
        for k, (name, lo, hi) in zip(keys, self.bounds, strict=True):
            z = jax.random.normal(k, (half,), dtype=jnp.float64)
            eps = jnp.concatenate([z, -z])
            noise[name] = eps
            members[name] = jnp.clip(jnp.round(state.mean[name] + self.sigma * eps), lo, hi).astype(
                jnp.int32
            )
        return members, noise

    def tell(self, state: IntegerState, noise: dict[str, Array], losses: Array) -> IntegerState:
        u = utilities(losses, self.shaping)
        new = {}
        for name, lo, hi in self.bounds:
            step = jnp.dot(noise[name], u) / (self.population * self.sigma)
            new[name] = jnp.clip(state.mean[name] + self.learning_rate * step, lo, hi)
        return IntegerState(new)

    def mean(self, state: IntegerState) -> dict[str, Array]:
        return {name: jnp.round(state.mean[name]).astype(jnp.int32) for name, _, _ in self.bounds}


__all__ = [
    "CategoricalSearch",
    "Eggroll",
    "IntegerSearch",
    "OpenES",
    "centred_ranks",
    "utilities",
]
