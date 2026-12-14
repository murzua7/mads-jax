"""Hybrid training: gradient and gradient-free methods in one step.

The parameters split into two sets. The gradient set is trained by an Optax
optimiser on back-propagated gradients. The searched set (discrete choices,
integers, or continuous values the modeller will not differentiate) is trained by
a strategy from ``search``. ``make_hybrid_step`` builds one compiled step that
trains both:

1. the strategy proposes N members of the searched set;
2. for every member, the loss and its gradient with respect to the gradient set
   are computed together, batched over members with ``vmap``;
3. the gradient set takes an Optax step on the average of the members' gradients.
   For a draw of N members, that average is an unbiased estimate of the gradient
   of the expected loss over the search distribution, so the continuous parameters
   learn to fit across the candidates the search still entertains. As the search
   concentrates, it becomes the gradient at the chosen configuration;
4. the strategy takes the members' losses, all evaluated at the current gradient
   set, as its fitness.

Two limits to bear in mind. First, the gradient
half descends the expected loss over the search distribution, and with a fixed
``sigma`` a continuous search distribution never concentrates, so the gradient set
fits that smoothed loss and not the loss at the search's mean. Categorical logits
can collapse, and then the two agree. Each step therefore also reports
``loss_at_mean``, the loss at the search's current best estimate, and a final refit
of the gradient set with the searched parameters fixed at their mean is advisable.
Second, the two halves do not descend one shared objective: rank shaping makes the
search invariant to monotone changes of the loss, and EGGROLL follows an
approximate score. The unbiasedness above holds for the gradient half only.

Two diagnostics let each half inform the other:

- ``surrogate_check`` compares the smoothed model's back-propagated gradient with a
  Gaussian-smoothing estimate of the exact model's gradient, run in exact mode.
  That estimate converges to the gradient of the exact loss smoothed at scale
  ``sigma``, not to the exact gradient, so one ``sigma`` confounds stand-in bias with
  smoothing. ``surrogate_curve`` runs the check over a sweep of ``sigma`` with the same
  directions at every scale. Agreement at small ``sigma``, where no perturbation
  crosses a kink, measures the stand-ins' slope bias. Counting kink crossings per
  perturbation is planned. The catalogued forward-value bias stays the
  primary report of stand-in bias, and this check is for slopes.
- ``zero_gradient_report`` names gradient-set leaves whose gradient is exactly zero
  for every member, and gives the cause read from the jaxpr: a declared discrete
  site or cut on every path to the loss (a candidate for search), a path with no
  such site (a structural zero, such as a factor held at zero, which search would
  not fix either), or no path at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from jax.flatten_util import ravel_pytree

from mads_jax.inference.search import OpenES
from mads_jax.model.jaxpr import PASS, forward
from mads_jax.smooth import exact

Array = Any
PyTree = Any
LossFn = Callable[[PyTree, PyTree], Array]  # (gradient set, searched set) -> scalar loss


@dataclass(frozen=True)
class HybridState:
    grad_params: PyTree
    opt_state: PyTree
    search_state: Any


jax.tree_util.register_dataclass(
    HybridState, data_fields=["grad_params", "opt_state", "search_state"], meta_fields=[]
)


def init_hybrid(
    strategy: Any,
    optimizer: optax.GradientTransformation,
    grad_params: PyTree,
    searched: PyTree,
) -> HybridState:
    """The starting state: the optimiser's state for the gradient set, the strategy's for the
    searched set."""
    return HybridState(grad_params, optimizer.init(grad_params), strategy.init(searched))


def make_hybrid_step(
    loss_fn: LossFn,
    strategy: Any,
    optimizer: optax.GradientTransformation,
) -> Callable[[HybridState, Array], tuple[HybridState, dict[str, Array]]]:
    """A compiled step that trains the gradient set and the searched set together.

    With an ``OpenES`` strategy whose ``guide_weight`` is positive, the step also
    differentiates the loss with respect to the searched set at its current mean,
    and uses that surrogate gradient as the search's guide.
    """
    value_and_grad = jax.value_and_grad(loss_fn, argnums=0)
    guided = isinstance(strategy, OpenES) and strategy.guide_weight > 0
    if getattr(strategy, "host", False):
        return _host_hybrid_step(loss_fn, strategy, optimizer)

    def step(state: HybridState, key: Array) -> tuple[HybridState, dict[str, Array]]:
        if guided:
            guide = jax.grad(loss_fn, argnums=1)(
                state.grad_params, strategy.mean(state.search_state)
            )
            members, noise = strategy.ask(state.search_state, key, guide)
        else:
            members, noise = strategy.ask(state.search_state, key)
        losses, grads = jax.vmap(value_and_grad, in_axes=(None, 0))(state.grad_params, members)
        mean_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), grads)
        updates, opt_state = optimizer.update(mean_grad, state.opt_state, state.grad_params)
        grad_params = optax.apply_updates(state.grad_params, updates)
        search_state = strategy.tell(state.search_state, noise, losses)
        flat, _ = ravel_pytree(mean_grad)
        info = {
            "loss_mean": jnp.mean(losses),
            "loss_min": jnp.min(losses),
            "loss_at_mean": loss_fn(grad_params, strategy.mean(search_state)),
            "grad_norm": jnp.linalg.norm(flat),
        }
        return HybridState(grad_params, opt_state, search_state), info

    return jax.jit(step)


def _host_hybrid_step(
    loss_fn: LossFn, strategy: Any, optimizer: optax.GradientTransformation
) -> Callable[[HybridState, Array], tuple[HybridState, dict[str, Array]]]:
    """The hybrid step for a strategy that runs on the host, such as CMA-ES: its ask and
    tell run in NumPy, and the members' losses, gradients and the Optax update are compiled."""
    batched = jax.jit(jax.vmap(jax.value_and_grad(loss_fn, argnums=0), in_axes=(None, 0)))

    @jax.jit
    def apply(grads: PyTree, opt_state: PyTree, params: PyTree) -> tuple[PyTree, PyTree, Array]:
        mean_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), grads)
        updates, opt_state = optimizer.update(mean_grad, opt_state, params)
        return (
            optax.apply_updates(params, updates),
            opt_state,
            jnp.linalg.norm(ravel_pytree(mean_grad)[0]),
        )

    at_mean = jax.jit(loss_fn)

    def step(state: HybridState, key: Array) -> tuple[HybridState, dict[str, Array]]:
        members, noise = strategy.ask(state.search_state, key)
        losses, grads = batched(state.grad_params, members)
        grad_params, opt_state, norm = apply(grads, state.opt_state, state.grad_params)
        search_state = strategy.tell(state.search_state, noise, losses)
        info = {
            "loss_mean": jnp.mean(losses),
            "loss_min": jnp.min(losses),
            "loss_at_mean": at_mean(grad_params, strategy.mean(search_state)),
            "grad_norm": norm,
        }
        return HybridState(grad_params, opt_state, search_state), info

    return step


@dataclass(frozen=True)
class LMState:
    grad_params: PyTree
    mu: Array
    search_state: Any


jax.tree_util.register_dataclass(
    LMState, data_fields=["grad_params", "mu", "search_state"], meta_fields=[]
)


def _next_mu(accept: Array, mu: Array, mu_min: float, mu_max: float) -> Array:
    """Damping after a trial step: down by 3 on acceptance, up by 4 on rejection, kept within
    [mu_min, mu_max]. Without the upper bound a long run of rejections overflows mu to inf,
    the damped system then gives NaN steps, and fitting never resumes."""
    return jnp.where(accept, jnp.maximum(mu / 3.0, mu_min), jnp.minimum(mu * 4.0, mu_max))


def make_lm_hybrid_step(
    residual_fn: Callable[[PyTree, PyTree], Array],
    strategy: Any,
    mu_min: float = 1e-8,
    step_cap: float | None = None,
    mu_max: float = 1e12,
) -> Callable[[LMState, Array], tuple[LMState, dict[str, Array]]]:
    """A hybrid step whose gradient half is Levenberg-Marquardt on residuals, as DABS's trainer.

    ``residual_fn(gradient set, searched set)`` returns a residual vector, and the loss is
    its squared norm. Over the N members, the step sums each member's J_i^T J_i and
    J_i^T r_i, which is Gauss-Newton for the expected squared residual with members
    treated as extra data, not the Jacobian of the mean residual.
    It solves (A + mu diag(A + 1e-12)) d = -b, caps the step at ``step_cap`` in the largest
    coordinate if given, and accepts it only if the members' mean loss falls, in which
    case mu falls by 3 (to ``mu_min``) and otherwise rises by 4 (to ``mu_max``), as DABS's
    trainer does. The strategy is told the losses at the gradient set the members were
    evaluated with.
    Strategies that run on the host are not supported here.
    """
    if getattr(strategy, "host", False):
        raise ValueError("make_lm_hybrid_step needs a compiled strategy, not a host strategy")

    def member_terms(flat: Array, unravel: Any, member: PyTree) -> tuple[Array, Array, Array]:
        r = residual_fn(unravel(flat), member)
        J = jax.jacfwd(lambda v: residual_fn(unravel(v), member))(flat)
        return J.T @ J, J.T @ r, jnp.sum(r**2)

    def step(state: LMState, key: Array) -> tuple[LMState, dict[str, Array]]:
        members, noise = strategy.ask(state.search_state, key)
        flat, unravel = ravel_pytree(state.grad_params)
        A, b, losses = jax.vmap(lambda m: member_terms(flat, unravel, m))(members)
        A, b = jnp.mean(A, axis=0), jnp.mean(b, axis=0)
        damped = A + state.mu * jnp.diag(jnp.diag(A) + 1e-12)
        d = jnp.linalg.solve(damped, -b)
        if step_cap is not None:
            d = d * jnp.minimum(1.0, step_cap / jnp.maximum(jnp.max(jnp.abs(d)), 1e-300))
        trial = jax.vmap(lambda m: jnp.sum(residual_fn(unravel(flat + d), m) ** 2))(members)
        accept = jnp.mean(trial) < jnp.mean(losses)
        new_flat = jnp.where(accept, flat + d, flat)
        mu = _next_mu(accept, state.mu, mu_min, mu_max)
        search_state = strategy.tell(state.search_state, noise, losses)
        info = {
            "loss_mean": jnp.mean(losses),
            "trial_mean": jnp.mean(trial),
            "accepted": accept,
            "mu": mu,
        }
        return LMState(unravel(new_flat), mu, search_state), info

    return jax.jit(step)


def lm_refit(
    residual_fn: Callable[[PyTree, PyTree], Array],
    grad_params: PyTree,
    searched: PyTree,
    iterations: int = 30,
    mu: float = 1.0,
    mu_min: float = 1e-8,
    step_cap: float | None = None,
    mu_max: float = 1e12,
) -> PyTree:
    """Levenberg-Marquardt on the gradient set with the searched set fixed at ``searched``.

    Use after hybrid training: the hybrid gradient fits the loss averaged over the search
    distribution, so the gradient set is refitted at the chosen configuration. Same step,
    damping and acceptance rule as ``make_lm_hybrid_step``.
    """
    flat, unravel = ravel_pytree(grad_params)

    def resid(v: Array) -> Array:
        return residual_fn(unravel(v), searched)

    @jax.jit
    def one(v: Array, m: Array) -> tuple[Array, Array]:
        r = resid(v)
        J = jax.jacfwd(resid)(v)
        A, b = J.T @ J, J.T @ r
        d = jnp.linalg.solve(A + m * jnp.diag(jnp.diag(A) + 1e-12), -b)
        if step_cap is not None:
            d = d * jnp.minimum(1.0, step_cap / jnp.maximum(jnp.max(jnp.abs(d)), 1e-300))
        better = jnp.sum(resid(v + d) ** 2) < jnp.sum(r**2)
        return jnp.where(better, v + d, v), _next_mu(better, m, mu_min, mu_max)

    m = jnp.minimum(jnp.asarray(mu), mu_max)
    for _ in range(iterations):
        flat, m = one(flat, m)
    return unravel(flat)


_BLOCKING_PREFIXES = ("mads_discrete__", "mads_cut__")


def _blocker(eqn: Any) -> str | None:
    """The name of a declared discrete site or cut, or 'stop_gradient', if the equation is one."""
    if eqn.primitive.name == "stop_gradient":
        return "stop_gradient"
    name = str(eqn.params.get("name", ""))
    if eqn.primitive.name in ("jit", "pjit") and name.startswith(_BLOCKING_PREFIXES):
        return name
    return None


def _cause(jaxpr: Any, index: int) -> str:
    start = [k == index for k in range(len(jaxpr.invars))]
    outs, blocked_by = forward(jaxpr, start, _blocker)
    if any(outs):
        return (
            "structural zero: a path reaches the loss with no declared discrete site or cut, so "
            "the zero comes from the model itself, such as a factor held at zero or an undeclared "
            "discrete operation"
        )

    def opening(*names: str) -> Any:
        """A blocker that passes straight through the named blocks (all of them if none named)."""
        return lambda e: PASS if (b := _blocker(e)) is not None and (not names or b in names) else b

    if not blocked_by or not any(forward(jaxpr, start, opening())[0]):
        # no block met, or none of the blocks met lies on a path to the loss
        return "unused: the loss does not depend on it"
    on_path = {b for b in blocked_by if any(forward(jaxpr, start, opening(b))[0])}
    # blocks in series open no path one at a time, so then every block met is named
    return "behind " + ", ".join(sorted(on_path or blocked_by)) + ": a candidate for search"


def zero_gradient_report(loss_fn: LossFn, grad_params: PyTree, members: PyTree) -> dict[str, str]:
    """Gradient-set leaves whose gradient is exactly zero for every member, with the cause.

    The cause is read from the jaxpr of the loss at the first member: whether every
    path from the leaf to the loss passes a declared discrete site or cut, or a path
    avoids them all (a structural zero), or there is no path. The reading follows the
    data into loops (``scan``, ``while``), branches (``cond``) and nested ``jit``.
    """
    grads = jax.vmap(jax.grad(loss_fn, argnums=0), in_axes=(None, 0))(grad_params, members)
    first = jax.tree.map(lambda m: m[0], members)
    closed = jax.make_jaxpr(lambda g: loss_fn(g, first))(grad_params)
    out: dict[str, str] = {}
    for i, (path, g) in enumerate(jax.tree_util.tree_leaves_with_path(grads)):
        if bool(jnp.all(g == 0)):
            out[jax.tree_util.keystr(path)] = _cause(closed.jaxpr, i)
    return out


def surrogate_check(
    loss_fn: Callable[[PyTree], Array],
    params: PyTree,
    key: Array,
    sigma: float,
    pairs: int,
) -> dict[str, Array]:
    """Agreement between the smoothed model's gradient and an estimate of the exact model's.

    ``loss_fn`` takes the parameters being checked and uses the package's smooth
    stand-ins. The smooth gradient is back-propagated in smooth mode. The exact
    estimate averages (L(p + sigma e) - L(p - sigma e)) e / (2 sigma) over
    ``pairs`` antithetic Gaussian directions, with every L evaluated in exact mode,
    so it estimates the gradient of the exact loss smoothed at scale ``sigma``.

    Returns, for each leaf path and for ``"all"``: the cosine between the two
    gradients and the ratio of their norms (exact estimate over smooth gradient).
    """
    smooth_grad = jax.grad(loss_fn)(params)
    flat, unravel = ravel_pytree(params)
    z = jax.random.normal(key, (pairs, flat.shape[0]), dtype=flat.dtype)

    def exact_loss(v: Array) -> Array:
        return loss_fn(unravel(v))

    with exact():
        plus = jax.jit(jax.vmap(exact_loss))(flat + sigma * z)
        minus = jax.jit(jax.vmap(exact_loss))(flat - sigma * z)
    est_flat = ((plus - minus)[:, None] * z).mean(axis=0) / (2.0 * sigma)
    estimate = unravel(est_flat)

    def compare(a: Array, b: Array) -> tuple[Array, Array]:
        a, b = jnp.ravel(a), jnp.ravel(b)
        na, nb = jnp.linalg.norm(a), jnp.linalg.norm(b)
        cos = jnp.dot(a, b) / jnp.maximum(na * nb, 1e-300)
        return cos, nb / jnp.maximum(na, 1e-300)

    out: dict[str, Array] = {}
    leaves = jax.tree_util.tree_leaves_with_path(smooth_grad)
    for (path, g), e in zip(leaves, jax.tree.leaves(estimate), strict=True):
        cos, ratio = compare(g, e)
        out[f"{jax.tree_util.keystr(path)}:cosine"] = cos
        out[f"{jax.tree_util.keystr(path)}:norm_ratio"] = ratio
    cos, ratio = compare(ravel_pytree(smooth_grad)[0], est_flat)
    out["all:cosine"] = cos
    out["all:norm_ratio"] = ratio
    return out


def surrogate_curve(
    loss_fn: Callable[[PyTree], Array],
    params: PyTree,
    key: Array,
    sigmas: tuple[float, ...],
    pairs: int,
) -> list[tuple[float, float, float]]:
    """``surrogate_check`` over a sweep of ``sigma``: (sigma, cosine, norm ratio) for each.

    The same key, so the same directions, serves every ``sigma``, and ``loss_fn``
    must be deterministic in the parameters (fix its simulation key), so every
    perturbed copy and its antithetic twin share their random numbers.
    """
    out = []
    for sigma in sigmas:
        r = surrogate_check(loss_fn, params, key, sigma, pairs)
        out.append((float(sigma), float(r["all:cosine"]), float(r["all:norm_ratio"])))
    return out


__all__ = [
    "HybridState",
    "LMState",
    "init_hybrid",
    "lm_refit",
    "make_hybrid_step",
    "make_lm_hybrid_step",
    "surrogate_check",
    "surrogate_curve",
    "zero_gradient_report",
]
