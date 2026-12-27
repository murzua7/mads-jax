"""Causal claims of the ontology, checked against the model's derivatives.

A claim says that raising one quantity moves another with a given sign, within the
step or across steps. Each claim is read over a sample of states along a trajectory,
not at one state, and in two modes, because smooth stand-ins give slopes where the
exact model has none (review of v2, answer 6):

- smooth mode: the directional derivative of the effect along the direction that
  raises the cause, by forward-mode differentiation;
- exact mode: a central finite difference of the effect along the same direction,
  with every stand-in exact.

Each end of a claim is an observation, ``sum(path)``, ``mean(path)`` or
``path[slot]``. ``within_step`` reads the effect at the end of the step that starts
from the perturbed state, ``across_step`` at the end of the following step. The
derivative is total, so it includes indirect paths, and the report says so. A
derivative within ``tolerance`` of zero counts as unknown, never as a contradiction,
and each agreement share is over the samples that decided (``nan`` when none did).

The perturbed state's aggregates are recomputed from it, since the phases of the next
step read aggregates of the state they start from. The sampled states are those of
``simulate(model, params, state, statics, steps, key)``, and each perturbed run draws
the random numbers that roll drew over the same steps, so for a stochastic model the
derivative is along the user's own realisation, and the unperturbed and perturbed runs
share it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mads_jax.model import BuiltModel, make_view
from mads_jax.ontology import Claim, CounterpartSpec, Observation
from mads_jax.simulate import simulate, with_observations
from mads_jax.smooth import exact

_AGG_RE = re.compile(r"^(sum|mean)\((\w+)\.(\w+)\)$")
_SLOT_RE = re.compile(r"^(\w+)\.(\w+)\[(\d+)\]$")


@dataclass
class ClaimResult:
    claim: str
    sign: str
    smooth_agree: float  # share of decided smooth-mode samples with the claimed sign
    exact_agree: float  # share of decided exact-mode samples with the claimed sign
    unknown: int  # smooth-mode samples within tolerance of zero
    samples: int
    decided: int  # smooth-mode samples outside tolerance of zero
    exact_unknown: int  # exact-mode samples within tolerance of zero
    note: str = "total derivative: indirect paths included"


def _section(model: BuiltModel, holder: str) -> str:
    """Where a holder's quantities live: an agent type's in ``agents``, a relation's edge
    quantities in ``relations``."""
    return "relations" if holder in model.layout.relations else "agents"


def _read(model: BuiltModel, st: Any, path: str) -> Any:
    holder, q = path.split(".")
    return st[_section(model, holder)][holder][q]


def _end(model: BuiltModel, end: str) -> tuple[str, str, Any]:
    """(holder, quantity, function of the state) for one end of a claim."""
    m = _AGG_RE.match(end)
    if m:
        agg, holder, q = m.groups()
        reduce = jnp.sum if agg == "sum" else jnp.mean
        return holder, q, lambda st: reduce(_read(model, st, f"{holder}.{q}"))
    m = _SLOT_RE.match(end)
    if m:
        holder, q, slot = m.groups()
        return holder, q, lambda st: _read(model, st, f"{holder}.{q}")[int(slot)]
    obs = model.ontology.entries.get(end)
    if isinstance(obs, Observation):
        readout = next(r for r in model.observations if r.name == end)
        holder, q = obs.reads[0].split(".")

        def value(st: Any) -> Any:
            # a lag reads the value the roll carries from the step before
            reads = {
                p: st["obs"][p[4:]] if p.startswith("lag.") else _read(model, st, p)
                for p in readout.reads
            }
            return readout.fn(make_view(end, reads, None, None, model.layout))

        return holder, q, value
    raise ValueError(f"claim end {end!r} is not an observation, sum(...), mean(...) or path[slot]")


def check_claims(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    steps: int,
    key: Any,
    sample_every: int = 1,
    inputs: Any = None,
    dates: Sequence[str] | None = None,
    h: float = 1e-6,
    tolerance: float = 1e-10,
) -> list[ClaimResult]:
    """Every claim of the model's ontology, read at sampled states along a trajectory."""
    claims = model.ontology.of_type(Claim)
    if not claims:
        return []
    states = [state]
    for t in range(steps):
        states.append(_replay(model, params, states[-1], statics, t, 1, key, inputs, dates))
    results = []
    for name, c in claims.items():
        c_holder, c_q, cause = _end(model, c.cause)
        _, _, effect = _end(model, c.effect)
        k = 1 if c.lag == "within_step" else 2
        agree_s = agree_e = unknown = unknown_e = n = 0
        for t in range(0, steps - k + 1, sample_every):
            st = states[t]
            direction = jax.grad(
                lambda x, st=st, f=cause, h=c_holder, q=c_q: f(_with(model, st, h, q, x))
            )(_read(model, st, f"{c_holder}.{c_q}"))
            direction = direction / jnp.maximum(jnp.linalg.norm(direction), 1e-300)

            def outcome(
                eps: Any,
                st: Any = st,
                t: int = t,
                d: Any = direction,
                h_: str = c_holder,
                q_: str = c_q,
                k: int = k,
                effect: Any = effect,
            ) -> Any:
                moved = _with(model, st, h_, q_, _read(model, st, f"{h_}.{q_}") + eps * d)
                return effect(_replay(model, params, moved, statics, t, k, key, inputs, dates))

            _, slope = jax.jvp(outcome, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
            with exact():
                fd = (outcome(jnp.asarray(h)) - outcome(jnp.asarray(-h))) / (2 * h)
            want = 1.0 if c.sign == "+" else -1.0
            n += 1
            if abs(float(slope)) <= tolerance:
                unknown += 1
            else:
                agree_s += float(slope) * want > 0
            if abs(float(fd)) <= tolerance:
                unknown_e += 1
            else:
                agree_e += float(fd) * want > 0
        decided, decided_e = n - unknown, n - unknown_e
        results.append(
            ClaimResult(
                name,
                c.sign,
                agree_s / decided if decided else float("nan"),
                agree_e / decided_e if decided_e else float("nan"),
                unknown,
                n,
                decided,
                unknown_e,
            )
        )
    return results


def _replay(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    t: int,
    k: int,
    key: Any,
    inputs: Any,
    dates: Sequence[str] | None,
) -> Any:
    """``k`` steps from ``state`` taken as the state after step ``t``: step ``t + j`` draws
    what step ``t + j`` of ``simulate(..., key)`` draws and reads the trajectory's inputs and
    dates, and the aggregates are recomputed from ``state`` rather than carried in it."""
    end = {name: v for name, v in state.items() if name not in ("agg", "obs")}
    if "obs" in state:  # recomputed from the perturbed state where it can be, kept where lagged
        end = with_observations(
            model, end, statics, given={n: state["obs"][n] for n in model.opening_inputs}
        )
    for j in range(k):
        end, _ = simulate(
            model,
            params,
            end,
            statics,
            1,
            key,
            inputs=_shift(inputs, t + j),
            dates=None if dates is None else dates[t + j :],
            step_offset=t + j,
        )
    return end


def _with(model: BuiltModel, st: Any, holder: str, q: str, value: Any) -> Any:
    section = _section(model, holder)
    new = dict(st)
    new[section] = dict(st[section])
    new[section][holder] = dict(st[section][holder])
    new[section][holder][q] = value
    return new


def _shift(inputs: Any, t: int) -> Any:
    if inputs is None:
        return None
    return {g: {n: v[t:] for n, v in series.items()} for g, series in inputs.items()}


@dataclass(frozen=True)
class IRFClaimResult:
    """Multi-horizon funded impulse-response and forward-mode JVP sign-compatibility result."""

    claim: str
    sign: str
    horizon: int
    jvp_mean: float
    irf_mean: float
    irf_std: float
    sign_compatibility: float
    n_draws: int
    n_regime_matched: int
    n_decided: int
    status: str
    regime_condition: str = ""
    counterpart: str = ""
    note: str = "multi-horizon total funded IRF and forward-mode JVP"


def _counterpart_direction(
    model: BuiltModel, st: Any, cp: CounterpartSpec, cause_dir: Any
) -> tuple[str, str, Any]:
    """Resolve funded counterpart (holder, quantity, mass-matched perturbation direction).

    Matches the total sum of the counterpart perturbation to ``sum(cause_dir)`` whenever both
    sums are non-zero, so a ``ratio=-1.0`` funded shock preserves Tier-0 stock totals even when
    cause and counterpart live on agent types with different capacities.
    """
    if cp.quantity in model.ontology.quantities:
        cp_holder, cp_q = cp.quantity.split(".")
        arr = _read(model, st, cp.quantity)
        cp_weights = jnp.ones_like(arr, dtype=jnp.float64)
    else:
        cp_holder, cp_q, cp_fn = _end(model, cp.quantity)
        cp_weights = jax.grad(
            lambda x, s=st, f=cp_fn, h=cp_holder, q=cp_q: f(_with(model, s, h, q, x))
        )(_read(model, st, f"{cp_holder}.{cp_q}"))

    cause_sum = jnp.sum(cause_dir)
    cp_sum = jnp.sum(cp_weights)
    use_mass_match = (jnp.abs(cause_sum) > 1e-12) & (jnp.abs(cp_sum) > 1e-12)
    safe_cp_sum = jnp.where(use_mass_match, cp_sum, jnp.asarray(1.0, dtype=jnp.float64))
    l2_norm = jnp.maximum(jnp.linalg.norm(cp_weights), 1e-300)
    cp_dir = jnp.where(use_mass_match, cp_weights * (cause_sum / safe_cp_sum), cp_weights / l2_norm)
    return cp_holder, cp_q, cp_dir


def _apply_funded_shock(
    model: BuiltModel,
    st: Any,
    c_holder: str,
    c_q: str,
    c_dir: Any,
    eps: Any,
    cp: CounterpartSpec | None,
    cp_resolved: tuple[str, str, Any] | None,
) -> Any:
    moved = _with(model, st, c_holder, c_q, _read(model, st, f"{c_holder}.{c_q}") + eps * c_dir)
    if cp is not None and cp_resolved is not None:
        cp_h, cp_q, cp_dir = cp_resolved
        moved = _with(
            model,
            moved,
            cp_h,
            cp_q,
            _read(model, moved, f"{cp_h}.{cp_q}") + (float(cp.ratio) * eps) * cp_dir,
        )
    return moved


def check_claims_irf(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    steps: int,
    key: Any,
    *,
    horizons: Sequence[int] = (1, 4),
    param_draws: Sequence[Mapping[str, Any]] | None = None,
    shock_size: float = 1e-3,
    tolerance: float = 1e-10,
    regime_predicates: Mapping[str, Callable[[Any], bool]] | None = None,
    inputs: Any = None,
    dates: Sequence[str] | None = None,
    shock_step: int = 0,
) -> list[IRFClaimResult]:
    """Check ontology claims with FP64 multi-horizon funded IRFs and forward-mode JVP.

    Evaluates each claim across ``param_draws`` and ``horizons`` using sequential
    forward-mode ``jax.jvp`` (avoiding nested ``vmap(jvp)``) paired with finite-amplitude
    funded counterfactual impulse responses under ``exact()``. Raises ValueError
    loudly on any non-finite input or non-finite rollout output. Declared ``RegimeScope``
    conditions fail closed to ``status="untested_regime"`` unless a matching predicate
    is supplied (or ``allow_unmatched=True``).
    """
    if isinstance(shock_size, bool) or not math.isfinite(float(shock_size)) or shock_size <= 0.0:
        raise ValueError(f"shock_size must be finite and > 0, got {shock_size!r}")
    if isinstance(tolerance, bool) or not math.isfinite(float(tolerance)) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    if isinstance(shock_step, bool) or shock_step < 0 or shock_step >= steps:
        raise ValueError(f"shock_step must be in [0, {steps}), got {shock_step!r}")
    clean_horizons: list[int] = []
    for h_raw in horizons:
        if isinstance(h_raw, bool) or not isinstance(h_raw, int) or h_raw < 1:
            raise ValueError(f"horizons entries must be integers >= 1, got {h_raw!r}")
        if shock_step + h_raw > steps:
            raise ValueError(
                f"shock_step ({shock_step}) + horizon ({h_raw}) exceeds steps ({steps})"
            )
        if h_raw not in clean_horizons:
            clean_horizons.append(h_raw)
    if not clean_horizons:
        raise ValueError("horizons must be non-empty")

    claims = model.ontology.of_type(Claim)
    if not claims:
        return []
    draws: list[Mapping[str, Any]] = [params] if param_draws is None else list(param_draws)
    if not draws:
        raise ValueError("param_draws must be non-empty")

    pred_map = {} if regime_predicates is None else dict(regime_predicates)
    max_h = max(clean_horizons)
    eps_val = jnp.asarray(float(shock_size), dtype=jnp.float64)
    zero_val = jnp.asarray(0.0, dtype=jnp.float64)
    one_val = jnp.asarray(1.0, dtype=jnp.float64)

    # Pre-advance baseline state at shock_step for each parameter draw.
    base_states: list[Any] = []
    for draw_p in draws:
        st_t = state
        for t_idx in range(shock_step):
            st_t = _replay(model, draw_p, st_t, statics, t_idx, 1, key, inputs, dates)
        base_states.append(st_t)

    results: list[IRFClaimResult] = []
    for name, claim in claims.items():
        c_holder, c_q, cause_fn = _end(model, claim.cause)
        _, _, effect_fn = _end(model, claim.effect)
        want = 1.0 if claim.sign == "+" else -1.0
        reg_scope = claim.regime_scope
        reg_cond = "" if reg_scope is None else reg_scope.condition
        cp_label = "" if claim.counterpart is None else claim.counterpart.quantity
        claim_horizons = (
            [reg_scope.horizon]
            if reg_scope is not None
            and reg_scope.horizon is not None
            and shock_step + reg_scope.horizon <= steps
            else clean_horizons
        )
        effective_max_h = max(max_h, max(claim_horizons))

        if reg_scope is not None and reg_cond not in pred_map and not reg_scope.allow_unmatched:
            for h_k in claim_horizons:
                results.append(
                    IRFClaimResult(
                        claim=name,
                        sign=claim.sign,
                        horizon=h_k,
                        jvp_mean=float("nan"),
                        irf_mean=float("nan"),
                        irf_std=float("nan"),
                        sign_compatibility=float("nan"),
                        n_draws=len(draws),
                        n_regime_matched=0,
                        n_decided=0,
                        status="untested_regime",
                        regime_condition=reg_cond,
                        counterpart=cp_label,
                    )
                )
            continue

        reg_fn = pred_map.get(reg_cond) if reg_scope is not None else None
        jvp_by_h: dict[int, list[float]] = {h_k: [] for h_k in claim_horizons}
        irf_by_h: dict[int, list[float]] = {h_k: [] for h_k in claim_horizons}
        matched_draws = 0

        for draw_p, st_t in zip(draws, base_states, strict=True):
            if reg_fn is not None and not bool(reg_fn(st_t)):
                continue
            matched_draws += 1
            cause_grad = jax.grad(
                lambda x, s=st_t, f=cause_fn, h=c_holder, q=c_q: f(_with(model, s, h, q, x))
            )(_read(model, st_t, f"{c_holder}.{c_q}"))
            c_dir = cause_grad / jnp.maximum(jnp.linalg.norm(cause_grad), 1e-300)
            cp_resolved = (
                None
                if claim.counterpart is None
                else _counterpart_direction(model, st_t, claim.counterpart, c_dir)
            )

            def rollout_effects(
                eps: Any,
                p_map: Mapping[str, Any] = draw_p,
                s_init: Any = st_t,
                ch_local: str = c_holder,
                cq_local: str = c_q,
                d_c: Any = c_dir,
                cp_spec: CounterpartSpec | None = claim.counterpart,
                cp_res: tuple[str, str, Any] | None = cp_resolved,
                eff: Any = effect_fn,
                horizons_local: Sequence[int] = claim_horizons,
                max_steps_local: int = effective_max_h,
            ) -> tuple[Any, ...]:
                cur = _apply_funded_shock(
                    model, s_init, ch_local, cq_local, d_c, eps, cp_spec, cp_res
                )
                vals: dict[int, Any] = {}
                for step_j in range(1, max_steps_local + 1):
                    cur = _replay(
                        model,
                        p_map,
                        cur,
                        statics,
                        shock_step + step_j - 1,
                        1,
                        key,
                        inputs,
                        dates,
                    )
                    if step_j in horizons_local:
                        vals[step_j] = eff(cur)
                return tuple(vals[h_k] for h_k in horizons_local)

            _, slopes = jax.jvp(rollout_effects, (zero_val,), (one_val,))
            with exact():
                base_effs = rollout_effects(zero_val)
                plus_effs = rollout_effects(eps_val)

            for h_k, sl, b_e, p_e in zip(
                claim_horizons, slopes, base_effs, plus_effs, strict=True
            ):
                sl_f = float(sl)
                irf_f = float(p_e) - float(b_e)
                if not math.isfinite(sl_f):
                    raise ValueError(
                        f"Non-finite JVP slope ({sl_f!r}) for claim {name!r} at horizon {h_k}"
                    )
                if not math.isfinite(irf_f):
                    raise ValueError(
                        f"Non-finite funded IRF ({irf_f!r}) for claim {name!r} at horizon {h_k}"
                    )
                jvp_by_h[h_k].append(sl_f)
                irf_by_h[h_k].append(irf_f)

        for h_k in claim_horizons:
            jvps = jvp_by_h[h_k]
            irfs = irf_by_h[h_k]
            if matched_draws == 0:
                results.append(
                    IRFClaimResult(
                        claim=name,
                        sign=claim.sign,
                        horizon=h_k,
                        jvp_mean=float("nan"),
                        irf_mean=float("nan"),
                        irf_std=float("nan"),
                        sign_compatibility=float("nan"),
                        n_draws=len(draws),
                        n_regime_matched=0,
                        n_decided=0,
                        status="untested_regime",
                        regime_condition=reg_cond,
                        counterpart=cp_label,
                    )
                )
                continue
            jvp_mean = sum(jvps) / len(jvps)
            irf_mean = sum(irfs) / len(irfs)
            irf_var = sum((v - irf_mean) ** 2 for v in irfs) / len(irfs)
            irf_std = math.sqrt(irf_var)
            decided_vals = [v for v in irfs if abs(v) > tolerance]
            n_decided = len(decided_vals)
            if n_decided == 0:
                compat = float("nan")
                status = "unknown"
            else:
                agree = sum(1 for v in decided_vals if v * want > 0.0)
                compat = agree / n_decided
                status = "compatible" if compat >= 0.5 else "incompatible"
            results.append(
                IRFClaimResult(
                    claim=name,
                    sign=claim.sign,
                    horizon=h_k,
                    jvp_mean=jvp_mean,
                    irf_mean=irf_mean,
                    irf_std=irf_std,
                    sign_compatibility=compat,
                    n_draws=len(draws),
                    n_regime_matched=matched_draws,
                    n_decided=n_decided,
                    status=status,
                    regime_condition=reg_cond,
                    counterpart=cp_label,
                )
            )
    return results


__all__ = ["ClaimResult", "IRFClaimResult", "check_claims", "check_claims_irf"]
