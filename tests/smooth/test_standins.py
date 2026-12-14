"""Every stand-in: convergence to the exact form, bias at the kink, which side it stays on,
exact mode, its name in the jaxpr, and its gradient against finite differences."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import mads_jax.smooth as S

jax.config.update("jax_enable_x64", True)

B = 0.3  # the second input of two-input stand-ins
C = 0.2  # the threshold of steps
LO, HI = -1.0, 1.0


@dataclass(frozen=True)
class Recipe:
    """How to call a one-input view of a stand-in, its exact form, and its kink."""

    call: Callable[[jax.Array, float], jax.Array]
    exact: Callable[[np.ndarray], np.ndarray]
    kink: float
    smooth_at: Callable[[np.ndarray], np.ndarray] = lambda x: np.ones_like(x, dtype=bool)


def _away(kinks: list[float], gap: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: np.all([np.abs(x - k) >= gap for k in kinks], axis=0)


FD_TAU = 0.3  # the temperature of the finite-difference test


def _band_safe(k: float) -> Callable[[np.ndarray], np.ndarray]:
    """Points away from the edges k - tau and k + tau of a band stand-in, where its second
    derivative jumps (or, for the ramp, its first) and a central difference straddling the
    edge is off by about h / tau."""
    return lambda x: np.abs(np.abs(x - k) - FD_TAU) > 1e-3


R: dict[str, Recipe] = {
    "relu": Recipe(lambda x, t: S.relu("t_relu", x, t), lambda x: np.maximum(x, 0), 0.0),
    "relu_square": Recipe(
        lambda x, t: S.relu_square("t_rsq", x, t), lambda x: np.maximum(x, 0), 0.0
    ),
    "relu_quadratic": Recipe(
        lambda x, t: S.relu_quadratic("t_rq", x, t),
        lambda x: np.maximum(x, 0),
        0.0,
        _band_safe(0.0),
    ),
    "relu_swish": Recipe(lambda x, t: S.relu_swish("t_rsw", x, t), lambda x: np.maximum(x, 0), 0.0),
    "clip": Recipe(lambda x, t: S.clip("t_clip", x, LO, HI, t), lambda x: np.clip(x, LO, HI), LO),
    "piecewise_linear": Recipe(
        lambda x, t: S.piecewise_linear("t_pw", x, jnp.array([0.0]), jnp.array([0.5, 2.0]), t),
        lambda x: 0.5 * x + 1.5 * np.maximum(x, 0),
        0.0,
    ),
    "smin": Recipe(lambda x, t: S.smin("t_smin", x, B, t), lambda x: np.minimum(x, B), B),
    "smax": Recipe(lambda x, t: S.smax("t_smax", x, B, t), lambda x: np.maximum(x, B), B),
    "smin_poly": Recipe(
        lambda x, t: S.smin_poly("t_smp", x, B, t), lambda x: np.minimum(x, B), B, _band_safe(B)
    ),
    "smax_poly": Recipe(
        lambda x, t: S.smax_poly("t_sxp", x, B, t), lambda x: np.maximum(x, B), B, _band_safe(B)
    ),
    "step": Recipe(lambda x, t: S.step("t_st", x, C, t), lambda x: (x >= C) * 1.0, C),
    "step_probit": Recipe(
        lambda x, t: S.step_probit("t_spr", x, C, t), lambda x: (x >= C) * 1.0, C
    ),
    "step_arctan": Recipe(
        lambda x, t: S.step_arctan("t_sat", x, C, t), lambda x: (x >= C) * 1.0, C
    ),
    "step_algebraic": Recipe(
        lambda x, t: S.step_algebraic("t_sal", x, C, t), lambda x: (x >= C) * 1.0, C
    ),
    "step_cubic": Recipe(
        lambda x, t: S.step_cubic("t_scu", x, C, t), lambda x: (x >= C) * 1.0, C, _band_safe(C)
    ),
    "step_ramp": Recipe(
        lambda x, t: S.step_ramp("t_sra", x, C, t), lambda x: (x >= C) * 1.0, C, _band_safe(C)
    ),
    "abs_smooth": Recipe(lambda x, t: S.abs_smooth("t_abs", x, t), np.abs, 0.0),
    "abs_logcosh": Recipe(lambda x, t: S.abs_logcosh("t_alc", x, t), np.abs, 0.0),
    "sign": Recipe(lambda x, t: S.sign("t_sign", x, t), np.sign, 0.0),
    "round": Recipe(lambda x, t: S.round_("t_round", x, t), lambda x: np.floor(x + 0.5), 0.5),
}
DEDICATED = {"smin_power", "smin_n", "smax_n", "choice_logit", "choice_sparse", "choice_gumbel",
             "choice_segment",
             "rank", "sort", "ration"}  # fmt: skip

GRID = np.linspace(-2.0, 2.0, 401)


def test_every_catalogued_stand_in_is_tested() -> None:
    assert set(S.CATALOGUE) == set(R) | DEDICATED


@pytest.mark.parametrize("name", sorted(R))
def test_converges_to_exact_away_from_the_kink(name: str) -> None:
    r = R[name]
    kinks = [r.kink, HI] if name == "clip" else [r.kink]
    if name == "round":
        kinks = [k + 0.5 for k in range(-3, 3)]
    x = GRID[_away(kinks)(GRID)]
    errs = [
        float(np.max(np.abs(np.asarray(r.call(jnp.asarray(x), t)) - r.exact(x))))
        for t in (0.1, 0.01, 0.001)
    ]
    assert errs[0] >= errs[1] >= errs[2], errs
    assert errs[2] < 1e-2, errs


@pytest.mark.parametrize("name", sorted(n for n in R if S.CATALOGUE[n].bias is not None))
def test_bias_at_kink_matches_the_catalogue(name: str) -> None:
    r, tau = R[name], 0.05
    got = float(r.call(jnp.asarray(r.kink), tau)) - float(r.exact(np.asarray(r.kink)))
    assert got == pytest.approx(S.bias_at_kink(name, tau), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", sorted(R))
def test_stays_on_its_declared_side(name: str) -> None:
    r, side = R[name], S.CATALOGUE[name].side
    soft = np.asarray(r.call(jnp.asarray(GRID), 0.3))
    hard = r.exact(GRID)
    eps = 1e-12
    if side == "above":
        assert np.all(soft >= hard - eps)
    elif side == "below":
        assert np.all(soft <= hard + eps)
    elif side == "inside":
        lo, hi = {"clip": (LO, HI), "sign": (-1.0, 1.0)}.get(name, (0.0, 1.0))
        assert np.all((soft >= lo - eps) & (soft <= hi + eps))


@pytest.mark.parametrize("name", sorted(n for n in R if S.CATALOGUE[n].compact))
def test_band_stand_ins_are_exact_outside_the_band(name: str) -> None:
    r, tau = R[name], 0.1
    x = GRID[np.abs(GRID - r.kink) > tau + 1e-9]
    np.testing.assert_array_equal(np.asarray(r.call(jnp.asarray(x), tau)), r.exact(x))


@pytest.mark.parametrize("name", sorted(R))
def test_exact_mode_forward_is_exact_and_gradient_is_smooth(name: str) -> None:
    r, tau = R[name], 0.3
    x = jnp.asarray(GRID)
    smooth_grad = jax.vmap(jax.grad(lambda v: r.call(v, tau)))(x)
    with S.exact():
        forward = np.asarray(jax.jit(lambda v: r.call(v, tau))(x))
        exact_grad = jax.vmap(jax.grad(lambda v: r.call(v, tau)))(x)
    np.testing.assert_array_equal(forward, r.exact(GRID))
    np.testing.assert_array_equal(np.asarray(exact_grad), np.asarray(smooth_grad))


@pytest.mark.parametrize("name", sorted(R))
def test_named_in_the_jaxpr(name: str) -> None:
    text = str(jax.make_jaxpr(lambda v: R[name].call(v, 0.3))(jnp.ones(3)))
    assert f"mads_smooth_{name}__" in text


@settings(max_examples=40, deadline=None)
@given(x=st.floats(-1.9, 1.9), name=st.sampled_from(sorted(R)))
def test_gradient_matches_finite_differences(x: float, name: str) -> None:
    r, tau, h = R[name], FD_TAU, 1e-6
    if not r.smooth_at(np.asarray(x)):
        return
    g = float(jax.grad(lambda v: r.call(v, tau))(x))
    fd = (float(r.call(jnp.asarray(x + h), tau)) - float(r.call(jnp.asarray(x - h), tau))) / (2 * h)
    assert g == pytest.approx(fd, rel=1e-5, abs=1e-6)


# ----------------------------------------------------------------------------- dedicated
def test_smin_power_is_homogeneous_feasible_and_sharpens_with_p() -> None:
    a, b = jnp.array([1.0, 2.0, 5.0]), jnp.array([3.0, 2.0, 0.5])
    for p in (2.0, 10.0, 50.0):
        v = np.asarray(S.smin_power("t_pow", a, b, p))
        assert np.all(v <= np.minimum(a, b) + 1e-12)
        np.testing.assert_allclose(
            np.asarray(S.smin_power("t_pow", 2 * a, 2 * b, p)), 2 * v, rtol=1e-12
        )
    tie = float(S.smin_power("t_pow", 2.0, 2.0, 10.0))
    assert tie == pytest.approx(2.0 * 2 ** (-1 / 10), rel=1e-12)
    errs = [
        float(np.max(np.minimum(a, b) - np.asarray(S.smin_power("t_pow", a, b, p))))
        for p in (5, 50, 500)
    ]
    assert errs[0] > errs[1] > errs[2]


@pytest.mark.parametrize("n", [2, 5, 50])
def test_n_way_bias_with_equal_values(n: int) -> None:
    x, tau = jnp.full((n,), 0.7), 0.05
    assert float(S.smax_n("t_mxn", x, tau)) - 0.7 == pytest.approx(S.n_way_bias(n, tau), rel=1e-9)
    assert float(S.smin_n("t_mnn", x, tau)) - 0.7 == pytest.approx(-S.n_way_bias(n, tau), rel=1e-9)


def test_n_way_axis_and_sides() -> None:
    x = jax.random.normal(jax.random.key(1), (4, 6))
    assert np.all(
        np.asarray(S.smin_n("t_mnn", x, 0.1, axis=0)) <= np.asarray(x.min(axis=0)) + 1e-12
    )
    assert np.all(
        np.asarray(S.smax_n("t_mxn", x, 0.1, axis=1)) >= np.asarray(x.max(axis=1)) - 1e-12
    )


CHOICES = {
    "choice_logit": lambda u, t, axis=-1: S.choice_logit("t_logit", u, t, axis=axis),
    "choice_sparse": lambda u, t, axis=-1: S.choice_sparse("t_sparse", u, t, axis=axis),
    "choice_gumbel": lambda u, t, axis=-1: S.choice_gumbel(
        "t_gum", u, t, jax.random.key(3), axis=axis
    ),
}


@pytest.mark.parametrize("name", sorted(CHOICES))
@pytest.mark.parametrize("axis", [-1, 0])
def test_choices_are_shares_on_the_simplex(name: str, axis: int) -> None:
    u = jax.random.normal(jax.random.key(2), (5, 7))
    p = np.asarray(CHOICES[name](u, 0.5, axis))
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=axis), 1.0, rtol=1e-12)


@pytest.mark.parametrize("name", ["choice_logit", "choice_sparse"])
def test_choices_approach_the_argmax_and_exact_mode_is_one_hot(name: str) -> None:
    u = jnp.array([0.1, 0.9, 0.4])
    np.testing.assert_allclose(np.asarray(CHOICES[name](u, 1e-3)), [0.0, 1.0, 0.0], atol=1e-12)
    with S.exact():
        np.testing.assert_array_equal(np.asarray(CHOICES[name](u, 0.5)), [0.0, 1.0, 0.0])


def test_sparse_choice_gives_exact_zeros_and_logit_does_not() -> None:
    u = jnp.array([3.0, 1.0, 2.9])
    sparse = np.asarray(S.choice_sparse("t_sparse", u, 1.0))
    np.testing.assert_allclose(sparse, [0.55, 0.0, 0.45], rtol=1e-12)
    assert np.all(np.asarray(S.choice_logit("t_logit", u, 1.0)) > 0)


def test_gumbel_draws_follow_the_logit_probabilities() -> None:
    logits = jnp.array([0.0, 1.0, 2.0])
    keys = jax.random.split(jax.random.key(7), 4000)
    draws = jax.vmap(lambda k: S.choice_gumbel("t_gum", logits, 0.05, k))(keys)
    freq = np.asarray(jnp.mean(jax.nn.one_hot(jnp.argmax(draws, -1), 3), axis=0))
    np.testing.assert_allclose(freq, np.asarray(jax.nn.softmax(logits)), atol=0.03)


def test_rank_matches_exact_ranks_with_ties() -> None:
    x = jnp.array([3.0, 1.0, 2.0, 2.0])
    np.testing.assert_allclose(
        np.asarray(S.rank("t_rank", x, 1e-4)), [3.0, 0.0, 1.5, 1.5], atol=1e-9
    )
    with S.exact():
        np.testing.assert_array_equal(np.asarray(S.rank("t_rank", x, 0.5)), [3.0, 0.0, 1.5, 1.5])


def test_rank_is_permutation_equivariant() -> None:
    x = jax.random.normal(jax.random.key(4), (9,))
    perm = jax.random.permutation(jax.random.key(5), 9)
    np.testing.assert_allclose(
        np.asarray(S.rank("t_rank", x, 0.2))[perm],
        np.asarray(S.rank("t_rank", x[perm], 0.2)),
        rtol=1e-12,
    )


def test_sort_approaches_descending_sort_and_stays_in_range() -> None:
    s = jax.random.normal(jax.random.key(6), (3, 8))
    exact_sorted = -np.sort(-np.asarray(s), axis=-1)
    np.testing.assert_allclose(np.asarray(S.sort("t_sort", s, 1e-4)), exact_sorted, atol=1e-8)
    soft = np.asarray(S.sort("t_sort", s, 1.0))
    assert np.all(soft <= np.asarray(s).max(-1, keepdims=True) + 1e-12)
    assert np.all(soft >= np.asarray(s).min(-1, keepdims=True) - 1e-12)


@settings(max_examples=50, deadline=None)
@given(
    demand=st.lists(st.floats(0.0, 10.0), min_size=1, max_size=6),
    supply=st.floats(0.0, 30.0),
    tau=st.floats(1e-3, 1.0),
)
# Found by Hypothesis on 2026-11-08: supply over the smallest normal double overflows to inf,
# and the fill rate's log form then took inf - inf, a NaN delivery.
@example(demand=[2.2250738585072014e-308], supply=4.0, tau=1.0)
def test_rationing_never_overdelivers(demand: list[float], supply: float, tau: float) -> None:
    d = jnp.asarray(demand)
    got = np.asarray(S.ration("t_ration", d, supply, tau))
    assert np.all(got >= 0.0)
    assert np.all(got <= np.asarray(d) + 1e-12)
    assert got.sum() <= supply + 1e-9


def test_rationing_converges_and_handles_zero_demand() -> None:
    d = jnp.array([2.0, 2.0, 4.0])
    np.testing.assert_allclose(
        np.asarray(S.ration("t_ration", d, 4.0, 1e-4)), [1.0, 1.0, 2.0], atol=1e-3
    )
    np.testing.assert_array_equal(np.asarray(S.ration("t_ration", jnp.zeros(3), 1.0, 0.1)), 0.0)


def test_piecewise_linear_tax_schedule() -> None:
    knots, rates = jnp.array([10.0, 30.0]), jnp.array([0.0, 0.2, 0.4])
    income = jnp.array([0.0, 10.0, 20.0, 40.0])
    with S.exact():
        tax = np.asarray(S.piecewise_linear("t_tax", income, knots, rates, 0.01))
    np.testing.assert_allclose(tax, [0.0, 0.0, 2.0, 8.0], atol=1e-12)
    with pytest.raises(ValueError, match="need 3 slopes"):
        S.piecewise_linear("t_tax", income, knots, jnp.array([0.1, 0.2]), 0.01)


def test_cut_stops_the_gradient_and_is_named() -> None:
    assert float(jax.grad(lambda v: S.cut("lag", v, "treated as given") * v)(3.0)) == 3.0
    assert "mads_cut__lag" in str(jax.make_jaxpr(lambda v: S.cut("lag", v, "given"))(1.0))
    with pytest.raises(ValueError, match="needs a reason"):
        S.cut("lag", 1.0, "  ")


def test_bad_site_and_temperature_refused() -> None:
    with pytest.raises(ValueError, match="site name"):
        S.relu("Rent Floor", 1.0, 0.1)
    with pytest.raises(ValueError, match="must be a positive number"):
        S.step("s", 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="depends on its inputs"):
        S.bias_at_kink("smin_power", 0.1)


def test_exact_mode_is_fixed_when_a_program_is_traced() -> None:
    """As documented: an enclosing jit compiled in smooth mode stays smooth inside exact()."""
    f = jax.jit(lambda v: S.relu("t_trace", v, 0.5))
    smooth = float(f(0.0))
    with S.exact():
        assert float(f(0.0)) == smooth  # the compiled smooth program is reused
        assert (
            float(jax.jit(lambda v: S.relu("t_trace", v, 0.5))(0.0)) == 0.0
        )  # a fresh trace is exact


def test_segment_choice_is_a_logit_within_each_group() -> None:
    scores = jnp.array([1.0, 2.0, 0.5, 3.0, 3.0, -1.0])
    groups = jnp.array([0, 0, 1, 1, 1, 2], dtype=jnp.int32)
    mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    p = np.asarray(S.choice_segment("t_seg", scores, groups, mask, 0.5, 4))
    np.testing.assert_allclose(
        p[:2], np.asarray(jax.nn.softmax(jnp.array([1.0, 2.0]) / 0.5)), rtol=1e-12
    )
    np.testing.assert_allclose(
        p[2:4], np.asarray(jax.nn.softmax(jnp.array([0.5, 3.0]) / 0.5)), rtol=1e-12
    )
    assert p[4] == 0.0 and p[5] == 0.0  # inactive members, and a group with no active member
    with S.exact():
        np.testing.assert_array_equal(
            np.asarray(S.choice_segment("t_seg", scores, groups, mask, 0.5, 4)), [0, 1, 0, 1, 0, 0]
        )
    g = jax.grad(lambda s: S.choice_segment("t_seg", s, groups, mask, 0.5, 4)[1])(scores)
    assert np.all(np.isfinite(np.asarray(g)))
