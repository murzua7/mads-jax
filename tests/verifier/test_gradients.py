"""Layer 3 gradient-fidelity tests: Class 1, Class 2, Class 3, and mathematical counterexamples."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mads_jax._precision import enable_float64
from mads_jax.verifier.gradients import verify_gradients
from mads_jax.verifier.types import VerifierConfig

enable_float64()


def _smooth_obj(p: dict[str, jax.Array]) -> jax.Array:
    signal = jnp.asarray([0.2, 0.5, 0.8], dtype=jnp.float64)
    gate = jax.nn.sigmoid((signal - p["thresh"]) / jnp.asarray(0.05, dtype=jnp.float64))
    return jnp.sum(p["rate"] * gate * signal)


def _sharp_obj(p: dict[str, jax.Array]) -> jax.Array:
    signal = jnp.asarray([0.2, 0.5, 0.8], dtype=jnp.float64)
    gate = jnp.where(signal >= p["thresh"], 1.0, 0.0)
    return jnp.sum(p["rate"] * gate * signal)


def test_smooth_surrogate_passes_layer3_with_restoration_and_channels() -> None:
    params = {"rate": 0.4, "thresh": 0.49}
    bounds = {"rate": (0.05, 0.90), "thresh": (0.10, 0.80)}
    res, report = verify_gradients(
        _smooth_obj,
        params,
        bounds,
        VerifierConfig(),
        param_channels={"rate": "continuous", "thresh": "smooth_switch"},
        sharp_objective_fn=_sharp_obj,
        discarded_branch_params=({"rate": 0.0, "thresh": 1.0},),
    )
    assert res.passed, res.errors
    assert report.cosine_similarity >= 0.999999
    assert report.sign_flips == 0
    assert report.dead_threshold_coordinates == ()
    assert report.exact_rule_restoration is not None
    assert "continuous" in report.channel_metrics
    assert "smooth_switch" in report.channel_metrics


def test_two_scale_gate_catches_dead_hard_step_threshold_blind_to_local_fd() -> None:
    params = {"rate": 0.4, "thresh": 0.49}
    bounds = {"rate": (0.05, 0.90), "thresh": (0.10, 0.80)}

    naive_res, naive_rep = verify_gradients(
        _sharp_obj, params, bounds, VerifierConfig(check_macro_fd=False)
    )
    assert naive_res.passed
    assert naive_rep.cosine_similarity >= 0.999999

    two_res, two_rep = verify_gradients(
        _sharp_obj, params, bounds, VerifierConfig(check_macro_fd=True)
    )
    assert not two_res.passed
    assert "thresh" in two_rep.dead_threshold_coordinates


def test_symmetric_double_crossing_dead_threshold_is_caught() -> None:
    # Central macro FD cancels (1 - 1) / 0.04 == 0, but one-sided macro variation catches it.
    def sym_step(p: dict[str, jax.Array]) -> jax.Array:
        t = p["thresh"]
        s1 = jnp.where(t <= 0.49, 1.0, 0.0)
        s2 = jnp.where(t <= 0.51, 1.0, 0.0)
        return (s1 + s2 - 1.0) ** 2

    res, rep = verify_gradients(
        sym_step, {"thresh": 0.50}, {"thresh": (0.0, 1.0)}, VerifierConfig()
    )
    assert not res.passed
    assert "thresh" in rep.dead_threshold_coordinates


def test_smooth_polynomial_stationary_minimum_is_not_falsely_rejected() -> None:
    # Smooth C^inf polynomial at exact local min x=0 has AD=0 and cubic macro FD=0.04,
    # but half-scale ratio d_half/d_full = 0.333 cleanly distinguishes it from a hard step.
    def poly(p: dict[str, jax.Array]) -> jax.Array:
        x = p["x"]
        return x * x + 100.0 * (x**3)

    res, rep = verify_gradients(poly, {"x": 0.0}, {"x": (-1.0, 1.0)}, VerifierConfig())
    assert res.passed, res.errors
    assert rep.dead_threshold_coordinates == ()


def test_clamped_fd_never_exits_bounds_and_respects_positive_domain() -> None:
    # Strictly positive domain [1.0, 2.0]: log(x) would NaN if FD stepped below 1.0 or probed 0.0.
    def strictly_pos(p: dict[str, jax.Array]) -> jax.Array:
        x = p["x"]
        return jnp.where(x >= 1.0, jnp.log(jnp.maximum(x, 1.0)), jnp.nan)

    res, rep = verify_gradients(strictly_pos, {"x": 1.005}, {"x": (1.0, 2.0)}, VerifierConfig())
    assert res.passed, res.errors
    assert rep.boundary_grad_finite
    assert rep.zero_grad_finite


def test_wrong_sign_class3_ste_cannot_bypass_layer3() -> None:
    # Coordinate t2 has a hard step at 0.11 (true macro slope -25) but a buggy STE returns +1.0,
    # while large coordinate t1=1000*t1 previously masked t2 via cross-coordinate floors.
    @jax.custom_vjp
    def buggy_ste_step(t: jax.Array) -> jax.Array:
        return jnp.where(t <= 0.11, 1.0, 0.0)

    def _fwd(t: jax.Array) -> tuple[jax.Array, None]:
        return jnp.where(t <= 0.11, 1.0, 0.0), None

    def _bwd(_res: None, g: jax.Array) -> tuple[jax.Array]:
        return (1.0 * g,)

    buggy_ste_step.defvjp(_fwd, _bwd)

    def obj(p: dict[str, jax.Array]) -> jax.Array:
        return 1000.0 * p["t1"] + buggy_ste_step(p["t2"])

    res, _ = verify_gradients(
        obj,
        {"t1": 0.5, "t2": 0.10},
        {"t1": (0.0, 1.0), "t2": (0.0, 1.0)},
        VerifierConfig(),
    )
    assert not res.passed


def test_layer3_rejects_sign_flip_and_unsafe_zero_sqrt_and_nan() -> None:
    @jax.custom_vjp
    def flipped(x: jax.Array) -> jax.Array:
        return x * x

    def fwd(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return x * x, x

    def bwd(res: jax.Array, g: jax.Array) -> tuple[jax.Array]:
        return (-2.0 * res * g,)

    flipped.defvjp(fwd, bwd)

    params = {"rate": 0.4}
    bounds = {"rate": (0.0, 0.9)}
    flip_res, flip_rep = verify_gradients(
        lambda p: flipped(p["rate"]), params, bounds, VerifierConfig()
    )
    assert not flip_res.passed
    assert flip_rep.sign_flips == 1

    # Unsafe single-jnp.where sqrt yields NaN reverse-mode gradient at exact zero
    def unsafe_sqrt(p: dict[str, jax.Array]) -> jax.Array:
        x = p["rate"]
        return jnp.where(x > 0.0, jnp.sqrt(x), 0.0)

    zero_res, zero_rep = verify_gradients(unsafe_sqrt, params, bounds, VerifierConfig())
    assert not zero_res.passed
    assert not zero_rep.zero_grad_finite

    # Non-finite parameter input fails closed immediately
    nan_res, _ = verify_gradients(
        _smooth_obj, {"rate": float("nan"), "thresh": 0.5}, bounds, VerifierConfig()
    )
    assert not nan_res.passed


def test_multistep_hard_step_staircase_caught_fail_closed() -> None:
    """Multi-step hard-step staircase crossing at both < h/2 and [h/2, h] is still rejected."""

    def _staircase_obj(p: dict[str, jax.Array]) -> jax.Array:
        t = p["thresh"]
        # Two steps: one inside (0, h/2) at +0.005 and a larger one in [h/2, h] at +0.015.
        # At h=0.02, r_half = d_half / d_full = 0.40 (mimics smooth quadratic at h/2 alone),
        # while at h/10 = 0.002 < 0.005, d_tenth = 0.0 identically -> caught fail-closed!
        s1 = jnp.where(t >= 0.505, 0.2, 0.0)
        s2 = jnp.where(t >= 0.515, 0.8, 0.0)
        return (p["rate"] - 0.3) ** 2 + s1 + s2

    bounds = {"rate": (0.0, 2.0), "thresh": (0.0, 1.0)}
    res, rep = verify_gradients(
        _staircase_obj, {"rate": 0.6, "thresh": 0.5}, bounds, VerifierConfig()
    )
    assert not res.passed
    assert "thresh" in rep.dead_threshold_coordinates


def test_narrow_box_smooth_minimum_not_falsely_rejected() -> None:
    """Smooth C^2 stationary point on a narrow box (width 0.10) must pass Layer 3."""

    def _narrow_quad(p: dict[str, jax.Array]) -> jax.Array:
        return p["x"] ** 2 + (p["y"] - 0.02) ** 2

    bounds = {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}
    res, rep = verify_gradients(_narrow_quad, {"x": 0.0, "y": 0.0}, bounds, VerifierConfig())
    assert res.passed, res.errors
    assert rep.dead_threshold_coordinates == ()


def test_cross_coordinate_large_scale_cannot_mask_wrong_sign_gradient() -> None:
    """A 1e5 gradient on t1 must never mask a flipped-sign gradient on t2."""

    @jax.custom_vjp
    def _flipped_linear(x: jax.Array) -> jax.Array:
        return x

    def _fl_fwd(x: jax.Array) -> tuple[jax.Array, None]:
        return x, None

    def _fl_bwd(_: None, g: jax.Array) -> tuple[jax.Array]:
        return (-g,)

    _flipped_linear.defvjp(_fl_fwd, _fl_bwd)

    def _masked_obj(p: dict[str, jax.Array]) -> jax.Array:
        return 1e5 * p["t1"] + _flipped_linear(p["t2"])

    bounds = {"t1": (0.0, 1.0), "t2": (0.0, 1.0)}
    res, rep = verify_gradients(_masked_obj, {"t1": 0.5, "t2": 0.5}, bounds, VerifierConfig())
    assert not res.passed
    assert rep.sign_flips >= 1


def test_wrong_sign_surrogate_not_shadowed_by_smooth_stationary_branch() -> None:
    """Theorem 1 Part 3 wrong-sign STE check must run even when |AD| <= rho_dead * D_full."""

    @jax.custom_vjp
    def _ste_stationary(t: jax.Array) -> jax.Array:
        return 1e5 + 100.0 * t**2 + 1e4 * t**3

    def _fwd(t: jax.Array) -> tuple[jax.Array, None]:
        return 1e5 + 100.0 * t**2 + 1e4 * t**3, None

    def _bwd(_: None, g: jax.Array) -> tuple[jax.Array]:
        return (-2e-6 * g,)

    _ste_stationary.defvjp(_fwd, _bwd)

    res, _ = verify_gradients(
        lambda p: _ste_stationary(p["t"]),
        {"t": 0.0},
        {"t": (-1.0, 1.0)},
        VerifierConfig(),
    )
    assert not res.passed
    assert any("wrong-sign surrogate" in e for e in res.errors)
