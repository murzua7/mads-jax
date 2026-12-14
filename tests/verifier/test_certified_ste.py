"""Unit and planted-fault tests for Certified Smooth-to-STE Layer 3 verification."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._precision import enable_float64
from mads_jax.smooth import exact, step
from mads_jax.verifier import VerifierConfig, verify_certified_ste

enable_float64()


def test_certified_ste_passes_genuine_and_rejects_wrong_sign_ste() -> None:
    """Certified STE verifier accepts genuine aligned STE and rejects wrong-sign STE."""
    p_dim = 32
    rng = np.random.default_rng(2)
    target = jnp.asarray(rng.normal(0.0, 0.4, size=(p_dim,)), dtype=jnp.float64)
    thresh = jnp.full((p_dim,), 0.1, dtype=jnp.float64)

    def smooth_obj(th: jax.Array) -> jax.Array:
        gate = jax.nn.sigmoid((th - thresh) / 0.08)
        return jnp.mean((0.5 * th + 0.3 * gate - target) ** 2)

    def sharp_obj(th: jax.Array) -> jax.Array:
        gate = (th >= thresh).astype(jnp.float64)
        return jnp.mean((0.5 * th + 0.3 * gate - target) ** 2)

    def genuine_ste_obj(th: jax.Array) -> jax.Array:
        hard = (th >= thresh).astype(jnp.float64)
        soft = jax.nn.sigmoid((th - thresh) / 0.08)
        gate = soft + jax.lax.stop_gradient(hard - soft)
        return jnp.mean((0.5 * th + 0.3 * gate - target) ** 2)

    theta0 = np.full((p_dim,), 0.45, dtype=np.float64)
    res_ok, rep_ok = verify_certified_ste(
        smooth_obj, genuine_ste_obj, sharp_obj, theta0, (-2.0, 2.0), VerifierConfig(), n_probes=16
    )
    assert res_ok.passed, res_ok.errors
    assert rep_ok.smooth_layer3_passed
    assert rep_ok.forward_sharp_parity_diff <= 1e-12
    assert rep_ok.macro_cosine_with_sharp > 0.5
    assert rep_ok.sharp_descent_verified

    # Planted wrong-sign STE (exact sharp forward, negated smooth backward)
    @jax.custom_vjp
    def bad_ste_obj(th: jax.Array) -> jax.Array:
        return sharp_obj(th)

    def _b_fwd(th: jax.Array) -> tuple[jax.Array, jax.Array]:
        return sharp_obj(th), th

    def _b_bwd(th: jax.Array, g: jax.Array) -> tuple[jax.Array]:
        return (-g * jax.grad(smooth_obj)(th),)

    bad_ste_obj.defvjp(_b_fwd, _b_bwd)
    res_bad, rep_bad = verify_certified_ste(
        smooth_obj, bad_ste_obj, sharp_obj, theta0, (-2.0, 2.0), VerifierConfig(), n_probes=16
    )
    assert not res_bad.passed
    assert rep_bad.macro_cosine_with_sharp < 0.0


def test_certified_ste_integrates_with_mads_smooth_exact_and_pytrees() -> None:
    """mads_jax.smooth.exact() acts as a genuine STE certified cleanly on dict pytrees."""
    signals = jnp.asarray([0.1, 0.4, 0.7, 0.9], dtype=jnp.float64)
    targets = jnp.asarray([0.05, 0.25, 0.65, 0.85], dtype=jnp.float64)

    def _smooth(p: dict[str, jax.Array]) -> jax.Array:
        g = step("ste_test_gate", signals, p["thresh"], jnp.asarray(0.08, dtype=jnp.float64))
        return jnp.mean((p["rate"] * g - targets) ** 2)

    def _ste(p: dict[str, jax.Array]) -> jax.Array:
        with exact(True):
            g = step("ste_test_gate", signals, p["thresh"], jnp.asarray(0.08, dtype=jnp.float64))
        return jnp.mean((p["rate"] * g - targets) ** 2)

    def _sharp(p: dict[str, jax.Array]) -> jax.Array:
        g = jnp.where(signals >= p["thresh"], 1.0, 0.0)
        return jnp.mean((p["rate"] * g - targets) ** 2)

    params = {"rate": 0.4, "thresh": 0.35}
    bounds = {"rate": (0.05, 1.5), "thresh": (0.05, 0.95)}
    res, rep = verify_certified_ste(
        _smooth, _ste, _sharp, params, bounds, VerifierConfig(), n_probes=16, seed=0
    )
    assert res.passed, res.errors
    assert rep.param_dim == 2
    assert rep.forward_sharp_parity_diff <= 1e-12
    assert rep.sharp_descent_verified


def test_certified_ste_rejects_forward_mismatch_and_nan() -> None:
    """Certified STE refuses forward mismatch against L_0 and non-finite inputs fail-closed."""
    theta0 = np.full((8,), 0.4, dtype=np.float64)
    smooth = lambda th: jnp.mean((th - 0.1) ** 2)  # noqa: E731
    ste_biased = lambda th: jnp.mean((th - 0.1) ** 2) + 1e-4  # noqa: E731

    res_bias, rep_bias = verify_certified_ste(
        smooth, ste_biased, smooth, theta0, (-1.0, 1.0), VerifierConfig(), n_probes=8
    )
    assert not res_bias.passed
    assert rep_bias.forward_sharp_parity_diff > 1e-12

    bad = theta0.copy()
    bad[0] = float("nan")
    res_nan, _ = verify_certified_ste(
        smooth, smooth, smooth, bad, (-1.0, 1.0), VerifierConfig(), n_probes=8
    )
    assert not res_nan.passed
