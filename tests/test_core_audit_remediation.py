"""Regression tests for the 8 core audit findings in mads-jax."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.custom_batching import custom_vmap

import mads_jax
from mads_jax.audit.claims import check_claims_irf
from mads_jax.inference.constraint_repair import (
    PALWeights,
    check_nesterov_batch_guard,
    paired_prox_cov_update,
    pal_update_weights,
    project_spd_box,
)
from mads_jax.model import Model
from mads_jax.ontology import CounterpartSpec, Ontology
from mads_jax.smooth.minmax import smax_poly, smin_poly
from mads_jax.verifier.certified_ste import verify_certified_ste
from mads_jax.verifier.directional import verify_gradients_directional
from mads_jax.verifier.look_ledger import LookLedgerError, score_predictions
from mads_jax.verifier.types import VerifierConfig

mads_jax.enable_float64()


def test_nesterov_batch_guard_enforces_fd_threshold() -> None:
    """MJ-01: estimator='fd' must enforce batch_size >= dim + 1 in strict and non-strict modes."""
    with pytest.raises(ValueError, match="finite-difference"):
        check_nesterov_batch_guard(
            dim=100, batch_size=1, estimator="fd", accelerated=True, strict=True
        )
    rep_fail = check_nesterov_batch_guard(
        dim=100, batch_size=100, estimator="fd", accelerated=True, strict=False
    )
    assert rep_fail.allowed is False
    assert rep_fail.min_required_batch == 101

    rep_ok = check_nesterov_batch_guard(
        dim=100, batch_size=101, estimator="fd", accelerated=True, strict=True
    )
    assert rep_ok.allowed is True


def test_paired_prox_cov_update_reverse_grad_finite_at_large_and_zero_inputs() -> None:
    """MJ-02: double-where keeps jax.grad finite at large y_diag, 0, and jit/vmap."""
    for y_diag_val in (-1e9, 0.0, 1.0, 1e9):
        y_mat = jnp.array([[y_diag_val, 0.0], [0.25, y_diag_val]], dtype=jnp.float64)
        primal = jax.jit(lambda y: paired_prox_cov_update(y, eta=0.5, alpha=1e-20, max_iters=10))(
            y_mat
        )
        grad_fn = jax.grad(
            lambda y: jnp.sum(paired_prox_cov_update(y, eta=0.5, alpha=1e-20, max_iters=10))
        )
        grad = jax.jit(grad_fn)(y_mat)
        assert bool(jnp.all(jnp.isfinite(primal)))
        assert bool(jnp.all(jnp.isfinite(grad)))

    # Batched vmap parity and NaN rejection
    batch_y = jnp.stack(
        [
            jnp.array([[1e9, 0.0], [0.0, 1e9]], dtype=jnp.float64),
            jnp.array([[-1e9, 0.0], [0.0, -1e9]], dtype=jnp.float64),
        ]
    )
    vmap_fn = jax.vmap(lambda y: paired_prox_cov_update(y, eta=0.5, alpha=1e-20, max_iters=10))
    v_out = jax.jit(vmap_fn)(batch_y)
    assert bool(jnp.all(jnp.isfinite(v_out)))
    nan_out = paired_prox_cov_update(
        jnp.array([[jnp.nan, 0.0], [0.0, 1.0]], dtype=jnp.float64), eta=0.5, alpha=1.0
    )
    assert bool(jnp.all(jnp.isnan(nan_out)))


def test_project_spd_box_reverse_grad_at_degenerate_and_distinct_eigenvalues() -> None:
    """MJ-03: Loewner custom_vjp makes project_spd_box differentiable at repeated eigenvalues."""
    alpha, beta = 0.1, 10.0  # c_min ~= 0.158, c_max ~= 6.325
    weights = jnp.array([[1.0, 0.2, -0.3], [0.2, 2.0, 0.1], [-0.3, 0.1, 3.0]], dtype=jnp.float64)

    def _loss(c_in: jax.Array) -> jax.Array:
        return jnp.sum(weights * project_spd_box(c_in, alpha, beta))

    for c_mat in (
        jnp.eye(3, dtype=jnp.float64),
        0.01 * jnp.eye(3, dtype=jnp.float64),
        100.0 * jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3, 3), dtype=jnp.float64),
        jnp.diag(jnp.array([0.05, 1.5, 12.0], dtype=jnp.float64)),
    ):
        g_ad = jax.jit(jax.grad(_loss))(c_mat)
        assert bool(jnp.all(jnp.isfinite(g_ad)))

    # Exact derivative at interior identity is symmetric weights
    g_eye = jax.grad(_loss)(jnp.eye(3, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(g_eye), np.asarray(weights), rtol=1e-12, atol=1e-12)

    # Finite-difference check on distinct eigenvalues across interior/clipped regimes
    c_mix = jnp.array([[0.08, 0.02, 0.0], [0.02, 2.0, 0.1], [0.0, 0.1, 9.0]], dtype=jnp.float64)
    g_mix = np.asarray(jax.grad(_loss)(c_mix), dtype=np.float64)
    eps = 1e-6
    for i in range(3):
        for j in range(3):
            e = np.zeros((3, 3), dtype=np.float64)
            e[i, j] = eps
            fd = (float(_loss(c_mix + e)) - float(_loss(c_mix - e))) / (2.0 * eps)
            assert abs(g_mix[i, j] - fd) < 1e-6

    # vmap parity & NaN rejection
    batch_c = jnp.stack([jnp.eye(3, dtype=jnp.float64), c_mix])
    v_out = jax.jit(jax.vmap(lambda c: project_spd_box(c, alpha, beta)))(batch_c)
    assert bool(jnp.all(jnp.isfinite(v_out)))
    assert bool(jnp.all(jnp.isnan(project_spd_box(jnp.full((2, 2), jnp.nan), alpha, beta))))


def test_directional_and_certified_ste_reject_vmap_nan() -> None:
    """MJ-04: directional and certified_ste must reject NaN returned by jax.vmap."""

    @custom_vmap
    def _vmap_nan_probe(x: jax.Array) -> jax.Array:
        return jnp.asarray(0.0, dtype=jnp.float64)

    @_vmap_nan_probe.def_vmap
    def _vmap_nan_rule(
        axis_size: int, in_batched: tuple[bool], x: jax.Array
    ) -> tuple[jax.Array, bool]:
        del in_batched, x
        if axis_size == 1:
            return jnp.full((axis_size,), jnp.nan, dtype=jnp.float64), True
        return jnp.zeros((axis_size,), dtype=jnp.float64), True

    def _bad_vmap_obj(x: jax.Array) -> jax.Array:
        return jnp.asarray(
            jnp.sum(x * x) + _vmap_nan_probe(jax.lax.stop_gradient(x)),
            dtype=jnp.float64,
        )

    cfg = VerifierConfig()
    theta = jnp.array([0.5, -0.3], dtype=jnp.float64)
    res_dir, _ = verify_gradients_directional(_bad_vmap_obj, theta, (-2.0, 2.0), cfg, n_probes=8)
    assert res_dir.passed is False

    res_ste, _ = verify_certified_ste(
        lambda x: jnp.sum(x * x),
        _bad_vmap_obj,
        lambda x: jnp.sum(x * x),
        theta,
        (-2.0, 2.0),
        cfg,
        n_probes=8,
    )
    assert res_ste.passed is False


def test_directional_verifier_rejects_fabricated_grad_on_constant_objective() -> None:
    """MJ-05: directional Layer 3 rejects nonzero bogus custom_vjp gradient when FD is zero."""

    @jax.custom_vjp
    def _hallucinated_flat(x: jax.Array) -> jax.Array:
        return jnp.asarray(1.0, dtype=jnp.float64)

    def _hf_fwd(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(1.0, dtype=jnp.float64), x

    def _hf_bwd(x: jax.Array, g: jax.Array) -> tuple[jax.Array]:
        return (g * jnp.full_like(x, 100.0),)

    _hallucinated_flat.defvjp(_hf_fwd, _hf_bwd)

    cfg = VerifierConfig()
    theta = jnp.array([0.5, -0.3], dtype=jnp.float64)
    res_bad, rep_bad = verify_gradients_directional(
        _hallucinated_flat, theta, (-2.0, 2.0), cfg, n_probes=16, seed=0
    )
    assert res_bad.passed is False
    assert rep_bad.directional_cosine == 0.0

    # Positive control: true constant objective with true zero gradient passes
    res_ok, rep_ok = verify_gradients_directional(
        lambda x: jnp.asarray(1.0, dtype=jnp.float64) + 0.0 * jnp.sum(x),
        theta,
        (-2.0, 2.0),
        cfg,
        n_probes=16,
        seed=0,
    )
    assert res_ok.passed is True
    assert rep_ok.directional_cosine == 1.0


def test_funded_irf_claim_conserves_total_across_different_capacities() -> None:
    """MJ-06: CounterpartSpec ratio=-1.0 preserves Tier-0 stock total when N_cause != N_cp."""
    o = Ontology("funded_conservation_check")
    o.agent_type("hh", capacity=4, description="households")
    o.agent_type("firm", capacity=1, description="firm")
    o.quantity("hh", "cash", "stock", unit="eur")
    o.quantity("firm", "cash", "stock", unit="eur")
    o.conserved("money", ["hh.cash", "firm.cash"], credential="rank 1: conserved money")
    o.relation("trade", "hh", "firm", capacity=4, weights="observed")
    o.mechanism(
        "spending",
        closures=["spend"],
        credential="rank 3: test mechanism",
        generative_process="A" * 210,
        consequences="B" * 110,
    )
    o.flow("buy", {"src.cash": -1, "dst.cash": 1}, mechanism="spending", relation="trade")
    o.observation("total_money", reads=["hh.cash", "firm.cash"], credential="rank 1: total", tier=0)
    o.claim(
        "funded_transfer",
        cause="sum(hh.cash)",
        effect="total_money",
        sign="+",
        lag="within_step",
        credential="rank 1: funded transfer preserves conserved money",
        counterpart=CounterpartSpec(quantity="firm.cash", ratio=-1.0),
    )
    o.opening("test", sources=["synthetic"])
    m = Model(o)
    m.param("rate", 0.1, "unit", mechanism="spending")

    @m.implements("spending", reads=("hh.cash", "rel.trade"))
    def _spend(q, p):  # type: ignore[no-untyped-def]
        return {"buy": p.rate * q.rel.trade.at_src(q.hh.cash)}

    m.observe("total_money", lambda q: jnp.sum(q.hh.cash) + jnp.sum(q.firm.cash))
    bm = m.build()
    st, stat = bm.zeros()
    st["agents"]["hh"]["cash"] = jnp.full((4,), 10.0, dtype=jnp.float64)
    st["agents"]["firm"]["cash"] = jnp.full((1,), 50.0, dtype=jnp.float64)
    stat["relations"]["trade"]["src"] = jnp.arange(4, dtype=jnp.int32)
    stat["relations"]["trade"]["dst"] = jnp.zeros(4, dtype=jnp.int32)
    st["relations"]["trade"]["active"] = jnp.ones(4, dtype=jnp.float64)

    res = check_claims_irf(
        bm,
        bm.init_params(),
        st,
        stat,
        steps=2,
        key=jax.random.key(0),
        horizons=(1,),
        shock_size=1.0,
    )[0]
    assert abs(res.irf_mean) < 1e-12
    assert abs(res.jvp_mean) < 1e-12
    assert res.status == "unknown"


def test_smin_poly_and_smax_poly_exact_tie_gradient() -> None:
    """MJ-07: smin_poly and smax_poly have exact C^1 jax.grad (0.5, 0.5) at a == b."""
    tau = jnp.asarray(0.1, dtype=jnp.float64)
    for x in (0.0, 1.0, -3.5):
        xv = jnp.asarray(x, dtype=jnp.float64)
        g_min = jax.jit(jax.grad(lambda a, b: smin_poly("s", a, b, tau), argnums=(0, 1)))(xv, xv)
        g_max = jax.jit(jax.grad(lambda a, b: smax_poly("s", a, b, tau), argnums=(0, 1)))(xv, xv)
        assert float(g_min[0]) == pytest.approx(0.5, abs=1e-12)
        assert float(g_min[1]) == pytest.approx(0.5, abs=1e-12)
        assert float(g_max[0]) == pytest.approx(0.5, abs=1e-12)
        assert float(g_max[1]) == pytest.approx(0.5, abs=1e-12)

    # vmap parity across tie and non-tie points
    xs = jnp.array([-1.0, 0.0, 1.0, 2.0], dtype=jnp.float64)
    ys = jnp.array([1.0, 0.0, 1.0, 1.0], dtype=jnp.float64)
    vg = jax.jit(jax.vmap(jax.grad(lambda a, b: smin_poly("s", a, b, tau), argnums=0)))(xs, ys)
    np.testing.assert_allclose(np.asarray(vg), np.array([1.0, 0.5, 0.5, 0.0]), atol=1e-12)


def test_pal_update_weights_and_look_ledger_reject_nonfinite() -> None:
    """MJ-08: pal_update_weights rejects non-finite d_max and look_ledger rejects NaN threshold."""
    w_out = pal_update_weights(
        PALWeights(w_c=jnp.array([1.0]), w_d=jnp.asarray(1.0)),
        jnp.array([1.0]),
        jnp.asarray(1.0),
        tau_c=0.1,
        tau_d=0.1,
        gamma=1.0,
        d_max=-jnp.inf,
    )
    assert bool(jnp.all(jnp.isnan(w_out.w_c)))
    assert bool(jnp.isnan(w_out.w_d))

    with pytest.raises(LookLedgerError, match="unpredicted_threshold"):
        score_predictions((), {"surprise": 10.0}, unpredicted_threshold=float("nan"))
    with pytest.raises(LookLedgerError, match="unpredicted_threshold"):
        score_predictions((), {"surprise": 10.0}, unpredicted_threshold=True)
