# Training: `mads_jax.inference`

Gradient, gradient-free and hybrid training.

Training: gradient-free search strategies, and hybrid gradient plus gradient-free steps.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`apply_orthogonal_alignment`](#apply_orthogonal_alignment) | function | Left-multiply model coordinates by an orthogonal matrix R in O(4). |
| [`batched_tr_lm_linear_step`](#batched_tr_lm_linear_step) | function | One active-set box-projected damped Gauss-Newton step `(u_cand, s_eff)` in pure JAX. |
| [`BatchedTRLMConfig`](#batchedtrlmconfig) | dataclass | Hyperparameters for flat device-resident batched Trust-Region Levenberg-Marquardt. |
| [`BatchedTRLMKernels`](#batchedtrlmkernels) | class | Flat compiled linear-algebra kernels for device-resident batched TR-LM. |
| [`BatchedTRLMResult`](#batchedtrlmresult) | dataclass | Outcome of one completed task from `run_batched_tr_lm_pool`. |
| [`BatchedTRLMTask`](#batchedtrlmtask) | dataclass | One optimization task queued into `run_batched_tr_lm_pool`. |
| [`build_batched_tr_lm_kernels`](#build_batched_tr_lm_kernels) | function | Compile flat device-resident linear-algebra kernels for `d_dim`-dimensional TR-LM. |
| [`canonical_nonlinearity_basis`](#canonical_nonlinearity_basis) | function | Compute member-independent canonical orthogonal basis R_basis = R_canon R_nl (Appendix B). |
| [`CategoricalSearch`](#categoricalsearch) | dataclass | A categorical distribution over each choice, trained by the score-function estimate. |
| [`centred_ranks`](#centred_ranks) | function | Utilities in [-0.5, 0.5]: the lowest loss gets +0.5 and the highest -0.5. |
| [`check_nesterov_batch_guard`](#check_nesterov_batch_guard) | function | Guard against Nesterov momentum blowup when Monte Carlo batch size b < O(d). |
| [`clarke_kink_bundle_probe`](#clarke_kink_bundle_probe) | function | Evaluate a two-point Wolfe Clarke subdifferential bundle across a piecewise-linear kink. |
| [`ClarkeKinkProbeResult`](#clarkekinkproberesult) | dataclass | Outcome of a two-point Wolfe bundle probe across a piecewise-linear kink. |
| [`classify_convergence_status`](#classify_convergence_status) | function | Classify optimizer exit status without marking a high-gradient plateau converged. |
| [`cma_settings`](#cma_settings) | function |  |
| [`CMAES`](#cmaes) | dataclass | CMA-ES with Hansen's default constants, draws and ranking (host strategy; see module). |
| [`compute_dataset_fishers`](#compute_dataset_fishers) | function | Compute exact FP64 JVP Fisher matrices across a batch of 4D parameter draws. |
| [`compute_model_jacobians`](#compute_model_jacobians) | function | Compute batch of exact 4x4 Jacobians J_b = d eta / d theta for a WhitenedRealNVPModel. |
| [`diagnose_normal_gradient_attenuation`](#diagnose_normal_gradient_attenuation) | function | Compare unrolled LM projection gradients against detached PAL pre-projection gradients. |
| [`Eggroll`](#eggroll) | dataclass | Low-rank evolution strategies for matrix parameters (EGGROLL, Sarkar et al. |
| [`evaluate_flattening_metrics`](#evaluate_flattening_metrics) | function | Evaluate Fisher condition-number reduction, Eq. |
| [`exact_jvp_fisher`](#exact_jvp_fisher) | function | Exact Gauss-Newton Fisher matrix F(theta) = J^T Sigma_obs^{-1} J via scan_jvp_jacobian. |
| [`FlatteningMetrics`](#flatteningmetrics) | dataclass | Summary metrics for raw vs flattened Fisher geometry and exact invertibility. |
| [`HybridState`](#hybridstate) | dataclass | HybridState(grad_params: 'PyTree', opt_state: 'PyTree', search_state: 'Any'). |
| [`init_hybrid`](#init_hybrid) | function | The starting state: the optimiser's state for the gradient set, the strategy's for the searched set. |
| [`init_pal_weights`](#init_pal_weights) | function | Initialize non-negative PAL penalty weights (Aebersold et al., Eq. |
| [`init_price_stl_state`](#init_price_stl_state) | function | Validate and initialize Algorithm 3 Price-STL-proj state inside K_C. |
| [`IntegerSearch`](#integersearch) | dataclass | Evolution strategies on a continuous mean, with every member evaluated at an integer. |
| [`jacobian_procrustes_align`](#jacobian_procrustes_align) | function | Solve Jacobian orthogonal Procrustes Eq. |
| [`lm_refit`](#lm_refit) | function | Levenberg-Marquardt on the gradient set with the searched set fixed at `searched`. |
| [`LMState`](#lmstate) | dataclass | LMState(grad_params: 'PyTree', mu: 'Array', search_state: 'Any'). |
| [`make_hybrid_step`](#make_hybrid_step) | function | A compiled step that trains the gradient set and the searched set together. |
| [`make_lm_hybrid_step`](#make_lm_hybrid_step) | function | A hybrid step whose gradient half is Levenberg-Marquardt on residuals, as DABS's trainer. |
| [`merge_shard_results`](#merge_shard_results) | function | Merge disjoint metadata or result dictionaries from separate-process multi-GPU shards. |
| [`NesterovBatchGuardReport`](#nesterovbatchguardreport) | dataclass | Decision record for the Park et al. |
| [`NormalGradientAttenuationReport`](#normalgradientattenuationreport) | dataclass | Comparison of normal-subspace objective gradients under unrolled LM vs detached PAL. |
| [`OpenES`](#openes) | dataclass | Gaussian evolution strategies with antithetic pairs (Salimans et al. |
| [`paired_gvi_gradient`](#paired_gvi_gradient) | function | Second-order paired GVI gradient estimator G_paired (Park et al., Proposition C.5). |
| [`paired_prox_cov_update`](#paired_prox_cov_update) | function | Closed-form Cholesky proximal covariance update (Park et al., Proposition C.2). |
| [`paired_prox_gvi_step`](#paired_prox_gvi_step) | function | One Algorithm 2 Cholesky proximal GVI step with paired gradient estimator. |
| [`PairedProxState`](#pairedproxstate) | class | State of Algorithm 2 Cholesky proximal acceleration (Park et al., 2027). |
| [`pal_loss`](#pal_loss) | function | Scalar Projection-Adaptive Loss (Aebersold et al., Eq. |
| [`pal_loss_with_aux`](#pal_loss_with_aux) | function | Compute Projection-Adaptive Loss (Eq. |
| [`pal_update_weights`](#pal_update_weights) | function | Log-gap adaptive penalty update (Aebersold et al., Eq. |
| [`PALStepAux`](#palstepaux) | class | Auxiliary detached repair diagnostics returned by pal_loss_with_aux. |
| [`PALWeights`](#palweights) | class | Adaptive log-gap penalty multipliers for Projection-Adaptive Loss (Eq. |
| [`price_stl_gradient`](#price_stl_gradient) | function | Price-STL symmetric-root gradient estimator (Park et al., Section 4.2). |
| [`price_stl_proj_step`](#price_stl_proj_step) | function | One Algorithm 3 Price-STL-proj Gaussian variational inference step (Park et al., 2027). |
| [`PriceSTLState`](#pricestlstate) | class | State of Algorithm 3 projected symmetric-root GVI (Park et al., 2027). |
| [`project_spd_box`](#project_spd_box) | function | Euclidean spectral projection P_{K_C} onto [1/(2 sqrt(beta)) I, 2/sqrt(alpha) I]. |
| [`projected_lbfgs_direction`](#projected_lbfgs_direction) | function | Compute a full-Gauss-Newton-preconditioned box-projected two-loop L-BFGS step direction. |
| [`RealNVPLayerParams`](#realnvplayerparams) | class | Trainable FP64 weights for one 2-vs-2 affine coupling layer. |
| [`run_batched_tr_lm_pool`](#run_batched_tr_lm_pool) | function | Run an arbitrary queue of TR-LM tasks device-resident with zero-overhead slot refill. |
| [`run_batched_vmap_audit`](#run_batched_vmap_audit) | function | Evaluate `audit_fn` across `items` using one fixed-width compiled `jax.vmap` kernel. |
| [`run_cpu_audit`](#run_cpu_audit) | function | Execute a post-hoc accounting or ledger audit on CPU when the CPU backend is enabled. |
| [`scan_jvp_jacobian`](#scan_jvp_jacobian) | function | Compute exact `[M, K]` Jacobian via sequential `lax.scan` over forward-mode JVPs. |
| [`surrogate_check`](#surrogate_check) | function | Agreement between the smoothed model's gradient and an estimate of the exact model's. |
| [`surrogate_curve`](#surrogate_curve) | function | `surrogate_check` over a sweep of `sigma`: (sigma, cosine, norm ratio) for each. |
| [`train_whitened_realnvp`](#train_whitened_realnvp) | function | Train a 4-layer FP64 WhitenedRealNVP via JIT-compiled lax.scan Adam. |
| [`utilities`](#utilities) | function | What each member contributes to the step: higher for lower loss, mean zero. |
| [`whitened_realnvp_forward`](#whitened_realnvp_forward) | function | Zero-closure forward map theta -> eta for a single 4D vector. |
| [`whitened_realnvp_forward_and_logdet`](#whitened_realnvp_forward_and_logdet) | function | Zero-closure forward map theta -> (eta, exact pointwise log|det d eta / d theta|). |
| [`whitened_realnvp_inverse`](#whitened_realnvp_inverse) | function | Exact analytic inverse map eta -> theta reversing rotation, whitening, and couplings. |
| [`WhitenedRealNVPModel`](#whitenedrealnvpmodel) | class | Pure functional FP64 state of a 4-layer WhitenedRealNVP diffeomorphism. |
| [`yamashita_fukushima_lm_step`](#yamashita_fukushima_lm_step) | function | Single-step Yamashita-Fukushima damped LM constraint repair (Aebersold et al., Eq. |
| [`yamashita_fukushima_project`](#yamashita_fukushima_project) | function | Multi-step Yamashita-Fukushima damped LM inference projection via lax.scan. |
| [`zero_gradient_report`](#zero_gradient_report) | function | Gradient-set leaves whose gradient is exactly zero for every member, with the cause. |

## Reference

### `apply_orthogonal_alignment`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L615)

```python
apply_orthogonal_alignment(
    model: WhitenedRealNVPModel,
    r_align: Any,
) -> WhitenedRealNVPModel
```

Left-multiply model coordinates by an orthogonal matrix R in O(4).

### `batched_tr_lm_linear_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L493)

```python
batched_tr_lm_linear_step(
    u: Array,
    g: Array,
    h_gn: Array,
    mu: Array | float,
    *,
    box_limit: float = 3.0,
    max_step: float = 0.45,
    scale_diag: bool = True,
    blend_iso: bool = False,
) -> tuple[Array, Array]
```

One active-set box-projected damped Gauss-Newton step `(u_cand, s_eff)` in pure JAX.

Excludes box-bound coordinates whose negative gradient points outside
`[-box_limit, +box_limit]` using static-shape diagonal projection so the linear solve
stays fixed-shape under `jax.jit` and `jax.vmap`. Propagates `jnp.nan` loudly on any
non-finite or negative-damping input while keeping reverse-mode `jax.grad` finite at
zero, interior, boundary, and discarded `jnp.where` branches.

### `BatchedTRLMConfig`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L57)

```python
BatchedTRLMConfig(
    max_steps: int = 50,
    max_trials: int = 12,
    max_step: float = 0.45,
    tau_init: float = 0.001,
    mu_floor: float = 1e-12,
    mu_max: float = 1000000000000.0,
    gtol: float = 1e-06,
    xtol: float = 1e-09,
    ftol: float = 1e-10,
    ftol_grad_guard: float = 0.001,
    eta_accept: float = 0.0001,
    armijo_c1: float = 0.0001,
    patience: int = 3,
    box_limit: float = 3.0,
    scale_diag: bool = True,
    nu_backoff: float = 1.5,
    use_cauchy_fallback: bool = True,
    max_cauchy_backtracks: int = 8,
    use_lbfgs_polish: bool = True,
    lbfgs_maxiter: int = 35,
    use_full_hgn_lbfgs: bool = True,
    use_clarke_kink_bundle: bool = True,
    clarke_tol: float = 0.0001,
    clarke_raw_grad_cap: float = 0.02,
    allow_float32: bool = False,
)
```

Hyperparameters for flat device-resident batched Trust-Region Levenberg-Marquardt.

**Use when:** fitting many independent nonlinear least-squares tasks (multi-start runs,
cross-validation folds, or multi-unit panels) through one compiled batched residual and
Jacobian interface without Python thread-pool scheduling overhead.

| Field | Type | Default |
|---|---|---|
| `max_steps` | `int` | `50` |
| `max_trials` | `int` | `12` |
| `max_step` | `float` | `0.45` |
| `tau_init` | `float` | `0.001` |
| `mu_floor` | `float` | `1e-12` |
| `mu_max` | `float` | `1000000000000.0` |
| `gtol` | `float` | `1e-06` |
| `xtol` | `float` | `1e-09` |
| `ftol` | `float` | `1e-10` |
| `ftol_grad_guard` | `float` | `0.001` |
| `eta_accept` | `float` | `0.0001` |
| `armijo_c1` | `float` | `0.0001` |
| `patience` | `int` | `3` |
| `box_limit` | `float` | `3.0` |
| `scale_diag` | `bool` | `True` |
| `nu_backoff` | `float` | `1.5` |
| `use_cauchy_fallback` | `bool` | `True` |
| `max_cauchy_backtracks` | `int` | `8` |
| `use_lbfgs_polish` | `bool` | `True` |
| `lbfgs_maxiter` | `int` | `35` |
| `use_full_hgn_lbfgs` | `bool` | `True` |
| `use_clarke_kink_bundle` | `bool` | `True` |
| `clarke_tol` | `float` | `0.0001` |
| `clarke_raw_grad_cap` | `float` | `0.02` |
| `allow_float32` | `bool` | `False` |

### `BatchedTRLMKernels`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L172)

```python
BatchedTRLMKernels(
    init_from_rj: ForwardRef('Callable[..., _SlotState]'),
    prepare_step: ForwardRef('Callable[..., tuple[Array, Array, Array, Array, Array]]'),
    propose_trial: ForwardRef('Callable[..., tuple[Array, Array, Array]]'),
    update_trial: ForwardRef('Callable[..., tuple[Any, ...]]'),
    cauchy_init: ForwardRef('Callable[..., tuple[Array, Array, Array]]'),
    cauchy_propose: ForwardRef('Callable[..., tuple[Array, Array, Array]]'),
    cauchy_update: ForwardRef('Callable[..., tuple[Any, ...]]'),
    finalize_step: ForwardRef('Callable[..., _SlotState]'),
    splice_slots: ForwardRef('Callable[..., _SlotState]'),
)
```

Flat compiled linear-algebra kernels for device-resident batched TR-LM.

### `BatchedTRLMResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L105)

```python
BatchedTRLMResult(
    best_u: np.ndarray[Any, Any],
    init_loss: float,
    final_loss: float,
    init_data_loss: float,
    final_data_loss: float,
    init_grad_inf_norm: float,
    final_grad_inf_norm: float,
    final_step_norm: float,
    final_mu: float,
    last_gain_ratio: float,
    n_accepted: int,
    n_rejected: int,
    n_jac_evals: int,
    n_res_evals: int,
    converged: bool,
    status: str,
    wall_seconds: float,
    final_jacobian: np.ndarray[Any, Any],
    final_residuals: np.ndarray[Any, Any],
    clarke_grad_inf_norm: float | None = None,
)
```

Outcome of one completed task from `run_batched_tr_lm_pool`.

| Field | Type | Default |
|---|---|---|
| `best_u` | `np.ndarray[Any, Any]` | *required* |
| `init_loss` | `float` | *required* |
| `final_loss` | `float` | *required* |
| `init_data_loss` | `float` | *required* |
| `final_data_loss` | `float` | *required* |
| `init_grad_inf_norm` | `float` | *required* |
| `final_grad_inf_norm` | `float` | *required* |
| `final_step_norm` | `float` | *required* |
| `final_mu` | `float` | *required* |
| `last_gain_ratio` | `float` | *required* |
| `n_accepted` | `int` | *required* |
| `n_rejected` | `int` | *required* |
| `n_jac_evals` | `int` | *required* |
| `n_res_evals` | `int` | *required* |
| `converged` | `bool` | *required* |
| `status` | `str` | *required* |
| `wall_seconds` | `float` | *required* |
| `final_jacobian` | `np.ndarray[Any, Any]` | *required* |
| `final_residuals` | `np.ndarray[Any, Any]` | *required* |
| `clarke_grad_inf_norm` | `float | None` | `None` |

### `BatchedTRLMTask`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L93)

```python
BatchedTRLMTask(
    task_id: int,
    data_idx: int,
    u_init: np.ndarray[Any, Any],
    prior_prec: np.ndarray[Any, Any] | float = 0.0,
    prior_mean: np.ndarray[Any, Any] | None = None,
    anchor_prec: np.ndarray[Any, Any] | None = None,
)
```

One optimization task queued into `run_batched_tr_lm_pool`.

| Field | Type | Default |
|---|---|---|
| `task_id` | `int` | *required* |
| `data_idx` | `int` | *required* |
| `u_init` | `np.ndarray[Any, Any]` | *required* |
| `prior_prec` | `np.ndarray[Any, Any] | float` | `0.0` |
| `prior_mean` | `np.ndarray[Any, Any] | None` | `None` |
| `anchor_prec` | `np.ndarray[Any, Any] | None` | `None` |

### `build_batched_tr_lm_kernels`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L586)

```python
build_batched_tr_lm_kernels(*, d_dim: int, cfg: BatchedTRLMConfig) -> BatchedTRLMKernels
```

Compile flat device-resident linear-algebra kernels for `d_dim`-dimensional TR-LM.

Enforces float64 precision unless `cfg.allow_float32` is True.

### `canonical_nonlinearity_basis`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L574)

```python
canonical_nonlinearity_basis(
    ref_jacs: Any,
    mean_fisher: Any,
    theta_widths: Any,
) -> tuple[Array, Array]
```

Compute member-independent canonical orthogonal basis R_basis = R_canon R_nl (Appendix B).

Orders coordinates by decreasing Jacobian nonlinearity energy (singular values of
sample-centered rescaled Jacobians) and fixes per-axis signs against eigenvectors
of the prior-normalized mean Fisher matrix.

### `CategoricalSearch`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L233)

```python
CategoricalSearch(
    options: tuple[tuple[str, int], ...],
    learning_rate: float,
    population: int,
    shaping: bool = True,
)
```

A categorical distribution over each choice, trained by the score-function estimate.

**Use when:** a parameter is one of a few named options, such as which of a
mechanism's alternative closures is active (rule O5 of the tiering document:
contending closures are adjudicated by training), or which of several
expectation schemes agents use.
**Why:** each member draws one option per choice, and the logits move towards the
options of members with low loss: the step for a choice is the average over
members of (one-hot of its draw minus the current probabilities) times its
utility. Options are never smoothed into each other, so every evaluated model
is a real configuration. `options` maps each choice to its number of options.

| Field | Type | Default |
|---|---|---|
| `options` | `tuple[tuple[str, int], ...]` | *required* |
| `learning_rate` | `float` | *required* |
| `population` | `int` | *required* |
| `shaping` | `bool` | `True` |

#### `CategoricalSearch.ask`

```python
ask(
    self,
    state: CategoricalState,
    key: Array,
) -> tuple[dict[str, Array], dict[str, Array]]
```

#### `CategoricalSearch.init`

```python
init(self, params: PyTree | None = None) -> CategoricalState
```

#### `CategoricalSearch.mean`

```python
mean(self, state: CategoricalState) -> dict[str, Array]
```

The most probable option of each choice.

#### `CategoricalSearch.probabilities`

```python
probabilities(self, state: CategoricalState) -> dict[str, Array]
```

#### `CategoricalSearch.tell`

```python
tell(
    self,
    state: CategoricalState,
    noise: dict[str, Array],
    losses: Array,
) -> CategoricalState
```

### `centred_ranks`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L42)

```python
centred_ranks(losses: Array) -> Array
```

Utilities in [-0.5, 0.5]: the lowest loss gets +0.5 and the highest -0.5.

### `check_nesterov_batch_guard`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L998)

```python
check_nesterov_batch_guard(
    dim: int,
    batch_size: int,
    *,
    estimator: str = 'stl',
    accelerated: bool = True,
    strict: bool = True,
    practical_stl_scale: float = 1.0,
) -> NesterovBatchGuardReport
```

Guard against Nesterov momentum blowup when Monte Carlo batch size b < O(d).

Implements the Park et al. (ICLR 2027) Table 5 and Theorem C.15 safety rule:
- First-order STL with Nesterov acceleration suffers severe variance amplification when
  b < O(d) (Table 5 reports ~132x worse KL gap on Banknote at b=64, d=1372 and ~17,800x
  worse KL gap on Sonar at b=8, d=208; Theorem C.15 proves sufficiency at b >= 8*d + 32).
- Second-order Price-STL and Paired estimators require constant batch size b >= 16.

When strict is True, raises ValueError on an unsafe accelerated batch configuration;
when strict is False, returns a report with allowed=False.

### `clarke_kink_bundle_probe`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L421)

```python
clarke_kink_bundle_probe(
    u: np.ndarray[Any, Any],
    g_left: np.ndarray[Any, Any],
    g_right: np.ndarray[Any, Any],
    loss_left: float,
    loss_right: float,
    *,
    box_limit: float = 3.0,
    h_gn_0: np.ndarray[Any, Any] | None = None,
    clarke_tol: float = 0.0001,
    clarke_raw_grad_cap: float = 0.02,
    require_nondecrease: bool = True,
) -> ClarkeKinkProbeResult
```

Evaluate a two-point Wolfe Clarke subdifferential bundle across a piecewise-linear kink.

Finds the minimum-Euclidean-norm convex combination `g_bar = (1 - t*) g_left + t* g_right`
on the box-free active set. Either certifies Clarke stationarity
(`0 in conv{g_left, g_right}`) or returns a preconditioned ridge-escape descent direction
along the kink valley. Rejects non-finite inputs loudly.

### `ClarkeKinkProbeResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L131)

```python
ClarkeKinkProbeResult(
    t_star: float,
    g_bar: np.ndarray[Any, Any],
    clarke_grad_inf: float,
    raw_grad_inf: float,
    kink_flipped: bool,
    clarke_certified: bool,
    escape_direction: np.ndarray[Any, Any],
)
```

Outcome of a two-point Wolfe bundle probe across a piecewise-linear kink.

| Field | Type | Default |
|---|---|---|
| `t_star` | `float` | *required* |
| `g_bar` | `np.ndarray[Any, Any]` | *required* |
| `clarke_grad_inf` | `float` | *required* |
| `raw_grad_inf` | `float` | *required* |
| `kink_flipped` | `bool` | *required* |
| `clarke_certified` | `bool` | *required* |
| `escape_direction` | `np.ndarray[Any, Any]` | *required* |

### `classify_convergence_status`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L254)

```python
classify_convergence_status(
    grad_inf: float,
    mu: float,
    *,
    ftol_met: bool,
    gtol: float = 1e-06,
    ftol_grad_cap: float = 0.001,
    mu_stall: float = 10000000000.0,
    polish_ran: bool = False,
    polish_stalled: bool = False,
    clarke_grad_inf: float | None = None,
    clarke_kink_verified: bool = False,
    clarke_tol: float = 0.0001,
    clarke_raw_grad_cap: float = 0.02,
) -> tuple[str, bool]
```

Classify optimizer exit status without marking a high-gradient plateau converged.

Certifies `converged_clarke_kink` only when a two-sided Wolfe bundle probe confirms
`0 in conv{g_left, g_right}` below `clarke_tol` with raw gradient under
`clarke_raw_grad_cap`, keeping the raw one-sided gradient norm unmodified.

### `cma_settings`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/cma.py#L56)

```python
cma_settings(n: int) -> CMASettings
```

### `CMAES`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/cma.py#L125)

```python
CMAES(sigma0: float, seed: int, host: bool = True)
```

CMA-ES with Hansen's default constants, draws and ranking (host strategy; see module).

| Field | Type | Default |
|---|---|---|
| `sigma0` | `float` | *required* |
| `seed` | `int` | *required* |
| `host` | `bool` | `True` |

#### `CMAES.ask`

```python
ask(self, state: CMAState, key: Any = None) -> tuple[PyTree, np.ndarray]
```

#### `CMAES.init`

```python
init(self, params: PyTree) -> CMAState
```

#### `CMAES.mean`

```python
mean(self, state: CMAState) -> PyTree
```

#### `CMAES.settings`

```python
settings(self, state: CMAState) -> CMASettings
```

#### `CMAES.tell`

```python
tell(self, state: CMAState, steps: np.ndarray, losses: Any) -> CMAState
```

### `compute_dataset_fishers`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L146)

```python
compute_dataset_fishers(thetas: Any, obs_cov_inv: Any | None = None) -> Array
```

Compute exact FP64 JVP Fisher matrices across a batch of 4D parameter draws.

### `compute_model_jacobians`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L515)

```python
compute_model_jacobians(model: WhitenedRealNVPModel, thetas: Any) -> Array
```

Compute batch of exact 4x4 Jacobians J_b = d eta / d theta for a WhitenedRealNVPModel.

### `diagnose_normal_gradient_attenuation`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L463)

```python
diagnose_normal_gradient_attenuation(
    y_hat: Any,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    *,
    is_ineq: Array | None = None,
    delta: float = 1.0,
    lambda_min: float = 1e-06,
    stall_threshold: float = 0.05,
    allow_float32: bool = False,
) -> NormalGradientAttenuationReport
```

Compare unrolled LM projection gradients against detached PAL pre-projection gradients.

Quantifies the Appendix E normal-direction attenuation factor lambda / (sigma^2 + lambda)
experienced when differentiating f(y_tilde^{(1)}) through a damped LM projector versus
differentiating f(y_hat) directly as in PAL.

### `Eggroll`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L145)

```python
Eggroll(
    sigma: float,
    learning_rate: float,
    population: int,
    rank: int = 1,
    shaping: bool = True,
    antithetic: bool = True,
)
```

Low-rank evolution strategies for matrix parameters (EGGROLL, Sarkar et al. 2026,
arXiv 2511.16652, Algorithm 1 and equation 6).

**Use when:** the searched parameters include large matrices, such as the weights of
a neural module inside a behavioural closure, or a model that runs in integer
arithmetic and so has no gradient at all.
**Why:** each member perturbs a matrix M of shape (m, n) by E = A B^T / sqrt(r), with
A of shape (m, r) and B of shape (n, r) drawn independently, so the noise per
member costs r (m + n) numbers instead of m n. The update averages the members'
E weighted by their utilities, a matrix of rank up to N r. Leaves that are not
matrices get full Gaussian noise, as in `OpenES`.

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
`sigma`, so equation 6's step size alpha equals `learning_rate / sigma`. The
generic version here builds each member's matrix M + sigma E. The paper's speed
comes from applying x A B^T separately inside the forward pass, which needs the
model's matrix products written for it.

| Field | Type | Default |
|---|---|---|
| `sigma` | `float` | *required* |
| `learning_rate` | `float` | *required* |
| `population` | `int` | *required* |
| `rank` | `int` | `1` |
| `shaping` | `bool` | `True` |
| `antithetic` | `bool` | `True` |

#### `Eggroll.ask`

```python
ask(self, state: EggrollState, key: Array) -> tuple[PyTree, PyTree]
```

#### `Eggroll.gradient`

```python
gradient(self, state: EggrollState, noise: PyTree, losses: Array) -> PyTree
```

The estimated gradient of the smoothed loss, for any Optax optimiser.

#### `Eggroll.init`

```python
init(self, params: PyTree) -> EggrollState
```

#### `Eggroll.mean`

```python
mean(self, state: EggrollState) -> PyTree
```

#### `Eggroll.tell`

```python
tell(self, state: EggrollState, noise: PyTree, losses: Array) -> EggrollState
```

### `evaluate_flattening_metrics`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L638)

```python
evaluate_flattening_metrics(
    model: WhitenedRealNVPModel,
    thetas: Any,
    fishers: Any,
) -> FlatteningMetrics
```

Evaluate Fisher condition-number reduction, Eq. (8) loss, and exact inverse parity.

### `exact_jvp_fisher`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L137)

```python
exact_jvp_fisher(theta: Array, obs_cov_inv: Array) -> Array
```

Exact Gauss-Newton Fisher matrix F(theta) = J^T Sigma_obs^{-1} J via scan_jvp_jacobian.

### `FlatteningMetrics`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L71)

```python
FlatteningMetrics(
    raw_mean_cond: float,
    raw_median_cond: float,
    raw_max_cond: float,
    flattened_mean_cond: float,
    flattened_median_cond: float,
    flattened_max_cond: float,
    cond_reduction_mean: float,
    cond_reduction_median: float,
    raw_mean_flat_loss_sq: float,
    flattened_mean_flat_loss_sq: float,
    flat_loss_reduction: float,
    max_inverse_roundtrip_err: float,
    max_forward_roundtrip_err: float,
    max_logdet_jvp_err: float,
)
```

Summary metrics for raw vs flattened Fisher geometry and exact invertibility.

| Field | Type | Default |
|---|---|---|
| `raw_mean_cond` | `float` | *required* |
| `raw_median_cond` | `float` | *required* |
| `raw_max_cond` | `float` | *required* |
| `flattened_mean_cond` | `float` | *required* |
| `flattened_median_cond` | `float` | *required* |
| `flattened_max_cond` | `float` | *required* |
| `cond_reduction_mean` | `float` | *required* |
| `cond_reduction_median` | `float` | *required* |
| `raw_mean_flat_loss_sq` | `float` | *required* |
| `flattened_mean_flat_loss_sq` | `float` | *required* |
| `flat_loss_reduction` | `float` | *required* |
| `max_inverse_roundtrip_err` | `float` | *required* |
| `max_forward_roundtrip_err` | `float` | *required* |
| `max_logdet_jvp_err` | `float` | *required* |

#### `FlatteningMetrics.to_dict`

```python
to_dict(self) -> dict[str, float]
```

Convert metrics to a JSON-serializable dictionary of finite floats.

### `HybridState`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L69)

```python
HybridState(grad_params: PyTree, opt_state: PyTree, search_state: Any)
```

HybridState(grad_params: 'PyTree', opt_state: 'PyTree', search_state: 'Any')

| Field | Type | Default |
|---|---|---|
| `grad_params` | `PyTree` | *required* |
| `opt_state` | `PyTree` | *required* |
| `search_state` | `Any` | *required* |

### `init_hybrid`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L81)

```python
init_hybrid(
    strategy: Any,
    optimizer: optax.GradientTransformation,
    grad_params: PyTree,
    searched: PyTree,
) -> HybridState
```

The starting state: the optimiser's state for the gradient set, the strategy's for the
searched set.

### `init_pal_weights`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L190)

```python
init_pal_weights(
    num_constraints: int,
    *,
    init_w_c: float = 0.0,
    init_w_d: float = 0.0,
    allow_float32: bool = False,
) -> PALWeights
```

Initialize non-negative PAL penalty weights (Aebersold et al., Eq. 2).

### `init_price_stl_state`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L894)

```python
init_price_stl_state(
    m0: Any,
    c0: Any,
    *,
    alpha: float,
    beta: float,
    allow_float32: bool = False,
) -> PriceSTLState
```

Validate and initialize Algorithm 3 Price-STL-proj state inside K_C.

### `IntegerSearch`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L295)

```python
IntegerSearch(
    bounds: tuple[tuple[str, int, int], ...],
    sigma: float,
    learning_rate: float,
    population: int,
    shaping: bool = True,
)
```

Evolution strategies on a continuous mean, with every member evaluated at an integer.

**Use when:** a parameter is an integer over a range too wide to list as options,
such as a lag length, a number of loan slots or a minimum firm size.
**Why:** a Gaussian mean moves by evolution strategies, while each member is rounded
and clipped to `[lo, hi]` before it is evaluated, so the model only ever runs
with valid integers. The step uses the unrounded noise, which keeps the
estimate of the smoothed gradient. `bounds` maps each parameter to (lo, hi).

| Field | Type | Default |
|---|---|---|
| `bounds` | `tuple[tuple[str, int, int], ...]` | *required* |
| `sigma` | `float` | *required* |
| `learning_rate` | `float` | *required* |
| `population` | `int` | *required* |
| `shaping` | `bool` | `True` |

#### `IntegerSearch.ask`

```python
ask(self, state: IntegerState, key: Array) -> tuple[dict[str, Array], dict[str, Array]]
```

#### `IntegerSearch.init`

```python
init(self, params: dict[str, Array]) -> IntegerState
```

#### `IntegerSearch.mean`

```python
mean(self, state: IntegerState) -> dict[str, Array]
```

#### `IntegerSearch.tell`

```python
tell(self, state: IntegerState, noise: dict[str, Array], losses: Array) -> IntegerState
```

### `jacobian_procrustes_align`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L537)

```python
jacobian_procrustes_align(
    ref_jacs: Any,
    src_jacs: Any,
    weights: Any | None = None,
) -> Array
```

Solve Jacobian orthogonal Procrustes Eq. (28): min_{R in O(D)} sum w_b ||R J - J_ref||^2.

Allows improper orthogonal matrices (det R = -1) when that strictly reduces the
alignment objective, matching Makinen et al. Appendix B.

### `lm_refit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L240)

```python
lm_refit(
    residual_fn: Callable[[PyTree, PyTree], Array],
    grad_params: PyTree,
    searched: PyTree,
    iterations: int = 30,
    mu: float = 1.0,
    mu_min: float = 1e-08,
    step_cap: float | None = None,
    mu_max: float = 1000000000000.0,
) -> PyTree
```

Levenberg-Marquardt on the gradient set with the searched set fixed at `searched`.

Use after hybrid training: the hybrid gradient fits the loss averaged over the search
distribution, so the gradient set is refitted at the chosen configuration. Same step,
damping and acceptance rule as `make_lm_hybrid_step`.

### `LMState`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L168)

```python
LMState(grad_params: PyTree, mu: Array, search_state: Any)
```

LMState(grad_params: 'PyTree', mu: 'Array', search_state: 'Any')

| Field | Type | Default |
|---|---|---|
| `grad_params` | `PyTree` | *required* |
| `mu` | `Array` | *required* |
| `search_state` | `Any` | *required* |

### `make_hybrid_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L92)

```python
make_hybrid_step(
    loss_fn: LossFn,
    strategy: Any,
    optimizer: optax.GradientTransformation,
) -> Callable[[HybridState, Array], tuple[HybridState, dict[str, Array]]]
```

A compiled step that trains the gradient set and the searched set together.

With an `OpenES` strategy whose `guide_weight` is positive, the step also
differentiates the loss with respect to the searched set at its current mean,
and uses that surrogate gradient as the search's guide.

### `make_lm_hybrid_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L187)

```python
make_lm_hybrid_step(
    residual_fn: Callable[[PyTree, PyTree], Array],
    strategy: Any,
    mu_min: float = 1e-08,
    step_cap: float | None = None,
    mu_max: float = 1000000000000.0,
) -> Callable[[LMState, Array], tuple[LMState, dict[str, Array]]]
```

A hybrid step whose gradient half is Levenberg-Marquardt on residuals, as DABS's trainer.

`residual_fn(gradient set, searched set)` returns a residual vector, and the loss is
its squared norm. Over the N members, the step sums each member's J_i^T J_i and
J_i^T r_i, which is Gauss-Newton for the expected squared residual with members
treated as extra data, not the Jacobian of the mean residual.
It solves (A + mu diag(A + 1e-12)) d = -b, caps the step at `step_cap` in the largest
coordinate if given, and accepts it only if the members' mean loss falls, in which
case mu falls by 3 (to `mu_min`) and otherwise rises by 4 (to `mu_max`), as DABS's
trainer does. The strategy is told the losses at the gradient set the members were
evaluated with.
Strategies that run on the host are not supported here.

### `merge_shard_results`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L1838)

```python
merge_shard_results(
    shards: Sequence[Mapping[str, Any]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> dict[str, Any]
```

Merge disjoint metadata or result dictionaries from separate-process multi-GPU shards.

Rejects duplicate keys across shards and missing expected keys loudly so multi-GPU
campaigns never silently overwrite or drop a shard.

### `NesterovBatchGuardReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L135)

```python
NesterovBatchGuardReport(
    estimator: str,
    dim: int,
    batch_size: int,
    min_required_batch: int,
    theoretical_stl_batch: int,
    accelerated: bool,
    allowed: bool,
    reason: str,
)
```

Decision record for the Park et al. (2027) Table 5 Nesterov small-batch guardrail.

| Field | Type | Default |
|---|---|---|
| `estimator` | `str` | *required* |
| `dim` | `int` | *required* |
| `batch_size` | `int` | *required* |
| `min_required_batch` | `int` | *required* |
| `theoretical_stl_batch` | `int` | *required* |
| `accelerated` | `bool` | *required* |
| `allowed` | `bool` | *required* |
| `reason` | `str` | *required* |

#### `NesterovBatchGuardReport.to_dict`

```python
to_dict(self) -> dict[str, str | int | bool]
```

Serialize guard decision to a plain JSON-compatible dictionary.

### `NormalGradientAttenuationReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L100)

```python
NormalGradientAttenuationReport(
    damping: float,
    sigma_min: float,
    sigma_max: float,
    theoretical_attenuation_min: float,
    theoretical_attenuation_max: float,
    normal_grad_unrolled_norm: float,
    normal_grad_detached_norm: float,
    observed_normal_attenuation: float,
    tangent_grad_unrolled_norm: float,
    tangent_grad_detached_norm: float,
    tangent_grad_ratio: float,
    stall_detected: bool,
)
```

Comparison of normal-subspace objective gradients under unrolled LM vs detached PAL.

| Field | Type | Default |
|---|---|---|
| `damping` | `float` | *required* |
| `sigma_min` | `float` | *required* |
| `sigma_max` | `float` | *required* |
| `theoretical_attenuation_min` | `float` | *required* |
| `theoretical_attenuation_max` | `float` | *required* |
| `normal_grad_unrolled_norm` | `float` | *required* |
| `normal_grad_detached_norm` | `float` | *required* |
| `observed_normal_attenuation` | `float` | *required* |
| `tangent_grad_unrolled_norm` | `float` | *required* |
| `tangent_grad_detached_norm` | `float` | *required* |
| `tangent_grad_ratio` | `float` | *required* |
| `stall_detected` | `bool` | *required* |

#### `NormalGradientAttenuationReport.to_dict`

```python
to_dict(self) -> dict[str, float | bool]
```

Serialize diagnostic metrics to a plain JSON-compatible dictionary.

### `OpenES`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L71)

```python
OpenES(
    sigma: float,
    learning_rate: float,
    population: int,
    shaping: bool = True,
    guide_weight: float = 0.0,
)
```

Gaussian evolution strategies with antithetic pairs (Salimans et al. 2017).

**Use when:** continuous parameters must be trained without their gradient, because
the model is not differentiable in them, or their gradient is noise, or the
modeller will not risk it.
**Why:** it estimates the gradient of the loss smoothed by Gaussian noise of scale
`sigma` from forward evaluations alone, so it works through exact discrete
operations. Antithetic pairs cancel the noise's first-order error.

`guide_weight` in [0, 1) mixes in noise along a guide direction, usually a
surrogate gradient from the smoothed model, as in guided evolution strategies
(Maheswaranathan et al. 2019). The covariance becomes
(1 - w) I + w d u u^T with u the unit guide and d the dimension, which keeps the
total variance of isotropic noise. The step then estimates the covariance times
the smoothed gradient, a descent direction tilted towards the guide.

| Field | Type | Default |
|---|---|---|
| `sigma` | `float` | *required* |
| `learning_rate` | `float` | *required* |
| `population` | `int` | *required* |
| `shaping` | `bool` | `True` |
| `guide_weight` | `float` | `0.0` |

#### `OpenES.ask`

```python
ask(
    self,
    state: OpenESState,
    key: Array,
    guide: PyTree | None = None,
) -> tuple[PyTree, Array]
```

#### `OpenES.gradient`

```python
gradient(self, state: OpenESState, noise: Array, losses: Array) -> PyTree
```

The estimated gradient of the smoothed loss, as a pytree like the parameters.

Feed it to any Optax optimiser in place of `tell`, for instance Adam, as
Salimans et al. (2017) did. With shaping on, it estimates the gradient of a
rank-transformed loss, which points the same way but has no fixed scale.

#### `OpenES.init`

```python
init(self, params: PyTree) -> OpenESState
```

#### `OpenES.mean`

```python
mean(self, state: OpenESState) -> PyTree
```

#### `OpenES.tell`

```python
tell(self, state: OpenESState, noise: Array, losses: Array) -> OpenESState
```

### `paired_gvi_gradient`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L678)

```python
paired_gvi_gradient(
    m: Array,
    l_mat: Array,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    zeta_batch: Array,
    *,
    allow_float32: bool = False,
) -> tuple[Array, Array]
```

Second-order paired GVI gradient estimator G_paired (Park et al., Proposition C.5).

Uses independent standard-normal batches (xi, zeta) and exact Hessians computed via
scan_jvp_jacobian(grad(v_fn), x) inside lax.scan over the batch (zero nested vmap
around jvp). Exact with zero variance on quadratic potentials V.

### `paired_prox_cov_update`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L599)

```python
paired_prox_cov_update(
    y_mat: Array,
    eta: float | Array,
    alpha: float | Array,
    *,
    max_iters: int = 40,
    allow_float32: bool = False,
) -> Array
```

Closed-form Cholesky proximal covariance update (Park et al., Proposition C.2).

Solves the strictly convex subproblem on lower-triangular positive-diagonal matrices:
    min_{L in T^d_{++}, ||L||_F^2 <= d / alpha}  -eta log det(L) + 0.5 ||L - Y||_F^2.

Returns L(0) directly when ||L(0)||_F^2 <= d / alpha, and otherwise finds the unique
multiplier gamma > 0 with ||L(gamma)||_F^2 = d / alpha via fixed-iteration safeguarded
Newton-bisection in lax.scan (jit-, vmap-, and reverse-mode jax.grad-compatible).

### `paired_prox_gvi_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L741)

```python
paired_prox_gvi_step(
    state: PairedProxState,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    zeta_batch: Array,
    *,
    alpha: float,
    beta: float,
    accelerated: bool = True,
    eta: float | None = None,
    rho: float | None = None,
    allow_float32: bool = False,
) -> PairedProxState
```

One Algorithm 2 Cholesky proximal GVI step with paired gradient estimator.

### `PairedProxState`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L80)

```python
PairedProxState(
    m: ForwardRef('Array'),
    l_mat: ForwardRef('Array'),
    y_m: ForwardRef('Array'),
    y_l: ForwardRef('Array'),
)
```

State of Algorithm 2 Cholesky proximal acceleration (Park et al., 2027).

### `pal_loss`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L379)

```python
pal_loss(
    y_hat: Array,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    weights: PALWeights,
    *,
    is_ineq: Array | None = None,
    delta: float = 1.0,
    lambda_min: float = 1e-06,
    allow_float32: bool = False,
) -> Array
```

Scalar Projection-Adaptive Loss (Aebersold et al., Eq. 1) for direct jax.grad calls.

### `pal_loss_with_aux`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L313)

```python
pal_loss_with_aux(
    y_hat: Array,
    objective_fn: Callable[[Array], Array],
    constraint_fn: Callable[[Array], Array],
    weights: PALWeights,
    *,
    is_ineq: Array | None = None,
    delta: float = 1.0,
    lambda_min: float = 1e-06,
    allow_float32: bool = False,
) -> tuple[Array, PALStepAux]
```

Compute Projection-Adaptive Loss (Eq. 1) and detached single-step repair metrics.

L(y_hat, sg(y_tilde)) = f(y_hat) + sum_k w_c,k c_k(y_hat) + w_d ||y_hat - sg(y_tilde)||_2,
where y_tilde is a single detached Yamashita-Fukushima damped LM projection step.

### `pal_update_weights`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L404)

```python
pal_update_weights(
    weights: PALWeights,
    r1: Array,
    displacement: Array,
    *,
    tau_c: float = 0.0001,
    tau_d: float = 0.001,
    gamma: float = 0.01,
    d_max: float = 2.0,
    allow_decay: bool = True,
    log_eps: float = 1e-30,
    allow_float32: bool = False,
) -> PALWeights
```

Log-gap adaptive penalty update (Aebersold et al., Eq. 2).

w_c <- max(0, w_c + gamma * min(log10(R1 / tau_c), D_max))
w_d <- max(0, w_d + gamma * min(log10(||Delta y|| / tau_d), D_max))

Setting allow_decay=False reproduces the Appendix N.2 monotone-only safeguard against
multiplier oscillations. Propagates NaN loudly on any non-finite inputs.

### `PALStepAux`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L71)

```python
PALStepAux(
    y_repaired: ForwardRef('Array'),
    r1: ForwardRef('Array'),
    displacement: ForwardRef('Array'),
    damping: ForwardRef('Array'),
)
```

Auxiliary detached repair diagnostics returned by pal_loss_with_aux.

### `PALWeights`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L64)

```python
PALWeights(w_c: ForwardRef('Array'), w_d: ForwardRef('Array'))
```

Adaptive log-gap penalty multipliers for Projection-Adaptive Loss (Eq. 2).

### `price_stl_gradient`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L838)

```python
price_stl_gradient(
    m: Array,
    c_mat: Array,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    *,
    allow_float32: bool = False,
) -> tuple[Array, Array]
```

Price-STL symmetric-root gradient estimator (Park et al., Section 4.2).

G_Price-STL(m, C; xi) = (grad V(m + C xi) - C^{-1} xi, sym(grad^2 V(m + C xi) C) - C^{-1}).
Hessians are computed with scan_jvp_jacobian inside lax.scan over the batch.

### `price_stl_proj_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L925)

```python
price_stl_proj_step(
    state: PriceSTLState,
    v_fn: Callable[[Array], Array],
    xi_batch: Array,
    *,
    alpha: float,
    beta: float,
    accelerated: bool = True,
    eta: float | None = None,
    s_param: float | None = None,
    allow_float32: bool = False,
) -> PriceSTLState
```

One Algorithm 3 Price-STL-proj Gaussian variational inference step (Park et al., 2027).

With default Theorem C.15 parameters s = sqrt(15 * kappa) and eta = 1 / (15 * beta):
    x_{k+1} = P_{K_C}(y_k - eta * g_k)
    v_{k+1} = P_{K_C}((1 - 1/s) v_k + (1/s) y_k - (1 / (alpha * s)) g_k)
    y_{k+1} = (x_{k+1} + (1/s) v_{k+1}) / (1 + 1/s).

### `PriceSTLState`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L89)

```python
PriceSTLState(
    m: ForwardRef('Array'),
    c_mat: ForwardRef('Array'),
    v_m: ForwardRef('Array'),
    v_c: ForwardRef('Array'),
    y_m: ForwardRef('Array'),
    y_c: ForwardRef('Array'),
)
```

State of Algorithm 3 projected symmetric-root GVI (Park et al., 2027).

### `project_spd_box`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L798)

```python
project_spd_box(
    c_mat: Array,
    alpha: float | Array,
    beta: float | Array,
    *,
    allow_float32: bool = False,
) -> Array
```

Euclidean spectral projection P_{K_C} onto [1/(2 sqrt(beta)) I, 2/sqrt(alpha) I].

### `projected_lbfgs_direction`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L300)

```python
projected_lbfgs_direction(
    u: np.ndarray[Any, Any],
    g: np.ndarray[Any, Any],
    s_hist: Sequence[np.ndarray[Any, Any]],
    y_hist: Sequence[np.ndarray[Any, Any]],
    *,
    box_limit: float = 3.0,
    diag_h0: np.ndarray[Any, Any] | None = None,
    h_gn_0: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]
```

Compute a full-Gauss-Newton-preconditioned box-projected two-loop L-BFGS step direction.

When `h_gn_0` (the full symmetric positive-definite Gauss-Newton matrix
`J^T J + diag(P)`) is supplied, applies `(H_gn_free + 1e-6 * diag_free)^{-1}` as the
L-BFGS base preconditioner with unit scale, delivering fast superlinear convergence
on rotated ill-conditioned non-zero-residual least-squares problems while enforcing strict
descent (`g_free^T d < 0`). Rejects non-finite inputs loudly.

### `RealNVPLayerParams`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L49)

```python
RealNVPLayerParams(
    w1: ForwardRef('Array'),
    b1: ForwardRef('Array'),
    w2: ForwardRef('Array'),
    b2: ForwardRef('Array'),
)
```

Trainable FP64 weights for one 2-vs-2 affine coupling layer.

### `run_batched_tr_lm_pool`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L981)

```python
run_batched_tr_lm_pool(
    eval_res_batch: Callable[[Array, Array], Array],
    eval_jac_batch: Callable[[Array, Array], Array],
    tasks: Sequence[BatchedTRLMTask],
    *,
    pool_width: int,
    d_dim: int,
    cfg: BatchedTRLMConfig | None = None,
    kernels: BatchedTRLMKernels | None = None,
) -> tuple[dict[int, BatchedTRLMResult], dict[str, Any]]
```

Run an arbitrary queue of TR-LM tasks device-resident with zero-overhead slot refill.

`eval_res_batch(u_batch, data_idx_batch)` takes `(W, D)` and `(W,)` JAX arrays and
returns `(W, M)` residuals; `eval_jac_batch` returns `(W, M, D)` Jacobians.
Completed slots harvest in a single batched host transfer and immediately refill by
piggybacking initial residual and Jacobian calls onto active steps.

### `run_batched_vmap_audit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L1861)

```python
run_batched_vmap_audit(
    audit_fn: Callable[[PyTree], PyTree],
    items: Sequence[PyTree],
    *,
    chunk_size: int,
    allow_float32: bool = False,
) -> list[PyTree]
```

Evaluate `audit_fn` across `items` using one fixed-width compiled `jax.vmap` kernel.

Pads the final chunk by repeating the last item so XLA compiles exactly one graph of width
`chunk_size` regardless of `len(items)`, then trims the padded tail and returns one host
PyTree per input item.

### `run_cpu_audit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L1806)

```python
run_cpu_audit(
    audit_fn: Callable[..., Any],
    *args: Any,
    allow_float32: bool = False,
    **kwargs: Any,
) -> Any
```

Execute a post-hoc accounting or ledger audit on CPU when the CPU backend is enabled.

**Use when:** running eager Python/JAX accounting checks (such as balance-sheet verification)
on trajectories computed on GPU. Moving the audit tensors onto `jax.devices('cpu')[0]`
avoids hundreds of tiny synchronous GPU kernel launches while falling back seamlessly when
`JAX_PLATFORMS` disables CPU.

### `scan_jvp_jacobian`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/batched_tr_lm.py#L207)

```python
scan_jvp_jacobian(
    fn: Callable[..., Array],
    u: Array,
    *extra_args: Any,
    tangent_basis: Array | None = None,
    allow_float32: bool = False,
) -> Array
```

Compute exact `[M, K]` Jacobian via sequential `lax.scan` over forward-mode JVPs.

**Use when:** differentiating a vector-valued residual function inside an outer `jax.vmap`
when `fn` itself uses an inner `jax.vmap` (e.g. batched countries x origins). Scanning
over tangent directions avoids triple-nested `jax.vmap` around `jax.jvp`, which
silently corrupts GPU Jacobians in JAX/XLA, while keeping exact float64 parity, finite
reverse-mode `jax.grad`, and loud `jnp.nan` propagation on non-finite inputs or outputs.

### `surrogate_check`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L331)

```python
surrogate_check(
    loss_fn: Callable[[PyTree], Array],
    params: PyTree,
    key: Array,
    sigma: float,
    pairs: int,
) -> dict[str, Array]
```

Agreement between the smoothed model's gradient and an estimate of the exact model's.

`loss_fn` takes the parameters being checked and uses the package's smooth
stand-ins. The smooth gradient is back-propagated in smooth mode. The exact
estimate averages (L(p + sigma e) - L(p - sigma e)) e / (2 sigma) over
`pairs` antithetic Gaussian directions, with every L evaluated in exact mode,
so it estimates the gradient of the exact loss smoothed at scale `sigma`.

Returns, for each leaf path and for `"all"`: the cosine between the two
gradients and the ratio of their norms (exact estimate over smooth gradient).

### `surrogate_curve`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L380)

```python
surrogate_curve(
    loss_fn: Callable[[PyTree], Array],
    params: PyTree,
    key: Array,
    sigmas: tuple[float, ...],
    pairs: int,
) -> list[tuple[float, float, float]]
```

`surrogate_check` over a sweep of `sigma`: (sigma, cosine, norm ratio) for each.

The same key, so the same directions, serves every `sigma`, and `loss_fn`
must be deterministic in the parameters (fix its simulation key), so every
perturbed copy and its antithetic twin share their random numbers.

### `train_whitened_realnvp`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L422)

```python
train_whitened_realnvp(
    thetas: Any,
    fishers: Any,
    theta_min: Any,
    theta_max: Any,
    *,
    seed: int = 0,
    num_layers: int = 4,
    hidden_dim: int = 24,
    scale_clip: float = 2.0,
    n_steps: int = 450,
    lr_init: float = 0.008,
    lr_min: float = 0.0005,
    grad_clip: float = 10.0,
) -> tuple[WhitenedRealNVPModel, np.ndarray[Any, Any]]
```

Train a 4-layer FP64 WhitenedRealNVP via JIT-compiled lax.scan Adam.

### `utilities`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/search.py#L49)

```python
utilities(losses: Array, shaping: bool) -> Array
```

What each member contributes to the step: higher for lower loss, mean zero.

### `whitened_realnvp_forward`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L299)

```python
whitened_realnvp_forward(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    theta: Array,
    scale_clip: float = 2.0,
) -> Array
```

Zero-closure forward map theta -> eta for a single 4D vector.

### `whitened_realnvp_forward_and_logdet`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L268)

```python
whitened_realnvp_forward_and_logdet(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_inv: Array,
    rotation: Array,
    log_abs_det_linear: Array,
    theta: Array,
    scale_clip: float = 2.0,
) -> tuple[Array, Array]
```

Zero-closure forward map theta -> (eta, exact pointwise log|det d eta / d theta|).

### `whitened_realnvp_inverse`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L322)

```python
whitened_realnvp_inverse(
    layers: tuple[RealNVPLayerParams, ...],
    theta_min: Array,
    theta_widths: Array,
    w_mat: Array,
    rotation: Array,
    eta: Array,
    scale_clip: float = 2.0,
) -> Array
```

Exact analytic inverse map eta -> theta reversing rotation, whitening, and couplings.

### `WhitenedRealNVPModel`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/fisher_flattening.py#L58)

```python
WhitenedRealNVPModel(
    layers: ForwardRef('tuple[RealNVPLayerParams, ...]'),
    theta_min: ForwardRef('Array'),
    theta_widths: ForwardRef('Array'),
    w_inv: ForwardRef('Array'),
    w_mat: ForwardRef('Array'),
    rotation: ForwardRef('Array'),
    log_abs_det_linear: ForwardRef('Array'),
    scale_clip: ForwardRef('float'),
)
```

Pure functional FP64 state of a 4-layer WhitenedRealNVP diffeomorphism.

### `yamashita_fukushima_lm_step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L218)

```python
yamashita_fukushima_lm_step(
    y_hat: Array,
    constraint_fn: Callable[[Array], Array],
    *,
    is_ineq: Array | None = None,
    delta: float = 1.0,
    lambda_min: float = 1e-06,
    detach: bool = True,
    allow_float32: bool = False,
) -> tuple[Array, Array]
```

Single-step Yamashita-Fukushima damped LM constraint repair (Aebersold et al., Eq. 8).

Computes active Jacobian J_A via sequential lax.scan forward-mode JVPs (scan_jvp_jacobian),
residual damping lambda = max(delta * ||c_A||^2, lambda_min), and linear step
y_tilde = y_hat - J_A^T (J_A J_A^T + lambda I)^{-1} c_A.

When detach is True (default for PAL training), applies jax.lax.stop_gradient to the
repaired point and damping so gradients never flow through the projector. Non-finite
inputs propagate NaN loudly without masking.

### `yamashita_fukushima_project`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/constraint_repair.py#L277)

```python
yamashita_fukushima_project(
    y_init: Array,
    constraint_fn: Callable[[Array], Array],
    *,
    n_steps: int = 10,
    is_ineq: Array | None = None,
    delta: float = 1.0,
    lambda_min: float = 1e-06,
    detach: bool = True,
    allow_float32: bool = False,
) -> Array
```

Multi-step Yamashita-Fukushima damped LM inference projection via lax.scan.

### `zero_gradient_report`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/inference/hybrid.py#L313)

```python
zero_gradient_report(
    loss_fn: LossFn,
    grad_params: PyTree,
    members: PyTree,
) -> dict[str, str]
```

Gradient-set leaves whose gradient is exactly zero for every member, with the cause.

The cause is read from the jaxpr of the loss at the first member: whether every
path from the leaf to the loss passes a declared discrete site or cut, or a path
avoids them all (a structural zero), or there is no path. The reading follows the
data into loops (`scan`, `while`), branches (`cond`) and nested `jit`.
