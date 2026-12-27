# Audit: `mads_jax.audit`

Table 2 marks, identifiability, causal claims and validation.

The audit: Table 2 rows, identifiability, causal claims checked against derivatives, and
validation of the ontology's regularities against a run.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`ABSENT`](#absent) | constant |  |
| [`Audit`](#audit) | dataclass | The audit of one built model. |
| [`audit`](#audit) | function | The model's Table 2 row, its verdict, and every named departure from the class. |
| [`audit_chaotic_jacobians`](#audit_chaotic_jacobians) | function | Run the full 6-metric chaotic Jacobian audit along a trajectory in strict FP64. |
| [`audit_surrogate_adjoint_amplification`](#audit_surrogate_adjoint_amplification) | function | Audit a lifted dynamical surrogate for backward adjoint amplification and small-amp bias. |
| [`benettin_ftle_kernel`](#benettin_ftle_kernel) | function | Finite-time top Lyapunov exponent via Benettin RK4 tangent propagation in lax.scan. |
| [`BurgersConfig`](#burgersconfig) | dataclass | Configuration for the 1D periodic viscous Burgers simulator. |
| [`certify_k1_adjoint`](#certify_k1_adjoint) | function | Certify finite-depth reverse-sweep custom_vjp against unrolled AD and equation IFT. |
| [`channel_identifiability`](#channel_identifiability) | function | Compare aggregate and channel-split Jacobians to detect cancelling opposing channels. |
| [`ChannelIdentifiability`](#channelidentifiability) | dataclass | Aggregate and per-channel identifiability reports flagging opposing-channel cancellation. |
| [`ChaoticJacobianAudit`](#chaoticjacobianaudit) | dataclass | Trajectory-level 6-metric chaotic Jacobian audit report. |
| [`check_claims`](#check_claims) | function | Every claim of the model's ontology, read at sampled states along a trajectory. |
| [`check_claims_irf`](#check_claims_irf) | function | Check ontology claims with FP64 multi-horizon funded IRFs and forward-mode JVP. |
| [`check_tier2_disjointness`](#check_tier2_disjointness) | function | Verify Tier-2a soft penalties and Tier-2b held-out targets are strictly disjoint. |
| [`ClaimResult`](#claimresult) | dataclass | ClaimResult(claim: 'str', sign: 'str', smooth_agree: 'float', exact_agree: 'float', unknown: 'int', samples: 'int', decided: 'int', exact_unknown: 'int', note: 'str' = 'total derivative: indirect paths included'). |
| [`compare_confinement_stability`](#compare_confinement_stability) | function | Negative control comparing unconfined vs exterior-confined rollout stability. |
| [`compare_l0_vs_l1_driver_recovery`](#compare_l0_vs_l1_driver_recovery) | function | Compare decoupled hard-concrete L0 masking + refit against L1 weight shrinkage. |
| [`compute_linearized_propagator`](#compute_linearized_propagator) | function | Exact FP64 tangent propagator L = dN/dq|_{base_state} via scan_jvp_jacobian. |
| [`confined_neural_rhs`](#confined_neural_rhs) | function | Apply C^1-smooth radial exterior restoring dissipation strictly outside r_safe. |
| [`ConfinementStabilityReport`](#confinementstabilityreport) | dataclass | Negative-control stability comparison between unconfined and confined rollouts. |
| [`ConvEncoderParams`](#convencoderparams) | class | Two-layer periodic 1D tanh convolutional encoder parameters. |
| [`equation_level_ift_adjoint`](#equation_level_ift_adjoint) | function | Compute equation-level IFT adjoint via global Hessian solve at executed state x_star. |
| [`fit_lifted_operator`](#fit_lifted_operator) | function | Train an 8-channel lifted operator via bilevel ridge + multi-step rollout Adam. |
| [`hard_concrete_l0_mask`](#hard_concrete_l0_mask) | function | Decoupled hard-concrete L0 gate mask (Louizos et al., 2018; Boussard et al., Sec. |
| [`hard_concrete_l0_penalty`](#hard_concrete_l0_penalty) | function | Closed-form expected L0 norm sum_j P(z_j > 0) for hard-concrete gates. |
| [`Identifiability`](#identifiability) | dataclass | Identifiability(singular_values: 'np.ndarray[Any, np.dtype[np.float64]]', above_tenth: 'int', names: 'list[str]', weak: 'list[list[tuple[str, float]]]', mechanisms: 'dict[str, str]', scaled: 'bool' = False). |
| [`identifiability`](#identifiability) | function | Singular values of d outputs / d params, and the weakest directions by parameter name. |
| [`IRFClaimResult`](#irfclaimresult) | dataclass | Multi-horizon funded impulse-response and forward-mode JVP sign-compatibility result. |
| [`K1AdjointCertResult`](#k1adjointcertresult) | dataclass | Structured output of the finite-depth adjoint certification gate. |
| [`L0VsL1ComparisonReport`](#l0vsl1comparisonreport) | dataclass | Comparison of decoupled hard-concrete L0 masking + refit against L1 regularization. |
| [`LiftedOperatorModel`](#liftedoperatormodel) | class | Fitted Koopman / SALTO lifted transfer operator in FP64. |
| [`linked_regularities`](#linked_regularities) | function | The regularities that name an observation the model implements. |
| [`lorenz63_rhs`](#lorenz63_rhs) | function | Canonical 3D chaotic Lorenz-63 vector field with constant divergence -(sigma+1+beta). |
| [`make_confined_rhs`](#make_confined_rhs) | function | Return a confined RHS callable wrapping rhs_fn with exterior radial dissipation. |
| [`make_planted_blowup_surrogate`](#make_planted_blowup_surrogate) | function | Plant a high-wavenumber unstable mode into G_full (negative control for audit). |
| [`model_mechanisms`](#model_mechanisms) | function | Each parameter's mechanism (or institution), for the identifiability report. |
| [`PARTIAL`](#partial) | constant |  |
| [`point_jacobian_metrics`](#point_jacobian_metrics) | function | Compute all 6 pointwise Jacobian metrics via scan_jvp_jacobian in strict FP64. |
| [`PointJacobianMetrics`](#pointjacobianmetrics) | class | Six pointwise chaotic Jacobian diagnostics in strict FP64. |
| [`regularity_sensitivity`](#regularity_sensitivity) | function | Compute reverse-mode gradient sensitivity of a regularity metric w.r.t. |
| [`RegularitySensitivity`](#regularitysensitivity) | dataclass | Gradient sensitivity of a Tier-2 regularity with respect to Tier-3 parameters. |
| [`rk4_rollout_kernel`](#rk4_rollout_kernel) | function | Roll out dx/dt = rhs_fn(x) for n_steps with RK4 via lax.scan, returning (n_steps+1, D). |
| [`rk4_step_kernel`](#rk4_step_kernel) | function | Single classical 4th-order Runge-Kutta step in strict FP64. |
| [`SALTOAdjointAuditResult`](#saltoadjointauditresult) | dataclass | Structured output from audit_surrogate_adjoint_amplification. |
| [`SATISFIED`](#satisfied) | constant |  |
| [`Scan`](#scan) | dataclass | The C0 scan of one function: what the audit would find on its differentiated path. |
| [`scan_function`](#scan_function) | function | Run the audit's C0 scan over `fn(*args)`, with every output live. |
| [`solve_vbd`](#solve_vbd) | function | Host-validated entry point for the 20-node nonlinear Gauss-Seidel block solver. |
| [`ThreeStageResult`](#threestageresult) | dataclass | Three-stage Tier-2b diagnostic across opening, untrained rollout, and trained rollout. |
| [`validate`](#validate) | function | Each held-out Tier-2b regularity's observation summarised over `trajectory`. |
| [`validate_three_stage`](#validate_three_stage) | function | Evaluate every held-out Tier-2b regularity at opening, untrained, and trained stages. |
| [`ValidationResult`](#validationresult) | dataclass | ValidationResult(regularity: 'str', observation: 'str', summary: 'str', reference: 'float', value: 'float', gap: 'float'). |
| [`VBDConfig`](#vbdconfig) | dataclass | Static configuration for the 20-node nonlinear Gauss-Seidel block solver. |

## Reference

### `ABSENT`

*constant*

```python
ABSENT = '–'
```

### `Audit`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/table.py#L196)

```python
Audit(
    row: dict[str, tuple[str, str]],
    verdict: str,
    departures: dict[str, list[Any]] = <factory>,
    model_hash: str = '',
)
```

The audit of one built model.

| Field | Type | Default |
|---|---|---|
| `row` | `dict[str, tuple[str, str]]` | *required* |
| `verdict` | `str` | *required* |
| `departures` | `dict[str, list[Any]]` | *factory* |
| `model_hash` | `str` | `''` |

#### `Audit.table_row`

```python
table_row(self) -> str
```

### `audit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/table.py#L485)

```python
audit(model: BuiltModel, trajectory: Any = None) -> Audit
```

The model's Table 2 row, its verdict, and every named departure from the class.

With a `trajectory` from a run of the model, the linked regularities are validated on it
and the C4 reason gives the gaps. Without one, the C4 reason says the mark rests on the
declaration only and no comparison was run.

### `audit_chaotic_jacobians`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L585)

```python
audit_chaotic_jacobians(
    rhs_fn: Callable[[Array], Array],
    trajectory: Any,
    dt: float,
    *,
    v_init: Any | None = None,
    allow_float32: bool = False,
) -> ChaoticJacobianAudit
```

Run the full 6-metric chaotic Jacobian audit along a trajectory in strict FP64.

### `audit_surrogate_adjoint_amplification`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L718)

```python
audit_surrogate_adjoint_amplification(
    model: LiftedOperatorModel,
    test_trajectories: Any,
    l_prop: Any,
    sensor: Any,
    *,
    cfg: BurgersConfig | None = None,
    model_name: str = 'lifted_model',
    small_amp_eps: float = 0.0001,
    small_amp_center: float = 2.5,
    small_amp_width: float = 0.5,
    max_state_adjoint_err: float = 1e-10,
    max_small_amp_grad_err: float = 1e-10,
    max_origin_bias: float = 1e-12,
    max_small_amp_meas_err: float = 0.01,
    max_state_amp_vs_exact: float = 1.05,
    max_total_amp_ratio: float = 50.0,
) -> SALTOAdjointAuditResult
```

Audit a lifted dynamical surrogate for backward adjoint amplification and small-amp bias.

Rejects non-finite inputs loudly via ValueError and returns structured pass/fail metrics
with explicit failure reasons whenever any SALTO adjoint consistency invariant breaks.

### `benettin_ftle_kernel`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L520)

```python
benettin_ftle_kernel(
    rhs_fn: Callable[[Array], Array],
    trajectory: Array,
    dt: float | Array,
    v_init: Array | None = None,
    *,
    allow_float32: bool = False,
) -> Array
```

Finite-time top Lyapunov exponent via Benettin RK4 tangent propagation in lax.scan.

### `BurgersConfig`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L51)

```python
BurgersConfig(
    n_grid: int = 64,
    k_steps: int = 25,
    horizon: float = 1.5,
    nu: float = 0.1,
    n_substeps: int = 4,
)
```

Configuration for the 1D periodic viscous Burgers simulator.

| Field | Type | Default |
|---|---|---|
| `n_grid` | `int` | `64` |
| `k_steps` | `int` | `25` |
| `horizon` | `float` | `1.5` |
| `nu` | `float` | `0.1` |
| `n_substeps` | `int` | `4` |

#### `BurgersConfig.dt`

*property*

Macro time step size T / K.

#### `BurgersConfig.validate`

```python
validate(self) -> None
```

Validate Burgers discretization parameters.

### `certify_k1_adjoint`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/reverse_sweep_adjoint.py#L907)

```python
certify_k1_adjoint(
    x0: Any,
    y: Any,
    mu: float,
    lam: float,
    target: Any,
    *,
    config: VBDConfig | None = None,
    forward_tol: float = 1e-15,
    grad_tol: float = 1e-14,
) -> K1AdjointCertResult
```

Certify finite-depth reverse-sweep custom_vjp against unrolled AD and equation IFT.

Enforces Shu et al. Section 6 pre-check (forward trajectory agreement <= forward_tol)
and finite-depth gradient exactness (max relative gradient error <= grad_tol across
x0, y, mu, lam) while measuring the equation-level IFT discrepancy at the same K.
Rejects non-finite inputs loudly via ValueError.

### `channel_identifiability`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/identify.py#L170)

```python
channel_identifiability(
    channel_outputs: Callable[[PyTree], Mapping[str, Any]],
    params: PyTree,
    mechanisms: Mapping[str, str] | None = None,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    aggregate_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    weakest: int = 3,
    top: int = 3,
    ratio_threshold: float = 0.1,
    active_threshold: float = 1e-06,
) -> ChannelIdentifiability
```

Compare aggregate and channel-split Jacobians to detect cancelling opposing channels.

Flags parameters whose aggregate sensitivity falls at or below `active_threshold` while
at least one individual channel Jacobian column norm exceeds `active_threshold`.

### `ChannelIdentifiability`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/identify.py#L41)

```python
ChannelIdentifiability(
    aggregate: Identifiability,
    by_channel: dict[str, Identifiability],
    masked_parameters: tuple[str, ...],
)
```

Aggregate and per-channel identifiability reports flagging opposing-channel cancellation.

| Field | Type | Default |
|---|---|---|
| `aggregate` | `Identifiability` | *required* |
| `by_channel` | `dict[str, Identifiability]` | *required* |
| `masked_parameters` | `tuple[str, ...]` | *required* |

### `ChaoticJacobianAudit`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L109)

```python
ChaoticJacobianAudit(
    n_points: int,
    dt: float,
    mean_frobenius_norm: float,
    max_frobenius_norm: float,
    mean_spectral_norm: float,
    max_spectral_norm: float,
    mean_trace_divergence: float,
    min_trace_divergence: float,
    max_trace_divergence: float,
    mean_symmetric_strain_norm: float,
    mean_antisymmetric_vorticity_norm: float,
    ftle_top_lyapunov: float,
    mean_instantaneous_lyapunov_proxy: float,
    max_orthogonality_residual: float,
)
```

Trajectory-level 6-metric chaotic Jacobian audit report.

| Field | Type | Default |
|---|---|---|
| `n_points` | `int` | *required* |
| `dt` | `float` | *required* |
| `mean_frobenius_norm` | `float` | *required* |
| `max_frobenius_norm` | `float` | *required* |
| `mean_spectral_norm` | `float` | *required* |
| `max_spectral_norm` | `float` | *required* |
| `mean_trace_divergence` | `float` | *required* |
| `min_trace_divergence` | `float` | *required* |
| `max_trace_divergence` | `float` | *required* |
| `mean_symmetric_strain_norm` | `float` | *required* |
| `mean_antisymmetric_vorticity_norm` | `float` | *required* |
| `ftle_top_lyapunov` | `float` | *required* |
| `mean_instantaneous_lyapunov_proxy` | `float` | *required* |
| `max_orthogonality_residual` | `float` | *required* |

#### `ChaoticJacobianAudit.to_dict`

```python
to_dict(self) -> dict[str, float | int]
```

Serialize chaotic Jacobian audit metrics to a JSON-compatible dictionary.

### `check_claims`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L100)

```python
check_claims(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    steps: int,
    key: Any,
    sample_every: int = 1,
    inputs: Any = None,
    dates: Sequence[str] | None = None,
    h: float = 1e-06,
    tolerance: float = 1e-10,
) -> list[ClaimResult]
```

Every claim of the model's ontology, read at sampled states along a trajectory.

### `check_claims_irf`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L285)

```python
check_claims_irf(
    model: BuiltModel,
    params: Mapping[str, Any],
    state: Any,
    statics: Any,
    steps: int,
    key: Any,
    *,
    horizons: Sequence[int] = (1, 4),
    param_draws: Sequence[Mapping[str, Any]] | None = None,
    shock_size: float = 0.001,
    tolerance: float = 1e-10,
    regime_predicates: Mapping[str, Callable[[Any], bool]] | None = None,
    inputs: Any = None,
    dates: Sequence[str] | None = None,
    shock_step: int = 0,
) -> list[IRFClaimResult]
```

Check ontology claims with FP64 multi-horizon funded IRFs and forward-mode JVP.

Evaluates each claim across `param_draws` and `horizons` using sequential
forward-mode `jax.jvp` (avoiding nested `vmap(jvp)`) paired with finite-amplitude
funded counterfactual impulse responses under `exact()`. Raises ValueError
loudly on any non-finite input or non-finite rollout output. Declared `RegimeScope`
conditions fail closed to `status="untested_regime"` unless a matching predicate
is supplied (or `allow_unmatched=True`).

### `check_tier2_disjointness`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L62)

```python
check_tier2_disjointness(
    ontology: Ontology,
    *,
    soft_penalty_names: Sequence[str] = (),
    held_out_names: Sequence[str] = (),
) -> list[str]
```

Verify Tier-2a soft penalties and Tier-2b held-out targets are strictly disjoint.

### `ClaimResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L48)

```python
ClaimResult(
    claim: str,
    sign: str,
    smooth_agree: float,
    exact_agree: float,
    unknown: int,
    samples: int,
    decided: int,
    exact_unknown: int,
    note: str = 'total derivative: indirect paths included',
)
```

ClaimResult(claim: 'str', sign: 'str', smooth_agree: 'float', exact_agree: 'float', unknown: 'int', samples: 'int', decided: 'int', exact_unknown: 'int', note: 'str' = 'total derivative: indirect paths included')

| Field | Type | Default |
|---|---|---|
| `claim` | `str` | *required* |
| `sign` | `str` | *required* |
| `smooth_agree` | `float` | *required* |
| `exact_agree` | `float` | *required* |
| `unknown` | `int` | *required* |
| `samples` | `int` | *required* |
| `decided` | `int` | *required* |
| `exact_unknown` | `int` | *required* |
| `note` | `str` | `'total derivative: indirect paths included'` |

### `compare_confinement_stability`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L354)

```python
compare_confinement_stability(
    rhs_fn: Callable[[Array], Array],
    x0: Any,
    dt: float,
    n_steps: int,
    *,
    r_safe: float,
    damping: float,
    center: Any | None = None,
    transition_width: float = 1.0,
    blowup_threshold: float = 1000000.0,
    allow_float32: bool = False,
) -> ConfinementStabilityReport
```

Negative control comparing unconfined vs exterior-confined rollout stability.

### `compare_l0_vs_l1_driver_recovery`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L743)

```python
compare_l0_vs_l1_driver_recovery(
    x_data: Any,
    y_target: Any,
    true_weights: Any,
    *,
    l0_penalty: float = 0.05,
    l1_penalty: float = 0.5,
    lr: float = 0.05,
    n_steps: int = 400,
    n_refit_steps: int = 150,
    n_mask_samples: int = 3,
    seed: int = 0,
    support_tol: float = 0.01,
    allow_float32: bool = False,
) -> L0VsL1ComparisonReport
```

Compare decoupled hard-concrete L0 masking + refit against L1 weight shrinkage.

Reproduces the Boussard et al. (2027) Figure 3 mechanism: L1 regularization achieves
sparsity only by shrinking active driver weights toward zero, whereas decoupled L0
hard-concrete masking plus unpenalized post-mask fine-tuning recovers the exact
support with negligible weight bias.

### `compute_linearized_propagator`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L234)

```python
compute_linearized_propagator(
    base_state: Any,
    cfg: BurgersConfig | None = None,
) -> Array
```

Exact FP64 tangent propagator L = dN/dq|_{base_state} via scan_jvp_jacobian.

### `confined_neural_rhs`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L187)

```python
confined_neural_rhs(
    x: Array,
    rhs_fn: Callable[[Array], Array],
    *,
    r_safe: float | Array,
    damping: float | Array,
    center: Array | None = None,
    transition_width: float | Array = 1.0,
    allow_float32: bool = False,
) -> Array
```

Apply C^1-smooth radial exterior restoring dissipation strictly outside r_safe.

For u = x - center and r = ||u||_2:
- When r <= r_safe, returns rhs_fn(x) identically (zero perturbation to machine precision).
- When r > r_safe, adds -damping * ((r - r_safe)^2 / (r - r_safe + delta)) * (u / r),
  which is C^1-smooth across r = r_safe and asymptotically linear (-damping * u) for
  large r, satisfying Khasminskii exterior dissipativity (Boussard et al., Prop. 2).

Uses double-where guards so reverse-mode jax.grad is finite at u = 0, r = r_safe,
interior points, and exterior points, while non-finite inputs propagate NaN loudly.

### `ConfinementStabilityReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L72)

```python
ConfinementStabilityReport(
    r_safe: float,
    damping: float,
    n_steps: int,
    dt: float,
    unconfined_max_radius: float,
    confined_max_radius: float,
    unconfined_final_radius: float,
    confined_final_radius: float,
    unconfined_diverged: bool,
    confined_diverged: bool,
    interior_steps_checked: int,
    interior_max_abs_diff: float,
    confinement_prevented_blowup: bool,
)
```

Negative-control stability comparison between unconfined and confined rollouts.

| Field | Type | Default |
|---|---|---|
| `r_safe` | `float` | *required* |
| `damping` | `float` | *required* |
| `n_steps` | `int` | *required* |
| `dt` | `float` | *required* |
| `unconfined_max_radius` | `float` | *required* |
| `confined_max_radius` | `float` | *required* |
| `unconfined_final_radius` | `float` | *required* |
| `confined_final_radius` | `float` | *required* |
| `unconfined_diverged` | `bool` | *required* |
| `confined_diverged` | `bool` | *required* |
| `interior_steps_checked` | `int` | *required* |
| `interior_max_abs_diff` | `float` | *required* |
| `confinement_prevented_blowup` | `bool` | *required* |

#### `ConfinementStabilityReport.to_dict`

```python
to_dict(self) -> dict[str, float | int | bool]
```

Serialize stability comparison metrics to a JSON-compatible dictionary.

### `ConvEncoderParams`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L78)

```python
ConvEncoderParams(
    w1: ForwardRef('Array'),
    b1: ForwardRef('Array'),
    w2: ForwardRef('Array'),
    b2: ForwardRef('Array'),
)
```

Two-layer periodic 1D tanh convolutional encoder parameters.

### `equation_level_ift_adjoint`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/reverse_sweep_adjoint.py#L836)

```python
equation_level_ift_adjoint(
    x_star: Any,
    y: Any,
    mu: float,
    lam: float,
    x_bar_out: Any,
    config: VBDConfig | None = None,
) -> tuple[Array, Array, Array, Array, float]
```

Compute equation-level IFT adjoint via global Hessian solve at executed state x_star.

Assumes grad_x G(x_star; y, mu, lam) = 0, matching Shu et al. Eq. (6) baseline.
Returns (x0_bar_ift, y_bar_ift, mu_bar_ift, lam_bar_ift, stationarity_residual_norm).

### `fit_lifted_operator`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L534)

```python
fit_lifted_operator(
    train_trajectories: Any,
    l_prop: Any,
    *,
    use_c1_centering: bool = True,
    use_c2_c3_anchoring: bool = True,
    seed: int = 0,
    n_outer_steps: int = 18,
    ridge_rel: float = 0.0001,
    lr_init: float = 0.002,
    lr_min: float = 0.0002,
    grad_clip: float = 5.0,
) -> tuple[LiftedOperatorModel, np.ndarray[Any, Any]]
```

Train an 8-channel lifted operator via bilevel ridge + multi-step rollout Adam.

### `hard_concrete_l0_mask`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L656)

```python
hard_concrete_l0_mask(
    log_alpha: Array,
    u_uniform: Array | None = None,
    *,
    beta: float = 0.33,
    gamma_stretch: float = -0.1,
    zeta_stretch: float = 1.1,
    deterministic: bool = False,
    hard_threshold: bool = False,
    eps: float = 1e-12,
    allow_float32: bool = False,
) -> Array
```

Decoupled hard-concrete L0 gate mask (Louizos et al., 2018; Boussard et al., Sec. 3.6).

In stochastic mode (deterministic=False), samples a stretched-and-clipped binary concrete
gate from u_uniform in (0, 1). In deterministic mode, evaluates the clipped median gate
sigmoid(log_alpha) * (zeta - gamma) + gamma, optionally thresholded at 0.5 for inference.

### `hard_concrete_l0_penalty`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L718)

```python
hard_concrete_l0_penalty(
    log_alpha: Array,
    *,
    beta: float = 0.33,
    gamma_stretch: float = -0.1,
    zeta_stretch: float = 1.1,
    allow_float32: bool = False,
) -> Array
```

Closed-form expected L0 norm sum_j P(z_j > 0) for hard-concrete gates.

### `Identifiability`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/identify.py#L25)

```python
Identifiability(
    singular_values: np.ndarray[Any, np.dtype[np.float64]],
    above_tenth: int,
    names: list[str],
    weak: list[list[tuple[str, float]]],
    mechanisms: dict[str, str],
    scaled: bool = False,
)
```

Identifiability(singular_values: 'np.ndarray[Any, np.dtype[np.float64]]', above_tenth: 'int', names: 'list[str]', weak: 'list[list[tuple[str, float]]]', mechanisms: 'dict[str, str]', scaled: 'bool' = False)

| Field | Type | Default |
|---|---|---|
| `singular_values` | `np.ndarray[Any, np.dtype[np.float64]]` | *required* |
| `above_tenth` | `int` | *required* |
| `names` | `list[str]` | *required* |
| `weak` | `list[list[tuple[str, float]]]` | *required* |
| `mechanisms` | `dict[str, str]` | *required* |
| `scaled` | `bool` | `False` |

#### `Identifiability.summary`

```python
summary(self) -> str
```

### `identifiability`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/identify.py#L140)

```python
identifiability(
    outputs: Callable[[PyTree], Any],
    params: PyTree,
    mechanisms: Mapping[str, str] | None = None,
    weakest: int = 3,
    top: int = 3,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    ratio_threshold: float = 0.1,
) -> Identifiability
```

Singular values of d outputs / d params, and the weakest directions by parameter name.

`outputs(params)` returns any pytree of arrays, flattened into one vector of scored
outputs. `mechanisms` maps a parameter's name to its mechanism, for the report.
When `bounds` is provided, each Jacobian column is scaled by its box width `hi - lo`
so singular values are invariant to parameter rescaling.

### `IRFClaimResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L224)

```python
IRFClaimResult(
    claim: str,
    sign: str,
    horizon: int,
    jvp_mean: float,
    irf_mean: float,
    irf_std: float,
    sign_compatibility: float,
    n_draws: int,
    n_regime_matched: int,
    n_decided: int,
    status: str,
    regime_condition: str = '',
    counterpart: str = '',
    note: str = 'multi-horizon total funded IRF and forward-mode JVP',
)
```

Multi-horizon funded impulse-response and forward-mode JVP sign-compatibility result.

| Field | Type | Default |
|---|---|---|
| `claim` | `str` | *required* |
| `sign` | `str` | *required* |
| `horizon` | `int` | *required* |
| `jvp_mean` | `float` | *required* |
| `irf_mean` | `float` | *required* |
| `irf_std` | `float` | *required* |
| `sign_compatibility` | `float` | *required* |
| `n_draws` | `int` | *required* |
| `n_regime_matched` | `int` | *required* |
| `n_decided` | `int` | *required* |
| `status` | `str` | *required* |
| `regime_condition` | `str` | `''` |
| `counterpart` | `str` | `''` |
| `note` | `str` | `'multi-horizon total funded IRF and forward-mode JVP'` |

### `K1AdjointCertResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/reverse_sweep_adjoint.py#L85)

```python
K1AdjointCertResult(
    num_sweeps: int,
    sat_mode: str,
    defects: dict[str, bool],
    forward_rel_diff: float,
    rel_err_x0: float,
    rel_err_y: float,
    rel_err_mu: float,
    rel_err_lam: float,
    max_custom_rel_err: float,
    max_param_rel_err: float,
    ift_rel_err_y: float,
    ift_rel_err_mu: float,
    ift_rel_err_lam: float,
    max_ift_param_rel_err: float,
    stationarity_residual_norm: float,
    replay_bytes_per_vertex_per_sweep: int,
    forward_tol: float,
    grad_tol: float,
    passed: bool,
    failure_reasons: tuple[str, ...],
)
```

Structured output of the finite-depth adjoint certification gate.

| Field | Type | Default |
|---|---|---|
| `num_sweeps` | `int` | *required* |
| `sat_mode` | `str` | *required* |
| `defects` | `dict[str, bool]` | *required* |
| `forward_rel_diff` | `float` | *required* |
| `rel_err_x0` | `float` | *required* |
| `rel_err_y` | `float` | *required* |
| `rel_err_mu` | `float` | *required* |
| `rel_err_lam` | `float` | *required* |
| `max_custom_rel_err` | `float` | *required* |
| `max_param_rel_err` | `float` | *required* |
| `ift_rel_err_y` | `float` | *required* |
| `ift_rel_err_mu` | `float` | *required* |
| `ift_rel_err_lam` | `float` | *required* |
| `max_ift_param_rel_err` | `float` | *required* |
| `stationarity_residual_norm` | `float` | *required* |
| `replay_bytes_per_vertex_per_sweep` | `int` | *required* |
| `forward_tol` | `float` | *required* |
| `grad_tol` | `float` | *required* |
| `passed` | `bool` | *required* |
| `failure_reasons` | `tuple[str, ...]` | *required* |

#### `K1AdjointCertResult.to_dict`

```python
to_dict(self) -> dict[str, Any]
```

Convert certification result into a JSON-serializable dictionary.

### `L0VsL1ComparisonReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L148)

```python
L0VsL1ComparisonReport(
    l0_shd: int,
    l1_shd: int,
    l0_active_weight_bias: float,
    l1_active_weight_bias: float,
    l0_mse: float,
    l1_mse: float,
    l0_shrinkage_ratio: float,
    l1_shrinkage_ratio: float,
    l0_beats_l1_on_bias: bool,
    l0_beats_l1_on_mse: bool,
    l0_weights: NDArray,
    l1_weights: NDArray,
    l0_mask: NDArray,
)
```

Comparison of decoupled hard-concrete L0 masking + refit against L1 regularization.

| Field | Type | Default |
|---|---|---|
| `l0_shd` | `int` | *required* |
| `l1_shd` | `int` | *required* |
| `l0_active_weight_bias` | `float` | *required* |
| `l1_active_weight_bias` | `float` | *required* |
| `l0_mse` | `float` | *required* |
| `l1_mse` | `float` | *required* |
| `l0_shrinkage_ratio` | `float` | *required* |
| `l1_shrinkage_ratio` | `float` | *required* |
| `l0_beats_l1_on_bias` | `bool` | *required* |
| `l0_beats_l1_on_mse` | `bool` | *required* |
| `l0_weights` | `NDArray` | *required* |
| `l1_weights` | `NDArray` | *required* |
| `l0_mask` | `NDArray` | *required* |

#### `L0VsL1ComparisonReport.to_dict`

```python
to_dict(self) -> dict[str, float | int | bool]
```

Serialize scalar comparison metrics to a JSON-compatible dictionary.

### `LiftedOperatorModel`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L87)

```python
LiftedOperatorModel(
    encoder: ForwardRef('ConvEncoderParams'),
    feature_scale: ForwardRef('Array'),
    use_c1_centering: ForwardRef('bool'),
    use_c2_c3_anchoring: ForwardRef('bool'),
    l_prop: ForwardRef('Array'),
    g_qphi: ForwardRef('Array'),
    g_phiphi: ForwardRef('Array'),
    g_full: ForwardRef('Array'),
)
```

Fitted Koopman / SALTO lifted transfer operator in FP64.

### `linked_regularities`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L95)

```python
linked_regularities(
    model: BuiltModel,
    *,
    role: str | None = 'held_out',
) -> dict[str, Regularity]
```

The regularities that name an observation the model implements.

Defaults to `role="held_out"` (Tier 2b) so Tier-2a soft-penalty regularities stay out of
held-out validation. Pass `role=None` to list all linked regularities regardless of role.

### `lorenz63_rhs`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L334)

```python
lorenz63_rhs(
    x: Array,
    *,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 2.6666666666666665,
    allow_float32: bool = False,
) -> Array
```

Canonical 3D chaotic Lorenz-63 vector field with constant divergence -(sigma+1+beta).

### `make_confined_rhs`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L259)

```python
make_confined_rhs(
    rhs_fn: Callable[[Array], Array],
    *,
    r_safe: float,
    damping: float,
    center: Array | None = None,
    transition_width: float = 1.0,
    allow_float32: bool = False,
) -> Callable[[Array], Array]
```

Return a confined RHS callable wrapping rhs_fn with exterior radial dissipation.

### `make_planted_blowup_surrogate`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L687)

```python
make_planted_blowup_surrogate(
    salto_model: LiftedOperatorModel,
    *,
    unstable_k: int = 13,
    eigenvalue: float = 1.55,
    sensor_center: float = 4.0,
) -> LiftedOperatorModel
```

Plant a high-wavenumber unstable mode into G_full (negative control for audit).

Reproduces Appendix C's pathology cleanly: smooth width-0.5 Gaussian rollouts barely
change (mode k=13 has ~6.7e-10 energy in width-0.5 bumps), and origin bias remains
zero, yet backward propagation of a localized width-0.25 sensor kernel at x=4.0
amplifies strongly (> 100x at K=25).

### `model_mechanisms`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/identify.py#L256)

```python
model_mechanisms(model: Any) -> dict[str, str]
```

Each parameter's mechanism (or institution), for the identifiability report.

### `PARTIAL`

*constant*

```python
PARTIAL = '∘'
```

### `point_jacobian_metrics`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L458)

```python
point_jacobian_metrics(
    rhs_fn: Callable[[Array], Array],
    x: Array,
    *,
    allow_float32: bool = False,
) -> PointJacobianMetrics
```

Compute all 6 pointwise Jacobian metrics via scan_jvp_jacobian in strict FP64.

Metrics returned:
1. frobenius_norm: ||J||_F
2. spectral_norm: sigma_max(J)
3. trace_divergence: tr(J)
4. symmetric_strain_norm: ||0.5 (J + J^T)||_F
5. antisymmetric_vorticity_norm: ||0.5 (J - J^T)||_F
6. instantaneous_lyapunov_proxy: lambda_max(0.5 (J + J^T)) (logarithmic norm)

Double-where guards with distinct-spectrum fallback matrices keep reverse-mode
jax.grad finite even at zero Jacobian J = 0, while propagating NaN loudly.

### `PointJacobianMetrics`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L61)

```python
PointJacobianMetrics(
    frobenius_norm: ForwardRef('Array'),
    spectral_norm: ForwardRef('Array'),
    trace_divergence: ForwardRef('Array'),
    symmetric_strain_norm: ForwardRef('Array'),
    antisymmetric_vorticity_norm: ForwardRef('Array'),
    instantaneous_lyapunov_proxy: ForwardRef('Array'),
)
```

Six pointwise chaotic Jacobian diagnostics in strict FP64.

### `regularity_sensitivity`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L186)

```python
regularity_sensitivity(
    regularity_name: str,
    regularity_fn: Callable[[Any], jax.Array],
    params: Mapping[str, Any],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    active_threshold: float = 1e-08,
) -> RegularitySensitivity
```

Compute reverse-mode gradient sensitivity of a regularity metric w.r.t. Tier-3 params.

Fails closed on non-finite values or gradients, and flags vacuous regularities whose
parameter gradient norm falls at or below `active_threshold`.

### `RegularitySensitivity`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L51)

```python
RegularitySensitivity(
    regularity: str,
    grad_norm: float,
    max_param_grad: float,
    sensitive_params: tuple[str, ...],
    is_vacuous: bool,
)
```

Gradient sensitivity of a Tier-2 regularity with respect to Tier-3 parameters.

| Field | Type | Default |
|---|---|---|
| `regularity` | `str` | *required* |
| `grad_norm` | `float` | *required* |
| `max_param_grad` | `float` | *required* |
| `sensitive_params` | `tuple[str, ...]` | *required* |
| `is_vacuous` | `bool` | *required* |

### `rk4_rollout_kernel`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L311)

```python
rk4_rollout_kernel(
    rhs_fn: Callable[[Array], Array],
    x0: Array,
    dt: float | Array,
    n_steps: int,
    *,
    allow_float32: bool = False,
) -> Array
```

Roll out dx/dt = rhs_fn(x) for n_steps with RK4 via lax.scan, returning (n_steps+1, D).

### `rk4_step_kernel`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/confinement_and_jacobians.py#L290)

```python
rk4_step_kernel(
    rhs_fn: Callable[[Array], Array],
    x: Array,
    dt: float | Array,
    *,
    allow_float32: bool = False,
) -> Array
```

Single classical 4th-order Runge-Kutta step in strict FP64.

### `SALTOAdjointAuditResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/salto_adjoint_audit.py#L102)

```python
SALTOAdjointAuditResult(
    model_name: str,
    use_c1_centering: bool,
    use_c2_c3_anchoring: bool,
    forward_rollout_rel_err: float,
    terminal_rollout_rel_err: float,
    linear_baseline_rollout_rel_err: float,
    exact_linear_adjoint_norm_ratio: float,
    backward_state_norm_ratio: float,
    backward_total_norm_ratio: float,
    state_norm_amplification_vs_exact: float,
    state_adjoint_rel_err: float,
    small_amp_grad_rel_err: float,
    origin_bias: float,
    small_amp_meas_rel_err: float,
    quadratic_remainder_slope: float,
    passed: bool,
    failure_reasons: tuple[str, ...],
)
```

Structured output from audit_surrogate_adjoint_amplification.

| Field | Type | Default |
|---|---|---|
| `model_name` | `str` | *required* |
| `use_c1_centering` | `bool` | *required* |
| `use_c2_c3_anchoring` | `bool` | *required* |
| `forward_rollout_rel_err` | `float` | *required* |
| `terminal_rollout_rel_err` | `float` | *required* |
| `linear_baseline_rollout_rel_err` | `float` | *required* |
| `exact_linear_adjoint_norm_ratio` | `float` | *required* |
| `backward_state_norm_ratio` | `float` | *required* |
| `backward_total_norm_ratio` | `float` | *required* |
| `state_norm_amplification_vs_exact` | `float` | *required* |
| `state_adjoint_rel_err` | `float` | *required* |
| `small_amp_grad_rel_err` | `float` | *required* |
| `origin_bias` | `float` | *required* |
| `small_amp_meas_rel_err` | `float` | *required* |
| `quadratic_remainder_slope` | `float` | *required* |
| `passed` | `bool` | *required* |
| `failure_reasons` | `tuple[str, ...]` | *required* |

#### `SALTOAdjointAuditResult.to_dict`

```python
to_dict(self) -> dict[str, Any]
```

Convert audit result into a JSON-serializable dictionary.

### `SATISFIED`

*constant*

```python
SATISFIED = '●'
```

### `Scan`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/table.py#L415)

```python
Scan(named: list[str], switches: list[tuple[str, str]], kinks: list[tuple[str, str]])
```

The C0 scan of one function: what the audit would find on its differentiated path.

| Field | Type | Default |
|---|---|---|
| `named` | `list[str]` | *required* |
| `switches` | `list[tuple[str, str]]` | *required* |
| `kinks` | `list[tuple[str, str]]` | *required* |

### `scan_function`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/table.py#L424)

```python
scan_function(fn: Any, *args: Any, differentiated: Sequence[bool] | None = None) -> Scan
```

Run the audit's C0 scan over `fn(*args)`, with every output live.

The floating leaves of the arguments flagged in `differentiated` (all of them if it is
omitted) are the differentiated inputs, normally the trained parameters, and the scan
follows them through loop carries. A switch they do not reach is not listed.

**Use when:** a function outside a built model must be read the way the audit reads a phase,
such as a step of an existing simulator before it is ported.

### `solve_vbd`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/reverse_sweep_adjoint.py#L775)

```python
solve_vbd(
    x0: Any,
    y: Any,
    mu: float,
    lam: float,
    config: VBDConfig | None = None,
) -> Array
```

Host-validated entry point for the 20-node nonlinear Gauss-Seidel block solver.

### `ThreeStageResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L34)

```python
ThreeStageResult(
    regularity: str,
    observation: str,
    summary: str,
    reference: float,
    opening_value: float,
    untrained_value: float,
    trained_value: float,
    opening_gap: float,
    untrained_gap: float,
    trained_gap: float,
    changed_by_dynamics: bool,
)
```

Three-stage Tier-2b diagnostic across opening, untrained rollout, and trained rollout.

| Field | Type | Default |
|---|---|---|
| `regularity` | `str` | *required* |
| `observation` | `str` | *required* |
| `summary` | `str` | *required* |
| `reference` | `float` | *required* |
| `opening_value` | `float` | *required* |
| `untrained_value` | `float` | *required* |
| `trained_value` | `float` | *required* |
| `opening_gap` | `float` | *required* |
| `untrained_gap` | `float` | *required* |
| `trained_gap` | `float` | *required* |
| `changed_by_dynamics` | `bool` | *required* |

### `validate`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L123)

```python
validate(model: BuiltModel, trajectory: Any) -> list[ValidationResult]
```

Each held-out Tier-2b regularity's observation summarised over `trajectory`.

### `validate_three_stage`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L139)

```python
validate_three_stage(
    model: BuiltModel,
    opening_observations: Mapping[str, Any],
    untrained_trajectory: Any,
    trained_trajectory: Any,
    *,
    change_tol: float = 1e-12,
) -> list[ThreeStageResult]
```

Evaluate every held-out Tier-2b regularity at opening, untrained, and trained stages.

### `ValidationResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/validation.py#L24)

```python
ValidationResult(
    regularity: str,
    observation: str,
    summary: str,
    reference: float,
    value: float,
    gap: float,
)
```

ValidationResult(regularity: 'str', observation: 'str', summary: 'str', reference: 'float', value: 'float', gap: 'float')

| Field | Type | Default |
|---|---|---|
| `regularity` | `str` | *required* |
| `observation` | `str` | *required* |
| `summary` | `str` | *required* |
| `reference` | `float` | *required* |
| `value` | `float` | *required* |
| `gap` | `float` | *required* |

### `VBDConfig`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/reverse_sweep_adjoint.py#L48)

```python
VBDConfig(
    n_rows: int = 4,
    n_cols: int = 5,
    num_sweeps: int = 1,
    mass_eff: float = 25.0,
    reg_tau: float = 1e-06,
    sat_c: float = 0.1,
    sat_eps: float = 1e-12,
    sat_mode: str = 'smooth',
    rest_spacing: float = 1.0,
    omit_saturation_jac: bool = False,
    omit_state_hessian_tangent: bool = False,
    asymmetric_validity_gate: bool = False,
    gate_threshold: float = 0.85,
)
```

Static configuration for the 20-node nonlinear Gauss-Seidel block solver.

| Field | Type | Default |
|---|---|---|
| `n_rows` | `int` | `4` |
| `n_cols` | `int` | `5` |
| `num_sweeps` | `int` | `1` |
| `mass_eff` | `float` | `25.0` |
| `reg_tau` | `float` | `1e-06` |
| `sat_c` | `float` | `0.1` |
| `sat_eps` | `float` | `1e-12` |
| `sat_mode` | `str` | `'smooth'` |
| `rest_spacing` | `float` | `1.0` |
| `omit_saturation_jac` | `bool` | `False` |
| `omit_state_hessian_tangent` | `bool` | `False` |
| `asymmetric_validity_gate` | `bool` | `False` |
| `gate_threshold` | `float` | `0.85` |

#### `VBDConfig.validate`

```python
validate(self) -> None
```

Validate scalar solver hyperparameters.
