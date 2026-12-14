# Verifier: `mads_jax.verifier`

Four-layer fail-closed verification stack and epistemic certificates.

Four-layer fail-closed verifier stack (structure, Tier 0, two-scale FD, empirical).

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`AppendOnlyLookLedger`](#appendonlylookledger) | class | Hash-chained append-only checking look ledger enforcing per-version and domain caps. |
| [`BranchActivationReport`](#branchactivationreport) | dataclass | Activation fractions for conditional branches across rollouts. |
| [`BudgetExceededError`](#budgetexceedederror) | class | Raised fail-closed when a version or domain checking look budget is exhausted. |
| [`CausalLevel`](#causallevel) | function |  |
| [`CertifiedSTEReport`](#certifiedstereport) | dataclass | Diagnostic report emitted by Layer 3 Certified STE verification. |
| [`ChangeTag`](#changetag) | class | Reason tag required on every candidate change. |
| [`check_static_flow_balance`](#check_static_flow_balance) | function | Compile-time check that non-boundary transfer flows conserve every conserved group. |
| [`CheckKind`](#checkkind) | function |  |
| [`ClaimType`](#claimtype) | function |  |
| [`compute_empirical_errors`](#compute_empirical_errors) | function | Compute RMSE and MAE per series while rejecting any NaN or Inf fail-closed. |
| [`compute_three_stage_diagnostics`](#compute_three_stage_diagnostics) | function | Compute fail-closed empirical diagnostics across opening, untrained, and trained stages. |
| [`diagnose_misfits`](#diagnose_misfits) | function | Diagnose observed residuals against every simplified or absent element in `register`. |
| [`DiagnosisKind`](#diagnosiskind) | class | Outcome of matching an observed residual vector against the gap register. |
| [`DirectionalGradientReport`](#directionalgradientreport) | dataclass | Structured diagnostic output of randomized directional Layer 3 verification. |
| [`EpistemicCertificate`](#epistemiccertificate) | dataclass | Certificate separating verification, validation, coverage, and reliability. |
| [`ExactRuleRestorationReport`](#exactrulerestorationreport) | dataclass | Forward divergence between smooth surrogate and unsmoothed sharp discrete rule. |
| [`extract_tier_metadata`](#extract_tier_metadata) | function | Derive Tier1Entry and Tier3Metadata records from native Ontology and optional BuiltModel. |
| [`GradientFidelityReport`](#gradientfidelityreport) | dataclass | Layer 3 gradient-fidelity, channel-split, exact-rule restoration, and JAX contract report. |
| [`GradientMode`](#gradientmode) | function |  |
| [`is_finite_number`](#is_finite_number) | function | Return True iff value is a real finite float (rejects bool, NaN, and Inf). |
| [`jacobian_well_determined_count`](#jacobian_well_determined_count) | function | Count Jacobian singular values above ratio_threshold times the largest singular value. |
| [`LayerResult`](#layerresult) | dataclass | Structured pass/fail verdict emitted by one verifier layer. |
| [`LookLedgerError`](#lookledgererror) | class | Base error for fail-closed checking look ledger and prediction-gate refusals. |
| [`LookRecord`](#lookrecord) | dataclass | One immutable checking-data look recorded in the append-only ledger. |
| [`MisfitDiagnosis`](#misfitdiagnosis) | dataclass | Structured diagnosis of an observed residual vector against a GapRegister. |
| [`ParamChannel`](#paramchannel) | function |  |
| [`PredictionSpec`](#predictionspec) | dataclass | Single pre-registered directional prediction written before executing a round. |
| [`QuineSwapReport`](#quineswapreport) | dataclass | Measured sensitivity to swapping one fixed Tier-1 auxiliary assumption and refitting. |
| [`ResultGrade`](#resultgrade) | function |  |
| [`RoundRecord`](#roundrecord) | dataclass | Full audit record for one candidate iterative improvement round. |
| [`run_four_layer_verifier`](#run_four_layer_verifier) | function | Execute Layers 1 through 4 and emit a structured EpistemicCertificate. |
| [`run_quine_swaps`](#run_quine_swaps) | function | Run Quinean fixed-part swap sensitivity across Tier-1 measured_constant uncertainty bounds. |
| [`score_predictions`](#score_predictions) | function | Score pre-registered predictions and flag any large unpredicted side effects. |
| [`ScoredPrediction`](#scoredprediction) | dataclass | Immutable outcome of scoring one pre-registered PredictionSpec against observed deltas. |
| [`SignatureScore`](#signaturescore) | dataclass | Alignment score of one goal element's predicted and rival signatures. |
| [`TamperDetectedError`](#tamperdetectederror) | class | Raised fail-closed when the append-only SHA-256 hash chain does not verify. |
| [`Tier1Entry`](#tier1entry) | dataclass | Three-way Tier-1 declaration separating enacted rules, measured constants, and inputs. |
| [`Tier1Kind`](#tier1kind) | function |  |
| [`Tier3Metadata`](#tier3metadata) | dataclass | Declared joining rules, idealisations, channel, and acceptance bounds for a Tier-3 rule. |
| [`VerifierConfig`](#verifierconfig) | dataclass | Numerical thresholds for the four-layer conserving simulator verifier. |
| [`VerifierRun`](#verifierrun) | dataclass | Complete result of running the four-layer verifier stack. |
| [`verify_callable_conservation`](#verify_callable_conservation) | function | Run compile-time and multi-draw runtime Tier-0 conservation checks on any JAX simulator. |
| [`verify_callable_invariants`](#verify_callable_invariants) | function | Domain-general Tier-0 invariant verifier for any JAX simulator. |
| [`verify_certified_ste`](#verify_certified_ste) | function | Verify a per-switch STE operator fail-closed against smooth backward and sharp macro FD. |
| [`verify_empirical_and_certify`](#verify_empirical_and_certify) | function | Run Layer 4 empirical validation and emit a structured EpistemicCertificate. |
| [`verify_gradients`](#verify_gradients) | function | Run Layer 3 gradient-fidelity, channel-split, restoration, and JAX contract checks. |
| [`verify_gradients_directional`](#verify_gradients_directional) | function | Verify high-dimensional reverse-mode AD via K Gaussian directional two-scale probes. |
| [`verify_mads_conservation`](#verify_mads_conservation) | function | Run compile-time and multi-draw runtime Tier-0 conservation checks on a BuiltModel. |
| [`verify_mads_invariants`](#verify_mads_invariants) | function | Run compile-time and multi-draw runtime Tier-0 invariant checks on a BuiltModel. |
| [`verify_structure`](#verify_structure) | function | Run Layer 1 fail-closed structural, tiering, and provenance checks. |

## Reference

### `AppendOnlyLookLedger`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L166)

```python
AppendOnlyLookLedger(
    path: Path | None = None,
    *,
    max_looks_per_version: int = 2,
    max_looks_per_domain: int = 12,
)
```

Hash-chained append-only checking look ledger enforcing per-version and domain caps.

#### `AppendOnlyLookLedger.looks_used_for_domain`

```python
looks_used_for_domain(self, domain: str) -> int
```

Count total looks spent in `domain`.

#### `AppendOnlyLookLedger.looks_used_for_version`

```python
looks_used_for_version(self, domain: str, model_version: str) -> int
```

Count looks spent on `(domain, model_version)`.

#### `AppendOnlyLookLedger.records`

*property*

Return immutable snapshot of all spent looks.

#### `AppendOnlyLookLedger.remaining_domain_budget`

```python
remaining_domain_budget(self, domain: str) -> int
```

Return remaining checking looks available in `domain`.

#### `AppendOnlyLookLedger.spend_look`

```python
spend_look(
    self,
    *,
    domain: str,
    model_version: str,
    change_tag: ChangeTag,
    score_table: Mapping[str, float],
    version_fingerprint: str,
    data_fingerprint: str,
    required_metrics: tuple[str, ...] = (),
) -> LookRecord
```

Spend one checking look atomically, failing closed on overflow or partial tables.

#### `AppendOnlyLookLedger.verify_integrity`

```python
verify_integrity(self) -> bool
```

Verify the complete SHA-256 chain across all in-memory records.

### `BranchActivationReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L90)

```python
BranchActivationReport(activations: dict[str, float], dormant_branches: tuple[str, ...])
```

Activation fractions for conditional branches across rollouts.

| Field | Type | Default |
|---|---|---|
| `activations` | `dict[str, float]` | *required* |
| `dormant_branches` | `tuple[str, ...]` | *required* |

### `BudgetExceededError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L36)

```python
BudgetExceededError
```

Raised fail-closed when a version or domain checking look budget is exhausted.

### `CausalLevel`

*function*

```python
CausalLevel(*args, **kwargs)
```

### `CertifiedSTEReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/certified_ste.py#L36)

```python
CertifiedSTEReport(
    param_dim: int,
    smooth_layer3_passed: bool,
    forward_sharp_parity_diff: float,
    macro_cosine_with_sharp: float,
    sharp_descent_verified: bool,
    ste_vs_smooth_grad_rel_diff: float,
    jit_vmap_max_diff: float,
    boundary_zero_grad_finite: bool,
    wall_seconds: float,
    discarded_branch_grad_finite: bool = True,
)
```

Diagnostic report emitted by Layer 3 Certified STE verification.

| Field | Type | Default |
|---|---|---|
| `param_dim` | `int` | *required* |
| `smooth_layer3_passed` | `bool` | *required* |
| `forward_sharp_parity_diff` | `float` | *required* |
| `macro_cosine_with_sharp` | `float` | *required* |
| `sharp_descent_verified` | `bool` | *required* |
| `ste_vs_smooth_grad_rel_diff` | `float` | *required* |
| `jit_vmap_max_diff` | `float` | *required* |
| `boundary_zero_grad_finite` | `bool` | *required* |
| `wall_seconds` | `float` | *required* |
| `discarded_branch_grad_finite` | `bool` | `True` |

### `ChangeTag`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L22)

```python
ChangeTag(*values)
```

Reason tag required on every candidate change.

### `check_static_flow_balance`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/conservation.py#L61)

```python
check_static_flow_balance(ontology: Ontology) -> tuple[list[str], int]
```

Compile-time check that non-boundary transfer flows conserve every conserved group.

### `CheckKind`

*function*

```python
CheckKind(*args, **kwargs)
```

### `ClaimType`

*function*

```python
ClaimType(*args, **kwargs)
```

### `compute_empirical_errors`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L46)

```python
compute_empirical_errors(
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
) -> tuple[dict[str, float], list[str]]
```

Compute RMSE and MAE per series while rejecting any NaN or Inf fail-closed.

### `compute_three_stage_diagnostics`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L88)

```python
compute_three_stage_diagnostics(
    opening_predictions: Mapping[str, Any],
    untrained_predictions: Mapping[str, Any],
    trained_predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
) -> dict[str, dict[str, float]]
```

Compute fail-closed empirical diagnostics across opening, untrained, and trained stages.

### `diagnose_misfits`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/signatures.py#L75)

```python
diagnose_misfits(
    residuals: Mapping[str, float],
    register: GapRegister,
    *,
    noise_floor: float = 0.02,
    match_threshold: float = 0.55,
    rival_margin: float = 0.15,
) -> MisfitDiagnosis
```

Diagnose observed residuals against every simplified or absent element in `register`.

Fails closed on NaN/Inf residuals. Distinguishes expected missing-element gaps from
rival-confounded misfits and genuine implementation faults.

### `DiagnosisKind`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/signatures.py#L20)

```python
DiagnosisKind(*values)
```

Outcome of matching an observed residual vector against the gap register.

### `DirectionalGradientReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/directional.py#L31)

```python
DirectionalGradientReport(
    param_dim: int,
    n_probes: int,
    directional_cosine: float,
    max_rel_error: float,
    sign_flips: int,
    dead_probe_count: int,
    wrong_sign_ste_probes: int,
    jvp_vjp_max_diff: float,
    jit_vmap_max_diff: float,
    boundary_zero_grad_finite: bool,
    jl_epsilon_at_95pct: float,
    wall_seconds: float,
    discarded_branch_grad_finite: bool = True,
)
```

Structured diagnostic output of randomized directional Layer 3 verification.

| Field | Type | Default |
|---|---|---|
| `param_dim` | `int` | *required* |
| `n_probes` | `int` | *required* |
| `directional_cosine` | `float` | *required* |
| `max_rel_error` | `float` | *required* |
| `sign_flips` | `int` | *required* |
| `dead_probe_count` | `int` | *required* |
| `wrong_sign_ste_probes` | `int` | *required* |
| `jvp_vjp_max_diff` | `float` | *required* |
| `jit_vmap_max_diff` | `float` | *required* |
| `boundary_zero_grad_finite` | `bool` | *required* |
| `jl_epsilon_at_95pct` | `float` | *required* |
| `wall_seconds` | `float` | *required* |
| `discarded_branch_grad_finite` | `bool` | `True` |

### `EpistemicCertificate`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L131)

```python
EpistemicCertificate(
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    verification_passed: bool,
    validation_passed: bool,
    weighted_goal_coverage: float | None,
    goal_counts: dict[str, int],
    empirical_reliability: dict[str, float],
    tier2b_regularity_results: dict[str, bool],
    three_stage_diagnostics: dict[str, dict[str, float]],
    jacobian_well_determined: int,
    jacobian_total_params: int,
    quine_swap_sensitivity: dict[str, float],
    exact_rule_restoration_gap: dict[str, float] | None,
    dormant_branches: tuple[str, ...],
    domain_of_acceptance: dict[str, tuple[float, float]],
    code_and_data_hashes: dict[str, str],
    notes: tuple[str, ...] = (),
    result_grade: ResultGrade = 'fitted_conditional',
    claim_type: ClaimType = 'forecast',
    causal_level: CausalLevel | None = None,
    what_if_boundary: dict[str, Any] = <factory>,
    confinement_cost: dict[str, float] = <factory>,
    quine_rmse_delta: dict[str, float] = <factory>,
    quine_param_shifts: dict[str, float] = <factory>,
    tier2b_sensitivities: dict[str, float] = <factory>,
)
```

Certificate separating verification, validation, coverage, and reliability.

| Field | Type | Default |
|---|---|---|
| `domain` | `str` | *required* |
| `model_name` | `str` | *required* |
| `goal_ontology_version` | `str` | *required* |
| `verification_passed` | `bool` | *required* |
| `validation_passed` | `bool` | *required* |
| `weighted_goal_coverage` | `float | None` | *required* |
| `goal_counts` | `dict[str, int]` | *required* |
| `empirical_reliability` | `dict[str, float]` | *required* |
| `tier2b_regularity_results` | `dict[str, bool]` | *required* |
| `three_stage_diagnostics` | `dict[str, dict[str, float]]` | *required* |
| `jacobian_well_determined` | `int` | *required* |
| `jacobian_total_params` | `int` | *required* |
| `quine_swap_sensitivity` | `dict[str, float]` | *required* |
| `exact_rule_restoration_gap` | `dict[str, float] | None` | *required* |
| `dormant_branches` | `tuple[str, ...]` | *required* |
| `domain_of_acceptance` | `dict[str, tuple[float, float]]` | *required* |
| `code_and_data_hashes` | `dict[str, str]` | *required* |
| `notes` | `tuple[str, ...]` | `()` |
| `result_grade` | `ResultGrade` | `'fitted_conditional'` |
| `claim_type` | `ClaimType` | `'forecast'` |
| `causal_level` | `CausalLevel | None` | `None` |
| `what_if_boundary` | `dict[str, Any]` | *factory* |
| `confinement_cost` | `dict[str, float]` | *factory* |
| `quine_rmse_delta` | `dict[str, float]` | *factory* |
| `quine_param_shifts` | `dict[str, float]` | *factory* |
| `tier2b_sensitivities` | `dict[str, float]` | *factory* |

#### `EpistemicCertificate.to_json`

```python
to_json(self) -> str
```

Serialize certificate deterministically to JSON.

### `ExactRuleRestorationReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L98)

```python
ExactRuleRestorationReport(
    max_state_diff: float,
    objective_diff: float,
    relative_objective_diff: float,
)
```

Forward divergence between smooth surrogate and unsmoothed sharp discrete rule.

| Field | Type | Default |
|---|---|---|
| `max_state_diff` | `float` | *required* |
| `objective_diff` | `float` | *required* |
| `relative_objective_diff` | `float` | *required* |

### `extract_tier_metadata`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/structure.py#L29)

```python
extract_tier_metadata(
    ontology: Ontology,
    model: BuiltModel | None = None,
    *,
    default_bounds: Mapping[str, tuple[float, float]] | None = None,
    include_exogenous: bool = False,
) -> tuple[tuple[Tier1Entry, ...], tuple[Tier3Metadata, ...]]
```

Derive Tier1Entry and Tier3Metadata records from native Ontology and optional BuiltModel.

Infer finite parameter acceptance bounds from `default_bounds` first, then from
`ParamSpec` domains with exact finite boxes (`interval`, `integer`, `unit`).
Unbounded domains (`real`, `positive`) without `default_bounds` are omitted so
`verify_structure` refuses undeclared finite acceptance boxes fail-closed.

### `GradientFidelityReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L107)

```python
GradientFidelityReport(
    passed: bool,
    cosine_similarity: float,
    max_relative_error: float,
    sign_flips: int,
    active_coordinates: int,
    channel_metrics: dict[str, dict[str, float]],
    jit_max_diff: float,
    vmap_max_diff: float,
    boundary_grad_finite: bool,
    zero_grad_finite: bool,
    discarded_branch_grad_finite: bool,
    exact_rule_restoration: ExactRuleRestorationReport | None = None,
    branch_activations: BranchActivationReport | None = None,
    dead_threshold_coordinates: tuple[str, ...] = (),
    macro_sign_flips: int = 0,
    macro_cosine_similarity: float | None = None,
    errors: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
)
```

Layer 3 gradient-fidelity, channel-split, exact-rule restoration, and JAX contract report.

| Field | Type | Default |
|---|---|---|
| `passed` | `bool` | *required* |
| `cosine_similarity` | `float` | *required* |
| `max_relative_error` | `float` | *required* |
| `sign_flips` | `int` | *required* |
| `active_coordinates` | `int` | *required* |
| `channel_metrics` | `dict[str, dict[str, float]]` | *required* |
| `jit_max_diff` | `float` | *required* |
| `vmap_max_diff` | `float` | *required* |
| `boundary_grad_finite` | `bool` | *required* |
| `zero_grad_finite` | `bool` | *required* |
| `discarded_branch_grad_finite` | `bool` | *required* |
| `exact_rule_restoration` | `ExactRuleRestorationReport | None` | `None` |
| `branch_activations` | `BranchActivationReport | None` | `None` |
| `dead_threshold_coordinates` | `tuple[str, ...]` | `()` |
| `macro_sign_flips` | `int` | `0` |
| `macro_cosine_similarity` | `float | None` | `None` |
| `errors` | `tuple[str, ...]` | `()` |
| `warnings` | `tuple[str, ...]` | `()` |

### `GradientMode`

*function*

```python
GradientMode(*args, **kwargs)
```

### `is_finite_number`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L19)

```python
is_finite_number(value: float) -> bool
```

Return True iff value is a real finite float (rejects bool, NaN, and Inf).

### `jacobian_well_determined_count`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L205)

```python
jacobian_well_determined_count(
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    params: Mapping[str, Any],
    ratio_threshold: float = 0.1,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[int, int, npt.NDArray[np.float64]]
```

Count Jacobian singular values above ratio_threshold times the largest singular value.

When `bounds` is supplied, each parameter column is scaled by its acceptance-box width so
singular values are invariant to parameter-unit choices (outputs remain in their natural
units unless normalised by the caller).

### `LayerResult`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L76)

```python
LayerResult(
    layer: int,
    name: str,
    passed: bool,
    errors: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
    metrics: dict[str, Any] = <factory>,
    kind: CheckKind = 'verification',
    blind_spots: tuple[str, ...] = (),
)
```

Structured pass/fail verdict emitted by one verifier layer.

| Field | Type | Default |
|---|---|---|
| `layer` | `int` | *required* |
| `name` | `str` | *required* |
| `passed` | `bool` | *required* |
| `errors` | `tuple[str, ...]` | `()` |
| `warnings` | `tuple[str, ...]` | `()` |
| `metrics` | `dict[str, Any]` | *factory* |
| `kind` | `CheckKind` | `'verification'` |
| `blind_spots` | `tuple[str, ...]` | `()` |

### `LookLedgerError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L32)

```python
LookLedgerError
```

Base error for fail-closed checking look ledger and prediction-gate refusals.

### `LookRecord`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L145)

```python
LookRecord(
    look_id: int,
    timestamp_utc: str,
    domain: str,
    model_version: str,
    change_tag: ChangeTag,
    score_table: dict[str, float],
    version_fingerprint: str,
    data_fingerprint: str,
    prev_hash: str,
    entry_hash: str,
)
```

One immutable checking-data look recorded in the append-only ledger.

| Field | Type | Default |
|---|---|---|
| `look_id` | `int` | *required* |
| `timestamp_utc` | `str` | *required* |
| `domain` | `str` | *required* |
| `model_version` | `str` | *required* |
| `change_tag` | `ChangeTag` | *required* |
| `score_table` | `dict[str, float]` | *required* |
| `version_fingerprint` | `str` | *required* |
| `data_fingerprint` | `str` | *required* |
| `prev_hash` | `str` | *required* |
| `entry_hash` | `str` | *required* |

### `MisfitDiagnosis`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/signatures.py#L40)

```python
MisfitDiagnosis(
    kind: DiagnosisKind,
    best_element_id: str | None,
    scores: tuple[SignatureScore, ...],
    max_abs_residual: float,
    explanation: str,
)
```

Structured diagnosis of an observed residual vector against a GapRegister.

| Field | Type | Default |
|---|---|---|
| `kind` | `DiagnosisKind` | *required* |
| `best_element_id` | `str | None` | *required* |
| `scores` | `tuple[SignatureScore, ...]` | *required* |
| `max_abs_residual` | `float` | *required* |
| `explanation` | `str` | *required* |

### `ParamChannel`

*function*

```python
ParamChannel(*args, **kwargs)
```

### `PredictionSpec`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L44)

```python
PredictionSpec(
    metric: str,
    expected_direction: int,
    expected_magnitude: float,
    tolerance: float = 0.01,
)
```

Single pre-registered directional prediction written before executing a round.

| Field | Type | Default |
|---|---|---|
| `metric` | `str` | *required* |
| `expected_direction` | `int` | *required* |
| `expected_magnitude` | `float` | *required* |
| `tolerance` | `float` | `0.01` |

### `QuineSwapReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L35)

```python
QuineSwapReport(
    swap_name: str,
    trajectory_shift: float,
    rmse_delta: float,
    param_shift_l2: float,
    is_seed_control: bool = False,
)
```

Measured sensitivity to swapping one fixed Tier-1 auxiliary assumption and refitting.

| Field | Type | Default |
|---|---|---|
| `swap_name` | `str` | *required* |
| `trajectory_shift` | `float` | *required* |
| `rmse_delta` | `float` | *required* |
| `param_shift_l2` | `float` | *required* |
| `is_seed_control` | `bool` | `False` |

### `ResultGrade`

*function*

```python
ResultGrade(*args, **kwargs)
```

### `RoundRecord`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L331)

```python
RoundRecord(
    round_id: int,
    domain: str,
    model_version: str,
    target_element_id: str,
    change_tag: ChangeTag,
    switch_name: str,
    inner_loop_passed: bool,
    adopted: bool,
    building_loss: float,
    checking_loss: float | None,
    unseen_loss: float | None,
    weighted_coverage: float,
    scored_predictions: tuple[ScoredPrediction, ...] = <factory>,
    version_fingerprint: str = '',
    look_id: int | None = None,
    rejection_reason: str = '',
)
```

Full audit record for one candidate iterative improvement round.

| Field | Type | Default |
|---|---|---|
| `round_id` | `int` | *required* |
| `domain` | `str` | *required* |
| `model_version` | `str` | *required* |
| `target_element_id` | `str` | *required* |
| `change_tag` | `ChangeTag` | *required* |
| `switch_name` | `str` | *required* |
| `inner_loop_passed` | `bool` | *required* |
| `adopted` | `bool` | *required* |
| `building_loss` | `float` | *required* |
| `checking_loss` | `float | None` | *required* |
| `unseen_loss` | `float | None` | *required* |
| `weighted_coverage` | `float` | *required* |
| `scored_predictions` | `tuple[ScoredPrediction, ...]` | *factory* |
| `version_fingerprint` | `str` | `''` |
| `look_id` | `int | None` | `None` |
| `rejection_reason` | `str` | `''` |

### `run_four_layer_verifier`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/pipeline.py#L41)

```python
run_four_layer_verifier(
    *,
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    ontology: Ontology,
    tier1_entries: Sequence[Tier1Entry],
    tier3_metadata: Sequence[Tier3Metadata],
    params: Mapping[str, float],
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array],
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
    goal_counts: Mapping[str, int],
    code_and_data_hashes: Mapping[str, str],
    config: VerifierConfig | None = None,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    discarded_branch_params: Sequence[Mapping[str, float]] = (),
    weighted_goal_coverage: float | None = None,
    three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
    quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
    rmse_bar: float | None = None,
    require_verification: bool = False,
    tier2a_penalty_names: Sequence[str] = (),
    tier2b_metric_fns: Mapping[str, Callable[[dict[str, jax.Array]], jax.Array]] | None = None,
    quine_param_shifts: Mapping[str, float] | None = None,
    result_grade: ResultGrade = 'fitted_conditional',
    claim_type: ClaimType = 'forecast',
    causal_level: CausalLevel | None = None,
    what_if_boundary: Mapping[str, Any] | None = None,
    confinement_cost: Mapping[str, float] | None = None,
    gap_register: GapRegister | None = None,
    previous_gap_register: GapRegister | None = None,
    owner_ruling_id: str | None = None,
) -> VerifierRun
```

Execute Layers 1 through 4 and emit a structured EpistemicCertificate.

When `require_verification=True`, Layer 4 empirical scoring is blocked fail-closed
whenever Layers 1 through 3 fail.

### `run_quine_swaps`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L126)

```python
run_quine_swaps(
    tier1_entries: Sequence[Tier1Entry],
    base_params: Mapping[str, Any],
    base_predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    refit_or_eval_fn: Callable[[str, float], tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    seed_control: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, QuineSwapReport], dict[str, Mapping[str, Any]], dict[str, float]]
```

Run Quinean fixed-part swap sensitivity across Tier-1 measured_constant uncertainty bounds.

For each `Tier1Entry` with `kind == "measured_constant"` and finite ordered
`[uncertainty_low, uncertainty_high]`, calls `refit_or_eval_fn(entry.name, bound_value)`
returning `(swapped_params, swapped_predictions)` and measures direct trajectory RMSE shift,
scalar `|Delta mean_rmse|`, and parameter L2 shift `||Delta theta||_2`. Optionally scores
an independent `seed_control = (ctrl_params, ctrl_predictions)` to separate genuine Quinean
sensitivity from optimiser noise.

### `score_predictions`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L87)

```python
score_predictions(
    predictions: tuple[PredictionSpec, ...],
    observed_deltas: Mapping[str, float],
    *,
    unpredicted_threshold: float = 0.05,
) -> tuple[ScoredPrediction, ...]
```

Score pre-registered predictions and flag any large unpredicted side effects.

Refuses NaN/Inf deltas fail-closed. Never mutates or rewords the input predictions.

### `ScoredPrediction`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L76)

```python
ScoredPrediction(
    spec: PredictionSpec,
    observed_delta: float,
    direction_hit: bool,
    magnitude_within_band: bool,
    is_unpredicted_effect: bool = False,
)
```

Immutable outcome of scoring one pre-registered PredictionSpec against observed deltas.

| Field | Type | Default |
|---|---|---|
| `spec` | `PredictionSpec` | *required* |
| `observed_delta` | `float` | *required* |
| `direction_hit` | `bool` | *required* |
| `magnitude_within_band` | `bool` | *required* |
| `is_unpredicted_effect` | `bool` | `False` |

### `SignatureScore`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/signatures.py#L29)

```python
SignatureScore(
    element_id: str,
    predicted_alignment: float,
    rival_alignment: float,
    margin: float,
    active_metrics_matched: int,
)
```

Alignment score of one goal element's predicted and rival signatures.

| Field | Type | Default |
|---|---|---|
| `element_id` | `str` | *required* |
| `predicted_alignment` | `float` | *required* |
| `rival_alignment` | `float` | *required* |
| `margin` | `float` | *required* |
| `active_metrics_matched` | `int` | *required* |

### `TamperDetectedError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/look_ledger.py#L40)

```python
TamperDetectedError
```

Raised fail-closed when the append-only SHA-256 hash chain does not verify.

### `Tier1Entry`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L48)

```python
Tier1Entry(
    name: str,
    kind: Tier1Kind,
    unit: str,
    source: str,
    value: float | None = None,
    uncertainty_low: float | None = None,
    uncertainty_high: float | None = None,
    validity_start: str = '',
    validity_end: str = '',
    regime: str = '',
)
```

Three-way Tier-1 declaration separating enacted rules, measured constants, and inputs.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `kind` | `Tier1Kind` | *required* |
| `unit` | `str` | *required* |
| `source` | `str` | *required* |
| `value` | `float | None` | `None` |
| `uncertainty_low` | `float | None` | `None` |
| `uncertainty_high` | `float | None` | `None` |
| `validity_start` | `str` | `''` |
| `validity_end` | `str` | `''` |
| `regime` | `str` | `''` |

### `Tier1Kind`

*function*

```python
Tier1Kind(*args, **kwargs)
```

### `Tier3Metadata`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L64)

```python
Tier3Metadata(
    mechanism: str,
    parameter_names: tuple[str, ...],
    joining_rule: str,
    idealisations: tuple[str, ...],
    domain_of_acceptance: dict[str, tuple[float, float]],
    channel: ParamChannel = 'continuous',
)
```

Declared joining rules, idealisations, channel, and acceptance bounds for a Tier-3 rule.

| Field | Type | Default |
|---|---|---|
| `mechanism` | `str` | *required* |
| `parameter_names` | `tuple[str, ...]` | *required* |
| `joining_rule` | `str` | *required* |
| `idealisations` | `tuple[str, ...]` | *required* |
| `domain_of_acceptance` | `dict[str, tuple[float, float]]` | *required* |
| `channel` | `ParamChannel` | `'continuous'` |

### `VerifierConfig`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/types.py#L26)

```python
VerifierConfig(
    conservation_tol: float = 1e-12,
    fd_eps: float = 1e-06,
    fd_cosine_min: float = 0.99999,
    fd_rel_tol: float = 1e-05,
    fd_active_threshold: float = 1e-06,
    check_macro_fd: bool = True,
    fd_macro_eps: float = 0.02,
    fd_macro_active_threshold: float = 1e-06,
    fd_macro_dead_ratio: float = 1e-06,
    vmap_jit_tol: float = 1e-12,
    n_conservation_draws: int = 8,
    declared_slope_departures: tuple[str, ...] = (),
    seed: int = 0,
    gradient_mode: GradientMode = 'auto',
    directional_param_threshold: int = 200,
    directional_n_probes: int = 64,
)
```

Numerical thresholds for the four-layer conserving simulator verifier.

| Field | Type | Default |
|---|---|---|
| `conservation_tol` | `float` | `1e-12` |
| `fd_eps` | `float` | `1e-06` |
| `fd_cosine_min` | `float` | `0.99999` |
| `fd_rel_tol` | `float` | `1e-05` |
| `fd_active_threshold` | `float` | `1e-06` |
| `check_macro_fd` | `bool` | `True` |
| `fd_macro_eps` | `float` | `0.02` |
| `fd_macro_active_threshold` | `float` | `1e-06` |
| `fd_macro_dead_ratio` | `float` | `1e-06` |
| `vmap_jit_tol` | `float` | `1e-12` |
| `n_conservation_draws` | `int` | `8` |
| `declared_slope_departures` | `tuple[str, ...]` | `()` |
| `seed` | `int` | `0` |
| `gradient_mode` | `GradientMode` | `'auto'` |
| `directional_param_threshold` | `int` | `200` |
| `directional_n_probes` | `int` | `64` |

### `VerifierRun`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/pipeline.py#L30)

```python
VerifierRun(
    verification_passed: bool,
    validation_passed: bool,
    layers: tuple[LayerResult, ...],
    gradient_report: GradientFidelityReport | None,
    certificate: EpistemicCertificate,
)
```

Complete result of running the four-layer verifier stack.

| Field | Type | Default |
|---|---|---|
| `verification_passed` | `bool` | *required* |
| `validation_passed` | `bool` | *required* |
| `layers` | `tuple[LayerResult, ...]` | *required* |
| `gradient_report` | `GradientFidelityReport | None` | *required* |
| `certificate` | `EpistemicCertificate` | *required* |

### `verify_callable_conservation`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/conservation.py#L170)

```python
verify_callable_conservation(
    ontology: Ontology,
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    base_params: Mapping[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
) -> LayerResult
```

Run compile-time and multi-draw runtime Tier-0 conservation checks on any JAX simulator.

The residual callable returns a mapping of named Tier-0 residual arrays across all timesteps
(every entry must be identically zero within the configured conservation tolerance).
The optional non-negative callable returns named stock or concentration arrays that must
remain non-negative within the conservation tolerance at every step.

### `verify_callable_invariants`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/conservation.py#L353)

```python
verify_callable_invariants(
    ontology: Ontology,
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    base_params: Mapping[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
) -> LayerResult
```

Domain-general Tier-0 invariant verifier for any JAX simulator.

### `verify_certified_ste`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/certified_ste.py#L52)

```python
verify_certified_ste(
    smooth_objective_fn: Callable[[Any], jax.Array],
    ste_objective_fn: Callable[[Any], jax.Array],
    sharp_objective_fn: Callable[[Any], jax.Array],
    theta: jax.Array | npt.NDArray[np.float64] | Mapping[str, Any],
    bounds: tuple[float, float] | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | Mapping[str, tuple[float, float]],
    config: VerifierConfig | None = None,
    *,
    n_probes: int = 32,
    seed: int = 0,
    macro_step_scale: float = 0.05,
    min_macro_cosine: float = 0.1,
    discarded_branch_params: Sequence[Any] = (),
) -> tuple[LayerResult, CertifiedSTEReport]
```

Verify a per-switch STE operator fail-closed against smooth backward and sharp macro FD.

Supports both flat 1-D arrays and named pytree parameter mappings.

### `verify_empirical_and_certify`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/empirical.py#L247)

```python
verify_empirical_and_certify(
    *,
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    verification_passed: bool,
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    params: Mapping[str, Any],
    domain_of_acceptance: Mapping[str, tuple[float, float]],
    goal_counts: Mapping[str, int],
    weighted_goal_coverage: float | None,
    gradient_report: GradientFidelityReport | None,
    code_and_data_hashes: Mapping[str, str],
    three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
    quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
    rmse_bar: float | None = None,
    tier2a_penalty_names: Sequence[str] = (),
    ontology: Ontology | None = None,
    tier2b_metric_fns: Mapping[str, Callable[[dict[str, jax.Array]], jax.Array]] | None = None,
    quine_param_shifts: Mapping[str, float] | None = None,
    result_grade: ResultGrade = 'fitted_conditional',
    claim_type: ClaimType = 'forecast',
    causal_level: CausalLevel | None = None,
    what_if_boundary: Mapping[str, Any] | None = None,
    confinement_cost: Mapping[str, float] | None = None,
    gap_register: GapRegister | None = None,
    previous_gap_register: GapRegister | None = None,
    owner_ruling_id: str | None = None,
) -> tuple[LayerResult, EpistemicCertificate]
```

Run Layer 4 empirical validation and emit a structured EpistemicCertificate.

### `verify_gradients`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/gradients.py#L155)

```python
verify_gradients(
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array],
    params: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    config: VerifierConfig,
    param_channels: Mapping[str, ParamChannel] | None = None,
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    discarded_branch_params: Sequence[Mapping[str, float]] = (),
) -> tuple[LayerResult, GradientFidelityReport]
```

Run Layer 3 gradient-fidelity, channel-split, restoration, and JAX contract checks.

### `verify_gradients_directional`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/directional.py#L190)

```python
verify_gradients_directional(
    objective_fn: Callable[[Any], jax.Array],
    theta: jax.Array | npt.NDArray[np.float64] | Mapping[str, Any],
    bounds: tuple[float, float] | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | Mapping[str, tuple[float, float]],
    config: VerifierConfig | None = None,
    *,
    n_probes: int = 64,
    seed: int = 0,
    macro_step_scale: float = 0.02,
    check_macro_fd: bool | None = None,
    discarded_branch_params: Sequence[Any] = (),
) -> tuple[LayerResult, DirectionalGradientReport]
```

Verify high-dimensional reverse-mode AD via K Gaussian directional two-scale probes.

Uses Gaussian probes `z_k ~ N(0, I_P)` normalised to unit rays `u_k = z_k / ||z_k||`
for local finite differences and dimension-invariant macro perturbations `h_k = h * sqrt(P)`
clamped strictly inside `[lo, hi]`. Accepts either a flat 1-D vector or a named pytree
mapping (including vector/matrix leaves such as neural Tier-3 weights).

### `verify_mads_conservation`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/conservation.py#L86)

```python
verify_mads_conservation(
    model: BuiltModel,
    base_params: Mapping[str, Any],
    opening_state: dict[str, Any],
    statics: dict[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    steps: int,
    config: VerifierConfig,
    inputs: Mapping[str, Mapping[str, Any]] | None = None,
    dates: Sequence[str] | None = None,
) -> LayerResult
```

Run compile-time and multi-draw runtime Tier-0 conservation checks on a BuiltModel.

### `verify_mads_invariants`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/conservation.py#L243)

```python
verify_mads_invariants(
    model: BuiltModel,
    base_params: Mapping[str, Any],
    opening_state: dict[str, Any],
    statics: dict[str, Any],
    bounds: Mapping[str, tuple[float, float]],
    steps: int,
    config: VerifierConfig,
    inputs: Mapping[str, Mapping[str, Any]] | None = None,
    dates: Sequence[str] | None = None,
    invariant_residual_fn: Callable[[dict[str, Any], Trajectory], Mapping[str, jax.Array]] | None = None,
) -> LayerResult
```

Run compile-time and multi-draw runtime Tier-0 invariant checks on a BuiltModel.

Verifies every conserved stock or group declared in the ontology AND any domain-specific
Tier-0 constitutive invariants (such as exclusive-choice ballot simplexes or chamber tally
identities) returned by `invariant_residual_fn(final_state, trajectory)`.

### `verify_structure`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/verifier/structure.py#L105)

```python
verify_structure(
    ontology: Ontology,
    tier1_entries: Sequence[Tier1Entry],
    tier3_metadata: Sequence[Tier3Metadata],
    default_params: Mapping[str, Any] | None = None,
) -> LayerResult
```

Run Layer 1 fail-closed structural, tiering, and provenance checks.

Checks:
1. All ontology.issues() errors block acceptance.
2. Three-way Tier-1 split: enacted rules require validity dates and regime;
   measured constants require unit, source, and finite ordered uncertainty intervals;
   dated inputs require unit and source.
3. Process-based tiering: every declared Tier-3 mechanism has explicit joining_rule,
   non-empty idealisations, finite ordered domain_of_acceptance bounds for every
   parameter, valid channel, and zero parameter overlap with Tier-1 names.
