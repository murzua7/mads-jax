# Compiler: `mads_jax.compiler`

Declarative conserving simulator compiler gating Layers 1 through 3.

Declarative conserving simulator compiler gating Layers 1 through 3.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`CompilationError`](#compilationerror) | class | Raised fail-closed when a candidate simulator fails Layer 1, 2, or 3 compile checks. |
| [`CompiledSimulator`](#compiledsimulator) | class | Immutable JIT-compiled conserving simulator certified through Layers 1 to 3. |
| [`CompileReport`](#compilereport) | dataclass | Compile-time verification artifact attached to every CompiledSimulator. |
| [`ConservingCompiler`](#conservingcompiler) | class | Fail-closed compiler gating Layers 1 (structure), 2 (Tier 0), and 3 (gradients). |
| [`SimulatorSpec`](#simulatorspec) | dataclass | Declarative input to ConservingCompiler bundling ontology, tiers, and JAX callables. |

## Reference

### `CompilationError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/compiler/spec.py#L19)

```python
CompilationError(message: str, failed_layers: tuple[LayerResult, ...] = ())
```

Raised fail-closed when a candidate simulator fails Layer 1, 2, or 3 compile checks.

### `CompiledSimulator`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/compiler/conserving_compiler.py#L46)

```python
CompiledSimulator(
    spec: SimulatorSpec,
    report: CompileReport,
    bounds: dict[str, tuple[float, float]],
)
```

Immutable JIT-compiled conserving simulator certified through Layers 1 to 3.

#### `CompiledSimulator.bounds`

*property*

Return a defensive copy of declared parameter acceptance bounds.

#### `CompiledSimulator.compile_report`

*property*

Return the compile-time Layer 1 through 3 verification report.

#### `CompiledSimulator.grad`

```python
grad(self, params: Mapping[str, Any]) -> dict[str, jax.Array]
```

Evaluate certified reverse-mode gradient in float64.

#### `CompiledSimulator.objective`

```python
objective(self, params: Mapping[str, Any]) -> jax.Array
```

Evaluate JIT-compiled scalar objective in float64.

#### `CompiledSimulator.outputs`

```python
outputs(self, params: Mapping[str, Any]) -> Any
```

Evaluate JIT-compiled simulator outputs in float64.

#### `CompiledSimulator.spec`

*property*

Return the declarative specification compiled into this simulator.

#### `CompiledSimulator.validate_and_certify`

```python
validate_and_certify(
    self,
    *,
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
    params: Mapping[str, Any] | None = None,
    weighted_goal_coverage: float | None = None,
    three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
    quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
    rmse_bar: float | None = None,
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
) -> tuple[LayerResult, EpistemicCertificate]
```

Run Layer 4 external empirical validation and emit an EpistemicCertificate.

#### `CompiledSimulator.vmap_objective`

```python
vmap_objective(self, batched_params: Mapping[str, jax.Array]) -> jax.Array
```

Evaluate vectorized batched objective across parameter ensembles.

### `CompileReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/compiler/conserving_compiler.py#L36)

```python
CompileReport(
    spec_sha256: str,
    layers: tuple[LayerResult, LayerResult, LayerResult],
    gradient_report: GradientFidelityReport | None,
    directional_report: DirectionalGradientReport | None = None,
)
```

Compile-time verification artifact attached to every CompiledSimulator.

| Field | Type | Default |
|---|---|---|
| `spec_sha256` | `str` | *required* |
| `layers` | `tuple[LayerResult, LayerResult, LayerResult]` | *required* |
| `gradient_report` | `GradientFidelityReport | None` | *required* |
| `directional_report` | `DirectionalGradientReport | None` | `None` |

### `ConservingCompiler`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/compiler/conserving_compiler.py#L159)

```python
ConservingCompiler(
    config: VerifierConfig | None = None,
    *,
    gradient_mode: GradientMode | None = None,
)
```

Fail-closed compiler gating Layers 1 (structure), 2 (Tier 0), and 3 (gradients).

#### `ConservingCompiler.compile`

```python
compile(self, spec: SimulatorSpec) -> CompiledSimulator
```

Compile a declarative SimulatorSpec; raise CompilationError if any check fails.

### `SimulatorSpec`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/compiler/spec.py#L27)

```python
SimulatorSpec(
    domain: str,
    model_name: str,
    goal_ontology_version: str,
    ontology: Ontology,
    tier1_entries: tuple[Tier1Entry, ...],
    tier3_metadata: tuple[Tier3Metadata, ...],
    default_params: Mapping[str, Any],
    residual_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]],
    objective_fn: Callable[[dict[str, jax.Array]], jax.Array],
    outputs_fn: Callable[[dict[str, jax.Array]], Any],
    goal_counts: dict[str, int],
    nonnegative_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    sharp_objective_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    smooth_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    sharp_trajectory_fn: Callable[[dict[str, jax.Array]], jax.Array] | None = None,
    branch_probe_fn: Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None = None,
    discarded_branch_params: Sequence[Mapping[str, Any]] = (),
    extra_hashes: dict[str, str] = <factory>,
    gap_register: GapRegister | None = None,
)
```

Declarative input to ConservingCompiler bundling ontology, tiers, and JAX callables.

| Field | Type | Default |
|---|---|---|
| `domain` | `str` | *required* |
| `model_name` | `str` | *required* |
| `goal_ontology_version` | `str` | *required* |
| `ontology` | `Ontology` | *required* |
| `tier1_entries` | `tuple[Tier1Entry, ...]` | *required* |
| `tier3_metadata` | `tuple[Tier3Metadata, ...]` | *required* |
| `default_params` | `Mapping[str, Any]` | *required* |
| `residual_fn` | `Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]]` | *required* |
| `objective_fn` | `Callable[[dict[str, jax.Array]], jax.Array]` | *required* |
| `outputs_fn` | `Callable[[dict[str, jax.Array]], Any]` | *required* |
| `goal_counts` | `dict[str, int]` | *required* |
| `nonnegative_fn` | `Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None` | `None` |
| `sharp_objective_fn` | `Callable[[dict[str, jax.Array]], jax.Array] | None` | `None` |
| `smooth_trajectory_fn` | `Callable[[dict[str, jax.Array]], jax.Array] | None` | `None` |
| `sharp_trajectory_fn` | `Callable[[dict[str, jax.Array]], jax.Array] | None` | `None` |
| `branch_probe_fn` | `Callable[[dict[str, jax.Array]], Mapping[str, jax.Array]] | None` | `None` |
| `discarded_branch_params` | `Sequence[Mapping[str, Any]]` | `()` |
| `extra_hashes` | `dict[str, str]` | *factory* |
| `gap_register` | `GapRegister | None` | `None` |

#### `SimulatorSpec.spec_sha256`

```python
spec_sha256(self) -> str
```

Deterministic SHA-256 fingerprint of declarative ontology, tier metadata, and params.
