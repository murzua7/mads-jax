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
| [`channel_identifiability`](#channel_identifiability) | function | Compare aggregate and channel-split Jacobians to detect cancelling opposing channels. |
| [`ChannelIdentifiability`](#channelidentifiability) | dataclass | Aggregate and per-channel identifiability reports flagging opposing-channel cancellation. |
| [`check_claims`](#check_claims) | function | Every claim of the model's ontology, read at sampled states along a trajectory. |
| [`check_tier2_disjointness`](#check_tier2_disjointness) | function | Verify Tier-2a soft penalties and Tier-2b held-out targets are strictly disjoint. |
| [`ClaimResult`](#claimresult) | dataclass | ClaimResult(claim: 'str', sign: 'str', smooth_agree: 'float', exact_agree: 'float', unknown: 'int', samples: 'int', decided: 'int', exact_unknown: 'int', note: 'str' = 'total derivative: indirect paths included'). |
| [`Identifiability`](#identifiability) | dataclass | Identifiability(singular_values: 'np.ndarray[Any, np.dtype[np.float64]]', above_tenth: 'int', names: 'list[str]', weak: 'list[list[tuple[str, float]]]', mechanisms: 'dict[str, str]', scaled: 'bool' = False). |
| [`identifiability`](#identifiability) | function | Singular values of d outputs / d params, and the weakest directions by parameter name. |
| [`linked_regularities`](#linked_regularities) | function | The regularities that name an observation the model implements. |
| [`model_mechanisms`](#model_mechanisms) | function | Each parameter's mechanism (or institution), for the identifiability report. |
| [`PARTIAL`](#partial) | constant |  |
| [`regularity_sensitivity`](#regularity_sensitivity) | function | Compute reverse-mode gradient sensitivity of a regularity metric w.r.t. |
| [`RegularitySensitivity`](#regularitysensitivity) | dataclass | Gradient sensitivity of a Tier-2 regularity with respect to Tier-3 parameters. |
| [`SATISFIED`](#satisfied) | constant |  |
| [`Scan`](#scan) | dataclass | The C0 scan of one function: what the audit would find on its differentiated path. |
| [`scan_function`](#scan_function) | function | Run the audit's C0 scan over `fn(*args)`, with every output live. |
| [`ThreeStageResult`](#threestageresult) | dataclass | Three-stage Tier-2b diagnostic across opening, untrained rollout, and trained rollout. |
| [`validate`](#validate) | function | Each held-out Tier-2b regularity's observation summarised over `trajectory`. |
| [`validate_three_stage`](#validate_three_stage) | function | Evaluate every held-out Tier-2b regularity at opening, untrained, and trained stages. |
| [`ValidationResult`](#validationresult) | dataclass | ValidationResult(regularity: 'str', observation: 'str', summary: 'str', reference: 'float', value: 'float', gap: 'float'). |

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

### `check_claims`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L99)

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

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/audit/claims.py#L47)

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
