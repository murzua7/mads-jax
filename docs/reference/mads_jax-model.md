# Model: `mads_jax.model`

Build a simulator against its ontology.

The model builder: phase code attached to an ontology and checked against it at build time.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`BuildReport`](#buildreport) | dataclass | What the build found that is not an error. |
| [`BuiltModel`](#builtmodel) | dataclass | A frozen model: its ontology, layout, templates, parameters and checked phases. |
| [`make_view`](#make_view) | function | A read view in which each `rel.<name>` read is an Edges object over its edge arrays. |
| [`Model`](#model) | class | Collects phase code, parameters, aggregates and observations for one ontology. |
| [`ParamSpec`](#paramspec) | dataclass | One parameter: what it belongs to, its domain, its starting value and how it trains. |
| [`Phase`](#phase) | dataclass | One closure of one mechanism, as the step runs it. |
| [`Readout`](#readout) | dataclass | An aggregate (carried to the next step) or an observation (saved each step). |
| [`ReadView`](#readview) | class | What a phase sees: its declared reads, its random key and the step index. |

## Reference

### `BuildReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L191)

```python
BuildReport(
    warnings: list[str] = <factory>,
    unused_reads: dict[str, list[str]] = <factory>,
    statistic_reads: list[StatisticRead] = <factory>,
    signal_reads: list[SignalRead] = <factory>,
)
```

What the build found that is not an error.

| Field | Type | Default |
|---|---|---|
| `warnings` | `list[str]` | *factory* |
| `unused_reads` | `dict[str, list[str]]` | *factory* |
| `statistic_reads` | `list[StatisticRead]` | *factory* |
| `signal_reads` | `list[SignalRead]` | *factory* |

### `BuiltModel`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L785)

```python
BuiltModel(
    ontology: Ontology,
    layout: Layout,
    templates: Mapping[str, Template],
    params: Mapping[str, ParamSpec],
    steps: tuple[tuple[str, tuple[Phase, ...], str], ...],
    aggregates: tuple[Readout, ...],
    observations: tuple[Readout, ...],
    read_shapes: Mapping[str, Any],
    report: BuildReport,
    ontology_hash: str,
    config_hash: str,
    train_temperatures: bool = False,
    exits: Mapping[str, tuple[str, ...]] = <factory>,
    observation_shapes: Mapping[str, tuple[int, ...]] = <factory>,
    carry: tuple[str, ...] = (),
)
```

A frozen model: its ontology, layout, templates, parameters and checked phases.

| Field | Type | Default |
|---|---|---|
| `ontology` | `Ontology` | *required* |
| `layout` | `Layout` | *required* |
| `templates` | `Mapping[str, Template]` | *required* |
| `params` | `Mapping[str, ParamSpec]` | *required* |
| `steps` | `tuple[tuple[str, tuple[Phase, ...], str], ...]` | *required* |
| `aggregates` | `tuple[Readout, ...]` | *required* |
| `observations` | `tuple[Readout, ...]` | *required* |
| `read_shapes` | `Mapping[str, Any]` | *required* |
| `report` | `BuildReport` | *required* |
| `ontology_hash` | `str` | *required* |
| `config_hash` | `str` | *required* |
| `train_temperatures` | `bool` | `False` |
| `exits` | `Mapping[str, tuple[str, ...]]` | *factory* |
| `observation_shapes` | `Mapping[str, tuple[int, ...]]` | *factory* |
| `carry` | `tuple[str, ...]` | `()` |

#### `BuiltModel.hash`

*property*

Identifies the ontology and the configuration together.

#### `BuiltModel.init_params`

```python
init_params(self) -> dict[str, Array]
```

Every parameter's raw starting value.

#### `BuiltModel.merge`

```python
merge(self, *parts: Mapping[str, Array]) -> dict[str, Array]
```

Join raw parameter sets back into one.

#### `BuiltModel.opening_inputs`

*property*

Carried observations that lag an observation: their opening values depend on the step
before the opening, so the opening state alone cannot give them.

#### `BuiltModel.search_bounds`

```python
search_bounds(self) -> tuple[tuple[str, int, int], ...]
```

The integer searched parameters and their bounds.

#### `BuiltModel.search_options`

```python
search_options(self) -> tuple[tuple[str, int], ...]
```

The categorical searched parameters and their numbers of options.

#### `BuiltModel.split`

```python
split(
    self,
    raw: Mapping[str, Array],
) -> tuple[dict[str, Array], dict[str, Array], dict[str, Array]]
```

(gradient set, searched set, held set) of raw parameters.

#### `BuiltModel.values`

```python
values(self, raw: Mapping[str, Array]) -> dict[str, Array]
```

Every parameter's value from its raw coordinate.

#### `BuiltModel.zeros`

```python
zeros(self) -> tuple[State, State]
```

### `make_view`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L763)

```python
make_view(
    owner: str,
    reads: Mapping[str, Any],
    key: Any,
    t: Any,
    layout: Layout,
) -> ReadView
```

A read view in which each `rel.<name>` read is an Edges object over its edge arrays.

### `Model`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L204)

```python
Model(onto: Ontology, train_temperatures: bool = False)
```

Collects phase code, parameters, aggregates and observations for one ontology.

#### `Model.aggregate`

```python
aggregate(self, name: str, fn: Callable[[Any], Array], reads: Iterable[str]) -> None
```

Declare a quantity computed at the end of each step and read by phases next step.

#### `Model.allowed_outputs`

```python
allowed_outputs(self, mech: str) -> dict[str, Any]
```

The outputs a closure of `mech` may return, with their shapes. A flow along a
pooled relation returns its two margins, so its entry is `Margins(paid shape,
received shape)`.

#### `Model.build`

```python
build(self, select: Mapping[str, str] | None = None) -> BuiltModel
```

Check every declaration against the ontology and the jaxprs, and freeze the model.

#### `Model.exit_stocks`

```python
exit_stocks(self, agent_type: str) -> tuple[str, ...]
```

The conserved and financial stocks of an agent type, which leaving agents must settle.

#### `Model.implements`

```python
implements(
    self,
    mechanism: str,
    closure: str | None = None,
    reads: Iterable[str] = (),
    previous_step: Iterable[str] = (),
) -> Callable[[PhaseFn], PhaseFn]
```

Attach a function as one closure of a mechanism. `previous_step` names the signals
among `reads` that the closure reads at last step's value: those its own mechanism
writes, and those a mechanism later in the step writes.

#### `Model.observe`

```python
observe(self, name: str, fn: Callable[[Any], Array]) -> None
```

Implement an observation map of the ontology, reading its declared reads.

#### `Model.param`

```python
param(
    self,
    name: str,
    init: Any,
    domain: str = 'real',
    lo: float | None = None,
    hi: float | None = None,
    options: int | None = None,
    mechanism: str | None = None,
    institution: str | None = None,
    temperature: bool = False,
    train: str | None = None,
) -> ParamSpec
```

Declare a parameter. Its tier, and so whether it may train, follows its owner.

#### `Model.shape`

```python
shape(self, path: str, shape: tuple[int, ...]) -> None
```

The per-step shape of an institution or exogenous input (scalar by default).

### `ParamSpec`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/params.py#L47)

```python
ParamSpec(
    name: str,
    init: Any,
    domain: str = 'real',
    lo: float | None = None,
    hi: float | None = None,
    options: int | None = None,
    mechanism: str | None = None,
    institution: str | None = None,
    temperature: bool = False,
    train: str = 'gradient',
)
```

One parameter: what it belongs to, its domain, its starting value and how it trains.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `init` | `Any` | *required* |
| `domain` | `str` | `'real'` |
| `lo` | `float | None` | `None` |
| `hi` | `float | None` | `None` |
| `options` | `int | None` | `None` |
| `mechanism` | `str | None` | `None` |
| `institution` | `str | None` | `None` |
| `temperature` | `bool` | `False` |
| `train` | `str` | `'gradient'` |

#### `ParamSpec.check`

```python
check(self) -> None
```

Refuse an inconsistent specification, with the reason.

#### `ParamSpec.digest`

```python
digest(self) -> str
```

Every field of the specification exactly: each array-valued field (the start, and a bound
or an option table given per element) by its bytes, number type and shape, in its own type,
so an integer start keeps every digit and an integer and an equal float differ. The model's
hash reads this rather than the printed form, which numpy shortens for an array of more than
1,000 values. The digest is strict: minus zero and zero differ. A field of Python objects,
whose bytes are memory addresses, is refused by name.

#### `ParamSpec.discrete`

*property*

#### `ParamSpec.raw_init`

```python
raw_init(self) -> Array
```

The raw coordinate of the initial value.

#### `ParamSpec.value`

```python
value(self, raw: Array) -> Array
```

The parameter's value from its raw coordinate. Differentiable for continuous domains.

### `Phase`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L119)

```python
Phase(
    mechanism: str,
    closure: str,
    reads: tuple[str, ...],
    fn: PhaseFn,
    previous_step: tuple[str, ...] = (),
)
```

One closure of one mechanism, as the step runs it.

| Field | Type | Default |
|---|---|---|
| `mechanism` | `str` | *required* |
| `closure` | `str` | *required* |
| `reads` | `tuple[str, ...]` | *required* |
| `fn` | `PhaseFn` | *required* |
| `previous_step` | `tuple[str, ...]` | `()` |

#### `Phase.label`

*property*

### `Readout`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L135)

```python
Readout(name: str, reads: tuple[str, ...], fn: Callable[[Any], Array])
```

An aggregate (carried to the next step) or an observation (saved each step).

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `reads` | `tuple[str, ...]` | *required* |
| `fn` | `Callable[[Any], Array]` | *required* |

### `ReadView`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/model/builder.py#L99)

```python
ReadView(owner: str, reads: Mapping[str, Any], key: Any, t: Any)
```

What a phase sees: its declared reads, its random key and the step index.
