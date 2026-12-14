# Layout: `mads_jax.core`

The state's arrays, generated from an ontology.

The fixed state layout a model inherits from its ontology.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`ACTIVE`](#active) | constant |  |
| [`ALIVE`](#alive) | constant |  |
| [`DST`](#dst) | constant |  |
| [`Field`](#field) | dataclass | One array of the state or the statics. |
| [`Layout`](#layout) | dataclass | Every array a model built from one ontology holds, with its shape and kind. |
| [`SRC`](#src) | constant |  |
| [`State`](#state) | function | dict() -> new empty dictionary dict(mapping) -> new dictionary initialized from a mapping object's     (key, value) pairs dict(iterable) -> new dictionary initialized as if via:     d = {}     for k, v in iterable:         d[k] = v dict(**kwargs) -> new dictionary initialized with the name=value pairs     in the keyword argument list. |
| [`WEIGHT`](#weight) | constant |  |

## Reference

### `ACTIVE`

*constant*

```python
ACTIVE = 'active'
```

### `ALIVE`

*constant*

```python
ALIVE = 'alive'
```

### `DST`

*constant*

```python
DST = 'dst'
```

### `Field`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/core/layout.py#L44)

```python
Field(section: str, holder: str, name: str, kind: str, shape: tuple[int, ...])
```

One array of the state or the statics.

| Field | Type | Default |
|---|---|---|
| `section` | `str` | *required* |
| `holder` | `str` | *required* |
| `name` | `str` | *required* |
| `kind` | `str` | *required* |
| `shape` | `tuple[int, ...]` | *required* |

#### `Field.path`

*property*

### `Layout`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/core/layout.py#L59)

```python
Layout(
    ontology_hash: str,
    capacities: dict[str, int],
    relations: dict[str, tuple[str, str]],
    fields: tuple[Field, ...],
    instruments: dict[str, tuple[tuple[str, str, str], ...]],
    groups: dict[str, tuple[tuple[str, str], ...]],
    openings: dict[str, int] = <factory>,
    pooled: dict[str, tuple[str, str]] = <factory>,
)
```

Every array a model built from one ontology holds, with its shape and kind.

| Field | Type | Default |
|---|---|---|
| `ontology_hash` | `str` | *required* |
| `capacities` | `dict[str, int]` | *required* |
| `relations` | `dict[str, tuple[str, str]]` | *required* |
| `fields` | `tuple[Field, ...]` | *required* |
| `instruments` | `dict[str, tuple[tuple[str, str, str], ...]]` | *required* |
| `groups` | `dict[str, tuple[tuple[str, str], ...]]` | *required* |
| `openings` | `dict[str, int]` | *factory* |
| `pooled` | `dict[str, tuple[str, str]]` | *factory* |

#### `Layout.carried`

```python
carried(self) -> tuple[Field, ...]
```

Fields in the differentiable state.

#### `Layout.field`

```python
field(self, section: str, path: str) -> Field
```

#### `Layout.fixed`

```python
fixed(self) -> tuple[Field, ...]
```

Fields in the statics.

#### `Layout.from_ontology`

```python
from_ontology(onto: Ontology) -> Layout
```

The layout of a checked ontology. Raises OntologyError if the ontology has errors.

#### `Layout.validate`

```python
validate(self, state: State, statics: State, allow_float32: bool = False) -> None
```

Raise BuildError naming every array that is missing, extra, of the wrong shape or
precision, or a mask holding anything but 0.0 and 1.0. Reads concrete values, so call
it on a state outside a compiled function.

#### `Layout.validate_indices`

```python
validate_indices(self, statics: State) -> None
```

Raise BuildError if any edge's endpoint index lies outside its agent type.

#### `Layout.zeros`

```python
zeros(self, allow_float32: bool = False) -> tuple[State, State]
```

A state and statics of the right shapes. Indices and values start at 0, and masks at
1, except that a type with turnover has only its first `opening_count` slots alive.

### `SRC`

*constant*

```python
SRC = 'src'
```

### `State`

*function*

```python
State(*args, **kwargs)
```

dict() -> new empty dictionary
dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

### `WEIGHT`

*constant*

```python
WEIGHT = 'weight'
```
