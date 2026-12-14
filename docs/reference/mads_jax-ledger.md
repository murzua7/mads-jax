# Ledger: `mads_jax.ledger`

Double-entry posting and conserved totals.

Posting templates, the functional ledger, and conserved totals with their rounding bound.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`compile_templates`](#compile_templates) | function | One template per flow. |
| [`journal_keys`](#journal_keys) | function | The journal's keys for one flow: those `post` writes when the flow is posted, and those a roll opens at zero each step, so that a flow no closure posts reads zero under the same keys. |
| [`Leg`](#leg) | dataclass | One coefficient on one array. |
| [`magnitudes`](#magnitudes) | function | For each total: the sum of absolute values it adds up, and the number of elements. |
| [`margin_imbalances`](#margin_imbalances) | function | For each pooled flow the journal records, its imbalance against the rounding bound. |
| [`MarginImbalance`](#marginimbalance) | dataclass | One pooled flow's largest imbalance in a journal, and the rounding bound at that point. |
| [`Margins`](#margins) | class | What each source of a pooled flow pays and what each destination receives. |
| [`post`](#post) | function | Apply every flow in `amounts`. |
| [`residuals`](#residuals) | function | For each conserved total: (change from `before` to `after`, rounding bound). |
| [`rounding_bound`](#rounding_bound) | function | The largest change of a conserved total that rounding alone can explain. |
| [`Template`](#template) | dataclass | A compiled flow: where its amount lives and which arrays its legs post to. |
| [`totals`](#totals) | function | `instrument:<name>` (assets minus liabilities) and `group:<name>` (sum of members). |
| [`UNIT_ROUNDOFF`](#unit_roundoff) | constant |  |

## Reference

### `compile_templates`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/templates.py#L54)

```python
compile_templates(onto: Ontology, layout: Layout) -> dict[str, Template]
```

One template per flow. Raises OntologyError if the ontology fails its checks.

### `journal_keys`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/post.py#L71)

```python
journal_keys(flow: str, template: Template) -> tuple[str, ...]
```

The journal's keys for one flow: those `post` writes when the flow is posted, and those
a roll opens at zero each step, so that a flow no closure posts reads zero under the same
keys.

### `Leg`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/templates.py#L24)

```python
Leg(target: str, section: str, holder: str, quantity: str, coef: float)
```

One coefficient on one array. `target` is self, src, dst or edge.

| Field | Type | Default |
|---|---|---|
| `target` | `str` | *required* |
| `section` | `str` | *required* |
| `holder` | `str` | *required* |
| `quantity` | `str` | *required* |
| `coef` | `float` | *required* |

### `magnitudes`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/balance.py#L51)

```python
magnitudes(layout: Layout, state: State) -> dict[str, tuple[Array, int]]
```

For each total: the sum of absolute values it adds up, and the number of elements.

### `margin_imbalances`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/margins.py#L51)

```python
margin_imbalances(
    templates: Mapping[str, Any],
    journal: Mapping[str, Any],
) -> dict[str, MarginImbalance]
```

For each pooled flow the journal records, its imbalance against the rounding bound.

`journal` is what `ledger.post` returns, or a trajectory's journal, whose entries carry
a leading axis of steps (and any batch axes): the worst step is reported.

### `MarginImbalance`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/margins.py#L35)

```python
MarginImbalance(flow: str, worst: float, bound: float, exceeds: bool, departure: str)
```

One pooled flow's largest imbalance in a journal, and the rounding bound at that point.

| Field | Type | Default |
|---|---|---|
| `flow` | `str` | *required* |
| `worst` | `float` | *required* |
| `bound` | `float` | *required* |
| `exceeds` | `bool` | *required* |
| `departure` | `str` | *required* |

#### `MarginImbalance.fault`

*property*

An imbalance beyond rounding on a flow that declares no departure.

### `Margins`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/margins.py#L21)

```python
Margins(paid: ForwardRef('Any'), received: ForwardRef('Any'))
```

What each source of a pooled flow pays and what each destination receives.

Closures return both margins over all agents, ungated, and the ledger applies departures:
an agent that has left neither pays nor receives, and the pool shrinks with it. A closure
that applies alive masks to one margin and not the other is counted twice (the ledger
shrinks the pool again, so money is destroyed), and `margin_imbalances` reports it as a
fault. Gating both margins does no harm: the live share is then 1.

### `post`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/post.py#L80)

```python
post(
    layout: Layout,
    templates: Mapping[str, Template],
    state: State,
    statics: State,
    amounts: Mapping[str, Array],
) -> tuple[State, dict[str, Array]]
```

Apply every flow in `amounts`. Returns (new state, {flow: gross amount posted}).

### `residuals`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/balance.py#L72)

```python
residuals(layout: Layout, before: State, after: State) -> dict[str, tuple[Array, Array]]
```

For each conserved total: (change from `before` to `after`, rounding bound).

### `rounding_bound`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/balance.py#L67)

```python
rounding_bound(magnitude: Array, n_terms: int) -> Array
```

The largest change of a conserved total that rounding alone can explain.

### `Template`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/templates.py#L35)

```python
Template(
    flow: str,
    kind: str,
    holder: str,
    relation: str | None,
    amount_shape: tuple[int, ...],
    legs: tuple[Leg, ...],
    received_shape: tuple[int, ...] | None = None,
    departure: str = '',
)
```

A compiled flow: where its amount lives and which arrays its legs post to.

| Field | Type | Default |
|---|---|---|
| `flow` | `str` | *required* |
| `kind` | `str` | *required* |
| `holder` | `str` | *required* |
| `relation` | `str | None` | *required* |
| `amount_shape` | `tuple[int, ...]` | *required* |
| `legs` | `tuple[Leg, ...]` | *required* |
| `received_shape` | `tuple[int, ...] | None` | `None` |
| `departure` | `str` | `''` |

#### `Template.pooled`

*property*

True for a flow along a pooled relation, posted by its two margins.

### `totals`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ledger/balance.py#L35)

```python
totals(layout: Layout, state: State) -> dict[str, Array]
```

`instrument:<name>` (assets minus liabilities) and `group:<name>` (sum of members).

### `UNIT_ROUNDOFF`

*constant*

```python
UNIT_ROUNDOFF = 1.1102230246251565e-16
```
