# Relations: `mads_jax.relations`

Operations along the edges of a relation.

Operations on relations: sums along edges, gathers at endpoints, shares over a source's edges.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`Edges`](#edges) | dataclass | The edge arrays of one relation, and the sizes of its two agent types. |

## Reference

### `Edges`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/relations/ops.py#L30)

```python
Edges(
    name: str,
    src: Array,
    dst: Array,
    weight: Array,
    active: Array,
    n_src: int,
    n_dst: int,
)
```

The edge arrays of one relation, and the sizes of its two agent types.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `src` | `Array` | *required* |
| `dst` | `Array` | *required* |
| `weight` | `Array` | *required* |
| `active` | `Array` | *required* |
| `n_src` | `int` | *required* |
| `n_dst` | `int` | *required* |

#### `Edges.at_dst`

```python
at_dst(self, x_dst: Array) -> Array
```

Each edge's value of a destination-agent quantity.

#### `Edges.at_src`

```python
at_src(self, x_src: Array) -> Array
```

Each edge's value of a source-agent quantity.

#### `Edges.flow_in`

```python
flow_in(self, edge_amounts: Array) -> Array
```

The total a flow of these per-edge amounts moves into each destination agent,
summed as the ledger posts it (active edges only, unscaled by weight).

#### `Edges.flow_out`

```python
flow_out(self, edge_amounts: Array) -> Array
```

The total a flow of these per-edge amounts moves out of each source agent.

The ledger posts a flow on active edges only, unscaled by weight, so this sums
`active * amount`, not `strength * amount`. Use it to bound what a source pays out,
such as a firm's wage bill over its employment links.

#### `Edges.in_strength`

```python
in_strength(self) -> Array
```

Each destination agent's total incoming strength.

#### `Edges.mean_in`

```python
mean_in(self, x_src: Array) -> Array
```

The strength-weighted mean of x[src] over each destination's incoming edges.

A destination with no active incoming edge gets 0.

#### `Edges.out_strength`

```python
out_strength(self) -> Array
```

Each source agent's total outgoing strength.

#### `Edges.pull`

```python
pull(self, x_dst: Array) -> Array
```

For each source agent, the sum over its outgoing edges of strength * x[dst].

#### `Edges.push`

```python
push(self, x_src: Array) -> Array
```

For each destination agent, the sum over its incoming edges of strength * x[src].

Use for exposure along a relation: infected contacts met, orders received from
buyers, deposits held at a bank.

#### `Edges.share_out`

```python
share_out(self, site: str, scores: Array, tau: Array) -> Array
```

Each edge's share of its source agent's total, a logit over the source's active edges.

Use to split what a source agent has across its links, such as a bank's new
lending over the firms linked to it. Multiply by `at_src(total)` to get each
edge's amount, which is then a flow along the relation. The shares are a named
stand-in, `choice_segment`.

#### `Edges.strength`

*property*

weight times active, the factor every operation applies to an edge.

#### `Edges.sum_at_dst`

```python
sum_at_dst(self, edge_values: Array) -> Array
```

For each destination agent, the sum over its incoming edges of strength * value.

#### `Edges.sum_at_src`

```python
sum_at_src(self, edge_values: Array) -> Array
```

For each source agent, the sum over its outgoing edges of strength * value.
