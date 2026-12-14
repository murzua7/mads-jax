# Simulation: `mads_jax.simulate`

Step a built model forward in time.

The roll: a built model stepped forward in time, with everything recorded at every step.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`simulate`](#simulate) | function | Roll the model `steps` steps from `state`. |
| [`Trajectory`](#trajectory) | dataclass | What a roll records at every step, each with a leading axis of length `steps`. |
| [`with_aggregates`](#with_aggregates) | function | The state with its aggregates computed from it, as the first step's phases read them. |
| [`with_observations`](#with_observations) | function | The state with the opening values of the observations the roll carries. |

## Reference

### `simulate`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/simulate/roll.py#L225)

```python
simulate(
    model: BuiltModel,
    params: Mapping[str, Array],
    state: State,
    statics: State,
    steps: int,
    key: Array,
    inputs: Inputs | None = None,
    dates: Sequence[str] | None = None,
    save: Sequence[str] = (),
    remat: bool = False,
    window: int = 0,
    allow_float32: bool = False,
    step_offset: int = 0,
) -> tuple[State, Trajectory]
```

Roll the model `steps` steps from `state`. `params` are raw parameter values.

Step `i` of the roll draws its random numbers from `fold_in(key, step_offset + i)`, so
a roll of `k` steps started from the state after step `t` of a longer roll, with
`step_offset=t` and the same key, draws what the longer roll drew. `inputs` and
`dates` are read from their start either way.

### `Trajectory`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/simulate/roll.py#L44)

```python
Trajectory(
    observations: dict[str, Array],
    aggregates: dict[str, Array],
    totals: dict[str, Array],
    journal: dict[str, Array],
    saved: dict[str, Array],
    stranded: dict[str, Array],
)
```

What a roll records at every step, each with a leading axis of length `steps`.

| Field | Type | Default |
|---|---|---|
| `observations` | `dict[str, Array]` | *required* |
| `aggregates` | `dict[str, Array]` | *required* |
| `totals` | `dict[str, Array]` | *required* |
| `journal` | `dict[str, Array]` | *required* |
| `saved` | `dict[str, Array]` | *required* |
| `stranded` | `dict[str, Array]` | *required* |

### `with_aggregates`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/simulate/roll.py#L108)

```python
with_aggregates(model: BuiltModel, state: State, statics: State) -> State
```

The state with its aggregates computed from it, as the first step's phases read them.

### `with_observations`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/simulate/roll.py#L115)

```python
with_observations(
    model: BuiltModel,
    state: State,
    statics: State,
    given: Mapping[str, Array] | None = None,
) -> State
```

The state with the opening values of the observations the roll carries.

An observation without lags is computed from the opening state. One with lags reads the
step before the opening, which the opening state does not hold, so its opening value comes
in `given`. A given value for any other observation is refused, so that the carried values
cannot disagree with the opening state without notice.
