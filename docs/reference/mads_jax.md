# Top level: `mads_jax`

Precision policy and the errors every part raises.

mads-jax: multi-agent differentiable simulators in JAX.

A model is written in three steps. First a typed ontology states what the
simulated system contains and how certain each statement is. Then a model is
built against that ontology. Then it is simulated, fitted and audited, and the
findings return to the ontology as evidence.

Importing this package does not import JAX. The ontology layer needs none, and
the layers that do import it when first used.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`BuildError`](#builderror) | class | A model does not conform to its ontology, or cannot be lowered. |
| [`enable_float64`](#enable_float64) | function | Turn on JAX's 64-bit mode. |
| [`float64_enabled`](#float64_enabled) | function | True when JAX creates float64 arrays by default. |
| [`LedgerError`](#ledgererror) | class | A posting template or a ledger entry breaks the balance rule. |
| [`MadsError`](#madserror) | class | Base class of every error raised by mads_jax. |
| [`OntologyError`](#ontologyerror) | class | An ontology is malformed, inconsistent or incomplete. |
| [`PrecisionError`](#precisionerror) | class | JAX would compute in a precision the caller did not choose. |
| [`require_float64`](#require_float64) | function | Refuse to proceed in float32 unless the caller opted out explicitly. |
| [`__version__`](#__version__) | constant |  |

## Reference

### `BuildError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_errors.py#L22)

```python
BuildError
```

A model does not conform to its ontology, or cannot be lowered.

### `enable_float64`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_precision.py#L35)

```python
enable_float64() -> None
```

Turn on JAX's 64-bit mode. Call before creating any array the model will use.

### `float64_enabled`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_precision.py#L21)

```python
float64_enabled() -> bool
```

True when JAX creates float64 arrays by default.

### `LedgerError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_errors.py#L26)

```python
LedgerError
```

A posting template or a ledger entry breaks the balance rule.

### `MadsError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_errors.py#L10)

```python
MadsError
```

Base class of every error raised by mads_jax.

### `OntologyError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_errors.py#L18)

```python
OntologyError
```

An ontology is malformed, inconsistent or incomplete.

### `PrecisionError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_errors.py#L14)

```python
PrecisionError
```

JAX would compute in a precision the caller did not choose.

### `require_float64`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/_precision.py#L42)

```python
require_float64(allow_float32: bool = False) -> None
```

Refuse to proceed in float32 unless the caller opted out explicitly.

### `__version__`

*constant*

```python
__version__ = '0.2.0.dev0'
```
