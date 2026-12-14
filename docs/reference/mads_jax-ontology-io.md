# Ontology files: `mads_jax.ontology.io`

Save and load an ontology as TOML, with a content hash.

Save and load an ontology as TOML, and its content hash.

The saved form is canonical: entries are grouped by kind and sorted by name,
fields equal to their default are omitted, and legs, members and reads are
already sorted when declared. The same content therefore always gives the same
bytes, and `content_hash` is the SHA-256 of those bytes. Loading refuses an
unknown section or field, so a misspelt key cannot vanish silently.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`canonical`](#canonical) | function | The ontology as plain data, in canonical order. |
| [`content_hash`](#content_hash) | function | SHA-256 of the canonical TOML bytes. |
| [`from_toml`](#from_toml) | function | Rebuild an ontology from its TOML text. |
| [`load`](#load) | function | Read an ontology saved by `save`. |
| [`save`](#save) | function | Write the canonical TOML to `path` and return its content hash. |
| [`SCHEMA_VERSION`](#schema_version) | constant |  |
| [`to_toml`](#to_toml) | function | The canonical TOML text of an ontology. |

## Reference

### `canonical`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L119)

```python
canonical(onto: Ontology) -> dict[str, Any]
```

The ontology as plain data, in canonical order.

### `content_hash`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L142)

```python
content_hash(onto: Ontology) -> str
```

SHA-256 of the canonical TOML bytes.

### `from_toml`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L202)

```python
from_toml(text: str) -> Ontology
```

Rebuild an ontology from its TOML text.

### `load`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L242)

```python
load(path: str | Path) -> Ontology
```

Read an ontology saved by `save`.

### `save`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L235)

```python
save(onto: Ontology, path: str | Path) -> str
```

Write the canonical TOML to `path` and return its content hash.

### `SCHEMA_VERSION`

*constant*

```python
SCHEMA_VERSION = 1
```

### `to_toml`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/io.py#L137)

```python
to_toml(onto: Ontology) -> str
```

The canonical TOML text of an ontology.
