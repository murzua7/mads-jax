"""Save and load an ontology as TOML, and its content hash.

The saved form is canonical: entries are grouped by kind and sorted by name,
fields equal to their default are omitted, and legs, members and reads are
already sorted when declared. The same content therefore always gives the same
bytes, and ``content_hash`` is the SHA-256 of those bytes. Loading refuses an
unknown section or field, so a misspelt key cannot vanish silently.
"""

from __future__ import annotations

import dataclasses
import hashlib
import tomllib
from pathlib import Path
from typing import Any

import tomli_w

from mads_jax._errors import OntologyError
from mads_jax.ontology.declarations import Credential, Declaration, Validity
from mads_jax.ontology.entries import (
    AgentType,
    Claim,
    ConservedGroup,
    CounterpartSpec,
    ExogenousInput,
    ExogenousSector,
    Flow,
    Institution,
    Invariant,
    Mechanism,
    Observation,
    Opening,
    Quantity,
    RegimeScope,
    Regularity,
    Relation,
    SourceAnchor,
)
from mads_jax.ontology.ontology import Entry, Ontology

SCHEMA_VERSION = 1

#: section name -> entry class, in the order sections are written
SECTIONS: dict[str, type[Any]] = {
    "agent_types": AgentType,
    "relations": Relation,
    "conserved": ConservedGroup,
    "invariants": Invariant,
    "mechanisms": Mechanism,
    "flows": Flow,
    "institutions": Institution,
    "exogenous_inputs": ExogenousInput,
    "exogenous_sectors": ExogenousSector,
    "observations": Observation,
    "regularities": Regularity,
    "claims": Claim,
}
_TUPLE_FIELDS = frozenset(
    {
        "members",
        "closures",
        "sets",
        "reads",
        "sources",
        "shape",
        "lags",
        "idealisations",
        "construction_inputs",
    }
)


def _omit(f: dataclasses.Field[Any], value: Any) -> bool:
    """Omit a field only when it has a default and holds it. Required fields are always written."""
    if f.default is not dataclasses.MISSING:
        return bool(value == f.default)
    if f.default_factory is not dataclasses.MISSING:
        return bool(value == f.default_factory())
    return False


def _encode_declaration(d: Declaration) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tier": d.tier,
        "credential": str(d.credential),
        "placement": d.placement,
        "ledger": d.ledger,
    }
    if d.generative_process:
        out["generative_process"] = d.generative_process
    if d.consequences:
        out["consequences"] = d.consequences
    if d.validity is not None:
        v = {"start": d.validity.start, "regime": d.validity.regime}
        if d.validity.end is not None:
            v["end"] = d.validity.end
        out["validity"] = v
    return out


def _encode(obj: Any, drop: frozenset[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        if f.name in drop:
            continue
        value = getattr(obj, f.name)
        if _omit(f, value):
            continue
        if isinstance(value, Declaration):
            out[f.name] = _encode_declaration(value)
        elif isinstance(value, SourceAnchor | CounterpartSpec | RegimeScope):
            out[f.name] = _encode(value, frozenset())
        elif f.name == "legs":
            out[f.name] = dict(value)
        elif isinstance(value, tuple):
            out[f.name] = list(value)
        else:
            out[f.name] = value
    return out


def canonical(onto: Ontology) -> dict[str, Any]:
    """The ontology as plain data, in canonical order."""
    doc: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "name": onto.name}
    if onto.register is not None:
        doc["register"] = sorted(onto.register)
    if onto.opening_provenance is not None:
        doc["opening"] = _encode(onto.opening_provenance, frozenset())
    if onto.quantities:
        doc["quantities"] = {
            p: _encode(onto.quantities[p], frozenset()) for p in sorted(onto.quantities)
        }
    for section, cls in SECTIONS.items():
        entries = onto.of_type(cls)
        if entries:
            doc[section] = {n: _encode(entries[n], frozenset({"name"})) for n in sorted(entries)}
    return doc


def to_toml(onto: Ontology) -> str:
    """The canonical TOML text of an ontology."""
    return tomli_w.dumps(canonical(onto))


def content_hash(onto: Ontology) -> str:
    """SHA-256 of the canonical TOML bytes."""
    return hashlib.sha256(to_toml(onto).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------- loading
def _fields_of(cls: type[Any]) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def _decode_declaration(raw: dict[str, Any], where: str) -> Declaration:
    allowed = {f.name for f in dataclasses.fields(Declaration)}
    unknown = set(raw) - allowed
    if unknown:
        raise OntologyError(f"{where}: unknown declaration field(s) {sorted(unknown)}")
    try:
        validity = raw.get("validity")
        return Declaration(
            tier=raw["tier"],
            credential=Credential.parse(raw["credential"]),
            placement=raw["placement"],
            ledger=raw.get("ledger", "none: not recorded"),
            generative_process=raw.get("generative_process", ""),
            consequences=raw.get("consequences", ""),
            validity=None if validity is None else Validity(**validity),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise OntologyError(f"{where}: malformed declaration ({e})") from None


def _number(value: Any) -> Any:
    """A float for any int or float. Anything else, a boolean included, is kept as read, so
    the ontology's checks report it instead of the loader converting it silently."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return value


def _decode(cls: type[Any], raw: dict[str, Any], where: str, **fixed: Any) -> Any:
    unknown = set(raw) - _fields_of(cls)
    if unknown:
        raise OntologyError(f"{where}: unknown field(s) {sorted(unknown)}")
    kwargs: dict[str, Any] = dict(fixed)
    for key, value in raw.items():
        if key == "declaration":
            kwargs[key] = _decode_declaration(value, where)
        elif key == "source_anchor":
            if not isinstance(value, dict):
                raise OntologyError(f"{where}: source_anchor must be a table")
            kwargs[key] = _decode(SourceAnchor, value, f"{where}.source_anchor")
        elif key == "counterpart":
            if not isinstance(value, dict):
                raise OntologyError(f"{where}: counterpart must be a table")
            kwargs[key] = _decode(CounterpartSpec, value, f"{where}.counterpart")
        elif key == "regime_scope":
            if not isinstance(value, dict):
                raise OntologyError(f"{where}: regime_scope must be a table")
            kwargs[key] = _decode(RegimeScope, value, f"{where}.regime_scope")
        elif key == "legs":
            kwargs[key] = tuple(sorted((str(r), _number(c)) for r, c in value.items()))
        elif key in ("reference", "value", "uncertainty_low", "uncertainty_high", "ratio"):
            kwargs[key] = _number(value)
        elif key in _TUPLE_FIELDS:
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise OntologyError(f"{where}: {e}") from None


def from_toml(text: str) -> Ontology:
    """Rebuild an ontology from its TOML text."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise OntologyError(f"not valid TOML: {e}") from None
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise OntologyError(
            f"schema_version {doc.get('schema_version')!r} is not the supported {SCHEMA_VERSION}"
        )
    known = {"schema_version", "name", "register", "opening", "quantities", *SECTIONS}
    unknown = set(doc) - known
    if unknown:
        raise OntologyError(f"unknown section(s) {sorted(unknown)}")
    onto = Ontology(doc["name"], register=doc.get("register"))
    if "opening" in doc:
        onto.opening_provenance = _decode(Opening, doc["opening"], "opening")
    for path, raw in doc.get("quantities", {}).items():
        q = _decode(Quantity, raw, f"quantity {path}")
        if q.path != path:
            raise OntologyError(
                f"quantity key {path!r} does not match its holder and name {q.path!r}"
            )
        if path in onto.quantities:
            raise OntologyError(f"quantity {path} appears twice")
        onto.quantities[path] = q
    for section, cls in SECTIONS.items():
        for name, raw in doc.get(section, {}).items():
            entry: Entry = _decode(cls, raw, f"{section}.{name}", name=name)
            onto._add(entry)
    return onto


def save(onto: Ontology, path: str | Path) -> str:
    """Write the canonical TOML to ``path`` and return its content hash."""
    text = to_toml(onto)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path: str | Path) -> Ontology:
    """Read an ontology saved by ``save``."""
    return from_toml(Path(path).read_text(encoding="utf-8"))


__all__ = ["SCHEMA_VERSION", "canonical", "content_hash", "from_toml", "load", "save", "to_toml"]
