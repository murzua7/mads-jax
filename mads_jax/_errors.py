"""The exception hierarchy every layer raises. Imports nothing from mads_jax.

Every refusal the package makes is one of these, so a caller can catch the whole
family with ``MadsError`` or one kind of refusal by its own class.
"""

from __future__ import annotations


class MadsError(Exception):
    """Base class of every error raised by mads_jax."""


class PrecisionError(MadsError):
    """JAX would compute in a precision the caller did not choose."""


class OntologyError(MadsError):
    """An ontology is malformed, inconsistent or incomplete."""


class BuildError(MadsError):
    """A model does not conform to its ontology, or cannot be lowered."""


class LedgerError(MadsError):
    """A posting template or a ledger entry breaks the balance rule."""


__all__ = ["BuildError", "LedgerError", "MadsError", "OntologyError", "PrecisionError"]
