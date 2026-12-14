"""mads-jax: multi-agent differentiable simulators in JAX.

A model is written in three steps. First a typed ontology states what the
simulated system contains and how certain each statement is. Then a model is
built against that ontology. Then it is simulated, fitted and audited, and the
findings return to the ontology as evidence.

Importing this package does not import JAX. The ontology layer needs none, and
the layers that do import it when first used.
"""

from __future__ import annotations

from mads_jax._errors import BuildError, LedgerError, MadsError, OntologyError, PrecisionError
from mads_jax._precision import enable_float64, float64_enabled, require_float64
from mads_jax._version import __version__

__all__ = [
    "BuildError",
    "LedgerError",
    "MadsError",
    "OntologyError",
    "PrecisionError",
    "__version__",
    "enable_float64",
    "float64_enabled",
    "require_float64",
]
