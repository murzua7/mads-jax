"""Parameter specifications: domain, how each is trained, and the map from raw to value.

Every parameter is stored raw, in coordinates where training moves freely, and
mapped to its value when the model runs:

==============  =====================================  ===========================
domain          value from raw                         raw coordinates
==============  =====================================  ===========================
real            raw                                    additive
positive        exp(raw)                               log, so steps are relative
unit            sigmoid(raw)                           logit
interval lo hi  lo + (hi - lo) * sigmoid(raw)          logit of the position
integer lo hi   raw (an integer)                       searched or held
categorical n   raw (an index in 0 .. n-1)             searched or held
==============  =====================================  ===========================

No exponential coordinate ever spans zero (review change 5): only ``positive``
uses the log, and a bounded value moves on its logit.

``train`` routes each parameter: ``gradient`` (an Optax optimiser),
``search`` (a gradient-free strategy) or ``held`` (fixed). Confined learning, the
paper's C5, decides what may train at all: only the parameters of tier-3
mechanisms. Parameters of an institution (tier 1) or of a tier-2 mechanism are
always held. A temperature of a smooth stand-in is held by default, and training
one is a declared departure the audit reports.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax._errors import BuildError

Array = Any
TRAIN = ("gradient", "search", "held")
CONTINUOUS = ("real", "positive", "unit", "interval")
DISCRETE = ("integer", "categorical")


@dataclass(frozen=True)
class ParamSpec:
    """One parameter: what it belongs to, its domain, its starting value and how it trains."""

    name: str
    init: Any  # a number or an array of the parameter's shape
    domain: str = "real"
    lo: float | None = None
    hi: float | None = None
    options: int | None = None
    mechanism: str | None = None
    institution: str | None = None
    temperature: bool = False
    train: str = "gradient"

    @property
    def discrete(self) -> bool:
        return self.domain in DISCRETE

    def digest(self) -> str:
        """Every field of the specification exactly: each array-valued field (the start, and a bound
        or an option table given per element) by its bytes, number type and shape, in its own type,
        so an integer start keeps every digit and an integer and an equal float differ. The model's
        hash reads this rather than the printed form, which numpy shortens for an array of more than
        1,000 values. The digest is strict: minus zero and zero differ. A field of Python objects,
        whose bytes are memory addresses, is refused by name."""
        h = hashlib.sha256()
        fields = (
            ("name", self.name), ("domain", self.domain), ("lo", self.lo), ("hi", self.hi),
            ("options", self.options), ("mechanism", self.mechanism),
            ("institution", self.institution), ("temperature", self.temperature),
            ("train", self.train), ("init", self.init),
        )  # fmt: skip
        for label, part in fields:
            if part is None or isinstance(part, str):
                data = repr(part).encode()
            else:
                value = np.ascontiguousarray(np.asarray(part))
                if value.dtype.kind == "O":  # object arrays store pointer addresses, not values
                    raise BuildError(
                        f"parameter {self.name}: {label} holds Python objects, which have no "
                        "stable bytes to hash: give numbers, a string or None"
                    )
                data = repr((value.dtype.str, value.shape)).encode() + value.tobytes()
            h.update(len(data).to_bytes(8, "little") + data)
        return h.hexdigest()

    def check(self) -> None:
        """Refuse an inconsistent specification, with the reason."""
        owners = (
            (self.mechanism is not None) + (self.institution is not None) + bool(self.temperature)
        )
        if owners != 1:
            raise BuildError(
                f"parameter {self.name}: attach it to exactly one of a mechanism, an institution, "
                "or mark it a temperature"
            )
        if self.domain not in CONTINUOUS + DISCRETE:
            raise BuildError(f"parameter {self.name}: unknown domain {self.domain!r}")
        if self.train not in TRAIN:
            raise BuildError(f"parameter {self.name}: train must be one of {', '.join(TRAIN)}")
        if self.discrete and self.train == "gradient":
            raise BuildError(
                f"parameter {self.name}: a {self.domain} parameter cannot be trained by gradient"
            )
        v = np.asarray(self.init, dtype=float)
        if not np.all(np.isfinite(v)):
            raise BuildError(f"parameter {self.name}: initial value must be finite")
        if self.domain == "positive" and not np.all(v > 0):
            raise BuildError(f"parameter {self.name}: a positive parameter starts above 0")
        if self.domain == "unit" and not np.all((v > 0) & (v < 1)):
            raise BuildError(
                f"parameter {self.name}: a unit parameter starts strictly inside (0, 1)"
            )
        if self.domain in ("interval", "integer"):
            if self.lo is None or self.hi is None or not self.lo < self.hi:
                raise BuildError(f"parameter {self.name}: {self.domain} needs lo < hi")
            inside = (
                (v > self.lo) & (v < self.hi)
                if self.domain == "interval"
                else (v >= self.lo) & (v <= self.hi)
            )
            if not np.all(inside):
                raise BuildError(f"parameter {self.name}: initial value lies outside its bounds")
        if self.domain == "integer" and not np.all(v == np.round(v)):
            raise BuildError(f"parameter {self.name}: an integer parameter starts at an integer")
        if self.domain == "categorical":
            if self.options is None or self.options < 2:
                raise BuildError(
                    f"parameter {self.name}: a categorical parameter needs at least 2 options"
                )
            if not (v.ndim == 0 and 0 <= v < self.options and v == round(float(v))):
                raise BuildError(
                    f"parameter {self.name}: start at an option index in 0..{self.options - 1}"
                )

    def raw_init(self) -> Array:
        """The raw coordinate of the initial value."""
        v = np.asarray(self.init, dtype=float)
        if self.domain == "positive":
            r = np.log(v)
        elif self.domain == "unit":
            r = np.log(v) - np.log1p(-v)
        elif self.domain == "interval":
            assert self.lo is not None and self.hi is not None
            pos = (v - self.lo) / (self.hi - self.lo)
            r = np.log(pos) - np.log1p(-pos)
        elif self.discrete:
            return jnp.asarray(v.astype(np.int32))
        else:
            r = v
        return jnp.asarray(r, dtype=jnp.float64)

    def value(self, raw: Array) -> Array:
        """The parameter's value from its raw coordinate. Differentiable for continuous domains."""
        if self.domain == "positive":
            return jnp.exp(raw)
        if self.domain == "unit":
            return jax.nn.sigmoid(raw)
        if self.domain == "interval":
            assert self.lo is not None and self.hi is not None
            return self.lo + (self.hi - self.lo) * jax.nn.sigmoid(raw)
        return raw


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


__all__ = ["CONTINUOUS", "DISCRETE", "TRAIN", "ParamSpec"]
