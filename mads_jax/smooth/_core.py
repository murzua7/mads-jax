"""Machinery shared by every stand-in: naming, exact mode, and the catalogue of properties.

Every stand-in call names its site. The call is a ``jax.jit`` of a function named
``mads_smooth_<kind>__<site>``, so it appears in a jaxpr (JAX's traced program) as
``jit[name=mads_smooth_relu__rent_floor]``, and the audit can tell a named stand-in
from an unnamed discrete operation. A cut appears as ``jit[name=mads_cut__<site>]``.

Exact mode (``with exact():``) takes the exact value in the forward pass and keeps
the smooth slope in the backward pass. Its gradient is the derivative of no
function, so finite-difference checks are valid in smooth mode only. The mode is
read when a stand-in is called and passed to the jitted function as a static
argument, so a compiled program never mixes the two modes. The mode is therefore
fixed when a program is traced: a function compiled by an enclosing ``jax.jit``
outside ``exact()`` stays smooth when it is later called inside it, because JAX
reuses the compiled program. Compile one program per mode.

``CATALOGUE`` records, for each stand-in, the facts a modeller chooses between:
its exact counterpart, its bias at the point of non-differentiability, which side
of the exact value it stays on, whether it is exact outside a band, and how fast
it approaches the exact form far from the kink.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import jax

Array = Any  # a jax.Array or anything jnp.asarray accepts

LOG2 = math.log(2.0)
_EXACT: contextvars.ContextVar[bool] = contextvars.ContextVar("mads_smooth_exact", default=False)
_SITE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_CACHE: dict[tuple[str, str], Callable[..., Array]] = {}


@contextlib.contextmanager
def exact(on: bool = True) -> Iterator[None]:
    """Inside this block, stand-ins take exact values forward and smooth slopes backward."""
    token = _EXACT.set(bool(on))
    try:
        yield
    finally:
        _EXACT.reset(token)


def is_exact() -> bool:
    """True inside ``exact()``."""
    return _EXACT.get()


@jax.custom_jvp
def straight_through(exact_value: Array, soft_value: Array) -> Array:
    """The exact value, with the smooth value's derivative."""
    return exact_value


@straight_through.defjvp
def _straight_through_jvp(primals: tuple[Array, Array], tangents: tuple[Array, Array]) -> Any:
    return primals[0], tangents[1]


def check_site(site: str) -> None:
    if not _SITE_RE.match(site):
        raise ValueError(f"site name {site!r} must match [a-z][a-z0-9_]*")


def check_positive(value: Array, what: str) -> None:
    """Refuse a non-positive Python number. A traced array cannot be checked here."""
    if isinstance(value, bool) or (isinstance(value, int | float) and not value > 0):
        raise ValueError(f"{what} {value!r} must be a positive number")


def named(
    kind: str, site: str, body: Callable[..., Array], static: tuple[str, ...] = ()
) -> Callable[..., Array]:
    """The jitted, named function for one stand-in kind at one site, built once."""
    check_site(site)
    key = (kind, site)
    fn = _CACHE.get(key)
    if fn is None:
        if kind in ("cut", "discrete", "guard"):
            name = f"mads_{kind}__{site}"
        else:
            name = f"mads_smooth_{kind}__{site}"

        def wrapper(*args: Any, **kwargs: Any) -> Array:
            return body(*args, **kwargs)

        wrapper.__name__ = name
        wrapper.__qualname__ = name
        fn = jax.jit(wrapper, static_argnames=("exact_mode", *static))
        _CACHE[key] = fn
    return fn


def finish(hard: Array, soft: Array, exact_mode: bool) -> Array:
    """The soft value, or in exact mode the hard value with the soft slope."""
    return straight_through(hard, soft) if exact_mode else soft


@dataclass(frozen=True)
class StandIn:
    """The properties of one stand-in, for choosing between them and for the audit.

    ``side`` says where the smooth value lies relative to the exact one, everywhere:
    ``above`` (never below it), ``below`` (never above it), ``inside`` (within the
    exact operation's range, such as an interval or the probability simplex), or
    ``either``. ``compact`` is True when the stand-in equals the exact operation
    outside a band of width set by its temperature, to within a few units of float64
    rounding where the formula subtracts nearly equal numbers (``choice_sparse``).
    ``tails`` says how fast it approaches the exact form far from the kink:
    ``exponential``, ``gaussian``, ``polynomial`` or ``none`` (exact outside the band).
    """

    family: str
    exact: str
    kink: str
    bias: Callable[[float], float] | None  # smooth minus exact at the kink, given tau
    side: str
    compact: bool
    tails: str


CATALOGUE: dict[str, StandIn] = {}


def register(name: str, entry: StandIn) -> None:
    if name in CATALOGUE:  # pragma: no cover - a programming error in this package
        raise ValueError(f"stand-in {name!r} registered twice")
    CATALOGUE[name] = entry


def bias_at_kink(kind: str, tau: float) -> float:
    """Smooth value minus exact value at the point of non-differentiability."""
    entry = CATALOGUE.get(kind)
    if entry is None:
        raise ValueError(f"unknown stand-in {kind!r}")
    if entry.bias is None:
        raise ValueError(f"the bias of {kind!r} depends on its inputs, see its docstring")
    return entry.bias(tau)


__all__ = [
    "CATALOGUE",
    "LOG2",
    "StandIn",
    "bias_at_kink",
    "check_positive",
    "check_site",
    "exact",
    "finish",
    "is_exact",
    "named",
    "register",
    "straight_through",
]
