"""Identifiability: which directions in parameter space the scored outputs can see (design 7).

The Jacobian J of the scored outputs with respect to the trained parameters, at one
parameter value, has singular values s_1 >= s_2 >= ... A direction whose singular
value is small moves the outputs little, so the data barely constrain it. The paper
reports, for DABS, the count of singular values above a tenth of the largest. The
report names, for each weak direction, the parameters that load on it most and the
mechanisms they belong to, so the tiering document's rule O7 (identification
results are ontology evidence) can be applied to named things.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from jax.flatten_util import ravel_pytree

PyTree = Any


@dataclass
class Identifiability:
    singular_values: np.ndarray[Any, np.dtype[np.float64]]
    above_tenth: int
    names: list[str]
    weak: list[list[tuple[str, float]]]  # weakest first: (parameter, loading) by size of loading
    mechanisms: dict[str, str]
    scaled: bool = False

    def summary(self) -> str:
        return (
            f"{self.above_tenth} of {len(self.singular_values)} singular values above a tenth of "
            f"the largest. Weakest direction: {self.weak[0][:3] if self.weak else []}"
        )


@dataclass(frozen=True)
class ChannelIdentifiability:
    """Aggregate and per-channel identifiability reports flagging opposing-channel cancellation."""

    aggregate: Identifiability
    by_channel: dict[str, Identifiability]
    masked_parameters: tuple[str, ...]


def _bound_scale(bounds: Mapping[str, tuple[float, float]], path: Any, base: str) -> float:
    """Box width (hi - lo) matching a parameter leaf by path or top-level key, else 1.0."""
    entry = bounds.get(base)
    if entry is None and path:
        top = getattr(path[0], "key", getattr(path[0], "name", None))
        if top is not None and len(path) == 1:
            entry = bounds.get(str(top))
    if entry is None:
        return 1.0
    lo, hi = float(entry[0]), float(entry[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        raise ValueError(f"invalid identifiability bounds ({lo}, {hi}) for parameter {base!r}")
    return max(hi - lo, 1e-12)


def _jacobian_matrix(
    outputs: Callable[[PyTree], Any],
    params: PyTree,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], list[tuple[str, str]], dict[str, Any]]:
    flat, unravel = ravel_pytree(params)
    J = jax.jacfwd(lambda v: ravel_pytree(outputs(unravel(v)))[0])(flat)
    j_np = np.asarray(J, dtype=np.float64)
    if j_np.ndim == 1:
        j_np = j_np[None, :]
    if not bool(np.all(np.isfinite(j_np))):
        raise ValueError("non-finite Jacobian detected in identifiability check")
    entries = _leaf_names(params)
    paths = {
        jax.tree_util.keystr(path): path for path, _ in jax.tree_util.tree_leaves_with_path(params)
    }
    if bounds is not None and j_np.shape[1] == len(entries):
        scales = np.asarray(
            [_bound_scale(bounds, paths[base], base) for _, base in entries], dtype=np.float64
        )
        j_np = j_np * scales[None, :]
    return j_np, entries, paths


def _identifiability_from_jacobian(
    j_np: np.ndarray[Any, np.dtype[np.float64]],
    entries: list[tuple[str, str]],
    paths: dict[str, Any],
    mechanisms: Mapping[str, str] | None,
    weakest: int,
    top: int,
    ratio_threshold: float,
    scaled: bool,
) -> Identifiability:
    _, s, vt = np.linalg.svd(j_np, full_matrices=True)
    n = len(entries)
    sv = np.zeros(n, dtype=np.float64)
    sv[: len(s)] = s
    names = [nm for nm, _ in entries]
    weak = []
    for k in range(n - 1, max(n - 1 - weakest, -1), -1):
        v = vt[k]
        order = np.argsort(-np.abs(v))[:top]
        weak.append([(names[i], float(v[i])) for i in order])
    above = int(np.sum(sv > ratio_threshold * sv[0])) if n > 0 and sv[0] > 0 else 0
    mech = {nm: _mechanism(mechanisms or {}, paths[base], base) for nm, base in entries}
    return Identifiability(sv, above, names, weak, mech, scaled=scaled)


def _leaf_names(params: PyTree) -> list[tuple[str, str]]:
    """(entry name, leaf path) for every scalar entry, in ``ravel_pytree`` order. An array
    parameter's entries are named by their multi-index, ``['W'][1, 2]``."""
    names: list[tuple[str, str]] = []
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        base = jax.tree_util.keystr(path)
        shape = np.shape(leaf)
        if int(np.prod(shape)) == 1:
            names.append((base, base))
            continue
        for flat_i in range(int(np.prod(shape))):
            idx = ", ".join(str(int(i)) for i in np.unravel_index(flat_i, shape))
            names.append((f"{base}[{idx}]", base))
    return names


def _mechanism(mechanisms: Mapping[str, str], path: Any, base: str) -> str:
    """A leaf's mechanism: by its full path (``['grp']['a']``), else by its top-level name
    (``beta``, as ``model_mechanisms`` writes them)."""
    if base in mechanisms:
        return mechanisms[base]
    first = path[0] if path else None
    top = getattr(first, "key", getattr(first, "name", None))
    return mechanisms.get(str(top), "") if top is not None and len(path) == 1 else ""


def identifiability(
    outputs: Callable[[PyTree], Any],
    params: PyTree,
    mechanisms: Mapping[str, str] | None = None,
    weakest: int = 3,
    top: int = 3,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    ratio_threshold: float = 0.1,
) -> Identifiability:
    """Singular values of d outputs / d params, and the weakest directions by parameter name.

    ``outputs(params)`` returns any pytree of arrays, flattened into one vector of scored
    outputs. ``mechanisms`` maps a parameter's name to its mechanism, for the report.
    When ``bounds`` is provided, each Jacobian column is scaled by its box width ``hi - lo``
    so singular values are invariant to parameter rescaling.
    """
    j_np, entries, paths = _jacobian_matrix(outputs, params, bounds=bounds)
    return _identifiability_from_jacobian(
        j_np,
        entries,
        paths,
        mechanisms,
        weakest=weakest,
        top=top,
        ratio_threshold=ratio_threshold,
        scaled=bounds is not None,
    )


def channel_identifiability(
    channel_outputs: Callable[[PyTree], Mapping[str, Any]],
    params: PyTree,
    mechanisms: Mapping[str, str] | None = None,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    aggregate_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    weakest: int = 3,
    top: int = 3,
    ratio_threshold: float = 0.1,
    active_threshold: float = 1e-6,
) -> ChannelIdentifiability:
    """Compare aggregate and channel-split Jacobians to detect cancelling opposing channels.

    Flags parameters whose aggregate sensitivity falls at or below ``active_threshold`` while
    at least one individual channel Jacobian column norm exceeds ``active_threshold``.
    """
    sample = channel_outputs(params)
    if not sample:
        raise ValueError("channel_outputs must return at least one named channel")
    channel_names = sorted(sample.keys())

    if aggregate_fn is None:

        def _default_agg(p: PyTree) -> Any:
            ch = channel_outputs(p)
            vecs = [ravel_pytree(ch[name])[0] for name in channel_names]
            if len({v.shape for v in vecs}) == 1:
                acc = vecs[0]
                for v in vecs[1:]:
                    acc = acc + v
                return acc
            return [v.sum() for v in vecs]

        agg_fn: Callable[[PyTree], Any] = _default_agg
    else:

        def _custom_agg(p: PyTree) -> Any:
            return aggregate_fn(channel_outputs(p))

        agg_fn = _custom_agg

    j_agg, entries, paths = _jacobian_matrix(agg_fn, params, bounds=bounds)
    agg_report = _identifiability_from_jacobian(
        j_agg,
        entries,
        paths,
        mechanisms,
        weakest=weakest,
        top=top,
        ratio_threshold=ratio_threshold,
        scaled=bounds is not None,
    )
    agg_col_norms = np.linalg.norm(j_agg, axis=0)

    by_channel: dict[str, Identifiability] = {}
    max_channel_norms = np.zeros(len(entries), dtype=np.float64)
    for cname in channel_names:

        def _ch_out(p: PyTree, cn: str = cname) -> Any:
            return channel_outputs(p)[cn]

        j_ch, _, _ = _jacobian_matrix(_ch_out, params, bounds)
        by_channel[cname] = _identifiability_from_jacobian(
            j_ch,
            entries,
            paths,
            mechanisms,
            weakest=weakest,
            top=top,
            ratio_threshold=ratio_threshold,
            scaled=bounds is not None,
        )
        max_channel_norms = np.maximum(max_channel_norms, np.linalg.norm(j_ch, axis=0))

    masked = tuple(
        entries[i][0]
        for i in range(len(entries))
        if float(agg_col_norms[i]) <= active_threshold
        and float(max_channel_norms[i]) > active_threshold
    )
    return ChannelIdentifiability(
        aggregate=agg_report, by_channel=by_channel, masked_parameters=masked
    )


def model_mechanisms(model: Any) -> dict[str, str]:
    """Each parameter's mechanism (or institution), for the identifiability report."""
    out = {}
    for name, spec in model.params.items():
        out[name] = (
            spec.mechanism or spec.institution or ("temperature" if spec.temperature else "")
        )
    return out


__all__ = [
    "ChannelIdentifiability",
    "Identifiability",
    "channel_identifiability",
    "identifiability",
    "model_mechanisms",
]
