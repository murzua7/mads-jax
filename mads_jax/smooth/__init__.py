"""Named smooth stand-ins for discrete operations, exact mode, and named gradient cuts.

Families, each in its own module, and the question that picks among them:

- floors and bounds (``floors``): must the value stay non-negative, and must it be
  exact away from zero?
- minimum and maximum (``minmax``): must the cap never be exceeded, and are the
  inputs on different scales?
- steps (``steps``): how much gradient is needed far from the threshold, and what
  noise model fits?
- magnitude, sign, rounding (``shapes``)
- choice among options (``choice``): shares for everyone, sparse shares, or one
  random pick?
- ranking and sorting (``order``)
- rationing (``econ``)
- cuts, and discrete sites kept exact on purpose (``cuts``)

``CATALOGUE`` holds the machine-readable properties of every stand-in.
"""

from __future__ import annotations

from mads_jax.smooth._core import CATALOGUE, StandIn, bias_at_kink, exact, is_exact
from mads_jax.smooth.choice import choice_gumbel, choice_logit, choice_segment, choice_sparse
from mads_jax.smooth.cuts import cut, guard, keep
from mads_jax.smooth.econ import ration
from mads_jax.smooth.floors import (
    bounded_exp_tanh_floor,
    clip,
    piecewise_linear,
    relu,
    relu_quadratic,
    relu_square,
    relu_swish,
)
from mads_jax.smooth.minmax import (
    n_way_bias,
    smax,
    smax_n,
    smax_poly,
    smin,
    smin_n,
    smin_poly,
    smin_power,
)
from mads_jax.smooth.order import rank, sort
from mads_jax.smooth.shapes import abs_logcosh, abs_smooth, round_, sign
from mads_jax.smooth.steps import (
    step,
    step_algebraic,
    step_arctan,
    step_cubic,
    step_probit,
    step_ramp,
)

__all__ = [
    "CATALOGUE",
    "StandIn",
    "abs_logcosh",
    "abs_smooth",
    "bias_at_kink",
    "bounded_exp_tanh_floor",
    "choice_gumbel",
    "choice_logit",
    "choice_segment",
    "choice_sparse",
    "clip",
    "cut",
    "exact",
    "guard",
    "is_exact",
    "keep",
    "n_way_bias",
    "piecewise_linear",
    "rank",
    "ration",
    "relu",
    "relu_quadratic",
    "relu_square",
    "relu_swish",
    "round_",
    "sign",
    "smax",
    "smax_n",
    "smax_poly",
    "smin",
    "smin_n",
    "smin_poly",
    "smin_power",
    "sort",
    "step",
    "step_algebraic",
    "step_arctan",
    "step_cubic",
    "step_probit",
    "step_ramp",
]
