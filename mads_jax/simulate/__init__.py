"""The roll: a built model stepped forward in time, with everything recorded at every step."""

from __future__ import annotations

from mads_jax.simulate.roll import Trajectory, simulate, with_aggregates, with_observations

__all__ = ["Trajectory", "simulate", "with_aggregates", "with_observations"]
