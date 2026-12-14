"""The float64 policy (design Rule 6).

mads_jax computes in float64 unless the caller opts out explicitly. It never
changes JAX's global configuration on import, because that would change the
precision of the caller's other code without asking. Instead:

- ``enable_float64()`` turns JAX's 64-bit mode on, as an explicit call;
- ``require_float64(allow_float32=False)`` is called by every entry point that
  builds or runs a model, and raises ``PrecisionError`` when 64-bit mode is off,
  unless the caller passed ``allow_float32=True``.

JAX is imported inside the functions, so importing this module, and the
ontology layer above it, needs no JAX.
"""

from __future__ import annotations

from mads_jax._errors import PrecisionError


def float64_enabled() -> bool:
    """True when JAX creates float64 arrays by default."""
    import jax
    import jax.numpy as jnp

    flag = bool(jax.config.read("jax_enable_x64"))  # type: ignore[no-untyped-call]  # JAX leaves config.read untyped
    actual = jnp.zeros(()).dtype == jnp.float64
    if flag != actual:  # pragma: no cover - would mean JAX's config and behaviour disagree
        raise PrecisionError(
            f"JAX reports jax_enable_x64={flag} but creates {jnp.zeros(()).dtype} arrays"
        )
    return actual


def enable_float64() -> None:
    """Turn on JAX's 64-bit mode. Call before creating any array the model will use."""
    import jax

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]  # JAX leaves config.update untyped


def require_float64(allow_float32: bool = False) -> None:
    """Refuse to proceed in float32 unless the caller opted out explicitly."""
    if allow_float32 or float64_enabled():
        return
    raise PrecisionError(
        "JAX is in 32-bit mode. Call mads_jax.enable_float64() (or set JAX_ENABLE_X64=1) "
        "before building, or pass allow_float32=True to compute in float32 on purpose."
    )


__all__ = ["enable_float64", "float64_enabled", "require_float64"]
