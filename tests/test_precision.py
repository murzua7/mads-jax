"""The float64 policy, each case in a fresh interpreter so JAX's global config starts clean."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

# Run every child interpreter from the repository root, so it imports the package beside
# these tests and not whichever copy happens to be installed.
REPO = Path(__file__).resolve().parents[1]


def _run(code: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["JAX_PLATFORMS"] = "cpu"
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
    )


def test_import_does_not_change_jax_precision() -> None:
    r = _run(
        """
        import mads_jax, jax.numpy as jnp
        assert jnp.zeros(()).dtype == jnp.float32, jnp.zeros(()).dtype
        """
    )
    assert r.returncode == 0, r.stderr


def test_require_float64_refuses_32_bit_mode() -> None:
    r = _run(
        """
        import mads_jax
        try:
            mads_jax.require_float64()
        except mads_jax.PrecisionError as e:
            assert "enable_float64" in str(e)
        else:
            raise SystemExit("no PrecisionError in 32-bit mode")
        """
    )
    assert r.returncode == 0, r.stderr


def test_allow_float32_is_an_explicit_opt_out() -> None:
    r = _run(
        """
        import mads_jax
        assert not mads_jax.float64_enabled()
        mads_jax.require_float64(allow_float32=True)
        """
    )
    assert r.returncode == 0, r.stderr


def test_enable_float64_switches_jax_to_64_bit() -> None:
    r = _run(
        """
        import mads_jax, jax.numpy as jnp
        mads_jax.enable_float64()
        assert mads_jax.float64_enabled()
        assert jnp.zeros(()).dtype == jnp.float64
        mads_jax.require_float64()
        """
    )
    assert r.returncode == 0, r.stderr


def test_environment_variable_is_honoured() -> None:
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run(
        [sys.executable, "-c", "import mads_jax; mads_jax.require_float64()"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
    )
    assert r.returncode == 0, r.stderr
