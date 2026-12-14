"""Importing the package must not import JAX (the ontology layer needs none)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_import_mads_jax_does_not_import_jax() -> None:
    code = (
        "import sys, mads_jax\n"
        "loaded = sorted(m for m in sys.modules if m == 'jax' or m.startswith('jax.'))\n"
        "assert not loaded, loaded\n"
        "print(mads_jax.__version__)\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, check=False
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip()
