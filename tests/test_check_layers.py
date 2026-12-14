"""The import-layer check, run as CI runs it, on small planted package trees."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_layers.py"
REAL_ROOT = Path(__file__).resolve().parents[1] / "mads_jax"


def _tree(tmp: Path, files: dict[str, str]) -> Path:
    root = tmp / "mads_jax"
    for rel, text in {"__init__.py": "", "_errors.py": "", **files}.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _check(root: Path, baseline: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--baseline", str(baseline), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def test_real_package_is_clean() -> None:
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


def test_downward_imports_pass(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "ontology/__init__.py": "from mads_jax._errors import MadsError\n",
            "model/__init__.py": "from mads_jax.ontology import x\nfrom .. import _errors\n",
        },
    )
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 0, r.stdout


def test_upward_import_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"ontology/__init__.py": "from mads_jax.model import build\n"})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 1
    assert "VIOLATION mads_jax.ontology -> model" in r.stdout


def test_relative_upward_import_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"ontology/entries.py": "from ..simulate import roll\n"})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 1
    assert "mads_jax.ontology.entries -> simulate" in r.stdout


def test_import_from_package_top_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"core/__init__.py": "from mads_jax import enable_float64\n"})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 1
    assert "mads_jax.core -> __init__" in r.stdout


def test_import_inside_if_block_is_checked(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"core/__init__.py": "import sys\nif sys:\n    import mads_jax.audit\n"})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 1


def test_function_level_and_type_checking_imports_are_exempt(tmp_path: Path) -> None:
    code = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from mads_jax.audit import Report\n"
        "def f():\n    from mads_jax.simulate import roll\n    return roll\n"
    )
    root = _tree(tmp_path, {"ontology/__init__.py": code})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 0, r.stdout


def test_unassigned_first_level_name_is_an_error(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"stray.py": ""})
    r = _check(root, tmp_path / "b.txt")
    assert r.returncode == 2
    assert "UNASSIGNED stray" in r.stdout


def test_baseline_suppresses_known_violation_and_reports_stale(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"ontology/__init__.py": "from mads_jax.model import build\n"})
    baseline = tmp_path / "b.txt"
    assert _check(root, baseline, "--write-baseline").returncode == 0
    assert "mads_jax.ontology -> model" in baseline.read_text()
    assert _check(root, baseline).returncode == 0
    (root / "ontology/__init__.py").write_text("", encoding="utf-8")
    r = _check(root, baseline)
    assert r.returncode == 0
    assert "STALE baseline entry" in r.stdout


def test_new_violation_beyond_baseline_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"ontology/__init__.py": "from mads_jax.model import build\n"})
    baseline = tmp_path / "b.txt"
    _check(root, baseline, "--write-baseline")
    (root / "core").mkdir()
    (root / "core/__init__.py").write_text("import mads_jax.inference\n", encoding="utf-8")
    r = _check(root, baseline)
    assert r.returncode == 1
    assert "mads_jax.core -> inference" in r.stdout
