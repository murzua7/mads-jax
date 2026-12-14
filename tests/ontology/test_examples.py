"""The built-in example ontologies."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable

from conftest import REPO

from mads_jax.ontology import ConservedGroup, Institution, Ontology


def test_epidemic_passes_with_no_warning(example: Callable[[str], Ontology]) -> None:
    o = example("sir_typed_contacts")
    assert o.check() == []
    groups = o.of_type(ConservedGroup)
    assert list(groups) == ["population"]
    assert groups["population"].members == ("people.i", "people.r", "people.s")
    v = o.of_type(Institution)["stay_at_home"].declaration.validity
    assert v is not None and (v.start, v.end) == ("2020-01-01", "2020-12-31")


def test_opinion_model_conserves_nothing(example: Callable[[str], Ontology]) -> None:
    o = example("opinion_dynamics")
    assert o.check() == []
    assert not o.of_type(ConservedGroup)
    assert not any(q.kind == "stock" for q in o.quantities.values())


def test_ontology_layer_runs_without_jax() -> None:
    """Block every import of jax, then build and check an example ontology."""
    code = (
        "import sys, importlib.abc\n"
        "class NoJax(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'jax' or name.startswith('jax.'):\n"
        "            raise ImportError('jax is blocked in this test')\n"
        "sys.meta_path.insert(0, NoJax())\n"
        "import importlib.util\n"
        "spec = importlib.util.spec_from_file_location(\n"
        "    'ex', 'examples/sir_typed_contacts/ontology.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "from mads_jax.ontology import io\n"
        "o = m.build_ontology(); o.check(); print(io.content_hash(o))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, check=False
    )
    assert r.returncode == 0, r.stderr
    assert len(r.stdout.strip()) == 64
