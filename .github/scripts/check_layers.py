"""Check that module-level imports inside ``mads_jax`` follow the layer order.

Every first-level name under ``mads_jax/`` (a subpackage, or a module directly in
the package) belongs to one layer in :data:`LAYERS`, listed from lowest to
highest. A module may import, at module level, from its own layer or from any
layer below it. An import from a higher layer into a lower one is a violation.

Not checked, by design:
- imports inside functions and classes, which run on first call, after every
  module has loaded, and are how a lower layer may reach a higher one lazily;
- imports under ``if TYPE_CHECKING:``, which never run.

A first-level name missing from LAYERS is an error of its own (exit 2), so a new
module cannot dodge the check by being unlisted.

Violations that exist today are listed in ``layers_baseline.txt`` beside this
script, one ``<module> -> <layer>`` per line. The check fails only on a violation
missing from that file, so the baseline may shrink and never grow.

Usage::

    python .github/scripts/check_layers.py                  # fail on new violations
    python .github/scripts/check_layers.py --write-baseline # record the current tree
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterator
from pathlib import Path

PACKAGE = "mads_jax"
TOP = "__init__"

LAYERS: tuple[str, ...] = (
    "_version",  # the version string, imports nothing
    "_errors",  # the exception hierarchy, imports nothing
    "_precision",  # float64 policy, raises _errors types, imports JAX lazily
    "ontology",  # the typed, tiered ontology, imports no JAX
    "core",  # field kinds, layout, masks, model pytree
    "smooth",  # named stand-ins, bias formulas, exact mode, named cuts
    "ledger",  # posting templates, balance check, journal
    "relations",  # dense and sparse backends, edge quantities, state weights
    "model",  # the builder against an ontology, the jaxpr dependency record
    "simulate",  # roll, saving, batching, random keys
    "inference",  # losses, optimisers, coordinates, starts
    "audit",  # class report, identifiability, causal-claim checks
    "verifier",  # four-layer fail-closed verification stack (Layers 1 through 4)
    "compiler",  # declarative conserving simulator compiler gating Layers 1 through 3
    TOP,  # the package's own __init__, the public surface
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / PACKAGE
DEFAULT_BASELINE = Path(__file__).resolve().parent / "layers_baseline.txt"


def first_level(path: Path, root: Path) -> str:
    """The layer name of a source file: its first path part under the package root."""
    rel = path.relative_to(root)
    if rel.parts == ("__init__.py",):
        return TOP
    head = rel.parts[0]
    return head[:-3] if head.endswith(".py") else head


def module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = [PACKAGE, *rel.parts]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def module_level_imports(tree: ast.Module) -> Iterator[ast.Import | ast.ImportFrom]:
    """Imports that run when the module loads: top level, and inside top-level if/try blocks."""
    stack: list[ast.stmt] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield node
        elif isinstance(node, ast.If):
            if not _is_type_checking(node.test):
                stack.extend(node.body)
            stack.extend(node.orelse)
        elif isinstance(node, ast.Try):
            stack.extend(node.body)
            stack.extend(node.orelse)
            stack.extend(node.finalbody)
            for handler in node.handlers:
                stack.extend(handler.body)


def _resolve_relative(node: ast.ImportFrom, mod: str, is_package: bool) -> str:
    base = mod.split(".") if is_package else mod.split(".")[:-1]
    up = node.level - 1
    if up > len(base) - 1:
        raise ValueError(f"relative import beyond the package in {mod}")
    base = base[: len(base) - up] if up else base
    return ".".join([*base, node.module] if node.module else base)


def targets(node: ast.Import | ast.ImportFrom, mod: str, is_package: bool) -> Iterator[str]:
    """Dotted names inside the package that an import statement reaches."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name
        return
    source = _resolve_relative(node, mod, is_package) if node.level else (node.module or "")
    if source == PACKAGE:
        # "from mads_jax import x": x is a first-level module or a name defined in __init__.
        for alias in node.names:
            yield f"{PACKAGE}.{alias.name}"
    else:
        yield source


def target_layer(dotted: str, known: set[str]) -> str | None:
    """The layer a dotted name belongs to, or None if it is outside the package."""
    parts = dotted.split(".")
    if parts[0] != PACKAGE:
        return None
    if len(parts) == 1:
        return TOP
    return parts[1] if parts[1] in known else TOP


def find_violations(root: Path) -> tuple[list[str], list[str]]:
    """(violations as '<module> -> <layer>', unassigned first-level names)."""
    rank = {name: i for i, name in enumerate(LAYERS)}
    files = sorted(root.rglob("*.py"))
    present = {first_level(f, root) for f in files}
    unassigned = sorted(present - set(rank))
    violations: set[str] = set()
    for path in files:
        src_layer = first_level(path, root)
        if src_layer not in rank:
            continue
        mod = module_name(path, root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in module_level_imports(tree):
            for dotted in targets(node, mod, path.name == "__init__.py"):
                layer = target_layer(dotted, set(rank) - {TOP})
                if layer is None or layer == src_layer:
                    continue
                if rank[layer] > rank[src_layer]:
                    violations.add(f"{mod} -> {layer}")
    return sorted(violations), unassigned


def read_baseline(path: Path) -> set[str]:
    if not path.exists():
        return set()
    lines = (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return {ln for ln in lines if ln and not ln.startswith("#")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the package directory")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args(argv)

    violations, unassigned = find_violations(args.root)
    if unassigned:
        for name in unassigned:
            print(f"UNASSIGNED {name}: add it to LAYERS in check_layers.py")
        return 2
    if args.write_baseline:
        header = "# Known layer violations. This file may shrink and never grow.\n"
        args.baseline.write_text(header + "".join(v + "\n" for v in violations), encoding="utf-8")
        print(f"baseline written: {len(violations)} violation(s)")
        return 0
    baseline = read_baseline(args.baseline)
    new = [v for v in violations if v not in baseline]
    stale = sorted(baseline - set(violations))
    for v in stale:
        print(f"STALE baseline entry, no longer a violation: {v} (run --write-baseline)")
    for v in new:
        print(f"VIOLATION {v}: a lower layer imports a higher one at module level")
    if new:
        return 1
    print(f"layers clean: {len(violations)} known violation(s), {len(new)} new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
