"""Every code name the documentation mentions exists in the package.

Scans README.md, CHANGELOG.md and docs/**/*.md for code spans. A span naming ``mads_jax.<path>``
must import and resolve. A span that is a bare identifier in the package's style (snake_case with
an underscore, or CamelCase), optionally followed by ``(...)``, must be a public name of some
mads_jax module, a parameter of a public function, a field of a public dataclass, a string key the
package uses, an example folder, a name an example's ontology or records declare, a test the
verification notes cite, or a JAX primitive the audit counts, unless it is listed in ALLOWED
(names of other code that the documents quote). Exit 1 lists the names that resolve nowhere.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import inspect
import pkgutil
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPAN = re.compile(r"`([^`\n]+)`")
DOTTED = re.compile(r"^mads_jax(\.\w+)+$")
BARE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\(.*\))?$")
#: names of code outside the package that the documents quote on purpose
ALLOWED = {
    "mads_jax",  # the package itself
    "fold_in",  # jax.random.fold_in, which the roll's key schedule names
}


def package_names() -> set[str]:
    import mads_jax

    names: set[str] = set()
    for info in pkgutil.walk_packages(mads_jax.__path__, "mads_jax."):
        mod = importlib.import_module(info.name)
        names.add(info.name.rsplit(".", 1)[-1])
        for attr, value in vars(mod).items():
            if attr.startswith("__"):
                continue
            names.add(attr)
            if inspect.isfunction(value) or inspect.isclass(value):
                with contextlib.suppress(TypeError, ValueError):
                    names.update(inspect.signature(value).parameters)
            if inspect.isclass(value):
                names.update(k for k in vars(value) if not k.startswith("__"))
                if dataclasses.is_dataclass(value):
                    names.update(f.name for f in dataclasses.fields(value))
    return names


def test_names() -> set[str]:
    """Test functions and test files, which the verification notes cite."""
    names: set[str] = set()
    for path in (ROOT / "tests").rglob("test_*.py"):
        names.add(path.stem)
        names.update(re.findall(r"^def (test_\w+)", path.read_text(), flags=re.M))
    return names


def literal_names() -> set[str]:
    """Identifiers the package uses as string keys, such as a training step's report entries,
    and the example folders."""
    names = {d.name for d in (ROOT / "examples").iterdir() if d.is_dir()}
    for path in (ROOT / "mads_jax").rglob("*.py"):
        names.update(re.findall(r"[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']", path.read_text()))
    return names


def example_names() -> set[str]:
    """Names an example's ontology declares (its entries, quantities and closures), which the
    documents quote when they describe that example."""
    names: set[str] = set()
    for path in sorted((ROOT / "examples").glob("*/*.py")):
        spec = importlib.util.spec_from_file_location(
            f"docnames_{path.parent.name}_{path.stem}", path
        )
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        # an example that needs its model's imports contributes nothing rather than failing
        with contextlib.suppress(Exception):
            spec.loader.exec_module(mod)
        build = getattr(mod, "build_ontology", None)
        if callable(build):
            onto = build()
            names.update(onto.entries)
            for q in onto.quantities.values():
                names.update({q.holder, q.name, q.path})
            for e in onto.entries.values():
                names.update(getattr(e, "closures", ()))
    return names


def primitive_names() -> set[str]:
    """The JAX primitives the audit counts, which the documents name."""
    from mads_jax.audit.table import COMPARISONS, DISCRETE_PRIMITIVES

    return set(DISCRETE_PRIMITIVES) | set(COMPARISONS) | {"convert_element_type", "cond"}


def resolves(dotted: str) -> bool:
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for attr in parts[cut:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return False
        return True
    return False


def main() -> int:
    known = (
        package_names() | test_names() | literal_names() | primitive_names() | example_names()
    ) | ALLOWED
    docs = [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted((ROOT / "docs").rglob("*.md"))]
    missing: list[str] = []
    for path in docs:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            for span in SPAN.findall(line):
                span = span.strip()
                if DOTTED.match(span):
                    if not resolves(span):
                        missing.append(f"{path.relative_to(ROOT)}:{n}: {span}")
                    continue
                m = BARE.match(span)
                if not m:
                    continue
                name = m.group(1)
                styled = "_" in name.strip("_") or re.match(r"^[A-Z][a-z]+[A-Z]", name)
                if styled and name not in known:
                    missing.append(f"{path.relative_to(ROOT)}:{n}: {span}")
    for line in missing:
        print("UNKNOWN", line)
    print(f"doc names: {len(missing)} unknown")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
