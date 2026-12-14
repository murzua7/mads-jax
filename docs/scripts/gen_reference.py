"""Write the function reference from the code: one page per module, an index, and the catalogue
of smooth stand-ins, in the manner of R's reference pages.

Every public name of every public module gets its signature, its docstring and a link to its
source. The pages are committed, so GitHub shows them without a build, and continuous integration
runs this script with ``--check``, which fails when a page no longer matches the code.

    uv run python docs/scripts/gen_reference.py           # write the pages
    uv run python docs/scripts/gen_reference.py --check   # exit 1 if any page is stale
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/murzua7/mads-jax/blob/main"

MODULES = [
    ("mads_jax", "Top level", "Precision policy and the errors every part raises."),
    ("mads_jax.ontology", "Ontology", "Declare what the simulated system contains, tier by tier."),
    ("mads_jax.ontology.io", "Ontology files", "Save and load an ontology as TOML, with a content hash."),
    ("mads_jax.core", "Layout", "The state's arrays, generated from an ontology."),
    ("mads_jax.ledger", "Ledger", "Double-entry posting and conserved totals."),
    ("mads_jax.smooth", "Smooth stand-ins", "Named smooth versions of discrete operations, cuts and guards."),
    ("mads_jax.relations", "Relations", "Operations along the edges of a relation."),
    ("mads_jax.model", "Model", "Build a simulator against its ontology."),
    ("mads_jax.simulate", "Simulation", "Step a built model forward in time."),
    ("mads_jax.inference", "Training", "Gradient, gradient-free and hybrid training."),
    ("mads_jax.audit", "Audit", "Table 2 marks, identifiability, causal claims and validation."),
    ("mads_jax.verifier", "Verifier", "Four-layer fail-closed verification stack and epistemic certificates."),
    ("mads_jax.compiler", "Compiler", "Declarative conserving simulator compiler gating Layers 1 through 3."),
]  # fmt: skip


def slug(module: str) -> str:
    return module.replace(".", "-")


def md(text: str) -> str:
    """A docstring as Markdown: reStructuredText's double backticks become single ones, and the
    stand-ins' 'Use when:' and 'Why:' lines become bold labels."""
    text = inspect.cleandoc(text or "")
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r"^(Use when|Why):", r"**\1:**", text, flags=re.M)
    return text


def summary(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    first = doc.strip().split("\n\n")[0].replace("\n", " ")
    first = re.sub(r"``([^`]+)``", r"`\1`", first)
    return first.split(". ")[0].rstrip(".") + "." if first else ""


def source_link(obj: Any) -> str:
    try:
        path = Path(inspect.getsourcefile(obj) or "").resolve().relative_to(ROOT)
        line = inspect.getsourcelines(obj)[1]
    except (TypeError, OSError, ValueError):
        return ""
    return f"[source]({REPO_URL}/{path.as_posix()}#L{line})"


def cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    text = re.sub(r"\|([^|]+)\|", r"abs(\1)", str(text))  # |x| as abs(x): no pipe in a cell
    return text.replace("|", "\\|")


def param(p: inspect.Parameter) -> str:
    """A parameter as written in code, with its annotation unquoted."""
    prefix = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
    text = prefix + p.name
    if p.annotation is not p.empty:
        text += f": {p.annotation if isinstance(p.annotation, str) else inspect.formatannotation(p.annotation)}"
    if p.default is not p.empty:
        text += f" = {p.default!r}"
    return text


def signature(name: str, obj: Any) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return name
    params: list[str] = []
    for p in sig.parameters.values():
        if p.kind == p.KEYWORD_ONLY and not any(x.startswith("*") for x in params):
            params.append("*")
        params.append(param(p))
    empty = sig.return_annotation is inspect.Signature.empty or inspect.isclass(obj)
    ret = "" if empty else f" -> {sig.return_annotation}"
    one_line = f"{name}({', '.join(params)}){ret}"
    if len(one_line) <= 88:
        return one_line
    return f"{name}(\n" + "".join(f"    {p},\n" for p in params) + f"){ret}"


def kind(obj: Any) -> str:
    if inspect.isclass(obj):
        return "dataclass" if dataclasses.is_dataclass(obj) else "class"
    if callable(obj):
        return "function"
    return "constant"


def document(name: str, obj: Any) -> list[str]:
    k = kind(obj)
    out = [f"### `{name}`", "", f"*{k}* {source_link(obj)}".rstrip(), ""]
    if k == "constant":
        value = repr(obj) if len(repr(obj)) < 120 else f"<{type(obj).__name__}>"
        out += ["```python", f"{name} = {value}", "```", ""]
        return out
    out += ["```python", signature(name, obj), "```", ""]
    doc = md(inspect.getdoc(obj) or "")
    if doc:
        out += [doc, ""]
    if dataclasses.is_dataclass(obj):
        fields = dataclasses.fields(obj)
        if fields:
            out += ["| Field | Type | Default |", "|---|---|---|"]
            for f in fields:
                if f.default is not dataclasses.MISSING:
                    default = f"`{f.default!r}`"
                elif f.default_factory is not dataclasses.MISSING:
                    default = "*factory*"
                else:
                    default = "*required*"
                out.append(f"| `{f.name}` | `{f.type}` | {default} |")
            out.append("")
    if inspect.isclass(obj):
        members = [
            (n, m)
            for n, m in vars(obj).items()
            if not n.startswith("_")
            and (callable(m) or isinstance(m, property | staticmethod | classmethod))
        ]
        for n, m in sorted(members):
            target = m.fget if isinstance(m, property) else getattr(obj, n)
            label = f"{name}.{n}"
            out += [f"#### `{label}`", ""]
            if isinstance(m, property):
                out += ["*property*", ""]
            else:
                out += ["```python", signature(n, target), "```", ""]
            mdoc = md(inspect.getdoc(target) or "")
            if mdoc and mdoc != md(inspect.getdoc(obj) or ""):
                out += [mdoc, ""]
    return out


def module_page(module: str, title: str, blurb: str) -> str:
    mod = importlib.import_module(module)
    names = sorted(getattr(mod, "__all__", []), key=lambda n: (n.startswith("_"), n.lower()))
    out = [f"# {title}: `{module}`", "", blurb, ""]
    doc = md(inspect.getdoc(mod) or "")
    if doc:
        out += [doc, ""]
    out += ["## Contents", "", "| Name | Kind | Summary |", "|---|---|---|"]
    for n in names:
        obj = getattr(mod, n)
        anchor = n.lower().replace("_", "_")
        out.append(
            f"| [`{n}`](#{anchor}) | {kind(obj)} | {summary(obj) if kind(obj) != 'constant' else ''} |"
        )
    out += ["", "## Reference", ""]
    for n in names:
        out += document(n, getattr(mod, n))
    return "\n".join(out).rstrip() + "\n"


def index_page() -> str:
    out = [
        "# Reference",
        "",
        "Every public name of mads-jax, by module, generated from the code by",
        "`docs/scripts/gen_reference.py`. Each entry gives the signature, the docstring and a link",
        "to the source.",
        "",
    ]
    for module, title, blurb in MODULES:
        mod = importlib.import_module(module)
        out += [f"## [{title}]({slug(module)}.md)", "", f"`{module}`: {blurb}", ""]
        out += ["| Name | Summary |", "|---|---|"]
        for n in sorted(getattr(mod, "__all__", []), key=str.lower):
            obj = getattr(mod, n)
            text = summary(obj) if kind(obj) != "constant" else "constant"
            out.append(f"| [`{n}`]({slug(module)}.md#{n.lower()}) | {text} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def catalogue_page() -> str:
    import mads_jax.smooth as S

    out = [
        "# Smooth stand-ins",
        "",
        "A smooth stand-in replaces a discrete operation, such as a floor, a minimum, a step or a",
        "rounding, by a smooth function with a temperature `tau` that controls how closely it follows",
        "the exact one. Each is a named call (`mads_smooth_<kind>__<site>` in the compiled program),",
        "so the audit can list every place a model smooths a decision. In exact mode",
        "(`with smooth.exact():`) each returns the exact value with the stand-in's slope.",
        "",
        "This page is generated from `smooth.CATALOGUE` and the docstrings by",
        "`docs/scripts/gen_reference.py`.",
        "",
        "<picture>",
        '  <source media="(prefers-color-scheme: dark)" srcset="assets/standins-dark.svg">',
        '  <img alt="Eight smooth stand-ins drawn against the exact operations they replace"'
        ' src="assets/standins-light.svg">',
        "</picture>",
        "",
        "*Stays* is the side of the exact value the stand-in keeps to. *Bias at the kink* is the",
        "stand-in minus the exact value where the exact one has its kink, at a temperature of 1;",
        "`smooth.bias_at_kink(kind, tau)` gives it at any temperature.",
        "",
        "| Stand-in | Family | Exact form | At | Stays | Exact outside a band | Bias at the kink, tau = 1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entry in sorted(S.CATALOGUE.items(), key=lambda kv: (kv[1].family, kv[0])):
        fn = getattr(S, name, None) or getattr(S, f"{name}_", None)
        link = f"[`{name}`](reference/mads_jax-smooth.md#{(fn.__name__ if fn else name).lower()})"
        band = "yes" if entry.compact else "no"
        try:
            bias = f"{S.bias_at_kink(name, 1.0):.4g}"
        except ValueError:  # a bias that depends on the inputs, given in the docstring
            bias = "see docstring" if entry.bias is not None else "none"
        cells = [
            link,
            entry.family,
            f"`{cell(entry.exact)}`",
            cell(entry.kink),
            entry.side,
            band,
            bias,
        ]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "## When to use each", ""]
    for name, entry in sorted(S.CATALOGUE.items(), key=lambda kv: (kv[1].family, kv[0])):
        fn = getattr(S, name, None) or getattr(S, f"{name}_", None)
        if fn is None:
            continue
        doc = md(inspect.getdoc(fn) or "")
        out += [f"### `{fn.__name__}`", "", f"*{entry.family}*", "", doc, ""]
    return "\n".join(out).rstrip() + "\n"


def pages() -> dict[Path, str]:
    out = {DOCS / "reference" / "index.md": index_page(), DOCS / "standins.md": catalogue_page()}
    for module, title, blurb in MODULES:
        out[DOCS / "reference" / f"{slug(module)}.md"] = module_page(module, title, blurb)
    out[DOCS / "changelog.md"] = (ROOT / "CHANGELOG.md").read_text()
    return out


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for path, text in pages().items():
        if check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if check:
        for s in stale:
            print(f"STALE {s}: run docs/scripts/gen_reference.py")
        print(f"reference pages: {len(stale)} stale")
        return 1 if stale else 0
    print(f"wrote {len(pages())} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
