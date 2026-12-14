<p align="center">
  <img src="docs/assets/banner.svg" alt="mads-jax logo and title" width="100%">
</p>

<p align="center">
  <a href="https://github.com/murzua7/mads-jax/actions/workflows/ci.yml"><img alt="Continuous integration" src="https://github.com/murzua7/mads-jax/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Version 0.2.0-dev" src="https://img.shields.io/badge/version-0.2.0--dev-6250d6">
  <img alt="Python 3.12 and 3.13" src="https://img.shields.io/badge/python-3.12%20%7C%203.13-3776ab?logo=python&logoColor=white">
  <img alt="float64 throughout" src="https://img.shields.io/badge/precision-float64-a5b4fc">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-lightgrey">
</p>

<p align="center">
  <a href="docs/getting-started.md"><b>Getting started</b></a> ·
  <a href="docs/concepts.md"><b>Concepts</b></a> ·
  <a href="docs/guide.md"><b>User guide</b></a> ·
  <a href="docs/standins.md"><b>Smooth stand-ins</b></a> ·
  <a href="docs/examples.md"><b>Examples</b></a> ·
  <a href="docs/reference/index.md"><b>Reference</b></a>
</p>

---

A **multi-agent differentiable simulator (MADS)** is a simulation of many interacting agents of
several kinds whose every step can be differentiated, so its parameters can be fitted by
gradient methods. mads-jax builds such models on JAX (Google's library for array computing and
automatic differentiation), in a fixed order: first write down what the simulated system
contains and how certain each statement is, then build the model against that declaration,
then simulate, fit and audit it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg">
  <img alt="The five steps: ontology, model, simulate, fit, audit, with evidence returning to the ontology" src="docs/assets/workflow-light.svg">
</picture>

## Features

- 🧭 **An ontology with tiers of certainty.** Identities, dated institutions, observed
  regularities and behavioural hypotheses are declared apart, each with its evidence, and
  checked before any code runs. It saves to a TOML (Tom's Obvious Minimal Language) file with a
  content hash that every model records.
- 🔒 **A model that cannot drift from its ontology.** The build refuses undeclared reads, flows a
  mechanism does not own, hidden constant arrays and calls back to the host.
- 📒 **Double-entry accounting.** Every flow is posted on every leg, and conserved totals are
  checked at each step against a rounding bound.
- 〰️ **30 named smooth stand-ins** for floors, minima, steps, rounding, choices, ranks and
  rationing, each with an exact mode, its bias at the kink and a note on when to use it.
- 🎲 **Gradient and gradient-free training together**: OpenES (OpenAI's evolution strategies),
  EGGROLL (low-rank evolution strategies), CMA-ES (Covariance Matrix Adaptation Evolution
  Strategy), categorical and integer search, and Levenberg-Marquardt, in hybrid steps that fit
  continuous parameters by gradient and discrete ones by search.
- 🔍 **An audit against the model class**: the six marks of the paper's Table 2 with a reason
  for each, identifiability of the trained parameters, causal claims checked against
  derivatives, regularities validated against a run, and a four-layer fail-closed conserving
  compiler (`mads_jax.verifier`, `mads_jax.compiler`).

## A quick look

```python
import jax.numpy as jnp
from mads_jax.model import Model
from mads_jax.simulate import simulate
from mads_jax.audit import audit

m = Model(onto)  # onto: an Ontology that passes onto.check()
m.param("beta", 0.3, "positive", mechanism="transmission")
m.param("gamma", 0.1, "unit", mechanism="recovery")


@m.implements("transmission", reads=("people.s", "people.i", "rel.household"))
def infect(q, p):
    contacts = q.rel.household.push(q.people.i)
    return {"infection": (1.0 - jnp.exp(-p.beta * contacts)) * q.people.s}


@m.implements("recovery", reads=("people.i",))
def recover(q, p):
    return {"recovering": p.gamma * q.people.i}


m.observe("prevalence", lambda q: jnp.mean(q.people.i))
model = m.build()  # refuses anything the ontology does not declare
final, traj = simulate(model, model.init_params(), state, statics, steps=30, key=key)
print(audit(model).table_row())  # C0 ∘ C1 – C2 – C3 – C4 ∘ C5 ●  (not a MADS)
```

The whole example, from an empty ontology to a fitted and audited model, is in
[Getting started](docs/getting-started.md), and a test runs it on every change.

## Smooth stand-ins

A discrete decision, such as "sell the smaller of demand and stock" or "infect if exposure
passes a threshold", has no useful gradient. mads-jax replaces each with a named smooth
stand-in whose temperature sets how closely it follows the exact operation, and records where
it did so, so the audit can list every smoothed decision.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/standins-dark.svg">
  <img alt="Eight smooth stand-ins drawn against the exact operations they replace" src="docs/assets/standins-light.svg">
</picture>

See [the catalogue](docs/standins.md) for all 30, their biases and when to use each.

## Examples

| Example | Audit row | What it shows |
|---|---|---|
| [Epidemic with household and work contacts](examples/sir_typed_contacts) | C0 ● C1 – C2 ● C3 – C4 ● C5 ● | two relations, a dated institution, closures chosen by search |
| [Bounded-confidence opinion dynamics](examples/opinion_dynamics) | C0 ● C1 – C2 – C3 – C4 ∘ C5 ● | a model with nothing conserved |
| [A small stock-flow consistent economy](examples/small_sfc_economy) | C0 ● C1 ● C2 ● C3 ● C4 ● C5 ● | all six characteristics: a full MADS |

## Install

Install from GitHub with Python 3.12 or newer:

```bash
uv add "mads-jax @ git+https://github.com/murzua7/mads-jax.git"
```

mads-jax computes in float64 and never changes JAX's settings on import: call
`mads_jax.enable_float64()`, or set `JAX_ENABLE_X64=1`, before building a model.

## Documentation

The documentation is in [`docs/`](docs/index.md) and reads on GitHub as it stands. It also
builds into a searchable site with MkDocs and the Material theme:

```bash
uv run --group docs mkdocs build    # writes the site to site/; open site/index.html
```

The [reference](docs/reference/index.md) is generated from the code by
`docs/scripts/gen_reference.py`, and continuous integration fails if it falls out of date.

## Status

Version `0.2.0.dev0` provides the ontology layer (including constitutive Tier-0 invariants, a
three-way Tier-1 split, goal ontologies and gap registers), the state layout and double-entry ledger,
the 30 smooth stand-ins, the trace-checked model builder, the simulation loop, gradient and
gradient-free training, the model-class audit, and the four-layer fail-closed conserving compiler.
Changes across releases are recorded in the [changelog](CHANGELOG.md).

## Development

```bash
uv sync                                         # Python 3.12 or newer
uv run pytest
uv run ruff check . && uv run mypy              # lint and types
uv run python .github/scripts/check_layers.py   # imports only point down the layers
uv run python .github/scripts/check_doc_names.py
uv run python docs/scripts/gen_reference.py --check
```

## Citing

If you use mads-jax, please cite it with the metadata in [`CITATION.cff`](CITATION.cff).

## Licence

Apache License, Version 2.0. See [LICENSE](LICENSE).
