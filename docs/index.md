<p align="center">
  <img src="assets/logo.svg" alt="mads-jax logo" width="190">
</p>

# mads-jax

**Multi-agent differentiable simulators, built from a typed ontology.**

A multi-agent differentiable simulator (MADS) is a simulation of many interacting agents of
several kinds whose every step can be differentiated, so its parameters can be fitted by
gradient methods, with JAX (Google's library for array computing and automatic
differentiation) doing the differentiation. mads-jax builds such models in a fixed order: first
write down what the simulated system contains and how certain each statement is, then build the
model against that declaration, then simulate, fit and audit it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
  <img alt="The five steps: ontology, model, simulate, fit, audit, with evidence returning to the ontology" src="assets/workflow-light.svg">
</picture>

## Features

- **An ontology with tiers of certainty.** Identities, dated institutions, observed regularities
  and behavioural hypotheses are declared apart, each with its evidence, and checked before any
  code runs. It saves to a TOML (Tom's Obvious Minimal Language) file with a content
  hash, and every model records the hash.
- **A model that cannot drift from its ontology.** The build refuses undeclared reads, flows a
  mechanism does not own, hidden constant arrays and calls back to the host.
- **Double-entry accounting.** Every flow is posted on every leg, and conserved totals are
  checked at each step against a rounding bound.
- **30 named smooth stand-ins** for floors, minima, steps, rounding, choices, ranks and rationing,
  each with an exact mode, its bias at the kink and a note on when to use it.
- **Gradient and gradient-free training together**: OpenES (OpenAI's evolution strategies),
  EGGROLL (low-rank evolution strategies), CMA-ES (Covariance Matrix Adaptation Evolution
  Strategy), categorical and integer search, and Levenberg-Marquardt, in hybrid steps that fit continuous parameters by
  gradient and discrete ones by search.
- **An audit against the model class**: the six marks of the paper's Table 2 with a reason for
  each, identifiability of the trained parameters, causal claims checked against derivatives, and
  regularities validated against a run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/standins-dark.svg">
  <img alt="Eight smooth stand-ins drawn against the exact operations they replace" src="assets/standins-light.svg">
</picture>

## Where to go next

| Page | What it covers |
|---|---|
| [Getting started](getting-started.md) | install, then a small epidemic built, run, fitted and audited in six steps |
| [Concepts](concepts.md) | the six characteristics, the tiers of certainty, the ledger, named sites |
| [User guide](guide.md) | every part of the workflow in more depth |
| [Short handbook](handbook.md) | standalone 13-page plain-language handbook with worked code example (PDF and LaTeX source) |
| [Smooth stand-ins](standins.md) | the catalogue of stand-ins, and when to use each |
| [Examples](examples.md) | an epidemic, opinion dynamics and a small economy |
| [Reference](reference/index.md) | every public function and class, generated from the code |
