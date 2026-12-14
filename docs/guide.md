# mads-jax user guide

mads-jax builds multi-agent differentiable simulators (MADS): simulations of many interacting
agents of several types whose every step can be differentiated, so their parameters can be fitted
by gradient methods. A model is built in five steps, and each step has a check that refuses
mistakes before they reach a result.

1. Write the ontology: what the system contains and how certain each statement is.
2. Build the model against it: one small function per behavioural mechanism.
3. Simulate: step the model forward, with every flow booked through a double-entry ledger.
4. Fit: gradient methods, gradient-free search, or both in one step.
5. Audit: the model's row of the paper's Table 2, its identifiability, and its causal claims.

The three examples in `examples/` follow these steps: an epidemic with household and workplace
contacts (`sir_typed_contacts`), bounded-confidence opinion dynamics (`opinion_dynamics`), and a
small economy of households, firms and banks (`small_sfc_economy`).

## 1. The ontology

An ontology (`mads_jax.ontology.Ontology`) declares the kinds of agent, the quantities they hold,
the relations between them, the flows that move quantities, the institutions, the regularities
used as validation targets, and the behavioural mechanisms. Every tiered entry carries its tier of
certainty: tier 0 for identities enforced exactly, tier 1 for dated institutional rules, tier 2 for
regularities that serve as targets, and tier 3 for behavioural hypotheses that training may change.

```python
from mads_jax.ontology import Ontology

# A mechanism states how its data could arise (at least 200 characters) and what follows
# from it (at least 100), so a reader can judge the hypothesis.
HOW = (
    "Susceptible people meet the infected members of their household. Each infected contact "
    "carries a chance of passing the disease on, so a person's risk of infection rises with "
    "the number of infected people at home and saturates once the whole household is ill."
)
SO = (
    "Faster transmission brings an earlier and higher peak of infection, a larger final size, "
    "and a stronger effect of any rule that keeps people at home."
)

onto = Ontology("sir-household")
onto.agent_type("people", capacity=1_000)
for c in ("s", "i", "r"):
    onto.quantity("people", c, kind="stock", unit="persons")
onto.conserved("population", ["people.s", "people.i", "people.r"], credential="rank 1: definition")
onto.relation("household", "people", "people", capacity=4_000, weights="observed")
onto.mechanism(
    "transmission",
    closures=["threshold", "frequency_dependent"],
    credential="rank 3: an illustrative source",
    generative_process=HOW,
    consequences=SO,
)
onto.mechanism(
    "recovery",
    closures=["constant_rate"],
    credential="rank 3: an illustrative source",
    generative_process=HOW,
    consequences=SO,
)
onto.flow("infection", {"people.s": -1, "people.i": +1}, mechanism="transmission")
onto.flow("recovering", {"people.i": -1, "people.r": +1}, mechanism="recovery")
onto.observation("prevalence", reads=["people.i"], credential="rank 1: definition", tier=0)
onto.check()
```

Relations say where their links come from (`weights`): `observed`, `reconstructed`, `learned`,
`state`, `assumed` (fixed by a stated rule, with its `rule_kind`) or `pooled` (all-to-all with no
stored links, posted by margins). Observations may be `published`, so mechanisms read them a step
later, and may read last step's values through `lags`. The concepts page explains both.

`check()` refuses an ontology that breaks a tier rule (an identity on weak evidence, an undated
institution), whose balance sheet does not close, whose transfers do not balance, or in which a
stock no flow moves or a signal no mechanism sets. Every stock says how it is conserved: through a
financial instrument, as a member of a conserved group, or by `unconserved=True`. The ontology
saves to a file in TOML (Tom's Obvious Minimal Language) with `mads_jax.ontology.io.save`, and its SHA-256 fingerprint is recorded with
every model built from it.

## 2. The model

A `Model` attaches one function to each closure of each mechanism. The function reads what it
declares and returns the flows, signals and relation changes its mechanism owns.

```python
import jax.numpy as jnp

import mads_jax.smooth as S
from mads_jax.model import Model

m = Model(onto)
m.param("beta", 0.3, "positive", mechanism="transmission")
m.param("gamma", 0.1, "unit", mechanism="recovery")
m.param("tau", 0.1, "positive", temperature=True)
reads = ("people.s", "people.i", "rel.household")


@m.implements("transmission", closure="threshold", reads=reads)
def threshold(q, p):
    contacts = q.rel.household.push(q.people.i)
    risk = S.step_cubic("infection_threshold", p.beta * contacts, 0.5, p.tau)
    return {"infection": risk * q.people.s}


@m.implements("transmission", closure="frequency_dependent", reads=reads)
def frequency_dependent(q, p):
    contacts = q.rel.household.push(q.people.i)
    return {"infection": (1.0 - jnp.exp(-p.beta * contacts)) * q.people.s}


@m.implements("recovery", reads=("people.i",))
def recover(q, p):
    return {"recovering": p.gamma * q.people.i}


m.observe("prevalence", lambda q: jnp.mean(q.people.i))
model = m.build()
```

`build()` traces every function once and refuses an undeclared read, an output the mechanism does
not own (a direct write to a stock among them), an output of the wrong shape, any array constant
inside the function, and any call back to the host. A closure reads a published observation as
`obs.<name>`, last step's value, and returns a flow along a pooled relation as
`Margins(paid=..., received=...)`, one array for the payers and one for the payees. A closure that
reads a signal at last step's value, its own or one a later mechanism sets, says so with
`previous_step`, as in `m.implements("pricing", reads=("firms.price",), previous_step=("firms.price",))`. A parameter trains by gradient only if it
belongs to a tier-3 mechanism. Institutions' parameters and smooth stand-ins' temperatures are held.

Discrete operations are replaced by named smooth stand-ins from `mads_jax.smooth`, 30 of them in
eight families, each with a docstring saying when to use it and why, and an entry in
`mads_jax.smooth.CATALOGUE` recording its exact form, its bias at the kink, the side of the exact
value it stays on, and whether it is exact outside an interval around the kink. A value that must
stay discrete is marked with `mads_jax.smooth.keep`, a gradient that must be stopped with
`mads_jax.smooth.cut`, and a comparison that only protects arithmetic, such as a divisor that is
zero for an agent with no links, with `mads_jax.smooth.guard`. Each takes a reason. On the
gradient path, the audit counts as an unnamed regime switch any rounding, sorting, float-to-integer
cast, comparison cast into the arithmetic, branch chosen by a simulated value, select between values
other than the two it compares, or bare `jax.lax.stop_gradient`. A raw kink (a maximum, minimum,
absolute value or clamp) is continuous, so it is listed with its site and does not lower the mark.
Only switches that a trained parameter reaches over the steps count; one on a clock or an
exogenous schedule is listed as discrete and parameter-independent.
`mads_jax.audit.scan_function` runs the same reading over any function, such as a step of another
simulator.

## 3. Simulation

```python
import jax
from mads_jax.simulate import simulate

state, statics = model.zeros()  # then fill the opening state and the edge indices
final, traj = simulate(model, model.init_params(), state, statics, steps=40, key=jax.random.key(0))
```

Each step runs the mechanisms in order, books every flow through the ledger, computes the
aggregates and published observations that phases read on the next step, and records
observations, conserved totals, the flow journal and any balance left on departing agents. A
model with an observation that lags another needs that observation's opening value:
`state = with_observations(model, state, statics, given={...})` before the roll. A model that reads an institution needs `dates`,
one per step, and is refused at any date outside the period over which the institution holds.
`window=k` stops gradients flowing back past every k-th step but never past the first, and
`step_offset=t` makes the roll draw the random numbers of steps t, t+1, ... of a longer roll with
the same key.

## 4. Fitting

`mads_jax.inference` holds gradient-free strategies (`OpenES`, `Eggroll`, `CategoricalSearch`,
`IntegerSearch`, and `CMAES`, matching standard Hansen defaults within a relative 1e-10)
and hybrid steps
that train gradient parameters and searched parameters together:

```python
import optax
from mads_jax.inference import CategoricalSearch, init_hybrid, make_hybrid_step

model = m.build(select={"transmission": "search"})  # search chooses the closure
grad, search, held = model.split(model.init_params())
strategy = CategoricalSearch(options=model.search_options(), learning_rate=1.0, population=8)
state = init_hybrid(strategy, optax.adam(0.05), grad, search)
step = make_hybrid_step(loss, strategy, optax.adam(0.05))
```

`make_lm_hybrid_step` uses Levenberg-Marquardt for the gradient half (its damping factor is kept
between `mu_min` and `mu_max`), and `lm_refit` refits the
gradient parameters once search has chosen, because the hybrid gradient fits the loss averaged over
the search distribution. `surrogate_curve` compares the smooth gradient with an estimate of the
exact model's, and `zero_gradient_report` names parameters whose gradient is exactly zero, with
the cause.

## 5. The audit

```python
from mads_jax.audit import audit, identifiability, check_claims

a = audit(model)
print(a.table_row())  # e.g. "C0 ● C1 ● C2 ● C3 ● C4 ● C5 ●  (MADS)"
```

`audit` scores the six characteristics by the rules of the paper's Table 2 caption and lists every
named departure. A regularity counts as a validation target (C4) only when it names an
observation the model implements, and `validate(model, trajectory)` compares that observation,
at the end of the run or as its mean, with the regularity's reference value. Given a trajectory,
`audit(model, trajectory)` runs that comparison and its C4 reason gives the gaps; without one, the
reason says the mark rests on the declaration. `identifiability`
gives the singular values of the Jacobian of whatever outputs function it is given (normally the
scored observations over a run) with respect to the parameters, and names the weakest
directions, each array entry by its index. `check_claims` reads each causal
claim of the ontology over sampled states in both smooth and exact mode. A derivative within
tolerance of zero is unknown, never a contradiction: each agreement share is over the samples that
decided (`decided`), and is `nan` when none did. The perturbed runs draw the trajectory's own
random numbers, so the check is valid for stochastic models. The small economy example is a full MADS by these rules, the
epidemic and the opinion model are not, and their audits say why.
