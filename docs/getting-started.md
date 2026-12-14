# Getting started

This page builds a small epidemic simulator from nothing, in six steps: declare what the system
contains, write its behaviour, give it a starting state, run it, fit a parameter to data, and
audit it. Every block runs as written, in order, and a test runs them on every change
(`tests/docs/test_guide.py`).

## Install

mads-jax needs Python 3.12 or newer and JAX. Install from GitHub:

```bash
uv add "mads-jax @ git+https://github.com/murzua7/mads-jax.git"
# or, for development
git clone https://github.com/murzua7/mads-jax.git && cd mads-jax && uv sync
```

mads-jax computes in float64 (double precision) and never changes JAX's settings on import, so
switch float64 on once, before building a model.

## 1. Declare the system: the ontology

An ontology lists what the simulated system contains: the kinds of agent, the quantities they
hold, the relations between them, the flows that move quantities, and the behavioural
mechanisms that drive the flows. Every mechanism says how its data could arise and what follows
from it, so a reader can judge the hypothesis before any code runs.

```python
import jax
import jax.numpy as jnp

import mads_jax
from mads_jax.ontology import Ontology

mads_jax.enable_float64()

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
onto.agent_type("people", capacity=400)
for c in ("s", "i", "r"):
    onto.quantity("people", c, kind="stock", unit="persons")
onto.conserved("population", ["people.s", "people.i", "people.r"], credential="rank 1: definition")
onto.relation("household", "people", "people", capacity=1_600, weights="observed")
for name, closure in (("transmission", "household_contacts"), ("recovery", "constant_rate")):
    onto.mechanism(
        name,
        closures=[closure],
        credential="rank 3: an illustrative source",
        generative_process=HOW,
        consequences=SO,
    )
onto.flow("infection", {"people.s": -1, "people.i": +1}, mechanism="transmission")
onto.flow("recovering", {"people.i": -1, "people.r": +1}, mechanism="recovery")
onto.observation("prevalence", reads=["people.i"], credential="rank 1: definition", tier=0)
onto.opening("ten people ill, every fortieth person", sources=["synthetic"])
print(onto.check())  # []: no warnings, and an error would have raised
```

`check()` refuses an ontology whose flows do not balance, whose stocks nothing moves, or whose
entries break a tier rule. The conserved group tells the ledger that susceptible, infected and
recovered people always add up to the same population.

## 2. Write the behaviour: the model

Each mechanism gets one function. It declares what it reads and returns the flows its mechanism
owns, and the build refuses anything else: an undeclared read, a flow the mechanism does not
own, a hidden constant array, a call back to the host.

```python
from mads_jax.model import Model

m = Model(onto)
m.param("beta", 0.3, "positive", mechanism="transmission")
m.param("gamma", 0.1, "unit", mechanism="recovery")


@m.implements("transmission", reads=("people.s", "people.i", "rel.household"))
def infect(q, p):
    contacts = q.rel.household.push(q.people.i)  # infected people at home, per person
    return {"infection": (1.0 - jnp.exp(-p.beta * contacts)) * q.people.s}


@m.implements("recovery", reads=("people.i",))
def recover(q, p):
    return {"recovering": p.gamma * q.people.i}


m.observe("prevalence", lambda q: jnp.mean(q.people.i))
model = m.build()
```

## 3. Give it a starting state

`model.zeros()` returns arrays of the right shapes. Fill in the households (groups of four) and
the people ill at the start.

```python
import numpy as np

state, statics = model.zeros()
people = np.arange(400)
pairs = np.array([(a, b) for a in people for b in people[people // 4 == a // 4] if a != b])
src, dst, active = np.zeros(1_600, np.int32), np.zeros(1_600, np.int32), np.zeros(1_600)
src[: len(pairs)], dst[: len(pairs)], active[: len(pairs)] = pairs[:, 0], pairs[:, 1], 1.0
statics["relations"]["household"]["src"] = jnp.asarray(src)
statics["relations"]["household"]["dst"] = jnp.asarray(dst)
state["relations"]["household"]["active"] = jnp.asarray(active)
ill = (people % 40 == 0).astype(float)  # 10 people ill at the start
state["agents"]["people"]["i"] = jnp.asarray(ill)
state["agents"]["people"]["s"] = jnp.asarray(1.0 - ill)
```

## 4. Run it

```python
from mads_jax.simulate import simulate

final, traj = simulate(model, model.init_params(), state, statics, steps=30, key=jax.random.key(0))
print(traj.observations["prevalence"][:4])  # [0.04   0.0528 0.0607 0.0632]
print(traj.totals["group:population"][-1])  # 400.0, to rounding
```

Every flow is booked twice, out of one stock and into another, so the population stays at 400
over the whole run. The trajectory also records every flow and every conserved total at every
step.

## 5. Fit a parameter to data

The whole run is differentiable, so a parameter can be fitted by gradient methods. Here the data
come from the model itself with a transmission rate of 0.5, and Levenberg-Marquardt (a gradient
method for least squares) recovers it from the starting value of 0.3.

```python
from mads_jax.inference import lm_refit


def prevalence(raw):
    return simulate(model, raw, state, statics, 30, jax.random.key(0))[1].observations["prevalence"]


data = prevalence(dict(model.init_params(), beta=jnp.log(0.5)))  # synthetic data from beta = 0.5
trained, _, held = model.split(model.init_params())
fitted = lm_refit(lambda g, h: prevalence({**g, **h}) - data, trained, held, iterations=30)
print(model.values({**fitted, **held})["beta"])  # 0.5
```

Positive parameters train on their logarithm, so `beta=jnp.log(0.5)` sets the raw value, and
`model.values` turns raw values back into the model's.

## 6. Audit it

The audit marks the model against the six characteristics of the model class in the paper's
Table 2, and says why for each mark.

```python
from mads_jax.audit import audit

report = audit(model)
print(report.table_row())  # C0 ∘ C1 – C2 – C3 – C4 ∘ C5 ●  (not a MADS)
for mark, (symbol, reason) in report.row.items():
    print(mark, symbol, reason)
```

This epidemic is not a full multi-agent differentiable simulator (MADS): it has one kind of
agent and one kind of relation, nothing aggregate feeds back into behaviour, and it declares no
validation target. The [concepts page](concepts.md) explains each characteristic, and the
[small economy example](examples.md) is one that satisfies all six.

## Next

- [Concepts](concepts.md): tiers of certainty, the six characteristics, and what the checks enforce.
- [User guide](guide.md): every part of the workflow in more depth.
- [Smooth stand-ins](standins.md): the 30 smooth versions of discrete operations, and when to use each.
- [Reference](reference/index.md): every public function and class.
