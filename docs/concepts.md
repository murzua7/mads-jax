# Concepts

## The model class

A multi-agent differentiable simulator (MADS) is a simulation of many interacting agents, of
several kinds, in which every step can be differentiated, so its parameters can be fitted by
gradient methods. The paper that defines the class lists six characteristics in its Table 2,
labelled C0 to C5 (characteristic 0 to characteristic 5). mads-jax builds models of the class and marks each one against the six, with a reason
for each mark: `●` satisfied, `∘` partial, `–` absent.

| Mark | Characteristic | Satisfied when |
|---|---|---|
| C0 | differentiable through discrete decisions | every regime switch a trained parameter reaches is a named smooth stand-in |
| C1 | agents of several kinds | the model has more than one agent type |
| C2 | several kinds of relation | the model has more than one relation |
| C3 | feedback between agents and aggregates | some mechanism reads a published observation or an aggregate of the agents' state |
| C4 | a structural prior ranked by certainty | every declared tier-0 invariant (whether conservation or a domain identity) holds by construction, and some regularity is linked to an observation the model implements |
| C5 | learning confined to what the prior leaves open | only tier-3 parameters train |

A model is a MADS when all six are satisfied, a partial instance when none is absent, and not a
MADS otherwise. The audit checks structure, not truth: a tier is the author's judgement, written
down where a reader can contest it.

## Tiers of certainty

Every entry of an ontology carries a tier, which says how certain the statement is and so how
the model may use it.

| Tier | What it holds | Example | How the model uses it |
|---|---|---|---|
| 0 | constitutive invariants, true by definition of the domain | double-entry balance in economics, `S + I + R = N` in epidemiology, or exclusive-choice ballot simplexes (`yes + abstain + no = 1`) in politics | enforced exactly, as a hard constraint |
| 1 | institutions, true over a dated period | a stay-at-home decree for the weeks it was in force | a dated rule, refused outside its validity window |
| 2 | regularities, observed across countries or periods | the share of people infected by the end of an outbreak | a validation target, out of the loss by default |
| 3 | behaviour, a hypothesis | how infection depends on contacts at home | a closure training may change |

Each tiered entry also carries a credential, a rank from 1 to 4 and a source. Rank 1 is a
constitutive proof and rank 4 a fit within one sample. The ontology check enforces the
consistency rules: tier 0 needs rank 1, tier 1 needs rank 2 or better and a validity window (the dates over which it holds), a
regularity cannot rest on rank 4, and a mechanism sits at tier 2 or 3. A mechanism also states
its generative process (how its data could arise, at least 200 characters) and its consequences
(what follows from it, at least 100), so the hypothesis can be judged before any code runs.

## Stocks, flows and the ledger

A stock is a quantity an agent holds, such as deposits or infected people. A flow moves stocks,
and the ontology gives each flow its legs: which stocks it moves and with what sign. The ledger
posts every flow on each of its legs, so a payment leaves one balance sheet and enters another
in the same step.

Each stock says how it is conserved:

- as a side of a financial instrument (deposits are a household's asset and a bank's
  liability, and the two sides sum to zero);
- as a member of a conserved group (susceptible, infected and recovered people);
- or marked `unconserved`, a declared departure the audit lists, such as an inventory that
  production creates and sales destroy.

The ontology check decides from the coefficients alone that every transfer balances. The roll
(the loop that steps the model forward in time) checks conserved totals at every step against a rounding bound of 4·n·u·M, where u is the unit
roundoff of float64, n the number of terms summed and M the summed magnitudes.

## Relations and where their links come from

A relation is a kind of link between two agent types, and its `weights` field says where the
links come from. `observed` links are read from data, `reconstructed` ones are an ensemble of
sampled networks, `learned` ones are tier-3 parameters, and `state` links move during the run.
`assumed` links are fixed for the whole run by a stated rule, with a `rule_kind` saying whether
the rule is deterministic or a seeded draw (then naming the seed). `pooled` relations are
all-to-all with no stored links: a market that clears by totals, where a flow is posted by what
each payer pays and what each payee receives. A closure returns the two as
`Margins(paid=..., received=...)`, and the ledger posts each to its own side. The margins are
read as a pool among all agents: an agent that has left neither pays nor receives, and the pool
shrinks with it, each side scaled by the live share of the other side's gross volume. So a
closure that computes received from every payer's amount cannot create money when a payer has
left, and with every agent alive nothing is scaled. Closures return both margins over all agents,
ungated, and the ledger applies departures. A closure that applies alive masks to one margin and
not the other is counted twice, and `margin_imbalances` reports it as a fault; gating both margins
does no harm. The journal records the gap between the two
totals as `<flow>.imbalance`, beside its rounding bound `<flow>.bound`.
A flow may declare why a gap is expected (its `departure`), and `ledger.margin_imbalances` reads
the journal: a gap beyond rounding is expected on such a flow and a fault on any other. The audit
counts only relations with stored links toward C2, and lists pooled ones as mean-field markets.

## Published observations

An observation maps the state to an output that is scored or compared with data. A `published`
observation is also read by mechanisms a step later, as agents read published statistics such as
a price index, and its `lags` name observations whose previous-step value it reads, as a growth
rate reads last step's level. An observation's tier should be the weakest of what defines it: a
formula over weights a behavioural rule sets carries that rule's tier. The package does not
check this yet. Its language cannot tell the reads that define a formula, such as a price
index's basket weights, from the values the formula measures, such as the prices. A check over
every read would put every observation of behavioural state at tier 3, a plain sum of outputs
included. A later language change gives an observation the list of its construction inputs, and
the check will read that list. Until then the tier is the modeller's declaration.

A closure reads a published observation as `obs.<name>`, and an observation's map reads a lag as
`lag.<name>`. Observations are computed at the end of the step, after the last mechanism, so both
reads are always of the previous step. The build report lists every closure read of a published
observation or an aggregate, with the reader's and the writer's step positions
(`report.statistic_reads`). The roll carries these values from step to step in `state["obs"]`.
At the opening, `simulate.with_observations` computes an observation without lags from the
opening state, and takes the opening value of one with lags from the caller, since that value
depends on the step before the opening.

A signal has the same question of timing. The mechanism that sets it writes it at its own place
in the step, so a closure that runs after the writer reads this step's value, and one that runs
before it, or the writer itself, reads last step's value. A closure names the signals it reads at
last step's value in `previous_step`, and the build refuses one it does not name, or one it names
that is in fact written earlier in the step. `report.signal_reads` lists every closure read of a
signal with its timing.

## Named sites

The audit reads the compiled program of every mechanism, so each place where a model departs
from plain differentiable arithmetic must be named:

| Call | Name in the program | Meaning |
|---|---|---|
| `smooth.relu(site, x, tau)` and the other stand-ins | `mads_smooth_<kind>__<site>` | a discrete operation replaced by a smooth one |
| `smooth.keep(site, value, reason)` | `mads_discrete__<site>` | a value kept exactly discrete on purpose, with no gradient |
| `smooth.cut(site, x, reason)` | `mads_cut__<site>` | a gradient stopped on purpose |
| `smooth.guard(site, x, reason)` | `mads_guard__<site>` | a comparison that only protects arithmetic, such as a divisor of zero |

An unnamed regime switch that a trained parameter reaches makes C0 absent: a rounding, a
sort, a select between values other than the two compared, a comparison cast into the
arithmetic, a branch on a simulated value, or a bare `stop_gradient`. A raw kink (a maximum,
minimum, absolute value or clamp) is continuous, so it is listed with its site and does not
lower the mark. A switch on a clock or an exogenous schedule, which no trained parameter
reaches, is listed as discrete and parameter-independent.

## The step

One step runs the mechanisms in the ontology's order. Each mechanism's function sees its
declared reads, its parameters and a random key, and returns the flows and signals it owns.
The ledger posts the flows at once, so the next mechanism sees the updated stocks. At the end of
the step the aggregates are computed, and the next step's mechanisms read them, a lag of one
step. Observations, conserved totals and the journal of every flow are recorded each step.

## Parameters

A parameter belongs to a mechanism or an institution, or is a temperature of a stand-in. Only
tier-3 mechanisms' parameters train by gradient. Institutions' parameters and temperatures are
held, unless the model is built with `train_temperatures=True`, which the audit marks as a
departure on C5. Parameters train in unconstrained coordinates: a positive one on its logarithm,
one in (0, 1) on its logit, and a real one as it is. Integer and categorical parameters, and the
choice among a mechanism's alternative closures, are trained by gradient-free search.
