# Examples

Three models live in `examples/`, each built against its own ontology, and each runs end to end.
The audit rows below come from `audit(model)` on each example, and
`tests/integration/test_coherence.py` checks them on every change.

| Example | Audit row | What it shows |
|---|---|---|
| [Epidemic with household and work contacts](#epidemic-with-household-and-work-contacts) | C0 ● C1 – C2 ● C3 – C4 ● C5 ● (not a MADS) | two relations, a dated institution, alternative closures chosen by search, a validation target |
| [Bounded-confidence opinion dynamics](#bounded-confidence-opinion-dynamics) | C0 ● C1 – C2 – C3 – C4 ∘ C5 ● (not a MADS) | a model with nothing conserved, and smooth stand-ins for a distance and a threshold |
| [A small stock-flow consistent economy](#a-small-stock-flow-consistent-economy) | C0 ● C1 ● C2 ● C3 ● C4 ● C5 ● (MADS) | every characteristic satisfied: households, firms and banks, double-entry money, bilateral loans |

## Epidemic with household and work contacts

`examples/sir_typed_contacts/`: people move from susceptible to infected to recovered.
Infection spreads along two relations, households and workplaces, and a stay-at-home decree
(a tier-1 institution valid for 2020) switches workplace contacts off in the weeks it is in
force. Transmission has two alternative closures, a smooth threshold and a frequency-dependent
rule, and gradient-free search can choose between them while gradients fit the rates. The
final share of people recovered is a tier-2 regularity, linked to an observation, so
`validate` compares the model with it.

```python
from examples.sir_typed_contacts.ontology import build_ontology
from examples.sir_typed_contacts.sir_model import build_model, opening

model = build_model(build_ontology(n_people=1_000), select={"transmission": "threshold"})
state, statics = opening(model)
```

## Bounded-confidence opinion dynamics

`examples/opinion_dynamics/`: each agent holds an opinion and moves towards the opinions of the
contacts within a confidence bound of its own. Nothing is conserved, so the ontology has no
tier-0 identity, and the model shows the package working without a ledger. The distance
between opinions and the bound itself are smooth stand-ins (`abs_logcosh` and `step_cubic`).

## A small stock-flow consistent economy

`examples/small_sfc_economy/`: 40 households, 8 firms and 2 banks. In a stock-flow consistent
economy every payment is a debit to one balance sheet and an equal credit to another, so money
is neither created nor lost unseen. Households hold deposits at banks; firms pay wages, sell
goods and borrow along a bilateral loan relation whose principal is a stock on each edge.
Nobody pays out more than they hold: wages, purchases and repayments are rationed
proportionally (`smooth.ration`) by deposits and inventories. Pricing reads last step's average
price, which closes the loop between agents and the aggregate they produce. It is the one
example that satisfies all six characteristics.
