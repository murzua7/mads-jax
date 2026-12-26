# Ontology: `mads_jax.ontology`

Declare what the simulated system contains, tier by tier.

The ontology layer: a typed description of the simulated system, every entry tiered.

This layer imports nothing from JAX, so an ontology can be written, checked and
reviewed on a machine without it.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`AgentType`](#agenttype) | dataclass | A kind of agent. |
| [`Claim`](#claim) | dataclass | An expected causal link between two observable quantities. |
| [`ConservedGroup`](#conservedgroup) | dataclass | Stocks whose total no internal flow changes. |
| [`CounterpartSpec`](#counterpartspec) | dataclass | Funded stock or flow counterpart perturbed alongside a cause to preserve Tier-0 balance. |
| [`CoverageReport`](#coveragereport) | dataclass | Separate goal-ontology coverage report (never blended with empirical accuracy). |
| [`Credential`](#credential) | dataclass | A rank on the credential ladder and the source that earns it. |
| [`Declaration`](#declaration) | dataclass | The tier metadata every tiered entry carries. |
| [`ElementStatus`](#elementstatus) | class | Implementation status of one goal-ontology element in a partial model version. |
| [`EPISTEMIC_STATUSES`](#epistemic_statuses) | constant |  |
| [`ExogenousInput`](#exogenousinput) | dataclass | A series that enters from outside the model, with its source and vintage. |
| [`ExogenousSector`](#exogenoussector) | dataclass | A sector outside the model that boundary flows may cross to. |
| [`Flow`](#flow) | dataclass | A named movement of quantities, produced by one mechanism. |
| [`GapEntry`](#gapentry) | dataclass | Mapping of one goal element into a specific model version. |
| [`GapRegister`](#gapregister) | dataclass | Complete mapping of a model version's partial ontology onto a GoalOntology. |
| [`GoalElement`](#goalelement) | dataclass | One element of a versioned goal ontology. |
| [`GoalOntology`](#goalontology) | dataclass | Finite, versioned target ontology with explicit boundary and dependency DAG. |
| [`GoalOntologyError`](#goalontologyerror) | class | Raised fail-closed when a goal ontology, dependency graph, or gap register is invalid. |
| [`Institution`](#institution) | dataclass | A dated rule, measured constant, or dated input. |
| [`INSTITUTION_KINDS`](#institution_kinds) | constant |  |
| [`Invariant`](#invariant) | dataclass | A domain-specific Tier-0 constitutive invariant (not limited to stock conservation). |
| [`INVARIANT_KINDS`](#invariant_kinds) | constant |  |
| [`Issue`](#issue) | dataclass | One problem found in an ontology. |
| [`Mechanism`](#mechanism) | dataclass | A behavioural hypothesis with one or more alternative closures. |
| [`MisfitSignature`](#misfitsignature) | dataclass | Pre-registered output signature expected when a goal element is simplified or absent. |
| [`Observation`](#observation) | dataclass | The map from state to an output that is scored or compared with data. |
| [`Ontology`](#ontology) | class | A typed description of the system to be simulated, with every entry tiered. |
| [`Opening`](#opening) | dataclass | How the opening state is built: sources, vintage and imputations. |
| [`PARAM_CHANNELS`](#param_channels) | constant |  |
| [`Quantity`](#quantity) | dataclass | A field held by an agent type or by a relation's edges. |
| [`RegimeScope`](#regimescope) | dataclass | Explicit regime condition and horizon scope; unmatched regimes fail closed by default. |
| [`Regularity`](#regularity) | dataclass | A pattern used as a validation target or declared soft penalty. |
| [`REGULARITY_KINDS`](#regularity_kinds) | constant |  |
| [`REGULARITY_ROLES`](#regularity_roles) | constant |  |
| [`Relation`](#relation) | dataclass | A kind of edge between two agent types, with a fixed number of edge slots. |
| [`SourceAnchor`](#sourceanchor) | dataclass | Verbatim provenance span tying a literature claim or regularity to a local source. |
| [`validate_dependency_order`](#validate_dependency_order) | function | Return True iff adding elements in `ordered_additions` respects the goal DAG. |
| [`Validity`](#validity) | dataclass | The dates over which a Tier-1 fact holds, and the regime it belongs to. |

## Reference

### `AgentType`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L42)

```python
AgentType(
    name: str,
    capacity: int,
    opening_count: int,
    turnover_mechanism: str | None = None,
    description: str = '',
    count_rule: str = '',
)
```

A kind of agent. `capacity` slots exist for the whole run.

Without turnover every slot is alive and `opening_count` equals the
capacity. With turnover an alive mask marks the occupied slots, and entry and
exit are flows of `turnover_mechanism`. `count_rule` says where the count
comes from, for example data or an assumption, with its source.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `capacity` | `int` | *required* |
| `opening_count` | `int` | *required* |
| `turnover_mechanism` | `str | None` | `None` |
| `description` | `str` | `''` |
| `count_rule` | `str` | `''` |

### `Claim`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L298)

```python
Claim(
    name: str,
    cause: str,
    effect: str,
    sign: str,
    lag: str,
    declaration: Declaration,
    source_anchor: SourceAnchor | None = None,
    counterpart: CounterpartSpec | None = None,
    regime_scope: RegimeScope | None = None,
)
```

An expected causal link between two observable quantities.

Each end is an observation name, `sum(<quantity path>)` or
`mean(<quantity path>)`, or `<quantity path>[<slot>]` for one named agent.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `cause` | `str` | *required* |
| `effect` | `str` | *required* |
| `sign` | `str` | *required* |
| `lag` | `str` | *required* |
| `declaration` | `Declaration` | *required* |
| `source_anchor` | `SourceAnchor | None` | `None` |
| `counterpart` | `CounterpartSpec | None` | `None` |
| `regime_scope` | `RegimeScope | None` | `None` |

### `ConservedGroup`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L90)

```python
ConservedGroup(
    name: str,
    members: tuple[str, ...],
    declaration: Declaration,
    convention: str = '',
)
```

Stocks whose total no internal flow changes. A conservation specialization of Tier 0.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `members` | `tuple[str, ...]` | *required* |
| `declaration` | `Declaration` | *required* |
| `convention` | `str` | `''` |

### `CounterpartSpec`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L256)

```python
CounterpartSpec(quantity: str, ratio: float = -1.0, description: str = '')
```

Funded stock or flow counterpart perturbed alongside a cause to preserve Tier-0 balance.

| Field | Type | Default |
|---|---|---|
| `quantity` | `str` | *required* |
| `ratio` | `float` | `-1.0` |
| `description` | `str` | `''` |

### `CoverageReport`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L207)

```python
CoverageReport(
    goal_version: str,
    model_version: str,
    weighted_coverage: float,
    implemented_count: int,
    simplified_count: int,
    absent_count: int,
    total_elements: int,
    coverage_delta: float | None = None,
    monotonicity_passed: bool = True,
    notes: tuple[str, ...] = <factory>,
)
```

Separate goal-ontology coverage report (never blended with empirical accuracy).

| Field | Type | Default |
|---|---|---|
| `goal_version` | `str` | *required* |
| `model_version` | `str` | *required* |
| `weighted_coverage` | `float` | *required* |
| `implemented_count` | `int` | *required* |
| `simplified_count` | `int` | *required* |
| `absent_count` | `int` | *required* |
| `total_elements` | `int` | *required* |
| `coverage_delta` | `float | None` | `None` |
| `monotonicity_passed` | `bool` | `True` |
| `notes` | `tuple[str, ...]` | *factory* |

### `Credential`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/declarations.py#L59)

```python
Credential(rank: int, source: str = '')
```

A rank on the credential ladder and the source that earns it.

| Field | Type | Default |
|---|---|---|
| `rank` | `int` | *required* |
| `source` | `str` | `''` |

#### `Credential.parse`

```python
parse(text: str) -> Credential
```

Read `"rank N: source"`. Raises ValueError on any other shape.

### `Declaration`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/declarations.py#L107)

```python
Declaration(
    tier: int,
    credential: Credential,
    placement: str,
    ledger: str = 'none: not recorded',
    generative_process: str = '',
    consequences: str = '',
    validity: Validity | None = None,
)
```

The tier metadata every tiered entry carries.

| Field | Type | Default |
|---|---|---|
| `tier` | `int` | *required* |
| `credential` | `Credential` | *required* |
| `placement` | `str` | *required* |
| `ledger` | `str` | `'none: not recorded'` |
| `generative_process` | `str` | `''` |
| `consequences` | `str` | `''` |
| `validity` | `Validity | None` | `None` |

### `ElementStatus`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L20)

```python
ElementStatus(*values)
```

Implementation status of one goal-ontology element in a partial model version.

### `EPISTEMIC_STATUSES`

*constant*

```python
EPISTEMIC_STATUSES = ('behavioural_summary', 'possible_mechanism', 'supported_mechanism')
```

### `ExogenousInput`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L201)

```python
ExogenousInput(
    name: str,
    source: str,
    vintage: str,
    unit: str = '',
    description: str = '',
)
```

A series that enters from outside the model, with its source and vintage.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `source` | `str` | *required* |
| `vintage` | `str` | *required* |
| `unit` | `str` | `''` |
| `description` | `str` | `''` |

### `ExogenousSector`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L212)

```python
ExogenousSector(name: str, description: str = '')
```

A sector outside the model that boundary flows may cross to.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `description` | `str` | `''` |

### `Flow`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L144)

```python
Flow(
    name: str,
    legs: tuple[tuple[str, float], ...],
    mechanism: str,
    relation: str | None = None,
    kind: str = 'transfer',
    counterparty: str | None = None,
    description: str = '',
    departure: str = '',
)
```

A named movement of quantities, produced by one mechanism.

`kind` is `transfer` (its legs on financial and conserved stocks must balance;
a leg on a stock marked `unconserved` is exempt), `revaluation` (a declared
one-sided change in value) or `boundary` (crosses to the exogenous sector
named by `counterparty`). A flow along a pooled relation is posted by its two
margins, and `departure` declares why those margins may differ at run time,
with the site, so that an imbalance there is expected and one elsewhere is a
fault.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `legs` | `tuple[tuple[str, float], ...]` | *required* |
| `mechanism` | `str` | *required* |
| `relation` | `str | None` | `None` |
| `kind` | `str` | `'transfer'` |
| `counterparty` | `str | None` | `None` |
| `description` | `str` | `''` |
| `departure` | `str` | `''` |

### `GapEntry`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L171)

```python
GapEntry(
    element_id: str,
    status: ElementStatus,
    reason: str,
    partial_credit: float = 0.0,
    switch_name: str | None = None,
)
```

Mapping of one goal element into a specific model version.

| Field | Type | Default |
|---|---|---|
| `element_id` | `str` | *required* |
| `status` | `ElementStatus` | *required* |
| `reason` | `str` | *required* |
| `partial_credit` | `float` | `0.0` |
| `switch_name` | `str | None` | `None` |

### `GapRegister`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L223)

```python
GapRegister(model_version: str, goal: GoalOntology, entries: tuple[GapEntry, ...])
```

Complete mapping of a model version's partial ontology onto a GoalOntology.

| Field | Type | Default |
|---|---|---|
| `model_version` | `str` | *required* |
| `goal` | `GoalOntology` | *required* |
| `entries` | `tuple[GapEntry, ...]` | *required* |

#### `GapRegister.coverage_report`

```python
coverage_report(
    self,
    previous: GapRegister | None = None,
    owner_ruling_id: str | None = None,
) -> CoverageReport
```

Compute coverage summary and enforce monotonicity against previous frozen version.

#### `GapRegister.entry_map`

```python
entry_map(self) -> dict[str, GapEntry]
```

Return mapping from element_id to GapEntry.

#### `GapRegister.goal_counts`

```python
goal_counts(self) -> dict[str, int]
```

Return implemented, simplified, and absent element counts.

#### `GapRegister.select_next_candidates`

```python
select_next_candidates(self) -> list[GoalElement]
```

Return unimplemented/simplified goal elements whose dependencies are met.

#### `GapRegister.weighted_coverage`

```python
weighted_coverage(self) -> float
```

Compute sensitivity-weighted coverage in [0, 1] against the named goal version.

### `GoalElement`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L68)

```python
GoalElement(
    element_id: str,
    name: str,
    tier: int,
    weight: float,
    depends_on: tuple[str, ...] = (),
    predicted_signature: MisfitSignature | None = None,
    rival_signature: MisfitSignature | None = None,
    nesting_rule: str = '',
    evidence: str = '',
    identification_basis: str = '',
    is_pure_accounting: bool = False,
)
```

One element of a versioned goal ontology.

| Field | Type | Default |
|---|---|---|
| `element_id` | `str` | *required* |
| `name` | `str` | *required* |
| `tier` | `int` | *required* |
| `weight` | `float` | *required* |
| `depends_on` | `tuple[str, ...]` | `()` |
| `predicted_signature` | `MisfitSignature | None` | `None` |
| `rival_signature` | `MisfitSignature | None` | `None` |
| `nesting_rule` | `str` | `''` |
| `evidence` | `str` | `''` |
| `identification_basis` | `str` | `''` |
| `is_pure_accounting` | `bool` | `False` |

### `GoalOntology`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L97)

```python
GoalOntology(
    version: str,
    domain: str,
    outside_scope: tuple[str, ...],
    elements: tuple[GoalElement, ...],
)
```

Finite, versioned target ontology with explicit boundary and dependency DAG.

| Field | Type | Default |
|---|---|---|
| `version` | `str` | *required* |
| `domain` | `str` | *required* |
| `outside_scope` | `tuple[str, ...]` | *required* |
| `elements` | `tuple[GoalElement, ...]` | *required* |

#### `GoalOntology.element_map`

```python
element_map(self) -> dict[str, GoalElement]
```

Return mapping from element_id to GoalElement.

#### `GoalOntology.fingerprint`

```python
fingerprint(self) -> str
```

Stable SHA-256 fingerprint of the goal ontology.

#### `GoalOntology.total_weight`

```python
total_weight(self) -> float
```

Total sensitivity weight across all goal elements.

### `GoalOntologyError`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L28)

```python
GoalOntologyError
```

Raised fail-closed when a goal ontology, dependency graph, or gap register is invalid.

### `Institution`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L186)

```python
Institution(
    name: str,
    declaration: Declaration,
    description: str = '',
    kind: str = 'enacted_rule',
    unit: str = '',
    value: float | None = None,
    uncertainty_low: float | None = None,
    uncertainty_high: float | None = None,
    applied_to: str = '',
)
```

A dated rule, measured constant, or dated input. Always Tier 1.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `declaration` | `Declaration` | *required* |
| `description` | `str` | `''` |
| `kind` | `str` | `'enacted_rule'` |
| `unit` | `str` | `''` |
| `value` | `float | None` | `None` |
| `uncertainty_low` | `float | None` | `None` |
| `uncertainty_high` | `float | None` | `None` |
| `applied_to` | `str` | `''` |

### `INSTITUTION_KINDS`

*constant*

```python
INSTITUTION_KINDS = ('enacted_rule', 'measured_constant', 'dated_input')
```

### `Invariant`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L100)

```python
Invariant(
    name: str,
    reads: tuple[str, ...],
    declaration: Declaration,
    kind: str = 'identity',
    expression: str = '',
    description: str = '',
)
```

A domain-specific Tier-0 constitutive invariant (not limited to stock conservation).

Examples include exclusive-choice ballot simplexes (`yes + abstain + no == 1`),
chamber tally identities, probability or approval bounds on `[0, 1]`, and structural
enactment identities. Always Tier 0 with credential rank 1 and placement `hard-constraint`.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `reads` | `tuple[str, ...]` | *required* |
| `declaration` | `Declaration` | *required* |
| `kind` | `str` | `'identity'` |
| `expression` | `str` | `''` |
| `description` | `str` | `''` |

### `INVARIANT_KINDS`

*constant*

```python
INVARIANT_KINDS = ('identity', 'simplex', 'bounds', 'conservation', 'structural')
```

### `Issue`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/ontology.py#L73)

```python
Issue(severity: str, entry: str, message: str)
```

One problem found in an ontology. Errors block `check()`. Warnings are reported.

| Field | Type | Default |
|---|---|---|
| `severity` | `str` | *required* |
| `entry` | `str` | *required* |
| `message` | `str` | *required* |

### `Mechanism`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L167)

```python
Mechanism(
    name: str,
    closures: tuple[str, ...],
    declaration: Declaration,
    sets: tuple[str, ...] = (),
    joining_rule: str = '',
    idealisations: tuple[str, ...] = (),
    epistemic_status: str = '',
    channel: str = '',
)
```

A behavioural hypothesis with one or more alternative closures.

It produces the flows that name it, sets the signals listed in `sets`, and
moves or learns the relations that name it. Each link is declared in one place
only, on the entry that depends on the mechanism, except `sets`.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `closures` | `tuple[str, ...]` | *required* |
| `declaration` | `Declaration` | *required* |
| `sets` | `tuple[str, ...]` | `()` |
| `joining_rule` | `str` | `''` |
| `idealisations` | `tuple[str, ...]` | `()` |
| `epistemic_status` | `str` | `''` |
| `channel` | `str` | `''` |

### `MisfitSignature`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L32)

```python
MisfitSignature(
    target_metrics: dict[str, float],
    min_magnitude: float = 0.02,
    description: str = '',
)
```

Pre-registered output signature expected when a goal element is simplified or absent.

Attributes:
    target_metrics: Mapping from diagnostic metric name to expected signed shift
        (positive means the simplified model over-predicts relative to truth;
        negative means it under-predicts relative to truth).
    min_magnitude: Minimum absolute shift required before the signature is considered active.
    description: Plain-language description of the mechanistic cause.

| Field | Type | Default |
|---|---|---|
| `target_metrics` | `dict[str, float]` | *required* |
| `min_magnitude` | `float` | `0.02` |
| `description` | `str` | `''` |

### `Observation`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L220)

```python
Observation(
    name: str,
    reads: tuple[str, ...],
    declaration: Declaration,
    scored: bool = True,
    description: str = '',
    published: bool = False,
    lags: tuple[str, ...] = (),
    construction_inputs: tuple[str, ...] = (),
)
```

The map from state to an output that is scored or compared with data.

A `published` observation is computed at the end of each step and closures may
read its value a step later, as agents read published statistics. `lags` names
observations, itself allowed, whose previous-step value it reads, as a growth rate
reads last step's level. Its tier should be the weakest of what defines it: a formula over
weights a behavioural rule sets carries that rule's tier, not tier 0. No check enforces this
yet. The language cannot tell the reads that define the formula (a basket's weights) from
the values it measures (the prices), and a check over every read would force every
observation of behavioural state to tier 3, a sum of outputs included. A future extension can
attach an explicit list of construction inputs so the check inspects those directly.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `reads` | `tuple[str, ...]` | *required* |
| `declaration` | `Declaration` | *required* |
| `scored` | `bool` | `True` |
| `description` | `str` | `''` |
| `published` | `bool` | `False` |
| `lags` | `tuple[str, ...]` | `()` |
| `construction_inputs` | `tuple[str, ...]` | `()` |

### `Ontology`

*class* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/ontology.py#L117)

```python
Ontology(name: str, register: Iterable[str] | None = None)
```

A typed description of the system to be simulated, with every entry tiered.

#### `Ontology.agent_type`

```python
agent_type(
    self,
    name: str,
    capacity: int,
    opening_count: int | None = None,
    turnover_mechanism: str | None = None,
    description: str = '',
    count_rule: str = '',
) -> AgentType
```

Declare a kind of agent with a fixed number of slots, and where the count comes from.

#### `Ontology.check`

```python
check(self) -> list[Issue]
```

Raise OntologyError listing every error. Return the warnings.

#### `Ontology.claim`

```python
claim(
    self,
    name: str,
    cause: str,
    effect: str,
    sign: str,
    lag: str,
    credential: str,
    source_anchor: SourceAnchor | None = None,
    counterpart: CounterpartSpec | None = None,
    regime_scope: RegimeScope | None = None,
) -> Claim
```

Declare an expected causal link, checked later against the model's derivatives.

#### `Ontology.conserved`

```python
conserved(
    self,
    name: str,
    members: Iterable[str],
    credential: str,
    ledger: str = 'none: an identity',
    generative_process: str = '',
    consequences: str = '',
    convention: str = '',
) -> ConservedGroup
```

Declare stocks whose total no internal flow changes (a Tier-0 conservation invariant).

#### `Ontology.exogenous_input`

```python
exogenous_input(
    self,
    name: str,
    source: str,
    vintage: str,
    unit: str = '',
    description: str = '',
) -> ExogenousInput
```

Declare a series that enters from outside the model.

#### `Ontology.exogenous_sector`

```python
exogenous_sector(self, name: str, description: str = '') -> ExogenousSector
```

Declare a sector outside the model that boundary flows may cross to.

#### `Ontology.flow`

```python
flow(
    self,
    name: str,
    legs: Mapping[str, float],
    mechanism: str,
    relation: str | None = None,
    kind: str = 'transfer',
    counterparty: str | None = None,
    description: str = '',
    departure: str = '',
) -> Flow
```

Declare a movement of quantities produced by a mechanism.

#### `Ontology.institution`

```python
institution(
    self,
    name: str,
    credential: str,
    start: str,
    regime: str,
    end: str | None = None,
    ledger: str = 'none: an institutional fact',
    description: str = '',
    generative_process: str = '',
    consequences: str = '',
    kind: str = 'enacted_rule',
    unit: str = '',
    value: float | None = None,
    uncertainty_low: float | None = None,
    uncertainty_high: float | None = None,
    applied_to: str = '',
) -> Institution
```

Declare a dated institutional rule, measured constant, or dated input (Tier 1).

#### `Ontology.invariant`

```python
invariant(
    self,
    name: str,
    reads: Iterable[str],
    credential: str,
    *,
    kind: str = 'identity',
    expression: str = '',
    ledger: str = 'none: a constitutive invariant',
    generative_process: str = '',
    consequences: str = '',
    description: str = '',
) -> Invariant
```

Declare a domain-specific Tier-0 constitutive invariant (beyond conservation).

#### `Ontology.issues`

```python
issues(self) -> list[Issue]
```

Every problem the checks find, errors and warnings, in a stable order.

#### `Ontology.mechanism`

```python
mechanism(
    self,
    name: str,
    closures: Iterable[str],
    credential: str,
    generative_process: str,
    consequences: str,
    tier: int = 3,
    ledger: str = 'none: not recorded',
    sets: Iterable[str] = (),
    joining_rule: str = '',
    idealisations: Iterable[str] = (),
    epistemic_status: str = '',
    channel: str = '',
) -> Mechanism
```

Declare a behavioural hypothesis. Tier 3, or Tier 2 licensed by a ledger row.

#### `Ontology.observation`

```python
observation(
    self,
    name: str,
    reads: Iterable[str],
    credential: str,
    tier: int,
    scored: bool = True,
    start: str | None = None,
    regime: str | None = None,
    end: str | None = None,
    ledger: str = 'none: a measurement definition',
    description: str = '',
    generative_process: str = '',
    consequences: str = '',
    published: bool = False,
    lags: Iterable[str] = (),
    construction_inputs: Iterable[str] = (),
) -> Observation
```

Declare the map from state to an output that is scored or compared with data.

`published=True` lets closures read it a step later; `lags` names observations
whose previous-step value it reads.

#### `Ontology.of_type`

```python
of_type(self, cls: type[T]) -> dict[str, T]
```

The declared entries of one type, by name, in declaration order.

#### `Ontology.opening`

```python
opening(
    self,
    description: str,
    sources: Iterable[str] = (),
    vintage: str = '',
    imputations: str = '',
) -> Opening
```

Declare how the opening state is built. One per ontology.

#### `Ontology.quantity`

```python
quantity(
    self,
    holder: str,
    name: str,
    kind: str,
    unit: str = '',
    shape: tuple[int, ...] = (),
    instrument: str | None = None,
    side: str | None = None,
    unconserved: bool = False,
    description: str = '',
) -> Quantity
```

Declare a field of an agent type, or of a relation's edges.

#### `Ontology.regularity`

```python
regularity(
    self,
    name: str,
    credential: str,
    reference: float | None = None,
    statistic: str = '',
    ledger: str = 'none: a validation target',
    generative_process: str = '',
    consequences: str = '',
    observation: str = '',
    summary: str = 'end',
    role: str = 'held_out',
    kind: str = 'shape',
    source_anchor: SourceAnchor | None = None,
    regime_scope: RegimeScope | None = None,
) -> Regularity
```

Declare a pattern that serves as a validation target or soft penalty (Tier 2).

#### `Ontology.relation`

```python
relation(
    self,
    name: str,
    src: str,
    dst: str,
    capacity: int,
    weights: str,
    mechanism: str | None = None,
    description: str = '',
    rule_kind: str | None = None,
    seed: str = '',
) -> Relation
```

Declare a kind of edge between two agent types. A pooled relation has capacity 0.

### `Opening`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L317)

```python
Opening(
    description: str,
    sources: tuple[str, ...] = <factory>,
    vintage: str = '',
    imputations: str = '',
)
```

How the opening state is built: sources, vintage and imputations.

| Field | Type | Default |
|---|---|---|
| `description` | `str` | *required* |
| `sources` | `tuple[str, ...]` | *factory* |
| `vintage` | `str` | `''` |
| `imputations` | `str` | `''` |

### `PARAM_CHANNELS`

*constant*

```python
PARAM_CHANNELS = ('continuous', 'smooth_switch', 'hybrid')
```

### `Quantity`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L60)

```python
Quantity(
    holder: str,
    name: str,
    kind: str,
    unit: str = '',
    shape: tuple[int, ...] = (),
    instrument: str | None = None,
    side: str | None = None,
    unconserved: bool = False,
    description: str = '',
)
```

A field held by an agent type or by a relation's edges.

`stock` changes only through flows. `signal` is set by a mechanism and is
not conserved, which covers prices, expectations and per-step readouts.
`const` is fixed from the opening. A financial stock names its instrument
and its side, so the balance-sheet matrix can be checked.

Every stock says how it is conserved: through a financial instrument, as a
member of a conserved group, or by `unconserved=True` for a stock that flows
may create or destroy, such as an inventory that production creates. An
unconserved stock is a named departure, listed by the audit.

| Field | Type | Default |
|---|---|---|
| `holder` | `str` | *required* |
| `name` | `str` | *required* |
| `kind` | `str` | *required* |
| `unit` | `str` | `''` |
| `shape` | `tuple[int, ...]` | `()` |
| `instrument` | `str | None` | `None` |
| `side` | `str | None` | `None` |
| `unconserved` | `bool` | `False` |
| `description` | `str` | `''` |

#### `Quantity.path`

*property*

### `RegimeScope`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L265)

```python
RegimeScope(
    condition: str,
    window: str = '',
    horizon: int | None = None,
    allow_unmatched: bool = False,
)
```

Explicit regime condition and horizon scope; unmatched regimes fail closed by default.

| Field | Type | Default |
|---|---|---|
| `condition` | `str` | *required* |
| `window` | `str` | `''` |
| `horizon` | `int | None` | `None` |
| `allow_unmatched` | `bool` | `False` |

### `Regularity`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L275)

```python
Regularity(
    name: str,
    declaration: Declaration,
    reference: float | None = None,
    statistic: str = '',
    observation: str = '',
    summary: str = 'end',
    role: str = 'held_out',
    kind: str = 'shape',
    source_anchor: SourceAnchor | None = None,
    regime_scope: RegimeScope | None = None,
)
```

A pattern used as a validation target or declared soft penalty. Always Tier 2.

It serves as a held-out target when `role == "held_out"` and `observation` names an
observation map whose value `audit.validate` compares with `reference`: the value at
the end of a run (`summary="end"`) or its mean over the run (`summary="mean"`).
Regularities with `role == "soft_penalty"` belong to Tier 2a and are excluded from
held-out validation.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `declaration` | `Declaration` | *required* |
| `reference` | `float | None` | `None` |
| `statistic` | `str` | `''` |
| `observation` | `str` | `''` |
| `summary` | `str` | `'end'` |
| `role` | `str` | `'held_out'` |
| `kind` | `str` | `'shape'` |
| `source_anchor` | `SourceAnchor | None` | `None` |
| `regime_scope` | `RegimeScope | None` | `None` |

### `REGULARITY_KINDS`

*constant*

```python
REGULARITY_KINDS = ('shape', 'response')
```

### `REGULARITY_ROLES`

*constant*

```python
REGULARITY_ROLES = ('held_out', 'soft_penalty')
```

### `Relation`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L117)

```python
Relation(
    name: str,
    src: str,
    dst: str,
    capacity: int,
    weights: str,
    mechanism: str | None = None,
    description: str = '',
    rule_kind: str | None = None,
    seed: str = '',
)
```

A kind of edge between two agent types, with a fixed number of edge slots.

`weights` gives the provenance of the edge weights: `observed` data,
`reconstructed` (an ensemble of sampled networks), `learned` (Tier-3
parameters of `mechanism`), `state` (moved during the run by
`mechanism`, with an active mask over the slots), `assumed` (fixed for
the whole run by a stated rule that is neither data nor an ensemble) or
`pooled` (all-to-all with no stored edges: a flow along it is posted by its
two margins, so its capacity is 0 and it holds no edge quantities).
`mechanism` is required for `learned` and `state` and refused for the
rest. An `assumed` relation names its `rule_kind`, deterministic or
seeded, and a seeded rule names its `seed`.

| Field | Type | Default |
|---|---|---|
| `name` | `str` | *required* |
| `src` | `str` | *required* |
| `dst` | `str` | *required* |
| `capacity` | `int` | *required* |
| `weights` | `str` | *required* |
| `mechanism` | `str | None` | `None` |
| `description` | `str` | `''` |
| `rule_kind` | `str | None` | `None` |
| `seed` | `str` | `''` |

### `SourceAnchor`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/entries.py#L245)

```python
SourceAnchor(
    source_id: str,
    sha256: str = '',
    start_char: int | None = None,
    end_char: int | None = None,
    quote: str = '',
)
```

Verbatim provenance span tying a literature claim or regularity to a local source.

| Field | Type | Default |
|---|---|---|
| `source_id` | `str` | *required* |
| `sha256` | `str` | `''` |
| `start_char` | `int | None` | `None` |
| `end_char` | `int | None` | `None` |
| `quote` | `str` | `''` |

### `validate_dependency_order`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/goal.py#L349)

```python
validate_dependency_order(
    goal: GoalOntology,
    ordered_additions: Sequence[str],
    initial_register: GapRegister,
) -> bool
```

Return True iff adding elements in `ordered_additions` respects the goal DAG.

### `Validity`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/ontology/declarations.py#L78)

```python
Validity(start: str, regime: str, end: str | None = None)
```

The dates over which a Tier-1 fact holds, and the regime it belongs to.

| Field | Type | Default |
|---|---|---|
| `start` | `str` | *required* |
| `regime` | `str` | *required* |
| `end` | `str | None` | `None` |

#### `Validity.problems`

```python
problems(self) -> list[str]
```
