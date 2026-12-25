"""The entry types of an ontology.

Every entry is a frozen dataclass, so an entry cannot change after it is
declared. Names follow ``[a-z][a-z0-9_]*``. A quantity is addressed by its path
``<holder>.<name>``, where the holder is an agent type or a relation.

Flow legs are a mapping from a leg reference to a fixed coefficient. All legs of
one flow are multiplied by the flow's single amount array when the model posts
it. A flow with no relation moves quantities within one agent, and its leg
references are quantity paths on one agent type, such as ``people.S``. A flow
along a relation is posted per edge, and its leg references name an endpoint:
``src.<quantity>``, ``dst.<quantity>`` or ``edge.<quantity>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mads_jax.ontology.declarations import Declaration

QUANTITY_KINDS = ("stock", "signal", "const")
SIDES = ("asset", "liability")
WEIGHTS = ("observed", "reconstructed", "learned", "state", "assumed", "pooled")
RULE_KINDS = ("deterministic", "seeded")  # how an assumed relation's links were fixed
FLOW_KINDS = ("transfer", "revaluation", "boundary")
ENDPOINTS = ("src", "dst", "edge")
SIGNS = ("+", "-")
LAGS = ("within_step", "across_step")
AGGREGATORS = ("sum", "mean")
INSTITUTION_KINDS = ("enacted_rule", "measured_constant", "dated_input")
INVARIANT_KINDS = ("identity", "simplex", "bounds", "conservation", "structural")
REGULARITY_ROLES = ("held_out", "soft_penalty")
REGULARITY_KINDS = ("shape", "response")
EPISTEMIC_STATUSES = ("behavioural_summary", "possible_mechanism", "supported_mechanism")
PARAM_CHANNELS = ("continuous", "smooth_switch", "hybrid")
# names the model layer gives meaning to: edge endpoints, and the namespaces of a phase's reads
RESERVED = frozenset(
    {*ENDPOINTS, "agg", "institution", "input", "rel", "key", "t", "params", "obs", "lag"}
)


@dataclass(frozen=True)
class AgentType:
    """A kind of agent. ``capacity`` slots exist for the whole run.

    Without turnover every slot is alive and ``opening_count`` equals the
    capacity. With turnover an alive mask marks the occupied slots, and entry and
    exit are flows of ``turnover_mechanism``. ``count_rule`` says where the count
    comes from, for example data or an assumption, with its source.
    """

    name: str
    capacity: int
    opening_count: int
    turnover_mechanism: str | None = None
    description: str = ""
    count_rule: str = ""


@dataclass(frozen=True)
class Quantity:
    """A field held by an agent type or by a relation's edges.

    ``stock`` changes only through flows. ``signal`` is set by a mechanism and is
    not conserved, which covers prices, expectations and per-step readouts.
    ``const`` is fixed from the opening. A financial stock names its instrument
    and its side, so the balance-sheet matrix can be checked.

    Every stock says how it is conserved: through a financial instrument, as a
    member of a conserved group, or by ``unconserved=True`` for a stock that flows
    may create or destroy, such as an inventory that production creates. An
    unconserved stock is a named departure, listed by the audit.
    """

    holder: str
    name: str
    kind: str
    unit: str = ""
    shape: tuple[int, ...] = ()
    instrument: str | None = None
    side: str | None = None
    unconserved: bool = False
    description: str = ""

    @property
    def path(self) -> str:
        return f"{self.holder}.{self.name}"


@dataclass(frozen=True)
class ConservedGroup:
    """Stocks whose total no internal flow changes. A conservation specialization of Tier 0."""

    name: str
    members: tuple[str, ...]
    declaration: Declaration
    convention: str = ""


@dataclass(frozen=True)
class Invariant:
    """A domain-specific Tier-0 constitutive invariant (not limited to stock conservation).

    Examples include exclusive-choice ballot simplexes (``yes + abstain + no == 1``),
    chamber tally identities, probability or approval bounds on ``[0, 1]``, and structural
    enactment identities. Always Tier 0 with credential rank 1 and placement ``hard-constraint``.
    """

    name: str
    reads: tuple[str, ...]
    declaration: Declaration
    kind: str = "identity"
    expression: str = ""
    description: str = ""


@dataclass(frozen=True)
class Relation:
    """A kind of edge between two agent types, with a fixed number of edge slots.

    ``weights`` gives the provenance of the edge weights: ``observed`` data,
    ``reconstructed`` (an ensemble of sampled networks), ``learned`` (Tier-3
    parameters of ``mechanism``), ``state`` (moved during the run by
    ``mechanism``, with an active mask over the slots), ``assumed`` (fixed for
    the whole run by a stated rule that is neither data nor an ensemble) or
    ``pooled`` (all-to-all with no stored edges: a flow along it is posted by its
    two margins, so its capacity is 0 and it holds no edge quantities).
    ``mechanism`` is required for ``learned`` and ``state`` and refused for the
    rest. An ``assumed`` relation names its ``rule_kind``, deterministic or
    seeded, and a seeded rule names its ``seed``.
    """

    name: str
    src: str
    dst: str
    capacity: int
    weights: str
    mechanism: str | None = None
    description: str = ""
    rule_kind: str | None = None
    seed: str = ""


@dataclass(frozen=True)
class Flow:
    """A named movement of quantities, produced by one mechanism.

    ``kind`` is ``transfer`` (its legs on financial and conserved stocks must balance;
    a leg on a stock marked ``unconserved`` is exempt), ``revaluation`` (a declared
    one-sided change in value) or ``boundary`` (crosses to the exogenous sector
    named by ``counterparty``). A flow along a pooled relation is posted by its two
    margins, and ``departure`` declares why those margins may differ at run time,
    with the site, so that an imbalance there is expected and one elsewhere is a
    fault.
    """

    name: str
    legs: tuple[tuple[str, float], ...]
    mechanism: str
    relation: str | None = None
    kind: str = "transfer"
    counterparty: str | None = None
    description: str = ""
    departure: str = ""


@dataclass(frozen=True)
class Mechanism:
    """A behavioural hypothesis with one or more alternative closures.

    It produces the flows that name it, sets the signals listed in ``sets``, and
    moves or learns the relations that name it. Each link is declared in one place
    only, on the entry that depends on the mechanism, except ``sets``.
    """

    name: str
    closures: tuple[str, ...]
    declaration: Declaration
    sets: tuple[str, ...] = ()
    joining_rule: str = ""
    idealisations: tuple[str, ...] = ()
    epistemic_status: str = ""
    channel: str = ""


@dataclass(frozen=True)
class Institution:
    """A dated rule, measured constant, or dated input. Always Tier 1."""

    name: str
    declaration: Declaration
    description: str = ""
    kind: str = "enacted_rule"
    unit: str = ""
    value: float | None = None
    uncertainty_low: float | None = None
    uncertainty_high: float | None = None
    applied_to: str = ""


@dataclass(frozen=True)
class ExogenousInput:
    """A series that enters from outside the model, with its source and vintage."""

    name: str
    source: str
    vintage: str
    unit: str = ""
    description: str = ""


@dataclass(frozen=True)
class ExogenousSector:
    """A sector outside the model that boundary flows may cross to."""

    name: str
    description: str = ""


@dataclass(frozen=True)
class Observation:
    """The map from state to an output that is scored or compared with data.

    A ``published`` observation is computed at the end of each step and closures may
    read its value a step later, as agents read published statistics. ``lags`` names
    observations, itself allowed, whose previous-step value it reads, as a growth rate
    reads last step's level. Its tier should be the weakest of what defines it: a formula over
    weights a behavioural rule sets carries that rule's tier, not tier 0. No check enforces this
    yet. The language cannot tell the reads that define the formula (a basket's weights) from
    the values it measures (the prices), and a check over every read would force every
    observation of behavioural state to tier 3, a sum of outputs included. A future extension can
    attach an explicit list of construction inputs so the check inspects those directly.
    """

    name: str
    reads: tuple[str, ...]
    declaration: Declaration
    scored: bool = True
    description: str = ""
    published: bool = False
    lags: tuple[str, ...] = ()
    construction_inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceAnchor:
    """Verbatim provenance span tying a literature claim or regularity to a local source."""

    source_id: str
    sha256: str = ""
    start_char: int | None = None
    end_char: int | None = None
    quote: str = ""


@dataclass(frozen=True)
class CounterpartSpec:
    """Funded stock or flow counterpart perturbed alongside a cause to preserve Tier-0 balance."""

    quantity: str
    ratio: float = -1.0
    description: str = ""


@dataclass(frozen=True)
class RegimeScope:
    """Explicit regime condition and horizon scope; unmatched regimes fail closed by default."""

    condition: str
    window: str = ""
    horizon: int | None = None
    allow_unmatched: bool = False


@dataclass(frozen=True)
class Regularity:
    """A pattern used as a validation target or declared soft penalty. Always Tier 2.

    It serves as a held-out target when ``role == "held_out"`` and ``observation`` names an
    observation map whose value ``audit.validate`` compares with ``reference``: the value at
    the end of a run (``summary="end"``) or its mean over the run (``summary="mean"``).
    Regularities with ``role == "soft_penalty"`` belong to Tier 2a and are excluded from
    held-out validation.
    """

    name: str
    declaration: Declaration
    reference: float | None = None
    statistic: str = ""
    observation: str = ""
    summary: str = "end"
    role: str = "held_out"
    kind: str = "shape"
    source_anchor: SourceAnchor | None = None
    regime_scope: RegimeScope | None = None


@dataclass(frozen=True)
class Claim:
    """An expected causal link between two observable quantities.

    Each end is an observation name, ``sum(<quantity path>)`` or
    ``mean(<quantity path>)``, or ``<quantity path>[<slot>]`` for one named agent.
    """

    name: str
    cause: str
    effect: str
    sign: str
    lag: str
    declaration: Declaration
    source_anchor: SourceAnchor | None = None
    counterpart: CounterpartSpec | None = None
    regime_scope: RegimeScope | None = None


@dataclass(frozen=True)
class Opening:
    """How the opening state is built: sources, vintage and imputations."""

    description: str
    sources: tuple[str, ...] = field(default_factory=tuple)
    vintage: str = ""
    imputations: str = ""


__all__ = [
    "AGGREGATORS",
    "ENDPOINTS",
    "EPISTEMIC_STATUSES",
    "FLOW_KINDS",
    "INSTITUTION_KINDS",
    "INVARIANT_KINDS",
    "LAGS",
    "PARAM_CHANNELS",
    "QUANTITY_KINDS",
    "REGULARITY_KINDS",
    "REGULARITY_ROLES",
    "RESERVED",
    "RULE_KINDS",
    "SIDES",
    "SIGNS",
    "WEIGHTS",
    "AgentType",
    "Claim",
    "ConservedGroup",
    "CounterpartSpec",
    "ExogenousInput",
    "ExogenousSector",
    "Flow",
    "Institution",
    "Invariant",
    "Mechanism",
    "Observation",
    "Opening",
    "Quantity",
    "RegimeScope",
    "Regularity",
    "Relation",
    "SourceAnchor",
]
