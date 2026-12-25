"""The checks behind ``Ontology.issues()``.

Each check is a finite pass over the declared entries, so every one terminates
and needs no simulation. Three groups:

1. Tier rules, from ``declarations.declaration_problems`` plus the entry-kind
   rules below.
2. Accounting: every instrument has an asset side and a liability side, units
   agree, and every transfer balances. The balance rule is decided from
   coefficients and declared sides alone:
   (a) for each financial instrument a flow touches, the coefficients on its
   asset side sum to those on its liability side, and (b) for each conserved
   group, the coefficients on its members sum to zero. Net worth is not a
   posted stock, so a flow such as a write-off with a recovery moves it
   without breaking either rule. Revaluations and boundary flows are exempt
   and listed.
3. Reachability and references: every stock is moved by a flow, every signal
   is set by a mechanism, every reference resolves to an entry of the right kind.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import TYPE_CHECKING

from mads_jax.ontology.declarations import declaration_problems, placement_for_tier
from mads_jax.ontology.entries import (
    EPISTEMIC_STATUSES,
    INSTITUTION_KINDS,
    INVARIANT_KINDS,
    PARAM_CHANNELS,
    REGULARITY_KINDS,
    REGULARITY_ROLES,
    AgentType,
    Claim,
    ConservedGroup,
    CounterpartSpec,
    ExogenousInput,
    ExogenousSector,
    Flow,
    Institution,
    Invariant,
    Mechanism,
    Observation,
    Quantity,
    RegimeScope,
    Regularity,
    Relation,
    SourceAnchor,
)

if TYPE_CHECKING:
    from mads_jax.ontology.ontology import Issue, Ontology

_BALANCE_RTOL = 1e-12  # coefficients are declared constants, so only representation error remains
_AGG_RE = re.compile(r"^(sum|mean)\((\w+\.\w+)\)$")
_SLOT_RE = re.compile(r"^(\w+\.\w+)\[(\d+)\]$")


def _issue(severity: str, entry: str, message: str) -> Issue:
    from mads_jax.ontology.ontology import Issue

    return Issue(severity, entry, message)


def holder_capacity(onto: Ontology, holder: str) -> int | None:
    e = onto.entries.get(holder)
    if isinstance(e, AgentType | Relation):
        return e.capacity
    return None


def leg_quantity(onto: Ontology, flow: Flow, ref: str) -> Quantity | str:
    """The quantity a leg reference names, or a sentence saying why it names none."""
    head, _, tail = ref.partition(".")
    if not tail:
        return f"leg {ref!r} is not of the form <holder>.<quantity> or <endpoint>.<quantity>"
    if flow.relation is None:
        q = onto.quantities.get(ref)
        if q is None:
            return f"leg {ref!r} names no declared quantity"
        if not isinstance(onto.entries.get(q.holder), AgentType):
            return f"leg {ref!r} is held by a relation, so the flow must name that relation"
        return q
    rel = onto.entries.get(flow.relation)
    if not isinstance(rel, Relation):
        return f"relation {flow.relation!r} is not declared"
    holder = {"src": rel.src, "dst": rel.dst, "edge": rel.name}.get(head)
    if holder is None:
        return f"leg {ref!r} along relation {rel.name} must start with src., dst. or edge."
    q = onto.quantities.get(f"{holder}.{tail}")
    if q is None:
        return f"leg {ref!r} names {holder}.{tail}, which is not declared"
    return q


# ----------------------------------------------------------------------------------- tier rules
def _expected_tier_and_placement(e: object, tier: int) -> tuple[int, str] | None:
    """The tier and placement an entry's kind fixes, or None where the kind leaves them open.

    The builders set these already. The check exists because a saved file can be edited.
    """
    if isinstance(e, ConservedGroup | Invariant):
        return (0, "hard-constraint")
    if isinstance(e, Institution):
        return (1, "dated-rule")
    if isinstance(e, Regularity):
        return (2, "validation-target")
    if isinstance(e, Claim):
        return (3, "swappable-closure")
    if isinstance(e, Mechanism) and tier in (2, 3):
        return (tier, "mechanism" if tier == 2 else "swappable-closure")
    if isinstance(e, Observation):
        return (tier, placement_for_tier(tier))
    return None


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _tier_issues(onto: Ontology) -> list[Issue]:
    out = []
    for name, e in onto.entries.items():
        d = getattr(e, "declaration", None)
        if d is None:
            continue
        for p in declaration_problems(
            d, needs_prose=isinstance(e, Mechanism), register=onto.register
        ):
            out.append(_issue("error", name, p))
        if isinstance(e, Mechanism) and d.tier not in (2, 3):
            out.append(
                _issue(
                    "error",
                    name,
                    f"a mechanism is behaviour, so tier 2 or 3, not {d.tier}. A behavioural rule "
                    "filed as an identity or an institution is the misdeclaration the tiering "
                    "document warns about",
                )
            )
        expected = _expected_tier_and_placement(e, d.tier)
        if expected is not None and (d.tier, d.placement) != expected:
            kind = type(e).__name__
            out.append(
                _issue(
                    "error",
                    name,
                    f"a {kind} must have tier {expected[0]} and placement {expected[1]}, got tier "
                    f"{d.tier} and placement {d.placement}",
                )
            )
        if (
            isinstance(e, Mechanism)
            and d.tier == 2
            and d.ledger.startswith("OL-")
            and onto.register is None
        ):
            out.append(
                _issue(
                    "warning",
                    name,
                    f"ledger id {d.ledger} is not resolved: no register was supplied",
                )
            )
        if isinstance(e, Regularity) and d.credential.rank == 4:
            out.append(
                _issue(
                    "error",
                    name,
                    "a regularity needs evidence across countries or periods. One study of one "
                    "country and period (rank 4) does not make a tier-2 regularity",
                )
            )
        if isinstance(e, Institution):
            if e.kind not in INSTITUTION_KINDS:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"institution kind {e.kind!r} is not one of {', '.join(INSTITUTION_KINDS)}",
                    )
                )
            if e.value is not None and not _is_finite_real(e.value):
                out.append(_issue("error", name, f"value {e.value!r} must be a finite number"))
            has_u = e.uncertainty_low is not None or e.uncertainty_high is not None
            if e.kind == "measured_constant" and (
                e.uncertainty_low is None or e.uncertainty_high is None
            ):
                out.append(
                    _issue(
                        "error",
                        name,
                        "measured_constant requires finite uncertainty_low and uncertainty_high",
                    )
                )
            elif has_u:
                if e.uncertainty_low is None or e.uncertainty_high is None:
                    out.append(
                        _issue(
                            "error",
                            name,
                            "uncertainty_low and uncertainty_high must be provided together",
                        )
                    )
                elif not (
                    _is_finite_real(e.uncertainty_low) and _is_finite_real(e.uncertainty_high)
                ):
                    out.append(_issue("error", name, "uncertainty bounds must be finite numbers"))
                elif float(e.uncertainty_low) > float(e.uncertainty_high):
                    out.append(_issue("error", name, "uncertainty_low must not exceed high bound"))
                elif (
                    e.value is not None
                    and _is_finite_real(e.value)
                    and not (
                        float(e.uncertainty_low) <= float(e.value) <= float(e.uncertainty_high)
                    )
                ):
                    out.append(
                        _issue(
                            "error",
                            name,
                            f"value {e.value!r} lies outside uncertainty interval "
                            f"[{e.uncertainty_low!r}, {e.uncertainty_high!r}]",
                        )
                    )
        if isinstance(e, Mechanism):
            if e.epistemic_status and e.epistemic_status not in EPISTEMIC_STATUSES:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"epistemic_status {e.epistemic_status!r} is not one of "
                        f"{', '.join(EPISTEMIC_STATUSES)}",
                    )
                )
            if e.channel and e.channel not in PARAM_CHANNELS:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"channel {e.channel!r} is not one of {', '.join(PARAM_CHANNELS)}",
                    )
                )
            if any(not item.strip() for item in e.idealisations):
                out.append(_issue("error", name, "idealisations entries must be non-empty"))
        if isinstance(e, Invariant):
            if e.kind not in INVARIANT_KINDS:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"invariant kind {e.kind!r} is not one of {', '.join(INVARIANT_KINDS)}",
                    )
                )
            if not e.reads:
                out.append(_issue("error", name, "an invariant must read at least one quantity"))
            for path in e.reads:
                if path not in onto.quantities:
                    out.append(_issue("error", name, f"reads {path!r}, which is not declared"))
        if isinstance(e, Regularity):
            if e.role not in REGULARITY_ROLES:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"regularity role {e.role!r} is not one of {', '.join(REGULARITY_ROLES)}",
                    )
                )
            if e.kind not in REGULARITY_KINDS:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"regularity kind {e.kind!r} is not one of {', '.join(REGULARITY_KINDS)}",
                    )
                )
    return out


# ----------------------------------------------------------------------------------- structure
def _structure_issues(onto: Ontology) -> list[Issue]:
    out = []
    for name, a in onto.of_type(AgentType).items():
        if a.capacity < 1:
            out.append(_issue("error", name, f"capacity {a.capacity} must be at least 1"))
        if not 0 <= a.opening_count <= a.capacity:
            out.append(
                _issue("error", name, f"opening count {a.opening_count} is outside 0..capacity")
            )
        if a.turnover_mechanism is None and a.opening_count != a.capacity:
            out.append(
                _issue(
                    "error",
                    name,
                    "without a turnover mechanism every slot is alive, so the opening count must "
                    "equal the capacity",
                )
            )
        if a.turnover_mechanism is not None and not isinstance(
            onto.entries.get(a.turnover_mechanism), Mechanism
        ):
            out.append(
                _issue(
                    "error", name, f"turnover mechanism {a.turnover_mechanism!r} is not declared"
                )
            )

    for name, r in onto.of_type(Relation).items():
        for end, t in (("source", r.src), ("destination", r.dst)):
            if not isinstance(onto.entries.get(t), AgentType):
                out.append(_issue("error", name, f"{end} {t!r} is not a declared agent type"))
        if r.weights == "pooled":
            if r.capacity != 0:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"a pooled relation stores no edges, so its capacity is 0, not "
                        f"{r.capacity}",
                    )
                )
        elif r.capacity < 1:
            out.append(_issue("error", name, f"capacity {r.capacity} must be at least 1"))
        needs = r.weights in ("state", "learned")
        if needs and not isinstance(onto.entries.get(r.mechanism or ""), Mechanism):
            out.append(
                _issue(
                    "error",
                    name,
                    f"{r.weights} weights need a declared mechanism, got {r.mechanism!r}",
                )
            )
        if not needs and r.mechanism is not None:
            out.append(_issue("error", name, f"{r.weights} weights take no mechanism"))
        if r.weights == "assumed":
            if r.rule_kind is None:
                out.append(
                    _issue(
                        "error",
                        name,
                        "assumed weights need a rule kind: deterministic, or seeded with its seed",
                    )
                )
            elif r.rule_kind == "seeded" and not r.seed.strip():
                out.append(_issue("error", name, "a seeded rule needs its seed"))
        elif r.rule_kind is not None or r.seed:
            out.append(_issue("error", name, "only assumed weights take a rule kind and a seed"))

    for path, q in onto.quantities.items():
        if holder_capacity(onto, q.holder) is None:
            out.append(
                _issue("error", path, f"holder {q.holder!r} is not an agent type or a relation")
            )
        holder = onto.entries.get(q.holder)
        if isinstance(holder, Relation) and holder.weights == "pooled":
            out.append(
                _issue(
                    "error",
                    path,
                    "a pooled relation stores no edges, so it holds no edge quantities",
                )
            )
        if any((not isinstance(n, int)) or n < 1 for n in q.shape):
            out.append(_issue("error", path, f"shape {q.shape} must hold positive integers"))
        if (q.instrument is None) != (q.side is None):
            out.append(
                _issue("error", path, "a financial stock names both an instrument and a side")
            )
        if q.instrument is not None and q.kind != "stock":
            out.append(_issue("error", path, "only a stock can be a financial instrument"))
        if q.unconserved and q.kind != "stock":
            out.append(_issue("error", path, "only a stock can be marked unconserved"))
        if q.unconserved and q.instrument is not None:
            out.append(
                _issue("error", path, "cannot be both a financial instrument and unconserved")
            )

    for name, m in onto.of_type(Mechanism).items():
        if not m.closures:
            out.append(_issue("error", name, "a mechanism needs at least one closure"))
        if len(set(m.closures)) != len(m.closures):
            out.append(_issue("error", name, "closure names repeat"))
        for path in m.sets:
            target = onto.quantities.get(path)
            if target is None:
                out.append(_issue("error", name, f"sets {path!r}, which is not declared"))
            elif target.kind != "signal":
                out.append(
                    _issue(
                        "error",
                        name,
                        f"sets {path}, a {target.kind}. A stock changes only through flows, "
                        "and a const never changes",
                    )
                )
    return out


# ----------------------------------------------------------------------------------- flows
def _flow_issues(onto: Ontology) -> list[Issue]:
    out = []
    groups = onto.of_type(ConservedGroup)
    for name, f in onto.of_type(Flow).items():
        if not isinstance(onto.entries.get(f.mechanism), Mechanism):
            out.append(_issue("error", name, f"mechanism {f.mechanism!r} is not declared"))
        if f.relation is not None and not isinstance(onto.entries.get(f.relation), Relation):
            out.append(_issue("error", name, f"relation {f.relation!r} is not declared"))
            continue
        rel_entry = onto.entries.get(f.relation or "")
        pooled = isinstance(rel_entry, Relation) and rel_entry.weights == "pooled"
        if f.departure and not pooled:
            out.append(
                _issue(
                    "error",
                    name,
                    "only a flow along a pooled relation declares a departure: other flows "
                    "balance by their coefficients",
                )
            )
        if f.kind == "boundary":
            if not isinstance(onto.entries.get(f.counterparty or ""), ExogenousSector):
                out.append(
                    _issue(
                        "error",
                        name,
                        f"a boundary flow needs a declared exogenous sector as counterparty, got "
                        f"{f.counterparty!r}",
                    )
                )
        elif f.counterparty is not None:
            out.append(_issue("error", name, f"a {f.kind} flow takes no counterparty"))
        if not f.legs:
            out.append(_issue("error", name, "a flow needs at least one leg"))
            continue

        refs = [ref for ref, _ in f.legs]
        if len(set(refs)) != len(refs):
            out.append(_issue("error", name, "a leg reference repeats"))
        resolved: list[tuple[Quantity, float]] = []
        for ref, coef in f.legs:
            if (
                isinstance(coef, bool)
                or not isinstance(coef, int | float)
                or not math.isfinite(coef)
                or coef == 0
            ):
                out.append(
                    _issue(
                        "error",
                        name,
                        f"leg {ref!r} has coefficient {coef!r}, not a finite nonzero number",
                    )
                )
                continue
            q = leg_quantity(onto, f, ref)
            if isinstance(q, str):
                out.append(_issue("error", name, q))
                continue
            if q.kind != "stock":
                out.append(
                    _issue(
                        "error",
                        name,
                        f"leg {ref!r} posts to {q.path}, a {q.kind}; flows post only to stocks",
                    )
                )
                continue
            resolved.append((q, float(coef)))
        if f.relation is None:
            holders = {q.holder for q, _ in resolved}
            if len(holders) > 1:
                out.append(
                    _issue(
                        "error",
                        name,
                        "a flow within one agent must post to one agent type, got "
                        f"{sorted(holders)}. "
                        "A flow between agents goes along a relation",
                    )
                )
        if len(resolved) != len(f.legs):
            continue

        scale = max(1.0, sum(abs(c) for _, c in resolved))
        tol = _BALANCE_RTOL * scale
        by_instrument: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for q, c in resolved:
            if q.instrument is not None:
                by_instrument[q.instrument][0 if q.side == "asset" else 1] += c
        group_sums = {
            g: sum(c for q, c in resolved if q.path in grp.members) for g, grp in groups.items()
        }
        touched = {
            g for g, grp in groups.items() if any(q.path in grp.members for q, _ in resolved)
        }

        if f.kind == "transfer":
            for inst, (a, li) in sorted(by_instrument.items()):
                if abs(a - li) > tol:
                    out.append(
                        _issue(
                            "error",
                            name,
                            f"instrument {inst!r} is unbalanced: asset legs sum to {a:g}, "
                            "liability legs "
                            f"to {li:g}",
                        )
                    )
            for g in sorted(touched):
                if abs(group_sums[g]) > tol:
                    out.append(
                        _issue(
                            "error",
                            name,
                            f"conserved group {g!r} changes by {group_sums[g]:g} "
                            "per unit of amount",
                        )
                    )
        elif f.kind == "revaluation":
            for g in sorted(touched):
                if abs(group_sums[g]) > tol:
                    out.append(
                        _issue(
                            "error",
                            name,
                            f"a revaluation changes the total of conserved group {g!r}. Declare a "
                            "boundary flow, or leave the stock out of the group",
                        )
                    )
    return out


# ----------------------------------------------------------------------------------- accounting
def _accounting_issues(onto: Ontology) -> list[Issue]:
    out = []
    sides: dict[str, set[str]] = defaultdict(set)
    units: dict[str, set[str]] = defaultdict(set)
    for q in onto.quantities.values():
        if q.instrument is not None and q.side is not None:
            sides[q.instrument].add(q.side)
            if q.unit:
                units[q.instrument].add(q.unit)
    for inst, s in sorted(sides.items()):
        missing = {"asset", "liability"} - s
        if missing:
            out.append(
                _issue(
                    "error",
                    f"instrument {inst}",
                    f"has no {missing.pop()} side, so the balance-sheet matrix does not close",
                )
            )
    for inst, u in sorted(units.items()):
        if len(u) > 1:
            out.append(
                _issue(
                    "error", f"instrument {inst}", f"its quantities use different units {sorted(u)}"
                )
            )

    for name, g in onto.of_type(ConservedGroup).items():
        if not g.members:
            out.append(_issue("error", name, "a conserved group needs at least one member"))
        gunits = set()
        for path in g.members:
            member = onto.quantities.get(path)
            if member is None:
                out.append(_issue("error", name, f"member {path!r} is not declared"))
            elif member.kind != "stock":
                out.append(_issue("error", name, f"member {path} is a {member.kind}, not a stock"))
            elif member.unconserved:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"member {path} is marked unconserved, so it cannot belong to a "
                        "conserved group",
                    )
                )
            elif member.unit:
                gunits.add(member.unit)
        if len(gunits) > 1:
            out.append(_issue("error", name, f"members use different units {sorted(gunits)}"))

    grouped = {p for g in onto.of_type(ConservedGroup).values() for p in g.members}
    for path, q in onto.quantities.items():
        if q.kind != "stock" or q.instrument is not None or q.unconserved or path in grouped:
            continue
        out.append(
            _issue(
                "error",
                path,
                "say how this stock is conserved: give it an instrument and a side, put it in a "
                "conserved group, or mark it unconserved",
            )
        )
    return out


# ----------------------------------------------------------------------------------- reachability
def _reachability_issues(onto: Ontology) -> list[Issue]:
    out = []
    posted: set[str] = set()
    for f in onto.of_type(Flow).values():
        for ref, _ in f.legs:
            q = leg_quantity(onto, f, ref)
            if isinstance(q, Quantity):
                posted.add(q.path)
    set_by: set[str] = {p for m in onto.of_type(Mechanism).values() for p in m.sets}
    for path, q in onto.quantities.items():
        if q.kind == "stock" and path not in posted:
            out.append(
                _issue(
                    "error", path, "no flow moves this stock. Declare it const if it never changes"
                )
            )
        if q.kind == "signal" and path not in set_by:
            out.append(
                _issue(
                    "error",
                    path,
                    "no mechanism sets this signal. Declare it const if fixed from the opening",
                )
            )

    used: set[str] = {f.mechanism for f in onto.of_type(Flow).values()}
    used |= {r.mechanism for r in onto.of_type(Relation).values() if r.mechanism}
    used |= {a.turnover_mechanism for a in onto.of_type(AgentType).values() if a.turnover_mechanism}
    for name, m in onto.of_type(Mechanism).items():
        if name not in used and not m.sets:
            out.append(
                _issue("warning", name, "produces no flow, sets no signal and moves no relation")
            )
    return out


# ----------------------------------------------------------------------------------- observables
def _end_problem(onto: Ontology, end: str) -> str | None:
    if isinstance(onto.entries.get(end), Observation):
        return None
    m = _AGG_RE.match(end)
    if m:
        return (
            None if m.group(2) in onto.quantities else f"{end!r} aggregates an undeclared quantity"
        )
    m = _SLOT_RE.match(end)
    if m:
        q = onto.quantities.get(m.group(1))
        if q is None:
            return f"{end!r} names an undeclared quantity"
        cap = holder_capacity(onto, q.holder)
        if cap is not None and int(m.group(2)) >= cap:
            return f"{end!r} names slot {m.group(2)}, beyond capacity {cap}"
        return None
    return (
        f"{end!r} is not an observation, sum(<quantity>), mean(<quantity>) or <quantity>[<slot>]. "
        "A claim on agent quantities must say whose derivative it means"
    )


def _provenance_meta_issues(
    onto: Ontology,
    name: str,
    source_anchor: SourceAnchor | None,
    regime_scope: RegimeScope | None,
    counterpart: CounterpartSpec | None = None,
) -> list[Issue]:
    out: list[Issue] = []
    if source_anchor is not None:
        if not source_anchor.source_id.strip():
            out.append(_issue("error", name, "source_anchor.source_id must be non-empty"))
        if source_anchor.start_char is not None or source_anchor.end_char is not None:
            sc, ec = source_anchor.start_char, source_anchor.end_char
            valid_span = (
                sc is not None
                and ec is not None
                and not isinstance(sc, bool)
                and not isinstance(ec, bool)
                and isinstance(sc, int)
                and isinstance(ec, int)
                and 0 <= sc < ec
            )
            if not valid_span:
                out.append(
                    _issue(
                        "error",
                        name,
                        "source_anchor character span requires integers 0 <= start_char < end_char",
                    )
                )
    if regime_scope is not None:
        if not regime_scope.condition.strip():
            out.append(_issue("error", name, "regime_scope.condition must be non-empty"))
        if regime_scope.horizon is not None and (
            isinstance(regime_scope.horizon, bool)
            or not isinstance(regime_scope.horizon, int)
            or regime_scope.horizon < 1
        ):
            out.append(_issue("error", name, "regime_scope.horizon must be an integer >= 1"))
    if counterpart is not None:
        if not counterpart.quantity.strip():
            out.append(_issue("error", name, "counterpart.quantity must be non-empty"))
        elif counterpart.quantity not in onto.quantities:
            cp_prob = _end_problem(onto, counterpart.quantity)
            if cp_prob:
                out.append(_issue("error", name, f"counterpart {cp_prob}"))
        if (
            isinstance(counterpart.ratio, bool)
            or not isinstance(counterpart.ratio, int | float)
            or not math.isfinite(float(counterpart.ratio))
            or float(counterpart.ratio) == 0.0
        ):
            out.append(
                _issue("error", name, "counterpart.ratio must be a finite non-zero real number")
            )
    return out


def _observable_issues(onto: Ontology) -> list[Issue]:
    out = []
    observations = onto.of_type(Observation)
    for name, o in observations.items():
        if not o.reads:
            out.append(_issue("error", name, "an observation reads at least one quantity"))
        for path in o.reads:
            if path not in onto.quantities:
                out.append(_issue("error", name, f"reads {path!r}, which is not declared"))
        for lag in o.lags:
            if lag not in observations:
                out.append(_issue("error", name, f"lag {lag!r} is not a declared observation"))
        for ci in o.construction_inputs:
            if ci in onto.entries:
                ci_decl = getattr(onto.entries[ci], "declaration", None)
                if ci_decl is not None and ci_decl.tier > o.declaration.tier:
                    out.append(
                        _issue(
                            "error",
                            name,
                            f"observation carries tier {o.declaration.tier}, stronger than "
                            f"construction input {ci!r} (tier {ci_decl.tier})",
                        )
                    )
            elif ci not in onto.quantities:
                out.append(
                    _issue(
                        "error",
                        name,
                        f"construction input {ci!r} is not a declared entry or quantity",
                    )
                )
    if not any(o.scored for o in observations.values()):
        out.append(
            _issue(
                "warning", "ontology", "no scored observation is declared, so nothing can be fitted"
            )
        )

    for name, g in onto.of_type(Regularity).items():
        if g.observation and g.observation not in observations:
            out.append(
                _issue("error", name, f"names observation {g.observation!r}, which is not declared")
            )
        if g.observation and g.reference is None:
            out.append(
                _issue("error", name, "a regularity linked to an observation needs a reference")
            )
        if g.summary not in ("end", "mean"):
            out.append(_issue("error", name, f"summary {g.summary!r} is not 'end' or 'mean'"))
        out.extend(_provenance_meta_issues(onto, name, g.source_anchor, g.regime_scope))

    for name, c in onto.of_type(Claim).items():
        for end in (c.cause, c.effect):
            p = _end_problem(onto, end)
            if p:
                out.append(_issue("error", name, p))
        if c.cause == c.effect:
            out.append(_issue("error", name, "cause and effect are the same"))
        out.extend(
            _provenance_meta_issues(onto, name, c.source_anchor, c.regime_scope, c.counterpart)
        )
    return out


def _provenance_issues(onto: Ontology) -> list[Issue]:
    out = []
    for name, x in onto.of_type(ExogenousInput).items():
        if not x.source.strip():
            out.append(_issue("error", name, "an exogenous input needs a source"))
        if not x.vintage.strip():
            out.append(_issue("error", name, "an exogenous input needs a vintage"))
    if onto.opening_provenance is None:
        out.append(_issue("warning", "ontology", "the opening state's provenance is not declared"))
    return out


def all_issues(onto: Ontology) -> list[Issue]:
    """Every issue, grouped by check, in declaration order within each group."""
    return [
        *_tier_issues(onto),
        *_structure_issues(onto),
        *_flow_issues(onto),
        *_accounting_issues(onto),
        *_reachability_issues(onto),
        *_observable_issues(onto),
        *_provenance_issues(onto),
    ]


__all__ = ["all_issues", "holder_capacity", "leg_quantity"]
