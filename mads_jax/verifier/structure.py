"""Layer 1 verifier: ontology structure, process-based tiering, and metadata checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from mads_jax.model import BuiltModel
from mads_jax.ontology import ExogenousInput, Institution, Mechanism, Ontology
from mads_jax.verifier.types import (
    LayerResult,
    ParamChannel,
    Tier1Entry,
    Tier1Kind,
    Tier3Metadata,
    is_finite_number,
)

VALID_TIER1_KINDS = frozenset({"enacted_rule", "measured_constant", "dated_input"})
VALID_CHANNELS = frozenset({"continuous", "smooth_switch", "hybrid"})
_LAYER1_BLIND_SPOTS = (
    "Checks declarative schema conformance and tier separation, not whether a stated source, "
    "joining rule, or idealisation is empirically accurate for the target domain.",
)


def extract_tier_metadata(
    ontology: Ontology,
    model: BuiltModel | None = None,
    *,
    default_bounds: Mapping[str, tuple[float, float]] | None = None,
    include_exogenous: bool = False,
) -> tuple[tuple[Tier1Entry, ...], tuple[Tier3Metadata, ...]]:
    """Derive Tier1Entry and Tier3Metadata records from native Ontology and optional BuiltModel.

    Infer finite parameter acceptance bounds from ``default_bounds`` first, then from
    ``ParamSpec`` domains with exact finite boxes (``interval``, ``integer``, ``unit``).
    Unbounded domains (``real``, ``positive``) without ``default_bounds`` are omitted so
    ``verify_structure`` refuses undeclared finite acceptance boxes fail-closed.
    """
    bounds_map = dict(default_bounds or {})
    tier1: list[Tier1Entry] = []
    for inst in ontology.of_type(Institution).values():
        kind_raw = inst.kind if inst.kind in VALID_TIER1_KINDS else "enacted_rule"
        validity = inst.declaration.validity
        tier1.append(
            Tier1Entry(
                name=inst.name,
                kind=cast(Tier1Kind, kind_raw),
                unit=inst.unit or "dimensionless",
                source=inst.declaration.credential.source or inst.description,
                value=inst.value,
                uncertainty_low=inst.uncertainty_low,
                uncertainty_high=inst.uncertainty_high,
                validity_start=validity.start if validity is not None else "",
                validity_end=(validity.end or "") if validity is not None else "",
                regime=validity.regime if validity is not None else "",
            )
        )
    if include_exogenous:
        for exog in ontology.of_type(ExogenousInput).values():
            tier1.append(
                Tier1Entry(
                    name=exog.name,
                    kind="dated_input",
                    unit=exog.unit or "dimensionless",
                    source=exog.source,
                    validity_start=exog.vintage,
                )
            )

    tier3: list[Tier3Metadata] = []
    for mech in ontology.of_type(Mechanism).values():
        param_names: list[str] = []
        acceptance: dict[str, tuple[float, float]] = {}
        if model is not None:
            for pname, spec in sorted(model.params.items()):
                if spec.mechanism != mech.name:
                    continue
                param_names.append(pname)
                if pname in bounds_map:
                    acceptance[pname] = bounds_map[pname]
                elif spec.domain in ("interval", "integer") and (
                    spec.lo is not None and spec.hi is not None
                ):
                    acceptance[pname] = (float(spec.lo), float(spec.hi))
                elif spec.domain == "unit":
                    acceptance[pname] = (0.0, 1.0)
        channel_raw = mech.channel if mech.channel in VALID_CHANNELS else "continuous"
        tier3.append(
            Tier3Metadata(
                mechanism=mech.name,
                parameter_names=tuple(param_names),
                joining_rule=mech.joining_rule,
                idealisations=mech.idealisations,
                domain_of_acceptance=acceptance,
                channel=cast(ParamChannel, channel_raw),
            )
        )
    return tuple(tier1), tuple(tier3)


def verify_structure(
    ontology: Ontology,
    tier1_entries: Sequence[Tier1Entry],
    tier3_metadata: Sequence[Tier3Metadata],
    default_params: Mapping[str, Any] | None = None,
) -> LayerResult:
    """Run Layer 1 fail-closed structural, tiering, and provenance checks.

    Checks:
    1. All ontology.issues() errors block acceptance.
    2. Three-way Tier-1 split: enacted rules require validity dates and regime;
       measured constants require unit, source, and finite ordered uncertainty intervals;
       dated inputs require unit and source.
    3. Process-based tiering: every declared Tier-3 mechanism has explicit joining_rule,
       non-empty idealisations, finite ordered domain_of_acceptance bounds for every
       parameter, valid channel, and zero parameter overlap with Tier-1 names.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for issue in ontology.issues():
        if issue.severity == "error":
            errors.append(f"ontology error [{issue.entry}]: {issue.message}")
        else:
            warnings.append(f"ontology warning [{issue.entry}]: {issue.message}")

    tier1_names: set[str] = set()
    for entry in tier1_entries:
        if not entry.name.strip():
            errors.append("tier1 entry has empty name")
            continue
        if entry.name in tier1_names:
            errors.append(f"duplicate tier1 entry name: {entry.name}")
        tier1_names.add(entry.name)

        if entry.kind not in VALID_TIER1_KINDS:
            errors.append(f"tier1 {entry.name!r}: invalid kind {entry.kind!r}")
        if not entry.source.strip():
            errors.append(f"tier1 {entry.name!r}: missing documentary source")
        if not entry.unit.strip():
            errors.append(f"tier1 {entry.name!r}: missing physical or accounting unit")
        if entry.value is not None and not is_finite_number(entry.value):
            errors.append(f"tier1 {entry.name!r}: non-finite value {entry.value!r}")

        if entry.kind == "enacted_rule":
            if not entry.validity_start.strip() or not entry.regime.strip():
                errors.append(
                    f"tier1 enacted_rule {entry.name!r}: requires validity_start and regime"
                )
        elif entry.kind == "dated_input":
            if not entry.validity_start.strip():
                errors.append(f"tier1 dated_input {entry.name!r}: requires validity_start")
        elif entry.kind == "measured_constant":
            if entry.uncertainty_low is None or entry.uncertainty_high is None:
                errors.append(
                    f"tier1 measured_constant {entry.name!r}: requires uncertainty interval"
                )
            elif not (
                is_finite_number(entry.uncertainty_low) and is_finite_number(entry.uncertainty_high)
            ):
                errors.append(
                    f"tier1 measured_constant {entry.name!r}: non-finite uncertainty bounds"
                )
            elif entry.uncertainty_low > entry.uncertainty_high:
                errors.append(
                    f"tier1 measured_constant {entry.name!r}: uncertainty_low > uncertainty_high"
                )
            elif entry.value is not None and not (
                entry.uncertainty_low <= float(entry.value) <= entry.uncertainty_high
            ):
                errors.append(
                    f"tier1 measured_constant {entry.name!r}: value {entry.value!r} outside "
                    f"[{entry.uncertainty_low!r}, {entry.uncertainty_high!r}]"
                )

    declared_mechs = set(ontology.of_type(Mechanism).keys())
    seen_mechs: set[str] = set()
    tier3_param_names: set[str] = set()

    for meta in tier3_metadata:
        if meta.mechanism not in declared_mechs:
            errors.append(f"tier3 metadata references undeclared mechanism {meta.mechanism!r}")
        if meta.mechanism in seen_mechs:
            errors.append(f"duplicate tier3 metadata for mechanism {meta.mechanism!r}")
        seen_mechs.add(meta.mechanism)

        if not meta.joining_rule.strip():
            errors.append(f"tier3 {meta.mechanism!r}: missing explicit joining_rule")
        if not meta.idealisations or any(not item.strip() for item in meta.idealisations):
            errors.append(f"tier3 {meta.mechanism!r}: requires non-empty idealisations")
        if meta.channel not in VALID_CHANNELS:
            errors.append(f"tier3 {meta.mechanism!r}: invalid channel {meta.channel!r}")

        for pname in meta.parameter_names:
            if pname in tier1_names:
                errors.append(
                    f"tier boundary violation: parameter {pname!r} in mechanism "
                    f"{meta.mechanism!r} collides with Tier-1 entry"
                )
            if pname in tier3_param_names:
                errors.append(f"duplicate tier3 parameter declaration: {pname!r}")
            tier3_param_names.add(pname)

            if pname not in meta.domain_of_acceptance:
                errors.append(
                    f"tier3 {meta.mechanism!r}: parameter {pname!r} missing domain_of_acceptance"
                )
            else:
                low, high = meta.domain_of_acceptance[pname]
                if not (is_finite_number(low) and is_finite_number(high)):
                    errors.append(
                        f"tier3 {meta.mechanism!r}: parameter {pname!r} has non-finite bounds"
                    )
                elif low >= high:
                    errors.append(
                        f"tier3 {meta.mechanism!r}: parameter {pname!r} requires low < high"
                    )

        extra_bounds = sorted(set(meta.domain_of_acceptance.keys()) - set(meta.parameter_names))
        for extra_k in extra_bounds:
            errors.append(
                f"tier3 {meta.mechanism!r}: domain_of_acceptance contains undeclared "
                f"parameter {extra_k!r}"
            )

    missing_mechs = sorted(declared_mechs - seen_mechs)
    for mech in missing_mechs:
        errors.append(f"declared mechanism {mech!r} missing Tier-3 metadata declaration")

    if default_params is not None:
        all_bounds: dict[str, tuple[float, float]] = {}
        for meta in tier3_metadata:
            all_bounds.update(meta.domain_of_acceptance)
        for pname, pval in sorted(default_params.items()):
            if pname in tier1_names:
                errors.append(
                    f"tier boundary violation: default_params key {pname!r} collides with Tier-1"
                )
            if pname not in tier3_param_names:
                errors.append(f"default_params contains undeclared Tier-3 parameter {pname!r}")
            if isinstance(pval, bool):
                errors.append(f"default_params[{pname!r}] is non-finite: {pval!r}")
            elif isinstance(pval, int | float):
                if not is_finite_number(pval):
                    errors.append(f"default_params[{pname!r}] is non-finite: {pval!r}")
                elif pname in all_bounds:
                    lo, hi = all_bounds[pname]
                    if (
                        is_finite_number(lo)
                        and is_finite_number(hi)
                        and not (lo <= float(pval) <= hi)
                    ):
                        errors.append(
                            f"default_params[{pname!r}] = {pval!r} outside acceptance bounds "
                            f"[{lo!r}, {hi!r}]"
                        )
            else:
                arr = np.asarray(pval, dtype=np.float64)
                if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
                    errors.append(f"default_params[{pname!r}] is empty or non-finite")
                elif pname in all_bounds:
                    lo, hi = all_bounds[pname]
                    if (
                        is_finite_number(lo)
                        and is_finite_number(hi)
                        and (bool(np.any(arr < lo)) or bool(np.any(arr > hi)))
                    ):
                        errors.append(
                            f"default_params[{pname!r}] has entry outside acceptance bounds "
                            f"[{lo!r}, {hi!r}]"
                        )
        missing_defaults = sorted(tier3_param_names - set(default_params.keys()))
        for pname in missing_defaults:
            errors.append(f"declared Tier-3 parameter {pname!r} missing from default_params")

    return LayerResult(
        layer=1,
        name="structure_and_ontology",
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        metrics={
            "n_ontology_entries": len(ontology.entries),
            "n_quantities": len(ontology.quantities),
            "n_tier1_entries": len(tier1_entries),
            "n_tier3_mechanisms": len(tier3_metadata),
            "n_tier3_parameters": len(tier3_param_names),
        },
        kind="verification",
        blind_spots=_LAYER1_BLIND_SPOTS,
    )
