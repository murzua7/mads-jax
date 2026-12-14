"""Conserving simulator compiler enforcing Layers 1 through 3 at compile time."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mads_jax.compiler.spec import CompilationError, SimulatorSpec
from mads_jax.ontology import GapRegister
from mads_jax.verifier.conservation import verify_callable_conservation
from mads_jax.verifier.directional import (
    DirectionalGradientReport,
    verify_gradients_directional,
)
from mads_jax.verifier.empirical import verify_empirical_and_certify
from mads_jax.verifier.gradients import verify_gradients
from mads_jax.verifier.structure import verify_structure
from mads_jax.verifier.types import (
    CausalLevel,
    ClaimType,
    EpistemicCertificate,
    GradientFidelityReport,
    GradientMode,
    LayerResult,
    ParamChannel,
    ResultGrade,
    VerifierConfig,
)


@dataclass(frozen=True)
class CompileReport:
    """Compile-time verification artifact attached to every CompiledSimulator."""

    spec_sha256: str
    layers: tuple[LayerResult, LayerResult, LayerResult]
    gradient_report: GradientFidelityReport | None
    directional_report: DirectionalGradientReport | None = None


class CompiledSimulator:
    """Immutable JIT-compiled conserving simulator certified through Layers 1 to 3."""

    def __init__(
        self,
        spec: SimulatorSpec,
        report: CompileReport,
        bounds: dict[str, tuple[float, float]],
    ) -> None:
        self._spec = spec
        self._report = report
        self._bounds = dict(bounds)
        self._jit_objective = jax.jit(spec.objective_fn)
        self._jit_grad = jax.jit(jax.grad(spec.objective_fn))
        self._jit_vmap_objective = jax.jit(jax.vmap(spec.objective_fn))
        self._jit_outputs = jax.jit(spec.outputs_fn)

    @property
    def spec(self) -> SimulatorSpec:
        """Return the declarative specification compiled into this simulator."""
        return self._spec

    @property
    def compile_report(self) -> CompileReport:
        """Return the compile-time Layer 1 through 3 verification report."""
        return self._report

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        """Return a defensive copy of declared parameter acceptance bounds."""
        return dict(self._bounds)

    def _to_jax(self, params: Mapping[str, Any]) -> dict[str, jax.Array]:
        return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()}

    def objective(self, params: Mapping[str, Any]) -> jax.Array:
        """Evaluate JIT-compiled scalar objective in float64."""
        return jnp.asarray(self._jit_objective(self._to_jax(params)), dtype=jnp.float64)

    def grad(self, params: Mapping[str, Any]) -> dict[str, jax.Array]:
        """Evaluate certified reverse-mode gradient in float64."""
        raw = self._jit_grad(self._to_jax(params))
        return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in raw.items()}

    def vmap_objective(self, batched_params: Mapping[str, jax.Array]) -> jax.Array:
        """Evaluate vectorized batched objective across parameter ensembles."""
        batched = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in batched_params.items()}
        return jnp.asarray(self._jit_vmap_objective(batched), dtype=jnp.float64)

    def outputs(self, params: Mapping[str, Any]) -> Any:
        """Evaluate JIT-compiled simulator outputs in float64."""
        return self._jit_outputs(self._to_jax(params))

    def validate_and_certify(
        self,
        *,
        predictions: Mapping[str, Any],
        targets: Mapping[str, Any],
        tier2b_checks: Mapping[str, Callable[[Mapping[str, Any]], bool]],
        params: Mapping[str, Any] | None = None,
        weighted_goal_coverage: float | None = None,
        three_stage_diagnostics: Mapping[str, dict[str, float]] | None = None,
        quine_swap_outputs: Mapping[str, Mapping[str, Any]] | None = None,
        rmse_bar: float | None = None,
        tier2a_penalty_names: Sequence[str] = (),
        tier2b_metric_fns: Mapping[str, Callable[[dict[str, jax.Array]], jax.Array]] | None = None,
        quine_param_shifts: Mapping[str, float] | None = None,
        result_grade: ResultGrade = "fitted_conditional",
        claim_type: ClaimType = "forecast",
        causal_level: CausalLevel | None = None,
        what_if_boundary: Mapping[str, Any] | None = None,
        confinement_cost: Mapping[str, float] | None = None,
        gap_register: GapRegister | None = None,
        previous_gap_register: GapRegister | None = None,
        owner_ruling_id: str | None = None,
    ) -> tuple[LayerResult, EpistemicCertificate]:
        """Run Layer 4 external empirical validation and emit an EpistemicCertificate."""
        eval_params = dict(self._spec.default_params if params is None else params)
        hashes = {"spec_sha256": self._report.spec_sha256, **self._spec.extra_hashes}
        active_gap = self._spec.gap_register if gap_register is None else gap_register
        return verify_empirical_and_certify(
            domain=self._spec.domain,
            model_name=self._spec.model_name,
            goal_ontology_version=self._spec.goal_ontology_version,
            verification_passed=True,
            predictions=predictions,
            targets=targets,
            tier2b_checks=tier2b_checks,
            outputs_fn=self._spec.outputs_fn,
            params=eval_params,
            domain_of_acceptance=self._bounds,
            goal_counts=self._spec.goal_counts,
            weighted_goal_coverage=weighted_goal_coverage,
            gradient_report=self._report.gradient_report,
            code_and_data_hashes=hashes,
            three_stage_diagnostics=three_stage_diagnostics,
            quine_swap_outputs=quine_swap_outputs,
            rmse_bar=rmse_bar,
            tier2a_penalty_names=tier2a_penalty_names,
            ontology=self._spec.ontology,
            tier2b_metric_fns=tier2b_metric_fns,
            quine_param_shifts=quine_param_shifts,
            result_grade=result_grade,
            claim_type=claim_type,
            causal_level=causal_level,
            what_if_boundary=what_if_boundary,
            confinement_cost=confinement_cost,
            gap_register=active_gap,
            previous_gap_register=previous_gap_register,
            owner_ruling_id=owner_ruling_id,
        )


class ConservingCompiler:
    """Fail-closed compiler gating Layers 1 (structure), 2 (Tier 0), and 3 (gradients)."""

    def __init__(
        self,
        config: VerifierConfig | None = None,
        *,
        gradient_mode: GradientMode | None = None,
    ) -> None:
        self.config = config or VerifierConfig()
        self._gradient_mode = gradient_mode

    def compile(self, spec: SimulatorSpec) -> CompiledSimulator:
        """Compile a declarative SimulatorSpec; raise CompilationError if any check fails."""
        bounds: dict[str, tuple[float, float]] = {}
        channels: dict[str, ParamChannel] = {}
        for meta in spec.tier3_metadata:
            bounds.update(meta.domain_of_acceptance)
            for pname in meta.parameter_names:
                channels[pname] = meta.channel

        layer1 = verify_structure(
            spec.ontology,
            spec.tier1_entries,
            spec.tier3_metadata,
            default_params=spec.default_params,
        )
        if not layer1.passed:
            raise CompilationError(
                f"Layer 1 structure compilation failed for {spec.model_name!r}: "
                + "; ".join(layer1.errors),
                failed_layers=(layer1,),
            )

        layer2 = verify_callable_conservation(
            spec.ontology,
            spec.residual_fn,
            spec.default_params,
            bounds,
            self.config,
            nonnegative_fn=spec.nonnegative_fn,
        )
        if not layer2.passed:
            raise CompilationError(
                f"Layer 2 Tier-0 conservation failed for {spec.model_name!r}: "
                + "; ".join(layer2.errors),
                failed_layers=(layer1, layer2),
            )

        mode: GradientMode = self._gradient_mode or self.config.gradient_mode
        total_p = sum(int(np.asarray(v).size) for v in spec.default_params.values())
        has_array_leaf = any(np.asarray(v).ndim > 0 for v in spec.default_params.values())
        use_directional = mode == "directional" or (
            mode == "auto" and (total_p > self.config.directional_param_threshold or has_array_leaf)
        )

        grad_report: GradientFidelityReport | None = None
        dir_report: DirectionalGradientReport | None = None
        if use_directional:
            layer3, dir_report = verify_gradients_directional(
                spec.objective_fn,
                spec.default_params,
                bounds,
                self.config,
                n_probes=self.config.directional_n_probes,
                seed=self.config.seed,
                macro_step_scale=self.config.fd_macro_eps,
                check_macro_fd=self.config.check_macro_fd,
                discarded_branch_params=spec.discarded_branch_params,
            )
        else:
            if has_array_leaf:
                err_layer = LayerResult(
                    layer=3,
                    name="gradient_fidelity",
                    passed=False,
                    errors=(
                        "Exact coordinate-sweep Layer 3 requires scalar parameters; "
                        "use gradient_mode='directional' or 'auto' for array/neural closures.",
                    ),
                )
                raise CompilationError(
                    f"Layer 3 gradient-fidelity failed for {spec.model_name!r}: "
                    + "; ".join(err_layer.errors),
                    failed_layers=(layer1, layer2, err_layer),
                )
            scalar_params = {k: float(v) for k, v in spec.default_params.items()}
            layer3, grad_report = verify_gradients(
                spec.objective_fn,
                scalar_params,
                bounds,
                self.config,
                param_channels=channels,
                sharp_objective_fn=spec.sharp_objective_fn,
                smooth_trajectory_fn=spec.smooth_trajectory_fn,
                sharp_trajectory_fn=spec.sharp_trajectory_fn,
                branch_probe_fn=spec.branch_probe_fn,
                discarded_branch_params=spec.discarded_branch_params,
            )

        if not layer3.passed:
            raise CompilationError(
                f"Layer 3 gradient-fidelity failed for {spec.model_name!r}: "
                + "; ".join(layer3.errors),
                failed_layers=(layer1, layer2, layer3),
            )

        report = CompileReport(
            spec_sha256=spec.spec_sha256(),
            layers=(layer1, layer2, layer3),
            gradient_report=grad_report,
            directional_report=dir_report,
        )
        return CompiledSimulator(spec=spec, report=report, bounds=bounds)
