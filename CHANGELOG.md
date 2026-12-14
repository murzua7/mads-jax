# Changelog

## Unreleased

### Added
- `mads_jax.verifier`: four-layer fail-closed verification stack separating compile-time code
  verification from external empirical validation. Layer 1 (`verify_structure`) checks ontology
  validity, process-based tier placement (blocking Tier-1 and Tier-3 parameter collisions), a
  three-way Tier-1 split (`Tier1Entry`), and declared Tier-3 joining rules, idealisations, and
  acceptance bounds (`Tier3Metadata`). Layer 2 (`verify_callable_conservation` and
  `verify_mads_conservation`) checks static transfer flow balance and multi-draw double-precision
  conservation residuals, constitutive Tier-0 invariants, and positivity. Layer 3
  (`verify_gradients`, `verify_gradients_directional`, `verify_certified_ste`) pairs fine and
  domain-bounded macro finite differences (`VerifierConfig`) to catch dead hard-step thresholds,
  alongside channel-split metrics, exact-rule restoration checks, branch-activation logging, and
  boundary, zero, and discarded-branch gradient checks (`GradientFidelityReport`). Layer 4
  (`verify_empirical_and_certify`, `run_four_layer_verifier`, `run_quine_swaps`,
  `AppendOnlyLookLedger`) scores held-out series and disjoint Tier-2 regularities, measures sensitivity across measured
  Tier-1 uncertainty bounds, counts well-determined Jacobian directions, records a SHA-256
  evaluation look ledger, and emits a deterministic `EpistemicCertificate`.
- `mads_jax.compiler`: declarative conserving simulator compiler (`SimulatorSpec`,
  `ConservingCompiler`, `CompiledSimulator`, `CompileReport`, and `CompilationError`) that enforces
  Layers 1 through 3 fail-closed at compile time before returning a compiled simulator with
  deterministic content hashing and Layer 4 certification.
- Pure-Python goal ontology and gap register (`GoalOntology`, `GapRegister`) tracking weighted
  coverage across implemented, simplified, and absent domain elements with misfit signatures.
- Generalised Tier-0 constitutive invariants (`Invariant`) alongside double-entry stock
  conservation.
- Ontology extensions for published observations (`published` and `lags`), `"assumed"` and
  `"pooled"` relations, declared flow departures, and agent `count_rule`.
- Model-layer support for published observations (`obs.<name>`, `lag.<name>`,
  `simulate.with_observations`, `BuildReport.statistic_reads`), pooled-relation margin posting
  (`Margins`, `ledger.margin_imbalances`, live-share scaling on departed agents, signed flow sums
  in the journal, and `journal_keys`), and explicit previous-step signal reads
  (`BuildReport.signal_reads`).
- `mads_jax.audit.scan_function` to inspect any JAX function for regime switches and raw kinks
  along the differentiated parameter path.
- Package documentation, auto-generated API reference (`docs/scripts/gen_reference.py`), smooth
  stand-in gallery, and workflow diagrams built with MkDocs and the Material theme.

### Changed
- C0 audit lists raw continuous kinks (`max`, `min`, `abs`, clamp) with their sites without
  lowering the mark; only parameter-dependent regime switches lower C0.
- `audit(model, trajectory=None)` reports validation gaps when a trajectory is supplied and states
  explicitly when C4 rests on declaration alone.
- `ParamSpec.digest()` hashes exact array bytes and data types rather than truncated string
  representations.

### Fixed
- `smooth.ration` computes log fill ratios as log supply minus log total to avoid overflow near
  subnormal double-precision values.
- `simulate` opens every flow's journal keys at zero each step so unposted flows share identical
  journal structure with posted ones.

## 0.1.0 (2026-11-07)

Initial package release.

### Added
- `mads_jax.ontology` and `mads_jax.ontology.io`: four-tier ontology declarations, static checks
  (`Ontology.issues()`, `Ontology.check()`), canonical TOML serialisation, and SHA-256 content
  hashing.
- `mads_jax.core`: state layout generation (`Layout`), zero initialisation, and validation.
- `mads_jax.ledger`: compiled double-entry posting templates, functional `post`, and conserved
  total checks against double-precision rounding bounds.
- `mads_jax.smooth`: 30 named smooth stand-ins across eight families with exact mode, kink bias
  catalogue (`CATALOGUE`), `keep`, `cut`, and `guard`.
- `mads_jax.relations`: typed edge operators (`push`, `pull`, `mean_in`, `share_out`, `sum_at_src`,
  `sum_at_dst`, `flow_out`, `flow_in`).
- `mads_jax.model`: trace-checked `Model` builder refusing undeclared reads, unowned outputs,
  hidden array constants, host callbacks, and undeclared temperature training.
- `mads_jax.simulate`: `lax.scan` rollout (`simulate`) with double-entry booking, truncated
  backpropagation windows, and Tier-1 institution validity enforcement.
- `mads_jax.inference`: gradient-free strategies (`OpenES`, `Eggroll`, `CMAES`,
  `CategoricalSearch`, `IntegerSearch`), hybrid gradient-and-search training (`make_hybrid_step`,
  `make_lm_hybrid_step`, `lm_refit`), `surrogate_curve`, and `zero_gradient_report`.
- `mads_jax.audit`: Table 2 class audit (`audit`), Jacobian `identifiability`, derivative-checked
  causal claims (`check_claims`), and regularity `validate`.
- Three complete end-to-end reference models in `examples/`: `sir_typed_contacts`,
  `opinion_dynamics`, and `small_sfc_economy`.
- Float64 policy (`enable_float64`, `float64_enabled`, `require_float64`) without side effects on
  import, import-layer checker, documentation-name checker, and CI across Python 3.12 and 3.13.
