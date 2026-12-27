# Reference

Every public name of mads-jax, by module, generated from the code by
`docs/scripts/gen_reference.py`. Each entry gives the signature, the docstring and a link
to the source.

## [Top level](mads_jax.md)

`mads_jax`: Precision policy and the errors every part raises.

| Name | Summary |
|---|---|
| [`__version__`](mads_jax.md#__version__) | constant |
| [`BuildError`](mads_jax.md#builderror) | A model does not conform to its ontology, or cannot be lowered. |
| [`enable_float64`](mads_jax.md#enable_float64) | Turn on JAX's 64-bit mode. |
| [`float64_enabled`](mads_jax.md#float64_enabled) | True when JAX creates float64 arrays by default. |
| [`LedgerError`](mads_jax.md#ledgererror) | A posting template or a ledger entry breaks the balance rule. |
| [`MadsError`](mads_jax.md#madserror) | Base class of every error raised by mads_jax. |
| [`OntologyError`](mads_jax.md#ontologyerror) | An ontology is malformed, inconsistent or incomplete. |
| [`PrecisionError`](mads_jax.md#precisionerror) | JAX would compute in a precision the caller did not choose. |
| [`require_float64`](mads_jax.md#require_float64) | Refuse to proceed in float32 unless the caller opted out explicitly. |

## [Ontology](mads_jax-ontology.md)

`mads_jax.ontology`: Declare what the simulated system contains, tier by tier.

| Name | Summary |
|---|---|
| [`AgentType`](mads_jax-ontology.md#agenttype) | A kind of agent. |
| [`Claim`](mads_jax-ontology.md#claim) | An expected causal link between two observable quantities. |
| [`ConservedGroup`](mads_jax-ontology.md#conservedgroup) | Stocks whose total no internal flow changes. |
| [`CounterpartSpec`](mads_jax-ontology.md#counterpartspec) | Funded stock or flow counterpart perturbed alongside a cause to preserve Tier-0 balance. |
| [`CoverageReport`](mads_jax-ontology.md#coveragereport) | Separate goal-ontology coverage report (never blended with empirical accuracy). |
| [`Credential`](mads_jax-ontology.md#credential) | A rank on the credential ladder and the source that earns it. |
| [`Declaration`](mads_jax-ontology.md#declaration) | The tier metadata every tiered entry carries. |
| [`ElementStatus`](mads_jax-ontology.md#elementstatus) | Implementation status of one goal-ontology element in a partial model version. |
| [`EPISTEMIC_STATUSES`](mads_jax-ontology.md#epistemic_statuses) | constant |
| [`ExogenousInput`](mads_jax-ontology.md#exogenousinput) | A series that enters from outside the model, with its source and vintage. |
| [`ExogenousSector`](mads_jax-ontology.md#exogenoussector) | A sector outside the model that boundary flows may cross to. |
| [`Flow`](mads_jax-ontology.md#flow) | A named movement of quantities, produced by one mechanism. |
| [`GapEntry`](mads_jax-ontology.md#gapentry) | Mapping of one goal element into a specific model version. |
| [`GapRegister`](mads_jax-ontology.md#gapregister) | Complete mapping of a model version's partial ontology onto a GoalOntology. |
| [`GoalElement`](mads_jax-ontology.md#goalelement) | One element of a versioned goal ontology. |
| [`GoalOntology`](mads_jax-ontology.md#goalontology) | Finite, versioned target ontology with explicit boundary and dependency DAG. |
| [`GoalOntologyError`](mads_jax-ontology.md#goalontologyerror) | Raised fail-closed when a goal ontology, dependency graph, or gap register is invalid. |
| [`Institution`](mads_jax-ontology.md#institution) | A dated rule, measured constant, or dated input. |
| [`INSTITUTION_KINDS`](mads_jax-ontology.md#institution_kinds) | constant |
| [`Invariant`](mads_jax-ontology.md#invariant) | A domain-specific Tier-0 constitutive invariant (not limited to stock conservation). |
| [`INVARIANT_KINDS`](mads_jax-ontology.md#invariant_kinds) | constant |
| [`Issue`](mads_jax-ontology.md#issue) | One problem found in an ontology. |
| [`Mechanism`](mads_jax-ontology.md#mechanism) | A behavioural hypothesis with one or more alternative closures. |
| [`MisfitSignature`](mads_jax-ontology.md#misfitsignature) | Pre-registered output signature expected when a goal element is simplified or absent. |
| [`Observation`](mads_jax-ontology.md#observation) | The map from state to an output that is scored or compared with data. |
| [`Ontology`](mads_jax-ontology.md#ontology) | A typed description of the system to be simulated, with every entry tiered. |
| [`Opening`](mads_jax-ontology.md#opening) | How the opening state is built: sources, vintage and imputations. |
| [`PARAM_CHANNELS`](mads_jax-ontology.md#param_channels) | constant |
| [`Quantity`](mads_jax-ontology.md#quantity) | A field held by an agent type or by a relation's edges. |
| [`RegimeScope`](mads_jax-ontology.md#regimescope) | Explicit regime condition and horizon scope; unmatched regimes fail closed by default. |
| [`Regularity`](mads_jax-ontology.md#regularity) | A pattern used as a validation target or declared soft penalty. |
| [`REGULARITY_KINDS`](mads_jax-ontology.md#regularity_kinds) | constant |
| [`REGULARITY_ROLES`](mads_jax-ontology.md#regularity_roles) | constant |
| [`Relation`](mads_jax-ontology.md#relation) | A kind of edge between two agent types, with a fixed number of edge slots. |
| [`SourceAnchor`](mads_jax-ontology.md#sourceanchor) | Verbatim provenance span tying a literature claim or regularity to a local source. |
| [`validate_dependency_order`](mads_jax-ontology.md#validate_dependency_order) | Return True iff adding elements in `ordered_additions` respects the goal DAG. |
| [`Validity`](mads_jax-ontology.md#validity) | The dates over which a Tier-1 fact holds, and the regime it belongs to. |

## [Ontology files](mads_jax-ontology-io.md)

`mads_jax.ontology.io`: Save and load an ontology as TOML, with a content hash.

| Name | Summary |
|---|---|
| [`canonical`](mads_jax-ontology-io.md#canonical) | The ontology as plain data, in canonical order. |
| [`content_hash`](mads_jax-ontology-io.md#content_hash) | SHA-256 of the canonical TOML bytes. |
| [`from_toml`](mads_jax-ontology-io.md#from_toml) | Rebuild an ontology from its TOML text. |
| [`load`](mads_jax-ontology-io.md#load) | Read an ontology saved by `save`. |
| [`save`](mads_jax-ontology-io.md#save) | Write the canonical TOML to `path` and return its content hash. |
| [`SCHEMA_VERSION`](mads_jax-ontology-io.md#schema_version) | constant |
| [`to_toml`](mads_jax-ontology-io.md#to_toml) | The canonical TOML text of an ontology. |

## [Layout](mads_jax-core.md)

`mads_jax.core`: The state's arrays, generated from an ontology.

| Name | Summary |
|---|---|
| [`ACTIVE`](mads_jax-core.md#active) | constant |
| [`ALIVE`](mads_jax-core.md#alive) | constant |
| [`DST`](mads_jax-core.md#dst) | constant |
| [`Field`](mads_jax-core.md#field) | One array of the state or the statics. |
| [`Layout`](mads_jax-core.md#layout) | Every array a model built from one ontology holds, with its shape and kind. |
| [`SRC`](mads_jax-core.md#src) | constant |
| [`State`](mads_jax-core.md#state) | dict() -> new empty dictionary dict(mapping) -> new dictionary initialized from a mapping object's     (key, value) pairs dict(iterable) -> new dictionary initialized as if via:     d = {}     for k, v in iterable:         d[k] = v dict(**kwargs) -> new dictionary initialized with the name=value pairs     in the keyword argument list. |
| [`WEIGHT`](mads_jax-core.md#weight) | constant |

## [Ledger](mads_jax-ledger.md)

`mads_jax.ledger`: Double-entry posting and conserved totals.

| Name | Summary |
|---|---|
| [`compile_templates`](mads_jax-ledger.md#compile_templates) | One template per flow. |
| [`journal_keys`](mads_jax-ledger.md#journal_keys) | The journal's keys for one flow: those `post` writes when the flow is posted, and those a roll opens at zero each step, so that a flow no closure posts reads zero under the same keys. |
| [`Leg`](mads_jax-ledger.md#leg) | One coefficient on one array. |
| [`magnitudes`](mads_jax-ledger.md#magnitudes) | For each total: the sum of absolute values it adds up, and the number of elements. |
| [`margin_imbalances`](mads_jax-ledger.md#margin_imbalances) | For each pooled flow the journal records, its imbalance against the rounding bound. |
| [`MarginImbalance`](mads_jax-ledger.md#marginimbalance) | One pooled flow's largest imbalance in a journal, and the rounding bound at that point. |
| [`Margins`](mads_jax-ledger.md#margins) | What each source of a pooled flow pays and what each destination receives. |
| [`post`](mads_jax-ledger.md#post) | Apply every flow in `amounts`. |
| [`residuals`](mads_jax-ledger.md#residuals) | For each conserved total: (change from `before` to `after`, rounding bound). |
| [`rounding_bound`](mads_jax-ledger.md#rounding_bound) | The largest change of a conserved total that rounding alone can explain. |
| [`Template`](mads_jax-ledger.md#template) | A compiled flow: where its amount lives and which arrays its legs post to. |
| [`totals`](mads_jax-ledger.md#totals) | `instrument:<name>` (assets minus liabilities) and `group:<name>` (sum of members). |
| [`UNIT_ROUNDOFF`](mads_jax-ledger.md#unit_roundoff) | constant |

## [Smooth stand-ins](mads_jax-smooth.md)

`mads_jax.smooth`: Named smooth versions of discrete operations, cuts and guards.

| Name | Summary |
|---|---|
| [`abs_logcosh`](mads_jax-smooth.md#abs_logcosh) | tau * log cosh(x / tau), a smooth |x| that is exact at zero and never above |x|. |
| [`abs_smooth`](mads_jax-smooth.md#abs_smooth) | sqrt(x^2 + tau^2), a smooth |x| that never falls below it (pseudo-Huber). |
| [`bias_at_kink`](mads_jax-smooth.md#bias_at_kink) | Smooth value minus exact value at the point of non-differentiability. |
| [`CATALOGUE`](mads_jax-smooth.md#catalogue) | constant |
| [`choice_gumbel`](mads_jax-smooth.md#choice_gumbel) | A Gumbel-softmax sample (Jang, Gu and Poole 2017; Maddison, Mnih and Teh 2017): a smooth, random one-hot draw from the logit choice probabilities. |
| [`choice_logit`](mads_jax-smooth.md#choice_logit) | Softmax shares, the multinomial logit: share_i proportional to exp(u_i / tau). |
| [`choice_segment`](mads_jax-smooth.md#choice_segment) | Logit shares within groups: each member's share of its group, from its score. |
| [`choice_sparse`](mads_jax-smooth.md#choice_sparse) | Sparsemax shares (Martins and Astudillo 2016): the Euclidean projection of u / tau onto the simplex, which gives clearly worse options a share of exactly zero. |
| [`clip`](mads_jax-smooth.md#clip) | A smooth clip to [lo, hi], built from two softplus floors. |
| [`cut`](mads_jax-smooth.md#cut) | Stop the gradient through `x`: a named, reasoned departure from differentiability. |
| [`exact`](mads_jax-smooth.md#exact) | Inside this block, stand-ins take exact values forward and smooth slopes backward. |
| [`guard`](mads_jax-smooth.md#guard) | `x` where it is positive and `fill` elsewhere, as a named numerical guard. |
| [`is_exact`](mads_jax-smooth.md#is_exact) | True inside `exact()`. |
| [`keep`](mads_jax-smooth.md#keep) | Keep `value` exactly discrete: no smoothing, and no gradient through it. |
| [`n_way_bias`](mads_jax-smooth.md#n_way_bias) | The bias of `smax_n` with n equal values. |
| [`piecewise_linear`](mads_jax-smooth.md#piecewise_linear) | A smooth piecewise-linear schedule through 0, with slopes[k] between knots k-1 and k. |
| [`rank`](mads_jax-smooth.md#rank) | Smooth ascending rank from 0, the sum over others of sigmoid((x_i - x_j) / tau). |
| [`ration`](mads_jax-smooth.md#ration) | Proportional rationing: each claimant receives demand * smin(1, supply / total demand). |
| [`relu`](mads_jax-smooth.md#relu) | Softplus, tau * log(1 + exp(x / tau)), a smooth max(x, 0). |
| [`relu_quadratic`](mads_jax-smooth.md#relu_quadratic) | A quadratic blend on [-tau, tau], exactly max(x, 0) outside it (once differentiable). |
| [`relu_square`](mads_jax-smooth.md#relu_square) | Squareplus, (x + sqrt(x^2 + 4 tau^2)) / 2, an algebraic smooth max(x, 0). |
| [`relu_swish`](mads_jax-smooth.md#relu_swish) | Swish, x * sigmoid(x / tau): zero bias at zero, but it dips below zero. |
| [`round_`](mads_jax-smooth.md#round_) | A smooth round to the nearest integer, exact at integers (soft rounding). |
| [`sign`](mads_jax-smooth.md#sign) | tanh(x / tau), a smooth sign. |
| [`smax`](mads_jax-smooth.md#smax) | Log-sum-exp smooth max(a, b). |
| [`smax_n`](mads_jax-smooth.md#smax_n) | Log-sum-exp smooth max along an axis. |
| [`smax_poly`](mads_jax-smooth.md#smax_poly) | Polynomial smooth max: exactly max(a, b) when the inputs differ by more than tau. |
| [`smin`](mads_jax-smooth.md#smin) | Log-sum-exp smooth min(a, b). |
| [`smin_n`](mads_jax-smooth.md#smin_n) | Log-sum-exp smooth min along an axis. |
| [`smin_poly`](mads_jax-smooth.md#smin_poly) | Polynomial smooth min: exactly min(a, b) when the inputs differ by more than tau. |
| [`smin_power`](mads_jax-smooth.md#smin_power) | Power smooth min of positive inputs, (a^-p + b^-p)^(-1/p). |
| [`sort`](mads_jax-smooth.md#sort) | Smooth descending sort by the NeuralSort relaxation (Grover et al. |
| [`StandIn`](mads_jax-smooth.md#standin) | The properties of one stand-in, for choosing between them and for the audit. |
| [`step`](mads_jax-smooth.md#step) | Logistic step, sigmoid((x - threshold) / tau). |
| [`step_algebraic`](mads_jax-smooth.md#step_algebraic) | Algebraic step, (1 + z / sqrt(1 + z^2)) / 2 with z = (x - threshold) / tau. |
| [`step_arctan`](mads_jax-smooth.md#step_arctan) | Arctangent step, 1/2 + arctan((x - threshold) / tau) / pi. |
| [`step_cubic`](mads_jax-smooth.md#step_cubic) | Cubic smoothstep on [threshold - tau, threshold + tau], exact outside it. |
| [`step_probit`](mads_jax-smooth.md#step_probit) | Normal-CDF step, Phi((x - threshold) / tau). |
| [`step_ramp`](mads_jax-smooth.md#step_ramp) | Linear ramp on [threshold - tau, threshold + tau], exact outside it. |

## [Relations](mads_jax-relations.md)

`mads_jax.relations`: Operations along the edges of a relation.

| Name | Summary |
|---|---|
| [`Edges`](mads_jax-relations.md#edges) | The edge arrays of one relation, and the sizes of its two agent types. |

## [Model](mads_jax-model.md)

`mads_jax.model`: Build a simulator against its ontology.

| Name | Summary |
|---|---|
| [`BuildReport`](mads_jax-model.md#buildreport) | What the build found that is not an error. |
| [`BuiltModel`](mads_jax-model.md#builtmodel) | A frozen model: its ontology, layout, templates, parameters and checked phases. |
| [`make_view`](mads_jax-model.md#make_view) | A read view in which each `rel.<name>` read is an Edges object over its edge arrays. |
| [`Model`](mads_jax-model.md#model) | Collects phase code, parameters, aggregates and observations for one ontology. |
| [`ParamSpec`](mads_jax-model.md#paramspec) | One parameter: what it belongs to, its domain, its starting value and how it trains. |
| [`Phase`](mads_jax-model.md#phase) | One closure of one mechanism, as the step runs it. |
| [`Readout`](mads_jax-model.md#readout) | An aggregate (carried to the next step) or an observation (saved each step). |
| [`ReadView`](mads_jax-model.md#readview) | What a phase sees: its declared reads, its random key and the step index. |

## [Simulation](mads_jax-simulate.md)

`mads_jax.simulate`: Step a built model forward in time.

| Name | Summary |
|---|---|
| [`simulate`](mads_jax-simulate.md#simulate) | Roll the model `steps` steps from `state`. |
| [`Trajectory`](mads_jax-simulate.md#trajectory) | What a roll records at every step, each with a leading axis of length `steps`. |
| [`with_aggregates`](mads_jax-simulate.md#with_aggregates) | The state with its aggregates computed from it, as the first step's phases read them. |
| [`with_observations`](mads_jax-simulate.md#with_observations) | The state with the opening values of the observations the roll carries. |

## [Training](mads_jax-inference.md)

`mads_jax.inference`: Gradient, gradient-free and hybrid training.

| Name | Summary |
|---|---|
| [`apply_orthogonal_alignment`](mads_jax-inference.md#apply_orthogonal_alignment) | Left-multiply model coordinates by an orthogonal matrix R in O(4). |
| [`batched_tr_lm_linear_step`](mads_jax-inference.md#batched_tr_lm_linear_step) | One active-set box-projected damped Gauss-Newton step `(u_cand, s_eff)` in pure JAX. |
| [`BatchedTRLMConfig`](mads_jax-inference.md#batchedtrlmconfig) | Hyperparameters for flat device-resident batched Trust-Region Levenberg-Marquardt. |
| [`BatchedTRLMKernels`](mads_jax-inference.md#batchedtrlmkernels) | Flat compiled linear-algebra kernels for device-resident batched TR-LM. |
| [`BatchedTRLMResult`](mads_jax-inference.md#batchedtrlmresult) | Outcome of one completed task from `run_batched_tr_lm_pool`. |
| [`BatchedTRLMTask`](mads_jax-inference.md#batchedtrlmtask) | One optimization task queued into `run_batched_tr_lm_pool`. |
| [`build_batched_tr_lm_kernels`](mads_jax-inference.md#build_batched_tr_lm_kernels) | Compile flat device-resident linear-algebra kernels for `d_dim`-dimensional TR-LM. |
| [`canonical_nonlinearity_basis`](mads_jax-inference.md#canonical_nonlinearity_basis) | Compute member-independent canonical orthogonal basis R_basis = R_canon R_nl (Appendix B). |
| [`CategoricalSearch`](mads_jax-inference.md#categoricalsearch) | A categorical distribution over each choice, trained by the score-function estimate. |
| [`centred_ranks`](mads_jax-inference.md#centred_ranks) | Utilities in [-0.5, 0.5]: the lowest loss gets +0.5 and the highest -0.5. |
| [`check_nesterov_batch_guard`](mads_jax-inference.md#check_nesterov_batch_guard) | Guard against Nesterov momentum blowup when Monte Carlo batch size b < O(d). |
| [`clarke_kink_bundle_probe`](mads_jax-inference.md#clarke_kink_bundle_probe) | Evaluate a two-point Wolfe Clarke subdifferential bundle across a piecewise-linear kink. |
| [`ClarkeKinkProbeResult`](mads_jax-inference.md#clarkekinkproberesult) | Outcome of a two-point Wolfe bundle probe across a piecewise-linear kink. |
| [`classify_convergence_status`](mads_jax-inference.md#classify_convergence_status) | Classify optimizer exit status without marking a high-gradient plateau converged. |
| [`cma_settings`](mads_jax-inference.md#cma_settings) |  |
| [`CMAES`](mads_jax-inference.md#cmaes) | CMA-ES with Hansen's default constants, draws and ranking (host strategy; see module). |
| [`compute_dataset_fishers`](mads_jax-inference.md#compute_dataset_fishers) | Compute exact FP64 JVP Fisher matrices across a batch of 4D parameter draws. |
| [`compute_model_jacobians`](mads_jax-inference.md#compute_model_jacobians) | Compute batch of exact 4x4 Jacobians J_b = d eta / d theta for a WhitenedRealNVPModel. |
| [`diagnose_normal_gradient_attenuation`](mads_jax-inference.md#diagnose_normal_gradient_attenuation) | Compare unrolled LM projection gradients against detached PAL pre-projection gradients. |
| [`Eggroll`](mads_jax-inference.md#eggroll) | Low-rank evolution strategies for matrix parameters (EGGROLL, Sarkar et al. |
| [`evaluate_flattening_metrics`](mads_jax-inference.md#evaluate_flattening_metrics) | Evaluate Fisher condition-number reduction, Eq. |
| [`exact_jvp_fisher`](mads_jax-inference.md#exact_jvp_fisher) | Exact Gauss-Newton Fisher matrix F(theta) = J^T Sigma_obs^{-1} J via scan_jvp_jacobian. |
| [`FlatteningMetrics`](mads_jax-inference.md#flatteningmetrics) | Summary metrics for raw vs flattened Fisher geometry and exact invertibility. |
| [`HybridState`](mads_jax-inference.md#hybridstate) | HybridState(grad_params: 'PyTree', opt_state: 'PyTree', search_state: 'Any'). |
| [`init_hybrid`](mads_jax-inference.md#init_hybrid) | The starting state: the optimiser's state for the gradient set, the strategy's for the searched set. |
| [`init_pal_weights`](mads_jax-inference.md#init_pal_weights) | Initialize non-negative PAL penalty weights (Aebersold et al., Eq. |
| [`init_price_stl_state`](mads_jax-inference.md#init_price_stl_state) | Validate and initialize Algorithm 3 Price-STL-proj state inside K_C. |
| [`IntegerSearch`](mads_jax-inference.md#integersearch) | Evolution strategies on a continuous mean, with every member evaluated at an integer. |
| [`jacobian_procrustes_align`](mads_jax-inference.md#jacobian_procrustes_align) | Solve Jacobian orthogonal Procrustes Eq. |
| [`lm_refit`](mads_jax-inference.md#lm_refit) | Levenberg-Marquardt on the gradient set with the searched set fixed at `searched`. |
| [`LMState`](mads_jax-inference.md#lmstate) | LMState(grad_params: 'PyTree', mu: 'Array', search_state: 'Any'). |
| [`make_hybrid_step`](mads_jax-inference.md#make_hybrid_step) | A compiled step that trains the gradient set and the searched set together. |
| [`make_lm_hybrid_step`](mads_jax-inference.md#make_lm_hybrid_step) | A hybrid step whose gradient half is Levenberg-Marquardt on residuals, as DABS's trainer. |
| [`merge_shard_results`](mads_jax-inference.md#merge_shard_results) | Merge disjoint metadata or result dictionaries from separate-process multi-GPU shards. |
| [`NesterovBatchGuardReport`](mads_jax-inference.md#nesterovbatchguardreport) | Decision record for the Park et al. |
| [`NormalGradientAttenuationReport`](mads_jax-inference.md#normalgradientattenuationreport) | Comparison of normal-subspace objective gradients under unrolled LM vs detached PAL. |
| [`OpenES`](mads_jax-inference.md#openes) | Gaussian evolution strategies with antithetic pairs (Salimans et al. |
| [`paired_gvi_gradient`](mads_jax-inference.md#paired_gvi_gradient) | Second-order paired GVI gradient estimator G_paired (Park et al., Proposition C.5). |
| [`paired_prox_cov_update`](mads_jax-inference.md#paired_prox_cov_update) | Closed-form Cholesky proximal covariance update (Park et al., Proposition C.2). |
| [`paired_prox_gvi_step`](mads_jax-inference.md#paired_prox_gvi_step) | One Algorithm 2 Cholesky proximal GVI step with paired gradient estimator. |
| [`PairedProxState`](mads_jax-inference.md#pairedproxstate) | State of Algorithm 2 Cholesky proximal acceleration (Park et al., 2027). |
| [`pal_loss`](mads_jax-inference.md#pal_loss) | Scalar Projection-Adaptive Loss (Aebersold et al., Eq. |
| [`pal_loss_with_aux`](mads_jax-inference.md#pal_loss_with_aux) | Compute Projection-Adaptive Loss (Eq. |
| [`pal_update_weights`](mads_jax-inference.md#pal_update_weights) | Log-gap adaptive penalty update (Aebersold et al., Eq. |
| [`PALStepAux`](mads_jax-inference.md#palstepaux) | Auxiliary detached repair diagnostics returned by pal_loss_with_aux. |
| [`PALWeights`](mads_jax-inference.md#palweights) | Adaptive log-gap penalty multipliers for Projection-Adaptive Loss (Eq. |
| [`price_stl_gradient`](mads_jax-inference.md#price_stl_gradient) | Price-STL symmetric-root gradient estimator (Park et al., Section 4.2). |
| [`price_stl_proj_step`](mads_jax-inference.md#price_stl_proj_step) | One Algorithm 3 Price-STL-proj Gaussian variational inference step (Park et al., 2027). |
| [`PriceSTLState`](mads_jax-inference.md#pricestlstate) | State of Algorithm 3 projected symmetric-root GVI (Park et al., 2027). |
| [`project_spd_box`](mads_jax-inference.md#project_spd_box) | Euclidean spectral projection P_{K_C} onto [1/(2 sqrt(beta)) I, 2/sqrt(alpha) I]. |
| [`projected_lbfgs_direction`](mads_jax-inference.md#projected_lbfgs_direction) | Compute a full-Gauss-Newton-preconditioned box-projected two-loop L-BFGS step direction. |
| [`RealNVPLayerParams`](mads_jax-inference.md#realnvplayerparams) | Trainable FP64 weights for one 2-vs-2 affine coupling layer. |
| [`run_batched_tr_lm_pool`](mads_jax-inference.md#run_batched_tr_lm_pool) | Run an arbitrary queue of TR-LM tasks device-resident with zero-overhead slot refill. |
| [`run_batched_vmap_audit`](mads_jax-inference.md#run_batched_vmap_audit) | Evaluate `audit_fn` across `items` using one fixed-width compiled `jax.vmap` kernel. |
| [`run_cpu_audit`](mads_jax-inference.md#run_cpu_audit) | Execute a post-hoc accounting or ledger audit on CPU when the CPU backend is enabled. |
| [`scan_jvp_jacobian`](mads_jax-inference.md#scan_jvp_jacobian) | Compute exact `[M, K]` Jacobian via sequential `lax.scan` over forward-mode JVPs. |
| [`surrogate_check`](mads_jax-inference.md#surrogate_check) | Agreement between the smoothed model's gradient and an estimate of the exact model's. |
| [`surrogate_curve`](mads_jax-inference.md#surrogate_curve) | `surrogate_check` over a sweep of `sigma`: (sigma, cosine, norm ratio) for each. |
| [`train_whitened_realnvp`](mads_jax-inference.md#train_whitened_realnvp) | Train a 4-layer FP64 WhitenedRealNVP via JIT-compiled lax.scan Adam. |
| [`utilities`](mads_jax-inference.md#utilities) | What each member contributes to the step: higher for lower loss, mean zero. |
| [`whitened_realnvp_forward`](mads_jax-inference.md#whitened_realnvp_forward) | Zero-closure forward map theta -> eta for a single 4D vector. |
| [`whitened_realnvp_forward_and_logdet`](mads_jax-inference.md#whitened_realnvp_forward_and_logdet) | Zero-closure forward map theta -> (eta, exact pointwise log|det d eta / d theta|). |
| [`whitened_realnvp_inverse`](mads_jax-inference.md#whitened_realnvp_inverse) | Exact analytic inverse map eta -> theta reversing rotation, whitening, and couplings. |
| [`WhitenedRealNVPModel`](mads_jax-inference.md#whitenedrealnvpmodel) | Pure functional FP64 state of a 4-layer WhitenedRealNVP diffeomorphism. |
| [`yamashita_fukushima_lm_step`](mads_jax-inference.md#yamashita_fukushima_lm_step) | Single-step Yamashita-Fukushima damped LM constraint repair (Aebersold et al., Eq. |
| [`yamashita_fukushima_project`](mads_jax-inference.md#yamashita_fukushima_project) | Multi-step Yamashita-Fukushima damped LM inference projection via lax.scan. |
| [`zero_gradient_report`](mads_jax-inference.md#zero_gradient_report) | Gradient-set leaves whose gradient is exactly zero for every member, with the cause. |

## [Audit](mads_jax-audit.md)

`mads_jax.audit`: Table 2 marks, identifiability, causal claims and validation.

| Name | Summary |
|---|---|
| [`ABSENT`](mads_jax-audit.md#absent) | constant |
| [`Audit`](mads_jax-audit.md#audit) | The audit of one built model. |
| [`audit`](mads_jax-audit.md#audit) | The model's Table 2 row, its verdict, and every named departure from the class. |
| [`audit_chaotic_jacobians`](mads_jax-audit.md#audit_chaotic_jacobians) | Run the full 6-metric chaotic Jacobian audit along a trajectory in strict FP64. |
| [`audit_surrogate_adjoint_amplification`](mads_jax-audit.md#audit_surrogate_adjoint_amplification) | Audit a lifted dynamical surrogate for backward adjoint amplification and small-amp bias. |
| [`benettin_ftle_kernel`](mads_jax-audit.md#benettin_ftle_kernel) | Finite-time top Lyapunov exponent via Benettin RK4 tangent propagation in lax.scan. |
| [`BurgersConfig`](mads_jax-audit.md#burgersconfig) | Configuration for the 1D periodic viscous Burgers simulator. |
| [`certify_k1_adjoint`](mads_jax-audit.md#certify_k1_adjoint) | Certify finite-depth reverse-sweep custom_vjp against unrolled AD and equation IFT. |
| [`channel_identifiability`](mads_jax-audit.md#channel_identifiability) | Compare aggregate and channel-split Jacobians to detect cancelling opposing channels. |
| [`ChannelIdentifiability`](mads_jax-audit.md#channelidentifiability) | Aggregate and per-channel identifiability reports flagging opposing-channel cancellation. |
| [`ChaoticJacobianAudit`](mads_jax-audit.md#chaoticjacobianaudit) | Trajectory-level 6-metric chaotic Jacobian audit report. |
| [`check_claims`](mads_jax-audit.md#check_claims) | Every claim of the model's ontology, read at sampled states along a trajectory. |
| [`check_claims_irf`](mads_jax-audit.md#check_claims_irf) | Check ontology claims with FP64 multi-horizon funded IRFs and forward-mode JVP. |
| [`check_tier2_disjointness`](mads_jax-audit.md#check_tier2_disjointness) | Verify Tier-2a soft penalties and Tier-2b held-out targets are strictly disjoint. |
| [`ClaimResult`](mads_jax-audit.md#claimresult) | ClaimResult(claim: 'str', sign: 'str', smooth_agree: 'float', exact_agree: 'float', unknown: 'int', samples: 'int', decided: 'int', exact_unknown: 'int', note: 'str' = 'total derivative: indirect paths included'). |
| [`compare_confinement_stability`](mads_jax-audit.md#compare_confinement_stability) | Negative control comparing unconfined vs exterior-confined rollout stability. |
| [`compare_l0_vs_l1_driver_recovery`](mads_jax-audit.md#compare_l0_vs_l1_driver_recovery) | Compare decoupled hard-concrete L0 masking + refit against L1 weight shrinkage. |
| [`compute_linearized_propagator`](mads_jax-audit.md#compute_linearized_propagator) | Exact FP64 tangent propagator L = dN/dq|_{base_state} via scan_jvp_jacobian. |
| [`confined_neural_rhs`](mads_jax-audit.md#confined_neural_rhs) | Apply C^1-smooth radial exterior restoring dissipation strictly outside r_safe. |
| [`ConfinementStabilityReport`](mads_jax-audit.md#confinementstabilityreport) | Negative-control stability comparison between unconfined and confined rollouts. |
| [`ConvEncoderParams`](mads_jax-audit.md#convencoderparams) | Two-layer periodic 1D tanh convolutional encoder parameters. |
| [`equation_level_ift_adjoint`](mads_jax-audit.md#equation_level_ift_adjoint) | Compute equation-level IFT adjoint via global Hessian solve at executed state x_star. |
| [`fit_lifted_operator`](mads_jax-audit.md#fit_lifted_operator) | Train an 8-channel lifted operator via bilevel ridge + multi-step rollout Adam. |
| [`hard_concrete_l0_mask`](mads_jax-audit.md#hard_concrete_l0_mask) | Decoupled hard-concrete L0 gate mask (Louizos et al., 2018; Boussard et al., Sec. |
| [`hard_concrete_l0_penalty`](mads_jax-audit.md#hard_concrete_l0_penalty) | Closed-form expected L0 norm sum_j P(z_j > 0) for hard-concrete gates. |
| [`Identifiability`](mads_jax-audit.md#identifiability) | Identifiability(singular_values: 'np.ndarray[Any, np.dtype[np.float64]]', above_tenth: 'int', names: 'list[str]', weak: 'list[list[tuple[str, float]]]', mechanisms: 'dict[str, str]', scaled: 'bool' = False). |
| [`identifiability`](mads_jax-audit.md#identifiability) | Singular values of d outputs / d params, and the weakest directions by parameter name. |
| [`IRFClaimResult`](mads_jax-audit.md#irfclaimresult) | Multi-horizon funded impulse-response and forward-mode JVP sign-compatibility result. |
| [`K1AdjointCertResult`](mads_jax-audit.md#k1adjointcertresult) | Structured output of the finite-depth adjoint certification gate. |
| [`L0VsL1ComparisonReport`](mads_jax-audit.md#l0vsl1comparisonreport) | Comparison of decoupled hard-concrete L0 masking + refit against L1 regularization. |
| [`LiftedOperatorModel`](mads_jax-audit.md#liftedoperatormodel) | Fitted Koopman / SALTO lifted transfer operator in FP64. |
| [`linked_regularities`](mads_jax-audit.md#linked_regularities) | The regularities that name an observation the model implements. |
| [`lorenz63_rhs`](mads_jax-audit.md#lorenz63_rhs) | Canonical 3D chaotic Lorenz-63 vector field with constant divergence -(sigma+1+beta). |
| [`make_confined_rhs`](mads_jax-audit.md#make_confined_rhs) | Return a confined RHS callable wrapping rhs_fn with exterior radial dissipation. |
| [`make_planted_blowup_surrogate`](mads_jax-audit.md#make_planted_blowup_surrogate) | Plant a high-wavenumber unstable mode into G_full (negative control for audit). |
| [`model_mechanisms`](mads_jax-audit.md#model_mechanisms) | Each parameter's mechanism (or institution), for the identifiability report. |
| [`PARTIAL`](mads_jax-audit.md#partial) | constant |
| [`point_jacobian_metrics`](mads_jax-audit.md#point_jacobian_metrics) | Compute all 6 pointwise Jacobian metrics via scan_jvp_jacobian in strict FP64. |
| [`PointJacobianMetrics`](mads_jax-audit.md#pointjacobianmetrics) | Six pointwise chaotic Jacobian diagnostics in strict FP64. |
| [`regularity_sensitivity`](mads_jax-audit.md#regularity_sensitivity) | Compute reverse-mode gradient sensitivity of a regularity metric w.r.t. |
| [`RegularitySensitivity`](mads_jax-audit.md#regularitysensitivity) | Gradient sensitivity of a Tier-2 regularity with respect to Tier-3 parameters. |
| [`rk4_rollout_kernel`](mads_jax-audit.md#rk4_rollout_kernel) | Roll out dx/dt = rhs_fn(x) for n_steps with RK4 via lax.scan, returning (n_steps+1, D). |
| [`rk4_step_kernel`](mads_jax-audit.md#rk4_step_kernel) | Single classical 4th-order Runge-Kutta step in strict FP64. |
| [`SALTOAdjointAuditResult`](mads_jax-audit.md#saltoadjointauditresult) | Structured output from audit_surrogate_adjoint_amplification. |
| [`SATISFIED`](mads_jax-audit.md#satisfied) | constant |
| [`Scan`](mads_jax-audit.md#scan) | The C0 scan of one function: what the audit would find on its differentiated path. |
| [`scan_function`](mads_jax-audit.md#scan_function) | Run the audit's C0 scan over `fn(*args)`, with every output live. |
| [`solve_vbd`](mads_jax-audit.md#solve_vbd) | Host-validated entry point for the 20-node nonlinear Gauss-Seidel block solver. |
| [`ThreeStageResult`](mads_jax-audit.md#threestageresult) | Three-stage Tier-2b diagnostic across opening, untrained rollout, and trained rollout. |
| [`validate`](mads_jax-audit.md#validate) | Each held-out Tier-2b regularity's observation summarised over `trajectory`. |
| [`validate_three_stage`](mads_jax-audit.md#validate_three_stage) | Evaluate every held-out Tier-2b regularity at opening, untrained, and trained stages. |
| [`ValidationResult`](mads_jax-audit.md#validationresult) | ValidationResult(regularity: 'str', observation: 'str', summary: 'str', reference: 'float', value: 'float', gap: 'float'). |
| [`VBDConfig`](mads_jax-audit.md#vbdconfig) | Static configuration for the 20-node nonlinear Gauss-Seidel block solver. |

## [Verifier](mads_jax-verifier.md)

`mads_jax.verifier`: Four-layer fail-closed verification stack and epistemic certificates.

| Name | Summary |
|---|---|
| [`AppendOnlyLookLedger`](mads_jax-verifier.md#appendonlylookledger) | Hash-chained append-only checking look ledger enforcing per-version and domain caps. |
| [`BranchActivationReport`](mads_jax-verifier.md#branchactivationreport) | Activation fractions for conditional branches across rollouts. |
| [`BudgetExceededError`](mads_jax-verifier.md#budgetexceedederror) | Raised fail-closed when a version or domain checking look budget is exhausted. |
| [`CausalLevel`](mads_jax-verifier.md#causallevel) |  |
| [`CertifiedSTEReport`](mads_jax-verifier.md#certifiedstereport) | Diagnostic report emitted by Layer 3 Certified STE verification. |
| [`ChangeTag`](mads_jax-verifier.md#changetag) | Reason tag required on every candidate change. |
| [`check_static_flow_balance`](mads_jax-verifier.md#check_static_flow_balance) | Compile-time check that non-boundary transfer flows conserve every conserved group. |
| [`CheckKind`](mads_jax-verifier.md#checkkind) |  |
| [`ClaimType`](mads_jax-verifier.md#claimtype) |  |
| [`compute_empirical_errors`](mads_jax-verifier.md#compute_empirical_errors) | Compute RMSE and MAE per series while rejecting any NaN or Inf fail-closed. |
| [`compute_three_stage_diagnostics`](mads_jax-verifier.md#compute_three_stage_diagnostics) | Compute fail-closed empirical diagnostics across opening, untrained, and trained stages. |
| [`diagnose_misfits`](mads_jax-verifier.md#diagnose_misfits) | Diagnose observed residuals against every simplified or absent element in `register`. |
| [`DiagnosisKind`](mads_jax-verifier.md#diagnosiskind) | Outcome of matching an observed residual vector against the gap register. |
| [`DirectionalGradientReport`](mads_jax-verifier.md#directionalgradientreport) | Structured diagnostic output of randomized directional Layer 3 verification. |
| [`EpistemicCertificate`](mads_jax-verifier.md#epistemiccertificate) | Certificate separating verification, validation, coverage, and reliability. |
| [`ExactRuleRestorationReport`](mads_jax-verifier.md#exactrulerestorationreport) | Forward divergence between smooth surrogate and unsmoothed sharp discrete rule. |
| [`extract_tier_metadata`](mads_jax-verifier.md#extract_tier_metadata) | Derive Tier1Entry and Tier3Metadata records from native Ontology and optional BuiltModel. |
| [`GradientFidelityReport`](mads_jax-verifier.md#gradientfidelityreport) | Layer 3 gradient-fidelity, channel-split, exact-rule restoration, and JAX contract report. |
| [`GradientMode`](mads_jax-verifier.md#gradientmode) |  |
| [`is_finite_number`](mads_jax-verifier.md#is_finite_number) | Return True iff value is a real finite float (rejects bool, NaN, and Inf). |
| [`jacobian_well_determined_count`](mads_jax-verifier.md#jacobian_well_determined_count) | Count Jacobian singular values above ratio_threshold times the largest singular value. |
| [`LayerResult`](mads_jax-verifier.md#layerresult) | Structured pass/fail verdict emitted by one verifier layer. |
| [`LookLedgerError`](mads_jax-verifier.md#lookledgererror) | Base error for fail-closed checking look ledger and prediction-gate refusals. |
| [`LookRecord`](mads_jax-verifier.md#lookrecord) | One immutable checking-data look recorded in the append-only ledger. |
| [`MisfitDiagnosis`](mads_jax-verifier.md#misfitdiagnosis) | Structured diagnosis of an observed residual vector against a GapRegister. |
| [`ParamChannel`](mads_jax-verifier.md#paramchannel) |  |
| [`PredictionSpec`](mads_jax-verifier.md#predictionspec) | Single pre-registered directional prediction written before executing a round. |
| [`QuineSwapReport`](mads_jax-verifier.md#quineswapreport) | Measured sensitivity to swapping one fixed Tier-1 auxiliary assumption and refitting. |
| [`ResultGrade`](mads_jax-verifier.md#resultgrade) |  |
| [`RoundRecord`](mads_jax-verifier.md#roundrecord) | Full audit record for one candidate iterative improvement round. |
| [`run_four_layer_verifier`](mads_jax-verifier.md#run_four_layer_verifier) | Execute Layers 1 through 4 and emit a structured EpistemicCertificate. |
| [`run_quine_swaps`](mads_jax-verifier.md#run_quine_swaps) | Run Quinean fixed-part swap sensitivity across Tier-1 measured_constant uncertainty bounds. |
| [`score_predictions`](mads_jax-verifier.md#score_predictions) | Score pre-registered predictions and flag any large unpredicted side effects. |
| [`ScoredPrediction`](mads_jax-verifier.md#scoredprediction) | Immutable outcome of scoring one pre-registered PredictionSpec against observed deltas. |
| [`SignatureScore`](mads_jax-verifier.md#signaturescore) | Alignment score of one goal element's predicted and rival signatures. |
| [`TamperDetectedError`](mads_jax-verifier.md#tamperdetectederror) | Raised fail-closed when the append-only SHA-256 hash chain does not verify. |
| [`Tier1Entry`](mads_jax-verifier.md#tier1entry) | Three-way Tier-1 declaration separating enacted rules, measured constants, and inputs. |
| [`Tier1Kind`](mads_jax-verifier.md#tier1kind) |  |
| [`Tier3Metadata`](mads_jax-verifier.md#tier3metadata) | Declared joining rules, idealisations, channel, and acceptance bounds for a Tier-3 rule. |
| [`VerifierConfig`](mads_jax-verifier.md#verifierconfig) | Numerical thresholds for the four-layer conserving simulator verifier. |
| [`VerifierRun`](mads_jax-verifier.md#verifierrun) | Complete result of running the four-layer verifier stack. |
| [`verify_callable_conservation`](mads_jax-verifier.md#verify_callable_conservation) | Run compile-time and multi-draw runtime Tier-0 conservation checks on any JAX simulator. |
| [`verify_callable_invariants`](mads_jax-verifier.md#verify_callable_invariants) | Domain-general Tier-0 invariant verifier for any JAX simulator. |
| [`verify_certified_ste`](mads_jax-verifier.md#verify_certified_ste) | Verify a per-switch STE operator fail-closed against smooth backward and sharp macro FD. |
| [`verify_empirical_and_certify`](mads_jax-verifier.md#verify_empirical_and_certify) | Run Layer 4 empirical validation and emit a structured EpistemicCertificate. |
| [`verify_gradients`](mads_jax-verifier.md#verify_gradients) | Run Layer 3 gradient-fidelity, channel-split, restoration, and JAX contract checks. |
| [`verify_gradients_directional`](mads_jax-verifier.md#verify_gradients_directional) | Verify high-dimensional reverse-mode AD via K Gaussian directional two-scale probes. |
| [`verify_mads_conservation`](mads_jax-verifier.md#verify_mads_conservation) | Run compile-time and multi-draw runtime Tier-0 conservation checks on a BuiltModel. |
| [`verify_mads_invariants`](mads_jax-verifier.md#verify_mads_invariants) | Run compile-time and multi-draw runtime Tier-0 invariant checks on a BuiltModel. |
| [`verify_structure`](mads_jax-verifier.md#verify_structure) | Run Layer 1 fail-closed structural, tiering, and provenance checks. |

## [Compiler](mads_jax-compiler.md)

`mads_jax.compiler`: Declarative conserving simulator compiler gating Layers 1 through 3.

| Name | Summary |
|---|---|
| [`CompilationError`](mads_jax-compiler.md#compilationerror) | Raised fail-closed when a candidate simulator fails Layer 1, 2, or 3 compile checks. |
| [`CompiledSimulator`](mads_jax-compiler.md#compiledsimulator) | Immutable JIT-compiled conserving simulator certified through Layers 1 to 3. |
| [`CompileReport`](mads_jax-compiler.md#compilereport) | Compile-time verification artifact attached to every CompiledSimulator. |
| [`ConservingCompiler`](mads_jax-compiler.md#conservingcompiler) | Fail-closed compiler gating Layers 1 (structure), 2 (Tier 0), and 3 (gradients). |
| [`SimulatorSpec`](mads_jax-compiler.md#simulatorspec) | Declarative input to ConservingCompiler bundling ontology, tiers, and JAX callables. |
