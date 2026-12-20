# The mads-jax Handbook

A standalone 11-page handbook explaining the architecture, ontology tiers, double-entry
accounting ledger, trace-checked model builder, 30 smooth stand-ins, hybrid and batched
64-bit calibration engines, six-criterion model-class audit, and four-layer conserving
compiler of `mads-jax` (version `0.2.0-dev`, verified against commit `426c6c7`).

- [Download the 11-page handbook PDF](handbook/mads-jax-handbook.pdf)
- [View the LaTeX source](handbook/mads-jax-handbook.tex)
- [View the numeric provenance list](handbook/derived.txt)

## Sections covered

1. **Architecture and the Five-Step Workflow**: the 15 strictly ordered dependency layers
   with zero upward imports and the explicit 64-bit floating-point policy.
2. **The Typed Ontology and Tiers of Certainty**: Tiers 0 to 3, the four-rank credential
   ladder, static balance and prose checks, goal ontologies, and coverage inventories.
3. **State Layout, Networks, and Double-Entry Accounting**: fixed-capacity arrays, binary
   activity masks, six relation weight categories, pooled-market live-share scaling, and
   the double-precision recursive-summation rounding bound.
4. **The Trace-Checked Model Builder and Forward Simulation**: read/write sandboxing,
   lagged observations and signals, parameter coordinate transforms, dated institution
   checks, and truncated backpropagation windows.
5. **Smooth Stand-Ins for Discrete Decisions**: all 30 stand-ins across 12 catalogue
   families, side constraints, compact-support trade-offs, named markers, and exact mode.
6. **Hybrid Calibration and Exact 64-Bit Batched Optimisation**: five gradient-free search
   strategies, hybrid updates, flat compiled trust-region Levenberg-Marquardt kernels,
   sequential forward-mode Jacobian scans, host-coordinated full-Hessian quasi-Newton
   polish, and two-point Wolfe Clarke-kink bundle certification.
7. **The Model-Class Audit and the Four-Layer Compiler**: the six criteria (C0 through C5),
   three bundled reference models, Layer 1 through Layer 4 tolerances, and the companion
   append-only evaluation ledger.
8. **Scope, Recorded Blind Spots, and Concluding Summary**: mechanical guarantees alongside
   the explicit blind spots recorded by each verification layer.
