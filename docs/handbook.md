# The mads-jax Handbook

A standalone 13-page plain-language handbook explaining the architecture, four certainty
levels, double-entry accounting ledger, trace-checked model builder, 30 smooth
approximations, hybrid and batched 64-bit calibration engines, six-criterion model-class
audit, four-stage verification compiler, and a complete six-step worked code example for
`mads-jax` (version `0.2.0-dev`, verified against commit `426c6c7`).

- [Download the 13-page handbook PDF](handbook/mads-jax-handbook.pdf)
- [View the LaTeX source](handbook/mads-jax-handbook.tex)
- [View the derived number list](handbook/derived.txt)

## Sections covered

1. **Architecture and the Five-Step Workflow**: the 15 strictly ordered dependency layers
   with zero upward imports and the explicit 64-bit floating-point policy.
2. **The Typed System Description and Levels of Certainty**: four certainty levels, the
   four-step evidence ladder, static balance and prose checks, target specifications, and
   completeness checklists.
3. **State Layout, Networks, and Double-Entry Accounting**: fixed-capacity arrays, binary
   activity masks, six link-weight provenance categories, pooled-market live-share scaling,
   and the double-precision recursive-summation rounding bound.
4. **The Trace-Checked Model Builder and Forward Simulation**: read/write sandboxing,
   lagged observations and signals, parameter coordinate transforms, dated institution
   checks, and truncated reverse-mode windows.
5. **Smooth Approximations for Discrete Decisions**: all 30 smooth approximations across
   12 catalogue families, side constraints, compact-support trade-offs, named markers, and
   exact mode.
6. **Hybrid Calibration and Exact 64-Bit Batched Optimisation**: five gradient-free search
   strategies, combined updates, flat compiled trust-region Levenberg-Marquardt kernels,
   sequential forward-mode Jacobian scans, host-coordinated full-Hessian quasi-Newton
   polish, and two-sided corner-slope certification.
7. **The Model-Class Audit and the Four-Stage Verification Compiler**: the six criteria
   (C0 through C5), three bundled reference models, Stage 1 through Stage 4 tolerances, and
   the companion tamper-evident evaluation log.
8. **Scope, Recorded Blind Spots, and Summary**: mechanical guarantees alongside the
   explicit blind spots recorded by each verification stage.
9. **Worked Example: Building a Simulator Step by Step**: the complete six-step household
   epidemic simulator (declare, build, initialise, simulate, fit by automatic
   differentiation, and audit) with a plain-English explanation of what runs behind the
   scenes at every step.
