"""Training: gradient-free search strategies, and hybrid gradient plus gradient-free steps."""

from __future__ import annotations

from mads_jax.inference.batched_tr_lm import (
    BatchedTRLMConfig,
    BatchedTRLMKernels,
    BatchedTRLMResult,
    BatchedTRLMTask,
    batched_tr_lm_linear_step,
    build_batched_tr_lm_kernels,
    run_batched_tr_lm_pool,
    run_batched_vmap_audit,
)
from mads_jax.inference.cma import CMAES, cma_settings
from mads_jax.inference.hybrid import (
    HybridState,
    LMState,
    init_hybrid,
    lm_refit,
    make_hybrid_step,
    make_lm_hybrid_step,
    surrogate_check,
    surrogate_curve,
    zero_gradient_report,
)
from mads_jax.inference.search import (
    CategoricalSearch,
    Eggroll,
    IntegerSearch,
    OpenES,
    centred_ranks,
    utilities,
)

__all__ = [
    "CMAES",
    "BatchedTRLMConfig",
    "BatchedTRLMKernels",
    "BatchedTRLMResult",
    "BatchedTRLMTask",
    "CategoricalSearch",
    "Eggroll",
    "HybridState",
    "IntegerSearch",
    "LMState",
    "OpenES",
    "batched_tr_lm_linear_step",
    "build_batched_tr_lm_kernels",
    "centred_ranks",
    "cma_settings",
    "init_hybrid",
    "lm_refit",
    "make_hybrid_step",
    "make_lm_hybrid_step",
    "run_batched_tr_lm_pool",
    "run_batched_vmap_audit",
    "surrogate_check",
    "surrogate_curve",
    "utilities",
    "zero_gradient_report",
]
