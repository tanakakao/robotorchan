"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.advanced_bo_comparison import (
    BUDGET,
    CAMPAIGNS,
    CELLS,
    INITIAL,
    LOOKAHEAD_STEPS,
    OUTPUT_COSTS,
    ROBUST_STEPS,
    SEARCH,
    causal,
    decoupled,
    fingerprint,
    fit,
    lookahead,
    main,
    robust,
    robust_reward,
    run,
    sobol,
    validate_candidate,
)

__all__ = [
    "BUDGET",
    "CAMPAIGNS",
    "CELLS",
    "INITIAL",
    "LOOKAHEAD_STEPS",
    "OUTPUT_COSTS",
    "ROBUST_STEPS",
    "SEARCH",
    "causal",
    "decoupled",
    "fingerprint",
    "fit",
    "lookahead",
    "main",
    "robust",
    "robust_reward",
    "run",
    "sobol",
    "validate_candidate",
]


if __name__ == "__main__":
    main()
