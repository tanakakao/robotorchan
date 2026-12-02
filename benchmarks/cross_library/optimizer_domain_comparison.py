"""Compatibility entry point for the acquisition optimizers benchmark."""

from acquisition_optimizers.optimizer_domain_comparison import (
    BACKEND_OPTIONS,
    BATCH_SIZES,
    CASES,
    MAX_ITER,
    METHODS,
    N_TRAIN,
    QMC_SAMPLES,
    RAW_SAMPLES,
    RESTARTS,
    TOLERANCE,
    candidate_metrics,
    constraint_for,
    fixed_model,
    main,
    methods_for,
    optimize,
    run_seed,
)

__all__ = [
    "BACKEND_OPTIONS",
    "BATCH_SIZES",
    "CASES",
    "MAX_ITER",
    "METHODS",
    "N_TRAIN",
    "QMC_SAMPLES",
    "RAW_SAMPLES",
    "RESTARTS",
    "TOLERANCE",
    "candidate_metrics",
    "constraint_for",
    "fixed_model",
    "main",
    "methods_for",
    "optimize",
    "run_seed",
]


if __name__ == "__main__":
    main()
