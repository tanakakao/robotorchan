"""Compatibility entry point for the case study benchmark."""

from case_studies.real_data_comparison import (
    AIRFOIL_FREQUENCIES,
    AIRFOIL_SPEED,
    BUDGET,
    INITIAL,
    MAXITER,
    METHODS,
    SOURCES,
    YACHT_FROUDE,
    OutcomeConstraint,
    Pool,
    botorch_scores,
    build_pool,
    load_pool,
    main,
    read_source,
    sklearn_prediction,
    sklearn_scores,
    trial,
)

__all__ = [
    "AIRFOIL_FREQUENCIES",
    "AIRFOIL_SPEED",
    "BUDGET",
    "INITIAL",
    "MAXITER",
    "METHODS",
    "SOURCES",
    "YACHT_FROUDE",
    "OutcomeConstraint",
    "Pool",
    "botorch_scores",
    "build_pool",
    "load_pool",
    "main",
    "read_source",
    "sklearn_prediction",
    "sklearn_scores",
    "trial",
]


if __name__ == "__main__":
    main()
