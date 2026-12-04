"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.safe_bo_comparison import (
    BATCHES,
    BETA,
    BUDGET,
    INITIAL,
    METHODS,
    POOL,
    constraint,
    fit,
    main,
    mean_filtered,
    objective,
    run,
    trajectory,
)

__all__ = [
    "BATCHES",
    "BETA",
    "BUDGET",
    "INITIAL",
    "METHODS",
    "POOL",
    "constraint",
    "fit",
    "main",
    "mean_filtered",
    "objective",
    "run",
    "trajectory",
]


if __name__ == "__main__":
    main()
