"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.turbo_comparison import (
    INITIAL,
    METHODS,
    POOL,
    PROBLEMS,
    REGIONS,
    Q,
    fit,
    main,
    problem_for,
    run,
    seeded_state,
    sobol,
    trajectory,
)

__all__ = [
    "INITIAL",
    "METHODS",
    "POOL",
    "PROBLEMS",
    "REGIONS",
    "Q",
    "fit",
    "main",
    "problem_for",
    "run",
    "seeded_state",
    "sobol",
    "trajectory",
]


if __name__ == "__main__":
    main()
