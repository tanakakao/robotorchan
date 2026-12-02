"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.transfer_bo_comparison import (
    BOOTSTRAPS,
    CELLS,
    INITIAL,
    SEARCH,
    SOURCE_OPTIMA,
    SOURCE_POINTS,
    STEPS,
    TARGET,
    fit,
    main,
    objective,
    run,
    sobol,
    trajectory,
)

__all__ = [
    "BOOTSTRAPS",
    "CELLS",
    "INITIAL",
    "SEARCH",
    "SOURCE_OPTIMA",
    "SOURCE_POINTS",
    "STEPS",
    "TARGET",
    "fit",
    "main",
    "objective",
    "run",
    "sobol",
    "trajectory",
]


if __name__ == "__main__":
    main()
