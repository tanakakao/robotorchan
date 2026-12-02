"""Compatibility entry point for the advanced BO benchmark."""

from advanced_bo.multifidelity_comparison import (
    FANTASIES,
    FIDELITIES,
    METHODS,
    N_INITIAL_DESIGNS,
    ONLINE_UNITS,
    OPTIMIZER,
    PROBLEMS,
    TARGET,
    UNITS,
    evaluation_units,
    fit,
    initial,
    main,
    propose,
    run,
    trajectory,
)

__all__ = [
    "FANTASIES",
    "FIDELITIES",
    "METHODS",
    "N_INITIAL_DESIGNS",
    "ONLINE_UNITS",
    "OPTIMIZER",
    "PROBLEMS",
    "TARGET",
    "UNITS",
    "evaluation_units",
    "fit",
    "initial",
    "main",
    "propose",
    "run",
    "trajectory",
]


if __name__ == "__main__":
    main()
