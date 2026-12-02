"""Compatibility entry point for the case study report."""

from case_studies.binary_quality_constraint_report import (
    BUDGET,
    INITIAL,
    METHODS,
    distribution,
    draw,
    initial_ids,
    load,
    load_pool,
    main,
    metrics,
    summarize,
)

__all__ = [
    "BUDGET",
    "INITIAL",
    "METHODS",
    "distribution",
    "draw",
    "initial_ids",
    "load",
    "load_pool",
    "main",
    "metrics",
    "summarize",
]


if __name__ == "__main__":
    main()
