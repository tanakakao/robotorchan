"""Compatibility entry point for the case study report."""

from case_studies.materials_cost_report import (
    CONTRASTS,
    COSTS,
    FULL_EQUIVALENTS,
    INITIAL,
    LABELS,
    METHODS,
    NOISE,
    SOURCES,
    TITLES,
    actions,
    aggregate,
    distribution,
    initial_ids,
    load_catalog,
    main,
    normalized_targets,
    plot,
    read_results,
    verify,
    write_csv,
)

__all__ = [
    "CONTRASTS",
    "COSTS",
    "FULL_EQUIVALENTS",
    "INITIAL",
    "LABELS",
    "METHODS",
    "NOISE",
    "SOURCES",
    "TITLES",
    "actions",
    "aggregate",
    "distribution",
    "initial_ids",
    "load_catalog",
    "main",
    "normalized_targets",
    "plot",
    "read_results",
    "verify",
    "write_csv",
]


if __name__ == "__main__":
    main()
