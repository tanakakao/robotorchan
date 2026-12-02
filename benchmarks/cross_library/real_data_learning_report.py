"""Compatibility entry point for the case study report."""

from case_studies.real_data_learning_report import (
    CONTRASTS,
    LABELS,
    METHODS,
    METRICS,
    SETTINGS,
    aggregate,
    design,
    distribution,
    finals,
    load,
    main,
    plot,
    verify,
    write_csv,
)

__all__ = [
    "CONTRASTS",
    "LABELS",
    "METHODS",
    "METRICS",
    "SETTINGS",
    "aggregate",
    "design",
    "distribution",
    "finals",
    "load",
    "main",
    "plot",
    "verify",
    "write_csv",
]


if __name__ == "__main__":
    main()
