"""Compatibility entry point for the case studies report."""

from case_studies.materials_comparison_report import (
    LABELS,
    METRICS,
    TITLES,
    distribution,
    indicator,
    load,
    load_catalog,
    main,
    normalized_targets,
    plot,
    summarize,
    trace,
    write_csv,
)

__all__ = [
    "LABELS",
    "METRICS",
    "TITLES",
    "distribution",
    "indicator",
    "load",
    "load_catalog",
    "main",
    "normalized_targets",
    "plot",
    "summarize",
    "trace",
    "write_csv",
]


if __name__ == "__main__":
    main()
