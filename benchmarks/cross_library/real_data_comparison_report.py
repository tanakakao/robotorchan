"""Compatibility entry point for the case study report."""

from case_studies.real_data_comparison_report import (
    CASE_METRICS,
    LABELS,
    distribution,
    draw,
    load,
    load_pool,
    main,
    metrics,
    regret,
    summarize,
    verify,
    write_csv,
)

__all__ = [
    "CASE_METRICS",
    "LABELS",
    "distribution",
    "draw",
    "load",
    "load_pool",
    "main",
    "metrics",
    "regret",
    "summarize",
    "verify",
    "write_csv",
]


if __name__ == "__main__":
    main()
