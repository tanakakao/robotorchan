"""Compatibility entry point for the active learning report."""

from active_learning.active_learning_comparison_report import (
    PRIMARY,
    combine,
    comparisons,
    design,
    distribution,
    draw_calibration,
    draw_curves,
    final_metrics,
    load,
    main,
    paired_rows,
    summarize,
    targets,
    validate_history,
    write_csv,
)

__all__ = [
    "PRIMARY",
    "combine",
    "comparisons",
    "design",
    "distribution",
    "draw_calibration",
    "draw_curves",
    "final_metrics",
    "load",
    "main",
    "paired_rows",
    "summarize",
    "targets",
    "validate_history",
    "write_csv",
]


if __name__ == "__main__":
    main()
