"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.advanced_bo_comparison_report import (
    AXES,
    CONTROLS,
    METRICS,
    compare,
    distribution,
    final_metrics,
    load,
    main,
    validate_history,
    write_csv,
)

__all__ = [
    "AXES",
    "CONTROLS",
    "METRICS",
    "compare",
    "distribution",
    "final_metrics",
    "load",
    "main",
    "validate_history",
    "write_csv",
]


if __name__ == "__main__":
    main()
