"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.multifidelity_comparison_report import (
    LABELS,
    cost_trace,
    final_values,
    main,
    plot,
    report,
    validate,
    write_csv,
)

__all__ = [
    "LABELS",
    "cost_trace",
    "final_values",
    "main",
    "plot",
    "report",
    "validate",
    "write_csv",
]


if __name__ == "__main__":
    main()
