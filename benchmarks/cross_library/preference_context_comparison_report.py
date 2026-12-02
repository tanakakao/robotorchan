"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.preference_context_comparison_report import (
    CONTROLS,
    main,
    plot,
    read_campaign,
    scores,
    seconds,
    summarize,
    validate_trajectory,
    values_over_time,
    write_csv,
)

__all__ = [
    "CONTROLS",
    "main",
    "plot",
    "read_campaign",
    "scores",
    "seconds",
    "summarize",
    "validate_trajectory",
    "values_over_time",
    "write_csv",
]


if __name__ == "__main__":
    main()
