"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.turbo_comparison_report import (
    COLORS,
    load,
    main,
    plot,
    summaries,
    write_csv,
)

__all__ = [
    "COLORS",
    "load",
    "main",
    "plot",
    "summaries",
    "write_csv",
]


if __name__ == "__main__":
    main()
