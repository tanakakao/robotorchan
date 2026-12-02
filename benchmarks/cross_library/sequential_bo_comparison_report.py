"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.sequential_bo_comparison_report import (
    compare,
    load,
    main,
    plot,
    write_csv,
)

__all__ = [
    "compare",
    "load",
    "main",
    "plot",
    "write_csv",
]


if __name__ == "__main__":
    main()
