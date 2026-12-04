"""Compatibility entry point for the advanced BO comparison report."""

from advanced_bo.safe_bo_comparison_report import (
    main,
    summarize,
    write_csv,
)

__all__ = [
    "main",
    "summarize",
    "write_csv",
]


if __name__ == "__main__":
    main()
