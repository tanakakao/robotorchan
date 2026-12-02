"""Compatibility entry point for the acquisition optimizers report."""

from acquisition_optimizers.optimizer_comparison_report import (
    main,
    report,
    summarize,
    write_csv,
)

__all__ = [
    "main",
    "report",
    "summarize",
    "write_csv",
]


if __name__ == "__main__":
    main()
