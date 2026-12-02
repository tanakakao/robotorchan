"""Compatibility entry point for optimization analyze."""

from optimization.analyze import (
    Contract,
    Key,
    compare,
    group_records,
    identify,
    main,
    measures,
    metadata,
    plot_curves,
    quantiles,
    summarize_feasibility,
    valid,
    write_csv,
)

__all__ = [
    "Contract",
    "Key",
    "compare",
    "group_records",
    "identify",
    "main",
    "measures",
    "metadata",
    "plot_curves",
    "quantiles",
    "summarize_feasibility",
    "valid",
    "write_csv",
]


if __name__ == "__main__":
    main()
