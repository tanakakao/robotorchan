"""Compatibility entry point for the advanced BO comparison report."""

import sys
from pathlib import Path

# Keep existing callers working until their canonical imports are migrated.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.cross_library.advanced_bo.advanced_bo_comparison_report import (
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
