"""Compatibility entry point for the common benchmark."""

from common.comparison_summary import METRICS, distribution, main, summarize, write_csv

__all__ = ["METRICS", "distribution", "main", "summarize", "write_csv"]


if __name__ == "__main__":
    main()
