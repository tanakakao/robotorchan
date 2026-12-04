"""Compatibility entry point for the surrogates plotting implementation."""

from surrogates.surrogate_comparison_plot import METHOD_LABELS, TASK_METRICS, main, plot

__all__ = ["METHOD_LABELS", "TASK_METRICS", "main", "plot"]


if __name__ == "__main__":
    main()
