"""Compatibility entry point; implementation lives in surrogates/surrogate_comparison_plot.py."""

from surrogates.surrogate_comparison_plot import TASK_METRICS, METHOD_LABELS, main, plot

__all__ = ["TASK_METRICS","METHOD_LABELS","main","plot"]


if __name__ == "__main__":
    main()
