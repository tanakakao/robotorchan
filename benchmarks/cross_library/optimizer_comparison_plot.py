"""Compatibility entry point; implementation lives in acquisition_optimizers/optimizer_comparison_plot.py."""

from acquisition_optimizers.optimizer_comparison_plot import CASES, METHODS, main, plot

__all__ = ["CASES","METHODS","main","plot"]


if __name__ == "__main__":
    main()
