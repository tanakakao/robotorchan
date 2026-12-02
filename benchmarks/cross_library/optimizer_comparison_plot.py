"""Compatibility entry point for the acquisition_optimizers plotting implementation."""

from acquisition_optimizers.optimizer_comparison_plot import CASES, METHODS, main, plot

__all__ = ["CASES", "METHODS", "main", "plot"]


if __name__ == "__main__":
    main()
